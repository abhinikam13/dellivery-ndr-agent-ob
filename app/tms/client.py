"""Async client for the Dellivery TMS.

Everything that talks to the TMS goes through `TMSClient`. It hides the parts of
the TMS that are hostile to naive callers:

* **Rate limit.** The TMS allows 30 requests per sliding minute per API key.
  One sliding-window limiter per key is shared by every client in the process
  (`rate_limiter`). By default it admits `TMS_RATE_LIMIT_PER_MIN`=24 requests
  in any 60 s, leaving headroom for other users of the same key (the graders).
  Low-priority callers (the poller) leave 25% of the window for customer-facing
  calls. A 429 blocks the limiter for `Retry-After` seconds.
* **Time budgets.** Every logical call has a deadline (`TMS_CALL_DEADLINE_SECONDS`),
  and `deadline_scope()` caps all calls inside it to a shared budget, so one
  customer turn (pre-check, write, read-back) stays within `TMS_TURN_BUDGET_SECONDS`.
* **Flaky responses.** 5xx, 429, timeouts and connection errors are retried
  with exponential backoff and full jitter, inside one deadline per logical
  call. Other 4xx errors are raised immediately.
* **Lost responses on writes.** Every POST carries an `Idempotency-Key`, and
  the same key is sent on every retry, so a retry after a lost response is a
  replay, not a second booking. Write results carry `"_replayed": bool` from
  the TMS's `idempotent-replay` response header.

The API key and customer data are never logged; log lines name the tenant
(`db.tenant_of(key)`) and the operation.
"""
from __future__ import annotations

import asyncio
import contextvars
import email.utils
import logging
import math
import random
import time
import uuid
from collections import deque
from contextlib import contextmanager
from typing import Any, AsyncIterator, Callable, Iterator
from urllib.parse import quote

import httpx

from app import db
from app.config import settings

log = logging.getLogger("app.tms")

# Time sources. Module-level so tests can install a fake clock for the rate
# limiter, the backoff sleeps and the per-call deadline in one place.
_clock: Callable[[], float] = time.monotonic
_sleep: Callable[[float], Any] = asyncio.sleep

LOW_PRIORITY_RESERVE = 0.25
PINCODE_CACHE_TTL_SECONDS = 24 * 3600
PRIORITIES = ("high", "low")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class TMSError(Exception):
    """A TMS call failed. `code` is the TMS `error.code` when it sent one."""

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None,
                 retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.retryable = retryable

    def __repr__(self) -> str:
        return f"{type(self).__name__}(status={self.status!r}, code={self.code!r}, message={self.message!r})"


class TMSValidationError(TMSError):
    """The TMS rejected the request (400/422), e.g. BAD_DATE, BAD_SLOT, BAD_PINCODE, NOT_SERVICEABLE."""


class TMSNotFound(TMSError):
    """404: unknown AWB or resource."""


class TMSUnavailable(TMSError):
    """Retries or the call deadline were exhausted on 5xx, 429, timeouts or network errors.

    For a write this means the outcome is unknown: the TMS may have committed it.
    `maybe_committed` is False only when no attempt can have reached the TMS's
    write path (every attempt was a 429, a connection failure, or was never sent
    because the time budget ran out).
    """

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None,
                 retryable: bool = True, maybe_committed: bool = True) -> None:
        super().__init__(message, status=status, code=code, retryable=retryable)
        self.maybe_committed = maybe_committed


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------

class RateLimiter:
    """Async sliding-window limiter: at most `per_minute` acquisitions in any `window` seconds.

    The TMS counts requests over a sliding minute, so a token bucket (which
    allows a full burst plus a minute of refill inside one minute) is not safe.
    Acquisition never holds a lock while waiting, so a high-priority caller is
    never queued behind a sleeping low-priority one.
    """

    def __init__(self, per_minute: int, window: float = 60.0) -> None:
        if per_minute <= 0:
            raise ValueError("per_minute must be positive")
        self.limit = int(per_minute)
        self.window = float(window)
        self.sent: deque[float] = deque()
        self.blocked_until = 0.0

    @property
    def capacity(self) -> float:
        return float(self.limit)

    @property
    def tokens(self) -> float:
        """Acquisitions still available right now (for tests and diagnostics)."""
        now = _clock()
        self._prune(now)
        return float(self.limit - len(self.sent)) if now >= self.blocked_until else 0.0

    def _prune(self, now: float) -> None:
        while self.sent and self.sent[0] <= now - self.window:
            self.sent.popleft()

    def _reserve(self, priority: str) -> int:
        return math.ceil(self.limit * LOW_PRIORITY_RESERVE) if priority == "low" and self.limit > 1 else 0

    async def acquire(self, priority: str = "high", deadline: float | None = None) -> None:
        """Take one slot in the window, waiting as needed.

        `priority="low"` waits until taking a slot still leaves 25% of the
        window free. Raises `TMSUnavailable(code="RATE_LIMITED")` if the wait
        would run past `deadline` (a `_clock()` timestamp).
        """
        if priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {PRIORITIES}")
        allowed = max(1, self.limit - self._reserve(priority))
        while True:
            now = _clock()
            self._prune(now)
            if now >= self.blocked_until and len(self.sent) < allowed:
                self.sent.append(now)
                return
            wait = self.blocked_until - now
            if len(self.sent) >= allowed:
                wait = max(wait, self.sent[len(self.sent) - allowed] + self.window - now)
            wait = max(wait, 1e-3)
            if deadline is not None and now + wait > deadline:
                raise TMSUnavailable("rate limit wait exceeds the call deadline", code="RATE_LIMITED",
                                     maybe_committed=False)
            await _sleep(wait)

    def drain(self, retry_after: float | None) -> None:
        """React to a 429: block the limiter for `retry_after` seconds (one slot interval if absent)."""
        now = _clock()
        pause = retry_after if retry_after else self.window / self.limit
        self.blocked_until = max(self.blocked_until, now + pause)


TokenBucket = RateLimiter  # the earlier name, kept for callers and tests

_buckets: dict[str, RateLimiter] = {}


def rate_limiter(api_key: str) -> RateLimiter:
    """The process-wide limiter for one API key (rebuilt if TMS_RATE_LIMIT_PER_MIN changed)."""
    bucket = _buckets.get(api_key)
    if bucket is None or bucket.limit != settings.tms_rate_limit_per_min:
        bucket = _buckets[api_key] = RateLimiter(settings.tms_rate_limit_per_min)
    return bucket


# ---------------------------------------------------------------------------
# Time budgets
# ---------------------------------------------------------------------------

_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar("tms_deadline", default=None)


@contextmanager
def deadline_scope(seconds: float) -> Iterator[float]:
    """Cap every TMS call made inside the block to finish within `seconds` from now.

    Scopes nest: an inner scope can only shorten the outer one. Yields the
    absolute deadline (a `_clock()` timestamp).
    """
    target = _clock() + max(0.0, seconds)
    outer = _deadline.get()
    if outer is not None:
        target = min(target, outer)
    token = _deadline.set(target)
    try:
        yield target
    finally:
        _deadline.reset(token)


def remaining_budget() -> float | None:
    """Seconds left in the innermost `deadline_scope`, or None outside any scope."""
    target = _deadline.get()
    return None if target is None else max(0.0, target - _clock())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _seg(value: str) -> str:
    """Quote one URL path segment (AWBs and pincodes come from outside)."""
    return quote(str(value).strip(), safe="")


def _backoff(attempt: int) -> float:
    """Exponential backoff with full jitter."""
    ceiling = min(settings.tms_backoff_cap_seconds, settings.tms_backoff_base_seconds * (2 ** attempt))
    return random.uniform(0.0, ceiling)


def _retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None
        return max(0.0, when.timestamp() - time.time())


def _error_fields(resp: httpx.Response) -> tuple[str | None, str]:
    """(error.code, error.message) from a TMS error body, tolerating non-JSON bodies."""
    try:
        body = resp.json()
    except ValueError:
        return None, resp.text[:200] or resp.reason_phrase
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        return err.get("code"), str(err.get("message") or err.get("code") or resp.reason_phrase)
    return None, resp.reason_phrase


def _client_error(resp: httpx.Response) -> TMSError:
    code, message = _error_fields(resp)
    status = resp.status_code
    if status == 404:
        return TMSNotFound(message, status=status, code=code or "NOT_FOUND")
    if status in (400, 422):
        return TMSValidationError(message, status=status, code=code or "VALIDATION_ERROR")
    return TMSError(message, status=status, code=code)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class TMSClient:
    """One tenant's view of the TMS. Prefer `get_client(api_key)` over constructing directly."""

    def __init__(self, api_key: str, base_url: str | None = None, *,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.base_url = (base_url or settings.tms_base_url).rstrip("/")
        self.tenant = db.tenant_of(api_key)
        self._limiter = rate_limiter(api_key)
        headers = {"Accept": "application/json", "User-Agent": "dellivery-ndr-rescue/1.0"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.AsyncClient(base_url=self.base_url, headers=headers, transport=transport,
                                       timeout=settings.tms_timeout_seconds)

    async def aclose(self) -> None:
        await self._http.aclose()

    # -- core ---------------------------------------------------------------

    async def _request(self, method: str, path: str, *, op: str, params: dict | None = None,
                       body: dict | None = None, idempotency_key: str | None = None,
                       priority: str = "high", max_retries: int | None = None) -> tuple[dict, httpx.Response]:
        """Send one logical request with rate limiting, retries and a deadline.

        The deadline is `TMS_CALL_DEADLINE_SECONDS`, shortened by any enclosing
        `deadline_scope`. `max_retries` overrides `TMS_MAX_RETRIES` (optional
        reads use fewer). Returns the decoded JSON object and the final
        response. Raises `TMSValidationError` / `TMSNotFound` / `TMSError` for
        non-retryable 4xx and `TMSUnavailable` once retries or the deadline run out.
        """
        deadline = _clock() + settings.tms_call_deadline_seconds
        scope = _deadline.get()
        if scope is not None:
            deadline = min(deadline, scope)
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        attempts = (settings.tms_max_retries if max_retries is None else max(0, max_retries)) + 1
        last: TMSError = TMSUnavailable("no attempt made: the time budget is used up", code="DEADLINE",
                                        maybe_committed=False)
        maybe_committed = False  # True once any attempt may have reached the TMS's handler
        for attempt in range(attempts):
            if _clock() >= deadline:
                break
            try:
                await self._limiter.acquire(priority, deadline)
            except TMSUnavailable as exc:
                last = exc
                break
            timeout = max(0.001, min(settings.tms_timeout_seconds, deadline - _clock()))
            try:
                resp = await self._http.request(method, path, params=params, json=body, headers=headers,
                                                timeout=timeout)
            except (httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
                last = TMSUnavailable(f"timeout ({type(exc).__name__})", code="TIMEOUT")
            except httpx.TimeoutException as exc:
                maybe_committed = True
                last = TMSUnavailable(f"timeout ({type(exc).__name__})", code="TIMEOUT")
            except httpx.ConnectError as exc:
                last = TMSUnavailable(f"network error ({type(exc).__name__})", code="NETWORK")
            except httpx.RequestError as exc:
                maybe_committed = True
                last = TMSUnavailable(f"network error ({type(exc).__name__})", code="NETWORK")
            else:
                status = resp.status_code
                if status < 300:
                    try:
                        data = resp.json()
                    except ValueError:
                        data = None
                    if isinstance(data, dict):
                        log.debug("tms ok tenant=%s op=%s status=%s attempt=%d", self.tenant, op, status,
                                  attempt + 1)
                        return data, resp
                    maybe_committed = True
                    last = TMSUnavailable("non-JSON success body", status=status, code="BAD_RESPONSE")
                elif status == 429:
                    retry_after = _retry_after(resp)
                    self._limiter.drain(retry_after)
                    last = TMSUnavailable(f"rate limited (Retry-After={retry_after})", status=status,
                                          code="RATE_LIMITED", maybe_committed=False)
                elif status >= 500:
                    maybe_committed = True
                    code, message = _error_fields(resp)
                    last = TMSUnavailable(message, status=status, code=code or "SERVER_ERROR")
                else:
                    err = _client_error(resp)
                    log.info("tms rejected tenant=%s op=%s status=%s code=%s", self.tenant, op, status, err.code)
                    raise err
            if attempt + 1 >= attempts:
                break
            delay = _backoff(attempt)
            if _clock() + delay >= deadline:
                break
            log.warning("tms retry tenant=%s op=%s attempt=%d/%d status=%s code=%s backoff=%.2fs",
                        self.tenant, op, attempt + 1, attempts, last.status, last.code, delay)
            await _sleep(delay)
        log.error("tms unavailable tenant=%s op=%s status=%s code=%s", self.tenant, op, last.status, last.code)
        raise TMSUnavailable(f"{op} failed after retries: {last.message}", status=last.status, code=last.code,
                             maybe_committed=maybe_committed)

    async def _write(self, path: str, body: dict, *, op: str, idempotency_key: str) -> dict:
        """POST with an Idempotency-Key (identical on every retry). Adds `_replayed`."""
        if not idempotency_key:
            raise ValueError("TMS writes require an idempotency_key")
        data, resp = await self._request("POST", path, op=op, body=body, idempotency_key=idempotency_key)
        data["_replayed"] = resp.headers.get("idempotent-replay", "").strip().lower() == "true"
        return data

    # -- reads --------------------------------------------------------------

    async def list_ndrs_page(self, status: str = "open", page: int = 1, per_page: int = 50,
                             priority: str = "low") -> dict:
        """One page of the NDR feed: `{"data": [...], "page", "per_page", "total", "next_page"}`."""
        data, _ = await self._request("GET", "/v1/ndr", op="list_ndrs", priority=priority,
                                      params={"status": status, "page": page, "per_page": per_page})
        return data

    async def list_ndrs(self, status: str = "open", per_page: int = 50, start_page: int = 1,
                        max_pages: int | None = None, priority: str = "low") -> AsyncIterator[dict]:
        """Yield NDRs page by page, following `next_page` until null or `max_pages` pages."""
        page: int | None = start_page
        pages = 0
        while page is not None and (max_pages is None or pages < max_pages):
            envelope = await self.list_ndrs_page(status, page, per_page, priority)
            pages += 1
            for ndr in envelope.get("data") or []:
                yield ndr
            page = envelope.get("next_page")

    async def get_ndr(self, awb: str) -> dict | None:
        """The NDR for one AWB, or None if the TMS has none."""
        data, _ = await self._request("GET", "/v1/ndr", op="get_ndr", params={"awb": awb.strip()})
        items = data.get("data") or []
        return items[0] if items else None

    async def get_shipment(self, awb: str, *, max_retries: int | None = None,
                           priority: str = "high") -> dict:
        """Current shipment state incl. `status`, `next_attempt`, `opted_out`, `timeline`.

        `max_retries` lowers the retry count for optional reads (pre-checks).
        `priority="low"` is for reads nobody is waiting on to act (the ops console's
        live panel): they leave 25% of the rate budget free for customer write-backs.
        """
        data, _ = await self._request("GET", f"/v1/shipments/{_seg(awb)}", op="get_shipment",
                                      max_retries=max_retries, priority=priority)
        return data

    async def check_pincode(self, pincode: str) -> dict:
        """`{"pincode", "valid", "serviceable"}`, cached in-process for 24 hours."""
        pin = str(pincode).strip()
        cache_key = (self.base_url, pin)
        cached = _pincode_cache.get(cache_key)
        if cached and cached[0] > _clock():
            return dict(cached[1])
        data, _ = await self._request("GET", f"/v1/pincodes/{_seg(pin)}", op="check_pincode")
        _pincode_cache[cache_key] = (_clock() + PINCODE_CACHE_TTL_SECONDS, data)
        return dict(data)

    # -- writes -------------------------------------------------------------

    async def reattempt(self, awb: str, date: str, slot: str, note: str | None, *, idempotency_key: str) -> dict:
        body: dict[str, Any] = {"date": date, "slot": slot}
        if note:
            body["note"] = note
        return await self._write(f"/v1/shipments/{_seg(awb)}/reattempt", body, op="reattempt",
                                 idempotency_key=idempotency_key)

    async def update_address(self, awb: str, line1: str, landmark: str, city: str, pincode: str, *,
                             idempotency_key: str) -> dict:
        body = {"line1": line1, "landmark": landmark, "city": city, "pincode": pincode}
        return await self._write(f"/v1/shipments/{_seg(awb)}/address", body, op="update_address",
                                 idempotency_key=idempotency_key)

    async def set_payment_mode(self, awb: str, mode: str, *, idempotency_key: str) -> dict:
        return await self._write(f"/v1/shipments/{_seg(awb)}/payment-mode", {"mode": mode},
                                 op="set_payment_mode", idempotency_key=idempotency_key)

    async def rto(self, awb: str, reason: str, *, idempotency_key: str) -> dict:
        return await self._write(f"/v1/shipments/{_seg(awb)}/rto", {"reason": reason}, op="rto",
                                 idempotency_key=idempotency_key)

    async def opt_out(self, awb: str, *, idempotency_key: str) -> dict:
        return await self._write(f"/v1/shipments/{_seg(awb)}/opt-out", {}, op="opt_out",
                                 idempotency_key=idempotency_key)

    async def register_webhook(self, url: str) -> dict:
        """Register an `ndr.created` webhook. Keyed on the URL so a retried call cannot register twice."""
        return await self._write("/v1/webhooks", {"url": url}, op="register_webhook",
                                 idempotency_key=f"webhook:{self.tenant}:{url}")

    async def create_sandbox_ndr(self, reason_code: str, language: str, customer_name: str) -> dict:
        """Create a fresh sandbox NDR (demo / ops simulate). One key per logical call."""
        body = {"reason_code": reason_code, "language": language, "customer_name": customer_name}
        return await self._write("/v1/sandbox/ndr", body, op="create_sandbox_ndr",
                                 idempotency_key=f"sandbox-ndr:{uuid.uuid4().hex}")


# ---------------------------------------------------------------------------
# Process-wide registry
# ---------------------------------------------------------------------------

_transport: httpx.AsyncBaseTransport | None = None
_clients: dict[str, TMSClient] = {}
_pincode_cache: dict[tuple[str, str], tuple[float, dict]] = {}


def get_client(api_key: str) -> TMSClient:
    """The cached client for `api_key`. All clients for a key share one rate limiter."""
    client = _clients.get(api_key)
    if client is None:
        client = _clients[api_key] = TMSClient(api_key, transport=_transport)
    return client


def set_transport(transport: httpx.AsyncBaseTransport | None) -> None:
    """Route every client to `transport` (a fake TMS in tests/eval), or back to the network with None.

    Resets all process-wide TMS state: cached clients, rate limiters and the pincode cache.
    """
    global _transport
    _transport = transport
    _clients.clear()
    _buckets.clear()
    _pincode_cache.clear()


async def create_tenant(name: str, base_url: str | None = None) -> dict:
    """POST /v1/sandbox/tenants → `{"tenant_id", "api_key", "ndr_events"}`. Needs no API key."""
    client = TMSClient("", base_url, transport=_transport)
    try:
        data, _ = await client._request("POST", "/v1/sandbox/tenants", op="create_tenant", body={"name": name},
                                        idempotency_key=f"tenant:{uuid.uuid4().hex}")
        return data
    finally:
        await client.aclose()
