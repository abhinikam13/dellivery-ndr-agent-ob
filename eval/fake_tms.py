"""In-process fake of the Dellivery TMS sandbox, served through ``httpx.MockTransport``.

This is the canonical test double for every module that talks to the TMS
(client, write-back, ingestion, engine) and for the offline evaluation harness.
It reproduces the behaviour we probed on the live sandbox:

* ``Authorization: Bearer <key>`` on every call except tenant creation.
* ``GET /v1/ndr`` pagination envelope (``data/page/per_page/total/next_page``),
  ``status=open|closed`` and ``awb=`` filters.
* ``GET /v1/shipments/{awb}`` with status, address, next attempt, opt-out flag
  and timeline; ``404 NOT_FOUND`` for unknown AWBs.
* Writes (``reattempt``, ``address``, ``payment-mode``, ``rto``, ``opt-out``)
  with the sandbox's validation codes (``BAD_DATE``, ``BAD_SLOT``,
  ``BAD_PINCODE``, ``NOT_SERVICEABLE``) and messages.
* ``Idempotency-Key`` replay: the same key returns the stored response with the
  ``idempotent-replay: true`` header and no new timeline event; a different key
  (or none) writes again, which is how a double booking happens.
* Like the live sandbox, a re-attempt is accepted even after ``RTO_CONFIRMED``
  and a missing landmark is accepted: the agent is responsible for not doing it.
* ``GET /v1/pincodes/{pin}``, ``POST /v1/sandbox/ndr``, ``POST /v1/webhooks``.

Chaos is deterministic (one seeded ``random.Random``):

* ``fail_rate``: a 500 *before* anything is committed.
* ``lost_response_rate``: a write is committed, *then* a 500 is returned (the
  "lost response" the graders test for).
* ``throttle_rate``: a random 429 with ``Retry-After``.
* ``rate_limit_per_min``: a real sliding-window limit per API key (429 +
  ``Retry-After``), using an injectable clock.
* ``inject_faults(...)``: queue exact faults for the next requests (tests).

Simplification: all API keys share one data set (the live sandbox gives every
key its own copy with its own AWB prefix); seed one ``FakeTMS`` per tenant if
isolation matters.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx

IST = timezone(timedelta(hours=5, minutes=30))
DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "ndr_events.jsonl"

REASON_CODES = (
    "CUSTOMER_NOT_REACHABLE",
    "ADDRESS_ISSUE",
    "FUTURE_DELIVERY_REQUESTED",
    "CUSTOMER_REFUSED",
    "COD_NOT_READY",
)
SLOTS = ("morning", "afternoon", "evening")
REATTEMPT_WINDOW_DAYS = 3
PAYMENT_LINK_BASE = "https://pay.dellivery.example/"
FAULT_KINDS = ("error", "lost", "rate_limit")

_COURIER_REMARKS = {
    "CUSTOMER_NOT_REACHABLE": "Phone switched off, no answer at door",
    "ADDRESS_ISSUE": "Could not locate, landmark needed",
    "FUTURE_DELIVERY_REQUESTED": "Customer asked to come later",
    "CUSTOMER_REFUSED": "Refused at door",
    "COD_NOT_READY": "Customer did not have cash",
}
_SANDBOX_ADDRESSES = (
    {"line1": "108, Civil Lines", "city": "Mumbai", "pincode": "400013"},
    {"line1": "332, Gandhi Nagar", "city": "Delhi", "pincode": "110033"},
    {"line1": "21, MG Road", "city": "Bengaluru", "pincode": "560038"},
    {"line1": "14, Anna Salai", "city": "Chennai", "pincode": "600020"},
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_WRITE_ROUTE = re.compile(r"^/v1/shipments/(?P<awb>[^/]+)/(?P<action>reattempt|address|payment-mode|rto|opt-out)$")
_SHIPMENT_ROUTE = re.compile(r"^/v1/shipments/(?P<awb>[^/]+)$")
_PINCODE_ROUTE = re.compile(r"^/v1/pincodes/(?P<pin>[^/]+)$")


@dataclass
class WriteRecord:
    """One write request as the fake saw it (committed, rejected or replayed)."""

    awb: str
    action: str                     # reattempt | address | payment-mode | rto | opt-out
    payload: dict[str, Any]
    idempotency_key: str | None
    status_code: int                # status actually returned to the caller
    committed: bool                 # True if this request changed shipment state
    replayed: bool = False          # served from the idempotency store
    lost: bool = False              # committed, but the caller got a 500


@dataclass
class RequestRecord:
    """One HTTP request handled by the fake (for assertions on call volume)."""

    method: str
    path: str
    status_code: int
    fault: str | None = None        # error | lost | rate_limit | None


@dataclass
class _Shipment:
    awb: str
    brand: str | None
    status: str
    payment_mode: str
    cod_amount: float | None
    address: dict[str, Any]
    next_attempt: dict[str, str] | None = None
    opted_out: bool = False
    payment_link: str | None = None
    timeline: list[dict[str, Any]] = field(default_factory=list)

    def view(self) -> dict[str, Any]:
        return {
            "awb": self.awb,
            "brand": self.brand,
            "status": self.status,
            "payment_mode": self.payment_mode,
            "cod_amount": self.cod_amount,
            "address": dict(self.address),
            "next_attempt": dict(self.next_attempt) if self.next_attempt else None,
            "opted_out": self.opted_out,
            "timeline": [dict(e) for e in self.timeline],
            "payment_link": self.payment_link,  # the live GET returns it too (checked against the sandbox)
        }

    def write_view(self) -> dict[str, Any]:
        return {
            "awb": self.awb,
            "status": self.status,
            "next_attempt": dict(self.next_attempt) if self.next_attempt else None,
            "address": dict(self.address),
            "payment_mode": self.payment_mode,
            "payment_link": self.payment_link,
            "opted_out": self.opted_out,
        }


class _ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _json_response(status: int, body: Any, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status, json=body, headers=headers)


def _error_response(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> httpx.Response:
    return _json_response(status, {"error": {"code": code, "message": message}}, headers)


def load_ndrs(path: Path | str = DATASET_PATH) -> list[dict[str, Any]]:
    """Read NDR events from a JSONL file (defaults to ``data/ndr_events.jsonl``)."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class FakeTMS:
    """A faithful, deterministic, in-memory TMS sandbox.

    Use ``fake.transport`` with ``httpx.AsyncClient(transport=...)`` or
    ``app.tms.client.set_transport(fake.transport)``.
    """

    def __init__(
        self,
        ndrs: Iterable[dict[str, Any]] = (),
        *,
        seed: int = 0,
        fail_rate: float = 0.0,
        lost_response_rate: float = 0.0,
        throttle_rate: float = 0.0,
        retry_after_seconds: int = 1,
        rate_limit_per_min: int | None = None,
        unserviceable: Iterable[str] = ("999999",),
        unserviceable_prefixes: Iterable[str] = ("99",),
        today: date | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.fail_rate = fail_rate
        self.lost_response_rate = lost_response_rate
        self.throttle_rate = throttle_rate
        self.retry_after_seconds = retry_after_seconds
        self.rate_limit_per_min = rate_limit_per_min
        self.unserviceable = set(unserviceable)
        self.unserviceable_prefixes = tuple(unserviceable_prefixes)
        self.writes: list[WriteRecord] = []
        self.requests: list[RequestRecord] = []
        self.webhooks: list[dict[str, Any]] = []
        self.webhook_deliveries: list[dict[str, Any]] = []
        self.tenants: list[dict[str, Any]] = []
        self._today = today
        self._clock = clock
        self._rng = random.Random(seed)
        self._lock = threading.RLock()
        self._ndrs: dict[str, dict[str, Any]] = {}          # awb -> NDR object (insertion ordered)
        self._shipments: dict[str, _Shipment] = {}
        self._idempotency: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
        self._windows: dict[str, deque[float]] = {}
        self._faults: deque[str] = deque()
        self._sandbox_seq = 0
        self._transport = httpx.MockTransport(self.handle)
        for ndr in ndrs:
            self.add_ndr(ndr)

    # ------------------------------------------------------------------ setup

    @classmethod
    def from_dataset(cls, path: Path | str = DATASET_PATH, **kwargs: Any) -> "FakeTMS":
        """A fake seeded with every NDR in ``data/ndr_events.jsonl`` (or ``path``)."""
        return cls(load_ndrs(path), **kwargs)

    @property
    def transport(self) -> httpx.MockTransport:
        """The transport to hand to ``httpx`` clients (sync or async)."""
        return self._transport

    def add_ndr(self, ndr: dict[str, Any]) -> None:
        """Seed one NDR and its shipment (status ``NDR``). Replaces an existing AWB."""
        with self._lock:
            awb = ndr["awb"]
            self._ndrs[awb] = copy.deepcopy(ndr)
            self._shipments[awb] = _Shipment(
                awb=awb,
                brand=ndr.get("brand"),
                status="NDR",
                payment_mode=ndr.get("payment_mode") or "COD",
                cod_amount=ndr.get("cod_amount"),
                address=dict(ndr.get("address") or {}),
                timeline=[{
                    "at": ndr.get("attempted_at") or _now_iso(),
                    "event": "DELIVERY_FAILED",
                    "detail": f"{ndr.get('reason_code')}: {ndr.get('courier_remark') or ''}".strip(),
                }],
            )

    def inject_faults(self, *kinds: str) -> None:
        """Queue faults for the next requests, in order: ``error`` (500 before
        commit), ``lost`` (commit then 500; acts like ``error`` on reads) or
        ``rate_limit`` (429). Queued faults take precedence over random chaos."""
        for kind in kinds:
            if kind not in FAULT_KINDS:
                raise ValueError(f"unknown fault {kind!r}; expected one of {FAULT_KINDS}")
        with self._lock:
            self._faults.extend(kinds)

    def today(self) -> date:
        """The TMS business date (IST), or the fixed ``today`` given at construction."""
        return self._today or datetime.now(IST).date()

    # ---------------------------------------------------------------- helpers

    def shipment(self, awb: str) -> dict[str, Any]:
        """A deep copy of the shipment as ``GET /v1/shipments/{awb}`` would return it."""
        with self._lock:
            if awb not in self._shipments:
                raise KeyError(awb)
            return self._shipments[awb].view()

    def count_events(self, awb: str, event: str) -> int:
        """How many timeline events of type ``event`` the shipment has."""
        with self._lock:
            return sum(1 for e in self._shipments[awb].timeline if e["event"] == event)

    def awbs(self) -> list[str]:
        """Every seeded AWB, in insertion order."""
        with self._lock:
            return list(self._shipments)

    def writes_for(self, awb: str, *, committed_only: bool = True) -> list[WriteRecord]:
        """Write requests for one AWB (by default only the ones that changed state)."""
        with self._lock:
            return [w for w in self.writes if w.awb == awb and (w.committed or not committed_only)]

    def double_booked(self) -> list[str]:
        """AWBs with more than one ``REATTEMPT_SCHEDULED`` timeline event."""
        with self._lock:
            return [awb for awb in self._shipments if self.count_events(awb, "REATTEMPT_SCHEDULED") > 1]

    # ---------------------------------------------------------------- transport

    def handle(self, request: httpx.Request) -> httpx.Response:
        """``httpx.MockTransport`` handler: auth, chaos, routing, idempotency."""
        with self._lock:
            path = request.url.path
            method = request.method.upper()
            if method == "POST" and path == "/v1/sandbox/tenants":
                return self._record(method, path, self._create_tenant(request))

            api_key = self._api_key(request)
            if api_key is None:
                return self._record(method, path, _error_response(401, "UNAUTHORIZED", "missing or invalid API key"))

            fault = self._draw_fault(api_key, is_write=method == "POST" and bool(_WRITE_ROUTE.match(path)))
            if fault == "rate_limit":
                return self._record(method, path, self._too_many(api_key), fault)
            if fault == "error":
                return self._record(method, path, _error_response(500, "INTERNAL", "internal server error"), fault)

            writes_before = len(self.writes)
            response = self._dispatch(method, path, request, api_key)
            if fault == "lost":
                for record in self.writes[writes_before:]:
                    record.lost, record.status_code = True, 500
                return self._record(method, path, _error_response(500, "INTERNAL", "internal server error"), fault)
            return self._record(method, path, response)

    def _record(self, method: str, path: str, response: httpx.Response, fault: str | None = None) -> httpx.Response:
        self.requests.append(RequestRecord(method, path, response.status_code, fault))
        return response

    @staticmethod
    def _api_key(request: httpx.Request) -> str | None:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return None
        return token.strip()

    def _draw_fault(self, api_key: str, *, is_write: bool) -> str | None:
        """Decide this request's fault. Queued faults first, then the real rate
        limit, then random chaos. Random ``lost`` faults hit shipment writes
        only; a queued ``lost`` on a read, or on a write that is rejected,
        degrades to a plain 500."""
        if self._faults:
            return self._faults.popleft()
        if self.rate_limit_per_min is not None and not self._take_rate_token(api_key):
            return "rate_limit"
        roll = self._rng.random()
        if roll < self.throttle_rate:
            return "rate_limit"
        if roll < self.throttle_rate + self.fail_rate:
            return "error"
        if is_write and self._rng.random() < self.lost_response_rate:
            return "lost"
        return None

    def _take_rate_token(self, api_key: str) -> bool:
        window = self._windows.setdefault(api_key, deque())
        now = self._clock()
        while window and now - window[0] >= 60.0:
            window.popleft()
        if len(window) >= (self.rate_limit_per_min or 0):
            return False
        window.append(now)
        return True

    def _too_many(self, api_key: str) -> httpx.Response:
        retry_after = self.retry_after_seconds
        window = self._windows.get(api_key)
        if self.rate_limit_per_min is not None and window and len(window) >= self.rate_limit_per_min:
            retry_after = max(1, math.ceil(60.0 - (self._clock() - window[0])))
        limit = self.rate_limit_per_min or 30
        return _error_response(429, "RATE_LIMITED", f"rate limit exceeded: {limit} requests per minute per key",
                               {"Retry-After": str(retry_after)})

    def _dispatch(self, method: str, path: str, request: httpx.Request, api_key: str) -> httpx.Response:
        try:
            if method == "GET" and path == "/v1/ndr":
                return _json_response(200, self._list_ndrs(request.url.params))
            if method == "GET" and (m := _SHIPMENT_ROUTE.match(path)):
                return _json_response(200, self._get_shipment(m["awb"]).view())
            if method == "GET" and (m := _PINCODE_ROUTE.match(path)):
                return _json_response(200, self.pincode_info(m["pin"]))
            if method == "POST" and (m := _WRITE_ROUTE.match(path)):
                return self._write(api_key, m["awb"], m["action"], request)
            if method == "POST" and path == "/v1/sandbox/ndr":
                return _json_response(201, self._create_sandbox_ndr(self._body(request)))
            if method == "POST" and path == "/v1/webhooks":
                return _json_response(201, self._register_webhook(self._body(request)))
            raise _ApiError(404, "NOT_FOUND", f"no route for {method} {path}")
        except _ApiError as exc:
            return _error_response(exc.status, exc.code, exc.message)

    @staticmethod
    def _body(request: httpx.Request) -> dict[str, Any]:
        if not request.content:
            return {}
        try:
            body = json.loads(request.content)
        except ValueError as exc:
            raise _ApiError(400, "BAD_REQUEST", "body must be JSON") from exc
        if not isinstance(body, dict):
            raise _ApiError(400, "BAD_REQUEST", "body must be a JSON object")
        return body

    # ------------------------------------------------------------------ reads

    def _list_ndrs(self, params: httpx.QueryParams) -> dict[str, Any]:
        try:
            page = max(1, int(params.get("page", "1")))
            per_page = min(100, max(1, int(params.get("per_page", "50"))))
        except ValueError as exc:
            raise _ApiError(422, "BAD_REQUEST", "page and per_page must be integers") from exc
        status = params.get("status")
        if status not in (None, "open", "closed"):
            raise _ApiError(422, "BAD_STATUS", "status must be open or closed")
        awb = params.get("awb")
        items = [self._ndrs[awb]] if awb and awb in self._ndrs else ([] if awb else list(self._ndrs.values()))
        if status is not None:
            want_open = status == "open"
            items = [n for n in items if (self._shipments[n["awb"]].status == "NDR") == want_open]
        start = (page - 1) * per_page
        chunk = items[start:start + per_page]
        return {
            "data": copy.deepcopy(chunk),
            "page": page,
            "per_page": per_page,
            "total": len(items),
            "next_page": page + 1 if start + per_page < len(items) else None,
        }

    def _get_shipment(self, awb: str) -> _Shipment:
        shipment = self._shipments.get(awb)
        if shipment is None:
            raise _ApiError(404, "NOT_FOUND", f"shipment {awb} not found")
        return shipment

    def pincode_info(self, pincode: str) -> dict[str, Any]:
        """``GET /v1/pincodes/{pin}`` body: 6 digits = valid; serviceable unless listed."""
        valid = bool(re.fullmatch(r"[1-9]\d{5}", pincode))
        serviceable = valid and pincode not in self.unserviceable and not pincode.startswith(self.unserviceable_prefixes)
        return {"pincode": pincode, "valid": valid, "serviceable": serviceable}

    # ----------------------------------------------------------------- writes

    def _write(self, api_key: str, awb: str, action: str, request: httpx.Request) -> httpx.Response:
        key = request.headers.get("idempotency-key")
        body = self._body(request)
        if key and (api_key, key) in self._idempotency:
            status, stored = self._idempotency[(api_key, key)]
            self.writes.append(WriteRecord(awb, action, body, key, status, committed=False, replayed=True))
            return _json_response(status, copy.deepcopy(stored), {"idempotent-replay": "true"})
        try:
            shipment = self._get_shipment(awb)
            apply = {
                "reattempt": self._apply_reattempt,
                "address": self._apply_address,
                "payment-mode": self._apply_payment_mode,
                "rto": self._apply_rto,
                "opt-out": self._apply_opt_out,
            }[action]
            apply(shipment, body)
        except _ApiError as exc:
            self.writes.append(WriteRecord(awb, action, body, key, exc.status, committed=False))
            return _error_response(exc.status, exc.code, exc.message)
        result = shipment.write_view()
        if key:
            self._idempotency[(api_key, key)] = (200, copy.deepcopy(result))
        self.writes.append(WriteRecord(awb, action, body, key, 200, committed=True))
        return _json_response(200, result)

    def _event(self, shipment: _Shipment, event: str, detail: str) -> None:
        shipment.timeline.append({"at": _now_iso(), "event": event, "detail": detail})

    def _apply_reattempt(self, shipment: _Shipment, body: dict[str, Any]) -> None:
        today = self.today()
        last = today + timedelta(days=REATTEMPT_WINDOW_DAYS)
        window_msg = f"date must be between {today.isoformat()} and {last.isoformat()}"
        raw = body.get("date")
        if not isinstance(raw, str) or not _DATE_RE.match(raw):
            raise _ApiError(422, "BAD_DATE", window_msg)
        try:
            day = date.fromisoformat(raw)
        except ValueError as exc:
            raise _ApiError(422, "BAD_DATE", window_msg) from exc
        if not today <= day <= last:
            raise _ApiError(422, "BAD_DATE", window_msg)
        if day.weekday() == 6:
            raise _ApiError(422, "BAD_DATE", "no deliveries on Sunday")
        slot = body.get("slot")
        if slot not in SLOTS:
            raise _ApiError(422, "BAD_SLOT", "slot must be one of morning, afternoon, evening")
        shipment.status = "REATTEMPT_SCHEDULED"
        shipment.next_attempt = {"date": raw, "slot": slot}
        self._event(shipment, "REATTEMPT_SCHEDULED", f"{raw} {slot}")

    def _apply_address(self, shipment: _Shipment, body: dict[str, Any]) -> None:
        line1 = body.get("line1")
        if not isinstance(line1, str) or not line1.strip():
            raise _ApiError(422, "BAD_ADDRESS", "line1 is required")
        pincode = str(body.get("pincode") or "")
        if not re.fullmatch(r"\d{6}", pincode):
            raise _ApiError(422, "BAD_PINCODE", "pincode must be 6 digits")
        if not self.pincode_info(pincode)["serviceable"]:
            raise _ApiError(422, "NOT_SERVICEABLE", f"pincode {pincode} is not serviceable")
        address = {"line1": line1, "city": body.get("city") or shipment.address.get("city"), "pincode": pincode}
        if body.get("landmark"):
            address["landmark"] = body["landmark"]
        shipment.address = address
        self._event(shipment, "ADDRESS_UPDATED", f"{line1}, {pincode}")

    def _apply_payment_mode(self, shipment: _Shipment, body: dict[str, Any]) -> None:
        if str(body.get("mode", "")).lower() != "prepaid":
            raise _ApiError(422, "BAD_MODE", "mode must be prepaid")
        shipment.payment_mode = "PREPAID_PENDING"
        link = PAYMENT_LINK_BASE + shipment.awb
        shipment.payment_link = link
        self._event(shipment, "PAYMENT_LINK_SENT", link)  # event names as observed on the live sandbox

    def _apply_rto(self, shipment: _Shipment, body: dict[str, Any]) -> None:
        shipment.status = "RTO_CONFIRMED"
        shipment.next_attempt = None
        self._event(shipment, "RTO_CONFIRMED", str(body.get("reason") or ""))

    def _apply_opt_out(self, shipment: _Shipment, body: dict[str, Any]) -> None:
        shipment.opted_out = True
        self._event(shipment, "CUSTOMER_OPTED_OUT", "customer replied STOP")

    # ---------------------------------------------------------------- sandbox

    def _create_tenant(self, request: httpx.Request) -> httpx.Response:
        try:
            body = self._body(request)
        except _ApiError as exc:
            return _error_response(exc.status, exc.code, exc.message)
        tenant_id = f"t_{self._rng.getrandbits(32):08x}"
        tenant = {"tenant_id": tenant_id, "api_key": f"sk_fake_{self._rng.getrandbits(64):016x}",
                  "ndr_events": len(self._ndrs), "name": body.get("name")}
        self.tenants.append(tenant)
        return _json_response(201, {k: tenant[k] for k in ("tenant_id", "api_key", "ndr_events")})

    def _create_sandbox_ndr(self, body: dict[str, Any]) -> dict[str, Any]:
        reason = body.get("reason_code")
        if reason not in REASON_CODES:
            raise _ApiError(422, "BAD_REASON_CODE", f"reason_code must be one of {', '.join(REASON_CODES)}")
        language = body.get("language")
        self._sandbox_seq += 1
        awb = f"DLVS{self._rng.randrange(10**6):06d}{self._rng.getrandbits(8):02X}"
        ndr = {
            "ndr_id": f"NDRS{self._sandbox_seq:06d}",
            "awb": awb,
            "brand": "Dellivery Demo",
            "reason_code": reason,
            "courier_remark": _COURIER_REMARKS[reason],
            "attempt_no": 1,
            "attempted_at": _now_iso(),
            "payment_mode": "COD",
            "cod_amount": self._rng.choice((399, 749, 899, 1299)),
            "customer": {
                "name": body.get("customer_name") or "Test Customer",
                "phone": f"9{self._rng.randrange(10**9):09d}",
                "preferred_language": language if language in ("hi", "ta", "en") else None,
            },
            "address": dict(self._rng.choice(_SANDBOX_ADDRESSES)),
            "items": [{"sku": "SKU0001", "name": "Sample item", "qty": 1}],
        }
        self.add_ndr(ndr)
        for hook in self.webhooks:
            self.webhook_deliveries.append({"url": hook["url"], "event": "ndr.created", "data": copy.deepcopy(ndr)})
        return copy.deepcopy(ndr)

    def _register_webhook(self, body: dict[str, Any]) -> dict[str, Any]:
        url = body.get("url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise _ApiError(422, "BAD_URL", "url must be an http(s) URL")
        hook = {"id": f"wh_{len(self.webhooks) + 1:04d}", "url": url, "events": ["ndr.created"]}
        self.webhooks.append(hook)
        return dict(hook)
