"""TMSClient: retries, rate limiting, pagination, idempotency headers, error mapping.

No network: every test routes the client to an `httpx.MockTransport` and, where
time matters, to a fake clock that `_sleep` advances instantly.
"""
from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from app import db
from app.config import settings
from app.tms import client as tms
from app.tms.client import (TMSError, TMSNotFound, TMSUnavailable, TMSValidationError, TokenBucket,
                            create_tenant, get_client, set_transport)

API_KEY = "sk_test_secret_key_123"


class FakeClock:
    """Monotonic clock whose sleeps return immediately and advance time."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    db.init_db(":memory:")
    monkeypatch.setattr(settings, "tms_backoff_base_seconds", 0.001)
    monkeypatch.setattr(settings, "tms_backoff_cap_seconds", 0.01)
    monkeypatch.setattr(settings, "tms_max_retries", 4)
    monkeypatch.setattr(settings, "tms_call_deadline_seconds", 60.0)
    monkeypatch.setattr(settings, "tms_rate_limit_per_min", 30)
    monkeypatch.setattr(settings, "tms_base_url", "https://tms.test")
    yield
    set_transport(None)


@pytest.fixture
def clock(monkeypatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(tms, "_clock", fake)
    monkeypatch.setattr(tms, "_sleep", fake.sleep)
    return fake


def use(handler) -> tms.TMSClient:
    set_transport(httpx.MockTransport(handler))
    return get_client(API_KEY)


def shipment(awb: str = "DLV1", **extra) -> dict:
    return {"awb": awb, "status": "NDR", "next_attempt": None, "opted_out": False, **extra}


# ---------------------------------------------------------------------------
# Retries and error mapping
# ---------------------------------------------------------------------------

async def test_retries_500_then_succeeds():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(500, json={"error": {"code": "INTERNAL", "message": "boom"}})
        return httpx.Response(200, json=shipment())

    result = await use(handler).get_shipment("DLV1")
    assert result["awb"] == "DLV1"
    assert len(calls) == 3
    assert calls[0].headers["authorization"] == f"Bearer {API_KEY}"


async def test_connection_errors_and_timeouts_are_retried():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectError("refused", request=request)
        if len(calls) == 2:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json=shipment())

    assert (await use(handler).get_shipment("DLV1"))["status"] == "NDR"
    assert len(calls) == 3


async def test_retries_exhausted_raise_unavailable():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, text="down")

    with pytest.raises(TMSUnavailable) as exc:
        await use(handler).get_shipment("DLV1")
    assert len(calls) == settings.tms_max_retries + 1
    assert exc.value.status == 503 and exc.value.retryable


async def test_non_json_success_body_is_retried():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(200, text="<html>gateway</html>")
        return httpx.Response(200, json=shipment())

    assert (await use(handler).get_shipment("DLV1"))["awb"] == "DLV1"
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("status", "body", "exc_type", "code"),
    [
        (422, {"error": {"code": "BAD_DATE", "message": "date must be between ..."}}, TMSValidationError, "BAD_DATE"),
        (400, {"error": {"code": "BAD_SLOT", "message": "bad slot"}}, TMSValidationError, "BAD_SLOT"),
        (404, {"error": {"code": "NOT_FOUND", "message": "no such awb"}}, TMSNotFound, "NOT_FOUND"),
        (401, {"error": {"code": "UNAUTHORIZED", "message": "bad key"}}, TMSError, "UNAUTHORIZED"),
    ],
)
async def test_4xx_is_not_retried(status, body, exc_type, code):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, json=body)

    with pytest.raises(exc_type) as exc:
        await use(handler).reattempt("DLV1", "2026-12-30", "morning", None, idempotency_key="k1")
    assert len(calls) == 1
    assert exc.value.code == code and exc.value.status == status
    assert not isinstance(exc.value, TMSUnavailable)


async def test_429_drains_bucket_and_honours_retry_after(clock):
    seen_at = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_at.append(clock.now)
        if len(seen_at) == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, json={"error": {"code": "RATE_LIMITED"}})
        return httpx.Response(200, json=shipment())

    client = use(handler)
    await client.get_shipment("DLV1")
    assert len(seen_at) == 2
    assert seen_at[1] - seen_at[0] >= 7.0
    # The 429 blocked the limiter until Retry-After passed; the retry went out only then.
    assert tms.rate_limiter(API_KEY).blocked_until == pytest.approx(seen_at[0] + 7.0)


async def test_deadline_bounds_a_logical_call(clock, monkeypatch):
    monkeypatch.setattr(settings, "tms_call_deadline_seconds", 5.0)
    monkeypatch.setattr(settings, "tms_max_retries", 50)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "3"})

    with pytest.raises(TMSUnavailable) as exc:
        await use(handler).get_shipment("DLV1")
    assert exc.value.code == "RATE_LIMITED"
    assert len(calls) == 2  # t=0 and t=3; the next Retry-After window ends past the 5 s deadline
    assert clock.now - 1000.0 <= 5.0


# ---------------------------------------------------------------------------
# Writes and idempotency
# ---------------------------------------------------------------------------

async def test_write_sends_same_idempotency_key_on_every_retry():
    calls = []
    committed = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        key = request.headers.get("idempotency-key")
        if committed and key == committed[0]:
            return httpx.Response(200, headers={"idempotent-replay": "true"},
                                  json={"awb": "DLV1", "status": "REATTEMPT_SCHEDULED"})
        committed.append(key)
        return httpx.Response(500)  # committed, but the response is lost

    result = await use(handler).reattempt("DLV1", "2026-12-23", "evening", "customer asked",
                                          idempotency_key="ndr:t:DLV1:reattempt:abc")
    assert {c.headers["idempotency-key"] for c in calls} == {"ndr:t:DLV1:reattempt:abc"}
    assert len(calls) == 2 and len(committed) == 1
    assert result["_replayed"] is True
    assert json.loads(calls[0].content) == {"date": "2026-12-23", "slot": "evening", "note": "customer asked"}


@pytest.mark.parametrize(
    ("method", "args", "path", "body"),
    [
        ("update_address", ("L1", "SBI ATM", "Pune", "411021"), "/v1/shipments/DLV1/address",
         {"line1": "L1", "landmark": "SBI ATM", "city": "Pune", "pincode": "411021"}),
        ("set_payment_mode", ("prepaid",), "/v1/shipments/DLV1/payment-mode", {"mode": "prepaid"}),
        ("rto", ("never ordered",), "/v1/shipments/DLV1/rto", {"reason": "never ordered"}),
        ("opt_out", (), "/v1/shipments/DLV1/opt-out", {}),
    ],
)
async def test_write_endpoints(method, args, path, body):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"awb": "DLV1"})

    result = await getattr(use(handler), method)("DLV1", *args, idempotency_key="k")
    assert result == {"awb": "DLV1", "_replayed": False}
    assert calls[0].method == "POST" and calls[0].url.path == path
    assert json.loads(calls[0].content) == body
    assert calls[0].headers["idempotency-key"] == "k"


async def test_write_without_key_is_refused():
    client = use(lambda r: httpx.Response(200, json={}))
    with pytest.raises(ValueError):
        await client.opt_out("DLV1", idempotency_key="")


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------

def _feed(total_pages: int, per_page: int = 2):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        page = int(request.url.params["page"])
        data = [{"ndr_id": f"N{page}-{i}", "awb": f"A{page}-{i}"} for i in range(per_page)]
        nxt = page + 1 if page < total_pages else None
        return httpx.Response(200, json={"data": data, "page": page, "per_page": per_page,
                                         "total": total_pages * per_page, "next_page": nxt})

    return handler, requests


async def test_list_ndrs_follows_next_page_until_null():
    handler, requests = _feed(3)
    ids = [n["ndr_id"] async for n in use(handler).list_ndrs(status="open", per_page=2)]
    assert ids == ["N1-0", "N1-1", "N2-0", "N2-1", "N3-0", "N3-1"]
    assert [r.url.params["page"] for r in requests] == ["1", "2", "3"]
    assert requests[0].url.params["status"] == "open" and requests[0].url.params["per_page"] == "2"


async def test_list_ndrs_respects_max_pages_and_start_page():
    handler, requests = _feed(5)
    ids = [n["ndr_id"] async for n in use(handler).list_ndrs(start_page=2, max_pages=2, per_page=2)]
    assert ids == ["N2-0", "N2-1", "N3-0", "N3-1"]
    assert len(requests) == 2


async def test_get_ndr_by_awb():
    def handler(request: httpx.Request) -> httpx.Response:
        awb = request.url.params["awb"]
        data = [{"ndr_id": "N1", "awb": awb}] if awb == "DLV1" else []
        return httpx.Response(200, json={"data": data, "page": 1, "per_page": 50, "total": len(data),
                                         "next_page": None})

    client = use(handler)
    assert (await client.get_ndr("DLV1"))["ndr_id"] == "N1"
    assert await client.get_ndr("NOPE") is None


async def test_check_pincode_is_cached(clock):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"pincode": "411021", "valid": True, "serviceable": True})

    client = use(handler)
    assert (await client.check_pincode("411021"))["serviceable"] is True
    assert (await client.check_pincode(" 411021 "))["serviceable"] is True
    assert len(calls) == 1
    clock.now += tms.PINCODE_CACHE_TTL_SECONDS + 1
    await client.check_pincode("411021")
    assert len(calls) == 2


async def test_create_tenant_sends_no_authorization():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(201, json={"tenant_id": "t1", "api_key": "k1", "ndr_events": 2000})

    set_transport(httpx.MockTransport(handler))
    result = await create_tenant("team")
    assert result["api_key"] == "k1"
    assert "authorization" not in calls[0].headers
    assert calls[0].url.path == "/v1/sandbox/tenants" and json.loads(calls[0].content) == {"name": "team"}


async def test_api_key_is_never_logged(caplog):
    caplog.set_level(logging.DEBUG)
    n = []

    def handler(request: httpx.Request) -> httpx.Response:
        n.append(1)
        return httpx.Response(500) if len(n) == 1 else httpx.Response(200, json=shipment())

    await use(handler).get_shipment("DLV1")
    assert caplog.records
    assert all(API_KEY not in r.getMessage() for r in caplog.records)
    assert any(db.tenant_of(API_KEY) in r.getMessage() for r in caplog.records)


def test_get_client_is_cached_per_key_and_reset_by_set_transport():
    set_transport(httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    a = get_client(API_KEY)
    assert get_client(API_KEY) is a
    assert get_client("other") is not a
    set_transport(httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    assert get_client(API_KEY) is not a


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------

async def test_limiter_caps_throughput_per_sliding_minute(clock):
    bucket = TokenBucket(6)  # at most 6 in any 60 s window (the TMS counts a sliding minute)
    stamps = []
    for _ in range(13):
        await bucket.acquire("high")
        stamps.append(clock.now - 1000.0)
    assert stamps == [0.0] * 6 + [pytest.approx(60.0)] * 6 + [pytest.approx(120.0)]
    # never more than 6 inside any 60 s window
    assert all(sum(1 for t in stamps if start <= t < start + 60) <= 6 for start in stamps)


async def test_limiter_never_exceeds_the_tms_window_under_concurrency(clock):
    bucket = TokenBucket(30)
    stamps: list[float] = []

    async def one() -> None:
        await bucket.acquire("high")
        stamps.append(clock.now - 1000.0)

    await asyncio.gather(*[one() for _ in range(100)])
    assert sum(1 for t in stamps if t < 60) == 30


async def test_low_priority_keeps_a_quarter_in_reserve(clock):
    bucket = TokenBucket(8)  # reserve = 2 tokens; low needs 3 available
    for _ in range(6):
        await bucket.acquire("high")
    assert clock.now == 1000.0  # 2 tokens left
    await bucket.acquire("high")  # high priority may dip into the reserve
    assert clock.now == 1000.0
    await bucket.acquire("low")  # 1 slot left: low waits until the window has 3 free (the first ones expire)
    assert clock.now - 1000.0 == pytest.approx(60.0)


async def test_bucket_wait_past_deadline_raises(clock):
    bucket = TokenBucket(1)
    await bucket.acquire("high")
    with pytest.raises(TMSUnavailable) as exc:
        await bucket.acquire("high", deadline=clock.now + 10)
    assert exc.value.code == "RATE_LIMITED"


async def test_client_calls_share_the_per_key_limit(clock, monkeypatch):
    monkeypatch.setattr(settings, "tms_rate_limit_per_min", 3)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(clock.now)
        return httpx.Response(200, json=shipment())

    set_transport(httpx.MockTransport(handler))
    for _ in range(5):
        await get_client(API_KEY).get_shipment("DLV1")
    assert calls[:3] == [1000.0] * 3
    assert calls[3] == pytest.approx(1060.0) and calls[4] == pytest.approx(1060.0)


async def test_limiter_follows_a_changed_rate_setting(monkeypatch):
    first = tms.rate_limiter("k-change")
    monkeypatch.setattr(settings, "tms_rate_limit_per_min", 10)
    assert tms.rate_limiter("k-change") is not first and tms.rate_limiter("k-change").limit == 10


async def test_deadline_scope_caps_every_call_inside_it(clock, monkeypatch):
    monkeypatch.setattr(settings, "tms_max_retries", 50)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(clock.now)
        return httpx.Response(503, json={"error": {"code": "DOWN"}})

    client = use(handler)
    with tms.deadline_scope(3.0):
        with pytest.raises(TMSUnavailable) as exc:
            await client.get_shipment("DLV1")
    assert clock.now - 1000.0 <= 3.0
    assert exc.value.maybe_committed  # a 5xx may have been processed
    assert tms.remaining_budget() is None


async def test_429s_only_are_known_not_committed(clock, monkeypatch):
    monkeypatch.setattr(settings, "tms_max_retries", 2)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "1"}, json={"error": {"code": "RATE_LIMITED"}})

    with pytest.raises(TMSUnavailable) as exc:
        await use(handler).reattempt("DLV1", "2026-12-23", "morning", None, idempotency_key="k")
    assert exc.value.code == "RATE_LIMITED" and not exc.value.maybe_committed


async def test_exhausted_budget_sends_nothing(clock):
    calls = []
    client = use(lambda r: calls.append(r) or httpx.Response(200, json=shipment()))
    with tms.deadline_scope(0.0):
        with pytest.raises(TMSUnavailable) as exc:
            await client.reattempt("DLV1", "2026-12-23", "morning", None, idempotency_key="k")
    assert calls == [] and exc.value.code == "DEADLINE" and not exc.value.maybe_committed
