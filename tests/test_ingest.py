"""Ingestion: dedupe + contact rules, the paginated poller's cursor, webhook registration and route."""
from __future__ import annotations

import asyncio
import json
import sys
import types

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.agent
from app import db
from app.api.webhook import router
from app.config import settings
from app.tms import ingest
from app.tms.client import set_transport

API_KEY = "sk_ingest_test"


def make_ndr(i: int = 1, phone: str = "9000000001") -> dict:
    return {"ndr_id": f"NDR{i:05d}", "awb": f"DLVX{i:06d}", "brand": "boAt", "reason_code": "CUSTOMER_NOT_REACHABLE",
            "payment_mode": "COD", "cod_amount": 499,
            "customer": {"name": "Asha", "phone": phone, "preferred_language": None},
            "address": {"line1": "12 MG Road", "city": "Pune", "pincode": "411001"}, "items": []}


class FakeEngine(types.ModuleType):
    """Stands in for app.agent.engine; records start_conversation calls."""

    def __init__(self) -> None:
        super().__init__("app.agent.engine")
        self.started: list[tuple[str, str, str]] = []
        self.fail_for: set[str] = set()

    async def start_conversation(self, ndr: dict, api_key: str, *, channel: str = "web") -> dict:
        if ndr["awb"] in self.fail_for:
            raise RuntimeError("engine blew up")
        conv = db.create_conversation(ndr=ndr, tenant=db.tenant_of(api_key), channel=channel, language="en")
        self.started.append((ndr["awb"], api_key, channel))
        return {"conversation": conv, "messages": []}


@pytest.fixture
def engine(monkeypatch) -> FakeEngine:
    db.init_db(":memory:")
    monkeypatch.setattr(settings, "auto_contact", True)
    monkeypatch.setattr(settings, "tms_backoff_base_seconds", 0.0005)
    monkeypatch.setattr(settings, "tms_backoff_cap_seconds", 0.002)
    monkeypatch.setattr(settings, "tms_rate_limit_per_min", 10_000)
    fake = FakeEngine()
    monkeypatch.setitem(sys.modules, "app.agent.engine", fake)
    monkeypatch.setattr(app.agent, "engine", fake, raising=False)
    yield fake
    set_transport(None)


# ---------------------------------------------------------------------------
# ingest_ndr
# ---------------------------------------------------------------------------

async def test_new_ndr_starts_one_conversation(engine):
    ndr = make_ndr()
    conv_id = await ingest.ingest_ndr(ndr, API_KEY, "poll")
    assert conv_id and db.get_conversation(conv_id)["awb"] == ndr["awb"]
    assert engine.started == [(ndr["awb"], API_KEY, "web")]
    assert db.get_ndr(ndr["ndr_id"])["source"] == "poll"
    assert [e["type"] for e in db.list_timeline(awb=ndr["awb"])] == ["NDR_INGESTED"]
    assert db.api_key_for_tenant(db.tenant_of(API_KEY)) == API_KEY


async def test_duplicate_ndr_is_ignored(engine):
    await ingest.ingest_ndr(make_ndr(), API_KEY, "webhook")
    assert await ingest.ingest_ndr(make_ndr(), API_KEY, "poll") is None
    assert len(engine.started) == 1
    assert len(db.list_timeline(awb=make_ndr()["awb"])) == 1


async def test_opted_out_customer_is_not_contacted(engine):
    db.add_optout("+91 90000 00001", "DLVOLD", db.tenant_of(API_KEY))
    assert await ingest.ingest_ndr(make_ndr(phone="9000000001"), API_KEY, "poll") is None
    assert engine.started == []
    assert db.get_ndr(make_ndr()["ndr_id"]) is not None


async def test_auto_contact_off_only_stores(engine, monkeypatch):
    monkeypatch.setattr(settings, "auto_contact", False)
    assert await ingest.ingest_ndr(make_ndr(), API_KEY, "poll") is None
    assert engine.started == [] and db.get_ndr(make_ndr()["ndr_id"]) is not None


async def test_active_conversation_for_awb_is_not_duplicated(engine):
    first = make_ndr(1)
    await ingest.ingest_ndr(first, API_KEY, "poll")
    second_attempt = {**first, "ndr_id": "NDR99999", "attempt_no": 2}
    assert await ingest.ingest_ndr(second_attempt, API_KEY, "poll") is None
    assert len(engine.started) == 1


async def test_ndr_without_ids_is_rejected(engine):
    with pytest.raises(ValueError):
        await ingest.ingest_ndr({"awb": "X"}, API_KEY, "webhook")


# ---------------------------------------------------------------------------
# poll_once
# ---------------------------------------------------------------------------

def feed(total_pages: int, per_page: int = 2):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        page = int(request.url.params["page"])
        data = [make_ndr(page * 100 + i, phone=f"98{page:04d}{i:04d}") for i in range(per_page)] \
            if page <= total_pages else []
        nxt = page + 1 if page < total_pages else None
        return httpx.Response(200, json={"data": data, "page": page, "per_page": per_page,
                                         "total": total_pages * per_page, "next_page": nxt})

    set_transport(httpx.MockTransport(handler))
    return requests


async def test_poll_walks_pages_with_a_cursor_then_wraps(engine, monkeypatch):
    monkeypatch.setattr(settings, "poll_max_pages", 2)
    requests = feed(5)
    assert await ingest.poll_once(API_KEY) == 4   # pages 1-2
    assert await ingest.poll_once(API_KEY) == 4   # pages 3-4
    assert await ingest.poll_once(API_KEY) == 2   # page 5, end of feed -> cursor wraps
    assert await ingest.poll_once(API_KEY) == 0   # pages 1-2 again, all known
    assert [r.url.params["page"] for r in requests] == ["1", "2", "3", "4", "5", "1", "2"]
    assert all(r.url.params["status"] == "open" for r in requests)
    assert len(engine.started) == 10


async def test_poll_cursor_past_the_end_wraps(engine, monkeypatch):
    monkeypatch.setattr(settings, "poll_max_pages", 3)
    feed(2)
    db.kv_set(f"poll_cursor:{db.tenant_of(API_KEY)}", "7")  # feed shrank since the last cycle
    assert await ingest.poll_once(API_KEY) == 0
    assert await ingest.poll_once(API_KEY) == 4


async def test_poll_survives_one_failed_contact(engine, monkeypatch):
    monkeypatch.setattr(settings, "poll_max_pages", 1)
    feed(1)
    engine.fail_for = {make_ndr(100)["awb"]}
    assert await ingest.poll_once(API_KEY) == 1
    assert [s[0] for s in engine.started] == [make_ndr(101)["awb"]]


async def test_poll_loop_swallows_errors_until_cancelled(engine, monkeypatch):
    monkeypatch.setattr(settings, "tms_api_key", API_KEY)
    monkeypatch.setattr(settings, "public_base_url", "http://localhost:8000")
    cycles = []

    async def failing_poll(api_key: str) -> int:
        cycles.append(api_key)
        raise RuntimeError("TMS exploded")

    async def sleep(seconds: float) -> None:
        if len(cycles) >= 3:
            raise asyncio.CancelledError

    monkeypatch.setattr(ingest, "poll_once", failing_poll)
    monkeypatch.setattr(ingest.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await ingest.poll_loop()
    assert cycles == [API_KEY] * 3


# ---------------------------------------------------------------------------
# Webhook registration
# ---------------------------------------------------------------------------

async def test_webhook_not_registered_for_local_url(engine, monkeypatch):
    monkeypatch.setattr(settings, "public_base_url", "http://localhost:8000")
    calls = []
    set_transport(httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(200, json={})))
    await ingest.ensure_webhook_registered(API_KEY)
    assert calls == []


async def test_webhook_registered_once(engine, monkeypatch):
    monkeypatch.setattr(settings, "public_base_url", "https://rescue.example.com")
    calls = []
    set_transport(httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(201, json={"id": "wh1"})))
    await ingest.ensure_webhook_registered(API_KEY)
    await ingest.ensure_webhook_registered(API_KEY)
    assert len(calls) == 1
    assert calls[0].url.path == "/v1/webhooks"
    assert json.loads(calls[0].content) == {"url": "https://rescue.example.com/webhooks/tms"}


async def test_webhook_registration_failure_is_logged_not_raised(engine, monkeypatch):
    monkeypatch.setattr(settings, "public_base_url", "https://rescue.example.com")
    monkeypatch.setattr(settings, "tms_max_retries", 0)
    set_transport(httpx.MockTransport(lambda r: httpx.Response(500)))
    await ingest.ensure_webhook_registered(API_KEY)
    assert db.kv_get(f"webhook_registered:{db.tenant_of(API_KEY)}") is None


# ---------------------------------------------------------------------------
# POST /webhooks/tms
# ---------------------------------------------------------------------------

@pytest.fixture
def http(engine, monkeypatch) -> TestClient:
    monkeypatch.setattr(settings, "tms_api_key", API_KEY)
    api = FastAPI()
    api.include_router(router)
    return TestClient(api)


def test_webhook_envelope_starts_conversation(http, engine):
    resp = http.post("/webhooks/tms", json={"event": "ndr.created", "data": make_ndr()})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True and body["conversation_id"]
    assert db.get_ndr(make_ndr()["ndr_id"])["source"] == "webhook"


def test_webhook_bare_ndr_and_redelivery(http, engine):
    first = http.post("/webhooks/tms", json=make_ndr(2))
    again = http.post("/webhooks/tms", json=make_ndr(2))
    assert first.json()["conversation_id"] and again.json() == {"ok": True, "conversation_id": None}
    assert len(engine.started) == 1


def test_webhook_other_events_are_acknowledged(http, engine):
    resp = http.post("/webhooks/tms", json={"event": "shipment.updated", "data": {}})
    assert resp.status_code == 200 and resp.json()["ignored"] is True
    assert engine.started == []


@pytest.mark.parametrize("body", [
    b"not json",
    b"[1, 2]",
    json.dumps({"event": "ndr.created", "data": "x"}).encode(),
    json.dumps({"event": "ndr.created", "data": {"awb": "A1"}}).encode(),
    json.dumps({"ndr_id": "N1"}).encode(),
])
def test_webhook_malformed_is_400(http, body):
    resp = http.post("/webhooks/tms", content=body, headers={"content-type": "application/json"})
    assert resp.status_code == 400


def test_webhook_without_default_key_is_503(http, monkeypatch):
    monkeypatch.setattr(settings, "tms_api_key", "")
    assert http.post("/webhooks/tms", json=make_ndr()).status_code == 503
