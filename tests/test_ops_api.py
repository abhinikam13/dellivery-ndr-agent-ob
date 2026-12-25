"""Ops console API (app/api/ops.py) against a minimal app with only the ops router.

The engine, TMS client and ingestion modules are replaced with in-memory fakes
in ``sys.modules`` so these tests neither touch the live TMS nor depend on the
other modules' implementations.
"""
from __future__ import annotations

import asyncio
import json
import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import db
from app.api import ops
from app.config import settings

API_KEY = "sandbox-key-123"
TENANT = db.tenant_of(API_KEY)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

@dataclass
class FakeWritebackResult:
    ok: bool
    status: str
    error_code: str | None
    message: str | None
    response: dict | None
    replayed: bool = False


class FakeTMSError(Exception):
    def __init__(self, message: str, *, status: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.message, self.status, self.code, self.retryable = message, status, code, False


class FakeTMSNotFound(FakeTMSError):
    pass


class FakeTMSUnavailable(FakeTMSError):
    pass


class FakeClient:
    def __init__(self, behaviour: dict[str, Any]) -> None:
        self.behaviour = behaviour
        self.calls: list[tuple] = []

    async def get_shipment(self, awb: str, *, priority: str = "high") -> dict:
        self.calls.append(("get_shipment", awb))
        self.behaviour.setdefault("shipment_priorities", []).append(priority)
        outcome = self.behaviour.get("shipment")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome or {"awb": awb, "status": "NDR", "timeline": [{"at": "x", "event": "NDR", "detail": ""}]}

    async def create_sandbox_ndr(self, reason_code: str, language: str, customer_name: str) -> dict:
        self.calls.append(("create_sandbox_ndr", reason_code, language, customer_name))
        return make_ndr("DLVSIM0001", reason=reason_code, name=customer_name)

    async def check_pincode(self, pincode: str) -> dict:
        self.calls.append(("check_pincode", pincode))
        outcome = self.behaviour.get("pincode")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome or {"pincode": pincode, "valid": True, "serviceable": pincode != "560001"}


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    calls: list[tuple] = []
    behaviour: dict[str, Any] = {}
    clients: dict[str, FakeClient] = {}

    client_mod = types.ModuleType("app.tms.client")
    client_mod.TMSError, client_mod.TMSNotFound, client_mod.TMSUnavailable = (
        FakeTMSError, FakeTMSNotFound, FakeTMSUnavailable)
    client_mod.get_client = lambda key: clients.setdefault(key, FakeClient(behaviour))

    engine_mod = types.ModuleType("app.agent.engine")

    async def takeover(cid: str, agent: str) -> dict:
        calls.append(("takeover", cid, agent))
        return db.update_conversation(cid, mode="human", assigned_to=agent)

    async def release(cid: str, agent: str) -> dict:
        calls.append(("release", cid, agent))
        return db.update_conversation(cid, mode="bot", assigned_to=None)

    async def agent_send(cid: str, agent: str, text: str) -> dict:
        calls.append(("agent_send", cid, agent, text))
        if db.get_conversation(cid)["mode"] != "human":
            raise ValueError("take over the conversation first")
        return db.add_message(cid, "agent", text, {"agent": agent})

    async def ops_action(cid: str, agent: str, action: str, payload: dict) -> FakeWritebackResult:
        calls.append(("ops_action", cid, agent, action, payload))
        if payload.get("pincode") == "999999":
            return FakeWritebackResult(False, "rejected", "NOT_SERVICEABLE", "pincode not serviceable", None)
        return FakeWritebackResult(True, "succeeded", None, None, {"status": "REATTEMPT_SCHEDULED"})

    async def start_conversation(ndr: dict, api_key: str, *, channel: str = "web") -> dict:
        calls.append(("start_conversation", ndr["awb"], channel))
        conv = db.create_conversation(ndr=ndr, tenant=db.tenant_of(api_key), channel=channel, language="en")
        return {"conversation": conv, "messages": []}

    for fn in (takeover, release, agent_send, ops_action, start_conversation):
        setattr(engine_mod, fn.__name__, fn)

    ingest_mod = types.ModuleType("app.tms.ingest")

    async def ingest_ndr(ndr: dict, api_key: str, source: str) -> str | None:
        calls.append(("ingest_ndr", ndr["awb"], source))
        db.upsert_ndr(ndr, db.tenant_of(api_key), source)
        if behaviour.get("auto_contact", True):
            return (await start_conversation(ndr, api_key))["conversation"]["id"]
        return None

    async def poll_once(api_key: str) -> int:
        calls.append(("poll_once", api_key))
        if behaviour.get("poll_error"):
            raise FakeTMSUnavailable("TMS returned 500 too many times")
        return 3

    ingest_mod.ingest_ndr, ingest_mod.poll_once = ingest_ndr, poll_once

    monkeypatch.setitem(sys.modules, "app.tms.client", client_mod)
    monkeypatch.setitem(sys.modules, "app.agent.engine", engine_mod)
    monkeypatch.setitem(sys.modules, "app.tms.ingest", ingest_mod)
    return types.SimpleNamespace(calls=calls, behaviour=behaviour, clients=clients)


# ---------------------------------------------------------------------------
# App + seed data
# ---------------------------------------------------------------------------

def make_ndr(awb: str, *, reason: str = "CUSTOMER_NOT_REACHABLE", brand: str = "Plum",
             name: str = "Kavya Sharma", phone: str = "9167021521") -> dict:
    return {
        "ndr_id": f"NDR-{awb}", "awb": awb, "brand": brand, "reason_code": reason,
        "courier_remark": "Phone switched off", "attempt_no": 1, "attempted_at": "2026-12-21T10:00:00Z",
        "payment_mode": "COD", "cod_amount": 399,
        "customer": {"name": name, "phone": phone, "preferred_language": None},
        "address": {"line1": "108, Civil Lines", "city": "Mumbai", "pincode": "400013"},
        "items": [{"sku": "SKU1", "name": "Kurta", "qty": 1}],
    }


def seed(awb: str, *, language: str = "en", **ndr_kw: Any) -> dict:
    ndr = make_ndr(awb, **ndr_kw)
    db.upsert_ndr(ndr, TENANT, "poll")
    conv = db.create_conversation(ndr=ndr, tenant=TENANT, channel="web", language=language)
    db.add_message(conv["id"], "bot", f"Hi, about your {ndr['brand']} order")
    return conv


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db.init_db(":memory:")
    db.register_tenant(API_KEY)
    ops._shipment_cache.clear()
    monkeypatch.setattr(settings, "ops_token", "")
    monkeypatch.setattr(settings, "tms_api_key", API_KEY)
    app = FastAPI()
    app.include_router(ops.router)
    return TestClient(app)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def test_no_token_configured_means_open_access(client: TestClient) -> None:
    assert client.get("/api/ops/conversations").status_code == 200


def test_token_required_when_configured(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ops_token", "s3cret")
    assert client.get("/api/ops/metrics").status_code == 401
    assert client.get("/api/ops/metrics", headers={"X-Ops-Token": "wrong"}).status_code == 401
    assert client.get("/api/ops/metrics", headers={"X-Ops-Token": "s3cret"}).status_code == 200
    assert client.get("/api/ops/metrics?token=s3cret").status_code == 200
    assert client.post("/api/ops/poll").status_code == 401


# ---------------------------------------------------------------------------
# List + detail
# ---------------------------------------------------------------------------

def test_list_summaries_and_filters(client: TestClient) -> None:
    a = seed("DLVA1", brand="boAt", reason="ADDRESS_ISSUE", language="hi", name="Ravi Kumar Verma")
    b = seed("DLVB2", brand="Plum")
    seed("DLVC3", brand="Plum", language="ta")
    db.add_message(a["id"], "customer", "Address  galat hai.\n" + "x" * 300)
    db.update_conversation(b["id"], status="resolved", outcome="reattempt")

    body = client.get("/api/ops/conversations").json()
    assert body["total"] == 3 and len(body["items"]) == 3
    item = next(i for i in body["items"] if i["id"] == a["id"])
    assert item["customer_first_name"] == "Ravi"
    assert "phone" not in item and "Verma" not in json.dumps(item)
    assert item["last_message"]["sender"] == "customer"
    assert item["last_message"]["text"].startswith("Address galat hai. xxx")
    assert len(item["last_message"]["text"]) == ops.PREVIEW_CHARS
    assert item["minutes_waiting"] == 0

    def ids(query: str) -> set[str]:
        return {i["id"] for i in client.get(f"/api/ops/conversations?{query}").json()["items"]}

    assert ids("brand=boAt") == {a["id"]}
    assert ids("reason_code=ADDRESS_ISSUE&language=hi") == {a["id"]}
    assert ids("status=resolved") == {b["id"]}
    assert ids("outcome=reattempt") == {b["id"]}
    assert ids("q=LVB") == {b["id"]}
    paged = client.get("/api/ops/conversations?limit=1&offset=1&brand=Plum").json()
    assert paged["total"] == 2 and len(paged["items"]) == 1
    assert client.get("/api/ops/conversations?limit=0").status_code == 422


def test_minutes_waiting_only_for_open_conversations(client: TestClient) -> None:
    conv = seed("DLVW1")
    db.add_message(conv["id"], "customer", "hello?")
    db.execute("UPDATE messages SET created_at='2020-01-01T00:00:00.000Z' WHERE sender='customer'")
    item = client.get("/api/ops/conversations").json()["items"][0]
    assert item["minutes_waiting"] > 0
    db.update_conversation(conv["id"], status="resolved")
    assert client.get("/api/ops/conversations").json()["items"][0]["minutes_waiting"] is None


def test_detail_masks_phone_and_includes_live_tms(client: TestClient, fakes) -> None:
    conv = seed("DLVD1", phone="9876543221")
    db.add_timeline("DLVD1", "CONVERSATION_STARTED", {}, conversation_id=conv["id"])
    db.upsert_writeback("ndr:t:DLVD1:reattempt:abc", awb="DLVD1", tenant=TENANT, conversation_id=conv["id"],
                        action="reattempt", payload={"date": "2026-12-23", "slot": "morning"}, status="succeeded")
    db.upsert_writeback("other-tenant-key", awb="DLVD1", tenant="someone-else", conversation_id=None,
                        action="rto", payload={}, status="succeeded")

    body = client.get(f"/api/ops/conversations/{conv['id']}").json()
    assert body["conversation"]["id"] == conv["id"]
    assert [m["sender"] for m in body["messages"]] == ["bot"]
    assert body["ndr"]["phone"] == "••••••••21"
    assert "raw" not in body["ndr"] and "9876543221" not in json.dumps(body)
    assert body["ndr"]["address"]["line1"] == "108, Civil Lines"
    assert [e["type"] for e in body["timeline"]] == ["CONVERSATION_STARTED"]
    assert [w["idempotency_key"] for w in body["writebacks"]] == ["ndr:t:DLVD1:reattempt:abc"]
    assert body["tms"]["status"] == "NDR"

    # the live lookup is cached briefly so console refreshes do not burn TMS rate limit
    client.get(f"/api/ops/conversations/{conv['id']}")
    assert fakes.clients[API_KEY].calls == [("get_shipment", "DLVD1")]
    # ...and it runs at low priority, leaving the reserved budget to customer write-backs
    assert fakes.behaviour["shipment_priorities"] == ["low"]
    assert "tms" not in client.get(f"/api/ops/conversations/{conv['id']}?include_tms=false").json()


def test_cached_tms_lookup_is_dropped_when_the_ledger_changes(client: TestClient, fakes) -> None:
    """A write by the bot or the customer (e.g. STOP) must show at once, not after the cache expires."""
    conv = seed("DLVC1")
    url = f"/api/ops/conversations/{conv['id']}"
    assert client.get(url).json()["tms"]["status"] == "NDR"
    client.get(url)  # cached
    calls = fakes.clients[API_KEY].calls
    assert calls == [("get_shipment", "DLVC1")]

    db.upsert_writeback("ndr:t:DLVC1:opt_out", awb="DLVC1", tenant=TENANT, conversation_id=conv["id"],
                        action="opt_out", payload={}, status="pending")
    fakes.behaviour["shipment"] = {"awb": "DLVC1", "status": "NDR", "opted_out": True, "timeline": []}
    assert client.get(url).json()["tms"]["opted_out"] is True
    assert len(calls) == 2

    # the same row moving to succeeded is a change too
    db.upsert_writeback("ndr:t:DLVC1:opt_out", awb="DLVC1", tenant=TENANT, conversation_id=conv["id"],
                        action="opt_out", payload={}, status="succeeded")
    client.get(url)
    assert len(calls) == 3
    client.get(url)  # nothing changed since: served from the cache
    assert len(calls) == 3

    # another tenant's ledger for the same AWB does not touch this tenant's entry
    db.upsert_writeback("other-tenant", awb="DLVC1", tenant="someone-else", conversation_id=None,
                        action="rto", payload={}, status="succeeded")
    client.get(url)
    assert len(calls) == 3


@pytest.mark.parametrize(("error", "expected"), [
    (FakeTMSUnavailable("gave up after retries"), "TMS unavailable: gave up after retries"),
    (FakeTMSNotFound("no such awb", status=404), "shipment not found in the TMS"),
])
def test_detail_degrades_gracefully_when_tms_fails(client: TestClient, fakes, error: Exception,
                                                   expected: str) -> None:
    fakes.behaviour["shipment"] = error
    conv = seed("DLVE1")
    body = client.get(f"/api/ops/conversations/{conv['id']}").json()
    assert body["tms"] == {"error": expected}
    assert body["conversation"]["id"] == conv["id"]


def test_detail_without_tenant_key(client: TestClient, fakes) -> None:
    ndr = make_ndr("DLVX1")
    conv = db.create_conversation(ndr=ndr, tenant="unknown-tenant", channel="web", language="en")
    body = client.get(f"/api/ops/conversations/{conv['id']}").json()
    assert "error" in body["tms"] and body["ndr"] is None


def test_unknown_conversation_is_404(client: TestClient, fakes) -> None:
    assert client.get("/api/ops/conversations/nope").status_code == 404
    assert client.post("/api/ops/conversations/nope/takeover", json={"agent": "fatima"}).status_code == 404
    assert fakes.calls == []


def test_timeline_endpoint(client: TestClient) -> None:
    db.add_timeline("DLVT1", "NDR_INGESTED", {"source": "poll"})
    body = client.get("/api/ops/timeline/DLVT1").json()
    assert body["awb"] == "DLVT1" and body["events"][0]["type"] == "NDR_INGESTED"
    assert body["writebacks"] == []


# ---------------------------------------------------------------------------
# Human takeover + actions (delegated to the engine)
# ---------------------------------------------------------------------------

def test_takeover_message_release_flow(client: TestClient, fakes) -> None:
    conv = seed("DLVH1")
    url = f"/api/ops/conversations/{conv['id']}"

    refused = client.post(f"{url}/messages", json={"agent": "fatima", "text": "Hello"})
    assert refused.status_code == 409 and "take over" in refused.json()["detail"]

    taken = client.post(f"{url}/takeover", json={"agent": "fatima"})
    assert taken.status_code == 200 and taken.json()["mode"] == "human"
    sent = client.post(f"{url}/messages", json={"agent": "fatima", "text": "Hello, Fatima here"})
    assert sent.status_code == 200 and sent.json()["sender"] == "agent"
    released = client.post(f"{url}/release", json={"agent": "fatima"})
    assert released.json()["mode"] == "bot"

    assert [c[0] for c in fakes.calls] == ["agent_send", "takeover", "agent_send", "release"]
    assert fakes.calls[1] == ("takeover", conv["id"], "fatima")


def test_takeover_refused_when_the_customer_opted_out(client: TestClient, fakes) -> None:
    stopped = seed("DLVH2")
    db.update_conversation(stopped["id"], status="opted_out", state="CLOSED", outcome="opt_out")
    elsewhere = seed("DLVH3")              # same phone: STOP on another parcel silences this one too
    db.add_optout("9167021521", "DLVH2", TENANT)

    for conv in (stopped, elsewhere):
        refused = client.post(f"/api/ops/conversations/{conv['id']}/takeover", json={"agent": "fatima"})
        assert refused.status_code == 409 and "opted out" in refused.json()["detail"]
    assert [c for c in fakes.calls if c[0] == "takeover"] == []

    # handing a conversation back is still allowed
    db.update_conversation(elsewhere["id"], mode="human", assigned_to="fatima")
    assert client.post(f"/api/ops/conversations/{elsewhere['id']}/release", json={"agent": "fatima"}).status_code == 200


def test_pincode_check(client: TestClient, fakes) -> None:
    conv = seed("DLVP1")
    url = f"/api/ops/conversations/{conv['id']}/pincodes"
    assert client.get(f"{url}/560038").json() == {"pincode": "560038", "valid": True, "serviceable": True}
    assert client.get(f"{url}/560001").json() == {"pincode": "560001", "valid": True, "serviceable": False}
    assert client.get(f"{url}/56001").status_code == 422
    assert client.get(f"{url}/abcdef").status_code == 422
    assert client.get("/api/ops/conversations/nope/pincodes/560038").status_code == 404

    fakes.behaviour["pincode"] = FakeTMSNotFound("unknown pincode", status=404)
    assert client.get(f"{url}/123456").json() == {"pincode": "123456", "valid": False, "serviceable": False}
    fakes.behaviour["pincode"] = FakeTMSUnavailable("gave up after retries")
    failed = client.get(f"{url}/123457")
    assert failed.status_code == 502 and "gave up" in failed.json()["detail"]
    assert ("check_pincode", "560038") in fakes.clients[API_KEY].calls


def test_body_validation(client: TestClient, fakes) -> None:
    conv = seed("DLVV1")
    url = f"/api/ops/conversations/{conv['id']}"
    assert client.post(f"{url}/takeover", json={}).status_code == 422
    assert client.post(f"{url}/messages", json={"agent": "a", "text": ""}).status_code == 422
    assert client.post(f"{url}/actions", json={"agent": "a", "action": "refund", "payload": {}}).status_code == 422
    assert fakes.calls == []


def test_ops_action_returns_writeback_result(client: TestClient, fakes) -> None:
    conv = seed("DLVO1")
    url = f"/api/ops/conversations/{conv['id']}/actions"
    ok = client.post(url, json={"agent": "fatima", "action": "reattempt",
                                "payload": {"date": "2026-12-23", "slot": "evening"}}).json()
    assert ok["result"] == {"ok": True, "status": "succeeded", "error_code": None, "message": None,
                            "response": {"status": "REATTEMPT_SCHEDULED"}, "replayed": False}
    assert ok["conversation"]["id"] == conv["id"]
    assert fakes.calls[-1] == ("ops_action", conv["id"], "fatima", "reattempt",
                               {"date": "2026-12-23", "slot": "evening"})

    rejected = client.post(url, json={"agent": "fatima", "action": "address",
                                      "payload": {"line1": "Flat 1", "landmark": "ATM", "pincode": "999999"}})
    assert rejected.status_code == 200
    assert rejected.json()["result"]["error_code"] == "NOT_SERVICEABLE"


# ---------------------------------------------------------------------------
# Metrics, brands, sandbox helpers
# ---------------------------------------------------------------------------

def test_metrics_endpoint_with_filters(client: TestClient) -> None:
    seed("DLVM1", brand="boAt")
    seed("DLVM2", brand="Plum")
    assert client.get("/api/ops/metrics").json()["contacted"] == 2
    assert client.get("/api/ops/metrics?brand=boAt").json()["contacted"] == 1


def test_brands_endpoint(client: TestClient) -> None:
    body = client.get("/api/ops/brands").json()
    assert body["default"]["name"] == "default"
    assert {b["name"] for b in body["items"]} >= {"boAt", "Wakefit", "The Souled Store"}


def test_simulate_creates_sandbox_ndr_and_returns_chat_url(client: TestClient, fakes) -> None:
    resp = client.post("/api/ops/simulate", json={"reason_code": "COD_NOT_READY", "language": "hi",
                                                  "customer_name": "Asha"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["awb"] == "DLVSIM0001"
    assert body["chat_url"] == f"/chat/{body['conversation_id']}"
    assert db.get_conversation(body["conversation_id"]) is not None
    assert fakes.clients[API_KEY].calls == [("create_sandbox_ndr", "COD_NOT_READY", "hi", "Asha")]
    assert ("ingest_ndr", "DLVSIM0001", "sandbox") in fakes.calls


def test_simulate_gives_each_customer_their_own_demo_phone(client: TestClient, fakes) -> None:
    # The sandbox returns the same placeholder phone for every simulated NDR. A STOP from
    # that number elsewhere must not silence a freshly simulated customer.
    db.add_optout("9167021521", "DLVOTHER1", TENANT)
    body = client.post("/api/ops/simulate", json={"reason_code": "COD_NOT_READY"}).json()
    phone = db.get_ndr_by_awb("DLVSIM0001", TENANT)["phone"]
    assert phone == ops._demo_phone("DLVSIM0001") != "9167021521"
    assert len(phone) == 10 and phone.isdigit()
    assert not db.is_opted_out(phone, TENANT)
    detail = client.get(f"/api/ops/conversations/{body['conversation_id']}?include_tms=false").json()
    assert detail["conversation"]["suppressed"] is False
    assert ops._demo_phone("DLVSIM0001") != ops._demo_phone("DLVSIM0002")


def test_detail_says_where_the_customer_opted_out(client: TestClient) -> None:
    first, second = seed("DLVOPT1"), seed("DLVOPT2")   # same customer phone, two parcels
    untouched = seed("DLVOPT3", phone="9000000001")
    db.add_optout("9167021521", "DLVOPT1", TENANT)

    def optout(conv: dict) -> dict | None:
        return client.get(f"/api/ops/conversations/{conv['id']}?include_tms=false").json()["conversation"]["optout"]

    here, elsewhere = optout(first), optout(second)
    assert here["awb"] == "DLVOPT1" and here["here"] is True and here["at"]
    assert elsewhere["awb"] == "DLVOPT1" and elsewhere["here"] is False
    assert optout(untouched) is None
    assert "phone" not in here


def test_simulate_starts_conversation_when_ingest_did_not(client: TestClient, fakes) -> None:
    fakes.behaviour["auto_contact"] = False
    body = client.post("/api/ops/simulate", json={"reason_code": "ADDRESS_ISSUE"}).json()
    assert ("start_conversation", "DLVSIM0001", "web") in fakes.calls
    assert db.get_conversation(body["conversation_id"])["awb"] == "DLVSIM0001"


def test_simulate_and_poll_need_a_tms_key(client: TestClient, fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "tms_api_key", "")
    assert client.post("/api/ops/simulate", json={}).status_code == 503
    assert client.post("/api/ops/poll").status_code == 503
    assert client.post("/api/ops/simulate", json={"reason_code": "LOST"}).status_code == 422


def test_poll(client: TestClient, fakes) -> None:
    assert client.post("/api/ops/poll").json() == {"new_ndrs": 3}
    fakes.behaviour["poll_error"] = True
    failed = client.post("/api/ops/poll")
    assert failed.status_code == 502 and "500" in failed.json()["detail"]


# ---------------------------------------------------------------------------
# Live stream
# ---------------------------------------------------------------------------

def test_change_version_moves_on_any_change(client: TestClient) -> None:
    v0 = ops.change_version()
    conv = seed("DLVS1")
    v1 = ops.change_version()
    db.add_timeline("DLVS1", "PINCODE_CHECKED", {}, conversation_id=conv["id"])
    assert len({v0, v1, ops.change_version()}) == 3


async def test_change_events_emit_versions_and_heartbeats(client: TestClient,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ops, "STREAM_CHECK_SECONDS", 0)
    monkeypatch.setattr(ops, "STREAM_HEARTBEAT_SECONDS", 0)
    checks = {"n": 0}

    async def is_disconnected() -> bool:
        checks["n"] += 1
        if checks["n"] == 2:
            seed("DLVS2")  # a change between the first and second check
        return checks["n"] > 3

    frames = [frame async for frame in ops.change_events(is_disconnected)]
    assert frames[0] == "retry: 3000\n\n"
    data = [json.loads(f.removeprefix("data: ")) for f in frames if f.startswith("data: ")]
    assert len(data) == 2 and data[0]["version"] != data[1]["version"]
    assert frames[-1] == ": heartbeat\n\n"


def test_stream_endpoint_is_registered_as_sse(client: TestClient) -> None:
    route = next(r for r in ops.router.routes if getattr(r, "path", "") == "/api/ops/stream")
    assert "GET" in route.methods
    response = asyncio.run(route.endpoint(types.SimpleNamespace(is_disconnected=None)))
    assert response.media_type == "text/event-stream"
    assert response.headers["cache-control"] == "no-cache"


# ---------------------------------------------------------------------------
# End to end: real engine, write-back and TMS client against the in-process fake TMS
# ---------------------------------------------------------------------------

def test_desk_flow_end_to_end(fake_tms, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate → take over → agent message → re-attempt (twice: replayed, not double-booked) → KPIs."""
    pytest.importorskip("app.agent.engine")  # needs the full agent stack
    from tests.conftest import API_KEY as ENGINE_KEY

    monkeypatch.setattr(settings, "tms_api_key", ENGINE_KEY)
    ops._shipment_cache.clear()
    app = FastAPI()
    app.include_router(ops.router)
    api = TestClient(app)

    created = api.post("/api/ops/simulate", json={"reason_code": "CUSTOMER_NOT_REACHABLE", "language": "en",
                                                  "customer_name": "Asha Verma"}).json()
    cid, awb = created["conversation_id"], created["awb"]
    url = f"/api/ops/conversations/{cid}"
    assert db.get_conversation(cid)["outbound_messages"] >= 1  # the greeting went out

    assert api.post(f"{url}/takeover", json={"agent": "fatima"}).json()["mode"] == "human"
    assert api.post(f"{url}/messages", json={"agent": "fatima", "text": "Hi, Fatima from Dellivery"}).status_code == 200

    detail = api.get(url).json()
    assert detail["tms"]["awb"] == awb and detail["tms"]["status"] == "NDR"
    phone = db.get_ndr_by_awb(awb)["phone"]
    assert detail["ndr"]["phone"] == "•" * (len(phone) - 2) + phone[-2:]
    assert phone not in json.dumps(detail["ndr"])
    assert detail["messages"][-1]["sender"] == "agent"

    action = {"agent": "fatima", "action": "reattempt", "payload": {"date": "2026-12-23", "slot": "evening"}}
    first = api.post(f"{url}/actions", json=action).json()
    assert first["result"]["ok"] is True and first["conversation"]["outcome"] == "reattempt"
    again = api.post(f"{url}/actions", json=action).json()
    assert again["result"]["ok"] is True and again["result"]["replayed"] is True
    assert fake_tms.shipment(awb)["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}
    assert fake_tms.count_events(awb, "REATTEMPT_SCHEDULED") == 1

    detail = api.get(url).json()
    assert [w["status"] for w in detail["writebacks"]] == ["succeeded"]
    assert detail["tms"]["status"] == "REATTEMPT_SCHEDULED"  # the action invalidated the cached lookup

    metrics = api.get("/api/ops/metrics").json()
    assert (metrics["rescued"], metrics["contacted"]) == (1, 1)
    listed = api.get("/api/ops/conversations?outcome=reattempt").json()
    assert [i["id"] for i in listed["items"]] == [cid]
