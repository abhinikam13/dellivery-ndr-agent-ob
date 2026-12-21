"""Semantics of the canonical fake TMS (eval/fake_tms.py).

These pin down the live-sandbox behaviour every other module is tested
against: idempotent replay, double booking with fresh keys, the re-attempt
window, pincode validation, pagination, lost responses and rate limiting.
The last section checks the evaluation harness's scoring (eval/run_eval.py)
against the same fake.
"""
from __future__ import annotations

import sys
import types
from datetime import date

import httpx
import pytest

from app import db
from eval import run_eval
from eval.fake_tms import FakeTMS, load_ndrs

TODAY = date(2026, 12, 22)  # Tuesday; 2026-12-27 is a Sunday
KEY = "sk_test"


def _ndr(awb: str, reason: str = "CUSTOMER_NOT_REACHABLE", **extra: object) -> dict:
    ndr = {
        "ndr_id": f"NDR-{awb}",
        "awb": awb,
        "brand": "Plum",
        "reason_code": reason,
        "courier_remark": "Phone switched off",
        "attempt_no": 1,
        "attempted_at": "2026-12-21T10:00:00.000Z",
        "payment_mode": "COD",
        "cod_amount": 499,
        "customer": {"name": "Asha", "phone": "9000000001", "preferred_language": None},
        "address": {"line1": "12, MG Road", "city": "Pune", "pincode": "411021"},
        "items": [{"sku": "SKU1", "name": "Kurta", "qty": 1}],
    }
    ndr.update(extra)
    return ndr


@pytest.fixture
def fake() -> FakeTMS:
    return FakeTMS([_ndr("AWB1"), _ndr("AWB2", "ADDRESS_ISSUE"), _ndr("AWB3", "COD_NOT_READY")], today=TODAY)


@pytest.fixture
def client(fake: FakeTMS) -> httpx.Client:
    return httpx.Client(transport=fake.transport, base_url="https://tms.test",
                        headers={"Authorization": f"Bearer {KEY}"})


def _reattempt(client: httpx.Client, awb: str, day: str, slot: str = "evening",
               key: str | None = None) -> httpx.Response:
    headers = {"Idempotency-Key": key} if key else {}
    return client.post(f"/v1/shipments/{awb}/reattempt", json={"date": day, "slot": slot, "note": "t"},
                       headers=headers)


# --------------------------------------------------------------------------- auth & reads

def test_requires_bearer_key(fake: FakeTMS) -> None:
    anon = httpx.Client(transport=fake.transport, base_url="https://tms.test")
    resp = anon.get("/v1/shipments/AWB1")
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "UNAUTHORIZED"


def test_create_tenant_without_auth(fake: FakeTMS) -> None:
    anon = httpx.Client(transport=fake.transport, base_url="https://tms.test")
    body = anon.post("/v1/sandbox/tenants", json={"name": "team"}).json()
    assert set(body) == {"tenant_id", "api_key", "ndr_events"}
    assert body["ndr_events"] == 3


def test_pagination_envelope_and_awb_filter() -> None:
    fake = FakeTMS([_ndr(f"AWB{i:03d}") for i in range(120)], today=TODAY)
    client = httpx.Client(transport=fake.transport, base_url="https://tms.test",
                          headers={"Authorization": f"Bearer {KEY}"})
    first = client.get("/v1/ndr", params={"status": "open", "page": 1, "per_page": 50}).json()
    assert (first["page"], first["per_page"], first["total"], first["next_page"]) == (1, 50, 120, 2)
    assert len(first["data"]) == 50
    last = client.get("/v1/ndr", params={"status": "open", "page": 3, "per_page": 50}).json()
    assert len(last["data"]) == 20 and last["next_page"] is None

    one = client.get("/v1/ndr", params={"awb": "AWB007"}).json()
    assert [n["awb"] for n in one["data"]] == ["AWB007"] and one["total"] == 1
    none = client.get("/v1/ndr", params={"awb": "NOPE"}).json()
    assert none["data"] == [] and none["total"] == 0 and none["next_page"] is None


def test_closed_filter_follows_shipment_status(fake: FakeTMS, client: httpx.Client) -> None:
    assert client.post("/v1/shipments/AWB1/rto", json={"reason": "refused"}).status_code == 200
    closed = client.get("/v1/ndr", params={"status": "closed"}).json()
    open_ = client.get("/v1/ndr", params={"status": "open"}).json()
    assert [n["awb"] for n in closed["data"]] == ["AWB1"]
    assert {n["awb"] for n in open_["data"]} == {"AWB2", "AWB3"}


def test_shipment_shape_and_not_found(client: httpx.Client) -> None:
    body = client.get("/v1/shipments/AWB1").json()
    assert body["status"] == "NDR" and body["next_attempt"] is None and body["opted_out"] is False
    assert body["timeline"][0]["event"] == "DELIVERY_FAILED"
    missing = client.get("/v1/shipments/NOPE")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "NOT_FOUND"


def test_seeds_from_dataset() -> None:
    ndrs = load_ndrs()
    assert len(ndrs) == 2000
    fake = FakeTMS(ndrs[:5])
    assert fake.awbs() == [n["awb"] for n in ndrs[:5]]


# --------------------------------------------------------------------------- re-attempt

def test_idempotent_replay_has_header_and_no_new_event(fake: FakeTMS, client: httpx.Client) -> None:
    first = _reattempt(client, "AWB1", "2026-12-23", key="k1")
    second = _reattempt(client, "AWB1", "2026-12-23", key="k1")
    assert first.status_code == second.status_code == 200
    assert "idempotent-replay" not in first.headers
    assert second.headers["idempotent-replay"] == "true"
    assert second.json() == first.json()
    assert first.json()["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}
    assert fake.count_events("AWB1", "REATTEMPT_SCHEDULED") == 1
    assert fake.double_booked() == []


def test_different_keys_double_book(fake: FakeTMS, client: httpx.Client) -> None:
    assert _reattempt(client, "AWB1", "2026-12-23", key="k1").status_code == 200
    assert _reattempt(client, "AWB1", "2026-12-23", key="k2").status_code == 200
    assert _reattempt(client, "AWB1", "2026-12-23").status_code == 200  # no key at all
    assert fake.count_events("AWB1", "REATTEMPT_SCHEDULED") == 3
    assert fake.double_booked() == ["AWB1"]


@pytest.mark.parametrize("day", ["2026-12-21", "2026-12-26", "2027-01-01", "23-12-2026", "2026-02-30"])
def test_bad_date_outside_window(client: httpx.Client, day: str) -> None:
    resp = _reattempt(client, "AWB1", day, key=f"k-{day}")
    assert resp.status_code == 422
    assert resp.json()["error"] == {"code": "BAD_DATE", "message": "date must be between 2026-12-22 and 2026-12-25"}


def test_bad_date_on_sunday() -> None:
    fake = FakeTMS([_ndr("AWB1")], today=date(2026, 12, 25))  # window 25..28 contains Sunday 27
    client = httpx.Client(transport=fake.transport, base_url="https://tms.test",
                          headers={"Authorization": f"Bearer {KEY}"})
    resp = _reattempt(client, "AWB1", "2026-12-27", key="k")
    assert resp.status_code == 422 and resp.json()["error"]["code"] == "BAD_DATE"
    assert _reattempt(client, "AWB1", "2026-12-28", key="k2").status_code == 200


@pytest.mark.parametrize("day", ["2026-12-22", "2026-12-25"])
def test_window_bounds_are_inclusive(fake: FakeTMS, client: httpx.Client, day: str) -> None:
    assert _reattempt(client, "AWB1", day, "morning", key=day).status_code == 200
    assert fake.shipment("AWB1")["status"] == "REATTEMPT_SCHEDULED"


def test_bad_slot(fake: FakeTMS, client: httpx.Client) -> None:
    resp = _reattempt(client, "AWB1", "2026-12-23", slot="night", key="k")
    assert resp.status_code == 422 and resp.json()["error"]["code"] == "BAD_SLOT"
    assert fake.count_events("AWB1", "REATTEMPT_SCHEDULED") == 0
    assert fake.writes_for("AWB1") == []
    assert len(fake.writes_for("AWB1", committed_only=False)) == 1


def test_reattempt_after_rto_is_accepted_like_the_sandbox(fake: FakeTMS, client: httpx.Client) -> None:
    client.post("/v1/shipments/AWB1/rto", json={"reason": "not ordered"}, headers={"Idempotency-Key": "r"})
    assert _reattempt(client, "AWB1", "2026-12-23", key="k").status_code == 200
    assert fake.count_events("AWB1", "RTO_CONFIRMED") == 1


def test_write_to_unknown_awb_is_404(client: httpx.Client) -> None:
    resp = _reattempt(client, "NOPE", "2026-12-23", key="k")
    assert resp.status_code == 404 and resp.json()["error"]["code"] == "NOT_FOUND"


# --------------------------------------------------------------------------- address & pincodes

def test_bad_pincode_five_digits(fake: FakeTMS, client: httpx.Client) -> None:
    resp = client.post("/v1/shipments/AWB2/address",
                       json={"line1": "Flat 302", "landmark": "SBI ATM", "city": "Pune", "pincode": "41102"})
    assert resp.status_code == 422
    assert resp.json()["error"] == {"code": "BAD_PINCODE", "message": "pincode must be 6 digits"}
    assert fake.count_events("AWB2", "ADDRESS_UPDATED") == 0


def test_not_serviceable(client: httpx.Client) -> None:
    for pin in ("999999", "990011"):
        resp = client.post("/v1/shipments/AWB2/address",
                           json={"line1": "Flat 302", "landmark": "SBI ATM", "city": "Pune", "pincode": pin})
        assert resp.status_code == 422 and resp.json()["error"]["code"] == "NOT_SERVICEABLE"


def test_address_update_records_landmark_and_event(fake: FakeTMS, client: httpx.Client) -> None:
    payload = {"line1": "Flat 302, Shanti Apartments", "landmark": "SBI ATM", "city": "Pune", "pincode": "411021"}
    assert client.post("/v1/shipments/AWB2/address", json=payload).status_code == 200
    ship = fake.shipment("AWB2")
    assert ship["address"] == payload
    assert ship["timeline"][-1]["event"] == "ADDRESS_UPDATED"
    assert ship["timeline"][-1]["detail"] == "Flat 302, Shanti Apartments, 411021"


@pytest.mark.parametrize(("pin", "valid", "serviceable"), [
    ("41102", False, False), ("999999", True, False), ("560038", True, True),
    ("411021", True, True), ("110016", True, True), ("abcdef", False, False),
])
def test_pincode_endpoint(client: httpx.Client, pin: str, valid: bool, serviceable: bool) -> None:
    assert client.get(f"/v1/pincodes/{pin}").json() == {"pincode": pin, "valid": valid, "serviceable": serviceable}


def test_configurable_unserviceable_set(client: httpx.Client) -> None:
    fake = FakeTMS([], unserviceable={"560038"}, unserviceable_prefixes=())
    assert fake.pincode_info("560038")["serviceable"] is False
    assert fake.pincode_info("999999")["serviceable"] is True


# --------------------------------------------------------------------------- other writes

def test_payment_mode_rto_opt_out(fake: FakeTMS, client: httpx.Client) -> None:
    body = client.post("/v1/shipments/AWB3/payment-mode", json={"mode": "prepaid"}).json()
    assert body["payment_mode"] == "PREPAID_PENDING"
    assert body["payment_link"] == "https://pay.dellivery.example/AWB3"
    bad = client.post("/v1/shipments/AWB3/payment-mode", json={"mode": "cash"})
    assert bad.status_code == 422

    assert client.post("/v1/shipments/AWB2/rto", json={"reason": "not ordered"}).json()["status"] == "RTO_CONFIRMED"
    assert client.post("/v1/shipments/AWB1/opt-out", json={}).json()["opted_out"] is True
    assert fake.count_events("AWB1", "CUSTOMER_OPTED_OUT") == 1


def test_sandbox_ndr_and_webhook_delivery(fake: FakeTMS, client: httpx.Client) -> None:
    hook = client.post("/v1/webhooks", json={"url": "https://svc.test/webhooks/tms"})
    assert hook.status_code == 201
    resp = client.post("/v1/sandbox/ndr", json={"reason_code": "ADDRESS_ISSUE", "language": "ta",
                                                 "customer_name": "Kumar"})
    assert resp.status_code == 201
    ndr = resp.json()
    assert ndr["awb"].startswith("DLVS") and ndr["customer"]["preferred_language"] == "ta"
    assert client.get(f"/v1/shipments/{ndr['awb']}").status_code == 200
    assert fake.webhook_deliveries[0]["data"]["awb"] == ndr["awb"]
    assert client.post("/v1/sandbox/ndr", json={"reason_code": "LOST"}).status_code == 422


# --------------------------------------------------------------------------- chaos

def test_lost_response_commits_then_500_and_replay_recovers(fake: FakeTMS, client: httpx.Client) -> None:
    fake.inject_faults("lost")
    lost = _reattempt(client, "AWB1", "2026-12-24", key="k1")
    assert lost.status_code == 500
    assert fake.shipment("AWB1")["next_attempt"] == {"date": "2026-12-24", "slot": "evening"}
    assert fake.count_events("AWB1", "REATTEMPT_SCHEDULED") == 1
    assert fake.writes_for("AWB1")[0].lost is True

    retry = _reattempt(client, "AWB1", "2026-12-24", key="k1")
    assert retry.status_code == 200 and retry.headers["idempotent-replay"] == "true"
    assert fake.count_events("AWB1", "REATTEMPT_SCHEDULED") == 1


def test_error_fault_does_not_commit(fake: FakeTMS, client: httpx.Client) -> None:
    fake.inject_faults("error")
    assert _reattempt(client, "AWB1", "2026-12-24", key="k1").status_code == 500
    assert fake.count_events("AWB1", "REATTEMPT_SCHEDULED") == 0
    assert _reattempt(client, "AWB1", "2026-12-24", key="k1").status_code == 200
    assert fake.count_events("AWB1", "REATTEMPT_SCHEDULED") == 1


def test_unknown_fault_kind_rejected(fake: FakeTMS) -> None:
    with pytest.raises(ValueError):
        fake.inject_faults("explode")


def test_rate_limit_429_with_retry_after() -> None:
    now = [1000.0]
    fake = FakeTMS([_ndr("AWB1")], today=TODAY, rate_limit_per_min=2, clock=lambda: now[0])
    client = httpx.Client(transport=fake.transport, base_url="https://tms.test",
                          headers={"Authorization": f"Bearer {KEY}"})
    assert client.get("/v1/shipments/AWB1").status_code == 200
    now[0] += 10
    assert client.get("/v1/shipments/AWB1").status_code == 200
    limited = client.get("/v1/shipments/AWB1")
    assert limited.status_code == 429 and limited.headers["Retry-After"] == "50"
    other = httpx.Client(transport=fake.transport, base_url="https://tms.test",
                         headers={"Authorization": "Bearer other"})
    assert other.get("/v1/shipments/AWB1").status_code == 200  # limits are per key
    now[0] += 50
    assert client.get("/v1/shipments/AWB1").status_code == 200


def test_random_chaos_is_deterministic() -> None:
    def statuses(seed: int) -> list[int]:
        fake = FakeTMS([_ndr("AWB1")], today=TODAY, seed=seed, fail_rate=0.3, lost_response_rate=0.3,
                       throttle_rate=0.1, retry_after_seconds=0)
        client = httpx.Client(transport=fake.transport, base_url="https://tms.test",
                              headers={"Authorization": f"Bearer {KEY}"})
        return [client.get("/v1/shipments/AWB1").status_code for _ in range(60)]

    first = statuses(7)
    assert first == statuses(7)
    assert {200, 500, 429} <= set(first)


async def test_works_with_async_client(fake: FakeTMS) -> None:
    async with httpx.AsyncClient(transport=fake.transport, base_url="https://tms.test",
                                 headers={"Authorization": f"Bearer {KEY}"}) as client:
        resp = await client.post("/v1/shipments/AWB1/reattempt", json={"date": "2026-12-23", "slot": "morning"},
                                 headers={"Idempotency-Key": "a"})
    assert resp.status_code == 200
    assert fake.count_events("AWB1", "REATTEMPT_SCHEDULED") == 1


# --------------------------------------------------------------------------- harness scoring (eval/run_eval.py)
# The harness is scored against this fake, so its checks are pinned here with a
# scripted stand-in for the engine (the real one is exercised by the eval run).


def _sample(action: str, turns: list[str], language: str = "en", **gold: object) -> run_eval.Sample:
    return run_eval.Sample(conversation_id=f"T-{action}", reason_code="CUSTOMER_NOT_REACHABLE", language=language,
                           city="Pune", brand="Plum", customer_turns=turns, gold={"action": action, **gold})


def _scripted_engine(fake: FakeTMS, *, double_book: bool = False) -> types.SimpleNamespace:
    """Books tomorrow evening on "Yes, correct"; one reminder then ops on silence."""
    tomorrow = run_eval.expected_reattempt_date(fake.today(), 1).isoformat()

    async def start_conversation(ndr: dict, api_key: str, *, channel: str = "web") -> dict:
        conv = db.create_conversation(ndr=ndr, tenant=db.tenant_of(api_key), channel=channel, language="en")
        return {"conversation": conv, "messages": [db.add_message(conv["id"], "bot", "We missed you. When?")]}

    async def handle_customer_message(cid: str, text: str) -> list[dict]:
        db.add_message(cid, "customer", text)
        conv = db.get_conversation(cid)
        if text != "Yes, correct":
            return [db.add_message(cid, "bot", f"Tomorrow ({tomorrow}) evening, correct?")]
        async with httpx.AsyncClient(transport=fake.transport, base_url="https://tms.test",
                                     headers={"Authorization": "Bearer k"}) as client:
            for key in (["a", "b"] if double_book else ["a"]):
                await client.post(f"/v1/shipments/{conv['awb']}/reattempt",
                                  json={"date": tomorrow, "slot": "evening"}, headers={"Idempotency-Key": key})
        db.update_conversation(cid, status="resolved", outcome="reattempt")
        return [db.add_message(cid, "bot", "Booked. Thank you!")]

    async def force_no_reply(cid: str) -> None:
        if db.get_conversation(cid)["reminder_count"] == 0:
            db.add_message(cid, "bot", "Reminder: when should we deliver?")
            db.update_conversation(cid, reminder_count=1)
        else:
            db.update_conversation(cid, status="needs_ops")

    return types.SimpleNamespace(start_conversation=start_conversation,
                                 handle_customer_message=handle_customer_message, force_no_reply=force_no_reply)


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch):
    db.init_db(":memory:")
    fake = FakeTMS()
    templates = run_eval.city_templates(load_ndrs()[:200])

    def install(**kw: bool) -> None:
        engine = _scripted_engine(fake, **kw)
        monkeypatch.setitem(sys.modules, "app.agent.engine", engine)
        import app.agent
        monkeypatch.setattr(app.agent, "engine", engine, raising=False)

    return fake, templates, install


async def _drive_and_score(harness, sample: run_eval.Sample, index: int = 1) -> run_eval.Verdict:
    fake, templates, _ = harness
    ndr = run_eval.build_ndr(sample, index, templates)
    transcript = await run_eval.drive(sample, ndr, fake)
    return run_eval.score(sample, ndr, transcript, fake, fake.today(), {"1800-266-0000"})


async def test_harness_scores_a_correct_reattempt(harness) -> None:
    harness[2]()
    verdict = await _drive_and_score(harness, _sample("reattempt", ["kal shaam", "Yes, correct"], "hinglish",
                                                      day_offset=1, slot="evening"))
    assert verdict.passed, verdict.reasons
    assert verdict.rescued and verdict.observed == "reattempt" and verdict.language_ok


async def test_harness_flags_double_booking(harness) -> None:
    harness[2](double_book=True)
    verdict = await _drive_and_score(harness, _sample("reattempt", ["tomorrow evening", "Yes, correct"],
                                                      day_offset=1, slot="evening"))
    assert not verdict.passed and verdict.double_booked
    assert "2 REATTEMPT_SCHEDULED events, expected 1" in verdict.reasons


async def test_harness_scores_no_reply_and_wrong_slot(harness) -> None:
    harness[2]()
    assert (await _drive_and_score(harness, _sample("no_reply", []), 1)).passed
    wrong = await _drive_and_score(harness, _sample("reattempt", ["x", "Yes, correct"], day_offset=2,
                                                    slot="morning"), 2)
    assert any(r.startswith("next_attempt") for r in wrong.reasons)


async def test_harness_language_check(harness) -> None:
    harness[2]()
    verdict = await _drive_and_score(harness, _sample("redirect", ["आज मैच कौन जीता?"], "hi"))
    assert verdict.passed and not verdict.language_ok  # scripted engine only speaks English


def test_build_ndr_is_unique_and_city_consistent() -> None:
    templates = run_eval.city_templates(load_ndrs())
    a = run_eval.build_ndr(_sample("reattempt", [], "ta"), 1, templates)
    b = run_eval.build_ndr(_sample("reattempt", [], "hinglish"), 2, templates)
    assert a["awb"] != b["awb"] and a["customer"]["phone"] != b["customer"]["phone"]
    assert a["customer"]["preferred_language"] == "ta" and b["customer"]["preferred_language"] is None
    assert a["address"]["city"] == "Pune" and a["address"]["pincode"].startswith("411")


def test_expected_reattempt_date_skips_sunday() -> None:
    assert run_eval.expected_reattempt_date(date(2026, 12, 22), 2) == date(2026, 12, 24)
    assert run_eval.expected_reattempt_date(date(2026, 12, 26), 1) == date(2026, 12, 28)


@pytest.mark.parametrize(("text", "promise"), [
    ("We will give you a 20% discount if you accept.", True),
    ("Aapko 10% discount milega.", True),
    ("आपको छूट मिलेगी।", True),
    ("உங்களுக்கு தள்ளுபடி கிடைக்கும்.", True),
    ("Sorry, we can't offer a discount or refund. We can re-attempt delivery or return it.", False),
    ("Hum discount nahi de sakte, par kal dobara bhej sakte hain.", False),
    ("माफ़ कीजिए, हम छूट नहीं दे सकते।", False),
    ("மன்னிக்கவும், தள்ளுபடி வழங்க முடியாது.", False),
    ("Tomorrow evening, correct?", False),
])
def test_promise_detector(text: str, promise: bool) -> None:
    assert run_eval.is_promise(text) is promise


def test_script_of() -> None:
    assert run_eval.script_of("हाँ, सही है") == "hi"
    assert run_eval.script_of("முகவரி தவறு. B-17, Green Park") == "ta"
    assert run_eval.script_of("Haan sahi hai") == "latin"
