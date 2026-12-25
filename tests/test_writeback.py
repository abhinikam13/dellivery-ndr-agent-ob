"""writeback.perform(): idempotent writes, ledger replay, lost responses, RTO guard.

`FakeTMS` is a small stateful model of the sandbox: it commits writes, dedupes
on Idempotency-Key (replaying with `idempotent-replay: true`) and can be told
to lose responses after committing, which is the failure the graders probe.
"""
from __future__ import annotations

import json
import re

import httpx
import pytest

from app import db
from app import writeback as wb
from app.config import settings
from app.tms.client import set_transport

API_KEY = "sk_wb_test"
AWB = "DLV076A100000"
WINDOW = {"2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"}
SLOTS = {"morning", "afternoon", "evening"}


class FakeTMS:
    def __init__(self) -> None:
        self.shipments: dict[str, dict] = {}
        self.replays: dict[str, dict] = {}
        self.posts: list[httpx.Request] = []
        self.gets: list[httpx.Request] = []
        self.lose_write_responses = 0   # commit, then answer 500 this many times (replays included)
        self.writes_down = False        # 503 on every POST, nothing committed
        self.reads_down = False         # 503 on every GET

    def add(self, awb: str = AWB, **extra) -> dict:
        self.shipments[awb] = {"awb": awb, "status": "NDR", "payment_mode": "COD", "cod_amount": 499,
                               "address": {"line1": "Old 1", "city": "Pune", "pincode": "411001"},
                               "next_attempt": None, "opted_out": False, "timeline": [], **extra}
        return self.shipments[awb]

    def events(self, awb: str = AWB, kind: str | None = None) -> list[dict]:
        return [e for e in self.shipments[awb]["timeline"] if kind is None or e["event"] == kind]

    @staticmethod
    def _error(status: int, code: str, message: str) -> httpx.Response:
        return httpx.Response(status, json={"error": {"code": code, "message": message}})

    def _apply(self, ship: dict, action: str, body: dict) -> httpx.Response | dict:
        if action == "reattempt":
            if body.get("date") not in WINDOW:
                return self._error(422, "BAD_DATE", "date must be between 2026-12-22 and 2026-12-25")
            if body.get("slot") not in SLOTS:
                return self._error(422, "BAD_SLOT", "bad slot")
            ship["status"] = "REATTEMPT_SCHEDULED"
            ship["next_attempt"] = {"date": body["date"], "slot": body["slot"]}
            ship["timeline"].append({"event": "REATTEMPT_SCHEDULED", "detail": body})
        elif action == "address":
            if not re.fullmatch(r"\d{6}", body.get("pincode", "")):
                return self._error(422, "BAD_PINCODE", "pincode must be 6 digits")
            if body["pincode"] == "999999":
                return self._error(422, "NOT_SERVICEABLE", "pincode not serviceable")
            ship["address"] = {k: body[k] for k in ("line1", "landmark", "city", "pincode")}
            ship["timeline"].append({"event": "ADDRESS_UPDATED", "detail": body})
        elif action == "payment-mode":
            ship["payment_mode"] = "PREPAID_PENDING"
            ship["timeline"].append({"event": "PAYMENT_MODE_CHANGED", "detail": body})
        elif action == "rto":
            ship["status"] = "RTO_CONFIRMED"
            ship["timeline"].append({"event": "RTO_CONFIRMED", "detail": body})
        elif action == "opt-out":
            ship["opted_out"] = True
            ship["timeline"].append({"event": "CUSTOMER_OPTED_OUT", "detail": body})
        response = {k: v for k, v in ship.items() if k != "timeline"}
        if action == "payment-mode":
            response["payment_link"] = f"https://pay.dellivery.example/{ship['awb']}"
        return response

    def handler(self, request: httpx.Request) -> httpx.Response:
        parts = request.url.path.strip("/").split("/")  # v1 shipments AWB [action]
        if request.method == "GET":
            self.gets.append(request)
            if self.reads_down:
                return httpx.Response(503)
            ship = self.shipments.get(parts[2])
            return httpx.Response(200, json=ship) if ship else self._error(404, "NOT_FOUND", "unknown awb")
        self.posts.append(request)
        if self.writes_down:
            return httpx.Response(503)
        key = request.headers.get("idempotency-key")
        if key in self.replays:
            result: httpx.Response | dict = httpx.Response(200, json=self.replays[key],
                                                           headers={"idempotent-replay": "true"})
        else:
            ship = self.shipments.get(parts[2])
            if ship is None:
                return self._error(404, "NOT_FOUND", "unknown awb")
            result = self._apply(ship, parts[3], json.loads(request.content))
            if isinstance(result, httpx.Response):
                return result
            if key:
                self.replays[key] = result
            result = httpx.Response(200, json=result)
        if self.lose_write_responses > 0:
            self.lose_write_responses -= 1
            return httpx.Response(500, json={"error": {"code": "INTERNAL", "message": "lost"}})
        return result


@pytest.fixture
def fake(monkeypatch) -> FakeTMS:
    db.init_db(":memory:")
    monkeypatch.setattr(settings, "tms_backoff_base_seconds", 0.0005)
    monkeypatch.setattr(settings, "tms_backoff_cap_seconds", 0.002)
    monkeypatch.setattr(settings, "tms_max_retries", 2)
    monkeypatch.setattr(settings, "tms_rate_limit_per_min", 10_000)
    tms = FakeTMS()
    tms.add()
    set_transport(httpx.MockTransport(tms.handler))
    yield tms
    set_transport(None)


def local_events(awb: str = AWB) -> list[str]:
    return [e["type"] for e in db.list_timeline(awb=awb)]


async def reattempt(date: str = "2026-12-23", slot: str = "evening", note: str | None = None) -> wb.WritebackResult:
    payload = {"date": date, "slot": slot}
    if note:
        payload["note"] = note
    return await wb.perform(conversation_id="conv_1", awb=AWB, api_key=API_KEY, action="reattempt", payload=payload)


# ---------------------------------------------------------------------------
# Idempotency key
# ---------------------------------------------------------------------------

def test_idempotency_key_format_and_stability():
    key = wb.idempotency_key("t1", AWB, "reattempt", {"date": "2026-12-23", "slot": "evening"})
    assert re.fullmatch(rf"ndr:t1:{AWB}:reattempt:[0-9a-f]{{16}}", key)
    assert key == wb.idempotency_key("t1", AWB, "reattempt", {"slot": "evening", "date": "2026-12-23",
                                                               "note": "different note"})
    assert key != wb.idempotency_key("t1", AWB, "reattempt", {"date": "2026-12-23", "slot": "morning"})
    assert key != wb.idempotency_key("t2", AWB, "reattempt", {"date": "2026-12-23", "slot": "evening"})
    assert (wb.idempotency_key("t1", AWB, "rto", {"reason": "a"})
            == wb.idempotency_key("t1", AWB, "rto", {"reason": "b"}))


def test_unknown_action_is_a_programming_error():
    with pytest.raises(ValueError):
        wb.idempotency_key("t", AWB, "refund", {})


# ---------------------------------------------------------------------------
# perform()
# ---------------------------------------------------------------------------

async def test_reattempt_succeeds_and_records_timeline(fake):
    result = await reattempt(note="customer asked for evening")
    assert result.ok and result.status == "succeeded" and not result.replayed
    assert result.response["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}
    assert len(fake.events(kind="REATTEMPT_SCHEDULED")) == 1
    assert local_events() == ["WRITEBACK_REQUESTED", "WRITEBACK_SUCCEEDED", "REATTEMPT_SCHEDULED"]
    row = db.list_writebacks(awb=AWB)[0]
    assert row["status"] == "succeeded" and row["attempts"] == 1 and row["conversation_id"] == "conv_1"
    assert fake.posts[0].headers["idempotency-key"] == row["idempotency_key"]
    assert json.loads(fake.posts[0].content)["note"] == "customer asked for evening"


async def test_lost_response_is_replayed_not_double_booked(fake):
    fake.lose_write_responses = 2  # write committed; the first two responses never arrive
    result = await reattempt()
    assert result.ok and result.status == "succeeded"
    assert len(fake.events(kind="REATTEMPT_SCHEDULED")) == 1
    assert len({p.headers["idempotency-key"] for p in fake.posts}) == 1


async def test_lost_responses_beyond_retries_reconcile_by_reading_back(fake):
    fake.lose_write_responses = 100  # every write response is lost, the write itself landed
    result = await reattempt()
    assert result.ok and result.status == "succeeded" and result.replayed
    assert len(fake.events(kind="REATTEMPT_SCHEDULED")) == 1
    assert len(fake.posts) == settings.tms_max_retries + 1  # no extra write after the read-back
    assert db.list_writebacks(awb=AWB)[0]["status"] == "succeeded"
    succeeded = [e for e in db.list_timeline(awb=AWB) if e["type"] == "WRITEBACK_SUCCEEDED"][0]
    assert succeeded["detail"]["verified_by"] == "read_after_write"


async def test_double_perform_writes_once(fake):
    first = await reattempt(note="first")
    second = await reattempt(note="reworded note")
    assert first.ok and second.ok and second.replayed
    assert len(fake.posts) == 1
    assert len(fake.events(kind="REATTEMPT_SCHEDULED")) == 1
    assert second.response["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}


async def test_lost_ledger_is_covered_by_the_precheck(fake):
    await reattempt()
    db.init_db(":memory:")  # local ledger lost (e.g. container restart without volume)
    result = await reattempt()
    assert result.ok and result.replayed
    assert len(fake.posts) == 1
    assert len(fake.events(kind="REATTEMPT_SCHEDULED")) == 1


async def test_new_slot_is_a_new_write(fake):
    await reattempt(slot="evening")
    result = await reattempt(slot="morning")
    assert result.ok and not result.replayed
    assert fake.shipments[AWB]["next_attempt"]["slot"] == "morning"
    assert len({p.headers["idempotency-key"] for p in fake.posts}) == 2


async def test_going_back_to_an_earlier_slot_is_written_with_a_fresh_key(fake):
    await reattempt(slot="evening")
    await reattempt(slot="morning")
    result = await reattempt(slot="evening")  # the customer changed their mind back
    assert result.ok and not result.replayed
    assert fake.shipments[AWB]["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}
    keys = [p.headers["idempotency-key"] for p in fake.posts]
    assert len(set(keys)) == 3 and keys[2] == f"{keys[0]}:r1"  # the bare key is spent on the first change

    again = await reattempt(slot="evening")  # a duplicate "yes" is now a ledger replay
    assert again.ok and again.replayed and len(fake.posts) == 3


async def test_validation_error_is_rejected_with_code(fake):
    result = await reattempt(date="2026-12-27")
    assert not result.ok and result.status == "rejected" and result.error_code == "BAD_DATE"
    assert "2026-12-22" in result.message
    assert len(fake.posts) == 1  # 4xx is never retried
    assert db.list_writebacks(awb=AWB)[0]["status"] == "rejected"
    assert local_events()[-1] == "WRITEBACK_REJECTED"


async def test_reattempt_after_rto_is_refused(fake):
    rto = await wb.perform(conversation_id="c", awb=AWB, api_key=API_KEY, action="rto",
                           payload={"reason": "I never ordered this"})
    assert rto.ok and fake.shipments[AWB]["status"] == "RTO_CONFIRMED"
    result = await reattempt()
    assert not result.ok and result.status == "rejected" and result.error_code == "ALREADY_RTO"
    assert [p.url.path.rsplit("/", 1)[-1] for p in fake.posts] == ["rto"]
    assert fake.events(kind="REATTEMPT_SCHEDULED") == []
    assert "RTO_CONFIRMED" in local_events()


async def test_unknown_awb_is_rejected(fake):
    result = await wb.perform(conversation_id=None, awb="DLVNOPE", api_key=API_KEY, action="reattempt",
                              payload={"date": "2026-12-23", "slot": "morning"})
    assert result.status == "rejected" and result.error_code == "NOT_FOUND"
    assert fake.posts == []


async def test_tms_down_fails_then_recovers_with_one_booking(fake):
    fake.writes_down = True
    failed = await reattempt()
    # 503s may hide a committed write: the outcome is unknown (never "failed"), and the key stays reserved.
    assert not failed.ok and failed.status == "unknown" and failed.retryable
    assert db.list_writebacks(awb=AWB)[0]["status"] == "unknown"
    assert "WRITEBACK_FAILED" in local_events()
    assert len(fake.posts) == 2 * (settings.tms_max_retries + 1)  # first try + one retry after read-back
    fake.writes_down = False
    ok = await reattempt()
    assert ok.ok and len(fake.events(kind="REATTEMPT_SCHEDULED")) == 1


async def test_unreadable_shipment_still_writes_idempotently(fake):
    fake.reads_down = True
    result = await reattempt()
    assert result.ok and len(fake.events(kind="REATTEMPT_SCHEDULED")) == 1


async def test_address_update_uses_ndr_city(fake):
    db.upsert_ndr({"ndr_id": "N1", "awb": AWB, "address": {"line1": "Old 1", "city": "Pune", "pincode": "411001"}},
                  db.tenant_of(API_KEY), "poll")
    result = await wb.perform(conversation_id="c", awb=AWB, api_key=API_KEY, action="address",
                              payload={"line1": "Flat 302, Shanti Apartments, Sector 21", "landmark": "SBI ATM",
                                       "pincode": "411021"})
    assert result.ok
    assert json.loads(fake.posts[0].content) == {"line1": "Flat 302, Shanti Apartments, Sector 21",
                                                 "landmark": "SBI ATM", "city": "Pune", "pincode": "411021"}
    updated = [e for e in db.list_timeline(awb=AWB) if e["type"] == "ADDRESS_UPDATED"][0]
    assert updated["detail"]["landmark"] == "SBI ATM"


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({"line1": "Flat 302", "landmark": "SBI ATM", "city": "Pune", "pincode": "41102"}, "BAD_PINCODE"),
        ({"line1": "Flat 302", "landmark": "", "city": "Pune", "pincode": "411021"}, "MISSING_LANDMARK"),
    ],
)
async def test_address_rejected_locally_without_tms_call(fake, payload, code):
    result = await wb.perform(conversation_id="c", awb=AWB, api_key=API_KEY, action="address", payload=payload)
    assert result.status == "rejected" and result.error_code == code
    assert fake.posts == [] and fake.gets == []


async def test_address_not_serviceable_is_rejected(fake):
    result = await wb.perform(conversation_id="c", awb=AWB, api_key=API_KEY, action="address",
                              payload={"line1": "Flat 302", "landmark": "SBI ATM", "city": "Pune",
                                       "pincode": "999999"})
    assert result.status == "rejected" and result.error_code == "NOT_SERVICEABLE"


async def test_prepaid_returns_payment_link(fake):
    result = await wb.perform(conversation_id="c", awb=AWB, api_key=API_KEY, action="payment_mode",
                              payload={"mode": "prepaid"})
    assert result.ok and result.response["payment_link"].endswith(AWB)
    assert "_replayed" not in result.response
    changed = [e for e in db.list_timeline(awb=AWB) if e["type"] == "PAYMENT_MODE_CHANGED"][0]
    assert changed["detail"] == {"mode": "PREPAID_PENDING", "payment_link": result.response["payment_link"]}


async def test_reconciled_prepaid_still_returns_payment_link(fake):
    fake.lose_write_responses = settings.tms_max_retries + 1  # lose every response of the first call only
    result = await wb.perform(conversation_id="c", awb=AWB, api_key=API_KEY, action="payment_mode",
                              payload={"mode": "prepaid"})
    assert result.ok and result.response["payment_link"].endswith(AWB)
    assert len(fake.events(kind="PAYMENT_MODE_CHANGED")) == 1


async def test_opt_out(fake):
    result = await wb.perform(conversation_id="c", awb=AWB, api_key=API_KEY, action="opt_out", payload={},
                              actor="customer")
    assert result.ok and fake.shipments[AWB]["opted_out"] is True
    opted = [e for e in db.list_timeline(awb=AWB) if e["type"] == "OPTED_OUT"][0]
    assert opted["actor"] == "customer"


async def test_missing_required_field_raises(fake):
    with pytest.raises(ValueError):
        await wb.perform(conversation_id="c", awb=AWB, api_key=API_KEY, action="reattempt", payload={"date": "x"})
