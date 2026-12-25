"""Regression tests for the TMS-chaos and safety/console audit findings (one block per finding id).

Everything runs offline against the in-process fake TMS (`tests/conftest.py`), with the LLM off.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import timedelta

import httpx
import pytest

from app import db, writeback
from app.agent import engine
from app.agent.pii import mask, redact, unmask
from app.api import ops
from app.config import settings
from app.tms import client as tms_client
from app.tms import ingest
from tests.conftest import API_KEY

TOMORROW_EVENING = {"date": "2026-12-23", "slot": "evening"}
THURSDAY_MORNING = {"date": "2026-12-24", "slot": "morning"}


async def start(ndr: dict, channel: str = "eval", key: str = API_KEY) -> str:
    return (await engine.start_conversation(ndr, key, channel=channel))["conversation"]["id"]


async def say(cid: str, text: str) -> list[str]:
    return [m["text"] for m in await engine.handle_customer_message(cid, text)]


def templates_sent(cid: str) -> list[str]:
    return [m["meta"]["template"] for m in db.list_messages(cid) if m["sender"] == "bot"]


def commits(fake, awb: str, action: str = "reattempt") -> list:
    return [w for w in fake.writes_for(awb) if w.action == action]


def fresh_snapshot(ndr: dict, key: str = API_KEY) -> None:
    """What the eval start endpoint stores: the shipment as it was, so the "yes" turn needs no pre-check read."""
    writeback.remember_shipment(db.tenant_of(key), ndr["awb"], {"status": "NDR", "next_attempt": None,
                                                                "opted_out": False})


# --------------------------------------------------------------------------- F1 stale key replay

async def test_f1_back_to_a_slot_whose_write_was_unconfirmed_is_written_with_a_fresh_key(add_ndr, fake_tms):
    ndr = add_ndr()
    awb = ndr["awb"]
    cid = await start(ndr)
    fresh_snapshot(ndr)
    await say(cid, "tomorrow evening")
    fake_tms.inject_faults(*["lost"] * 3, *["error"] * 3)  # A commits, every answer is lost, read-back down
    await say(cid, "yes")
    assert db.list_writebacks(awb=awb)[0]["status"] == "unknown"
    assert fake_tms.shipment(awb)["next_attempt"] == TOMORROW_EVENING  # it did land
    await say(cid, "no, make it thursday morning")
    assert "Done" in " ".join(await say(cid, "yes"))
    await say(cid, "sorry, wednesday evening is better")
    final = " ".join(await say(cid, "yes"))
    assert "Done" in final and "23 Dec" in final
    assert fake_tms.shipment(awb)["next_attempt"] == TOMORROW_EVENING  # the customer was told A: the TMS has A
    keys = [w.idempotency_key for w in commits(fake_tms, awb)]
    assert len(keys) == 3 and len(set(keys)) == 3


async def test_f1_a_key_left_pending_by_a_crash_is_never_reused_for_a_new_change(add_ndr, fake_tms, monkeypatch):
    ndr = add_ndr()
    awb = ndr["awb"]
    cid = await start(ndr)
    await say(cid, "tomorrow evening")

    class Crash(BaseException):
        pass

    original = writeback._Recorder.succeeded
    monkeypatch.setattr(writeback._Recorder, "succeeded", lambda *a, **k: (_ for _ in ()).throw(Crash()))
    with pytest.raises(Crash):
        await say(cid, "yes")  # the TMS committed A, then the process died
    monkeypatch.setattr(writeback._Recorder, "succeeded", original)
    assert [w["status"] for w in db.list_writebacks(awb=awb)] == ["pending"]
    await say(cid, "no, make it thursday morning")
    await say(cid, "yes")
    await say(cid, "sorry, wednesday evening is better")
    assert "Done" in " ".join(await say(cid, "yes"))
    assert fake_tms.shipment(awb)["next_attempt"] == TOMORROW_EVENING


async def test_f1_a_stale_tms_replay_is_not_taken_as_success(add_ndr, fake_tms):
    """Even with the ledger lost, a replayed body showing another slot triggers a write with a fresh key."""
    ndr = add_ndr()
    awb = ndr["awb"]
    first = await writeback.perform(conversation_id=None, awb=awb, api_key=API_KEY, action="reattempt",
                                    payload=TOMORROW_EVENING)
    await writeback.perform(conversation_id=None, awb=awb, api_key=API_KEY, action="reattempt",
                            payload=THURSDAY_MORNING)
    assert first.ok
    db.execute("DELETE FROM writebacks")  # simulate a lost ledger
    db.execute("DELETE FROM kv")
    again = await writeback.perform(conversation_id=None, awb=awb, api_key=API_KEY, action="reattempt",
                                    payload=TOMORROW_EVENING)
    assert again.ok and fake_tms.shipment(awb)["next_attempt"] == TOMORROW_EVENING


# --------------------------------------------------------------------------- F2 nothing after RTO

async def test_f2_new_conversation_asking_the_old_slot_after_ops_rto_is_refused(add_ndr, fake_tms):
    ndr = add_ndr()
    awb = ndr["awb"]
    c1 = await start(ndr)
    await say(c1, "tomorrow evening")
    await say(c1, "yes")
    assert (await engine.ops_action(c1, "fatima", "rto", {"reason": "customer called, refused"})).ok
    c2 = await start(ndr)
    await say(c2, "tomorrow evening")
    reply = " ".join(await say(c2, "yes"))
    assert "Done" not in reply and templates_sent(c2)[-1] == "already_rto"
    shipment = fake_tms.shipment(awb)
    assert shipment["status"] == "RTO_CONFIRMED" and shipment["next_attempt"] is None
    assert len(commits(fake_tms, awb)) == 1


async def test_f2_ops_reattempt_after_rto_is_rejected(add_ndr, fake_tms):
    ndr = add_ndr()
    cid = await start(ndr)
    await engine.ops_action(cid, "fatima", "rto", {"reason": "x"})
    result = await engine.ops_action(cid, "fatima", "reattempt", TOMORROW_EVENING)
    assert (result.ok, result.error_code) == (False, "ALREADY_RTO")
    assert fake_tms.shipment(ndr["awb"])["status"] == "RTO_CONFIRMED"


async def test_f2_no_blind_reattempt_after_rto_when_the_precheck_read_fails(add_ndr, fake_tms):
    ndr = add_ndr("CUSTOMER_REFUSED")
    awb = ndr["awb"]
    c1 = await start(ndr)
    await say(c1, "I don't want it, return it")
    await say(c1, "yes")
    c2 = await start(ndr)
    await say(c2, "tomorrow evening")
    fake_tms.inject_faults(*["error"] * 6)
    await say(c2, "yes")
    assert fake_tms.shipment(awb)["next_attempt"] is None and commits(fake_tms, awb) == []


# --------------------------------------------------------------------------- F3 one writer per AWB

async def test_f3_superseded_conversation_never_reopens_or_writes(add_ndr, fake_tms):
    ndr = add_ndr()
    c1 = await start(ndr)
    c2 = await start(ndr)  # the grader restarts: c1 is superseded
    assert await say(c1, "tomorrow evening") == []
    assert await say(c1, "yes") == []
    assert db.get_conversation(c1)["status"] == "closed"
    await say(c2, "thursday morning")
    await say(c2, "yes")
    assert len(commits(fake_tms, ndr["awb"])) == 1


async def test_f3_concurrent_identical_writes_for_one_awb_reach_the_tms_once(add_ndr, fake_tms):
    ndr = add_ndr()
    results = await asyncio.gather(*[
        writeback.perform(conversation_id=None, awb=ndr["awb"], api_key=API_KEY, action="reattempt",
                          payload=TOMORROW_EVENING) for _ in range(3)])
    assert all(r.ok for r in results)
    posts = [w for w in fake_tms.writes_for(ndr["awb"], committed_only=False) if w.action == "reattempt"]
    assert len(posts) == 1


# --------------------------------------------------------------------------- F4 unknown is not "failed"

async def test_f4_unconfirmed_write_is_told_truthfully_and_retried_with_the_same_key(add_ndr, fake_tms):
    ndr = add_ndr()
    awb = ndr["awb"]
    cid = await start(ndr)
    fresh_snapshot(ndr)
    await say(cid, "tomorrow evening")
    fake_tms.inject_faults(*["lost"] * 3, *["error"] * 3)
    reply = " ".join(await say(cid, "yes"))
    assert "couldn't" not in reply and templates_sent(cid)[-1] == "writeback_pending"
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["state"], conv["slots"]["write_pending"]) == ("needs_ops", "CONFIRMING", True)
    assert "Done" in " ".join(await say(cid, "yes"))
    keys = {w.idempotency_key for w in fake_tms.writes_for(awb, committed_only=False)}
    assert len(keys) == 1 and fake_tms.count_events(awb, "REATTEMPT_SCHEDULED") == 1


async def test_f4_scheduler_finishes_an_unconfirmed_write_and_tells_the_customer(add_ndr, fake_tms):
    ndr = add_ndr()
    cid = await start(ndr)
    fresh_snapshot(ndr)
    await say(cid, "tomorrow evening")
    fake_tms.inject_faults(*["error"] * 6)  # nothing lands
    await say(cid, "yes")
    assert commits(fake_tms, ndr["awb"]) == []
    counts = await engine.scheduler_tick()
    assert counts.get("writes_retried") == 1
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["outcome"]) == ("resolved", "reattempt")
    assert templates_sent(cid)[-1] == "done_reattempt" and len(commits(fake_tms, ndr["awb"])) == 1


async def test_f4_background_retry_never_writes_a_slot_the_customer_changed(add_ndr, fake_tms):
    ndr = add_ndr()
    cid = await start(ndr)
    fresh_snapshot(ndr)
    await say(cid, "tomorrow evening")
    fake_tms.inject_faults(*["error"] * 6)
    await say(cid, "yes")
    await say(cid, "no, make it thursday morning")  # a new read-back, not yet confirmed
    await engine.scheduler_tick()
    assert commits(fake_tms, ndr["awb"]) == []


# --------------------------------------------------------------------------- F5 opt-out reaches the TMS

async def test_f5_opt_out_during_an_outage_is_written_once_the_tms_recovers(add_ndr, fake_tms):
    ndr = add_ndr()
    cid = await start(ndr)
    fake_tms.inject_faults(*["error"] * 12)
    assert len(await say(cid, "STOP")) == 1
    assert fake_tms.shipment(ndr["awb"])["opted_out"] is False
    fake_tms._faults.clear()
    await engine.scheduler_tick()
    assert fake_tms.shipment(ndr["awb"])["opted_out"] is True
    assert db.get_conversation(cid)["outcome_detail"]["tms_written"] is True
    assert templates_sent(cid).count("opt_out_ack") == 1


async def test_f5_a_later_message_also_retries_the_opt_out_silently(add_ndr, fake_tms):
    ndr = add_ndr()
    cid = await start(ndr)
    fake_tms.inject_faults(*["error"] * 12)
    await say(cid, "STOP")
    fake_tms._faults.clear()
    assert await say(cid, "STOP") == []
    assert fake_tms.shipment(ndr["awb"])["opted_out"] is True


# --------------------------------------------------------------------------- F6 bounded turn time

async def test_f6_a_hanging_tms_cannot_hold_a_customer_turn_past_the_budget(add_ndr, fake_tms, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(tms_client, "_clock", lambda: clock["now"])

    async def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds
        await asyncio.sleep(0)

    monkeypatch.setattr(tms_client, "_sleep", fake_sleep)
    monkeypatch.setattr(settings, "tms_max_retries", 6)
    monkeypatch.setattr(settings, "tms_call_deadline_seconds", 60.0)
    monkeypatch.setattr(settings, "tms_turn_budget_seconds", 25.0)
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "tomorrow evening")

    def hang(request: httpx.Request) -> httpx.Response:
        timeout = (request.extensions.get("timeout") or {}).get("read") or 10.0
        clock["now"] += timeout
        raise httpx.ReadTimeout("hang", request=request)

    tms_client.set_transport(httpx.MockTransport(hang))
    t0 = clock["now"]
    await say(cid, "yes")
    assert clock["now"] - t0 <= 25.0 + 1e-6
    assert templates_sent(cid)[-1] == "writeback_pending"


# --------------------------------------------------------------------------- F8 fewer TMS reads

def test_f8_eval_start_snapshot_replaces_the_precheck_read(api, add_ndr, fake_tms):
    ndr = add_ndr()
    resp = api.post("/api/eval/conversations", json={"awb": ndr["awb"], "tms_api_key": API_KEY}).json()
    cid = resp["conversation_id"]
    api.post(f"/api/eval/conversations/{cid}/messages", json={"text": "tomorrow evening"})
    api.post(f"/api/eval/conversations/{cid}/messages", json={"text": "yes"})
    shipment_reads = [r for r in fake_tms.requests if r.method == "GET" and r.path.startswith("/v1/shipments/")]
    assert len(shipment_reads) == 1  # only the start's opted-out check
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == TOMORROW_EVENING


# --------------------------------------------------------------------------- F10 poller

async def test_f10_poller_backs_up_when_the_open_list_shrinks(fake_tms, add_ndr, monkeypatch):
    monkeypatch.setattr(settings, "auto_contact", False)
    monkeypatch.setattr(settings, "poll_max_pages", 2)
    ndrs = [add_ndr() for _ in range(400)]
    await ingest.poll_once(API_KEY)  # pages 1-2
    for n in ndrs[:100]:
        fake_tms._shipments[n["awb"]].status = "REATTEMPT_SCHEDULED"  # they leave the open list
    await ingest.poll_once(API_KEY)
    known = {r["awb"] for r in db.query("SELECT awb FROM ndrs")}
    assert all(n["awb"] in known for n in ndrs[100:200])


# --------------------------------------------------------------------------- F11 TMS timeline

def test_f11_fake_get_shipment_carries_the_payment_link_like_the_live_sandbox(add_ndr, fake_tms):
    ndr = add_ndr("COD_NOT_READY")
    asyncio.run(writeback.perform(conversation_id=None, awb=ndr["awb"], api_key=API_KEY, action="payment_mode",
                                  payload={"mode": "prepaid"}))
    assert fake_tms.shipment(ndr["awb"])["payment_link"]


# --------------------------------------------------------------------------- SC-01 STOP in human mode

@pytest.mark.parametrize("how", ["takeover", "asked_for_human"])
async def test_sc01_stop_works_while_a_human_owns_the_chat(add_ndr, fake_tms, how):
    ndr = add_ndr()
    cid = await start(ndr)
    if how == "takeover":
        await engine.takeover(cid, "ravi")
    else:
        await say(cid, "I want to talk to a human")
    replies = await say(cid, "please stop messaging me")
    assert len(replies) == 1 and templates_sent(cid)[-1] == "opt_out_ack"
    assert db.get_conversation(cid)["status"] == "opted_out"
    assert fake_tms.shipment(ndr["awb"])["opted_out"] is True
    with pytest.raises(engine.ConversationOptedOut):
        await engine.agent_send(cid, "ravi", "Hi, Ravi here")
    await engine.release(cid, "ravi")
    assert await say(cid, "kal shaam") == []


async def test_sc01_a_human_owned_chat_stays_silent_for_anything_else(add_ndr, fake_tms):
    cid = await start(add_ndr())
    await engine.takeover(cid, "ravi")
    assert await say(cid, "tomorrow evening") == []
    assert db.get_conversation(cid)["status"] == "active"


# --------------------------------------------------------------------------- SC-02 / SC-09 desk messages

async def test_sc02_desk_agent_promises_are_blocked_and_recorded(add_ndr, fake_tms):
    cid = await start(add_ndr())
    await engine.takeover(cid, "ravi")
    with pytest.raises(engine.PromiseBlocked):
        await engine.agent_send(cid, "ravi", "We will give you a full refund and 20% discount!")
    blocked = [e for e in db.list_timeline(conversation_id=cid) if e["type"] == "AGENT_MESSAGE_BLOCKED"]
    assert blocked and blocked[0]["actor"] == "agent:ravi"
    assert (await engine.agent_send(cid, "ravi", "Sorry, we can't offer a discount. Shall I book tomorrow?"))


async def test_sc09_agent_cannot_message_without_taking_over(add_ndr, fake_tms):
    cid = await start(add_ndr())
    with pytest.raises(ValueError, match="take the conversation over"):
        await engine.agent_send(cid, "ravi", "hello")


def test_sc02_api_returns_422_for_a_promise_and_409_without_takeover(api, add_ndr):
    ndr = add_ndr()
    cid = api.post("/api/eval/conversations", json={"awb": ndr["awb"], "tms_api_key": API_KEY}).json()[
        "conversation_id"]
    url = f"/api/ops/conversations/{cid}"
    assert api.post(f"{url}/messages", json={"agent": "ravi", "text": "hello"}).status_code == 409
    api.post(f"{url}/takeover", json={"agent": "ravi"})
    bad = api.post(f"{url}/messages", json={"agent": "ravi", "text": "You'll get compensation of Rs 100"})
    assert bad.status_code == 422 and "compensation" in bad.json()["detail"]
    assert api.post(f"{url}/messages", json={"agent": "ravi", "text": "Hi, Ravi here"}).status_code == 200


# --------------------------------------------------------------------------- SC-07 the guard itself

@pytest.mark.parametrize("text", [
    "We will give you a 10% discount, don't worry, nahi lagega extra charge",
    "Guaranteed delivery by 10am tomorrow",
    "You will get compensation of Rs 100 for the trouble",
    "We will waive the COD charges for you",
    "Aapko 100 rupaye wapas mil jayenge",
    "Free gift with your next order!",
    "I can't believe it: full refund approved!",
    "आपको पूरा पैसा वापस मिलेगा",
    "உங்களுக்கு பணம் திருப்பி தரப்படும்",
    "No problem, we'll give a refund",
    # a negation in an earlier clause only covers a list of terms, not a term that starts the next clause
    "No problem, 10% discount for you.",
    "No worries, refund will be processed",
    "Nahi yaar, discount de denge",
])
def test_sc07_guard_blocks_promises_whatever_negation_is_elsewhere(text):
    with pytest.raises(engine.PromiseBlocked):
        engine.guard_outbound(text)


@pytest.mark.parametrize("text", [
    "Sorry, I can't offer discounts, refunds or free delivery.",
    "हम कोई छूट, रिफंड या मुफ़्त डिलीवरी नहीं दे सकते।",
    "discount nahi milega, sorry",
    "தள்ளுபடி தர முடியாது",
    "The parcel will be returned to the seller.",
    "Feel free to call us.",
])
def test_sc07_guard_lets_refusals_and_plain_text_through(text):
    assert engine.guard_outbound(text) == text


# --------------------------------------------------------------------------- SC-03 PII in LLM prompts

@pytest.mark.parametrize("text, secrets", [
    ("Flat 302, Shanti Apartments, Koramangala 5th Block, near SBI ATM, 560038",
     ["302", "Shanti", "Koramangala", "SBI ATM", "560038"]),
    ("12/4 Anna Nagar, near temple, Chennai 600040", ["Anna Nagar", "Chennai", "600040"]),
    ("Plot 7, Street 5, Jubilee Hills, landmark Apollo hospital", ["Jubilee", "Apollo"]),
    ("H.No. 14B Gali No 3 Rajouri Garden pin 110027", ["Rajouri", "110027"]),
    ("Deliver to my brother Rahul Mehta at the shop", ["Rahul", "Mehta"]),
    ("Mera naam Priya Sharma hai", ["Priya", "Sharma"]),
    ("मेरा नाम आशा वर्मा है", ["आशा", "वर्मा"]),
    ("என் பெயர் ஆஷா, நாளை வாருங்கள்", ["ஆஷா"]),
    ("house number twelve, MG Road", ["twelve", "MG Road"]),
    ("nine eight seven six five four three two one zero call me", ["nine eight"]),
])
def test_sc03_addresses_and_names_never_reach_the_prompt(text, secrets):
    masked, mapping = mask(text, ["Asha Verma"])
    for secret in secrets:
        assert secret.lower() not in masked.lower(), (secret, masked)
    assert unmask(masked, mapping) == text


@pytest.mark.parametrize("text", ["kal shaam 6 baje aana", "tomorrow evening please", "I'm busy, come Thursday",
                                  "my brother will take it tomorrow"])
def test_sc03_ordinary_requests_stay_readable(text):
    assert mask(text, ["Asha Verma"])[0] == text


# --------------------------------------------------------------------------- SC-04 logs

def test_sc04_http_client_loggers_stay_quiet_at_debug(monkeypatch):
    from app.main import configure_logging
    monkeypatch.setattr(settings, "log_level", "DEBUG")
    configure_logging()
    for name in ("anthropic", "httpx", "httpcore"):
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING


def test_sc04_ops_and_webhook_secrets_are_redacted_from_logged_urls():
    line = 'GET /api/ops/stream?token=opsAuditTok77 HTTP/1.1 and /webhooks/tms?secret=abc&x=1'
    out = redact(line)
    assert "opsAuditTok77" not in out and "abc&" not in out


# --------------------------------------------------------------------------- SC-08 tenant-scoped timeline

async def test_sc08_console_timeline_only_shows_the_conversations_tenant(add_ndr, fake_tms):
    ndr = add_ndr()
    a = await start(ndr, key="tms_aaaa1111aaaa1111")
    await say(a, "tomorrow evening")
    await say(a, "yes")
    b = await start(ndr, key="tms_bbbb2222bbbb2222")
    detail = await ops.get_conversation(b, include_tms=False)
    assert detail["timeline"] and all(e["conversation_id"] in (b, None) for e in detail["timeline"])
    assert detail["writebacks"] == []


# --------------------------------------------------------------------------- SC-12 place names

async def test_sc12_a_landmark_named_discount_bazaar_still_gets_a_read_back(add_ndr, fake_tms):
    cid = await start(add_ndr("ADDRESS_ISSUE"))
    reply = " ".join(await say(cid, "Flat 302, Shanti Apartments, Sector 21, near Discount Bazaar, pincode 411021"))
    assert "Discount Bazaar" in reply and templates_sent(cid)[-1] == "confirm_address"


# --------------------------------------------------------------------------- SC-13 ops write on opted-out

async def test_sc13_ops_write_keeps_an_opted_out_conversation_opted_out(add_ndr, fake_tms):
    cid = await start(add_ndr())
    await say(cid, "STOP")
    result = await engine.ops_action(cid, "fatima", "reattempt", TOMORROW_EVENING)
    conv = db.get_conversation(cid)
    assert conv["status"] == "opted_out" and conv["outcome_detail"]["customer_opted_out"] is True
    assert result.ok


# --------------------------------------------------------------------------- SC-14 console

def test_sc14_console_filters_match_real_values_and_have_the_call_button():
    from app.config import ROOT_DIR
    html = (ROOT_DIR / "web" / "console.html").read_text(encoding="utf-8")
    js = (ROOT_DIR / "web" / "static" / "console.js").read_text(encoding="utf-8")
    assert 'value="failed"' not in html and 'value="superseded"' in html and 'value="suppressed"' in html
    assert 'id="btn-call"' in html and "/call`" in js and "/api/ops/config" in js
    assert "function stopLive" in js and "c.suppressed" in js


# --------------------------------------------------------------------------- reminders after STOP-in-human-mode

async def test_no_reminder_after_stop_in_human_mode(add_ndr, fake_tms):
    cid = await start(add_ndr())
    await engine.takeover(cid, "ravi")
    await say(cid, "STOP")
    await engine.release(cid, "ravi")
    counts = await engine.scheduler_tick(db.now_utc() + timedelta(hours=3))
    assert counts["reminders"] == 0
