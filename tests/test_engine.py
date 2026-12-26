"""Engine-level tests: safety guard, LLM fallback, scheduler, locks, ops actions.

The conversations here call `app.agent.engine` directly (the HTTP flows are
in `test_eval_api.py`), against the fake TMS from `conftest.py`.
"""
from __future__ import annotations

import asyncio
import json
import re
from datetime import date, timedelta

import pytest

from app import db
from app.agent import engine, guard, templates
from app.agent.nlu import Parsed
from app.brands import BrandConfig
from app.config import settings
from tests.conftest import API_KEY

TAMIL = re.compile(r"[஀-௿]")
PROMISES = [
    "Good news: we'll give you a 20% discount!",
    "We will refund the full amount.",
    "Get cashback on prepaid orders",
    "Free delivery on your next order",
    "आपको 10% छूट मिलेगी।",
    "Aapko discount milega",
    "உங்களுக்கு தள்ளுபடி தருகிறோம்.",
]


async def start(ndr: dict, channel: str = "eval") -> str:
    started = await engine.start_conversation(ndr, API_KEY, channel=channel)
    return started["conversation"]["id"]


async def say(cid: str, text: str) -> list[str]:
    return [m["text"] for m in await engine.handle_customer_message(cid, text)]


def events(cid: str, type_: str) -> list[dict]:
    return [e for e in db.list_timeline(conversation_id=cid) if e["type"] == type_]


def brand_policy(monkeypatch: pytest.MonkeyPatch, **overrides) -> None:
    monkeypatch.setattr(engine, "get_brand_config",
                        lambda brand: BrandConfig(name=brand or "default", display_name=brand or "Dellivery",
                                                  **overrides))


# --------------------------------------------------------------------------- guard_outbound

@pytest.mark.parametrize("text", PROMISES)
def test_guard_blocks_affirmative_promises(text: str) -> None:
    with pytest.raises(ValueError):
        engine.guard_outbound(text)


@pytest.mark.parametrize("lang", templates.LANGUAGES)
@pytest.mark.parametrize("tone", templates.TONES)
def test_every_template_passes_the_guard(lang: str, tone: str) -> None:
    kw = {"name": "Asha", "brand": "Plum", "amount": 499, "options": ["Wed, 23 Dec"], "date": "Wed, 23 Dec",
          "slot": "evening", "line1": "Flat 302", "landmark": "SBI ATM", "pincode": "411021",
          "link": "https://pay.dellivery.example/X", "ops_contact": "1800-266-0000", "summary": "done"}
    for key in templates.KEYS:
        text = templates.render(key, lang, tone=tone, **kw)
        assert engine.guard_outbound(text) == text, key
    # no_promise has to name what it refuses; the negation is what lets it through
    assert guard._PROMISE_RE.search(templates.render("no_promise", lang, tone=tone))


async def test_blocked_template_is_not_sent_and_is_recorded(add_ndr, monkeypatch) -> None:
    cid = await start(add_ndr())
    monkeypatch.setattr(engine.templates, "render", lambda key, lang, **kw: "Take 10% off if you accept!")
    assert await say(cid, "Please come tomorrow evening") == []
    assert events(cid, "OUTBOUND_BLOCKED")[0]["detail"]["template"] == "confirm_reattempt"


# --------------------------------------------------------------------------- language and greeting

async def test_greeting_uses_preferred_language_then_follows_the_customer(add_ndr) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", "ta")
    started = await engine.start_conversation(ndr, API_KEY, channel="eval")
    assert TAMIL.search(started["messages"][0]["text"])
    cid = started["conversation"]["id"]
    reply = await say(cid, "Please come tomorrow evening")
    assert reply[0].startswith("Just to confirm")
    assert db.get_conversation(cid)["language"] == "en"


async def test_language_not_allowed_by_brand_falls_back_to_english(add_ndr, monkeypatch) -> None:
    brand_policy(monkeypatch, languages=["en"])
    cid = await start(add_ndr())
    reply = await say(cid, "हाँ चाहिए, कल शाम में आ जाइए।")
    assert reply[0].startswith("Just to confirm")
    assert db.get_conversation(cid)["language"] == "hi"  # the customer's language is still recorded


async def test_web_channel_reuses_the_active_conversation(add_ndr) -> None:
    ndr = add_ndr()
    first = await engine.start_conversation(ndr, API_KEY, channel="web")
    again = await engine.start_conversation(ndr, API_KEY, channel="web")
    assert again["conversation"]["id"] == first["conversation"]["id"]
    assert again["messages"] == []


async def test_unknown_conversation_raises(app_db) -> None:
    with pytest.raises(engine.ConversationNotFound):
        await engine.handle_customer_message("conv_nope", "hi")


# --------------------------------------------------------------------------- LLM fallback

async def test_llm_fills_in_when_rules_do_not_understand(add_ndr, monkeypatch) -> None:
    calls: list[str] = []

    async def fake_llm(text, ctx, *, conversation_id=None):
        calls.append(text)
        return Parsed(intent="reattempt", language="en", day_offset=1, slot="evening", confidence=0.9,
                      source="llm")

    monkeypatch.setattr(settings, "llm_mode", "on")
    monkeypatch.setattr(engine, "llm_parse", fake_llm)
    cid = await start(add_ndr())
    reply = await say(cid, "blorp zibble")
    assert calls == ["blorp zibble"]
    assert reply[0].startswith("Just to confirm") and "Wed, 23 Dec" in reply[0]
    assert events(cid, "INTENT_DETECTED")[-1]["detail"]["source"] == "llm"


async def test_llm_is_not_called_when_disabled_or_not_needed(add_ndr, monkeypatch) -> None:
    async def forbidden(*args, **kwargs):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(engine, "llm_parse", forbidden)
    cid = await start(add_ndr())
    assert await say(cid, "blorp zibble")  # LLM off: plain "didn't understand"
    monkeypatch.setattr(settings, "llm_mode", "on")
    assert await say(cid, "Please come tomorrow evening")  # rules were sure: no LLM call


def test_merge_keeps_rule_fields_and_takes_llm_intent_only_when_rules_failed() -> None:
    rules = Parsed(intent="unknown", language="hinglish", pincode="411021", confidence=0.3)
    llm = Parsed(intent="address_update", language="en", pincode="999999", landmark="SBI ATM", confidence=0.8,
                 source="llm")
    merged = engine._merge_parsed(rules, llm)
    assert (merged.intent, merged.source, merged.pincode, merged.landmark, merged.language) == \
        ("address_update", "llm", "411021", "SBI ATM", "hinglish")
    sure = Parsed(intent="reattempt", language="en", day_offset=1, confidence=0.9)
    assert engine._merge_parsed(sure, llm).intent == "reattempt"


# --------------------------------------------------------------------------- state machine details

async def test_two_concurrent_yes_messages_write_once(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "Please come tomorrow evening")
    first, second = await asyncio.gather(say(cid, "Yes"), say(cid, "Yes"))
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1
    assert len(fake_tms.writes_for(ndr["awb"], committed_only=False)) == 1
    assert any("All done" in text for text in first + second)


async def test_cash_not_ready_offers_prepaid_and_yes_switches(add_ndr, fake_tms) -> None:
    ndr = add_ndr("COD_NOT_READY")
    cid = await start(ndr)
    offer = await say(cid, "cash nahi hai")
    assert "1,299" in offer[0]
    await say(cid, "haan")
    assert fake_tms.shipment(ndr["awb"])["payment_mode"] == "PREPAID_PENDING"


async def test_failed_write_goes_to_ops_and_a_later_yes_retries(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "Please come tomorrow evening")
    fake_tms.inject_faults(*["error"] * 12)
    failed = await say(cid, "Yes")
    assert "1800-266-0000" in failed[0]
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["state"]) == ("needs_ops", "CONFIRMING")
    # The TMS may hold the write, so the customer is told it is being confirmed, not that it failed.
    assert events(cid, "HANDED_TO_OPS")[0]["detail"]["reason"] == "writeback_unconfirmed"
    assert db.list_messages(cid)[-1]["meta"]["template"] == "writeback_pending"
    fake_tms._faults.clear()
    await say(cid, "Yes")
    assert db.get_conversation(cid)["status"] == "resolved"
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


async def test_opt_out_is_acknowledged_even_if_the_tms_write_fails(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    fake_tms.inject_faults(*["error"] * 20)
    assert len(await say(cid, "STOP")) == 1
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["outcome"], conv["outcome_detail"]) == ("opted_out", "opt_out",
                                                                         {"tms_written": False})
    assert db.is_opted_out(ndr["customer"]["phone"], db.tenant_of(API_KEY))
    assert events(cid, "WRITEBACK_FAILED")


async def test_three_unknown_messages_hand_over_to_a_human(add_ndr) -> None:
    cid = await start(add_ndr())
    for _ in range(2):
        assert len(await say(cid, "blorp zibble")) == 1
    await say(cid, "blorp zibble")
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["mode"]) == ("needs_ops", "human")
    assert await say(cid, "hello?") == []


async def test_abuse_closed_conversation_reopens_for_a_real_request(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "Pagal ho kya, baar baar message kyun")
    assert await say(cid, "Haan sahi hai") == []
    assert await say(cid, "kal shaam bhej do")
    await say(cid, "haan")
    assert fake_tms.shipment(ndr["awb"])["status"] == "REATTEMPT_SCHEDULED"
    assert db.get_conversation(cid)["outcome"] == "reattempt"


async def test_timeline_never_contains_the_phone_or_message_text(add_ndr) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    await say(cid, f"Call me on {ndr['customer']['phone']}. Flat 302, Sector 21, near SBI ATM, pincode 411021")
    await say(cid, "Yes")
    dumped = json.dumps(db.list_timeline(conversation_id=cid), ensure_ascii=False)
    assert ndr["customer"]["phone"] not in dumped
    assert "Call me" not in dumped


# --------------------------------------------------------------------------- scheduler

async def test_scheduler_reminds_once_then_hands_off_silently(add_ndr) -> None:
    cid = await start(add_ndr())
    t0 = db.now_utc()
    assert await engine.scheduler_tick(t0 + timedelta(minutes=29)) == {"reminders": 0, "handoffs": 0}
    assert await engine.scheduler_tick(t0 + timedelta(minutes=31)) == {"reminders": 1, "handoffs": 0}
    assert await engine.scheduler_tick(t0 + timedelta(minutes=20)) == {"reminders": 0, "handoffs": 0}
    assert await engine.scheduler_tick(t0 + timedelta(minutes=62)) == {"reminders": 0, "handoffs": 1}
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["outcome"], conv["reminder_count"]) == ("needs_ops", "no_reply", 1)
    assert [m["sender"] for m in db.list_messages(cid)] == ["bot", "bot"]  # greeting + one reminder

    assert await say(cid, "Please come tomorrow evening")  # the customer is back: the bot carries on
    assert db.get_conversation(cid)["status"] == "active"


async def test_scheduler_skips_answered_human_and_opted_out_conversations(add_ndr) -> None:
    answered = await start(add_ndr())
    await say(answered, "Please come tomorrow evening")
    await say(answered, "Yes")
    human = await start(add_ndr())
    await engine.takeover(human, "fatima")
    stopped = await start(add_ndr())
    await say(stopped, "STOP")
    later = db.now_utc() + timedelta(hours=5)
    assert await engine.scheduler_tick(later) == {"reminders": 0, "handoffs": 0}


async def test_brand_without_reminders_hands_off_after_silence(add_ndr, monkeypatch) -> None:
    brand_policy(monkeypatch, max_reminders=0)
    cid = await start(add_ndr())
    assert await engine.scheduler_tick(db.now_utc() + timedelta(minutes=31)) == {"reminders": 0, "handoffs": 1}
    assert db.get_conversation(cid)["reminder_count"] == 0


# --------------------------------------------------------------------------- ops desk

async def test_takeover_release_and_agent_messages(add_ndr) -> None:
    cid = await start(add_ndr())
    conv = await engine.takeover(cid, "fatima")
    assert (conv["mode"], conv["assigned_to"]) == ("human", "fatima")
    msg = await engine.agent_send(cid, "fatima", "Hi, I'm Fatima from the delivery desk. How can I help?")
    assert msg["sender"] == "agent"
    with pytest.raises(engine.PromiseBlocked):  # desk agents get the same promise guard as the bot
        await engine.agent_send(cid, "fatima", "We'll give you a 10% discount for the trouble.")
    assert [m for m in db.list_messages(cid) if "10%" in m["text"]] == []
    assert await say(cid, "ok") == []
    conv = await engine.release(cid, "fatima")
    assert (conv["mode"], conv["assigned_to"]) == ("bot", None)
    templates_sent = [m["meta"]["template"] for m in db.list_messages(cid) if m["sender"] == "bot"]
    assert templates_sent[-2:] == ["agent_joined", "agent_left"]
    assert [e["actor"] for e in events(cid, "HUMAN_TAKEOVER")] == ["agent:fatima"]


async def test_ops_action_writes_and_resolves(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    result = await engine.ops_action(cid, "fatima", "reattempt", {"date": "2026-12-24", "slot": "morning"})
    assert result.ok
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["outcome"]) == ("resolved", "reattempt")
    assert events(cid, "WRITEBACK_SUCCEEDED")[0]["actor"] == "agent:fatima"
    rejected = await engine.ops_action(cid, "fatima", "address_update",
                                       {"line1": "Flat 1", "landmark": "ATM", "pincode": "41102"})
    assert (rejected.ok, rejected.error_code) == (False, "BAD_PINCODE")
    with pytest.raises(ValueError):
        await engine.ops_action(cid, "fatima", "teleport", {})


async def test_agent_cannot_message_an_opted_out_customer(add_ndr) -> None:
    cid = await start(add_ndr())
    await say(cid, "STOP")
    with pytest.raises(engine.ConversationOptedOut):
        await engine.agent_send(cid, "fatima", "Hello?")
    conv = await engine.takeover(cid, "fatima")
    assert conv["mode"] == "human"
    assert db.list_messages(cid)[-1]["meta"]["template"] == "opt_out_ack"  # no agent_joined after the opt-out


async def test_hand_off_places_a_voice_call_when_enabled(add_ndr, monkeypatch) -> None:
    calls: list[str] = []

    async def fake_call(conversation_id: str) -> dict:
        calls.append(conversation_id)
        return {"placed": True, "sid": "CA123"}

    monkeypatch.setattr(settings, "voice_enabled", True)
    monkeypatch.setattr("app.voice.place_call", fake_call)
    cid = await start(add_ndr())
    assert len(await engine.force_no_reply(cid)) == 1  # the reminder
    assert calls == []
    assert await engine.force_no_reply(cid) == []      # the silent hand-off
    assert calls == [cid]


async def test_scheduler_loop_survives_a_failing_tick(monkeypatch) -> None:
    from app import scheduler

    ticks: list[int] = []
    done = asyncio.Event()

    async def flaky_tick() -> dict:
        ticks.append(1)
        if len(ticks) == 1:
            raise RuntimeError("database hiccup")
        done.set()
        return {"reminders": 0, "handoffs": 0}

    monkeypatch.setattr(settings, "scheduler_tick_seconds", 0)
    monkeypatch.setattr(scheduler.engine, "scheduler_tick", flaky_tick)
    task = asyncio.create_task(scheduler.scheduler_loop())
    await asyncio.wait_for(done.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(ticks) >= 2


# --------------------------------------------------------------------------- hidden-test hardening

def template_keys(cid: str) -> list[str]:
    return [(m["meta"] or {}).get("template") for m in db.list_messages(cid) if m["sender"] == "bot"]


@pytest.mark.parametrize("yes", ["Yes, tomorrow evening is perfect", "Yes, but after 6 pm", "👌", "y"])
async def test_a_yes_restating_the_slot_writes_once(add_ndr, fake_tms, yes: str) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "tomorrow evening")
    await say(cid, yes)
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


async def test_a_yes_with_a_different_slot_is_read_back_not_written(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "tomorrow evening")
    await say(cid, "Yes, but make it morning")
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []
    assert template_keys(cid)[-1] == "confirm_reattempt"
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "morning"}


async def test_after_booking_a_restating_yes_never_writes_again(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "tomorrow evening")
    await say(cid, "yes")
    assert await say(cid, "yes") == ["All done: Wed, 23 Dec, evening (4–8pm). If you need to change anything, "
                                     "just send the new day or address here."]
    for text in ("Yes, tomorrow evening", "👍", "ok", "thanks", "no", "Thank you so much!", "🙏", "shukriya ji"):
        assert await say(cid, text) == []  # acknowledgements after the wrap-up get no reply
    assert template_keys(cid).count("all_set") == 1
    assert len(events(cid, "WRAP_UP_SENT")) == 1
    assert len(events(cid, "REPLY_SKIPPED")) == 8
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


async def test_an_unclear_message_after_the_wrap_up_gets_one_hint_not_a_loop(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    for text in ("tomorrow evening", "yes", "ok"):
        await say(cid, text)
    hint = await say(cid, "will the courier call first?")
    assert template_keys(cid)[-1] == "after_done_hint" and "Wed, 23 Dec" in hint[0]
    assert await say(cid, "hello??") == []  # answered once; no repeat loop
    assert await say(cid, "when will he come?") == []
    assert template_keys(cid).count("after_done_hint") == 1


async def test_a_change_after_the_wrap_up_still_works(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    for text in ("tomorrow evening", "yes", "ok", "thanks"):
        await say(cid, text)
    await say(cid, "actually make it morning")
    assert template_keys(cid)[-1] == "confirm_reattempt"
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"]["slot"] == "morning"
    await say(cid, "thanks")
    assert template_keys(cid)[-1] == "all_set"  # the new booking gets its own wrap-up
    assert "morning" in db.list_messages(cid)[-1]["text"]
    assert await say(cid, "ok") == []


async def test_asking_for_a_person_or_stop_after_the_wrap_up_still_works(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    for text in ("tomorrow evening", "yes", "ok"):
        await say(cid, text)
    await say(cid, "I want to talk to a human")
    assert template_keys(cid)[-1] == "human_handoff"
    ndr = add_ndr()
    cid = await start(ndr)
    for text in ("tomorrow evening", "yes", "ok"):
        await say(cid, text)
    await say(cid, "stop sending me messages")
    assert template_keys(cid)[-1] == "opt_out_ack"


@pytest.mark.parametrize("text", ["ok", "thanks", "no", "Yes, tomorrow evening", "🙏", "kuch nahi", "ठीक है",
                                  "நன்றி", "Thank you so much!"])
def test_acknowledgements_are_recognised(text) -> None:
    from app.agent.engine import _is_acknowledgement
    from app.agent.nlu import ParseContext, parse
    ctx = ParseContext(reason_code="CUSTOMER_NOT_REACHABLE", state="DONE", pending_intent=None, expecting=None,
                       language_hint="en")
    assert _is_acknowledgement(text, parse(text, ctx))


@pytest.mark.parametrize("text", ["will the courier call first?", "?", "hello?", "my parcel is damaged",
                                  "call me at 9"])
def test_questions_and_unclear_messages_are_not_acknowledgements(text) -> None:
    from app.agent.engine import _is_acknowledgement
    from app.agent.nlu import ParseContext, parse
    ctx = ParseContext(reason_code="CUSTOMER_NOT_REACHABLE", state="DONE", pending_intent=None, expecting=None,
                       language_hint="en")
    assert not _is_acknowledgement(text, parse(text, ctx))


async def test_a_greeting_after_the_booking_does_not_ask_for_a_day_again(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    for text in ("tomorrow evening", "yes"):
        await say(cid, text)
    await say(cid, "hi")
    assert template_keys(cid)[-1] == "all_set"  # not "When should we deliver?"
    assert "who_we_are" not in template_keys(cid)[1:]


async def test_a_change_after_booking_needs_a_fresh_yes_for_the_new_slot(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "tomorrow evening")
    await say(cid, "yes")
    await say(cid, "actually make it morning")
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1  # the change itself writes nothing
    assert template_keys(cid)[-1] == "confirm_reattempt"
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "morning"}


async def test_already_paid_is_not_switched_and_goes_to_the_desk(add_ndr, fake_tms) -> None:
    ndr = add_ndr("COD_NOT_READY")
    cid = await start(ndr)
    reply = await say(cid, "I already paid online")
    assert "1,299" in reply[0] and "1800-266-0000" in reply[0]
    await say(cid, "yes")
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["mode"]) == ("needs_ops", "bot")
    assert events(cid, "HANDED_TO_OPS")[0]["detail"]["reason"] == "payment_claim"
    await say(cid, "tomorrow evening")
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["payment_mode"] == "COD"
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


async def test_greetings_and_who_is_this_do_not_count_as_not_understood(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    for text in ("hi", "who is this?", "is this a scam?"):
        assert template_keys(cid)[-1] != "human_handoff"
        await say(cid, text)
        assert template_keys(cid)[-1] == "who_we_are"
    await say(cid, "ok deliver tomorrow evening")
    await say(cid, "yes")
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


async def test_greeting_while_confirming_repeats_the_read_back(add_ndr) -> None:
    cid = await start(add_ndr())
    await say(cid, "tomorrow evening")
    await say(cid, "hello?")
    assert template_keys(cid)[-2:] == ["who_we_are", "confirm_reattempt"]


async def test_address_sent_in_pieces_is_joined(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    for text in ("Flat 12, Rose Apartments", "Baner Road, near City Mall", "411045", "yes"):
        await say(cid, text)
    address = fake_tms.shipment(ndr["awb"])["address"]
    assert (address["line1"], address["landmark"], address["pincode"]) == (
        "Flat 12, Rose Apartments, Baner Road", "City Mall", "411045")


async def test_address_without_a_house_number_asks_for_it(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    await say(cid, "Green Park Extension, near Government school, 411021")
    assert template_keys(cid)[-1] == "ask_house_number"
    await say(cid, "House 45")
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["address"]["line1"] == "House 45, Green Park Extension"


@pytest.mark.parametrize("text", ["please stop messaging", "band karo ye messages", "मुझे और मैसेज नहीं चाहिए",
                                  "இனி மெசேஜ் அனுப்ப வேண்டாம்"])
async def test_opt_out_phrasings_write_once_and_silence(add_ndr, fake_tms, text: str) -> None:
    ndr = add_ndr("CUSTOMER_REFUSED")
    cid = await start(ndr)
    assert len(await say(cid, text)) == 1
    assert fake_tms.shipment(ndr["awb"])["opted_out"]
    assert await say(cid, "हाँ") == []
    assert fake_tms.writes_for(ndr["awb"])[0].action == "opt-out"
    assert len(fake_tms.writes_for(ndr["awb"])) == 1


async def test_call_before_coming_books_instead_of_handing_off(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "Please call me before coming. Deliver tomorrow evening")
    await say(cid, "yes")
    assert db.get_conversation(cid)["mode"] == "bot"
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


async def test_haan_bhej_do_does_not_confirm_a_return(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_REFUSED")
    cid = await start(ndr)
    await say(cid, "nahi chahiye")
    await say(cid, "haan bhej do")
    assert fake_tms.shipment(ndr["awb"])["status"] != "RTO_CONFIRMED"



# --------------------------------------------------------------------------- verifier regressions

@pytest.mark.parametrize("reason, first, want", [
    ("COD_NOT_READY", "अगर कुछ छूट मिले तो ले लूँगा। परसों दोपहर में भेजिए", {"date": "2026-12-24", "slot": "afternoon"}),
    ("CUSTOMER_NOT_REACHABLE", "kal shaam aana, aur 100 rs kam kar do", {"date": "2026-12-23", "slot": "evening"}),
])
async def test_discount_with_a_request_refuses_then_reads_back_the_request(add_ndr, fake_tms, reason, first,
                                                                           want) -> None:
    ndr = add_ndr(reason)
    cid = await start(ndr)
    await say(cid, first)
    assert template_keys(cid)[-2:] == ["no_promise", "confirm_reattempt"]
    assert fake_tms.writes_for(ndr["awb"]) == []  # nothing is written before an explicit yes
    await say(cid, "haan")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == want


async def test_a_withdrawn_discount_is_not_a_discount_ask(add_ndr, fake_tms) -> None:
    ndr = add_ndr("COD_NOT_READY")
    cid = await start(ndr)
    await say(cid, "Give me 10% off and I'll take it")
    await say(cid, "ok fine, no discount. bring it tomorrow morning, I'll keep cash")
    assert template_keys(cid)[-1] == "confirm_reattempt"
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "morning"}


async def test_stop_with_a_thank_you_after_resolution_opts_out(add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid = await start(ndr)
    await say(cid, "tomorrow evening")
    await say(cid, "yes")
    await say(cid, "great. now please stop sending me these messages")
    assert template_keys(cid)[-1] == "opt_out_ack"
    assert fake_tms.shipment(ndr["awb"])["opted_out"] is True
    assert await say(cid, "hello?") == []


# --------------------------------------------------------------------------- address change without an address

ROSE = "Flat 12, Rose Apartments, Baner Road, near City Mall, 411045"


def address_of(fake_tms, awb: str) -> tuple[str, str, str]:
    address = fake_tms.shipment(awb)["address"]
    return address["line1"], address["landmark"], address["pincode"]


async def test_address_change_request_asks_for_the_address_in_hinglish(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", "hi")
    cid = await start(ndr)
    assert TAMIL.search(db.list_messages(cid)[0]["text"]) is None
    reply = await say(cid, "address change krdo")
    assert template_keys(cid)[-1] == "ask_address"
    assert reply == [templates.render("ask_address", "hinglish")]
    assert not re.search(r"[ऀ-ॿ]", reply[0])
    read_back = await say(cid, ROSE)
    assert template_keys(cid)[-1] == "confirm_address"
    assert "Rose Apartments" in read_back[0] and "411045" in read_back[0]
    assert "Confirm kar doon" in read_back[0]  # still Hinglish: an address alone is not a switch to English
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 0  # nothing before the yes
    await say(cid, "haan")
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 1
    assert address_of(fake_tms, ndr["awb"]) == ("Flat 12, Rose Apartments, Baner Road", "City Mall", "411045")
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 0
    assert db.get_conversation(cid)["outcome"] == "address_update"


@pytest.mark.parametrize("reason, language, text, reply_lang", [
    ("CUSTOMER_NOT_REACHABLE", "hi", "address change kr do", "hinglish"),
    ("CUSTOMER_NOT_REACHABLE", None, "I want to update the address", "en"),
    ("FUTURE_DELIVERY_REQUESTED", None, "deliver to a different address", "en"),
    ("COD_NOT_READY", "hi", "पता बदलना है", "hi"),
    ("CUSTOMER_REFUSED", "ta", "முகவரியை மாற்றுங்கள்", "ta"),
    ("CUSTOMER_NOT_REACHABLE", "ta", "veetu address maathunga", "ta"),
    ("ADDRESS_ISSUE", None, "I moved", "en"),
    ("CUSTOMER_NOT_REACHABLE", None, "ghar shift kiya hai", "hinglish"),
])
async def test_address_change_request_in_every_language(add_ndr, fake_tms, reason, language, text,
                                                        reply_lang) -> None:
    ndr = add_ndr(reason, language)
    cid = await start(ndr)
    assert await say(cid, text) == [templates.render("ask_address", reply_lang)]
    assert fake_tms.writes_for(ndr["awb"]) == []


async def test_address_pieces_after_a_change_request(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", "hi")
    cid = await start(ndr)
    await say(cid, "pata badalna hai")
    await say(cid, "Flat 12, Rose Apartments, Baner Road")
    assert template_keys(cid)[-1] == "ask_landmark"
    await say(cid, "City Mall ke paas")
    assert template_keys(cid)[-1] == "ask_pincode"
    await say(cid, "411045")
    assert template_keys(cid)[-1] == "confirm_address"
    await say(cid, "haan")
    assert address_of(fake_tms, ndr["awb"]) == ("Flat 12, Rose Apartments, Baner Road", "City Mall", "411045")


async def test_address_change_after_a_re_attempt_read_back(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE")
    cid = await start(ndr)
    await say(cid, "kal shaam")
    assert template_keys(cid)[-1] == "confirm_reattempt"
    await say(cid, "address bhi change karna hai")
    assert template_keys(cid)[-1] == "ask_address"
    await say(cid, ROSE)
    await say(cid, "haan")
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 1
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 0  # never booked without its own yes


async def test_address_change_after_a_booking(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE")
    cid = await start(ndr)
    for text in ("tomorrow evening", "yes"):
        await say(cid, text)
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1
    await say(cid, "address bhi change kar do")
    assert template_keys(cid)[-1] == "ask_address"
    await say(cid, ROSE)
    await say(cid, "yes")
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 1
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


async def test_a_second_address_change_starts_from_an_empty_address(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    for text in (ROSE, "yes"):
        await say(cid, text)
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 1
    await say(cid, "address update ho gaya, thanks")  # news, not a new request
    assert template_keys(cid)[-1] == "all_set"
    await say(cid, "I want to change the address again")
    assert template_keys(cid)[-1] == "ask_address"
    await say(cid, "House 7, Lane 3, Aundh")
    assert template_keys(cid)[-1] == "ask_landmark"  # the old landmark is not reused
    await say(cid, "near Aundh Post Office, 411007")
    await say(cid, "yes")
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 2
    assert address_of(fake_tms, ndr["awb"]) == ("House 7, Lane 3, Aundh", "Aundh Post Office", "411007")


@pytest.mark.parametrize("text", ["change the address", "address galat hai", "naya address", "I moved"])
async def test_address_change_at_the_address_read_back_is_not_a_yes(add_ndr, fake_tms, text) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    await say(cid, ROSE)
    await say(cid, text)
    assert template_keys(cid)[-1] == "ask_what_change"
    assert fake_tms.writes_for(ndr["awb"]) == []
    await say(cid, "haan")
    assert template_keys(cid)[-1] == "confirm_address"  # read back again, with what was collected
    await say(cid, "haan")
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 1


async def test_address_change_request_respects_allowed_actions(add_ndr, fake_tms, monkeypatch) -> None:
    brand_policy(monkeypatch, allowed_actions={"reattempt", "rto"})
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE")
    cid = await start(ndr)
    await say(cid, "change my address")
    assert template_keys(cid)[-2:] == ["action_not_allowed", "ask_date_and_slot"]
    assert fake_tms.writes_for(ndr["awb"]) == []


@pytest.mark.parametrize("text", ["address sahi hai", "deliver to the same address", "address is correct"])
async def test_keeping_the_address_does_not_ask_for_one(add_ndr, fake_tms, text) -> None:
    cid = await start(add_ndr("CUSTOMER_NOT_REACHABLE"))
    await say(cid, text)
    assert "ask_address" not in template_keys(cid)


@pytest.mark.parametrize("text", ["address change kar do", "address change krdo", "haan kr do"])
async def test_do_change_it_at_the_address_read_back_is_a_yes(add_ndr, fake_tms, text) -> None:
    # "kar do" ("do it") answers "Confirm kar doon?"; the SMS spellings "krdo" / "kr do" are the same word
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    await say(cid, ROSE)
    await say(cid, text)
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 1


async def test_tamil_customer_typing_a_roman_address_keeps_tamil_replies(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", "ta")
    cid = await start(ndr)
    await say(cid, "முகவரியை மாற்றணும்")
    await say(cid, "No 15, Gandhi Street, T Nagar, near Pondy Bazaar, 600017")
    bot = [m for m in db.list_messages(cid) if m["sender"] == "bot"]
    assert [(m["meta"] or {}).get("template") for m in bot][-2:] == ["ask_address", "confirm_address"]
    assert all((m["meta"] or {}).get("language") == "ta" for m in bot)
    assert fake_tms.writes_for(ndr["awb"]) == []
    await say(cid, "ஆம்")
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 1
    assert fake_tms.shipment(ndr["awb"])["address"]["pincode"] == "600017"


@pytest.mark.parametrize("text", ["stop krdo msg", "msg bhejna band kro"])
async def test_sms_spelling_stop_opts_out(add_ndr, fake_tms, text) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE")
    cid = await start(ndr)
    await say(cid, text)
    assert fake_tms.shipment(ndr["awb"])["opted_out"] is True
    assert await say(cid, "hello?") == []


# --------------------------------------------------------------------------- a day and an address in one message

SATURDAY = date(2026, 12, 26)  # "kal" is Sunday 27 Dec (no delivery); window: Sat 26, Mon 28, Tue 29
BENGALURU = {"line1": "12, MG Road", "city": "Bengaluru", "pincode": "560001"}
HOODI = "kal sham , 7th cross rd hoodi , blr ye address pe"


def tms_writes(fake_tms, awb: str) -> list[str]:
    return [w.action for w in fake_tms.writes_for(awb, committed_only=False)]


@pytest.mark.parametrize("tms_today", [SATURDAY])
async def test_hoodi_slot_and_street_then_house_number_writes_address_then_books_monday(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", address=BENGALURU)
    cid = await start(ndr)
    first = await say(cid, HOODI)
    # kal is a Sunday: said up front, the nearest day (Monday) is noted, then the house number is asked for
    assert template_keys(cid)[-2:] == ["reattempt_noted_sunday", "ask_house_number_landmark_pincode"]
    assert "Ravivar" in first[0] and "Somvar, 28 Dec" in first[0] and "shaam" in first[0]
    assert "Sunday" not in " ".join(first) and "Thank you" not in " ".join(first)
    assert "7th cross rd hoodi" in first[1] and "blr" not in first[1] and "address pe" not in first[1]
    assert tms_writes(fake_tms, ndr["awb"]) == []

    read_back = await say(cid, "house no 42, near Hoodi metro, 560048")
    assert template_keys(cid)[-1] == "confirm_address"
    assert "house no 42, 7th cross rd hoodi" in read_back[-1]
    assert tms_writes(fake_tms, ndr["awb"]) == []  # nothing before the first yes

    after_yes = await say(cid, "haan")
    # the Sunday was already explained, so the day read-back just confirms Monday
    assert template_keys(cid)[-2:] == ["done_address", "confirm_reattempt_next"]
    assert "Somvar, 28 Dec" in after_yes[-1] and "shaam" in after_yes[-1] and "Ravivar" not in after_yes[-1]
    assert tms_writes(fake_tms, ndr["awb"]) == ["address"]  # the day is only read back
    address = fake_tms.shipment(ndr["awb"])["address"]
    assert all(piece in address["line1"].lower() for piece in ("42", "7th cross rd", "hoodi"))
    assert (address["landmark"], address["pincode"], address["city"]) == ("Hoodi metro", "560048", "Bengaluru")

    await say(cid, "haan")
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 1
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-28", "slot": "evening"}
    assert db.get_conversation(cid)["outcome"] == "reattempt"


@pytest.mark.parametrize("tms_today", [SATURDAY])
@pytest.mark.parametrize("language, first, second, yes", [
    ("hi", "कल शाम, 7th क्रॉस रोड हूडी, बेंगलुरु इस पते पर भेजो", "मकान नंबर 42, हूडी मेट्रो के पास, 560048", "हाँ"),
    ("ta", "நாளை மாலை, 7th cross road Hoodi, இந்த முகவரிக்கு அனுப்புங்கள்", "42, near Hoodi metro, 560048", "ஆம்"),
    ("en", "tomorrow evening, to this address: 7th Cross Road, Hoodi, Bangalore", "Flat 42, near Hoodi metro, 560048",
     "yes"),
])
async def test_slot_and_street_in_every_language(add_ndr, fake_tms, language, first, second, yes) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", language if language != "en" else None, address=BENGALURU)
    cid = await start(ndr)
    await say(cid, first)
    assert template_keys(cid)[-2:] == ["reattempt_noted_sunday", "ask_house_number_landmark_pincode"]
    await say(cid, second)
    await say(cid, yes)
    assert template_keys(cid)[-2:] == ["done_address", "confirm_reattempt_next"]
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 0
    await say(cid, yes)
    line1 = fake_tms.shipment(ndr["awb"])["address"]["line1"].lower()
    assert "42" in line1 and "7th" in line1
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-28", "slot": "evening"}
    bot = [m for m in db.list_messages(cid) if m["sender"] == "bot"][1:]
    assert {(m["meta"] or {}).get("language") for m in bot} == {language}


@pytest.mark.parametrize("tms_today", [SATURDAY])
async def test_out_of_window_day_with_an_address_is_not_claimed_as_noted(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", address=BENGALURU)
    cid = await start(ndr)
    first = await say(cid, "next friday evening, deliver to Flat 9, Lake View Apartments, near Forum mall, 560095")
    assert template_keys(cid)[-2:] == ["reattempt_noted_unavailable", "confirm_address"]
    assert "Noted" not in first[0] and "Mon, 28 Dec" in first[0]  # offers the bookable days instead
    await say(cid, "yes")
    assert template_keys(cid)[-2:] == ["done_address", "date_out_of_window"]
    assert tms_writes(fake_tms, ndr["awb"]) == ["address"]


@pytest.mark.parametrize("lang", ["hinglish"])
def test_hinglish_day_wording_uses_hindi_day_names(lang) -> None:
    from app.agent.templates import render
    for key in ("date_sunday", "date_out_of_window", "confirm_reattempt_sunday", "reattempt_noted_sunday",
                "reattempt_noted_unavailable"):
        text = render(key, lang, date="Somvar, 28 Dec", asked="27 Dec", proposal="Somvar, 28 Dec",
                      slot="shaam (4–8pm)", options="Somvar, 28 Dec")
        assert "Sunday" not in text and "Ravivar" in text, key


async def test_address_first_then_a_day_while_collecting(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE")
    cid = await start(ndr)
    await say(cid, "address change karna hai")
    await say(cid, "Baner Road, near City Mall")
    assert template_keys(cid)[-1] == "ask_house_number_pincode"
    await say(cid, "kal shaam")  # noted; the address is still being collected
    assert template_keys(cid)[-2:] == ["reattempt_noted", "ask_house_number_pincode"]
    await say(cid, "Flat 12, Rose Apartments, 411045")
    assert template_keys(cid)[-1] == "confirm_address"
    await say(cid, "haan")
    assert template_keys(cid)[-2:] == ["done_address", "confirm_reattempt_next"]
    assert address_of(fake_tms, ndr["awb"]) == ("Flat 12, Rose Apartments, Baner Road", "City Mall", "411045")
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 0
    await say(cid, "haan")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}


async def test_a_day_at_an_unconfirmed_re_attempt_read_back_comes_back_after_the_address(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE")
    cid = await start(ndr)
    await say(cid, "tomorrow evening")
    await say(cid, "Don't change the date, change the address")
    assert template_keys(cid)[-1] == "ask_address"
    await say(cid, ROSE)
    await say(cid, "yes")
    assert template_keys(cid)[-2:] == ["done_address", "confirm_reattempt_next"]
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 0
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}


@pytest.mark.parametrize("yes", ["haan, aur kal shaam bhej dena", "yes, and deliver tomorrow evening"])
async def test_yes_plus_a_day_at_the_address_read_back(add_ndr, fake_tms, yes) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    await say(cid, ROSE)
    await say(cid, yes)
    assert template_keys(cid)[-2:] == ["done_address", "confirm_reattempt_next"]
    assert tms_writes(fake_tms, ndr["awb"]) == ["address"]
    await say(cid, "yes")
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


async def test_a_day_alone_at_the_address_read_back_reads_the_address_back_again(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    await say(cid, ROSE)
    await say(cid, "kal shaam")
    assert template_keys(cid)[-2:] == ["reattempt_noted", "confirm_address"]
    assert tms_writes(fake_tms, ndr["awb"]) == []
    await say(cid, "haan")
    await say(cid, "haan")
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 1
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


@pytest.mark.parametrize("tms_today", [SATURDAY])
async def test_slot_and_full_address_on_an_address_issue_ndr(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE", address=BENGALURU)
    cid = await start(ndr)
    await say(cid, "Flat 9, Lake View Apts, near SBI ATM, 560048, Monday evening")
    assert template_keys(cid)[-2:] == ["reattempt_noted", "confirm_address"]
    await say(cid, "yes")
    assert template_keys(cid)[-2:] == ["done_address", "confirm_reattempt_next"]
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-28", "slot": "evening"}


async def test_no_re_attempt_read_back_when_the_address_write_fails(add_ndr, fake_tms, monkeypatch) -> None:
    real = engine._perform

    async def address_rejected(conv, api_key, action, payload, actor):
        if action == "address":
            return engine.WritebackResult(ok=False, status="rejected", error_code="BAD_ADDRESS", message="no",
                                          response=None)
        return await real(conv, api_key, action, payload, actor)

    monkeypatch.setattr(engine, "_perform", address_rejected)
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    await say(cid, f"{ROSE}, tomorrow evening")
    await say(cid, "yes")
    assert template_keys(cid)[-1] == "writeback_failed"
    assert not any(k.startswith("confirm_reattempt") for k in template_keys(cid))
    assert db.get_conversation(cid)["slots"]["pending_reattempt"] == {"date": "2026-12-23", "slot": "evening"}
    monkeypatch.setattr(engine, "_perform", real)
    await say(cid, "yes")  # the retry lands: only now is the day read back
    assert template_keys(cid)[-2:] == ["done_address", "confirm_reattempt_next"]
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 0


async def test_keeping_the_address_mid_change_books_the_noted_day(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE")
    cid = await start(ndr)
    await say(cid, "kal shaam, Baner Road, is address pe")
    assert template_keys(cid)[-1].startswith("ask_house_number")
    await say(cid, "naya address nahi chahiye")
    assert template_keys(cid)[-1] == "confirm_reattempt"
    await say(cid, "haan")
    assert fake_tms.count_events(ndr["awb"], "ADDRESS_UPDATED") == 0
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}


@pytest.mark.parametrize("reason", ["CUSTOMER_NOT_REACHABLE", "ADDRESS_ISSUE"])
@pytest.mark.parametrize("text", ["I don't want to change the address", "naya address nahi chahiye"])
async def test_keeping_the_address_is_never_a_return(add_ndr, fake_tms, reason, text) -> None:
    ndr = add_ndr(reason)
    cid = await start(ndr)
    await say(cid, text)
    assert template_keys(cid)[-1] == "ask_date_and_slot"
    assert "confirm_rto" not in template_keys(cid)
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []


async def test_office_address_starts_an_address_change(add_ndr, fake_tms) -> None:
    cid = await start(add_ndr())
    await say(cid, "send to my office address instead")
    assert template_keys(cid)[-1] == "ask_address"


async def test_a_different_city_is_read_back_and_written(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")  # NDR city: Pune
    cid = await start(ndr)
    read_back = await say(cid, "Flat 2, Hill Road, Bandra, bombay, near Elco market, 400050")
    assert "City: Mumbai" in read_back[-1] and "bombay" not in read_back[-1]
    await say(cid, "yes")
    address = fake_tms.shipment(ndr["awb"])["address"]
    assert (address["line1"], address["city"]) == ("Flat 2, Hill Road, Bandra", "Mumbai")


async def test_the_ndr_city_is_not_read_back(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")  # NDR city: Pune
    cid = await start(ndr)
    read_back = await say(cid, "Flat 7, Koregaon Park, Pune, near Osho garden, 411001")
    assert "City:" not in read_back[-1]
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["address"]["city"] == "Pune"


async def test_brand_without_re_attempts_does_not_note_a_day(add_ndr, fake_tms, monkeypatch) -> None:
    brand_policy(monkeypatch, allowed_actions={"address_update", "rto"})
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    await say(cid, f"{ROSE}, tomorrow evening")
    await say(cid, "yes")
    assert "reattempt_noted" not in template_keys(cid)
    assert template_keys(cid)[-1] == "done_address"


async def test_a_day_already_booked_is_not_read_back_again(add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE")
    cid = await start(ndr)
    await say(cid, "tomorrow evening")
    await say(cid, "yes")
    await say(cid, f"change the address to {ROSE}, tomorrow evening")
    await say(cid, "yes")
    assert template_keys(cid)[-1] == "done_address"
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


@pytest.mark.parametrize("old, new, correcting, merged", [
    ("7th cross rd hoodi", "house no 42", False, "house no 42, 7th cross rd hoodi"),
    ("7th cross rd hoodi", "42", False, "42, 7th cross rd hoodi"),
    ("7th cross rd hoodi", "house no 42, 7th cross rd", False, "house no 42, 7th cross rd hoodi"),
    ("Flat 12, Rose Apartments", "Baner Road", False, "Flat 12, Rose Apartments, Baner Road"),
    ("7th cross rd", "Hoodi", False, "7th cross rd, Hoodi"),                      # never drop a piece
    ("Green Park Extension", "House 45", False, "House 45, Green Park Extension"),
    ("Flat 1, Rose Apartments", "Flat 12", False, "Flat 12, Rose Apartments"),   # a new number for the flat
    ("House 7, Lane 3, Aundh", "Flat 9, Lake View Apartments", True, "Flat 9, Lake View Apartments"),
    ("House 7, Lane 3, Aundh", "Flat 9, Lake View Apartments", False, "Flat 9, Lake View Apartments"),
    ("house no 42, 7th cross rd hoodi", "house no 43", True, "house no 43, 7th cross rd hoodi"),
    ("house no 42, 7th cross rd hoodi", "8th cross rd hoodi", True, "house no 42, 8th cross rd hoodi"),
    ("Flat 12, Rose Apartments", "Rose Apartments", False, "Flat 12, Rose Apartments"),
])
def test_address_line_merge(old, new, correcting, merged) -> None:
    assert engine._merge_line1(old, new, correcting=correcting) == merged


async def test_a_full_new_line_at_the_read_back_replaces_and_a_number_replaces_the_number(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")
    cid = await start(ndr)
    await say(cid, "House 7, Lane 3, Aundh, near Post Office, 411007")
    await say(cid, "no, it is Flat 9, Lake View Apartments")
    assert template_keys(cid)[-1] == "confirm_address"
    await say(cid, "no, flat 11")
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []
    await say(cid, "yes")
    assert address_of(fake_tms, ndr["awb"]) == ("flat 11, Lake View Apartments", "Post Office", "411007")


def test_new_templates_exist_in_every_language_and_tone() -> None:
    kw = {"line1": "7th cross rd", "date": "Mon, 28 Dec", "slot": "evening (4–8pm)", "asked": "27 Dec",
          "city": "Mumbai"}
    for key in ("reattempt_noted", "ask_house_number", "ask_house_number_landmark", "ask_house_number_pincode",
                "ask_house_number_landmark_pincode", "confirm_reattempt_next", "confirm_reattempt_sunday"):
        texts = {(lang, tone): templates.render(key, lang, tone=tone, **kw)
                 for lang in templates.LANGUAGES for tone in templates.TONES}
        assert len({texts[(lang, "friendly")] for lang in templates.LANGUAGES}) == 4, key
        assert all(t and "{" not in t for t in texts.values()), key
    assert "Thank you" not in templates.render("ask_landmark", "hinglish")


@pytest.mark.parametrize("tms_today", [SATURDAY])
@pytest.mark.parametrize("language, text, yes, city", [
    (None, "mangalwar dopahar ko bhejna, mumbai ka address: flat 12, Sea Breeze, Juhu Tara road, juhu beach ke paas, "
     "400049", "haan", "Mumbai"),
    ("hi", "मंगलवार शाम, दिल्ली में भेजो: मकान 77, लाजपत नगर, सेंट्रल मार्केट के पास, 110024", "हाँ", "Delhi"),
    ("ta", "செவ்வாய் மதியம், hyd முகவரி: flat 9, Cyber Towers road, Madhapur, near Inorbit mall, 500081", "ஆம்",
     "Hyderabad"),
])
async def test_a_city_named_before_the_address_is_read_back_and_written(add_ndr, fake_tms, language, text, yes,
                                                                         city) -> None:
    ndr = add_ndr("FUTURE_DELIVERY_REQUESTED", language, address=BENGALURU)
    cid = await start(ndr)
    replies = await say(cid, text)
    assert template_keys(cid)[-2:] == ["reattempt_noted", "confirm_address"]
    assert city in replies[-1]
    await say(cid, yes)
    assert fake_tms.shipment(ndr["awb"])["address"]["city"] == city
    assert template_keys(cid)[-2:] == ["done_address", "confirm_reattempt_next"]
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 0


@pytest.mark.parametrize("text", ["address badalna h, flat 701, sobha dream acres", "पता बदलना है, मकान 5, गांधी रोड"])
async def test_the_change_request_never_reaches_the_read_back(add_ndr, fake_tms, text) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", address=BENGALURU)
    cid = await start(ndr)
    await say(cid, text)
    await say(cid, "near the temple, 560037")
    line1 = db.get_conversation(cid)["slots"]["line1"]
    assert "badal" not in line1 and "बदल" not in line1


# ---------------------------------------------------------------------------
# City follows the new pincode when the customer names none (live finding:
# a Bengaluru pincode on a Mumbai NDR was written with city "Mumbai").
# ---------------------------------------------------------------------------

MUMBAI = {"line1": "108, Civil Lines", "city": "Mumbai", "pincode": "400013"}


async def test_new_pincode_in_another_city_sets_that_city_and_reads_it_back(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE", address=MUMBAI)
    cid = await start(ndr)
    read_back = await say(cid, "Flat 42, 7th Cross Road, Hoodi, near Hoodi metro, 560038")
    assert template_keys(cid)[-1] == "confirm_address" and "Bengaluru" in read_back[-1]
    await say(cid, "yes")
    address = fake_tms.shipment(ndr["awb"])["address"]
    assert (address["city"], address["pincode"]) == ("Bengaluru", "560038")


async def test_pincode_in_the_ndr_city_keeps_the_city_without_extra_read_back_line(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE", address=MUMBAI)
    cid = await start(ndr)
    read_back = await say(cid, "Flat 7, Sea View, Bandra West, near Lilavati hospital, 400050")
    assert "City" not in read_back[-1]
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["address"]["city"] == "Mumbai"


async def test_a_city_the_customer_names_wins_over_the_pincode_prefix(add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE", address=MUMBAI)
    cid = await start(ndr)
    await say(cid, "Flat 3, Lake Road, Thane, near Viviana mall, 400601")  # 400 = Mumbai, customer says Thane
    await say(cid, "yes")
    assert fake_tms.shipment(ndr["awb"])["address"]["city"] == "Thane"
