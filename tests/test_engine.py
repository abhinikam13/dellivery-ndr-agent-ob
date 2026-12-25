"""Engine-level tests: safety guard, LLM fallback, scheduler, locks, ops actions.

The conversations here call `app.agent.engine` directly (the HTTP flows are
in `test_eval_api.py`), against the fake TMS from `conftest.py`.
"""
from __future__ import annotations

import asyncio
import json
import re
from datetime import timedelta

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
    assert any("already" in text for text in first + second)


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
    for text in ("yes", "Yes, tomorrow evening", "👍"):
        await say(cid, text)
        assert template_keys(cid)[-1] == "already_done"
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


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
    assert template_keys(cid)[-1] == "ask_line1"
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
