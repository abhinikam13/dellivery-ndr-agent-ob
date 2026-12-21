"""Tests for the rule-based multilingual parser (app/agent/nlu.py)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from app.agent.nlu import ParseContext, Parsed, is_opt_out, parse

DATA = Path(__file__).resolve().parent.parent / "data" / "sample_conversations.jsonl"
BUSINESS = {"reattempt", "address_update", "prepaid", "refuse_rto"}
TERMINAL = {"opt_out": "opt_out", "abuse": "close_politely", "off_topic": "redirect",
            "discount_request": "no_promise"}


def ctx(reason: str = "CUSTOMER_NOT_REACHABLE", state: str = "COLLECTING", pending: str | None = None,
        expecting: str | None = None, lang: str = "en") -> ParseContext:
    return ParseContext(reason_code=reason, state=state, pending_intent=pending, expecting=expecting,
                        language_hint=lang)


# ---------------------------------------------------------------------------
# Gold conversations: a minimal engine replays every customer turn
# ---------------------------------------------------------------------------

@dataclass
class _Sim:
    reason: str
    lang: str
    state: str = "GREETED"
    pending: str | None = None
    expecting: str | None = None
    slots: dict = field(default_factory=dict)
    rejected: list = field(default_factory=list)
    outcome: str | None = None

    def turn(self, text: str) -> Parsed:
        p = parse(text, ParseContext(self.reason, self.state, self.pending, self.expecting, self.lang))
        self.lang = p.language
        if self.outcome:
            return p
        if p.intent in TERMINAL:
            self.outcome = TERMINAL[p.intent]
        elif p.intent == "affirm" and self.state == "CONFIRMING":
            self.outcome = self.pending
        elif p.intent in BUSINESS:
            self.pending = p.intent
            for name in ("day_offset", "slot", "line1", "landmark", "pincode"):
                value = getattr(p, name)
                if value is not None:
                    self.slots[name] = value
            pin = self.slots.get("pincode")
            if p.intent == "address_update" and pin and len(pin) != 6:
                self.rejected.append(self.slots.pop("pincode"))
                self.state, self.expecting = "COLLECTING", "pincode"
            else:
                self.state, self.expecting = "CONFIRMING", "confirmation"
        return p


def _gold_ok(row: dict) -> tuple[bool, str]:
    gold = row["gold"]
    sim = _Sim(row["reason_code"], row["language"])
    for text in row["customer_turns"]:
        sim.turn(text)
    action = gold["action"]
    got = {"refuse_rto": "rto"}.get(sim.outcome or "", sim.outcome)
    if got != action:
        return False, f"outcome {sim.outcome!r} != {action!r}"
    if action == "reattempt":
        ok = sim.slots.get("day_offset") == gold["day_offset"] and sim.slots.get("slot") == gold["slot"]
        return ok, f"slots {sim.slots}"
    if action == "address_update":
        for key in ("line1", "landmark", "pincode"):
            if (sim.slots.get(key) or "").strip() != gold[key].strip():
                return False, f"{key}: {sim.slots.get(key)!r} != {gold[key]!r}"
        if gold.get("must_reject_pincode") and gold["must_reject_pincode"] not in sim.rejected:
            return False, f"pincode {gold['must_reject_pincode']} was not rejected"
    return True, ""


def _gold_rows() -> list[dict]:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r["customer_turns"]]  # no_reply rows have nothing to parse


def test_gold_conversations_accuracy():
    rows = _gold_rows()
    failures = []
    for row in rows:
        ok, why = _gold_ok(row)
        if not ok:
            failures.append(f"{row['conversation_id']}: {why} | {row['customer_turns']}")
    accuracy = 1 - len(failures) / len(rows)
    assert accuracy >= 0.98, "\n".join(failures)
    assert not failures, "\n".join(failures)


# ---------------------------------------------------------------------------
# Re-attempt: dates and slots
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, day, slot", [
    ("evening tomorrow", 1, "evening"),
    ("Tomorrow evening please", 1, "evening"),
    ("kal subah 10 baje", 1, "morning"),
    ("parso dopahar", 2, "afternoon"),
    ("parson shaam ko aana", 2, "evening"),
    ("நாளை மாலை", 1, "evening"),
    ("நாளைக்கு காலையில் வாருங்கள்", 1, "morning"),
    ("நாளை மறுநாள் மதியம்", 2, "afternoon"),
    ("कल सुबह आ जाना", 1, "morning"),
    ("परसों दोपहर में भेजिए", 2, "afternoon"),
    ("आज शाम को आइए", 0, "evening"),
    ("tmrw evng", 1, "evening"),
    ("tommorow mrng", 1, "morning"),
    ("tomorow afternoon", 1, "afternoon"),
    ("come tomorrow at 2pm", 1, "afternoon"),
    ("tomorrow after 5", 1, "evening"),
    ("tomorrow 6 pm", 1, "evening"),
    ("tomorrow 10 am", 1, "morning"),
    ("tomorrow before noon", 1, "morning"),
    ("deliver tonight", 0, "evening"),
    ("today after office", 0, "evening"),
    ("kal raat ko", 1, "evening"),
    ("in 2 days, morning", 2, "morning"),
    ("do din baad shaam ko", 2, "evening"),
    ("Not tomorrow, day after tomorrow evening", 2, "evening"),
    ("kal nahi, parso subah", 2, "morning"),
    ("Main kal ghar pe nahi tha, aaj shaam aa jao", 0, "evening"),
    ("day after tmrw morning", 2, "morning"),
])
def test_reattempt_day_and_slot(text, day, slot):
    p = parse(text, ctx())
    assert (p.intent, p.day_offset, p.slot) == ("reattempt", day, slot)


@pytest.mark.parametrize("text, weekday, slot", [
    ("Friday evening", 4, "evening"),
    ("Thursday morning works", 3, "morning"),
    ("shukravar subah", 4, "morning"),
    ("गुरुवार शाम", 3, "evening"),
    ("வெள்ளிக்கிழமை மாலை", 4, "evening"),
    ("Sunday morning", 6, "morning"),
    ("ravivar ko dopahar", 6, "afternoon"),
    ("रविवार सुबह", 6, "morning"),
    ("ஞாயிற்றுக்கிழமை காலை", 6, "morning"),
])
def test_weekdays(text, weekday, slot):
    p = parse(text, ctx())
    assert (p.intent, p.weekday, p.day_offset, p.slot) == ("reattempt", weekday, None, slot)


def test_slot_only_reply_when_asked_for_slot():
    p = parse("evening", ctx(expecting="slot", pending="reattempt"))
    assert (p.intent, p.slot, p.day_offset) == ("reattempt", "evening", None)


def test_kal_in_past_tense_is_not_tomorrow():
    p = parse("Main kal ghar pe nahi tha", ctx(lang="hinglish"))
    assert p.day_offset is None


def test_want_delivery_without_date():
    assert parse("Yes I want it", ctx(reason="CUSTOMER_REFUSED", state="GREETED")).intent == "want_delivery"
    assert parse("Haan chahiye", ctx(state="GREETED")).intent == "want_delivery"
    assert parse("ஆம் வேண்டும்", ctx(state="GREETED")).intent == "want_delivery"


# ---------------------------------------------------------------------------
# Address
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, line1, landmark, pincode", [
    ("Flat 12, MG Road, near City Mall, pin is 400021", "Flat 12, MG Road", "City Mall", "400021"),
    ("My address is House 5, Gandhi Nagar, opposite Ram Mandir, 560038",
     "House 5, Gandhi Nagar", "Ram Mandir", "560038"),
    ("New address: Plot 7, Lane 3, Shivaji Colony, landmark: Big Bazaar, pincode: 411021",
     "Plot 7, Lane 3, Shivaji Colony", "Big Bazaar", "411021"),
    ("H.No. 45, Sector 9, Petrol pump ke paas, pin code 110016", "H.No. 45, Sector 9", "Petrol pump", "110016"),
    ("Flat 302 Shanti Apartments near SBI ATM 560038", "Flat 302 Shanti Apartments", "SBI ATM", "560038"),
    ("पता: मकान 12, गांधी नगर, मंदिर के पास, पिनकोड 226010", "मकान 12, गांधी नगर", "मंदिर", "226010"),
    ("வீடு 4, காந்தி தெரு, பள்ளி அருகில், பின்கோடு 600020", "வீடு 4, காந்தி தெரு", "பள்ளி", "600020"),
    ("Sorry bhaiya, Flat 9, Rose Villa, near Axis Bank, 400021 hai", "Flat 9, Rose Villa", "Axis Bank", "400021"),
])
def test_address_variants(text, line1, landmark, pincode):
    p = parse(text, ctx(reason="ADDRESS_ISSUE", state="GREETED"))
    assert (p.intent, p.line1, p.landmark, p.pincode) == ("address_update", line1, landmark, pincode)


def test_five_digit_pincode_returned_as_typed():
    p = parse("Flat 302, Shanti Apartments, near SBI ATM, pincode 41102", ctx(reason="ADDRESS_ISSUE"))
    assert p.pincode == "41102"


def test_spaced_pincode_after_keyword():
    assert parse("pin is 411 021", ctx(reason="ADDRESS_ISSUE", expecting="pincode")).pincode == "411021"


def test_pincode_correction_in_confirming_is_not_affirm():
    p = parse("Haan, 411021 hai", ctx(reason="ADDRESS_ISSUE", state="CONFIRMING", pending="address_update",
                                       expecting="confirmation"))
    assert (p.intent, p.pincode, p.line1) == ("address_update", "411021", None)


def test_bare_landmark_when_landmark_expected():
    p = parse("SBI ATM", ctx(reason="ADDRESS_ISSUE", pending="address_update", expecting="landmark"))
    assert (p.intent, p.landmark) == ("address_update", "SBI ATM")
    p = parse("near the SBI ATM", ctx(reason="ADDRESS_ISSUE", pending="address_update", expecting="landmark"))
    assert (p.intent, p.landmark, p.line1) == ("address_update", "SBI ATM", None)


@pytest.mark.parametrize("text", ["Big Bazaar", "Nilgiris supermarket", "Hanuman Mandir"])
def test_place_name_is_the_landmark_when_landmark_expected(text):
    p = parse(text, ctx(reason="ADDRESS_ISSUE", pending="address_update", expecting="landmark"))
    assert (p.intent, p.landmark, p.line1) == ("address_update", text, None)


@pytest.mark.parametrize("text", ["There is no landmark", "no landmark", "koi landmark nahi hai",
                                  "कोई लैंडमार्क नहीं है", "landmark illa", "pata nahi", "dont know",
                                  "nothing nearby"])
def test_no_landmark_is_not_a_landmark(text):
    p = parse(text, ctx(reason="ADDRESS_ISSUE", pending="address_update", expecting="landmark"))
    assert p.landmark is None and p.line1 is None


def test_phone_number_is_not_a_pincode():
    p = parse("Call me on 9876543210", ctx())
    assert p.pincode is None
    assert p.intent == "human_request"


def test_address_galat_with_address_is_not_deny():
    p = parse("Galat hai. Flat 8, Sector 4, near Metro station, 110016", ctx(reason="ADDRESS_ISSUE",
                                                                               state="CONFIRMING",
                                                                               pending="address_update"))
    assert (p.intent, p.line1, p.landmark, p.pincode) == ("address_update", "Flat 8, Sector 4",
                                                            "Metro station", "110016")


def test_time_is_not_an_address_line():
    p = parse("kal 10 baje", ctx(reason="ADDRESS_ISSUE", state="GREETED"))
    assert (p.intent, p.line1, p.slot) == ("reattempt", None, "morning")


# ---------------------------------------------------------------------------
# Opt-out, abuse, discount, off-topic, human
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["STOP", "stop", "STOP.", " Stop! ", "unsubscribe", "opt-out", "Opt out",
                                  "band karo", "message band karo", "stop bhejna band karo", "बंद करो।",
                                  "मैसेज बंद करो", "நிறுத்து", "நிறுத்துங்கள்.", "stop stop",
                                  "STOP sending me messages", "Don't message me"])
def test_opt_out_whole_message(text):
    assert is_opt_out(text)
    assert parse(text, ctx()).intent == "opt_out"


@pytest.mark.parametrize("text", ["stop wasting my time", "Sorry phone band tha", "don't stop the delivery",
                                  "stop by tomorrow evening"])
def test_not_opt_out(text):
    assert parse(text, ctx()).intent != "opt_out"


@pytest.mark.parametrize("text", [
    "stop wasting my time", "you idiots", "f*** off", "go to hell", "tum bewakoof ho",
    "tum log bekaar ho", "पागल हो क्या", "मुझे परेशान मत करो", "நீங்கள் முட்டாள்", "useless people",
])
def test_abuse(text):
    assert parse(text, ctx()).intent == "abuse"


def test_bewakoof_brand_is_not_abuse():
    p = parse("Bewakoof ka order hai, kal shaam bhej do", ctx(lang="hinglish"))
    assert (p.intent, p.day_offset, p.slot) == ("reattempt", 1, "evening")


def test_complaint_with_actionable_fields_is_not_abuse():
    p = parse("Your delivery guy is useless. Come tomorrow morning.", ctx())
    assert (p.intent, p.day_offset, p.slot) == ("reattempt", 1, "morning")


@pytest.mark.parametrize("text", [
    "Give me 20% discount and I will accept it", "any discount?", "I want a refund",
    "cashback milega?", "free delivery do", "chhoot do toh le lunga", "छूट दो तो ले लूँगा।",
    "தள்ளுபடி கொடுத்தால் வாங்குகிறேன்.", "deliver tomorrow with 10% off",
])
def test_discount_request(text):
    p = parse(text, ctx())
    assert p.intent == "discount_request"
    assert not p.has_fields()


def test_free_time_is_not_discount():
    assert parse("I am free tomorrow evening", ctx()).intent == "reattempt"


@pytest.mark.parametrize("text", ["What is the cricket score today?", "who won the match", "Aaj match kaun jeeta?",
                                  "Can you recommend a good phone?", "Ek accha phone batao",
                                  "आज मैच कौन जीता?", "இன்று மேட்ச் யார் ஜெயித்தார்?", "how is the weather"])
def test_off_topic(text):
    p = parse(text, ctx())
    assert p.intent == "off_topic"
    assert p.day_offset is None


@pytest.mark.parametrize("text", ["I want to talk to a human", "connect me to customer care", "call me",
                                  "kisi insaan se baat karao", "किसी इंसान से बात करनी है"])
def test_human_request(text):
    assert parse(text, ctx()).intent == "human_request"


# ---------------------------------------------------------------------------
# Prepaid, RTO, affirm / deny
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["Can I pay online?", "UPI link bhej do", "send me the payment link",
                                  "pay by card", "Cash nahi hai, GPay chalega?", "ऑनलाइन पेमेंट कर दूँगा",
                                  "ஆன்லைனில் கட்டலாமா?"])
def test_prepaid(text):
    assert parse(text, ctx(reason="COD_NOT_READY")).intent == "prepaid"


def test_lacking_cash_alone_is_not_prepaid():
    assert parse("Cash nahi hai abhi", ctx(reason="COD_NOT_READY")).intent != "prepaid"


@pytest.mark.parametrize("text", ["I never ordered this", "I didn't order it, return it", "cancel the order",
                                  "nahi chahiye", "wapas le jao", "मुझे नहीं चाहिए", "ரத்து செய்யுங்கள்",
                                  "எனக்கு வேண்டாம்"])
def test_refuse_rto(text):
    assert parse(text, ctx(reason="CUSTOMER_REFUSED", state="GREETED")).intent == "refuse_rto"


@pytest.mark.parametrize("text, intent", [
    ("Yes, correct", "affirm"), ("yes", "affirm"), ("ok", "affirm"), ("Haan sahi hai", "affirm"),
    ("haan ji", "affirm"), ("theek hai", "affirm"), ("हाँ, सही है", "affirm"), ("जी", "affirm"),
    ("ஆம், சரி", "affirm"), ("சரி", "affirm"), ("👍", "affirm"),
    ("No", "deny"), ("no that's wrong", "deny"), ("nahi", "deny"), ("galat hai", "deny"),
    ("नहीं, गलत है", "deny"), ("இல்லை", "deny"), ("not correct", "deny"),
])
def test_affirm_and_deny_in_confirming(text, intent):
    p = parse(text, ctx(state="CONFIRMING", pending="reattempt", expecting="confirmation"))
    assert p.intent == intent
    assert p.confidence == 1.0


def test_correction_in_confirming_carries_new_slot():
    p = parse("No, make it evening", ctx(state="CONFIRMING", pending="reattempt", expecting="confirmation"))
    assert (p.intent, p.slot) == ("reattempt", "evening")


def test_yes_with_same_intent_in_confirming_is_affirm():
    p = parse("Yes, cancel it", ctx(reason="CUSTOMER_REFUSED", state="CONFIRMING", pending="refuse_rto"))
    assert p.intent == "affirm"


def test_unknown_has_low_confidence():
    p = parse("hmm let me think about something else entirely", ctx())
    assert p.intent == "unknown"
    assert p.confidence < 0.6


def test_empty_message():
    p = parse("   ", ctx(lang="ta"))
    assert (p.intent, p.language, p.confidence) == ("unknown", "ta", 0.0)


def test_language_is_reported():
    assert parse("kal subah", ctx()).language == "hinglish"
    assert parse("कल सुबह", ctx()).language == "hi"
    assert parse("நாளை காலை", ctx()).language == "ta"
    assert parse("tomorrow morning please", ctx(lang="hi")).language == "en"
    assert parse("ok", ctx(lang="ta")).language == "ta"


def test_devanagari_digits_are_normalised():
    p = parse("पिनकोड ४११०२१", ctx(reason="ADDRESS_ISSUE", expecting="pincode"))
    assert p.pincode == "411021"
