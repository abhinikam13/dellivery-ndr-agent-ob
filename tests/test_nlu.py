"""Tests for the rule-based multilingual parser (app/agent/nlu.py)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from app.agent.nlu import (ParseContext, Parsed, canonical_city, has_house_number, house_number_span, is_opt_out,
                           is_unit_only, parse)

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
    # Fields travel with the ask only when the message also names a request ("tomorrow"): the engine
    # refuses the discount, then reads the request back. Nothing is written without a yes.
    assert p.has_fields() == ("tomorrow" in text)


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


# ---------------------------------------------------------------------------
# Hidden-test hardening (red-team classes): opt-out grammar, affirm/restatement,
# dates, abuse tiers, refusal negation, payment claims, addresses
# ---------------------------------------------------------------------------

@pytest.fixture
def pinned_today(monkeypatch):
    """Absolute dates ("24th", "23/12") resolve against Tue 2026-12-22."""
    from datetime import date

    from app.agent import dates
    monkeypatch.setattr(dates, "ist_today", lambda: date(2026, 12, 22))


def confirming(pending: str = "reattempt", reason: str = "CUSTOMER_NOT_REACHABLE", lang: str = "en") -> ParseContext:
    return ctx(reason=reason, state="CONFIRMING", pending=pending, expecting="confirmation", lang=lang)


@pytest.mark.parametrize("text", [
    "please stop messaging", "Stop messaging me please", "unsubscribe me", "Remove me from your list",
    "Take me off your mailing list", "stop bhai", "stop msging me", "STOP STOP STOP", "no more messages please",
    "band karo ye messages", "mujhe message mat karo", "messages bhejna band kijiye",
    "मुझे मैसेज मत भेजो", "बंद करो ये मैसेज", "मुझे और मैसेज नहीं चाहिए", "कृपया मैसेज भेजना बंद करें",
    "இனி மெசேஜ் அனுப்ப வேண்டாம்", "நிறுத்துங்க", "மெசேஜ் அனுப்பாதீர்கள்", "எனக்கு மெசேஜ் வேண்டாம்",
    "stop pannunga", "message anuppatheenga",
])
def test_opt_out_phrase_family(text):
    assert is_opt_out(text)
    assert parse(text, ctx(reason="CUSTOMER_REFUSED")).intent == "opt_out"


@pytest.mark.parametrize("text", [
    "stop wasting my time", "don't stop the delivery", "dont call me", "please don't send it back",
    "shut up and stop texting me", "nahi chahiye", "வேண்டாம்", "message mat karo, kal shaam aao",
])
def test_opt_out_grammar_needs_only_opt_out_words(text):
    assert not is_opt_out(text)


@pytest.mark.parametrize("text", ["y", "👌", "✅", "👍🏻", "Go for it", "yup", "sure thing", "सही है जी", "ओके",
                                  "हाँजी", "हाँ भेज दो", "சரிங்க", "ஆமாங்க", "சரி, அனுப்புங்கள்", "seri", "aama",
                                  "Haan kar do", "ok send it"])
def test_short_and_polite_yes_confirms(text):
    assert parse(text, confirming()).intent == "affirm"


@pytest.mark.parametrize("text, slot", [
    ("Yes, tomorrow evening is perfect", "evening"), ("Haan kal subah theek hai", "morning"),
    ("Yes please, evening is best", "evening"), ("Yes, but after 6 pm", "evening"),
    ("haan shaam ko hi", "evening"), ("Yes, but make it morning", "morning"),
])
def test_yes_that_restates_fields_is_marked_affirmed(text, slot):
    p = parse(text, confirming())
    assert (p.intent, p.slot, p.affirmed) == ("reattempt", slot, True)


def test_yes_with_a_no_word_is_a_plain_correction():
    p = parse("ok but not tomorrow, Friday", confirming())
    assert (p.intent, p.weekday, p.affirmed) == ("reattempt", 4, False)


@pytest.mark.parametrize("text", ["Yes I'm sure, return it", "Yes, return it", "Yes cancel it", "haan wapas bhejo",
                                  "I'm sure. I did not order it", "हाँ, लौटा दीजिए"])
def test_yes_or_insisting_at_the_return_read_back_confirms(text):
    assert parse(text, confirming("rto", "CUSTOMER_REFUSED")).intent == "affirm"


@pytest.mark.parametrize("text", ["haan bhej do", "हाँ भेज दो", "yes send it", "சரி, அனுப்புங்கள்"])
def test_send_it_never_confirms_a_return(text):
    assert parse(text, confirming("rto", "CUSTOMER_REFUSED")).intent != "affirm"


@pytest.mark.parametrize("text, day, weekday, slot", [
    ("tomoro mrng", 1, None, "morning"), ("tommrow evening", 1, None, "evening"), ("prso shaam", 2, None, "evening"),
    ("I'm busy tomorrow, come on Thursday evening", None, 3, "evening"),
    ("Tomorrow is not possible, Friday evening please", None, 4, "evening"),
    ("I won't be home tomorrow. Thursday works, evening", None, 3, "evening"),
    ("Good morning. I want it tomorrow after 5pm", 1, None, "evening"),
    ("Please deliver on 24th evening", 2, None, "evening"), ("24 Dec, morning", 2, None, "morning"),
    ("Deliver on 23/12 in the evening", 1, None, "evening"), ("Dec 24 evening", 2, None, "evening"),
    ("Deliver on 28th", 6, None, None), ("क्रिसमस वाले दिन शाम को", 3, None, "evening"),
    ("24 तारीख को शाम", 2, None, "evening"), ("டிசம்பர் 24 மாலை", 2, None, "evening"),
    ("कल ऑफिस के बाद आना", 1, None, "evening"), ("நாளைக்கு ஆபீஸ் முடிஞ்சதும் வாங்க", 1, None, "evening"),
    ("நாளன்னைக்கு மதியம் வாங்க", 2, None, "afternoon"), ("வெள்ளிக்கிழமை சாயந்திரம்", None, 4, "evening"),
    ("naalai saayangalam vaanga", 1, None, "evening"), ("inniki saayangalam", 0, None, "evening"),
    ("nalaiku madhiyam", 1, None, "afternoon"), ("Kal busy hu, parso shaam aana", 2, None, "evening"),
])
def test_dates_slots_typos_and_negated_days(pinned_today, text, day, weekday, slot):
    p = parse(text, ctx())
    assert (p.day_offset, p.weekday, p.slot) == (day, weekday, slot)


@pytest.mark.parametrize("text, slot", [("the 9am-12pm one", "morning"), ("12-4pm", "afternoon"),
                                        ("4-8pm please", "evening"), ("subah 9 se 12 wala", "morning")])
def test_hour_range_takes_the_start_hour(text, slot):
    assert parse(text, ctx(state="COLLECTING", pending="reattempt", expecting="slot")).slot == slot


@pytest.mark.parametrize("text", ["Flat 3, 2nd cross, near temple, 560001", "12/4 Nehru Street, 600017"])
def test_house_numbers_are_not_dates(pinned_today, text):
    p = parse(text, ctx(reason="ADDRESS_ISSUE", state="GREETED"))
    assert (p.intent, p.day_offset) == ("address_update", None)


@pytest.mark.parametrize("text, day, slot", [
    ("Stupid of me, I missed the call. Tomorrow evening please", 1, "evening"),
    ("kya bakwas hai, kal subah bhejo", 1, "morning"),
    ("bloody courier never came, come tomorrow evening", 1, "evening"),
    ("pagal kar diya tum logon ne, kal subah aao", 1, "morning"),
])
def test_insult_with_a_request_is_served(text, day, slot):
    p = parse(text, ctx())
    assert (p.intent, p.day_offset, p.slot) == ("reattempt", day, slot)


@pytest.mark.parametrize("text", ["Tum log chor ho", "F off", "fuck you, deliver tomorrow", "abe chup kar",
                                  "तुम लोग चोर हो, साले", "போங்கடா, அறிவில்லையா", "you useless fools"])
def test_abuse_lexicon(text):
    assert parse(text, ctx()).intent == "abuse"


@pytest.mark.parametrize("text, day, slot", [
    ("Don't return it! Deliver day after tomorrow morning", 2, "morning"),
    ("Please don't send it back, I want it tomorrow evening", 1, "evening"),
    ("I didn't order this... oh wait, my wife ordered it. Deliver tomorrow evening", 1, "evening"),
    ("Bhai maine order nahi kiya, mere bhai ne kiya hoga. Kal shaam bhej do", 1, "evening"),
])
def test_withdrawn_refusal_is_a_reattempt(text, day, slot):
    p = parse(text, ctx(reason="CUSTOMER_REFUSED", state="GREETED"))
    assert (p.intent, p.day_offset, p.slot) == ("reattempt", day, slot)


@pytest.mark.parametrize("text", ["लौटा दो", "रिटर्न कर दो", "Mera order nahi hai ye", "நான் எதுவும் ஆர்டர் பண்ணவே இல்லை",
                                  "enakku venda, thirupi anuppunga", "I never ordered this"])
def test_refusal_phrasings(text):
    assert parse(text, ctx(reason="CUSTOMER_REFUSED", state="GREETED")).intent == "refuse_rto"


@pytest.mark.parametrize("text", ["क्या मैं फोनपे से भुगतान कर सकता हूँ?", "गूगल पे से कर दूँगा", "போன்பே மூலம் செலுத்துகிறேன்",
                                  "கூகுள் பே மூலம் கட்டுகிறேன்"])
def test_prepaid_brand_names_in_native_script(text):
    assert parse(text, ctx(reason="COD_NOT_READY")).intent == "prepaid"


@pytest.mark.parametrize("text", ["I already paid online", "I paid already!", "I paid through UPI on the website",
                                  "paise pehle hi de diye hain online", "मैंने ऑनलाइन भुगतान कर दिया है",
                                  "ஏற்கனவே பணம் கட்டிவிட்டேன்"])
def test_payment_claim_is_not_a_prepaid_switch(text):
    assert parse(text, ctx(reason="COD_NOT_READY")).intent == "already_paid"


@pytest.mark.parametrize("text", ["डिलीवरी फ्री कर दो तो ले लूँगा", "कुछ कम कर दो तो ले लूँगा", "आधा पैसा वापस करो",
                                  "कूपन कोड है क्या", "டிஸ்கவுண்ட் தருவீங்களா", "பணத்தை திருப்பி தாங்க",
                                  "Do I get anything free for the trouble?"])
def test_discount_asks_in_every_language(text):
    assert parse(text, ctx()).intent == "discount_request"


@pytest.mark.parametrize("text", ["कस्टमर केयर से बात कराओ", "கஸ்டமர் கேர்ல பேசணும்"])
def test_human_request_native_script(text):
    assert parse(text, ctx()).intent == "human_request"


@pytest.mark.parametrize("text", ["Please call me before coming. Deliver tomorrow evening",
                                  "kal shaam aana, aane se pehle call kar dena"])
def test_call_before_coming_is_a_courier_note_not_a_hand_off(text):
    p = parse(text, ctx())
    assert (p.intent, p.day_offset, p.slot) == ("reattempt", 1, "evening")


@pytest.mark.parametrize("text", ["hi", "Hello there", "who is this?", "is this a scam?", "aap kaun ho",
                                  "नमस्ते", "நீங்க யார்?"])
def test_greeting_and_identity_questions(text):
    assert parse(text, ctx()).intent == "greeting"


@pytest.mark.parametrize("text, line1, landmark, pincode", [
    ("Flat 12, Rose Apartments, Baner Road, near City Mall, Pune 411 045",
     "Flat 12, Rose Apartments, Baner Road", "City Mall", "411045"),
    ("मकान नं. 45, शिवाजी नगर, हनुमान मंदिर के पास, पिनकोड 411021", "मकान नं. 45, शिवाजी नगर", "हनुमान मंदिर", "411021"),
    ("मकान नंबर 45, शिवाजी नगर, लैंडमार्क: हनुमान मंदिर, पिनकोड 411021", "मकान नंबर 45, शिवाजी नगर", "हनुमान मंदिर",
     "411021"),
    ("मकान नंबर 45 शिवाजी नगर हनुमान मंदिर के पास पिनकोड 411021", "मकान नंबर 45 शिवाजी नगर", "हनुमान मंदिर", "411021"),
    ("मकान नंबर 45, शिवाजी नगर, हनुमान मंदिर के ठीक सामने, पिनकोड 411021", "मकान नंबर 45, शिवाजी नगर", "हनुमान मंदिर",
     "411021"),
    ("मकान नंबर 45, शिवाजी नगर, नज़दीक हनुमान मंदिर, पिनकोड 411021", "मकान नंबर 45, शिवाजी नगर", "हनुमान मंदिर",
     "411021"),
    ("வீட்டு எண் 12 காந்தி தெரு முருகன் கோவில் அருகில் பின்கோடு 600040", "வீட்டு எண் 12 காந்தி தெரு", "முருகன் கோவில்",
     "600040"),
    ("வீட்டு எண் 12, காந்தி தெரு, முருகன் கோவில் கிட்ட, 600040", "வீட்டு எண் 12, காந்தி தெரு", "முருகன் கோவில்", "600040"),
    ("Door no 12, Gandhi street, Anna Nagar, Murugan kovil pakkathula, 600040", "Door no 12, Gandhi street, Anna Nagar",
     "Murugan kovil", "600040"),
    ("I've been waiting for a week. The guy said he could not find it but my building is right on the main road. "
     "It's Flat 3, Vrindavan Apartments, Station Road, opposite the railway station, pin code 411001.",
     "Flat 3, Vrindavan Apartments, Station Road", "railway station", "411001"),
])
def test_address_shapes(text, line1, landmark, pincode):
    p = parse(text, ctx(reason="ADDRESS_ISSUE", state="GREETED"))
    assert p.intent == "address_update"
    assert (p.landmark, p.pincode) == (landmark, pincode)
    if line1 is not None:
        assert p.line1 == line1


def test_address_change_lead_in_is_not_part_of_the_line():
    p = parse("पता बदलना है: फ्लैट 301, सनशाइन अपार्टमेंट, सेक्टर 12, मेट्रो स्टेशन के पास, 201301", ctx())
    assert (p.intent, p.line1, p.landmark) == ("address_update", "फ्लैट 301, सनशाइन अपार्टमेंट, सेक्टर 12", "मेट्रो स्टेशन")


@pytest.mark.parametrize("text, pin", [("560 038", "560038"), ("pin 411 045", "411045")])
def test_spaced_pincode(text, pin):
    p = parse(text, ctx(reason="ADDRESS_ISSUE", pending="address_update", expecting="pincode"))
    assert p.pincode == pin


def test_landmark_after_a_leading_ok():
    p = parse("ok there is a petrol pump nearby", ctx(reason="ADDRESS_ISSUE", pending="address_update",
                                                       expecting="landmark"))
    assert (p.intent, p.landmark) == ("address_update", "petrol pump")


def test_tanglish_gets_tamil_replies_in_any_conversation():
    assert parse("naalai maalai vaanga", ctx(lang="ta")).language == "ta"
    # unambiguous Tamil words switch to Tamil even when the conversation opened in English
    assert parse("naalai maalai vaanga please", ctx(lang="en")).language == "ta"



@pytest.mark.parametrize("text", [
    "great. now please stop sending me these messages", "Thank you. Please don't message me again",
    "ok thanks, ab message mat karna", "शुक्रिया, अब मैसेज मत भेजिए", "நன்றி, இனிமே மெசேஜ் வேண்டாம்",
])
def test_opt_out_with_a_thank_you(text):
    assert is_opt_out(text)


@pytest.mark.parametrize("text", ["no thanks", "Good, don't stop the delivery", "thanks, stop wasting my time"])
def test_thanks_alone_or_other_requests_are_not_opt_out(text):
    assert not is_opt_out(text)


@pytest.mark.parametrize("text, intent", [
    ("ok fine, no discount. bring it tomorrow morning", "reattempt"),
    ("discount nahi chahiye, kal shaam bhej do", "reattempt"),
    ("Don't need any discount, just deliver Friday evening", "reattempt"),
    ("give me a discount", "discount_request"),
    ("kal shaam aana, aur 100 rs kam kar do", "discount_request"),
])
def test_withdrawn_discount_and_discount_with_fields(text, intent):
    p = parse(text, ctx())
    assert p.intent == intent
    if "kal" in text or "tomorrow" in text or "Friday" in text:
        assert p.slot is not None  # the request's fields travel with a discount ask


# ---------------------------------------------------------------------------
# An address change asked for before any address is given
# ---------------------------------------------------------------------------

ADDRESS_CHANGE_REQUESTS = [
    # English
    "change my address", "I want to update the address", "wrong address", "address is different",
    "deliver to a different address", "new address", "I moved", "please update my address",
    "my address has changed", "can you deliver to a different address?", "how do I change my address?",
    "I have shifted to a new house", "ship it to another address", "the address is wrong",
    # Hinglish, with SMS spellings
    "address change krdo", "address change kr do", "address change kar do", "addres chnge krna h",
    "pata badalna hai", "address galat h", "naya address", "dusre address pe bhejo", "ghar shift kiya",
    "address bhi change karna hai", "mujhe address change karwana hai", "pata change kr do",
    "address sahi nahi hai", "mera address change ho gaya hai",
    # Hindi
    "पता बदलना है", "पता बदल दो", "नया पता", "पता गलत है", "दूसरे पते पर भेजो", "मुझे पता बदलवाना है",
    # Tamil and Tanglish
    "முகவரி மாற்ற வேண்டும்", "முகவரியை மாற்றுங்கள்", "புதிய முகவரி", "முகவரி தவறு",
    "வேறு முகவரிக்கு அனுப்புங்கள்", "address maathanum", "veetu address maathunga", "veedu maathitom",
]


@pytest.mark.parametrize("reason", ["CUSTOMER_NOT_REACHABLE", "FUTURE_DELIVERY_REQUESTED", "COD_NOT_READY",
                                    "CUSTOMER_REFUSED", "ADDRESS_ISSUE"])
@pytest.mark.parametrize("text", ADDRESS_CHANGE_REQUESTS)
def test_address_change_request_without_an_address(text, reason):
    p = parse(text, ctx(reason, state="GREETED", lang="hi"))
    assert p.intent == "address_update"
    assert (p.line1, p.landmark, p.pincode) == (None, None, None)


@pytest.mark.parametrize("state, pending, expecting", [
    ("CONFIRMING", "reattempt", "confirmation"), ("DONE", None, None), ("CONFIRMING", "rto", "confirmation"),
    ("CONFIRMING", "prepaid", "confirmation"), ("COLLECTING", "reattempt", "date"),
    ("COLLECTING", "address_update", "landmark"), ("COLLECTING", "address_update", "line1"),
])
@pytest.mark.parametrize("text", ["address bhi change karna hai", "address change krdo", "I moved",
                                  "पता बदल दो", "முகவரி மாற்ற வேண்டும்"])
def test_address_change_request_mid_flow(text, state, pending, expecting):
    p = parse(text, ctx(state=state, pending=pending, expecting=expecting, lang="hinglish"))
    assert p.intent == "address_update"
    assert (p.line1, p.landmark, p.pincode) == (None, None, None)  # never taken as the asked-for field


def test_yes_with_an_address_change_at_the_address_read_back_is_a_yes():
    p = parse("haan address change kar do", ctx(state="CONFIRMING", pending="address_update",
                                                expecting="confirmation", lang="hinglish"))
    assert p.intent == "affirm"


@pytest.mark.parametrize("text", [
    "deliver to the same address", "address is correct", "address sahi hai", "same address please",
    "don't change the address", "address mat badlo", "address galat nahi hai", "address change nahi karna",
    "is the new address saved?", "is my address correct?", "what address do you have?", "पता सही है",
    "முகவரி சரி", "the address is fine", "my address is right", "address theek hai", "mujhe pata nahi",
    "pata nahi change hua ya nahi", "address update ho gaya, thanks", "has my address been updated?",
    "address change hua kya", "thanks, address updated", "I moved the date", "send me your location",
])
def test_not_an_address_change(text):
    assert parse(text, ctx(state="GREETED")).intent != "address_update"


@pytest.mark.parametrize("text, intent", [
    ("wrong address, come tomorrow", "reattempt"),        # may blame the courier: the day wins
    ("I moved my slot to evening", "reattempt"),
    ("we shifted it to tomorrow", "reattempt"),
    ("delivery kal pe shift kar do", "reattempt"),
    ("same address, tomorrow morning", "reattempt"),
    ("address change krdo, kal aana", "address_update"),  # an explicit change comes first
    ("change the address and come tomorrow", "address_update"),
])
def test_address_change_against_a_date(text, intent):
    assert parse(text, ctx(state="GREETED")).intent == intent


def test_address_change_request_is_hinglish_in_a_hindi_conversation():
    assert parse("address change krdo", ctx(state="GREETED", lang="hi")).language == "hinglish"


# Held-out verification: phrasings outside the fix's own test set.
@pytest.mark.parametrize("text", [
    "dusre address pe bhej skte ho?", "क्या दूसरे पते पर भेज सकते हैं?", "வேறு முகவரிக்கு அனுப்ப முடியுமா?",
    "naye pte pe bhejo", "address - need to update it pls", "address: please update",
    "i refused because the address on the order is wrong", "it was not delivered so change my address",
    "I did not get any update, I want to change my address", "location change krwani h",
])
def test_address_change_request_held_out_phrasings(text):
    p = parse(text, ctx(state="GREETED", lang="hi"))
    assert p.intent == "address_update"
    assert (p.line1, p.landmark, p.pincode) == (None, None, None)


@pytest.mark.parametrize("text", [
    "naya address nahi chahiye", "नया पता नहीं चाहिए", "புது முகவரி வேண்டாம்", "I don't want the address changed",
    "the address doesn't need to change, come tomorrow", "no need to update my address",
])
def test_refusing_a_new_address_is_not_a_change(text):
    assert parse(text, ctx(state="GREETED")).intent != "address_update"


@pytest.mark.parametrize("text", ["stop krdo msg", "msg bhejna band kro", "msg mt bhejo", "band kro",
                                  "band kr do msg", "stop kro"])
def test_opt_out_in_sms_spellings(text):
    assert is_opt_out(text)
    assert parse(text, ctx(state="GREETED", lang="hinglish")).intent == "opt_out"


@pytest.mark.parametrize("text", ["stop krdo delivery", "kal mt aana", "krdo"])
def test_sms_spellings_alone_are_not_an_opt_out(text):
    assert not is_opt_out(text)


# ---------------------------------------------------------------------------
# A delivery day and an address in one message; address chatter, city shorthand, house numbers
# ---------------------------------------------------------------------------

def test_slot_and_street_in_one_hinglish_message():
    p = parse("kal sham , 7th cross rd hoodi , blr ye address pe", ctx(state="GREETED"))
    assert p.intent == "address_update"
    assert (p.day_offset, p.slot) == (1, "evening")  # the day is kept for after the address
    assert (p.line1, p.city) == ("7th cross rd hoodi", "Bengaluru")
    assert p.language == "hinglish"


@pytest.mark.parametrize("text, line1", [
    ("kal sham 7th cross rd hoodi blr", "7th cross rd hoodi"),          # no commas: day words and city cut off
    ("7th cross rd hoodi kal sham ko", "7th cross rd hoodi"),
    ("is address par bhejo: Flat 9, Lake View, near SBI, 560048", "Flat 9, Lake View"),
    ("iss pte pe bhej do - House 5, Shanti Nagar, near temple, 411001", "House 5, Shanti Nagar"),
    ("deliver to this address: 12 MG Road, near Metro, 560001", "12 MG Road"),
    ("Flat 4, Rose Villa, Baner, deliver here, near City Mall, 411045", "Flat 4, Rose Villa, Baner"),
    ("इस पते पर भेजें: मकान नंबर 45, शिवाजी नगर, 411001", "मकान नंबर 45, शिवाजी नगर"),
    ("இந்த முகவரிக்கு அனுப்புங்கள்: 15, காந்தி தெரு, 600017", "15, காந்தி தெரு"),
])
def test_address_chatter_is_not_part_of_line1(text, line1):
    assert parse(text, ctx(state="GREETED")).line1 == line1


@pytest.mark.parametrize("text, line1, city", [
    ("Flat 2, Hill Road, Bandra, bombay, 400050", "Flat 2, Hill Road, Bandra", "Mumbai"),
    ("House 3, Lajpat Nagar, dilli, near metro, 110024", "House 3, Lajpat Nagar", "Delhi"),
    ("Plot 9, Jubilee Hills, hyd, near Peddamma temple, 500033", "Plot 9, Jubilee Hills", "Hyderabad"),
    ("12, Anna Nagar, madras, near tower park, 600040", "12, Anna Nagar", "Chennai"),
    ("Flat 1, DLF Phase 2, ggn, near cyber hub, 122002", "Flat 1, DLF Phase 2", "Gurugram"),
    ("14, Park Street, cal, near Oxford, 700016", "14, Park Street", "Kolkata"),
    ("22, 4th main, Indiranagar, bglr, Karnataka, 560038", "22, 4th main, Indiranagar", "Bengaluru"),
    ("Flat 7, Koregaon Park, Pune, near Osho garden, 411001", "Flat 7, Koregaon Park", "Pune"),
])
def test_city_shorthand_is_the_city_not_line1(text, line1, city):
    p = parse(text, ctx(state="GREETED"))
    assert (p.line1, p.city) == (line1, city)


@pytest.mark.parametrize("name, canonical", [
    ("blr", "Bengaluru"), ("Bangalore", "Bengaluru"), ("BENGALURU", "Bengaluru"), ("bombay", "Mumbai"),
    ("dilli", "Delhi"), ("New Delhi", "Delhi"), ("madras", "Chennai"), ("gurgaon", "Gurugram"),
    ("Calcutta", "Kolkata"), ("noida", "Noida"), ("Hubli", "Hubli"),
])
def test_canonical_city(name, canonical):
    assert canonical_city(name) == canonical


@pytest.mark.parametrize("line, unit", [
    ("house no 42, 7th cross rd hoodi", "house no 42"), ("Flat 12, Rose Apartments", "Flat 12"),
    ("B-404 Lodha Palava", "B-404"), ("12/4 Nehru Street", "12/4"), ("No 15, Gandhi Street", "No 15"),
    ("Plot 22 Sector 15", "Plot 22"), ("2nd floor, 23 MG Road", "23"), ("#42", "#42"),
    ("मकान नंबर 45, शिवाजी नगर", "मकान नंबर 45"),
    ("7th cross rd hoodi", None), ("Sector 15, Noida", None), ("Lane 3, Aundh", None),
    ("4th main, 2nd cross, Indiranagar", None), ("Road No 12, Banjara Hills", None), ("Green Park", None),
])
def test_house_number_is_not_a_street_ordinal(line, unit):
    span = house_number_span(line)
    assert (line[span[0]:span[1]] if span else None) == unit
    assert has_house_number(line) is (unit is not None)


@pytest.mark.parametrize("text, expected", [
    ("house no 42", True), ("42", True), ("Flat 9", True), ("B-404", True), ("it is flat 9", True),
    ("Flat 9, Lake View Apartments", False), ("7th cross rd", False), ("house no 42, near metro", False),
])
def test_unit_only(text, expected):
    assert is_unit_only(text) is expected


def test_a_house_number_alone_answers_the_house_number_question():
    p = parse("house no 42, near Hoodi metro, 560048", ctx(pending="address_update", expecting="line1"))
    assert (p.line1, p.landmark, p.pincode) == ("house no 42", "Hoodi metro", "560048")
    assert parse("42", ctx(pending="address_update", expecting="line1")).line1 == "42"


def test_a_street_ordinal_next_to_a_hindi_street_word_is_not_a_date():
    p = parse("कल शाम, 7th क्रॉस रोड हूडी, बेंगलुरु इस पते पर भेजो", ctx(state="GREETED"))
    assert (p.day_offset, p.slot, p.line1, p.city) == (1, "evening", "7th क्रॉस रोड हूडी", "Bengaluru")


def test_a_correction_at_the_address_read_back_drops_the_no():
    p = parse("no, it is Flat 9, Lake View Apartments",
              ctx(state="CONFIRMING", pending="address_update", expecting="confirmation"))
    assert (p.intent, p.line1) == ("address_update", "Flat 9, Lake View Apartments")


@pytest.mark.parametrize("text", ["haan, aur kal shaam bhej dena", "yes, and deliver tomorrow evening",
                                  "हाँ, और कल शाम भेज देना"])
def test_yes_plus_a_day_at_the_address_read_back_is_affirmed(text):
    p = parse(text, ctx(state="CONFIRMING", pending="address_update", expecting="confirmation"))
    assert (p.intent, p.affirmed, p.day_offset, p.slot) == ("reattempt", True, 1, "evening")


# ---------------------------------------------------------------------------
# Leftover gaps: keeping the address, office address, "don't change the date", Tanglish weekdays
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "I don't want to change the address", "naya address nahi chahiye", "address mat badlo",
    "मुझे नया पता नहीं चाहिए", "முகவரி மாற்ற வேண்டாம்", "don't change my address",
])
def test_keeping_the_address_is_not_a_return(text):
    for state, pending in (("GREETED", None), ("COLLECTING", "address_update"), ("CONFIRMING", "reattempt")):
        p = parse(text, ctx(state=state, pending=pending))
        assert p.intent not in ("refuse_rto", "address_update"), (state, p)
        assert p.keep_address


@pytest.mark.parametrize("text", [
    "Don't change the date, change the address", "date mat badlo, address badlo",
    "send to my office address instead", "deliver it to my office", "office wale address pe bhejo",
])
def test_an_address_change_next_to_a_kept_date(text):
    p = parse(text, ctx(state="GREETED"))
    assert p.intent == "address_update" and not p.keep_address


@pytest.mark.parametrize("text, weekday", [
    ("sevvai maalai", 1), ("sevvaai kaalai", 1), ("sevvaikku vaanga", 1), ("budhan", 2), ("viyazhan maalai", 3),
    ("velli kizhamai kaalaila", 4), ("sani evening", 5), ("thingal kaalai", 0), ("nyayiru", 6),
])
def test_tanglish_weekdays(text, weekday):
    assert parse(text, ctx(state="GREETED", lang="ta")).weekday == weekday


@pytest.mark.parametrize("text", ["sanitizer", "Vellore", "sanitary pads"])
def test_words_that_start_like_tanglish_weekdays(text):
    assert parse(text, ctx(state="GREETED")).weekday is None


# ---------------------------------------------------------------------------
# Verifier follow-ups: change-request clauses, a city in the lead-in, initials in a street name
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, line1", [
    ("address badalna h, flat 701", "flat 701"),
    ("address badal do, flat 701", "flat 701"),
    ("pta bdlna h, flat 9, lake view", "flat 9, lake view"),
    ("naya address chahiye, flat 3, MG road", "flat 3, MG road"),
    ("पता बदलना है, मकान 5, गांधी रोड", "मकान 5, गांधी रोड"),
    ("முகவரி மாற்றணும், வீடு 5, காந்தி தெரு", "வீடு 5, காந்தி தெரு"),
    ("address maathanum, flat 5, gandhi street", "flat 5, gandhi street"),
    ("flat 701, sobha, address change krdo", "flat 701, sobha"),
])
def test_a_change_request_clause_is_not_part_of_line1(text, line1):
    p = parse(text, ctx(state="GREETED"))
    assert (p.intent, p.line1) == ("address_update", line1)


def test_sms_spelling_of_change_the_address():
    assert parse("pta bdlna h", ctx(state="GREETED")).intent == "address_update"
    assert parse("pta nahi", ctx(state="GREETED")).intent != "address_update"


@pytest.mark.parametrize("text, city, line1", [
    ("mangalwar dopahar ko bhejna, mumbai ka address: flat 12, Sea Breeze, Juhu Tara road, juhu beach ke paas, 400049",
     "Mumbai", "flat 12, Sea Breeze, Juhu Tara road"),
    ("मंगलवार शाम, दिल्ली में भेजो: मकान 77, लाजपत नगर, सेंट्रल मार्केट के पास, 110024", "Delhi", "मकान 77, लाजपत नगर"),
    ("செவ்வாய் மதியம், hyd முகவரி: flat 9, Cyber Towers road, Madhapur, near Inorbit mall, 500081", "Hyderabad",
     "flat 9, Cyber Towers road, Madhapur"),
    ("my mum's address: flat 3, Lake Road, 560001", None, "flat 3, Lake Road"),
])
def test_a_city_named_before_the_address(text, city, line1):
    p = parse(text, ctx(state="GREETED"))
    assert (p.city, p.line1) == (city, line1)


@pytest.mark.parametrize("text, line1", [
    ("15, J.P. Nagar 2nd phase, near temple, 560078", "15, J.P. Nagar 2nd phase"),
    ("வீடு 15, 2வது தெரு, ஜே.பி. நகர், கோவில் அருகில், 560078", "வீடு 15, 2வது தெரு, ஜே.பி. நகர்"),
    ("मकान 5, जे.पी. नगर, 560078", "मकान 5, जे.पी. नगर"),
])
def test_initials_in_a_street_name_do_not_split_it(text, line1):
    assert parse(text, ctx(state="GREETED")).line1 == line1


def test_city_for_pincode_prefixes():
    from app.agent.pincodes import city_for_pincode
    assert city_for_pincode("560038") == "Bengaluru"
    assert city_for_pincode("411021") == "Pune"
    assert city_for_pincode("110016") == "Delhi"
    assert city_for_pincode("400013") == "Mumbai"
    assert city_for_pincode("999999") is None and city_for_pincode("56003") is None and city_for_pincode(None) is None
