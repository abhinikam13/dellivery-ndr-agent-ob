"""Tests for app.agent.templates: coverage, scripts, safety and formatting."""
from __future__ import annotations

import re

import pytest

from app.agent import templates
from app.agent.templates import KEYS, LANGUAGES, TONES, render

CONTRACT_KEYS = {
    "greet_not_reachable", "greet_future_delivery", "greet_address_issue", "greet_cod_not_ready",
    "greet_refused", "ask_date_and_slot", "ask_slot", "ask_date", "date_sunday", "date_out_of_window",
    "confirm_reattempt", "done_reattempt", "ask_address", "ask_line1", "ask_landmark", "ask_pincode",
    "pincode_invalid", "pincode_unserviceable", "confirm_address", "done_address", "offer_prepaid",
    "confirm_prepaid", "done_prepaid", "action_not_allowed", "confirm_rto", "done_rto", "keep_or_return",
    "opt_out_ack", "abuse_close", "redirect", "no_promise", "human_handoff", "reminder",
    "didnt_understand", "ask_what_change", "writeback_failed", "already_done", "agent_joined",
    "agent_left",
}

FULL_KW = dict(
    name="Priya Sharma", brand="Bewakoof", awb="DLV076A100000",
    options=["Wed, 23 Dec", "Thu, 24 Dec", "Fri, 25 Dec"], amount=1299,
    date="Wed, 23 Dec", slot="evening (4-8pm)", line1="Flat 302, Shanti Apartments, Sector 21",
    landmark="SBI ATM", pincode="560038", link="https://pay.dellivery.example/DLV076A100000",
    ops_contact="1800-266-0000", summary="re-attempt on Wed, 23 Dec, evening",
)

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
TAMIL = re.compile(r"[஀-௿]")
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿]")

# Affirmative promise lexicon. Negated mentions are only allowed in `no_promise`.
PROMISE = re.compile(
    r"refund|discount|cash ?back|free delivery|compensat|guarantee|money back|% off|"
    r"\bby \d{1,2}\s*(am|pm)\b|\bat \d{1,2}\s*(am|pm)\b|"
    r"छूट|रिफंड|डिस्काउंट|कैशबैक|मुफ़्त|मुफ्त|गारंटी|"
    r"தள்ளுபடி|ரீஃபண்ட்|கேஷ்பேக்|இலவச|உத்தரவாத",
    re.IGNORECASE,
)
NEGATION = {"en": "can't", "hi": "नहीं दे सकते", "hinglish": "nahi de sakte", "ta": "முடியாது"}

GREETINGS = [k for k in KEYS if k.startswith("greet_")] + ["reminder"]
STOP_PHRASE = {
    "en": "Reply STOP to opt out",
    "hi": "मैसेज बंद करने के लिए STOP लिखें",
    "hinglish": "Messages band karne ke liye STOP likhein",
    "ta": "STOP என்று அனுப்",
}
CONFIRMATIONS = ["confirm_reattempt", "confirm_address", "confirm_prepaid"]
YES_NO = {"en": "Reply YES or NO", "hi": "'हाँ' या 'नहीं'", "hinglish": "'Haan' ya 'Nahi'", "ta": "'ஆம்' அல்லது 'இல்லை'"}


def all_renders(**kw):
    for key in KEYS:
        for lang in LANGUAGES:
            for tone in TONES:
                yield key, lang, tone, render(key, lang, tone=tone, **kw)


def test_keys_cover_the_contract():
    assert CONTRACT_KEYS <= set(KEYS)
    assert len(KEYS) == len(set(KEYS))


def test_every_key_has_every_language():
    for key in KEYS:
        assert set(templates._TEMPLATES[key]) == set(LANGUAGES), key


@pytest.mark.parametrize("kw", [FULL_KW, {}], ids=["with_kwargs", "without_kwargs"])
def test_every_key_renders_cleanly(kw):
    for key, lang, tone, text in all_renders(**kw):
        where = f"{key}/{lang}/{tone}"
        assert text.strip(), where
        assert not re.search(r"[{}]|\[\[|\]\]", text), where
        assert "  " not in text, where
        assert not re.search(r" [,.!?।]", text), where
        assert not text.startswith((",", ".")), where


def test_missing_kwargs_degrade_to_natural_sentences():
    assert render("greet_not_reachable", "en", tone="formal").startswith("Hello, this is Dellivery.")
    assert render("greet_not_reachable", "hi").startswith("नमस्ते 🙂")
    assert "Available days" not in render("greet_not_reachable", "en", tone="formal")
    assert render("pincode_invalid", "en").startswith("The pincode doesn't look right.")
    assert render("done_address", "en", tone="formal").startswith("Done. Address updated. ")
    assert render("greet_not_reachable", "en", name="", options=[]) == render("greet_not_reachable", "en")


def test_unknown_language_and_tone_fall_back():
    assert render("redirect", "fr") == render("redirect", "en")
    assert render("redirect", None) == render("redirect", "en")  # type: ignore[arg-type]
    assert render("greet_refused", "en", tone="casual") == render("greet_refused", "en", tone="friendly")


def test_unknown_key_is_a_programming_error():
    with pytest.raises(KeyError):
        render("no_such_key", "en")


@pytest.mark.parametrize("kw", [FULL_KW, {}], ids=["with_kwargs", "without_kwargs"])
def test_scripts_per_language(kw):
    for key, lang, tone, text in all_renders(**kw):
        where = f"{key}/{lang}/{tone}"
        if lang == "hi":
            assert DEVANAGARI.search(text), where
            assert not TAMIL.search(text), where
        elif lang == "ta":
            assert TAMIL.search(text), where
            assert not DEVANAGARI.search(text), where
        else:
            assert not DEVANAGARI.search(text) and not TAMIL.search(text), where
            plain = EMOJI.sub("", text).replace("₹", "")
            assert plain.isascii(), where


def test_formal_has_no_emoji_and_friendly_at_most_one():
    for key, lang, tone, text in all_renders(**FULL_KW):
        count = len(EMOJI.findall(text))
        if tone == "formal":
            assert count == 0, f"{key}/{lang}"
        else:
            assert count <= 1, f"{key}/{lang}"


def test_formal_and_friendly_greetings_differ():
    for lang in LANGUAGES:
        assert render("greet_not_reachable", lang, tone="formal", **FULL_KW) != render(
            "greet_not_reachable", lang, tone="friendly", **FULL_KW)


def test_no_template_makes_a_promise():
    for kw in (FULL_KW, {}):
        for key, lang, tone, text in all_renders(**kw):
            if key == "no_promise":
                continue
            assert not PROMISE.search(text), f"{key}/{lang}/{tone}: {text}"


@pytest.mark.parametrize("lang", LANGUAGES)
def test_no_promise_declines_and_offers_alternatives(lang):
    text = render("no_promise", lang)
    assert PROMISE.search(text), "should name what it cannot offer"
    assert NEGATION[lang] in text
    alternatives = {"en": ("re-schedule", "return"), "hi": ("दोबारा", "लौटा"),
                    "hinglish": ("schedule", "wapas"), "ta": ("மீண்டும்", "திருப்பி")}[lang]
    assert all(word in text for word in alternatives)


@pytest.mark.parametrize("lang", LANGUAGES)
def test_greetings_ask_one_question_and_offer_stop(lang):
    for key in GREETINGS:
        for tone in TONES:
            text = render(key, lang, tone=tone, **FULL_KW)
            assert STOP_PHRASE[lang] in text, f"{key}/{tone}"
            assert "Bewakoof" in text, f"{key}/{tone}"
            assert text.count("?") <= 1, f"{key}/{tone}"
            if key != "reminder":
                assert "Dellivery" in text, f"{key}/{tone}"


@pytest.mark.parametrize("lang", LANGUAGES)
def test_confirmations_end_with_yes_no(lang):
    for key in CONFIRMATIONS:
        assert YES_NO[lang] in render(key, lang, **FULL_KW).splitlines()[-1], key


@pytest.mark.parametrize("lang", LANGUAGES)
def test_kwargs_appear_in_output(lang):
    kw = FULL_KW
    reattempt = render("confirm_reattempt", lang, **kw)
    assert kw["date"] in reattempt and kw["slot"] in reattempt
    assert kw["date"] in render("done_reattempt", lang, **kw)
    address = render("confirm_address", lang, **kw)
    assert all(kw[f] in address for f in ("line1", "landmark", "pincode"))
    done_address = render("done_address", lang, **kw)
    assert all(kw[f] in done_address for f in ("line1", "landmark", "pincode"))
    assert "41102" in render("pincode_invalid", lang, pincode="41102")
    assert "999999" in render("pincode_unserviceable", lang, pincode="999999")
    assert kw["link"] in render("done_prepaid", lang, **kw)
    assert "₹1,299" in render("greet_cod_not_ready", lang, **kw)
    assert "₹1,299" in render("confirm_prepaid", lang, **kw)
    assert kw["ops_contact"] in render("abuse_close", lang, **kw)
    assert kw["ops_contact"] in render("human_handoff", lang, **kw)
    assert kw["ops_contact"] in render("writeback_failed", lang, **kw)
    assert "Wed, 23 Dec / Thu, 24 Dec / Fri, 25 Dec" in render("ask_date_and_slot", lang, **kw)
    assert kw["summary"] in render("already_done", lang, **kw)
    assert kw["summary"] in render("all_set", lang, **kw)
    assert kw["summary"] in render("after_done_hint", lang, **kw)
    assert kw["ops_contact"] in render("all_set_rto", lang, **kw)
    assert "Fri, 25 Dec" in render("date_sunday", lang, date="Sun, 27 Dec", proposal="Fri, 25 Dec")


@pytest.mark.parametrize("lang", LANGUAGES)
def test_messages_are_whatsapp_sized(lang):
    # Tamil script spends more code points per word, so it gets a little more room.
    limit = 360 if lang == "ta" else 320
    for key in KEYS:
        for tone in TONES:
            assert len(render(key, lang, tone=tone, **FULL_KW)) <= limit, f"{key}/{tone}"


def test_content_rules_for_specific_keys():
    assert "family member" in render("confirm_rto", "en")
    assert "Reply YES to return it to the seller" in render("confirm_rto", "en")
    cod = render("greet_cod_not_ready", "en")
    assert "pay online" in cod.lower() and "secure Dellivery link" in cod and "new delivery day" in cod
    assert "no more messages" in render("opt_out_ack", "en").replace("not receive any more", "no more")
    assert "only help with this delivery" in render("redirect", "en")
    assert "evening (4-8pm)" in render("ask_slot", "en")
    assert "शाम (4-8 बजे)" in render("ask_slot", "hi")
    assert "மாலை (4-8 மணி)" in render("ask_slot", "ta")


@pytest.mark.parametrize(
    ("amount", "expected"),
    [(1299, "₹1,299"), (123456, "₹1,23,456"), (12345678, "₹1,23,45,678"), (1299.5, "₹1,299.50"),
     ("899", "₹899"), (999.0, "₹999"), ("₹1,299", "₹1,299")],
)
def test_amount_formatting(amount, expected):
    assert expected in render("offer_prepaid", "en", amount=amount)

