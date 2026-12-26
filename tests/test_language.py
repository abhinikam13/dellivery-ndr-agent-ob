"""Tests for language detection (app/agent/language.py)."""
from __future__ import annotations

import pytest

from app.agent.language import detect_language


@pytest.mark.parametrize("text, expected", [
    ("I was travelling. Deliver tomorrow in the evening please", "en"),
    ("Can you recommend a good phone?", "en"),
    ("The address is wrong. It is Flat 302, Shanti Apartments, near SBI ATM", "en"),
    ("Please do deliver to the main road gate", "en"),
    ("Main ghar pe nahi tha, parso subah theek hai", "hinglish"),
    ("Haan sahi hai", "hinglish"),
    ("UPI link bhej do, abhi pay karta hoon", "hinglish"),
    ("Aaj match kaun jeeta?", "hinglish"),
    ("Discount do toh le lunga", "hinglish"),
    ("kal", "hinglish"),
    ("Sorry, 411021 hai", "hinglish"),
    ("stop bhejna band karo", "hinglish"),
    ("हाँ, सही है", "hi"),
    ("नकद नहीं था। क्या मैं ऑनलाइन भुगतान कर सकता हूँ?", "hi"),
    ("ஆம், சரி", "ta"),
    ("தள்ளுபடி கொடுத்தால் வாங்குகிறேன்.", "ta"),
])
def test_detect(text, expected):
    assert detect_language(text, fallback="en") == expected


def test_mixed_script_uses_dominant_non_latin_script():
    text = "முகவரி தவறு. B-17, Green Park Extension, Hanuman temple அருகில், பின்கோடு 600020"
    assert detect_language(text) == "ta"
    assert detect_language("पता गलत है। Plot 9, Lane 4, Shivaji Colony, SBI ATM के पास") == "hi"


@pytest.mark.parametrize("text", ["ok", "STOP", "yes", "Yes, correct", "411021", "  ", "", "👍"])
def test_ambiguous_returns_fallback(text):
    assert detect_language(text, fallback="ta") == "ta"
    assert detect_language(text, fallback="hinglish") == "hinglish"


def test_weak_hindi_cue_needs_support():
    assert detect_language("do it tomorrow please") == "en"
    assert detect_language("hai") == "hinglish"


def test_unsupported_fallback_becomes_english():
    assert detect_language("ok", fallback="fr") == "en"


@pytest.mark.parametrize("text", [
    "address change krdo", "address change kr do", "kya hua", "kyu nhi aaye", "parcel nai aaya", "abhi bhejdo",
    "bhej do", "mujhe chaiye", "mera order", "aap kab aaoge", "theek h", "thik hai", "acha", "accha kal",
    "haan", "parso aana", "jaldi bhejo", "ghar pe hu", "pata galat hai", "wala", "krna h", "kro jaldi",
    "krke batao", "nahi chahiye", "kal aa jana", "hoga kya", "de do", "addres chnge krna h", "naya address chahiye",
])
def test_hinglish_chat_spellings(text):
    assert detect_language(text, fallback="en") == "hinglish"


@pytest.mark.parametrize("text", [
    "h is my initial, deliver to flat h block", "do it today please", "thk u for the update",
    "Please deliver to the main road gate", "I will come at 5 pm", "pls deliver it tomorrow",
    "The address is wrong. It is Flat 302, Shanti Apartments, near SBI ATM", "Can you change my address please",
    "I moved to a new house last week", "pass it to my neighbour please", "is the Kyani street shop open",
])
def test_english_is_not_mistaken_for_hinglish(text):
    assert detect_language(text, fallback="en") == "en"
    assert detect_language(text, fallback="hinglish") == "en"


def test_h_counts_only_beside_another_hindi_cue():
    assert detect_language("ok h", fallback="en") == "en"
    assert detect_language("address galat h", fallback="en") == "hinglish"


def test_a_tie_keeps_a_hindi_conversation_in_hinglish():
    # one weak Hindi cue and one English word: Hinglish in a Hindi conversation, English otherwise
    assert detect_language("pass it", fallback="hi") == "hinglish"
    assert detect_language("pass it", fallback="hinglish") == "hinglish"
    assert detect_language("address de do", fallback="hi") == "hinglish"


@pytest.mark.parametrize("fallback", ["en", "hi", "hinglish", "ta"])
def test_an_address_alone_keeps_the_conversation_language(fallback):
    assert detect_language("Flat 12, Rose Apartments, Baner Road, near City Mall, 411045", fallback) == fallback
    assert detect_language("near City Mall", fallback) == fallback
    assert detect_language("My address is Flat 12, Baner Road", fallback) == "en"


@pytest.mark.parametrize("text", ["address maathanum", "veetu address maathunga", "address change pannanum"])
def test_tanglish_address_change_keeps_tamil(text):
    assert detect_language(text, fallback="ta") == "ta"


@pytest.mark.parametrize("fallback", ["en", "hi", "hinglish", "ta"])
@pytest.mark.parametrize("text", ["No 15, Gandhi Street, T Nagar, near Pondy Bazaar, 600017",
                                  "H.No 77, Gali 4, Laxmi Nagar", "flat no 5 sai residency wakad near bhumkar chowk"])
def test_an_address_with_a_no_house_number_keeps_the_conversation_language(text, fallback):
    assert detect_language(text, fallback) == fallback


@pytest.mark.parametrize("text", ["no, I do not want it", "No I said no, it is wrong"])
def test_a_plain_english_no_is_still_english(text):
    assert detect_language(text, fallback="ta") == "en"


@pytest.mark.parametrize("fallback", ["hi", "hinglish", "ta"])
@pytest.mark.parametrize("text", ["#56 2nd floor, 9th A main, near ganesh mandir", "near art of living, 560082",
                                  "flat 304, 5th main HSR layout, near BDA complex, 560102",
                                  "Block A, 5th cross, near the old water tank, 560001"])
def test_block_letters_main_roads_and_landmark_names_keep_the_conversation_language(text, fallback):
    assert detect_language(text, fallback) == fallback


@pytest.mark.parametrize("text", ["near the gate please deliver tomorrow, 560001", "I am near Forum mall 560095",
                                  "deliver to a flat 5", "I want a delivery at 5 pm"])
def test_english_around_an_address_is_still_english(text):
    assert detect_language(text, fallback="hinglish") == "en"


@pytest.mark.parametrize("text", ["main kal ghar pe rahunga", "Main 5 baje aaunga", "pta bdlna h"])
def test_hindi_main_and_sms_spellings_are_still_hinglish(text):
    assert detect_language(text, fallback="en") == "hinglish"


# Tamil typed in Roman script switches the replies to Tamil from any conversation language
# (live finding: "sevvai kaalai anuppunga" in a Hindi-opened chat was answered in English).
@pytest.mark.parametrize("text", ["sevvai kaalai anuppunga", "naalai maalai vaanga", "velli kizhamai kaalai",
                                  "nalaikku evening please", "seri"])
@pytest.mark.parametrize("fallback", ["en", "hi", "hinglish"])
def test_unambiguous_tanglish_switches_to_tamil_from_any_language(text, fallback):
    assert detect_language(text, fallback) == "ta"


@pytest.mark.parametrize("text, fallback, expected", [
    ("sari", "en", "en"),                    # ambiguous: only counts inside a Tamil conversation
    ("kal shaam bhej do", "en", "hinglish"),
    ("tomorrow evening please", "ta", "en"),
])
def test_ambiguous_words_do_not_switch_to_tamil(text, fallback, expected):
    assert detect_language(text, fallback) == expected
