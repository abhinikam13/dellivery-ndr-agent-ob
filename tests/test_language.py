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
