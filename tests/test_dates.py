"""Tests for the IST calendar and re-attempt window (app/agent/dates.py)."""
from __future__ import annotations

from datetime import date, datetime

import pytest

from app.agent import dates
from app.db import IST

TUE = date(2026, 12, 22)   # Tuesday
SAT = date(2026, 12, 26)   # Saturday; 27th is a Sunday


def test_ist_today_matches_ist_clock():
    assert dates.ist_today() == datetime.now(IST).date()


def test_window_today_plus_three():
    assert dates.reattempt_window(TUE) == [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24),
                                           date(2026, 12, 25)]


def test_window_skips_sunday():
    assert dates.reattempt_window(SAT) == [date(2026, 12, 26), date(2026, 12, 28), date(2026, 12, 29)]


@pytest.mark.parametrize("offset, weekday, expected", [
    (0, None, date(2026, 12, 22)),
    (1, None, date(2026, 12, 23)),
    (2, None, date(2026, 12, 24)),
    (None, 4, date(2026, 12, 25)),        # Friday → this Friday
    (None, 1, date(2026, 12, 22)),        # Tuesday said on a Tuesday → today
    (None, 0, date(2026, 12, 28)),        # Monday → next Monday
    (1, 4, date(2026, 12, 23)),           # offset wins
    (None, None, None),
])
def test_resolve(offset, weekday, expected):
    assert dates.resolve(offset, weekday, TUE) == expected


@pytest.mark.parametrize("d, expected", [
    (date(2026, 12, 22), None),
    (date(2026, 12, 25), None),
    (date(2026, 12, 21), "past"),
    (date(2026, 12, 26), "too_far"),
    (date(2026, 12, 27), "sunday"),
])
def test_check(d, expected):
    assert dates.check(d, TUE) == expected


def test_next_valid():
    assert dates.next_valid(date(2026, 12, 27), SAT) == date(2026, 12, 28)
    assert dates.next_valid(date(2026, 12, 20), TUE) == TUE
    assert dates.next_valid(date(2026, 12, 30), TUE) is None


@pytest.mark.parametrize("lang, expected", [
    ("en", "Thu, 24 Dec"),
    ("hi", "गुरुवार, 24 दिसंबर"),
    ("hinglish", "Guruvar, 24 Dec"),
    ("ta", "வியாழன், 24 டிசம்பர்"),
    ("fr", "Thu, 24 Dec"),
])
def test_format_date(lang, expected):
    assert dates.format_date(date(2026, 12, 24), lang) == expected


def test_format_date_wednesday():
    assert dates.format_date(date(2026, 12, 23), "en") == "Wed, 23 Dec"
    assert dates.format_date(date(2026, 12, 23), "hi") == "बुधवार, 23 दिसंबर"
    assert dates.format_date(date(2026, 12, 23), "ta") == "புதன், 23 டிசம்பர்"


@pytest.mark.parametrize("slot, lang, expected", [
    ("morning", "en", "morning"), ("afternoon", "hi", "दोपहर"), ("evening", "hinglish", "shaam"),
    ("morning", "ta", "காலை"), ("evening", "ta", "மாலை"), ("afternoon", "xx", "afternoon"),
])
def test_slot_label(slot, lang, expected):
    assert dates.slot_label(slot, lang) == expected


def test_slot_label_with_hours():
    assert dates.slot_label("evening", "en", with_hours=True) == "evening (4–8pm)"
    assert dates.SLOT_HOURS == {"morning": "9am–12pm", "afternoon": "12–4pm", "evening": "4–8pm"}
