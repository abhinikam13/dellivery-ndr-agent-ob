"""IST calendar helpers and the re-attempt window (ARCHITECTURE §6.4).

The TMS accepts a re-attempt date from today to today+3 (IST), never on a
Sunday, in one of three slots. Everything here is pure and takes an optional
``today`` so tests and the engine can pin the clock.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

from app.db import IST

WINDOW_DAYS = 3
SUNDAY = 6

SLOTS: tuple[str, ...] = ("morning", "afternoon", "evening")
SLOT_HOURS: dict[str, str] = {"morning": "9am–12pm", "afternoon": "12–4pm", "evening": "4–8pm"}

_WEEKDAYS: dict[str, tuple[str, ...]] = {
    "en": ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"),
    "hi": ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"),
    "hinglish": ("Somvar", "Mangalvar", "Budhwar", "Guruvar", "Shukravar", "Shanivar", "Ravivar"),
    "ta": ("திங்கள்", "செவ்வாய்", "புதன்", "வியாழன்", "வெள்ளி", "சனி", "ஞாயிறு"),
}

_MONTHS: dict[str, tuple[str, ...]] = {
    "en": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    "hi": ("जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर",
           "नवंबर", "दिसंबर"),
    "hinglish": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    "ta": ("ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்", "ஜூலை", "ஆகஸ்ட்", "செப்டம்பர்",
           "அக்டோபர்", "நவம்பர்", "டிசம்பர்"),
}

_SLOT_LABELS: dict[str, dict[str, str]] = {
    "en": {"morning": "morning", "afternoon": "afternoon", "evening": "evening"},
    "hi": {"morning": "सुबह", "afternoon": "दोपहर", "evening": "शाम"},
    "hinglish": {"morning": "subah", "afternoon": "dopahar", "evening": "shaam"},
    "ta": {"morning": "காலை", "afternoon": "மதியம்", "evening": "மாலை"},
}


def _lang(lang: str) -> str:
    return lang if lang in _WEEKDAYS else "en"


def ist_today() -> date:
    """Today's date in India (the TMS's notion of "today")."""
    return datetime.now(IST).date()


def reattempt_window(today: date | None = None) -> list[date]:
    """Bookable dates: today..today+3, Sundays removed, in order."""
    today = today or ist_today()
    days = (today + timedelta(days=i) for i in range(WINDOW_DAYS + 1))
    return [d for d in days if d.weekday() != SUNDAY]


def resolve(day_offset: int | None, weekday: int | None, today: date | None = None) -> date | None:
    """Turn parsed date hints into a calendar date.

    ``day_offset`` wins when both are given. A weekday resolves to its next
    occurrence on or after today ("Friday" said on a Friday means today).
    Returns None when neither hint is present.
    """
    today = today or ist_today()
    if day_offset is not None:
        return today + timedelta(days=day_offset)
    if weekday is not None:
        return today + timedelta(days=(weekday - today.weekday()) % 7)
    return None


def check(d: date, today: date | None = None) -> str | None:
    """None if ``d`` is bookable, else ``"past"``, ``"sunday"`` or ``"too_far"``."""
    today = today or ist_today()
    if d < today:
        return "past"
    if d.weekday() == SUNDAY:
        return "sunday"
    if d > today + timedelta(days=WINDOW_DAYS):
        return "too_far"
    return None


def next_valid(d: date, today: date | None = None) -> date | None:
    """First bookable date on or after ``d``; None if the window has no such date."""
    today = today or ist_today()
    for candidate in reattempt_window(today):
        if candidate >= d:
            return candidate
    return None


def format_date(d: date, lang: str) -> str:
    """Short human date in the reply language, e.g. ``"Wed, 24 Dec"`` / ``"बुधवार, 24 दिसंबर"``."""
    lang = _lang(lang)
    return f"{_WEEKDAYS[lang][d.weekday()]}, {d.day} {_MONTHS[lang][d.month - 1]}"


def slot_label(slot: str, lang: str, *, with_hours: bool = False) -> str:
    """Localised slot name (``"subah"``, ``"மாலை"`` ...), optionally followed by its hours."""
    label = _SLOT_LABELS[_lang(lang)].get(slot, slot)
    if with_hours and slot in SLOT_HOURS:
        return f"{label} ({SLOT_HOURS[slot]})"
    return label
