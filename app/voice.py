"""Outbound voice call for customers who do not reply on chat (bonus).

The scheduler calls `place_call` for a conversation handed to ops after no
reply (when `VOICE_ENABLED`), and a desk agent can place it from the console
("Call customer", `POST /api/ops/conversations/{id}/call`). We ask Twilio to
ring the customer and play a short menu in their language:

    1  delivery on the next valid day, morning
    2  the same day, evening
    3  talk to our team
    9  return the parcel

Twilio posts the key press (or speech) to `/api/voice/gather/{conversation_id}`
(see `app/api/voice.py`), which performs the write-back.

Demo safety: sandbox phone numbers are fake, so every call goes to
`VOICE_DEMO_TO_NUMBER`, never to the number on the NDR. Phone numbers are never
written to the timeline or logs.

Every spoken sentence comes from `app.agent.templates`, rendered in the formal
tone (no emoji). Hinglish customers hear Hindi: text-to-speech reads
Devanagari far better than Roman Hindi.
"""
from __future__ import annotations

import asyncio
import logging
import re
import weakref
from datetime import date, timedelta
from urllib.parse import quote
from xml.sax.saxutils import escape, quoteattr

import httpx

from app import db
from app.agent import dates
from app.agent.templates import render
from app.config import settings

logger = logging.getLogger(__name__)

TWILIO_API_BASE = "https://api.twilio.com/2010-04-01"
# Tests (and a local demo without Twilio) route the Calls.json request here instead of the network.
twilio_transport: httpx.AsyncBaseTransport | None = None
TWILIO_TIMEOUT_SECONDS = 10.0
MAX_MENU_ATTEMPTS = 2
"""The menu is played at most this many times before the call goes to ops."""

# Spoken language -> (BCP-47 code for <Say>/<Gather>, Twilio voice).
_VOICES: dict[str, tuple[str, str]] = {
    "en": ("en-IN", "Polly.Raveena"),
    "hi": ("hi-IN", "Polly.Aditi"),
    "ta": ("ta-IN", "Google.ta-IN-Standard-A"),
}


def voice_language(lang: str | None) -> str:
    """Map a chat language to the language the call is spoken in (en / hi / ta)."""
    if lang in ("hi", "hinglish"):
        return "hi"
    if lang == "ta":
        return "ta"
    return "en"


def menu_day(today: date | None = None) -> date | None:
    """The re-attempt day offered on the call: the first valid day from tomorrow (IST)."""
    base = today or dates.ist_today()
    return dates.next_valid(base + timedelta(days=1), base)


def gather_url(conversation_id: str, attempt: int) -> str:
    """Absolute callback URL Twilio posts the caller's choice to."""
    return f"{settings.public_base_url}/api/voice/gather/{quote(conversation_id, safe='')}?attempt={attempt}"


def menu_url(conversation_id: str) -> str:
    """Absolute URL Twilio fetches the call's menu TwiML from when the call connects.

    The call request names this URL instead of sending the TwiML inline: Twilio
    trial accounts reject inline `Twiml` ("limited parameter access") but accept `Url`.
    """
    return f"{settings.public_base_url}/api/voice/menu/{quote(conversation_id, safe='')}"


def public_url_ok() -> bool:
    """Twilio can only reach a public https origin (not localhost) for the menu and callbacks."""
    base = settings.public_base_url.lower()
    return base.startswith("https://") and not any(h in base for h in ("://localhost", "://127.", "://0.0.0.0"))


def configured() -> bool:
    """Every setting a real call needs is present."""
    return bool(settings.voice_enabled and settings.twilio_account_sid and settings.twilio_auth_token
                and settings.twilio_from_number and settings.voice_demo_to_number and public_url_ok())


def call_language(conversation: dict, ndr: dict | None) -> str:
    """The spoken language for this conversation's call (conversation language, else NDR preference)."""
    return voice_language(conversation.get("language") or _preferred_language(ndr or {}))


def say(text: str, lang: str) -> str:
    """A <Say> verb in the caller's language."""
    code, voice = _VOICES[voice_language(lang)]
    return f"<Say language={quoteattr(code)} voice={quoteattr(voice)}>{escape(text)}</Say>"


def _document(body: str) -> str:
    return f'<?xml version="1.0" encoding="UTF-8"?><Response>{body}</Response>'


def menu_twiml(conversation_id: str, lang: str, brand: str | None, day: date, *,
               attempt: int = 1, preface: str | None = None) -> str:
    """TwiML that plays the menu and collects one key press or a short spoken answer.

    If the caller says nothing, Twilio falls through to the <Redirect>, which
    posts to the same callback without `Digits`; the callback then re-prompts
    or hands the conversation to ops.
    """
    spoken = voice_language(lang)
    code, _ = _VOICES[spoken]
    url = gather_url(conversation_id, attempt)
    text = render("voice_menu", spoken, tone="formal", brand=brand, date=dates.format_date(day, spoken))
    prompt = (say(preface, spoken) if preface else "") + say(text, spoken)
    gather = (
        f'<Gather input="dtmf speech" numDigits="1" timeout="6" method="POST" '
        f'action={quoteattr(url)} language={quoteattr(code)} hints="1, 2, 3, 9">{prompt}</Gather>'
    )
    return _document(gather + f'<Redirect method="POST">{escape(url)}</Redirect>')


def hangup_twiml(text: str | None, lang: str) -> str:
    """TwiML that optionally says one sentence and ends the call."""
    return _document((say(text, lang) if text else "") + "<Hangup/>")


def _customer_phone(ndr: dict) -> str | None:
    return ndr.get("phone") or (ndr.get("customer") or {}).get("phone")


def _preferred_language(ndr: dict) -> str | None:
    return ndr.get("preferred_language") or (ndr.get("customer") or {}).get("preferred_language")


_PHONE_DIGITS = re.compile(r"\+?\d[\d\s-]{6,}\d")


def _twilio_error(resp: httpx.Response) -> tuple[int | None, str]:
    """Twilio's error code and message from a rejected API call, with phone numbers masked."""
    try:
        body = resp.json()
    except ValueError:
        return None, ""
    if not isinstance(body, dict):
        return None, ""
    code = body.get("code")
    message = str(body.get("message") or "")[:300]
    masked = _PHONE_DIGITS.sub(lambda m: "…" + re.sub(r"\D", "", m.group(0))[-4:], message)
    return (code if isinstance(code, int) else None), masked


# One call at a time per event loop: the hourly cap is checked and the call recorded under this lock,
# so two clicks (or a click and a scheduler hand-off) at the same moment cannot both slip past the cap.
_CALL_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _call_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _CALL_LOCKS.get(loop)
    if lock is None:
        lock = _CALL_LOCKS[loop] = asyncio.Lock()
    return lock


def calls_in_last_hour() -> int:
    """Calls placed in the last 60 minutes, across all conversations and tenants."""
    since = (db.now_utc() - timedelta(hours=1)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    row = db.query_one("SELECT COUNT(*) AS n FROM timeline_events WHERE type='VOICE_CALL_PLACED' AND created_at >= ?",
                       (since,))
    return int(row["n"]) if row else 0


async def place_call(conversation: dict | str, ndr: dict | None = None, *,
                     transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """Ring the customer with the voice menu for `conversation`.

    `conversation` is a conversation row (with its `ndr`), or a conversation id,
    in which case both are loaded from the database.

    Returns ``{"placed": True, "sid": <Twilio call sid>}`` or
    ``{"placed": False, "reason": <why>}``. Never raises for Twilio or network
    errors. `transport` lets tests route the Twilio request to a fake.
    """
    if not settings.voice_enabled:
        return {"placed": False, "reason": "disabled"}
    if isinstance(conversation, str):
        row = db.get_conversation(conversation)
        if row is None:
            return {"placed": False, "reason": "unknown_conversation"}
        conversation = row
    if ndr is None:
        ndr = (db.get_ndr(conversation["ndr_id"]) if conversation.get("ndr_id") else None) or {}
    sid, token = settings.twilio_account_sid, settings.twilio_auth_token
    if not (sid and token and settings.twilio_from_number and settings.voice_demo_to_number):
        return {"placed": False, "reason": "not_configured"}
    if not public_url_ok():
        return {"placed": False, "reason": "no_public_url"}
    if (conversation.get("status") == "opted_out"
            or db.is_opted_out(_customer_phone(ndr), conversation.get("tenant") or "")):
        return {"placed": False, "reason": "opted_out"}
    async with _call_lock():
        if calls_in_last_hour() >= settings.voice_max_calls_per_hour > 0:
            return {"placed": False, "reason": "rate_limited"}
        return await _dial(conversation, ndr, sid, token, transport)


async def _dial(conversation: dict, ndr: dict, sid: str, token: str,
                transport: httpx.AsyncBaseTransport | None) -> dict:
    """Create the Twilio call and record VOICE_CALL_PLACED (caller holds the call lock)."""
    day = menu_day()
    if day is None:
        return {"placed": False, "reason": "no_valid_date"}

    lang = call_language(conversation, ndr)
    form = {
        # Demo routing: sandbox numbers are fake, so never dial the NDR's phone.
        "To": settings.voice_demo_to_number,
        "From": settings.twilio_from_number,
        # Twilio fetches the menu from us when the call connects (see menu_url), by POST (its default).
        # Only To/From/Url: trial accounts reject any other parameter ("limited parameter access"),
        # including Method, Twiml and StatusCallback.
        "Url": menu_url(conversation["id"]),
    }
    url = f"{TWILIO_API_BASE}/Accounts/{quote(sid, safe='')}/Calls.json"
    try:
        async with httpx.AsyncClient(transport=transport or twilio_transport,
                                     timeout=TWILIO_TIMEOUT_SECONDS) as client:
            resp = await client.post(url, data=form, auth=(sid, token))
    except httpx.HTTPError as exc:
        logger.warning("voice call for conversation %s failed: %s", conversation["id"], type(exc).__name__)
        return {"placed": False, "reason": "network_error"}
    if resp.status_code >= 300:
        code, detail = _twilio_error(resp)
        logger.warning("voice call for conversation %s rejected by Twilio: HTTP %s, error %s: %s",
                       conversation["id"], resp.status_code, code, detail)
        return {"placed": False, "reason": f"twilio_http_{resp.status_code}",
                "twilio_code": code, "twilio_message": detail}

    call_sid = resp.json().get("sid")
    db.add_timeline(
        conversation["awb"], "VOICE_CALL_PLACED",
        {"call_sid": call_sid, "language": lang, "menu_date": day.isoformat(), "demo_routed": True},
        conversation_id=conversation["id"], actor="bot", tenant=conversation.get("tenant"),
    )
    return {"placed": True, "sid": call_sid}
