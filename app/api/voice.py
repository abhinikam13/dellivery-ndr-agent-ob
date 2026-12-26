"""Twilio callback for the outbound voice menu (bonus).

`POST /api/voice/gather/{conversation_id}` receives the caller's key press
(`Digits`) or spoken answer (`SpeechResult`) as a form post and acts on it:

    1 -> re-attempt on the menu day, morning      (write-back, then resolved)
    2 -> re-attempt on the menu day, evening      (write-back, then resolved)
    9 -> return to seller                         (write-back, then resolved)
    3 -> hand the conversation to ops

Anything else re-plays the menu once, then hands to ops. Writes go through
`app.writeback.perform`, the same idempotent path the chat engine uses, so a
retried callback can never double-book, and the callback holds the
conversation's lock, so a key press racing a chat "yes" cannot write twice.
Nothing is written for a customer on the suppression list (STOP on any
shipment), for a conversation a newer one superseded, or one already resolved.
Signed requests must carry a valid `X-Twilio-Signature`, computed over the
public URL Twilio called (`PUBLIC_BASE_URL` must be that https origin). Twilio
trial accounts send callbacks unsigned; those are accepted only when their
CallSid is a call this server placed, recently, for that conversation.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import re
from datetime import date
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from fastapi import APIRouter, HTTPException, Request, Response

from app import db, writeback
from app.agent import dates, engine
from app.agent.templates import render
from app.brands import get_brand_config
from app.config import settings
from app.voice import MAX_MENU_ATTEMPTS, call_language, hangup_twiml, menu_day, menu_twiml, voice_language

router = APIRouter(tags=["voice"])
logger = logging.getLogger(__name__)

_CHOICES = ("1", "2", "3", "9")
_CHOICE_WORDS: dict[str, str] = {
    **dict.fromkeys(("one", "ek", "एक", "ஒன்று", "ஒன்னு"), "1"),
    **dict.fromkeys(("two", "do", "दो", "இரண்டு", "ரெண்டு"), "2"),
    **dict.fromkeys(("three", "teen", "तीन", "மூன்று"), "3"),
    **dict.fromkeys(("nine", "nau", "नौ", "ஒன்பது"), "9"),
}
_SLOT_FOR_CHOICE = {"1": "morning", "2": "evening"}
_TOKEN_SPLIT = re.compile(r"[\s,.!?।]+")
_RTO_REASON = "Customer asked to return the parcel on the voice call"


def parse_choice(digits: str | None, speech: str | None) -> str | None:
    """The menu option the caller picked ("1", "2", "3", "9"), or None if unclear."""
    if digits:
        return digits[0] if digits[0] in _CHOICES else None
    if not speech:
        return None
    picked = set()
    for token in _TOKEN_SPLIT.split(speech.strip().lower()):
        if token in _CHOICES:
            picked.add(token)
        elif token in _CHOICE_WORDS:
            picked.add(_CHOICE_WORDS[token])
    return picked.pop() if len(picked) == 1 else None


def twilio_signature(url: str, params: list[tuple[str, str]], auth_token: str) -> str:
    """Twilio's request signature: base64(HMAC-SHA1(url + sorted key/value pairs))."""
    payload = url + "".join(k + v for k, v in sorted(params, key=lambda kv: kv[0]))
    digest = hmac.new(auth_token.encode(), payload.encode(), hashlib.sha1).digest()
    return base64.b64encode(digest).decode()


def _xml(twiml: str) -> Response:
    return Response(content=twiml, media_type="application/xml")


def _menu_day_for(conv: dict) -> date | None:
    """The day announced on this conversation's call, if still bookable; else the next valid day."""
    placed = [e for e in db.list_timeline(conversation_id=conv["id"]) if e["type"] == "VOICE_CALL_PLACED"]
    if placed and placed[-1]["detail"].get("menu_date"):
        announced = date.fromisoformat(placed[-1]["detail"]["menu_date"])
        if dates.check(announced) is None:
            return announced
    return menu_day()


def _ops_contact(conv: dict) -> str:
    return get_brand_config(conv.get("brand")).ops_contact or settings.ops_contact


def _hand_to_ops(conv: dict, lang: str, reason: str, key: str = "human_handoff", **detail: object) -> Response:
    db.update_conversation(conv["id"], status="needs_ops")
    db.add_timeline(conv["awb"], "HANDED_TO_OPS", {"channel": "voice", "reason": reason, **detail},
                    conversation_id=conv["id"], actor="bot", tenant=conv["tenant"])
    return _xml(hangup_twiml(render(key, lang, tone="formal", ops_contact=_ops_contact(conv)), lang))


async def _write(conv: dict, lang: str, action: str, payload: dict, outcome: str,
                 confirmation: str, summary: str) -> Response:
    api_key = db.api_key_for_tenant(conv["tenant"])
    if not api_key:
        return _hand_to_ops(conv, lang, "no_tenant_key", key="writeback_failed")
    result = await writeback.perform(conversation_id=conv["id"], awb=conv["awb"], api_key=api_key,
                                     action=action, payload=payload, actor="voice")
    if not result.ok:
        # An unconfirmed write may still land: say it is being confirmed, never that it failed.
        return _hand_to_ops(conv, lang, f"writeback_{result.status}",
                            key="writeback_pending" if result.status == "unknown" else "writeback_failed",
                            error_code=result.error_code)
    db.update_conversation(conv["id"], state="DONE", status="resolved", outcome=outcome,
                           outcome_detail=payload, resolved_at=db.now_iso())
    db.add_message(conv["id"], "system", summary, {"channel": "voice"})
    return _xml(hangup_twiml(confirmation, lang))


def _with_and_without_port(url: str) -> list[str]:
    """`url` as given, plus the same URL with its default port added (or removed).

    Twilio sometimes signs the URL with the port (``https://host:443/path``) even
    though the call named it without one; Twilio's own validators accept both.
    """
    parts = urlsplit(url)
    default = {"https": 443, "http": 80}.get(parts.scheme)
    host = parts.hostname or ""
    if parts.port is None and default:
        other = parts._replace(netloc=f"{parts.netloc}:{default}")
    elif parts.port == default:
        other = parts._replace(netloc=parts.netloc.rsplit(":", 1)[0])
    else:
        return [url]
    return [url, urlunsplit(other)] if host else [url]


def _signed_url_candidates(request: Request) -> list[str]:
    """The public URLs Twilio may have signed for this request (all checked with the auth token).

    The configured origin (`PUBLIC_BASE_URL`) comes first; the origin the request
    itself was addressed to (the Host header behind Render's https proxy) covers a
    base URL that differs from the real one only in spelling.
    """
    suffix = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    origins = [settings.public_base_url]
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip()
    if host:
        origins.append(f"https://{host}")
    urls: list[str] = []
    for origin in origins:
        for url in _with_and_without_port(origin.rstrip("/") + suffix):
            if url not in urls:
                urls.append(url)
    return urls


def _conv_of(request: Request) -> str:
    """The conversation id in a callback path (/api/voice/<menu|gather>/<id>)."""
    return request.url.path.rstrip("/").rsplit("/", 1)[-1]


def _explain_mismatch(request: Request, params: list[tuple[str, str]], supplied: str, token: str) -> str:
    """Which part of the signed data differs, for the log (names only, never values or the token)."""
    suffix = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    probes = {
        "http_scheme": (f"http://{request.headers.get('host', '')}{suffix}", params),
        "as_received": (str(request.url), params),
        "case_insensitive_sort": None,
        "no_params": (f"{settings.public_base_url}{suffix}", []),
    }
    hits = []
    for name, probe in probes.items():
        if probe is None:
            url = f"{settings.public_base_url}{suffix}"
            payload = url + "".join(k + v for k, v in sorted(params, key=lambda kv: kv[0].lower()))
            sig = base64.b64encode(hmac.new(token.encode(), payload.encode(), hashlib.sha1).digest()).decode()
        else:
            sig = twilio_signature(probe[0], probe[1], token)
        if hmac.compare_digest(sig, supplied):
            hits.append(name)
    return (f"signature header present={bool(supplied)}, call placed here={_placed_this_call(_conv_of(request), params)}, "
            f"content-type={request.headers.get('content-type')!r}, "
            f"fields={sorted(k for k, _ in params)}, forwarded-proto={request.headers.get('x-forwarded-proto')!r}, "
            f"matches-if={hits or ('none (different auth token?)' if supplied else 'n/a (unsigned)')}")


# How long after placing a call its CallSid still authenticates an unsigned callback (menu replays included).
CALL_SID_VALID_SECONDS = 15 * 60


def _placed_this_call(conversation_id: str, params: list[tuple[str, str]]) -> bool:
    """True if the callback names a call this server placed, recently, for this conversation.

    Twilio trial accounts send callbacks without `X-Twilio-Signature` (and with a
    reduced set of fields). The CallSid then authenticates the request instead: it
    is a 34-character random id that only Twilio and this server know (Twilio
    returned it privately when the call was created), it must belong to this
    conversation and this Twilio account, and it expires with the call.
    """
    form = dict(params)
    call_sid, account_sid = form.get("CallSid", ""), form.get("AccountSid", "")
    if not (call_sid.startswith("CA") and len(call_sid) == 34):
        return False
    if not (settings.twilio_account_sid and hmac.compare_digest(account_sid, settings.twilio_account_sid)):
        return False
    now = db.now_utc()
    for event in db.list_timeline(conversation_id=conversation_id):
        if event["type"] != "VOICE_CALL_PLACED":
            continue
        placed_at = db.parse_iso(event.get("created_at"))
        known = str(event["detail"].get("call_sid") or "")
        if (known and hmac.compare_digest(known, call_sid) and placed_at is not None
                and 0 <= (now - placed_at).total_seconds() <= CALL_SID_VALID_SECONDS):
            return True
    return False


async def _verified_params(request: Request, conversation_id: str) -> list[tuple[str, str]]:
    """The form fields of a Twilio callback, after checking it really comes from Twilio.

    A signed request must carry a valid `X-Twilio-Signature`. An unsigned one (Twilio
    trial accounts do not sign) is accepted only for a call this server placed for
    this conversation (see `_placed_this_call`).
    """
    if not settings.voice_enabled:
        raise HTTPException(status_code=404, detail="voice is disabled")
    params = parse_qsl((await request.body()).decode(), keep_blank_values=True)
    supplied = request.headers.get("X-Twilio-Signature", "")
    token = settings.twilio_auth_token
    if not token:
        raise HTTPException(status_code=403, detail="invalid Twilio signature")
    if supplied:
        if any(hmac.compare_digest(twilio_signature(url, params, token), supplied)
               for url in _signed_url_candidates(request)):
            return params
    elif _placed_this_call(conversation_id, params):
        return params
    logger.warning("rejected voice callback %s: %s", request.url.path, _explain_mismatch(
        request, params, supplied, token))
    raise HTTPException(status_code=403, detail="invalid Twilio signature")


@router.post("/api/voice/menu/{conversation_id}")
async def menu(conversation_id: str, request: Request) -> Response:
    """The menu TwiML Twilio fetches when the call connects (the call names this URL)."""
    await _verified_params(request, conversation_id)
    conv = db.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    ndr = db.get_ndr(conv["ndr_id"]) if conv.get("ndr_id") else None
    lang = call_language(conv, ndr)
    if engine.is_suppressed(conv) or (conv["status"] == "closed" and conv.get("outcome") == "superseded"):
        return _xml(hangup_twiml(None, lang))  # opted out or replaced since the call was placed: say nothing
    if conv["status"] == "resolved":
        return _xml(hangup_twiml(render("already_done", lang, tone="formal"), lang))
    day = _menu_day_for(conv)
    if day is None:
        return _hand_to_ops(conv, lang, "no_valid_date")
    return _xml(menu_twiml(conv["id"], lang, conv.get("brand") or (ndr or {}).get("brand"), day))


@router.post("/api/voice/gather/{conversation_id}")
async def gather(conversation_id: str, request: Request, attempt: int = 1) -> Response:
    """Act on the caller's menu choice and answer with TwiML."""
    params = await _verified_params(request, conversation_id)
    if db.get_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    async with engine.conversation_lock(conversation_id):  # one writer per conversation: chat or call
        return await _act(conversation_id, dict(params), attempt)


async def _act(conversation_id: str, form: dict, attempt: int) -> Response:
    conv = db.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    lang = voice_language(conv.get("language"))
    if engine.is_suppressed(conv):
        return _xml(hangup_twiml(None, lang))  # opted out (here or on another shipment): say nothing, write nothing
    if conv["status"] == "closed" and conv.get("outcome") == "superseded":
        return _xml(hangup_twiml(None, lang))
    if conv["status"] == "resolved":
        return _xml(hangup_twiml(render("already_done", lang, tone="formal"), lang))

    choice = parse_choice(form.get("Digits"), form.get("SpeechResult"))
    db.add_timeline(conv["awb"], "INTENT_DETECTED",
                    {"channel": "voice", "choice": choice, "attempt": attempt},
                    conversation_id=conv["id"], actor="customer", tenant=conv["tenant"])

    if choice is None:
        if attempt < MAX_MENU_ATTEMPTS:
            day = _menu_day_for(conv)
            if day is not None:
                return _xml(menu_twiml(conv["id"], lang, conv.get("brand"), day, attempt=attempt + 1,
                                       preface=render("voice_reprompt", lang, tone="formal")))
        return _hand_to_ops(conv, lang, "no_valid_choice")
    if choice == "3" or conv.get("mode") == "human":
        # A human already owns the conversation: record the choice and let them act on it.
        return _hand_to_ops(conv, lang, "customer_request" if choice == "3" else "human_mode", choice=choice)
    if choice == "9":
        return await _write(conv, lang, "rto", {"reason": _RTO_REASON}, "rto",
                            render("done_rto", lang, tone="formal"),
                            "Voice call: customer chose to return the parcel (9).")

    slot = _SLOT_FOR_CHOICE[choice]
    day = _menu_day_for(conv)
    if day is None:
        return _hand_to_ops(conv, lang, "no_valid_date")
    payload = {"date": day.isoformat(), "slot": slot}
    confirmation = render("done_reattempt", lang, tone="formal",
                          date=dates.format_date(day, lang), slot=dates.slot_label(slot, lang))
    return await _write(conv, lang, "reattempt", payload, "reattempt", confirmation,
                        f"Voice call: customer chose re-attempt on {payload['date']}, {slot} ({choice}).")
