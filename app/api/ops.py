"""Ops console API (M5, ARCHITECTURE §7.3).

The 40-person NDR desk uses these endpoints (through web/console.html) to watch
every conversation live, take one over, send messages, trigger write-backs by
hand and see the pilot KPIs.

Auth: when ``OPS_TOKEN`` is configured every endpoint requires it, either as
the ``X-Ops-Token`` header or as ``?token=`` (EventSource cannot set headers).

The agent engine, the TMS client and the ingestion module are imported lazily
inside the handlers: they are separate modules with their own lifecycles, and
this keeps the router importable (and testable) on its own.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import hmac
import importlib
import json
import logging
import re
import time
from types import ModuleType
from typing import Any, AsyncIterator, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import db
from app.agent.guard import PromiseBlocked
from app.brands import all_brands, default_brand_config
from app.config import settings
from app.metrics import compute_metrics

log = logging.getLogger(__name__)

OPEN_STATUSES = ("active", "needs_ops")
PREVIEW_CHARS = 140

# Live TMS lookups from the console are cached briefly: the TMS allows only
# 30 requests/min per key and customer-facing write-backs must not queue behind
# ops staff clicking around.
TMS_LOOKUP_TIMEOUT_SECONDS = 8.0
TMS_CACHE_TTL_SECONDS = 15.0
# SSE cadence.
STREAM_CHECK_SECONDS = 2.0
STREAM_HEARTBEAT_SECONDS = 15.0

# (tenant, awb) -> (fetched at, write-back ledger marker, shipment). A change in the ledger
# (any write by the bot, the customer's STOP or the desk) makes the entry stale at once.
_shipment_cache: dict[tuple[str, str], tuple[float, str, dict[str, Any]]] = {}


def require_ops_token(request: Request) -> None:
    """Reject the request with 401 unless it carries the configured ops token."""
    expected = settings.ops_token
    if not expected:
        return
    supplied = request.headers.get("x-ops-token") or request.query_params.get("token") or ""
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="missing or invalid ops token")


router = APIRouter(prefix="/api/ops", tags=["ops"], dependencies=[Depends(require_ops_token)])


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class AgentBody(BaseModel):
    agent: str = Field(min_length=1, max_length=64)


class AgentMessageBody(AgentBody):
    text: str = Field(min_length=1, max_length=2000)


class AgentActionBody(AgentBody):
    action: Literal["reattempt", "address", "payment_mode", "rto", "opt_out"]
    payload: dict[str, Any] = Field(default_factory=dict)


class SimulateBody(BaseModel):
    reason_code: Literal["CUSTOMER_NOT_REACHABLE", "ADDRESS_ISSUE", "FUTURE_DELIVERY_REQUESTED",
                         "CUSTOMER_REFUSED", "COD_NOT_READY"] = "CUSTOMER_NOT_REACHABLE"
    language: Literal["en", "hi", "ta"] = "en"
    customer_name: str = Field(default="Test Customer", min_length=1, max_length=80)


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------

@router.get("/conversations")
def list_conversations(
    status: str | None = None,
    mode: str | None = None,
    brand: str | None = None,
    reason_code: str | None = None,
    language: str | None = None,
    outcome: str | None = None,
    q: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Live list for the left pane: filtered conversation summaries plus the total count."""
    filters = {"status": status, "mode": mode, "brand": brand, "reason_code": reason_code,
               "language": language, "outcome": outcome, "q": q}
    rows = db.list_conversations(**filters, limit=limit, offset=offset)
    return {"items": _summaries(rows), "total": _count_conversations(**filters)}


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, include_tms: bool = True) -> dict[str, Any]:
    """Everything the desk needs about one conversation.

    ``include_tms=false`` skips the live TMS lookup (the console uses it for
    background refreshes to save TMS rate-limit budget).
    """
    conv = _conversation_or_404(conversation_id)
    ndr = _masked_ndr(conv)
    detail: dict[str, Any] = {
        "conversation": {**conv, "suppressed": _suppressed(conv), "optout": _optout_origin(conv)},
        "messages": db.list_messages(conversation_id),
        "ndr": ndr,
        # Every TMS key gets the same AWBs, so the shipment view is scoped to this conversation's tenant.
        "timeline": db.list_timeline(awb=conv["awb"], tenant=conv["tenant"]),
        "writebacks": db.list_writebacks(awb=conv["awb"], tenant=conv["tenant"]),
    }
    if include_tms:
        detail["tms"] = await _live_shipment(conv)
    return detail


@router.get("/timeline/{awb}")
async def get_timeline(awb: str, tenant: str | None = Query(default=None, max_length=64),
                       include_tms: bool = True) -> dict[str, Any]:
    """Our per-shipment timeline and write-back ledger, next to the TMS's own timeline.

    ``tenant`` scopes the view to one TMS key (the same AWB exists for every
    key). Without it, the tenant is inferred when only one tenant knows the AWB;
    the TMS timeline is fetched only when the tenant is known.
    """
    if tenant is None:
        tenants = {r["tenant"] for r in db.query("SELECT DISTINCT tenant FROM conversations WHERE awb=?", (awb,))}
        tenant = tenants.pop() if len(tenants) == 1 else None
    out: dict[str, Any] = {"awb": awb, "tenant": tenant,
                           "events": db.list_timeline(awb=awb, tenant=tenant),
                           "writebacks": db.list_writebacks(awb=awb, tenant=tenant)}
    if include_tms and tenant:
        shipment = await _live_shipment({"tenant": tenant, "awb": awb})
        out["tms"] = shipment
        out["tms_timeline"] = shipment.get("timeline") if isinstance(shipment.get("timeline"), list) else None
    return out


@router.post("/conversations/{conversation_id}/takeover")
async def takeover(conversation_id: str, body: AgentBody) -> dict[str, Any]:
    """A human agent takes the conversation; the bot goes silent.

    409 when the customer opted out: nobody may message them, so there is nothing to take over.
    """
    conv = _conversation_or_404(conversation_id)
    if _suppressed(conv):
        raise HTTPException(status_code=409, detail="the customer opted out: no calls or messages")
    return await _call_engine("takeover", conversation_id, body.agent)


@router.post("/conversations/{conversation_id}/release")
async def release(conversation_id: str, body: AgentBody) -> dict[str, Any]:
    """Hand the conversation back to the bot."""
    _conversation_or_404(conversation_id)
    return await _call_engine("release", conversation_id, body.agent)


@router.post("/conversations/{conversation_id}/messages")
async def agent_message(conversation_id: str, body: AgentMessageBody) -> dict[str, Any]:
    """Send a message to the customer as a human agent (after a takeover).

    409 when the bot still owns the conversation or the customer opted out;
    422 when the text promises a refund, discount, compensation or similar.
    """
    _conversation_or_404(conversation_id)
    try:
        return await _engine().agent_send(conversation_id, body.agent, body.text)
    except PromiseBlocked as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc) or "not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc) or "not allowed in the current state") from exc


@router.post("/conversations/{conversation_id}/actions")
async def agent_action(conversation_id: str, body: AgentActionBody) -> dict[str, Any]:
    """Agent-triggered write-back (re-attempt, address, prepaid, RTO, opt-out).

    A TMS rejection is not an HTTP error: the result comes back with
    ``ok=false`` and the TMS error code so the console can show it.
    """
    conv = _conversation_or_404(conversation_id)
    result = await _call_engine("ops_action", conversation_id, body.agent, body.action, body.payload)
    _shipment_cache.pop((conv["tenant"], conv["awb"]), None)
    return {"result": _as_dict(result), "conversation": db.get_conversation(conversation_id)}


@router.post("/conversations/{conversation_id}/call")
async def call_customer(conversation_id: str, body: AgentBody) -> dict[str, Any]:
    """Place the outbound voice call (Twilio) for this conversation now.

    Returns ``{"placed": true, "sid"}`` or ``{"placed": false, "reason", "message"}``.
    409 when the customer opted out; 429 when the hourly call limit (VOICE_MAX_CALLS_PER_HOUR) is
    reached; 503 when voice is disabled or not configured.
    """
    conv = _conversation_or_404(conversation_id)
    if _suppressed(conv):
        raise HTTPException(status_code=409, detail="the customer opted out: no calls or messages")
    if not settings.voice_enabled:
        raise HTTPException(status_code=503, detail="voice calls are disabled (set VOICE_ENABLED=true)")
    voice = _module("app.voice")
    result = await voice.place_call(conversation_id)
    if result.get("placed"):
        db.add_timeline(conv["awb"], "HUMAN_ACTION", {"action": "voice_call", "call_sid": result.get("sid")},
                        conversation_id=conversation_id, actor=f"agent:{body.agent}", tenant=conv["tenant"])
        return result
    reason = result.get("reason") or "unknown"
    if reason == "opted_out":
        raise HTTPException(status_code=409, detail="the customer opted out: no calls or messages")
    if reason in ("disabled", "not_configured", "no_public_url"):
        raise HTTPException(status_code=503, detail=_VOICE_REASONS[reason])
    if reason == "rate_limited":
        raise HTTPException(status_code=429, detail=_VOICE_REASONS[reason])
    if reason.startswith("twilio_http_"):
        return {**result, "message": _twilio_message(result)}
    return {**result, "message": _VOICE_REASONS.get(reason, f"the call was not placed ({reason})")}


# What to fix for the Twilio errors a demo setup usually hits (https://www.twilio.com/docs/api/errors).
_TWILIO_HINTS = {
    20003: "check TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN (the current token, from the Twilio console)",
    21205: "the menu URL is invalid: set PUBLIC_BASE_URL to this service's https address, nothing else",
    21210: "TWILIO_FROM_NUMBER is not a verified caller ID or a Twilio number on this account",
    21211: "VOICE_DEMO_TO_NUMBER is not a valid phone number: use E.164, e.g. +919876543210",
    21212: "TWILIO_FROM_NUMBER is not valid: use your Twilio number in E.164, e.g. +17375550123",
    21213: "TWILIO_FROM_NUMBER is required",
    21214: "VOICE_DEMO_TO_NUMBER cannot be reached",
    21215: "calls to this country are blocked: enable India in Twilio Console > Voice > Settings > Geo permissions",
    21216: "VOICE_DEMO_TO_NUMBER is blacklisted or not reachable",
    21219: "trial accounts call only verified numbers: VOICE_DEMO_TO_NUMBER must match a Verified Caller ID exactly",
    21401: "VOICE_DEMO_TO_NUMBER is not a valid phone number: use E.164, e.g. +919876543210",
    21606: "TWILIO_FROM_NUMBER cannot make calls (not a voice-capable number on this account)",
}


def _twilio_message(result: dict[str, Any]) -> str:
    """'Twilio rejected the call (error 21219: ...). Fix: ...' for the console toast."""
    status = result.get("reason", "").removeprefix("twilio_http_")
    code, detail = result.get("twilio_code"), result.get("twilio_message")
    what = f"error {code}" if code else f"HTTP {status}"
    message = f"Twilio rejected the call ({what}{': ' + detail if detail else ''})"
    hint = _TWILIO_HINTS.get(code) if code else None
    if hint is None and "trial" in (detail or "").lower():
        hint = "a Twilio trial account accepts only To, From and Url on a call; upgrade the account for more"
    return f"{message}. Fix: {hint}" if hint else message


@router.get("/conversations/{conversation_id}/pincodes/{pincode}")
async def check_pincode(conversation_id: str, pincode: str) -> dict[str, Any]:
    """Ask the TMS whether a pincode exists and is serviceable, before the desk writes an address.

    Returns ``{"pincode", "valid", "serviceable"}``. 422 for anything but 6 digits; 502/504 when
    the TMS cannot answer (the console then lets the write itself decide).
    """
    conv = _conversation_or_404(conversation_id)
    if not re.fullmatch(r"\d{6}", pincode):
        raise HTTPException(status_code=422, detail="pincode must be exactly 6 digits")
    api_key = db.api_key_for_tenant(conv["tenant"])
    if not api_key:
        raise HTTPException(status_code=503, detail="no TMS API key is registered for this conversation's tenant")
    client_mod = _tms_client()
    try:
        data = await asyncio.wait_for(client_mod.get_client(api_key).check_pincode(pincode),
                                      timeout=TMS_LOOKUP_TIMEOUT_SECONDS)
    except client_mod.TMSNotFound:
        return {"pincode": pincode, "valid": False, "serviceable": False}
    except client_mod.TMSError as exc:
        raise HTTPException(status_code=502, detail=f"TMS could not check the pincode: {exc.message}") from exc
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="TMS did not answer in time") from exc
    return {"pincode": pincode, "valid": bool(data.get("valid")), "serviceable": bool(data.get("serviceable"))}


_VOICE_REASONS = {
    "disabled": "voice calls are disabled (set VOICE_ENABLED=true)",
    "not_configured": "voice is not configured: set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, "
                      "TWILIO_FROM_NUMBER and VOICE_DEMO_TO_NUMBER",
    "no_public_url": "voice needs PUBLIC_BASE_URL set to this service's public https address "
                     "(Twilio fetches the call menu and posts key presses there; localhost is unreachable)",
    "no_valid_date": "no bookable delivery day to offer on the call",
    "network_error": "Twilio could not be reached; try again",
    "rate_limited": "the demo allows only a few voice calls per hour (VOICE_MAX_CALLS_PER_HOUR); try again later",
    "unknown_conversation": "conversation not found",
}


# ---------------------------------------------------------------------------
# KPIs and configuration
# ---------------------------------------------------------------------------

@router.get("/config")
def config() -> dict[str, Any]:
    """Feature flags the console needs (no secrets)."""
    voice_ready = _module("app.voice").configured()  # credentials, numbers and a public https URL
    return {"voice_enabled": voice_ready, "eval_hooks_enabled": bool(settings.eval_hooks_enabled),
            "llm_enabled": bool(settings.llm_enabled)}

@router.get("/metrics")
def metrics(
    brand: str | None = None,
    reason_code: str | None = None,
    language: str | None = None,
    channel: str | None = None,
    since: str | None = None,
    until: str | None = None,
) -> dict[str, Any]:
    """Pilot KPIs (ARCHITECTURE §8), optionally narrowed by brand / reason / language / channel / time."""
    return compute_metrics({"brand": brand, "reason_code": reason_code, "language": language,
                            "channel": channel, "since": since, "until": until})


@router.get("/brands")
def brands() -> dict[str, Any]:
    """Configured brand policies and the default applied to unknown brands."""
    return {"items": [b.to_dict() for b in all_brands()], "default": default_brand_config().to_dict()}


# ---------------------------------------------------------------------------
# Sandbox helpers
# ---------------------------------------------------------------------------

@router.post("/simulate")
async def simulate(body: SimulateBody) -> dict[str, Any]:
    """Create a fresh sandbox NDR in the TMS, ingest it and return its customer chat URL."""
    api_key = _default_api_key()
    client_mod, ingest_mod = _tms_client(), _module("app.tms.ingest")
    db.register_tenant(api_key)
    try:
        ndr = await client_mod.get_client(api_key).create_sandbox_ndr(
            body.reason_code, body.language, body.customer_name)
    except client_mod.TMSError as exc:
        raise HTTPException(status_code=502, detail=f"TMS could not create a sandbox NDR: {exc.message}") from exc

    # The sandbox gives every simulated NDR the same placeholder phone, so one STOP in a
    # demo chat would silence every later simulated customer. Give each one its own
    # (fake) number instead. Real and polled NDRs keep the TMS phone untouched.
    ndr = {**ndr, "customer": {**(ndr.get("customer") or {}), "phone": _demo_phone(ndr["awb"])}}
    conversation_id = await ingest_mod.ingest_ndr(ndr, api_key, "sandbox")
    if conversation_id is None:
        existing = db.find_active_conversation(ndr["awb"], db.tenant_of(api_key))
        if existing is not None:
            conversation_id = existing["id"]
        else:
            started = await _engine().start_conversation(ndr, api_key, channel="web")
            conversation_id = started["conversation"]["id"]
    return {"conversation_id": conversation_id, "awb": ndr["awb"], "chat_url": f"/chat/{conversation_id}"}


@router.post("/poll")
async def poll() -> dict[str, Any]:
    """Run one TMS poll cycle now instead of waiting for the background loop."""
    api_key = _default_api_key()
    client_mod, ingest_mod = _tms_client(), _module("app.tms.ingest")
    try:
        new = await ingest_mod.poll_once(api_key)
    except client_mod.TMSError as exc:
        raise HTTPException(status_code=502, detail=f"TMS poll failed: {exc.message}") from exc
    return {"new_ndrs": new}


# ---------------------------------------------------------------------------
# Live updates
# ---------------------------------------------------------------------------

@router.get("/stream")
async def stream(request: Request) -> StreamingResponse:
    """Server-sent events: ``{"version": ...}`` whenever conversations change."""
    return StreamingResponse(
        change_events(request.is_disconnected),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


def change_version() -> str:
    """A cheap fingerprint that changes whenever a conversation, message or timeline event changes."""
    row = db.query_one(
        "SELECT (SELECT MAX(updated_at) FROM conversations) AS conv, "
        "(SELECT MAX(id) FROM messages) AS msg, "
        "(SELECT MAX(id) FROM timeline_events) AS tl"
    ) or {}
    return f"{row.get('conv') or ''}|{row.get('msg') or 0}|{row.get('tl') or 0}"


async def change_events(is_disconnected: Any) -> AsyncIterator[str]:
    """Yield SSE frames: a version event on start and on every change, a comment as heartbeat.

    ``is_disconnected`` is an async callable (``Request.is_disconnected``);
    the generator ends once it returns True.
    """
    yield "retry: 3000\n\n"
    last_version: str | None = None
    last_sent = time.monotonic()
    while not await is_disconnected():
        version = change_version()
        now = time.monotonic()
        if version != last_version:
            last_version = version
            last_sent = now
            yield f"data: {json.dumps({'version': version})}\n\n"
        elif now - last_sent >= STREAM_HEARTBEAT_SECONDS:
            last_sent = now
            yield ": heartbeat\n\n"
        await asyncio.sleep(STREAM_CHECK_SECONDS)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _module(name: str) -> ModuleType:
    return importlib.import_module(name)


def _engine() -> ModuleType:
    return _module("app.agent.engine")


def _tms_client() -> ModuleType:
    return _module("app.tms.client")


def _default_api_key() -> str:
    if not settings.tms_api_key:
        raise HTTPException(status_code=503, detail="TMS_API_KEY is not configured")
    return settings.tms_api_key


def _suppressed(conv: dict[str, Any]) -> bool:
    """The customer opted out (on this or another shipment of the tenant): nothing may reach them."""
    if conv["status"] == "opted_out":
        return True
    ndr = db.get_ndr(conv["ndr_id"]) if conv.get("ndr_id") else None
    return db.is_opted_out((ndr or {}).get("phone"), conv["tenant"])


def _demo_phone(awb: str) -> str:
    """A stable fake 10-digit mobile number for a simulated NDR, derived from its AWB."""
    digits = str(int(hashlib.sha256(awb.encode()).hexdigest(), 16))[:9]
    return "6" + digits  # Indian mobile numbers start with 6-9; this is never dialled


def _optout_origin(conv: dict[str, Any]) -> dict[str, Any] | None:
    """Where the customer opted out, so the desk can tell "STOP here" from "STOP on another parcel".

    Returns {"awb", "at", "here"} or None. No phone number is included.
    """
    ndr = db.get_ndr(conv["ndr_id"]) if conv.get("ndr_id") else None
    row = db.get_optout((ndr or {}).get("phone"), conv["tenant"])
    if row is None:
        return None
    return {"awb": row["awb"], "at": row["created_at"], "here": row["awb"] == conv["awb"]}


def _conversation_or_404(conversation_id: str) -> dict[str, Any]:
    conv = db.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    return conv


async def _call_engine(name: str, *args: Any) -> Any:
    """Call an engine coroutine, mapping its refusals to HTTP errors.

    The engine raises ``LookupError`` for unknown conversations and
    ``ValueError`` for operations that do not fit the conversation's state
    (e.g. an agent message while the bot is in control).
    """
    try:
        return await getattr(_engine(), name)(*args)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc) or "not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc) or "not allowed in the current state") from exc


def _as_dict(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return value


def mask_phone(phone: str | None) -> str | None:
    """Show only the last two digits: '9876543221' -> '••••••••21'."""
    if not phone:
        return phone
    digits = "".join(ch for ch in phone if ch.isdigit())
    return "•" * max(len(digits) - 2, 0) + digits[-2:]


def _masked_ndr(conv: dict[str, Any]) -> dict[str, Any] | None:
    ndr = db.get_ndr(conv["ndr_id"]) if conv.get("ndr_id") else None
    if ndr is None:
        ndr = db.get_ndr_by_awb(conv["awb"], conv["tenant"])
    if ndr is None:
        return None
    ndr.pop("raw", None)  # the raw TMS payload carries the unmasked phone
    ndr["phone"] = mask_phone(ndr.get("phone"))
    return ndr


async def _live_shipment(conv: dict[str, Any]) -> dict[str, Any]:
    """GET /v1/shipments/{awb} from the TMS, or ``{"error": ...}`` when that is not possible."""
    cache_key = (conv["tenant"], conv["awb"])
    marker = _writeback_marker(conv["tenant"], conv["awb"])
    cached = _shipment_cache.get(cache_key)
    if cached is not None and time.monotonic() - cached[0] < TMS_CACHE_TTL_SECONDS and cached[1] == marker:
        return cached[2]

    api_key = db.api_key_for_tenant(conv["tenant"])
    if not api_key:
        return {"error": "no TMS API key is registered for this conversation's tenant"}
    client_mod = _tms_client()
    try:
        # Low priority: a desk agent browsing conversations must never starve the bot's
        # write-backs, which share this tenant's TMS rate limit (graders' keys included).
        shipment = await asyncio.wait_for(
            client_mod.get_client(api_key).get_shipment(conv["awb"], priority="low"),
            timeout=TMS_LOOKUP_TIMEOUT_SECONDS)
    except client_mod.TMSNotFound:
        return {"error": "shipment not found in the TMS"}
    except client_mod.TMSError as exc:
        log.warning("live TMS lookup failed for a console view: %s", exc.code or exc.status)
        return {"error": f"TMS unavailable: {exc.message}"}
    except asyncio.TimeoutError:
        return {"error": "TMS did not answer in time"}
    _shipment_cache[cache_key] = (time.monotonic(), marker, shipment)
    return shipment


def _writeback_marker(tenant: str, awb: str) -> str:
    """Fingerprint of this shipment's write-back ledger; it changes with every write or status change."""
    row = db.query_one(
        "SELECT COUNT(*) AS n, MAX(updated_at) AS u, GROUP_CONCAT(status) AS s FROM writebacks WHERE awb=? AND tenant=?",
        (awb, tenant),
    ) or {}
    return f"{row.get('n') or 0}|{row.get('u') or ''}|{row.get('s') or ''}"


def _count_conversations(*, status: str | None, mode: str | None, brand: str | None, reason_code: str | None,
                         language: str | None, outcome: str | None, q: str | None) -> int:
    """Total matching the same filters as ``db.list_conversations`` (which has no count)."""
    where: list[str] = []
    params: list[Any] = []
    for col, val in (("status", status), ("mode", mode), ("brand", brand), ("reason_code", reason_code),
                     ("language", language), ("outcome", outcome)):
        if val:
            where.append(f"{col}=?")
            params.append(val)
    if q:
        where.append("(awb LIKE ? OR id LIKE ?)")
        params += [f"%{q}%", f"%{q}%"]
    sql = "SELECT COUNT(*) AS n FROM conversations" + (" WHERE " + " AND ".join(where) if where else "")
    row = db.query_one(sql, tuple(params))
    return int(row["n"]) if row else 0


def _summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """List-pane rows: no PII beyond the customer's first name."""
    if not rows:
        return []
    ids = [r["id"] for r in rows]
    marks = ",".join("?" * len(ids))
    last_msgs = {
        m["conversation_id"]: m
        for m in db.query(
            f"""SELECT m.conversation_id, m.sender, m.text, m.created_at FROM messages m
                JOIN (SELECT conversation_id, MAX(id) AS mid FROM messages
                      WHERE conversation_id IN ({marks}) GROUP BY conversation_id) x ON m.id = x.mid""",
            tuple(ids),
        )
    }
    ndr_ids = [r["ndr_id"] for r in rows if r.get("ndr_id")]
    names = {
        n["ndr_id"]: n["customer_name"]
        for n in (db.query(f"SELECT ndr_id, customer_name FROM ndrs WHERE ndr_id IN ({','.join('?' * len(ndr_ids))})",
                           tuple(ndr_ids)) if ndr_ids else [])
    }
    now = db.now_utc()
    items = []
    for r in rows:
        last = last_msgs.get(r["id"])
        full_name = (names.get(r.get("ndr_id")) or "").strip()
        items.append({
            "id": r["id"],
            "awb": r["awb"],
            "brand": r["brand"],
            "reason_code": r["reason_code"],
            "channel": r["channel"],
            "language": r["language"],
            "state": r["state"],
            "status": r["status"],
            "mode": r["mode"],
            "assigned_to": r["assigned_to"],
            "outcome": r["outcome"],
            "customer_first_name": full_name.split()[0] if full_name else None,
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "first_contact_at": r["first_contact_at"],
            "resolved_at": r["resolved_at"],
            "last_message": {
                "sender": last["sender"],
                "text": _preview(last["text"]),
                "created_at": last["created_at"],
            } if last else None,
            "minutes_waiting": _minutes_waiting(r, last, now),
        })
    return items


def _preview(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= PREVIEW_CHARS else flat[: PREVIEW_CHARS - 1] + "…"


def _minutes_waiting(conv: dict[str, Any], last: dict[str, Any] | None, now: Any) -> int | None:
    """How long someone has been waiting on us, for open conversations.

    The customer is waiting when their message is the latest one; a
    conversation in the ops queue is waiting on the desk since it was last
    updated (handed off). Otherwise None.
    """
    if conv["status"] not in OPEN_STATUSES:
        return None
    if last is not None and last["sender"] == "customer":
        since = db.parse_iso(last["created_at"])
    elif conv["status"] == "needs_ops" or conv["mode"] == "human":
        since = db.parse_iso(conv["updated_at"])
    else:
        return None
    return max(int((now - since).total_seconds() // 60), 0) if since else None
