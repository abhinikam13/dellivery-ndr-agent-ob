"""Conversation engine: the per-conversation state machine (M3).

This module is the only place where the agent *decides* anything. The NLU (rules
first, Claude as a fallback) only turns a customer message into a `Parsed`
structure; every customer-facing sentence comes from `templates.render`, and
every TMS write goes through `writeback.perform` after the customer confirmed a
read-back of exactly what will be written.

Flow (see ARCHITECTURE.md §4.2)::

    GREETED ─▶ COLLECTING ─▶ CONFIRMING ─"yes"─▶ write-back ─▶ DONE
                   ▲              │
                   └─"no"/fix─────┘

Side exits: STOP (opt-out, silence forever), abuse (polite close, no write),
discount asks (no promise, stays open), off-topic (steer back), "talk to a
human" / repeated non-understanding (hand to ops), silence (one reminder, then
ops; driven by `scheduler_tick`).

`slots` (JSON on the conversation row) carries the pending intent and what has
been collected so far: ``intent`` (reattempt | address_update | prepaid | rto),
``date`` (ISO), ``slot``, ``line1``, ``landmark``, ``pincode``, ``city`` (only when the
customer names a city other than the NDR's), ``pending_reattempt`` (a day given with an address
change, read back after the address is written), ``rejected_pincodes``, ``rto_reason``, ``expecting`` and the counters
``redirects``, ``discount_requests``, ``unknown_count`` and ``landmark_refusals``.

Messages for one conversation are serialised with an `asyncio.Lock` per
conversation id, shared by the message handler, the scheduler and the ops
actions. Timeline details never contain phone numbers or message text.
"""
from __future__ import annotations

import asyncio
import logging
import re
import weakref
from dataclasses import replace
from datetime import date, datetime
from typing import Any

from app import db, writeback
from app.agent import dates, templates
from app.agent.guard import PromiseBlocked, find_promise
from app.agent.language import detect_language
from app.agent.llm import llm_parse
from app.agent.pincodes import city_for_pincode
from app.agent.nlu import (ParseContext, Parsed, canonical_city, has_house_number, house_number_span, is_unit_only,
                           parse)
from app.brands import BrandConfig, get_brand_config
from app.config import settings
from app.tms.client import TMSError, deadline_scope, get_client
from app.writeback import WritebackResult

log = logging.getLogger("app.agent.engine")

# Conversation states set by the engine (a new conversation starts in GREETED, see db.create_conversation).
COLLECTING = "COLLECTING"
CONFIRMING = "CONFIRMING"
DONE = "DONE"
CLOSED = "CLOSED"

REPLY_LANGUAGES = ("en", "hi", "hinglish", "ta")
GREETING_LANGUAGES = frozenset({"en", "hi", "ta"})

# NLU intent -> pending business intent collected by the engine.
_PENDING_OF_INTENT = {
    "reattempt": "reattempt",
    "address_update": "address_update",
    "prepaid": "prepaid",
    "refuse_rto": "rto",
}
_BUSINESS_INTENTS = frozenset({*_PENDING_OF_INTENT, "want_delivery"})
# Intents that never need the LLM to look for missing fields.
_NO_FIELD_INTENTS = frozenset({"opt_out", "abuse", "discount_request", "human_request", "off_topic",
                               "affirm", "deny", "already_paid", "greeting"})
# `ParseContext.expecting` value -> the Parsed attributes that would answer it.
_EXPECTED_ATTRS = {
    "date": ("day_offset", "weekday"),
    "slot": ("slot",),
    "line1": ("line1",),
    "landmark": ("landmark",),
    "pincode": ("pincode",),
}
_ADDRESS_FIELDS = ("line1", "landmark", "pincode")

# Pending intent -> write-back action, and -> the template reporting success.
_WRITE_ACTION = {"reattempt": "reattempt", "address_update": "address", "prepaid": "payment_mode", "rto": "rto"}
_DONE_TEMPLATE = {"reattempt": "done_reattempt", "address_update": "done_address", "prepaid": "done_prepaid",
                  "rto": "done_rto"}
# Write-back action -> conversation outcome; ops-console action names -> write-back action.
_OUTCOME_OF_ACTION = {"reattempt": "reattempt", "address": "address_update", "payment_mode": "prepaid",
                      "rto": "rto", "opt_out": "opt_out"}
_ACTION_ALIASES = {"address_update": "address", "prepaid": "payment_mode"}

# Template fields that echo the customer's own words (read-backs); see `_send_bot`.
_ECHOED_FIELDS = ("line1", "landmark", "city", "name", "brand")

MAX_UNKNOWN = 3              # consecutive messages we fail to understand before handing to ops
LOW_CONFIDENCE = 0.6         # below this the rules' parse is double-checked by the LLM
REATTEMPT_NOTE = "Customer confirmed via chat"

_PINCODE_RE = re.compile(r"[1-9][0-9]{5}")
# "I never ordered this" / "maine order hi nahi kiya" / "मैंने ऑर्डर नहीं किया" / "ஆர்டர் செய்யவில்லை"
_NOT_ORDERED_RE = re.compile(
    r"(?:never|didn[’']?t|did not|not)\s+order|order\s+(?:hi\s+)?nahi|ऑर्डर\s*(?:ही\s*)?नहीं|ஆர்டர்\s*செய்யவில்லை",
    re.IGNORECASE,
)
# The customer says the cash was not ready ("cash nahi hai", "पैसे नहीं हैं", "பணம் இல்லை").
_CASH_RE = re.compile(r"\bcash\b|\bpaise\b|\bpaisa\b|नकद|पैसे|कैश|பணம்|காசு", re.IGNORECASE)

class ConversationNotFound(LookupError):
    """No conversation with this id."""


class ConversationOptedOut(ValueError):
    """The customer opted out; nothing may be sent to them."""


# Most customer messages a bot turn may spend waiting on the TMS before replying is decided by
# settings.tms_turn_budget_seconds; background retries of an unconfirmed write stop after this many.
MAX_PENDING_WRITE_RETRIES = 5


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------

def guard_outbound(text: str) -> str:
    """Return `text` unchanged, or raise `PromiseBlocked` (a ValueError) if it makes a promise.

    Covers refunds, discounts, cashback, compensation, waivers, guarantees,
    free delivery/gifts, "% off" and money-back wording in all four languages.
    A mention only passes when a negation belongs to it ("I can't offer
    discounts, refunds or free delivery", "छूट नहीं दे सकते"); see `app.agent.guard`.
    """
    term = find_promise(text)
    if term is not None:
        raise PromiseBlocked(term)
    return text


# ---------------------------------------------------------------------------
# Locks
# ---------------------------------------------------------------------------

_locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()


def _lock(conversation_id: str) -> asyncio.Lock:
    """The lock serialising everything that changes one conversation."""
    lock = _locks.get(conversation_id)
    if lock is None:
        lock = asyncio.Lock()
        _locks[conversation_id] = lock
    return lock


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _reply_language(language: str | None, brand: BrandConfig) -> str:
    """The language we answer in: the customer's, if the brand allows it, else English."""
    lang = language if language in REPLY_LANGUAGES else "en"
    return lang if lang in brand.languages else "en"


def _ops_contact(brand: BrandConfig) -> str:
    return brand.ops_contact or settings.ops_contact


def _date_options(lang: str) -> list[str]:
    """The bookable re-attempt dates, formatted for the customer (templates join the list)."""
    return [dates.format_date(d, lang) for d in dates.reattempt_window()]


def _slot_text(slot: str, lang: str) -> str:
    """Slot as shown to the customer, with its hours: "evening (4–8pm)" / "शाम (4–8pm)"."""
    return dates.slot_label(slot, lang, with_hours=True)


def _ndr_of(conv: dict) -> dict:
    return (db.get_ndr(conv["ndr_id"]) if conv.get("ndr_id") else None) or {}


def _suppressed(conv: dict, ndr: dict | None = None) -> bool:
    """True if nothing may be sent on this conversation (opted out here or anywhere)."""
    if conv["status"] == "opted_out":
        return True
    return db.is_opted_out((ndr if ndr is not None else _ndr_of(conv)).get("phone"), conv["tenant"])


def is_suppressed(conv: dict) -> bool:
    """Public form of the suppression check: the customer opted out (on this or any shipment)."""
    return _suppressed(conv)


def conversation_lock(conversation_id: str) -> asyncio.Lock:
    """The lock serialising every change to one conversation (chat turns, ops actions, voice callbacks)."""
    return _lock(conversation_id)


def _require(conversation_id: str) -> dict:
    conv = db.get_conversation(conversation_id)
    if conv is None:
        raise ConversationNotFound(conversation_id)
    return conv


def _timeline(conv: dict, type_: str, detail: dict | None = None, actor: str = "bot") -> None:
    db.add_timeline(conv["awb"], type_, detail, conversation_id=conv["id"], actor=actor, tenant=conv["tenant"])


def _send_bot(conv: dict, key: str, lang: str, policy: BrandConfig, /, **kw: Any) -> dict | None:
    """Render a template, pass it through the promise guard and store it as a bot message.

    `kw` are the template fields (they may include ``brand``, the display name).
    Returns the message row, or None if the guard blocked it (recorded for ops).
    """
    text = templates.render(key, lang, tone=policy.tone, **kw)
    # Values the customer gave us are read back verbatim and are place names, not promises
    # ("near Discount Bazaar"): the guard checks the template wording around them.
    checked = text
    for field in _ECHOED_FIELDS:
        value = kw.get(field)
        if isinstance(value, str) and value.strip():
            checked = checked.replace(value, " ")
    try:
        guard_outbound(checked)
    except ValueError:
        log.error("blocked outbound bot message conversation=%s template=%s: promise lexicon", conv["id"], key)
        _timeline(conv, "OUTBOUND_BLOCKED", {"template": key, "language": lang})
        return None
    msg = db.add_message(conv["id"], "bot", text, meta={"template": key, "language": lang})
    _timeline(conv, "MESSAGE_SENT", {"template": key, "language": lang, "message_id": msg["id"]})
    return msg


async def _perform(conv: dict, api_key: str, action: str, payload: dict, actor: str) -> WritebackResult:
    """`writeback.perform`, with any unexpected error turned into a failed result.

    `perform` reports TMS problems as results; this only catches bugs and bad
    payloads so the customer still gets a reply and ops sees the failure.
    """
    try:
        return await writeback.perform(conversation_id=conv["id"], awb=conv["awb"], api_key=api_key,
                                       action=action, payload=payload, actor=actor)
    except Exception as exc:  # noqa: BLE001 - a write-back bug must not leave the customer without a reply
        log.exception("write-back raised conversation=%s action=%s", conv["id"], action)
        return WritebackResult(ok=False, status="failed", error_code="INTERNAL_ERROR", message=str(exc),
                               response=None)


def _done_kwargs(outcome: str, detail: dict, lang: str) -> dict[str, Any]:
    """Template arguments for the `done_*` message of an outcome."""
    if outcome == "reattempt":
        return {"date": dates.format_date(date.fromisoformat(detail["date"]), lang),
                "slot": _slot_text(detail["slot"], lang)}
    if outcome == "address_update":
        return {"line1": detail.get("line1", ""), "landmark": detail.get("landmark", ""),
                "pincode": detail.get("pincode", "")}
    if outcome == "prepaid":
        return {"link": detail.get("payment_link") or ""}
    return {}


def _merge_parsed(rules: Parsed, llm: Parsed) -> Parsed:
    """Combine the rules' parse with the LLM's.

    The LLM's intent is used only when the rules had none (or a weaker one);
    fields the rules extracted always win, the LLM fills the gaps.
    """
    use_llm_intent = rules.intent == "unknown" or (rules.confidence < LOW_CONFIDENCE
                                                   and llm.confidence > rules.confidence)
    filled = {name: getattr(rules, name) if getattr(rules, name) is not None else getattr(llm, name)
              for name in ("day_offset", "weekday", "slot", "line1", "landmark", "pincode")}
    if use_llm_intent:
        return replace(rules, intent=llm.intent, confidence=llm.confidence, source=llm.source, **filled)
    return replace(rules, **filled)


def _needs_llm(parsed: Parsed, ctx: ParseContext) -> bool:
    if parsed.intent == "unknown" or parsed.confidence < LOW_CONFIDENCE:
        return True
    attrs = _EXPECTED_ATTRS.get(ctx.expecting or "")
    return (attrs is not None and parsed.intent not in _NO_FIELD_INTENTS
            and all(getattr(parsed, a) is None for a in attrs))


async def _understand(text: str, ctx: ParseContext, conversation_id: str) -> Parsed:
    """Rules first; Claude only for what the rules could not read."""
    parsed = parse(text, ctx)
    if not settings.llm_enabled or not _needs_llm(parsed, ctx):
        return parsed
    fallback = await llm_parse(text, ctx, conversation_id=conversation_id)
    return _merge_parsed(parsed, fallback) if fallback is not None else parsed


def _field_names(parsed: Parsed) -> list[str]:
    return [n for n in ("day_offset", "weekday", "slot", "line1", "landmark", "pincode")
            if getattr(parsed, n) is not None]


def _parsed_date(parsed: Parsed) -> date | None:
    if parsed.day_offset is None and parsed.weekday is None:
        return None
    return dates.resolve(parsed.day_offset, parsed.weekday)


def _clean_pincode(raw: str) -> str:
    return re.sub(r"\s+", "", raw)


# ---------------------------------------------------------------------------
# One customer turn
# ---------------------------------------------------------------------------

class _Turn:
    """Everything one customer message needs: context, pending changes and replies."""

    def __init__(self, conv: dict, text: str, lang: str, brand: BrandConfig, ndr: dict) -> None:
        self.conv = conv
        self.text = text
        self.lang = lang
        self.brand = brand
        self.ndr = ndr
        self.api_key = db.api_key_for_tenant(conv["tenant"]) or ""
        self.slots: dict[str, Any] = dict(conv["slots"] or {})
        self.changes: dict[str, Any] = {}
        self.sent: list[dict] = []

    # -- output -------------------------------------------------------------

    def say(self, key: str, **kw: Any) -> None:
        msg = _send_bot(self.conv, key, self.lang, self.brand, **kw)
        if msg is not None:
            self.sent.append(msg)

    def event(self, type_: str, detail: dict | None = None) -> None:
        _timeline(self.conv, type_, detail)

    def set_state(self, state: str, expecting: str | None = None) -> None:
        self.changes["state"] = state
        self.slots["expecting"] = expecting

    def flush(self) -> None:
        db.update_conversation(self.conv["id"], slots=self.slots, **self.changes)

    # -- derived ------------------------------------------------------------

    @property
    def status(self) -> str:
        return self.changes.get("status", self.conv["status"])

    @property
    def outcome(self) -> str | None:
        return self.changes.get("outcome", self.conv["outcome"])

    @property
    def outcome_detail(self) -> dict:
        return self.changes.get("outcome_detail", self.conv["outcome_detail"]) or {}

    @property
    def reason_code(self) -> str:
        return self.conv.get("reason_code") or ""

    @property
    def ops_contact(self) -> str:
        return _ops_contact(self.brand)

    def options(self) -> list[str]:
        return _date_options(self.lang)

    def summary(self) -> str:
        """What was written, in a few words, for `already_done` ("Wed, 24 Dec, evening (4–8pm)").

        Outcomes without details of their own (an RTO) return "" and the template
        drops the summary segment.
        """
        kw = _done_kwargs(self.outcome or "", self.outcome_detail, self.lang)
        return ", ".join(str(v) for v in kw.values() if v)

    def bump(self, counter: str) -> int:
        self.slots[counter] = int(self.slots.get(counter) or 0) + 1
        return self.slots[counter]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def start_conversation(ndr: dict, api_key: str, *, channel: str = "web") -> dict:
    """Open a conversation for an NDR and send the greeting.

    Returns ``{"conversation": row, "messages": [bot message rows]}``.

    * A customer on the suppression list gets a conversation record with status
      ``opted_out`` (timeline ``SKIPPED_OPTED_OUT``) and no message at all.
    * The ``web`` channel re-uses an active conversation for the same shipment
      (``messages`` is then empty). The ``eval`` channel always starts fresh and
      closes any older active conversation for the shipment as ``superseded``,
      so two conversations can never write for the same AWB.
    """
    tenant = db.register_tenant(api_key)
    db.upsert_ndr(ndr, tenant, source="eval" if channel == "eval" else "manual")
    awb = ndr["awb"]
    customer = ndr.get("customer") or {}

    if channel == "eval":
        _supersede_active(awb, tenant)
    else:
        existing = db.find_active_conversation(awb, tenant)
        if existing is not None:
            return {"conversation": existing, "messages": []}

    preferred = customer.get("preferred_language")
    language = preferred if preferred in GREETING_LANGUAGES else "en"
    conv = db.create_conversation(ndr=ndr, tenant=tenant, channel=channel, language=language)

    if db.is_opted_out(customer.get("phone"), tenant):
        _timeline(conv, "SKIPPED_OPTED_OUT", {"ndr_id": ndr.get("ndr_id"), "channel": channel}, actor="system")
        conv = db.update_conversation(conv["id"], status="opted_out", state=CLOSED, outcome="suppressed")
        return {"conversation": conv, "messages": []}

    brand = get_brand_config(ndr.get("brand"))
    _timeline(conv, "CONVERSATION_STARTED", {"ndr_id": ndr.get("ndr_id"), "reason_code": ndr.get("reason_code"),
                                             "channel": channel, "language": language, "brand": brand.name},
              actor="system")
    lang = _reply_language(language, brand)
    key, kw = _greeting(ndr, brand, lang)
    async with _lock(conv["id"]):
        msg = _send_bot(conv, key, lang, brand, **kw)
        conv = db.get_conversation(conv["id"]) or conv
    return {"conversation": conv, "messages": [msg] if msg else []}


async def handle_customer_message(conversation_id: str, text: str) -> list[dict]:
    """Store a customer message, decide, write back if confirmed, return the new bot messages.

    Returns ``[]`` when the bot must stay silent: opted-out conversations, human
    mode (except for an opt-out, which is honoured in every mode), superseded
    conversations, and closed conversations that receive nothing actionable.
    All TMS work in the turn shares `settings.tms_turn_budget_seconds`. Raises
    `ConversationNotFound` for an unknown id.
    """
    _require(conversation_id)
    async with _lock(conversation_id):
        conv = _require(conversation_id)
        text = (text or "").strip()
        db.add_message(conversation_id, "customer", text)
        _timeline(conv, "MESSAGE_RECEIVED", {"chars": len(text)}, actor="customer")
        ndr = _ndr_of(conv)
        if _suppressed(conv, ndr):
            await _retry_opt_out(conv)  # STOP must reach the TMS even if it was down the first time
            return []

        brand = get_brand_config(conv["brand"])
        detected = detect_language(text, conv["language"] or "en")
        turn = _Turn(conv, text, _reply_language(detected, brand), brand, ndr)
        turn.changes["language"] = detected
        with deadline_scope(settings.tms_turn_budget_seconds):
            if conv["mode"] == "human":
                # A person owns the chat and the bot stays silent, except for STOP: opting out works in
                # every mode (one acknowledgement, TMS opt-out, and the desk can no longer message).
                if _is_opt_out(text, turn):
                    await _opt_out(turn)
                    turn.flush()
                return turn.sent
            await _respond(turn)
        turn.flush()
        return turn.sent


async def scheduler_tick(now: datetime | None = None) -> dict:
    """Send due reminders and hand silent conversations to ops.

    A conversation is waiting on the customer when the bot spoke last. After
    `settings.reminder_after_seconds` of silence it gets a reminder (up to the
    brand's `max_reminders`); after `settings.handoff_after_reminder_seconds`
    more it is handed to ops (`needs_ops`, outcome `no_reply`) without another
    message. `now` (timezone-aware, default: the current UTC time) is the
    clock the silences are measured against. Returns ``{"reminders": n, "handoffs": n}``.
    """
    now = now or db.now_utc()
    counts = {"reminders": 0, "handoffs": 0}
    retried = await _retry_unconfirmed_writes()
    if retried:
        counts["writes_retried"] = retried
    candidates = db.query("SELECT id FROM conversations WHERE status='active' AND mode='bot'")
    for row in candidates:
        async with _lock(row["id"]):
            conv = db.get_conversation(row["id"])
            if conv is None or conv["status"] != "active" or conv["mode"] != "bot" or not _awaiting_customer(conv):
                continue
            ndr = _ndr_of(conv)
            if _suppressed(conv, ndr):
                continue
            brand = get_brand_config(conv["brand"])
            silence = (now - db.parse_iso(conv["last_bot_msg_at"])).total_seconds()  # type: ignore[operator]
            if conv["reminder_count"] < brand.max_reminders:
                if silence >= settings.reminder_after_seconds:
                    _send_reminder(conv, brand, ndr)
                    counts["reminders"] += 1
            elif silence >= settings.handoff_after_reminder_seconds:
                await _hand_off_no_reply(conv)
                counts["handoffs"] += 1
    return counts


async def force_no_reply(conversation_id: str) -> list[dict]:
    """Run the no-reply path now (eval harness): a reminder if none is due yet, else the hand-off.

    Returns the bot messages sent (the reminder, or ``[]`` for the silent hand-off).
    """
    _require(conversation_id)
    async with _lock(conversation_id):
        conv = _require(conversation_id)
        ndr = _ndr_of(conv)
        if conv["status"] != "active" or conv["mode"] != "bot" or _suppressed(conv, ndr):
            return []
        brand = get_brand_config(conv["brand"])
        if conv["reminder_count"] < brand.max_reminders:
            msg = _send_reminder(conv, brand, ndr)
            return [msg] if msg else []
        await _hand_off_no_reply(conv)
        return []


async def takeover(conversation_id: str, agent: str) -> dict:
    """A desk agent takes the conversation: the bot goes silent. Returns the conversation row."""
    async with _lock(conversation_id):
        conv = _require(conversation_id)
        conv = db.update_conversation(conversation_id, mode="human", assigned_to=agent)
        _timeline(conv, "HUMAN_TAKEOVER", {"agent": agent}, actor=f"agent:{agent}")
        _announce(conv, "agent_joined")
        return db.get_conversation(conversation_id)  # type: ignore[return-value]


async def release(conversation_id: str, agent: str) -> dict:
    """Hand the conversation back to the bot. Returns the conversation row."""
    async with _lock(conversation_id):
        conv = _require(conversation_id)
        fields: dict[str, Any] = {"mode": "bot", "assigned_to": None}
        if conv["status"] == "needs_ops":
            fields.update(status="active", outcome=None if conv["outcome"] == "no_reply" else conv["outcome"])
        conv = db.update_conversation(conversation_id, **fields)
        _timeline(conv, "HUMAN_RELEASED", {"agent": agent}, actor=f"agent:{agent}")
        _announce(conv, "agent_left")
        return db.get_conversation(conversation_id)  # type: ignore[return-value]


async def agent_send(conversation_id: str, agent: str, text: str) -> dict:
    """Store a message typed by a desk agent. Returns the message row.

    The agent must have taken the conversation over (otherwise the bot and the
    agent would answer at once), the customer must not have opted out, and the
    text goes through the same promise guard as bot messages. Raises
    `ConversationOptedOut`, `PromiseBlocked` or ValueError (not taken over).
    """
    async with _lock(conversation_id):
        conv = _require(conversation_id)
        if _suppressed(conv):
            raise ConversationOptedOut(f"the customer opted out of messages ({conversation_id})")
        if conv["mode"] != "human":
            raise ValueError("take the conversation over before messaging the customer")
        term = find_promise(text)
        if term is not None:
            _timeline(conv, "AGENT_MESSAGE_BLOCKED", {"reason": "promise", "term": term}, actor=f"agent:{agent}")
            raise PromiseBlocked(term)
        msg = db.add_message(conversation_id, "agent", text, meta={"agent": agent})
        _timeline(conv, "MESSAGE_SENT", {"sender": "agent", "message_id": msg["id"]}, actor=f"agent:{agent}")
        return msg


async def ops_action(conversation_id: str, agent: str, action: str, payload: dict) -> WritebackResult:
    """A desk agent triggers a write-back. Updates status/outcome like the bot path on success.

    `action` is a write-back action (reattempt | address | payment_mode | rto |
    opt_out) or the engine's name for it (address_update, prepaid). Raises
    ValueError for an unknown action.
    """
    action = _ACTION_ALIASES.get(action, action)
    if action not in writeback.ACTIONS:
        raise ValueError(f"unknown action {action!r}")
    async with _lock(conversation_id):
        conv = _require(conversation_id)
        ndr = _ndr_of(conv)
        payload = dict(payload or {})
        if action == "address":
            payload.setdefault("city", (ndr.get("address") or {}).get("city", ""))
        elif action == "payment_mode":
            payload.setdefault("mode", "prepaid")
        actor = f"agent:{agent}"
        api_key = db.api_key_for_tenant(conv["tenant"]) or ""
        result = await _perform(conv, api_key, action, payload, actor)
        if not result.ok:
            return result
        outcome = _OUTCOME_OF_ACTION[action]
        detail = dict(payload, by=actor)
        if action == "payment_mode":
            detail["payment_link"] = (result.response or {}).get("payment_link")
        opted_out = action == "opt_out" or _suppressed(conv, ndr)
        status = "opted_out" if opted_out else "resolved"
        if action == "opt_out":
            db.add_optout(ndr.get("phone"), conv["awb"], conv["tenant"])
        if opted_out and action != "opt_out":
            # The shipment changed, but the customer still must never hear from us again.
            detail["customer_opted_out"] = True
        db.update_conversation(conversation_id, status=status, state=CLOSED if opted_out else DONE,
                               outcome=outcome, outcome_detail=detail, resolved_at=db.now_iso())
        _timeline(conv, "CONVERSATION_CLOSED", {"status": status, "outcome": outcome}, actor=actor)
        return result


# ---------------------------------------------------------------------------
# Conversation lifecycle helpers
# ---------------------------------------------------------------------------

def _greeting(ndr: dict, brand: BrandConfig, lang: str) -> tuple[str, dict[str, Any]]:
    """Opening template and its arguments, by NDR reason (ARCHITECTURE §4.1)."""
    name = ((ndr.get("customer") or {}).get("name") or "").strip()
    base = {"name": name, "brand": brand.display_name}
    reason = ndr.get("reason_code")
    if reason == "ADDRESS_ISSUE":
        return "greet_address_issue", base
    if reason == "CUSTOMER_REFUSED":
        return "greet_refused", base
    if reason == "COD_NOT_READY":
        return "greet_cod_not_ready", {**base, "amount": ndr.get("cod_amount"),
                                       "options": _date_options(lang)}
    if reason == "FUTURE_DELIVERY_REQUESTED":
        return "greet_future_delivery", {**base, "options": _date_options(lang)}
    return "greet_not_reachable", {**base, "options": _date_options(lang)}


def _supersede_active(awb: str, tenant: str) -> None:
    """Close older active conversations for a shipment before a fresh eval conversation starts."""
    rows = db.query("SELECT id FROM conversations WHERE awb=? AND tenant=? AND status IN ('active','needs_ops')",
                    (awb, tenant))
    for row in rows:
        conv = db.update_conversation(row["id"], status="closed", state=CLOSED, outcome="superseded",
                                      resolved_at=db.now_iso())
        _timeline(conv, "CONVERSATION_CLOSED", {"reason": "superseded"}, actor="system")


def _awaiting_customer(conv: dict) -> bool:
    bot_at = db.parse_iso(conv["last_bot_msg_at"])
    customer_at = db.parse_iso(conv["last_customer_msg_at"])
    return bot_at is not None and (customer_at is None or bot_at > customer_at)


def _send_reminder(conv: dict, brand: BrandConfig, ndr: dict) -> dict | None:
    lang = _reply_language(conv["language"], brand)
    name = (ndr.get("customer_name") or "").strip()
    msg = _send_bot(conv, "reminder", lang, brand, name=name, brand=brand.display_name)
    db.update_conversation(conv["id"], reminder_count=conv["reminder_count"] + 1, reminder_sent_at=db.now_iso())
    _timeline(conv, "REMINDER_SENT", {"reminder_no": conv["reminder_count"] + 1}, actor="system")
    return msg


async def _hand_off_no_reply(conv: dict) -> None:
    """Silent hand-off to the desk after the reminder went unanswered (no more messages: no spam)."""
    db.update_conversation(conv["id"], status="needs_ops", outcome="no_reply")
    _timeline(conv, "HANDED_TO_OPS", {"reason": "no_reply", "reminders": conv["reminder_count"]}, actor="system")
    if settings.voice_enabled:
        await _place_voice_call(conv["id"])


async def _place_voice_call(conversation_id: str) -> None:
    """Optional voice follow-up after the hand-off (app.voice is a bonus module and may be absent).

    `place_call` records VOICE_CALL_PLACED itself and reports Twilio problems in
    its result; anything else it raises is logged so the scheduler tick goes on.
    """
    try:
        from app.voice import place_call
    except ImportError:
        log.info("voice enabled but app.voice is not installed; skipping call")
        return
    try:
        result = await place_call(conversation_id)
    except Exception:  # noqa: BLE001 - a failed call must not break the scheduler tick
        log.exception("voice call failed conversation=%s", conversation_id)
        return
    if not result.get("placed"):
        log.info("voice call not placed conversation=%s reason=%s", conversation_id, result.get("reason"))


def _announce(conv: dict, key: str) -> None:
    """Tell the customer a person joined/left, unless they opted out."""
    ndr = _ndr_of(conv)
    if _suppressed(conv, ndr):
        return
    brand = get_brand_config(conv["brand"])
    _send_bot(conv, key, _reply_language(conv["language"], brand), brand)


# ---------------------------------------------------------------------------
# The state machine
# ---------------------------------------------------------------------------

async def _respond(turn: _Turn) -> None:
    conv, slots = turn.conv, turn.slots
    ctx = ParseContext(reason_code=turn.reason_code, state=conv["state"], pending_intent=slots.get("intent"),
                       expecting=slots.get("expecting"), language_hint=turn.lang)
    parsed = await _understand(turn.text, ctx, conv["id"])
    turn.event("INTENT_DETECTED", {"intent": parsed.intent, "source": parsed.source,
                                   "confidence": round(float(parsed.confidence), 2),
                                   "language": parsed.language, "fields": _field_names(parsed)})
    intent = parsed.intent
    if intent != "unknown":
        slots["unknown_count"] = 0

    if conv["status"] == "needs_ops" and conv["outcome"] == "no_reply":
        turn.changes.update(status="active", outcome=None)  # the customer is back: the bot carries on

    if intent == "opt_out":
        await _opt_out(turn)
        return
    if conv["status"] == "closed" and conv["outcome"] == "superseded":
        return  # a newer conversation owns this shipment: this one never speaks or writes again
    if conv["status"] == "closed":
        if not _is_actionable(parsed):
            return  # closed politely; don't argue, don't reply
        turn.changes.update(status="active", outcome=None, outcome_detail=None, resolved_at=None)
        turn.set_state(COLLECTING)
        turn.event("CONVERSATION_REOPENED", {"intent": intent})
    if intent == "abuse":
        _close(turn, "closed", "closed_abuse")
        turn.say("abuse_close", ops_contact=turn.ops_contact)
        return
    if intent == "discount_request":
        turn.bump("discount_requests")
        turn.say("no_promise")
        if not _field_names(parsed):
            return
        # "10% off, and deliver day after tomorrow afternoon": refuse the discount, then work on the
        # request itself (a read-back; nothing is written before an explicit yes).
        parsed = replace(parsed, intent="want_delivery")
        intent = parsed.intent
    if intent == "human_request":
        _hand_to_human(turn, "customer_request")
        return
    if intent == "off_topic":
        turn.bump("redirects")
        turn.say("redirect")
        return
    if intent == "already_paid":
        _payment_claim(turn)
        return
    if intent == "greeting" and not (turn.status == "resolved" and conv["state"] == DONE):
        # "hi" / "who is this?": say who we are, then repeat what we were waiting for. After a resolution
        # there is nothing to ask for, so a greeting is handled like any other message (`_after_done`).
        turn.say("who_we_are", brand=turn.brand.display_name)
        if slots.get("intent") and conv["state"] in (COLLECTING, CONFIRMING):
            await _advance(turn, slots["intent"], parsed)
        return

    if turn.status == "resolved" and conv["state"] == DONE:
        if not _carries_change(turn, parsed):
            _after_done(turn, parsed)
            return
        for flag in ("wrapped_up", "hinted_after_done"):
            slots.pop(flag, None)  # a real change: the next resolution gets its own wrap-up
        slots["intent"] = None  # a new request after the earlier one was written

    pending = slots.get("intent")
    if pending == "address_update" and conv["state"] in (COLLECTING, CONFIRMING):
        if (parsed.keep_address and not _address_given(parsed)
                and parsed.intent in ("want_delivery", "reattempt") and not parsed.affirmed):
            # "Naya address nahi chahiye": drop the address change (nothing was written) and book a day instead.
            pending_day = _pending_day(turn, parsed)
            _drop_address(turn)
            await _collect(turn, "reattempt", pending_day)
            return
        if _day_only(parsed) and "reattempt" in turn.brand.allowed_actions:
            # A delivery day while the address is being collected or read back: the address comes first, the
            # day is kept and read back on its own right after the address is written.
            if conv["state"] == CONFIRMING and parsed.affirmed:
                _note_pending_reattempt(turn, parsed, quiet=True)  # "Haan, aur kal shaam bhej dena"
                await _execute(turn)
            else:
                await _advance_address(turn, parsed)
            return
    if conv["state"] == CONFIRMING and pending and not _has_new_fields(turn, parsed):
        # A plain yes, or a yes that restates exactly what was read back ("Yes, tomorrow evening is perfect").
        if intent == "affirm" or (parsed.affirmed and _PENDING_OF_INTENT.get(intent) == pending):
            await _execute(turn)
            return
        # "Change the address" / "wrong address" at the address read-back is not a yes: ask what to change,
        # keeping what was collected ("address change kar do" is a yes; the parser reads "kar do" as one).
        if intent == "deny" or (pending == "address_update" and _address_request_only(parsed)):
            turn.say("ask_what_change")
            turn.set_state(COLLECTING)
            return

    target = _target_intent(turn, parsed)
    if target is not None:
        await _collect(turn, target, parsed)
    else:
        await _without_target(turn, parsed)


# Words that only acknowledge ("thanks", "ok bye", "shukriya ji"). The parser reads "ok" and "yes" as
# affirm and "no" as deny; thanks-words and sign-offs carry no intent of their own.
_ACK_WORDS = frozenset({
    "thanks", "thank", "thankyou", "thanku", "you", "u", "thx", "ty", "tq", "so", "much", "very", "a", "lot",
    "ok", "okay", "okk", "k", "fine", "great", "cool", "nice", "super", "perfect", "awesome", "good", "noted",
    "got", "it", "alright", "bye", "goodbye", "hmm", "sir", "madam", "mam", "ji", "bhai", "shukriya",
    "dhanyavad", "dhanyawad", "dhanyavaad", "theek", "thik", "hai", "accha", "acha", "kuch", "nahi", "nandri",
    "seri", "sari", "धन्यवाद", "शुक्रिया", "ठीक", "है", "जी", "अच्छा", "நன்றி", "சரி",
})
_ACK_SPLIT = re.compile(r"[\s,.!।;:]+")


def _is_acknowledgement(text: str, parsed: Parsed) -> bool:
    """A reply that asks for nothing: yes/no, a restatement of the booking, thanks, or emoji only."""
    if parsed.intent in ("affirm", "deny") or parsed.intent in _BUSINESS_INTENTS:
        return True  # a business intent here restates what was written (a change never reaches this)
    if "?" in text:
        return False  # "?" or "will he call first?" is a question, not a thank-you
    words = [w for w in _ACK_SPLIT.split(text.lower()) if w]
    # Emoji-only tokens ("🙏") have no letters or digits; anything with a digit may be a pincode or time.
    return all(w in _ACK_WORDS or not any(c.isalnum() for c in w) for w in words)


def _after_done(turn: _Turn, parsed: Parsed) -> None:
    """A message after the resolution that asks for nothing new.

    The chat can't be locked (on WhatsApp the customer can always type), so the
    bot stops answering instead of repeating itself: one wrap-up line, then
    silence for acknowledgements. An unclear message after that gets one hint
    on how to change the booking or reach the team, so a real question is never
    ignored, and never a reply loop. A real change or "talk to a person" is
    handled before this point.
    """
    slots = turn.slots
    if not slots.get("wrapped_up"):
        slots["wrapped_up"] = True
        if turn.outcome == "rto":
            turn.say("all_set_rto", ops_contact=turn.ops_contact)
        else:
            turn.say("all_set", summary=turn.summary())
        turn.event("WRAP_UP_SENT", {"intent": parsed.intent})
        return
    if _is_acknowledgement(turn.text, parsed) or slots.get("hinted_after_done"):
        turn.event("REPLY_SKIPPED", {"reason": "after_resolution", "intent": parsed.intent})
        return
    slots["hinted_after_done"] = True
    if turn.outcome == "rto":
        turn.say("already_rto", ops_contact=turn.ops_contact)
    else:
        turn.say("after_done_hint", summary=turn.summary())


def _is_actionable(parsed: Parsed) -> bool:
    """Whether a message to a politely-closed conversation deserves a reply."""
    return parsed.intent in _BUSINESS_INTENTS or parsed.intent == "human_request" or bool(_field_names(parsed))


def _close(turn: _Turn, status: str, outcome: str) -> None:
    turn.changes.update(status=status, outcome=outcome, resolved_at=db.now_iso())
    turn.set_state(CLOSED)
    turn.event("CONVERSATION_CLOSED", {"status": status, "reason": outcome})


def _hand_to_human(turn: _Turn, reason: str) -> None:
    turn.say("human_handoff", ops_contact=turn.ops_contact)
    turn.changes.update(status="needs_ops", mode="human")
    turn.event("HANDED_TO_OPS", {"reason": reason})


def _is_opt_out(text: str, turn: _Turn) -> bool:
    """Rules-only STOP detection (used while a person owns the chat; no LLM involved)."""
    ctx = ParseContext(reason_code=turn.reason_code, state=turn.conv["state"],
                       pending_intent=(turn.conv["slots"] or {}).get("intent"),
                       expecting=(turn.conv["slots"] or {}).get("expecting"), language_hint=turn.lang)
    return parse(text, ctx).intent == "opt_out"


async def _retry_opt_out(conv: dict) -> bool:
    """Re-send an opt-out the TMS never confirmed (same key). Returns True if it is now written."""
    api_key = db.api_key_for_tenant(conv["tenant"]) or ""
    if not api_key:
        return False
    try:
        with deadline_scope(settings.tms_turn_budget_seconds):
            result = await writeback.retry_unknown(conversation_id=conv["id"], awb=conv["awb"], api_key=api_key,
                                                   action="opt_out")
    except Exception:  # noqa: BLE001 - a retry must never break the caller
        log.exception("opt-out retry raised conversation=%s", conv["id"])
        return False
    if result is not None and result.ok:
        detail = dict(conv.get("outcome_detail") or {}, tms_written=True)
        db.update_conversation(conv["id"], outcome_detail=detail)
        return True
    return False


async def _retry_unconfirmed_writes() -> int:
    """Background retries: opt-outs the TMS never confirmed, and confirmed outcomes left unknown.

    A pending outcome is retried through `_execute` (same payload, same key), so
    it either lands and the customer gets the usual confirmation, or stays queued
    for ops. Returns the number of conversations retried.
    """
    retried = 0
    rows = db.query("SELECT DISTINCT conversation_id AS id FROM writebacks WHERE action='opt_out' "
                    "AND status IN ('unknown','failed','pending') AND attempts BETWEEN 1 AND 9 "
                    "AND conversation_id IS NOT NULL")
    for row in rows:
        conv = db.get_conversation(row["id"])
        if conv is not None:
            retried += 1
            async with _lock(conv["id"]):
                await _retry_opt_out(conv)
    pending = db.query("SELECT id FROM conversations WHERE status='needs_ops' AND mode='bot' AND state=? "
                       "AND json_extract(slots_json, '$.write_pending') = 1", (CONFIRMING,))
    for row in pending:
        async with _lock(row["id"]):
            conv = db.get_conversation(row["id"])
            if (conv is None or conv["status"] != "needs_ops" or conv["mode"] != "bot"
                    or not (conv["slots"] or {}).get("write_pending") or not (conv["slots"] or {}).get("intent")):
                continue
            ndr = _ndr_of(conv)
            if _suppressed(conv, ndr):
                continue
            brand = get_brand_config(conv["brand"])
            turn = _Turn(conv, "", _reply_language(conv["language"], brand), brand, ndr)
            if turn.bump("write_retries") > MAX_PENDING_WRITE_RETRIES:
                turn.slots["write_pending"] = False
                turn.event("HANDED_TO_OPS", {"reason": "write_unconfirmed", "intent": turn.slots.get("intent")})
                turn.flush()
                continue
            retried += 1
            with deadline_scope(settings.tms_turn_budget_seconds):
                await _execute(turn, background=True)
            turn.flush()
    return retried


async def _opt_out(turn: _Turn) -> None:
    """STOP: write the opt-out, confirm exactly once, then silence forever.

    The confirmation is sent even if the TMS write failed: the local
    suppression list already guarantees silence, and the failed write sits in
    the ledger and timeline for ops.
    """
    result = await _perform(turn.conv, turn.api_key, "opt_out", {}, "bot")
    if not result.ok:
        # The scheduler and any later message retry it with the same key until the TMS has it.
        log.warning("opt-out write-back did not land conversation=%s code=%s", turn.conv["id"], result.error_code)
    turn.say("opt_out_ack")
    db.add_optout(turn.ndr.get("phone"), turn.conv["awb"], turn.conv["tenant"])
    _close(turn, "opted_out", "opt_out")
    turn.changes["outcome_detail"] = {"tms_written": result.ok}


def _target_intent(turn: _Turn, parsed: Parsed) -> str | None:
    """The business intent this message works on, if any (fields imply the intent)."""
    pending = turn.slots.get("intent")
    has_date = parsed.day_offset is not None or parsed.weekday is not None or parsed.slot is not None
    has_address = any(getattr(parsed, f) for f in _ADDRESS_FIELDS)
    if parsed.keep_address and not has_address and parsed.intent in ("want_delivery", "reattempt"):
        # "I don't want to change the address": carry on with what is pending, else a new delivery day.
        return pending if pending in ("reattempt", "prepaid", "rto") else "reattempt"
    if parsed.intent in _PENDING_OF_INTENT:
        return _PENDING_OF_INTENT[parsed.intent]
    if parsed.intent == "want_delivery":
        if has_date:
            return "reattempt"
        if has_address:
            return "address_update"
        if pending in ("reattempt", "address_update"):
            return pending
        return "address_update" if turn.reason_code == "ADDRESS_ISSUE" else "reattempt"
    if has_address and (pending == "address_update" or not has_date):
        return "address_update"
    if has_date:
        return "reattempt"
    return None


def _has_new_fields(turn: _Turn, parsed: Parsed) -> bool:
    """True if the message carries a value that differs from what was collected (a correction)."""
    s = turn.slots
    if parsed.slot is not None and parsed.slot != s.get("slot"):
        return True
    new_date = _parsed_date(parsed)
    if new_date is not None and new_date.isoformat() != s.get("date"):
        return True
    if parsed.pincode is not None and _clean_pincode(parsed.pincode) != s.get("pincode"):
        return True
    return any(getattr(parsed, f) is not None and getattr(parsed, f).strip() != (s.get(f) or "")
               for f in ("line1", "landmark"))


def _carries_change(turn: _Turn, parsed: Parsed) -> bool:
    """After a resolution: does this message ask for something different from what was written?"""
    target = _target_intent(turn, parsed)
    if target is None:
        return False
    if target != turn.outcome:
        return True
    detail = turn.outcome_detail
    if target == "reattempt":
        new_date = _parsed_date(parsed)
        return ((parsed.slot is not None and parsed.slot != detail.get("slot"))
                or (new_date is not None and new_date.isoformat() != detail.get("date")))
    if target == "address_update":
        if _address_request_only(parsed):
            return True  # "I want to change the address" again: collect a new one
        return any(getattr(parsed, f) is not None and getattr(parsed, f).strip() != (detail.get(f) or "")
                   for f in _ADDRESS_FIELDS)
    return False


def _address_request_only(parsed: Parsed) -> bool:
    """An address change asked for without any address yet ("address change krdo", "I moved")."""
    return parsed.intent == "address_update" and not any(getattr(parsed, f) for f in _ADDRESS_FIELDS)


def _address_given(parsed: Parsed) -> bool:
    return any(getattr(parsed, f) for f in _ADDRESS_FIELDS)


def _day_only(parsed: Parsed) -> bool:
    """A delivery day and/or slot with no address in it ("kal shaam", "Monday evening")."""
    has_day = parsed.day_offset is not None or parsed.weekday is not None or parsed.slot is not None
    return has_day and not _address_given(parsed) and parsed.intent in ("reattempt", "want_delivery")


def _note_pending_reattempt(turn: _Turn, parsed: Parsed, *, quiet: bool = False) -> None:
    """Keep a delivery day given with (or during) an address change, to read it back after the address write.

    Stored as ``slots.pending_reattempt`` = ``{"date": ISO, "slot": ...}`` (the day as asked, even a
    Sunday: it is checked when it is read back). The customer is told once that the time was noted.
    """
    if "reattempt" not in turn.brand.allowed_actions:
        return
    asked = _parsed_date(parsed)
    if asked is None and parsed.slot is None:
        return
    before = dict(turn.slots.get("pending_reattempt") or {})
    after = dict(before)
    if asked is not None:
        after["date"] = asked.isoformat()
    if parsed.slot is not None:
        after["slot"] = parsed.slot
    if after == before:
        return
    turn.slots["pending_reattempt"] = after
    turn.event("REATTEMPT_NOTED", dict(after))
    if not quiet:
        _say_reattempt_noted(turn)


def _say_reattempt_noted(turn: _Turn) -> None:
    """Tell the customer the day they gave with the address was kept, checking it right away.

    A Sunday is swapped for the nearest bookable day now (and said so), so the read-back after the
    address write simply confirms that day. A day outside the window is not claimed as noted: the
    customer is told they'll be asked for a day once the address is saved.
    """
    pend = turn.slots.get("pending_reattempt") or {}
    lang = turn.lang
    slot = _slot_text(pend["slot"], lang) if pend.get("slot") else ""
    asked = date.fromisoformat(pend["date"]) if pend.get("date") else None
    problem = dates.check(asked) if asked is not None else None
    if problem is None:
        turn.say("reattempt_noted", date=dates.format_date(asked, lang) if asked else "", slot=slot)
        return
    proposal = _nearest_bookable(asked) if problem == "sunday" else None
    if proposal is not None:
        pend["date"], pend["asked"] = proposal.isoformat(), asked.isoformat()
        turn.say("reattempt_noted_sunday", asked=dates.format_date(asked, lang).split(", ", 1)[-1],
                 date=dates.format_date(proposal, lang), slot=slot)
        return
    turn.say("reattempt_noted_unavailable", options=turn.options())


def _pending_day(turn: _Turn, parsed: Parsed) -> Parsed:
    """`parsed` with the noted delivery day filled in where the message itself names none."""
    pend = turn.slots.get("pending_reattempt") or {}
    offset, weekday = parsed.day_offset, parsed.weekday
    if offset is None and weekday is None and pend.get("date"):
        offset = (date.fromisoformat(pend["date"]) - dates.ist_today()).days
    return replace(parsed, day_offset=offset, weekday=weekday if offset == parsed.day_offset else None,
                   slot=parsed.slot or pend.get("slot"))


def _drop_address(turn: _Turn) -> None:
    """Forget an address change that was never written (the customer keeps the address on file)."""
    for field in (*_ADDRESS_FIELDS, "city", "city_named", "write_pending", "write_retries", "pending_reattempt"):
        turn.slots.pop(field, None)
    turn.slots["intent"] = None
    turn.event("ADDRESS_CHANGE_DROPPED", {})


async def _without_target(turn: _Turn, parsed: Parsed) -> None:
    """A message with no business intent and no fields: affirm, deny, or not understood."""
    pending = turn.slots.get("intent")
    awaiting_landmark = pending == "address_update" and turn.slots.get("expecting") == "landmark"
    if (parsed.intent in ("unknown", "deny") and not pending and turn.reason_code == "COD_NOT_READY"
            and _CASH_RE.search(turn.text)):
        _offer_prepaid(turn)
        return
    if parsed.intent == "affirm":
        if pending:
            await _advance(turn, pending, parsed)
        else:
            await _collect(turn, "address_update" if turn.reason_code == "ADDRESS_ISSUE" else "reattempt", parsed)
        return
    if parsed.intent == "deny" and not awaiting_landmark:
        if not pending and turn.reason_code == "CUSTOMER_REFUSED":
            await _collect(turn, "rto", parsed)
        else:
            turn.say("keep_or_return")
            turn.set_state(COLLECTING)
        return
    if awaiting_landmark:
        # "There is no landmark" / "pata nahi": the courier needs one, so explain and ask again.
        if turn.bump("landmark_refusals") >= MAX_UNKNOWN:
            _hand_to_human(turn, "no_landmark")
        else:
            turn.say("landmark_required")
        return
    if turn.bump("unknown_count") >= MAX_UNKNOWN:
        _hand_to_human(turn, "not_understood")
        return
    turn.say("didnt_understand")
    if pending:
        await _advance(turn, pending, parsed)


def _payment_claim(turn: _Turn) -> None:
    """"I already paid": we can't see that payment, so the desk checks it.

    Nothing is written: switching to prepaid would send a second payment link. The bot keeps
    answering (a new delivery day can still be booked), and the conversation joins the ops queue.
    """
    turn.say("already_paid", amount=turn.ndr.get("cod_amount"), ops_contact=turn.ops_contact)
    if turn.slots.get("intent") == "prepaid":
        turn.slots["intent"] = None
        turn.set_state(COLLECTING)
    if turn.status == "active":
        turn.changes["status"] = "needs_ops"
        turn.event("HANDED_TO_OPS", {"reason": "payment_claim"})


def _offer_prepaid(turn: _Turn) -> None:
    """Cash was not ready: offer to switch to online payment (a yes/no read-back)."""
    if "prepaid" not in turn.brand.allowed_actions:
        turn.slots["intent"] = "reattempt"
        turn.say("ask_date_and_slot", options=turn.options())
        turn.set_state(COLLECTING, "date")
        return
    turn.slots["intent"] = "prepaid"
    amount = turn.ndr.get("cod_amount")
    turn.say("offer_prepaid", amount=amount)
    turn.set_state(CONFIRMING, "confirmation")
    turn.event("CONFIRMATION_REQUESTED", {"intent": "prepaid", "amount": amount})


async def _collect(turn: _Turn, target: str, parsed: Parsed) -> None:
    """Make `target` the pending intent (if the brand allows it) and move it forward."""
    if target not in turn.brand.allowed_actions:
        if turn.slots.get("intent") == target:
            turn.slots["intent"] = None
        turn.say("action_not_allowed")
        turn.set_state(COLLECTING)
        if target != "reattempt" and "reattempt" in turn.brand.allowed_actions:
            turn.slots["intent"] = "reattempt"  # the alternative we can always offer: a new day, cash as before
            _advance_reattempt(turn, parsed)
        return
    if turn.outcome == "rto" and turn.status == "resolved" and target != "rto":
        turn.say("already_rto", ops_contact=turn.ops_contact)  # never book anything after a return
        return
    if (target == "address_update" and _address_request_only(parsed)
            and all(turn.slots.get(f) for f in _ADDRESS_FIELDS)):
        # A complete address is on hand (written, or kept after "what would you like to change?") and the
        # customer asks to change it: start from an empty address (nothing is written before the new yes).
        for field in (*_ADDRESS_FIELDS, "city", "city_named"):
            turn.slots.pop(field, None)
        turn.slots.pop("write_pending", None)
        turn.slots.pop("write_retries", None)
    if (target == "address_update" and turn.slots.get("intent") == "reattempt"
            and "reattempt" in turn.brand.allowed_actions and (turn.slots.get("date") or turn.slots.get("slot"))
            and not turn.slots.get("pending_reattempt")):
        # A day was being booked (not yet confirmed) when the address change came up: the address goes first,
        # and the day is read back again after the address is written (never booked without its own yes).
        # The customer has just seen that day read back, so it is kept without another message.
        turn.slots["pending_reattempt"] = {k: turn.slots[k] for k in ("date", "slot") if turn.slots.get(k)}
        turn.event("REATTEMPT_NOTED", dict(turn.slots["pending_reattempt"]))
    turn.slots["intent"] = target
    await _advance(turn, target, parsed)


async def _advance(turn: _Turn, target: str, parsed: Parsed) -> None:
    if target == "reattempt":
        _advance_reattempt(turn, parsed)
    elif target == "address_update":
        await _advance_address(turn, parsed)
    elif target == "prepaid":
        _request_confirmation(turn, "confirm_prepaid", {"amount": turn.ndr.get("cod_amount")})
    else:
        if _NOT_ORDERED_RE.search(turn.text):
            turn.slots["rto_reason"] = "not_ordered"
        turn.slots.setdefault("rto_reason", "customer_refused")
        _request_confirmation(turn, "confirm_rto", {}, {"reason": turn.slots["rto_reason"]})


def _request_confirmation(turn: _Turn, key: str, kw: dict[str, Any], detail: dict | None = None) -> None:
    # A new read-back replaces any unconfirmed earlier write: background retries only ever re-send
    # what the customer said yes to, never values they have changed since.
    turn.slots.pop("write_pending", None)
    turn.slots.pop("write_retries", None)
    turn.say(key, **kw)
    turn.set_state(CONFIRMING, "confirmation")
    turn.event("CONFIRMATION_REQUESTED", {"intent": turn.slots.get("intent"), **(detail or kw)})


def _nearest_bookable(asked: date) -> date | None:
    """The bookable day closest to a requested Sunday: the next one, else the last day of the window."""
    window = dates.reattempt_window()
    return dates.next_valid(asked) or (window[-1] if window and window[-1] < asked else None)


def _advance_reattempt(turn: _Turn, parsed: Parsed) -> None:
    """Merge date/slot, enforce the window (today..+3, no Sundays), ask for what is missing or confirm."""
    s, lang = turn.slots, turn.lang
    if parsed.slot is not None:
        s["slot"] = parsed.slot
    asked = _parsed_date(parsed)
    if asked is not None:
        problem = dates.check(asked)
        proposal = _nearest_bookable(asked) if problem == "sunday" else None
        if problem is None:
            s["date"] = asked.isoformat()
        elif proposal is not None:
            s["date"] = proposal.isoformat()  # proposed, and read back for a yes/no below
            turn.say("date_sunday", date=dates.format_date(asked, lang), proposal=dates.format_date(proposal, lang))
        else:
            s["date"] = None
            turn.say("date_out_of_window", options=turn.options())
            turn.set_state(COLLECTING, "date")
            return
    if s.get("date") and dates.check(date.fromisoformat(s["date"])) is not None:
        s["date"] = None  # collected earlier, no longer bookable
    day, slot = s.get("date"), s.get("slot")
    if not day and not slot:
        turn.say("ask_date_and_slot", options=turn.options())
        turn.set_state(COLLECTING, "date")
    elif not slot:
        turn.say("ask_slot", date=dates.format_date(date.fromisoformat(day), lang))
        turn.set_state(COLLECTING, "slot")
    elif not day:
        turn.say("ask_date", slot=_slot_text(slot, lang), options=turn.options())
        turn.set_state(COLLECTING, "date")
    else:
        _request_confirmation(turn, "confirm_reattempt",
                              {"date": dates.format_date(date.fromisoformat(day), lang),
                               "slot": _slot_text(slot, lang)},
                              {"date": day, "slot": slot})


async def _advance_address(turn: _Turn, parsed: Parsed) -> None:
    """Merge line1/landmark/pincode/city, validate the pincode, ask for what is missing or confirm.

    A delivery day in the same message is kept for after the address (`_note_pending_reattempt`).
    """
    s = turn.slots
    _note_pending_reattempt(turn, parsed)
    # Once a whole address was collected (and read back), a new line corrects it; before that, a line is
    # one more piece of the address ("7th cross rd hoodi", then "house no 42").
    correcting = turn.conv["state"] == CONFIRMING or (all(s.get(f) for f in _ADDRESS_FIELDS)
                                                       and has_house_number(s.get("line1")))
    if parsed.line1 is not None and parsed.line1.strip():
        s["line1"] = _merge_line1(s.get("line1"), parsed.line1.strip(), correcting=correcting)
    if parsed.landmark is not None and parsed.landmark.strip():
        s["landmark"] = parsed.landmark.strip()
    if parsed.city is None and has_house_number(parsed.line1) and not is_unit_only(parsed.line1):
        # a fresh full address line without a city: back to the NDR's city (or the new pincode's)
        s.pop("city", None)
        s.pop("city_named", None)
    if parsed.city:
        # The NDR's city is used unless the customer names another one, which is then read back.
        s["city_named"] = True
        city = canonical_city(parsed.city)
        if city and city != canonical_city((turn.ndr.get("address") or {}).get("city")):
            s["city"] = city
        else:
            s.pop("city", None)
    if parsed.pincode is not None:
        pin = _clean_pincode(parsed.pincode)
        if pin != s.get("pincode") and not await _pincode_ok(turn, pin):
            s["pincode"] = None
            turn.set_state(COLLECTING, "pincode")
            return
        s["pincode"] = pin
    missing = [f for f in _ADDRESS_FIELDS if not s.get(f)]
    if len(missing) == len(_ADDRESS_FIELDS):
        turn.say("ask_address")
        turn.set_state(COLLECTING, "address")
    elif s.get("line1") and not has_house_number(s["line1"]):
        # "7th cross rd hoodi" alone: the courier needs the house/flat number (asked with whatever else is missing).
        others = "".join(f"_{f}" for f in ("landmark", "pincode") if f in missing)
        turn.say(f"ask_house_number{others}", line1=s["line1"])
        turn.set_state(COLLECTING, "line1")
    elif missing:
        turn.say(f"ask_{missing[0]}")
        turn.set_state(COLLECTING, missing[0])
    else:
        if not s.get("city_named"):
            # No city given: if the new pincode belongs to another city than the NDR's (a Bengaluru pincode
            # on a Mumbai NDR), write that city and show it in the read-back so the customer can check it.
            pin_city = city_for_pincode(s["pincode"])
            if pin_city and pin_city != canonical_city((turn.ndr.get("address") or {}).get("city")):
                s["city"] = pin_city
            else:
                s.pop("city", None)
        _request_confirmation(turn, "confirm_address",
                              {"line1": s["line1"], "landmark": s["landmark"], "pincode": s["pincode"],
                               "city": s.get("city") or ""},
                              {"pincode": s["pincode"], **({"city": s["city"]} if s.get("city") else {})})


def _join_pieces(*pieces: str) -> str:
    """Join address pieces in order, dropping a comma part that another part already contains.

    "house no 42, 7th cross rd" + "7th cross rd hoodi" -> "house no 42, 7th cross rd hoodi".
    """
    parts = [p.strip() for piece in pieces for p in piece.split(",") if p.strip()]
    kept: list[str] = []
    for part in parts:
        low = part.lower()
        inside = re.compile(rf"(?<!\w){re.escape(low)}(?!\w)")
        if any(low == other.lower() for other in kept):
            continue
        if any(low != other.lower() and inside.search(other.lower()) for other in parts):
            continue
        kept.append(part)
    return ", ".join(kept)


def _merge_line1(old: str | None, new: str, *, correcting: bool = False) -> str:
    """Combine the address line collected so far with a new one, without losing a piece.

    While collecting, the pieces add up, house number first ("7th cross rd hoodi" then "house no 42" ->
    "house no 42, 7th cross rd hoodi"; "Flat 12, Rose Apartments" then "Baner Road" -> appended). A new
    line with its own house number and street replaces one that already had a number (a fresh address).
    When correcting a complete address (at or after the read-back): a full line replaces it ("no, it is
    Flat 9, Lake View Apartments"), a bare number replaces just the number ("house no 43"), and a street
    without a number keeps the house number ("no, 8th cross" -> "house no 42, 8th cross").
    """
    if not old:
        return new
    if old.lower() in new.lower():
        return new
    if new.lower() in old.lower():
        return old
    old_unit = house_number_span(old)
    if is_unit_only(new):
        if old_unit is None:
            return _join_pieces(new, old)
        return _join_pieces(old[:old_unit[0]] + new + old[old_unit[1]:])
    if has_house_number(new):
        return new if (old_unit is not None or correcting) else _join_pieces(new, old)
    if correcting and old_unit is not None:
        return _join_pieces(old[old_unit[0]:old_unit[1]], new)
    return _join_pieces(old, new)


async def _pincode_ok(turn: _Turn, pin: str) -> bool:
    """6 digits, and valid + serviceable per the TMS. Tells the customer why not and remembers the reject.

    If the TMS cannot be reached the pincode is accepted provisionally: the
    address write is validated by the TMS again and a rejection re-asks.
    """
    verdict: str | None = None
    if not _PINCODE_RE.fullmatch(pin):
        verdict = "pincode_invalid"
        turn.event("PINCODE_CHECKED", {"pincode": pin, "valid": False, "checked_by": "format"})
    else:
        try:
            info = await get_client(turn.api_key).check_pincode(pin)
        except TMSError as exc:
            log.warning("pincode check unavailable conversation=%s code=%s", turn.conv["id"], exc.code)
            turn.event("PINCODE_CHECKED", {"pincode": pin, "error": exc.code})
            return True
        valid, serviceable = bool(info.get("valid")), bool(info.get("serviceable"))
        turn.event("PINCODE_CHECKED", {"pincode": pin, "valid": valid, "serviceable": serviceable})
        if not valid:
            verdict = "pincode_invalid"
        elif not serviceable:
            verdict = "pincode_unserviceable"
    if verdict is None:
        return True
    turn.slots.setdefault("rejected_pincodes", []).append(pin)
    turn.say(verdict, pincode=pin)
    return False


def _write_request(turn: _Turn, intent: str) -> dict:
    s = turn.slots
    if intent == "reattempt":
        return {"date": s["date"], "slot": s["slot"], "note": REATTEMPT_NOTE}
    if intent == "address_update":
        return {"line1": s["line1"], "landmark": s["landmark"],
                "city": s.get("city") or (turn.ndr.get("address") or {}).get("city", ""), "pincode": s["pincode"]}
    if intent == "prepaid":
        return {"mode": "prepaid"}
    return {"reason": s.get("rto_reason") or "customer_refused"}


async def _execute(turn: _Turn, *, background: bool = False) -> None:
    """The customer said yes: write the pending intent back to the TMS and report the result.

    `background` is a scheduler retry of an earlier unconfirmed write: success is
    reported as usual, but another unconfirmed attempt sends nothing (no spam).
    """
    s = turn.slots
    intent = s["intent"]
    if intent == "reattempt" and dates.check(date.fromisoformat(s["date"])) is not None:
        s["date"] = None  # the confirmed day is no longer bookable (the customer answered late)
        turn.say("date_out_of_window", options=turn.options())
        turn.set_state(COLLECTING, "date")
        return
    payload = _write_request(turn, intent)
    result = await _perform(turn.conv, turn.api_key, _WRITE_ACTION[intent], payload, "bot")
    if result.ok:
        earlier = (turn.outcome, turn.outcome_detail)
        detail = dict(payload)
        if intent == "prepaid":
            detail["payment_link"] = (result.response or {}).get("payment_link")
        turn.changes.update(status="resolved", outcome=intent, outcome_detail=detail, resolved_at=db.now_iso())
        s["intent"] = None
        s.pop("write_pending", None)
        s.pop("write_retries", None)
        turn.set_state(DONE)
        turn.say(_DONE_TEMPLATE[intent], **_done_kwargs(intent, detail, turn.lang))
        turn.event("CONVERSATION_CLOSED", {"status": "resolved", "reason": intent})
        if intent == "address_update":
            _continue_reattempt(turn, *earlier)
    elif result.status == "rejected":
        s.pop("write_pending", None)
        _on_rejected(turn, result)
    elif result.retryable:
        _on_write_unconfirmed(turn, quiet=background)
    else:
        s.pop("write_pending", None)
        _on_write_failed(turn)


def _continue_reattempt(turn: _Turn, earlier_outcome: str | None, earlier_detail: dict) -> None:
    """After the address was written: read back the delivery day the customer gave with it.

    The day/slot noted in ``slots.pending_reattempt`` gets its own read-back (a Sunday is moved to the
    next bookable day and said so, a day outside the window asks for another day); nothing is written
    before the customer's own yes. Skipped when exactly that day is already booked.
    """
    s = turn.slots
    pend = s.pop("pending_reattempt", None)
    if not pend or "reattempt" not in turn.brand.allowed_actions:
        return
    if (earlier_outcome == "reattempt" and earlier_detail.get("date") == pend.get("date")
            and earlier_detail.get("slot") == pend.get("slot")):
        return
    lang = turn.lang
    asked = date.fromisoformat(pend["date"]) if pend.get("date") else None
    slot = pend.get("slot")
    s["intent"], s["date"], s["slot"] = "reattempt", None, slot
    turn.event("REATTEMPT_RESUMED", dict(pend))
    if asked is not None and slot:
        problem = dates.check(asked)
        proposal = asked if problem is None else (_nearest_bookable(asked) if problem == "sunday" else None)
        if proposal is not None:
            s["date"] = proposal.isoformat()
            kw = {"date": dates.format_date(proposal, lang), "slot": _slot_text(slot, lang)}
            if problem is None:
                _request_confirmation(turn, "confirm_reattempt_next", kw, {"date": s["date"], "slot": slot})
            else:
                _request_confirmation(turn, "confirm_reattempt_sunday", {**kw, "asked": dates.format_date(asked, lang).split(", ", 1)[-1]},
                                      {"date": s["date"], "slot": slot, "asked": pend["date"]})
            return
    offset = (asked - dates.ist_today()).days if asked is not None else None
    _advance_reattempt(turn, Parsed("reattempt", lang, day_offset=offset, slot=slot))


def _on_rejected(turn: _Turn, result: WritebackResult) -> None:
    """The TMS refused the write: re-ask for the offending field, or explain."""
    s, code = turn.slots, result.error_code
    if code in ("BAD_PINCODE", "NOT_SERVICEABLE"):
        pin = s.get("pincode") or ""
        s.setdefault("rejected_pincodes", []).append(pin)
        s["pincode"] = None
        turn.say("pincode_invalid" if code == "BAD_PINCODE" else "pincode_unserviceable", pincode=pin)
        turn.set_state(COLLECTING, "pincode")
    elif code == "MISSING_LANDMARK":
        s["landmark"] = None
        turn.say("ask_landmark")
        turn.set_state(COLLECTING, "landmark")
    elif code == "BAD_DATE":
        s["date"] = None
        turn.say("date_out_of_window", options=turn.options())
        turn.set_state(COLLECTING, "date")
    elif code == "BAD_SLOT":
        s["slot"] = None
        turn.say("ask_slot", date=dates.format_date(date.fromisoformat(s["date"]), turn.lang))
        turn.set_state(COLLECTING, "slot")
    elif code == "ALREADY_RTO":
        turn.changes.update(status="resolved", outcome="rto", outcome_detail={"reason": "already_rto"},
                            resolved_at=db.now_iso())
        s["intent"] = None
        turn.set_state(DONE)
        turn.say("already_rto", ops_contact=turn.ops_contact)
    else:
        _on_write_failed(turn)


def _on_write_unconfirmed(turn: _Turn, *, quiet: bool = False) -> None:
    """The TMS did not confirm the write in time (it may still land): say so truthfully, queue for ops.

    The state stays CONFIRMING with `write_pending`, so the scheduler (or the
    customer's next "yes") retries with the same idempotency key.
    """
    first = not turn.slots.get("write_pending")
    turn.slots["write_pending"] = True
    if not quiet:
        turn.say("writeback_pending", ops_contact=turn.ops_contact)
    turn.changes["status"] = "needs_ops"
    if first:
        turn.event("HANDED_TO_OPS", {"reason": "writeback_unconfirmed", "intent": turn.slots.get("intent")})


def _on_write_failed(turn: _Turn) -> None:
    """The write could not be confirmed: tell the customer and put the conversation in the ops queue.

    The state stays CONFIRMING, so a later "yes" retries with the same idempotency key.
    """
    turn.say("writeback_failed", ops_contact=turn.ops_contact)
    turn.changes["status"] = "needs_ops"
    turn.event("HANDED_TO_OPS", {"reason": "writeback_failed", "intent": turn.slots.get("intent")})
