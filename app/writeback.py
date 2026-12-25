"""Idempotent write-back of conversation outcomes to the TMS (M4).

`perform()` is the only way the service changes TMS state. It guarantees that a
confirmed outcome is written at most once, even when the TMS loses responses:

1. Writes for one shipment are serialised (one lock per tenant and AWB), so two
   conversations or an ops action can never race each other into the TMS.
2. Nothing is booked, re-addressed or switched to prepaid after a return
   (RTO) landed for the shipment, whatever the TMS or the ledger replay says.
3. A deterministic Idempotency-Key is derived from what the write *means*
   (tenant, AWB, action, and the fields that identify the change). A retry of
   the same change reuses the key of its last attempt, so the TMS dedupes it.
   A key the TMS may already have seen for an *older* change (slot A, then B,
   then A again; or an attempt whose outcome was never known) is never sent for
   a new change: it gets a fresh suffix (``{key}:r{n}``), because the TMS would
   replay the stale first write.
4. A re-attempt is pre-checked against the shipment (a fresh snapshot, else a
   short read): it is never booked after RTO and is not re-sent if the shipment
   already has that slot.
5. When the outcome of a write is unknown (`TMSUnavailable`), the shipment is
   read back to see whether it landed. If it cannot be confirmed the ledger row
   is left ``unknown`` and the caller is told so (never "failed" for a write the
   TMS may hold); a later retry reuses the same key.

All TMS work runs inside the caller's time budget (`tms.deadline_scope`), with
some of it kept back for the read-back. Every step is recorded in the local
timeline for the ops console.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from app import db
from app.tms import client as tms
from app.tms.client import TMSClient, TMSError, TMSNotFound, TMSUnavailable, TMSValidationError

log = logging.getLogger("app.writeback")

ACTIONS = {"reattempt", "address", "payment_mode", "rto", "opt_out"}

# Business timeline event recorded when each action lands.
BUSINESS_EVENTS = {
    "reattempt": "REATTEMPT_SCHEDULED",
    "address": "ADDRESS_UPDATED",
    "payment_mode": "PAYMENT_MODE_CHANGED",
    "rto": "RTO_CONFIRMED",
    "opt_out": "OPTED_OUT",
}

# Payload fields that identify a change. Free-text fields (the re-attempt note,
# the RTO reason) are left out, so a retry that rewords them reuses the key and
# cannot double-book.
_IDENTITY_FIELDS = {
    "reattempt": ("date", "slot"),
    "address": ("line1", "landmark", "city", "pincode"),
    "payment_mode": ("mode",),
    "rto": (),
    "opt_out": (),
}
# Changes that make no sense once the parcel is on its way back to the seller.
_BLOCKED_AFTER_RTO = frozenset({"reattempt", "address", "payment_mode"})

_PINCODE_RE = re.compile(r"\d{6}")

# Time budget split (seconds). The pre-check is optional, so it gets little time and one retry;
# the read-back after an unknown outcome keeps a reserve out of the write's share.
PRECHECK_SECONDS = 5.0
PRECHECK_RETRIES = 1
RECONCILE_RESERVE_SECONDS = 6.0
# A shipment snapshot (from the conversation start or our own last write) younger than this
# replaces the pre-check read.
SNAPSHOT_TTL_SECONDS = 120.0
_SNAPSHOT_FIELDS = ("status", "next_attempt", "address", "payment_mode", "payment_link", "opted_out")


@dataclass
class WritebackResult:
    ok: bool                       # True if the TMS now reflects the write
    status: str                    # "succeeded" | "rejected" | "failed" | "unknown"
    error_code: str | None         # TMS error.code on rejection, e.g. NOT_SERVICEABLE
    message: str | None
    response: dict | None          # TMS response body (e.g. payment_link)
    replayed: bool = False         # served from the local ledger or TMS replay, no new write

    @property
    def retryable(self) -> bool:
        """True if trying again later (same change, same key) may still succeed."""
        return self.status == "unknown"


def _clean(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _identity(action: str, payload: dict) -> dict:
    return {f: _clean(payload.get(f)) for f in _IDENTITY_FIELDS[action]}


def idempotency_key(tenant: str, awb: str, action: str, payload: dict) -> str:
    """`ndr:{tenant}:{awb}:{action}:{sha256(canonical identity payload)[:16]}`.

    Only the identifying fields of the payload are hashed (see `_IDENTITY_FIELDS`),
    normalised for whitespace and serialised canonically. `perform` may add a
    ``:r{n}`` suffix when this key was already spent on an earlier change.
    """
    if action not in ACTIONS:
        raise ValueError(f"unknown write-back action {action!r}")
    canonical = json.dumps(_identity(action, payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"ndr:{tenant}:{awb.strip()}:{action}:{digest}"


def _build_body(action: str, awb: str, tenant: str, payload: dict) -> dict:
    """The TMS request body for `action`. Raises ValueError when a required field is absent."""
    if action == "reattempt":
        body = {"date": _clean(payload.get("date")), "slot": _clean(payload.get("slot")).lower()}
        if not body["date"] or not body["slot"]:
            raise ValueError("reattempt needs date and slot")
        if payload.get("note"):
            body["note"] = _clean(payload["note"])
        return body
    if action == "address":
        body = {f: _clean(payload.get(f)) for f in ("line1", "landmark", "city", "pincode")}
        if not body["city"]:
            ndr = db.get_ndr_by_awb(awb, tenant)
            body["city"] = _clean(((ndr or {}).get("address") or {}).get("city"))
        if not body["line1"] or not body["pincode"]:
            raise ValueError("address needs line1 and pincode")
        return body
    if action == "payment_mode":
        return {"mode": _clean(payload.get("mode") or "prepaid").lower()}
    if action == "rto":
        return {"reason": _clean(payload.get("reason")) or "Customer declined the delivery"}
    return {}


def _local_rejection(action: str, body: dict) -> tuple[str, str] | None:
    """Checks the TMS would reject anyway, done locally to save a rate-limited call."""
    if action == "address":
        if not _PINCODE_RE.fullmatch(body["pincode"]):
            return "BAD_PINCODE", "pincode must be 6 digits"
        if not body["landmark"]:
            return "MISSING_LANDMARK", "a landmark is required for an address update"
    return None


def _reflects(action: str, body: dict, shipment: dict) -> bool:
    """Whether the shipment state already shows this write."""
    if action == "reattempt":
        nxt = shipment.get("next_attempt") or {}
        return nxt.get("date") == body["date"] and nxt.get("slot") == body["slot"]
    if action == "address":
        addr = shipment.get("address") or {}
        return (str(addr.get("pincode", "")).strip() == body["pincode"]
                and _clean(addr.get("line1")) == body["line1"])
    if action == "payment_mode":
        return str(shipment.get("payment_mode") or "COD").upper() != "COD"
    if action == "rto":
        return shipment.get("status") == "RTO_CONFIRMED"
    return shipment.get("opted_out") is True


def _response_matches(action: str, body: dict, response: dict) -> bool:
    """False when a write response visibly carries an older change (a stale idempotent replay).

    Only the fields the response actually contains are compared, so a minimal
    response body is never mistaken for a stale one.
    """
    if action == "reattempt" and "next_attempt" in response:
        return _reflects(action, body, response)
    if action == "address" and isinstance(response.get("address"), dict) and response["address"].get("pincode"):
        return _reflects(action, body, response)
    return True


async def _send(client: TMSClient, action: str, awb: str, body: dict, key: str) -> dict:
    if action == "reattempt":
        return await client.reattempt(awb, body["date"], body["slot"], body.get("note"), idempotency_key=key)
    if action == "address":
        return await client.update_address(awb, body["line1"], body["landmark"], body["city"], body["pincode"],
                                           idempotency_key=key)
    if action == "payment_mode":
        return await client.set_payment_mode(awb, body["mode"], idempotency_key=key)
    if action == "rto":
        return await client.rto(awb, body["reason"], idempotency_key=key)
    return await client.opt_out(awb, idempotency_key=key)


def _business_detail(action: str, body: dict, response: dict) -> dict:
    if action == "payment_mode":
        return {"mode": response.get("payment_mode") or body["mode"], "payment_link": response.get("payment_link")}
    if action == "opt_out":
        return {"opted_out": True}
    return dict(body)


# ---------------------------------------------------------------------------
# Shipment snapshots
# ---------------------------------------------------------------------------

def _snapshot_key(tenant: str, awb: str) -> str:
    return f"shipment:{tenant}:{awb.strip()}"


def remember_shipment(tenant: str, awb: str, shipment: dict) -> None:
    """Keep the latest known shipment state (no PII beyond the address) for pre-checks."""
    subset = {f: shipment.get(f) for f in _SNAPSHOT_FIELDS if f in shipment}
    if "status" not in subset:
        return
    db.kv_set(_snapshot_key(tenant, awb), db.dumps({"at": time.time(), "shipment": subset}))


def shipment_snapshot(tenant: str, awb: str, max_age: float | None = SNAPSHOT_TTL_SECONDS) -> dict | None:
    """The remembered shipment state if it is younger than `max_age` seconds (None: any age)."""
    raw = db.loads(db.kv_get(_snapshot_key(tenant, awb)), None)
    if not isinstance(raw, dict):
        return None
    if max_age is not None and time.time() - float(raw.get("at") or 0) > max_age:
        return None
    return raw.get("shipment")


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

class _Recorder:
    """Ledger and timeline bookkeeping for one key within a `perform()` call."""

    def __init__(self, *, key: str, awb: str, tenant: str, conversation_id: str | None, action: str,
                 body: dict, actor: str) -> None:
        self.key, self.awb, self.tenant, self.action, self.body = key, awb, tenant, action, body
        self.conversation_id, self.actor = conversation_id, actor

    def _ledger(self, status: str, *, attempts_inc: int = 0, last_error: str | None = None,
                response: dict | None = None) -> None:
        db.upsert_writeback(self.key, awb=self.awb, tenant=self.tenant, conversation_id=self.conversation_id,
                            action=self.action, payload=self.body, status=status, attempts_inc=attempts_inc,
                            last_error=last_error, response=response)

    def _event(self, type_: str, detail: dict) -> None:
        db.add_timeline(self.awb, type_, detail, conversation_id=self.conversation_id, actor=self.actor,
                        tenant=self.tenant)

    def requested(self) -> None:
        self._ledger("pending")
        self._event("WRITEBACK_REQUESTED", {"action": self.action, "payload": self.body,
                                            "idempotency_key": self.key})

    def succeeded(self, response: dict, *, replayed: bool, verified_by: str | None = None) -> WritebackResult:
        self._ledger("succeeded", response=response)
        detail: dict[str, Any] = {"action": self.action, "idempotency_key": self.key, "tms_replay": replayed}
        if verified_by:
            detail["verified_by"] = verified_by
        self._event("WRITEBACK_SUCCEEDED", detail)
        self._event(BUSINESS_EVENTS[self.action], _business_detail(self.action, self.body, response))
        log.info("writeback succeeded tenant=%s awb=%s action=%s replayed=%s verified_by=%s",
                 self.tenant, self.awb, self.action, replayed, verified_by)
        return WritebackResult(True, "succeeded", None, None, response, replayed)

    def rejected(self, code: str, message: str) -> WritebackResult:
        self._ledger("rejected", last_error=f"{code}: {message}")
        self._event("WRITEBACK_REJECTED", {"action": self.action, "code": code, "message": message})
        log.info("writeback rejected tenant=%s awb=%s action=%s code=%s", self.tenant, self.awb, self.action, code)
        return WritebackResult(False, "rejected", code, message, None)

    def failed(self, err: TMSError) -> WritebackResult:
        self._ledger("failed", last_error=f"{err.code}: {err.message}")
        self._event("WRITEBACK_FAILED", {"action": self.action, "code": err.code, "status": err.status,
                                         "message": err.message, "idempotency_key": self.key})
        log.error("writeback failed tenant=%s awb=%s action=%s code=%s", self.tenant, self.awb, self.action,
                  err.code)
        return WritebackResult(False, "failed", err.code, err.message, None)

    def unknown(self, err: TMSError) -> WritebackResult:
        """The TMS could not confirm the write either way: the key stays reserved for a retry."""
        maybe = bool(getattr(err, "maybe_committed", True))
        self._ledger("unknown", last_error=f"{err.code}: {err.message}")
        self._event("WRITEBACK_FAILED", {"action": self.action, "code": err.code, "status": err.status,
                                         "message": err.message, "idempotency_key": self.key,
                                         "outcome": "unknown", "maybe_committed": maybe})
        log.error("writeback outcome unknown tenant=%s awb=%s action=%s code=%s maybe_committed=%s",
                  self.tenant, self.awb, self.action, err.code, maybe)
        return WritebackResult(False, "unknown", err.code, err.message, None)

    def stale(self) -> None:
        """The TMS replayed an older change stored under this key: the key is spent."""
        self._ledger("failed", last_error="STALE_REPLAY: the TMS replayed an older change for this key")
        self._event("WRITEBACK_FAILED", {"action": self.action, "code": "STALE_REPLAY",
                                         "idempotency_key": self.key, "outcome": "retrying_with_new_key"})

    def attempted(self) -> None:
        self._ledger("pending", attempts_inc=1)


def _attempts(tenant: str, awb: str, action: str) -> list[dict]:
    """Ledger rows of this kind of change that were sent to the TMS at least once, latest first."""
    rows = db.query("SELECT idempotency_key, payload_json, response_json, status FROM writebacks "
                    "WHERE tenant=? AND awb=? AND action=? AND attempts > 0 "
                    "ORDER BY updated_at DESC, rowid DESC", (tenant, awb, action))
    return [{"idempotency_key": r["idempotency_key"], "payload": db.loads(r["payload_json"], {}),
             "response": db.loads(r["response_json"], None), "status": r["status"]} for r in rows]


def _rto_landed(tenant: str, awb: str) -> bool:
    return db.query_one("SELECT 1 AS x FROM writebacks WHERE tenant=? AND awb=? AND action='rto' "
                        "AND status='succeeded' LIMIT 1", (tenant, awb)) is not None


def _fresh_key(base: str, used: set[str]) -> str:
    """`base`, or `base:r{n}` with the smallest n the TMS has never seen."""
    if base not in used:
        return base
    n = 1
    while f"{base}:r{n}" in used:
        n += 1
    return f"{base}:r{n}"


# ---------------------------------------------------------------------------
# TMS steps
# ---------------------------------------------------------------------------

def _strip_replay(response: dict) -> tuple[dict, bool]:
    body = dict(response)
    return body, bool(body.pop("_replayed", False))


def _scope(seconds: float | None):
    return tms.deadline_scope(seconds) if seconds is not None else nullcontext()


def _write_budget() -> float | None:
    """The write's share of the remaining turn budget: everything except the read-back reserve."""
    left = tms.remaining_budget()
    if left is None:
        return None
    return max(left - min(RECONCILE_RESERVE_SECONDS, left / 3), 0.0)


async def _attempt(client: TMSClient, rec: _Recorder) -> dict:
    rec.attempted()
    with _scope(_write_budget()):
        return await _send(client, rec.action, rec.awb, rec.body, rec.key)


_NOT_FOUND = object()


async def _precheck(client: TMSClient, tenant: str, awb: str) -> Any:
    """Shipment state before a re-attempt: a fresh snapshot, else a short read, else any snapshot.

    Returns the shipment dict, `_NOT_FOUND`, or None when nothing is known.
    """
    fresh = shipment_snapshot(tenant, awb)
    if fresh is not None:
        return fresh
    try:
        with tms.deadline_scope(PRECHECK_SECONDS):
            shipment = await client.get_shipment(awb, max_retries=PRECHECK_RETRIES)
    except TMSNotFound:
        return _NOT_FOUND
    except TMSError as err:
        log.warning("writeback pre-check unavailable tenant=%s awb=%s code=%s", tenant, awb, err.code)
        return shipment_snapshot(tenant, awb, max_age=None)
    remember_shipment(tenant, awb, shipment)
    return shipment


async def _reconcile(client: TMSClient, rec: _Recorder) -> tuple[dict | None, bool]:
    """Read the shipment back after an unknown outcome.

    Returns ``(shipment if the write landed else None, whether the read worked)``.
    """
    try:
        shipment = await client.get_shipment(rec.awb)
    except TMSError as err:
        log.warning("writeback reconcile read failed tenant=%s awb=%s code=%s", rec.tenant, rec.awb, err.code)
        return None, False
    remember_shipment(rec.tenant, rec.awb, shipment)
    return (shipment if _reflects(rec.action, rec.body, shipment) else None), True


async def _payment_response(client: TMSClient, rec: _Recorder, shipment: dict) -> dict:
    """A reconciled prepaid switch still owes the customer a payment link: fetch it via a key replay."""
    if rec.action != "payment_mode" or shipment.get("payment_link"):
        return shipment
    try:
        response, _ = _strip_replay(await _send(client, rec.action, rec.awb, rec.body, rec.key))
    except TMSError:
        return shipment
    return response


# ---------------------------------------------------------------------------
# perform
# ---------------------------------------------------------------------------

_awb_locks: "weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock]" = weakref.WeakValueDictionary()


def _awb_lock(tenant: str, awb: str) -> asyncio.Lock:
    lock = _awb_locks.get((tenant, awb))
    if lock is None:
        lock = asyncio.Lock()
        _awb_locks[(tenant, awb)] = lock
    return lock


async def perform(*, conversation_id: str | None, awb: str, api_key: str, action: str,
                  payload: dict, actor: str = "bot") -> WritebackResult:
    """Write one confirmed outcome to the TMS, at most once. See the module docstring.

    Payloads: reattempt `{date, slot, note?}`, address `{line1, landmark, city, pincode}`
    (city defaults to the NDR's city), payment_mode `{mode: "prepaid"}`, rto `{reason}`,
    opt_out `{}`. Raises ValueError for an unknown action or a missing required field.
    """
    if action not in ACTIONS:
        raise ValueError(f"unknown write-back action {action!r}")
    awb = awb.strip()
    tenant = db.tenant_of(api_key)
    body = _build_body(action, awb, tenant, payload)
    async with _awb_lock(tenant, awb):
        return await _perform(conversation_id=conversation_id, awb=awb, api_key=api_key, tenant=tenant,
                              action=action, body=body, actor=actor)


async def _perform(*, conversation_id: str | None, awb: str, api_key: str, tenant: str, action: str,
                   body: dict, actor: str) -> WritebackResult:
    base = idempotency_key(tenant, awb, action, body)

    def recorder(key: str) -> _Recorder:
        return _Recorder(key=key, awb=awb, tenant=tenant, conversation_id=conversation_id, action=action,
                         body=body, actor=actor)

    if action in _BLOCKED_AFTER_RTO and _rto_landed(tenant, awb):
        rec = recorder(base)
        rec.requested()
        return rec.rejected("ALREADY_RTO", "shipment is already confirmed for return to origin")

    history = _attempts(tenant, awb, action)
    used = {row["idempotency_key"] for row in history}
    latest = next((row for row in history if row["status"] != "rejected"), None)
    if latest is not None and _identity(action, latest["payload"]) == _identity(action, body):
        if latest["status"] == "succeeded":
            log.info("writeback ledger replay tenant=%s awb=%s action=%s", tenant, awb, action)
            return WritebackResult(True, "succeeded", None, None, latest["response"], replayed=True)
        key = latest["idempotency_key"]  # the same change again: retry with the key it was sent with
    else:
        key = _fresh_key(base, used)     # a new change: never reuse a key the TMS may hold for another one

    rec = recorder(key)
    rec.requested()

    local = _local_rejection(action, body)
    if local:
        return rec.rejected(*local)

    client = tms.get_client(api_key)

    before: dict | None = None  # the shipment as the pre-check saw it
    if action == "reattempt":
        shipment = await _precheck(client, tenant, awb)
        if shipment is _NOT_FOUND:
            return rec.rejected("NOT_FOUND", "shipment not found in the TMS")
        if shipment is not None:
            if shipment.get("status") == "RTO_CONFIRMED":
                return rec.rejected("ALREADY_RTO", "shipment is already confirmed for return to origin")
            if _reflects(action, body, shipment):
                return rec.succeeded(shipment, replayed=True, verified_by="precheck")
            before = shipment

    unknown: TMSUnavailable | None = None
    for _ in range(2):  # a second pass only after a stale replay, with a fresh key
        try:
            response, replayed = _strip_replay(await _attempt(client, rec))
        except (TMSValidationError, TMSNotFound) as err:
            return rec.rejected(err.code or "VALIDATION_ERROR", err.message)
        except TMSUnavailable as err:
            unknown = err
            break
        except TMSError as err:
            return rec.failed(err)
        stale = replayed and not _response_matches(action, body, response)
        if replayed and not stale and before is not None:
            # A replay echoes the request it stored, so its body cannot tell an old write (spent key,
            # lost ledger) from our own lost first try. The shipment can: read it back.
            current, read_ok = await _reconcile(client, rec)
            stale = read_ok and current is None
        if stale:
            log.warning("writeback stale replay tenant=%s awb=%s action=%s; retrying with a fresh key",
                        tenant, awb, action)
            rec.stale()
            used.add(rec.key)
            rec = recorder(_fresh_key(base, used))
            rec.requested()
            continue
        if not replayed:
            remember_shipment(tenant, awb, response)
        return rec.succeeded(response, replayed=replayed)
    if unknown is None:
        return rec.failed(TMSError("the TMS kept replaying an older change", code="STALE_REPLAY"))

    log.warning("writeback outcome unknown tenant=%s awb=%s action=%s code=%s; reconciling",
                tenant, awb, action, unknown.code)
    shipment, read_ok = await _reconcile(client, rec)
    if shipment is not None:
        return rec.succeeded(await _payment_response(client, rec, shipment), replayed=True,
                             verified_by="read_after_write")
    left = tms.remaining_budget()
    if not read_ok or (left is not None and left < 1.0):
        return rec.unknown(unknown)

    # The read-back shows the write did not land: one more try, with the same key.
    try:
        response, replayed = _strip_replay(await _attempt(client, rec))
    except (TMSValidationError, TMSNotFound) as err:
        return rec.rejected(err.code or "VALIDATION_ERROR", err.message)
    except TMSUnavailable as err:
        return rec.unknown(err)
    except TMSError as err:
        return rec.failed(err)
    if not replayed:
        remember_shipment(tenant, awb, response)
    return rec.succeeded(response, replayed=replayed)


async def retry_unknown(*, conversation_id: str | None, awb: str, api_key: str, action: str,
                        actor: str = "system") -> WritebackResult | None:
    """Re-send the latest unconfirmed write of `action` for a shipment (same payload, same key).

    Returns None when there is nothing to retry (the latest write of that kind
    landed or was rejected). Used for opt-outs, which must reach the TMS even if
    it was down when the customer sent STOP.
    """
    tenant = db.tenant_of(api_key)
    history = _attempts(tenant, awb.strip(), action)
    latest = next((row for row in history if row["status"] != "rejected"), None)
    if latest is None or latest["status"] == "succeeded":
        return None
    return await perform(conversation_id=conversation_id, awb=awb, api_key=api_key, action=action,
                         payload=latest["payload"], actor=actor)
