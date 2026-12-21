"""Idempotent write-back of conversation outcomes to the TMS (M4).

`perform()` is the only way the service changes TMS state. It guarantees that a
confirmed outcome is written at most once, even when the TMS loses responses:

1. A deterministic Idempotency-Key is derived from what the write *means*
   (tenant, AWB, action, and the fields that identify the change), so every
   retry, re-run or duplicate call reuses the same key and the TMS dedupes it.
2. A local ledger (`writebacks` table) short-circuits a write whose change is
   already the shipment's latest one, without a TMS call. Going back to an
   earlier value (slot A, then B, then A again) is a new change: it gets a
   derived key (``{key}:r{n}``, n = changes of that kind written so far), so the
   TMS does not replay the stale first write.
3. A re-attempt is pre-checked against the live shipment: it is never booked
   after RTO, and is not re-sent if the shipment already has that slot.
4. When the outcome of a write is unknown (`TMSUnavailable`), the shipment is
   read back to see whether it landed before the write is retried once more,
   with the same key.

Every step is recorded in the local timeline for the ops console.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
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

_PINCODE_RE = re.compile(r"\d{6}")


@dataclass
class WritebackResult:
    ok: bool                       # True if the TMS now reflects the write
    status: str                    # "succeeded" | "rejected" | "failed"
    error_code: str | None         # TMS error.code on rejection, e.g. NOT_SERVICEABLE
    message: str | None
    response: dict | None          # TMS response body (e.g. payment_link)
    replayed: bool = False         # served from the local ledger or TMS replay, no new write


def _clean(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _identity(action: str, payload: dict) -> dict:
    return {f: _clean(payload.get(f)) for f in _IDENTITY_FIELDS[action]}


def idempotency_key(tenant: str, awb: str, action: str, payload: dict) -> str:
    """`ndr:{tenant}:{awb}:{action}:{sha256(canonical identity payload)[:16]}`.

    Only the identifying fields of the payload are hashed (see `_IDENTITY_FIELDS`),
    normalised for whitespace and serialised canonically.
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
    """Whether the live shipment state already shows this write."""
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


class _Recorder:
    """Ledger and timeline bookkeeping for one `perform()` call."""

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
        db.add_timeline(self.awb, type_, detail, conversation_id=self.conversation_id, actor=self.actor)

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

    def attempted(self) -> None:
        self._ledger("pending", attempts_inc=1)


def _strip_replay(response: dict) -> tuple[dict, bool]:
    body = dict(response)
    return body, bool(body.pop("_replayed", False))


async def _attempt(client: TMSClient, rec: _Recorder) -> dict:
    rec.attempted()
    return await _send(client, rec.action, rec.awb, rec.body, rec.key)


async def _reconcile(client: TMSClient, rec: _Recorder) -> dict | None:
    """Read the shipment back after an unknown outcome. Returns it if the write landed."""
    try:
        shipment = await client.get_shipment(rec.awb)
    except TMSError as err:
        log.warning("writeback reconcile read failed tenant=%s awb=%s code=%s", rec.tenant, rec.awb, err.code)
        return None
    return shipment if _reflects(rec.action, rec.body, shipment) else None


async def _payment_response(client: TMSClient, rec: _Recorder, shipment: dict) -> dict:
    """A reconciled prepaid switch still owes the customer a payment link: fetch it via a key replay."""
    if rec.action != "payment_mode" or shipment.get("payment_link"):
        return shipment
    try:
        response, _ = _strip_replay(await _send(client, rec.action, rec.awb, rec.body, rec.key))
    except TMSError:
        return shipment
    return response


def _succeeded_writes(tenant: str, awb: str, action: str) -> list[dict]:
    """Ledger rows of this kind of change that landed on the shipment, latest first."""
    rows = db.query("SELECT idempotency_key, payload_json, response_json FROM writebacks "
                    "WHERE tenant=? AND awb=? AND action=? AND status='succeeded' "
                    "ORDER BY updated_at DESC, rowid DESC", (tenant, awb, action))
    return [{"idempotency_key": r["idempotency_key"], "payload": db.loads(r["payload_json"], {}),
             "response": db.loads(r["response_json"], None)} for r in rows]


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
    key = idempotency_key(tenant, awb, action, body)

    written = _succeeded_writes(tenant, awb, action)
    if written and _identity(action, written[0]["payload"]) == _identity(action, body):
        log.info("writeback ledger replay tenant=%s awb=%s action=%s", tenant, awb, action)
        return WritebackResult(True, "succeeded", None, None, written[0]["response"], replayed=True)
    if any(row["idempotency_key"] == key for row in written):
        key = f"{key}:r{len(written)}"  # back to an earlier value: a new change, not a replay

    rec = _Recorder(key=key, awb=awb, tenant=tenant, conversation_id=conversation_id, action=action,
                    body=body, actor=actor)
    rec.requested()

    local = _local_rejection(action, body)
    if local:
        return rec.rejected(*local)

    client = tms.get_client(api_key)

    if action == "reattempt":
        try:
            shipment = await client.get_shipment(awb)
        except TMSNotFound as err:
            return rec.rejected(err.code or "NOT_FOUND", err.message)
        except TMSUnavailable:
            shipment = None  # the write below is idempotent; reconciliation covers an unknown outcome
        if shipment is not None:
            if shipment.get("status") == "RTO_CONFIRMED":
                return rec.rejected("ALREADY_RTO", "shipment is already confirmed for return to origin")
            if _reflects(action, body, shipment):
                return rec.succeeded(shipment, replayed=True, verified_by="precheck")

    try:
        response, replayed = _strip_replay(await _attempt(client, rec))
        return rec.succeeded(response, replayed=replayed)
    except (TMSValidationError, TMSNotFound) as err:
        return rec.rejected(err.code or "VALIDATION_ERROR", err.message)
    except TMSUnavailable as err:
        log.warning("writeback outcome unknown tenant=%s awb=%s action=%s code=%s; reconciling",
                    tenant, awb, action, err.code)
    except TMSError as err:
        return rec.failed(err)

    shipment = await _reconcile(client, rec)
    if shipment is not None:
        return rec.succeeded(await _payment_response(client, rec, shipment), replayed=True,
                             verified_by="read_after_write")

    try:
        response, replayed = _strip_replay(await _attempt(client, rec))
        return rec.succeeded(response, replayed=replayed)
    except (TMSValidationError, TMSNotFound) as err:
        return rec.rejected(err.code or "VALIDATION_ERROR", err.message)
    except TMSError as err:
        return rec.failed(err)
