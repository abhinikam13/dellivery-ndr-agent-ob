"""Evaluation hooks (ARCHITECTURE §7.1). Mounted only when EVAL_HOOKS_ENABLED=true.

The grader plays the customer through these endpoints and then inspects the
TMS. A message call returns only after the agent has finished acting,
including any TMS write-back, so the TMS state is final when the reply lands.

* ``POST /api/eval/conversations`` ``{"awb", "tms_api_key"}`` ->
  ``{"conversation_id", "messages": [{"text"}]}``
* ``POST /api/eval/conversations/{id}/messages`` ``{"text"}`` -> ``{"messages": [{"text"}]}``
* ``POST /api/eval/conversations/{id}/timeout`` -> forces the no-reply path
  (reminder first, then the hand-off to ops)
"""
from __future__ import annotations

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import db, writeback
from app.agent import engine
from app.tms.client import TMSError, TMSNotFound, TMSUnavailable, deadline_scope, get_client

log = logging.getLogger("app.api.eval")

router = APIRouter(prefix="/api/eval", tags=["eval"])

# The opted-out check at the start is a safety read, but it must not hold the start for a minute:
# a short budget and one retry, and the result is kept as the shipment snapshot for the write pre-check.
START_SHIPMENT_READ_SECONDS = 5.0


class StartConversation(BaseModel):
    awb: str = Field(min_length=1)
    tms_api_key: str = Field(min_length=1)


class CustomerMessage(BaseModel):
    text: str


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def _texts(messages: list[dict]) -> list[dict]:
    return [{"text": m["text"]} for m in messages]


@router.post("/conversations")
async def start_conversation(body: StartConversation):
    """Read the NDR from the grader's TMS tenant and open a fresh conversation for it."""
    api_key, awb = body.tms_api_key.strip(), body.awb.strip()
    tenant = db.register_tenant(api_key)
    client = get_client(api_key)
    try:
        ndr = await client.get_ndr(awb)
    except TMSUnavailable as exc:
        log.warning("eval start: TMS unavailable tenant=%s code=%s", tenant, exc.code)
        return _error(503, "TMS_UNAVAILABLE", "The TMS is not responding; try again shortly.")
    except TMSError as exc:  # e.g. 401 for a bad key: pass auth errors through, anything else is a bad gateway
        status = exc.status if exc.status in (401, 403) else 502
        return _error(status, exc.code or "TMS_ERROR", exc.message)
    if ndr is None:
        return _error(404, "NDR_NOT_FOUND", f"No NDR for AWB {awb}")

    try:
        with deadline_scope(START_SHIPMENT_READ_SECONDS):
            shipment = await client.get_shipment(awb, max_retries=1)
    except TMSNotFound:
        shipment = {}
    except TMSError as exc:  # the conversation can still start; write-backs re-check the shipment
        log.warning("eval start: shipment read failed tenant=%s code=%s", tenant, exc.code)
        shipment = {}
    if shipment:
        writeback.remember_shipment(tenant, awb, shipment)
    if shipment.get("opted_out"):
        # The TMS says this customer opted out: honour it locally so nothing is ever sent.
        db.add_optout((ndr.get("customer") or {}).get("phone"), awb, tenant)
    elif shipment:
        # An earlier STOP for this shipment that never reached the TMS: send it now (same key).
        await writeback.retry_unknown(conversation_id=None, awb=awb, api_key=api_key, action="opt_out")

    db.upsert_ndr(ndr, tenant, source="eval")
    started = await engine.start_conversation(ndr, api_key, channel="eval")
    return {"conversation_id": started["conversation"]["id"], "messages": _texts(started["messages"])}


@router.post("/conversations/{conversation_id}/messages")
async def customer_message(conversation_id: str, body: CustomerMessage):
    """The customer's turn. Returns the agent's replies after any write-back has completed."""
    try:
        replies = await engine.handle_customer_message(conversation_id, body.text)
    except engine.ConversationNotFound:
        return _error(404, "CONVERSATION_NOT_FOUND", f"Unknown conversation {conversation_id}")
    return {"messages": _texts(replies)}


@router.post("/conversations/{conversation_id}/timeout")
async def customer_timeout(conversation_id: str):
    """Pretend the customer stayed silent: send the reminder, or (if already sent) hand to ops."""
    try:
        replies = await engine.force_no_reply(conversation_id)
    except engine.ConversationNotFound:
        return _error(404, "CONVERSATION_NOT_FOUND", f"Unknown conversation {conversation_id}")
    conv = db.get_conversation(conversation_id) or {}
    return {"messages": _texts(replies), "status": conv.get("status"), "outcome": conv.get("outcome")}
