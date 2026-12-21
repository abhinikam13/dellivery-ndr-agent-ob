"""Customer web chat API (ARCHITECTURE §7.2), used by the WhatsApp-style page at /chat/{id}.

* ``GET /api/chat/{id}/messages?after={msg_id}`` -> the conversation header and
  the messages the customer can see (everything except ``system``), newer than
  ``after``. The page polls this to pick up desk-agent messages.
* ``POST /api/chat/{id}/messages`` ``{"text"}`` -> ``{"messages": [new bot messages]}``
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app import db
from app.agent import engine
from app.brands import get_brand_config

router = APIRouter(prefix="/api/chat", tags=["chat"])

VISIBLE_SENDERS = frozenset({"customer", "bot", "agent"})


class CustomerMessage(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def _public(msg: dict) -> dict:
    return {"id": msg["id"], "sender": msg["sender"], "text": msg["text"], "created_at": msg["created_at"]}


@router.get("/{conversation_id}/messages")
async def list_messages(conversation_id: str, after: int = Query(0, ge=0)):
    conv = db.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    messages = [_public(m) for m in db.list_messages(conversation_id, after) if m["sender"] in VISIBLE_SENDERS]
    return {
        "conversation": {
            "id": conv["id"],
            "brand": get_brand_config(conv["brand"]).display_name,
            "status": conv["status"],
            "mode": conv["mode"],
            "language": conv["language"],
        },
        "messages": messages,
    }


@router.post("/{conversation_id}/messages")
async def send_message(conversation_id: str, body: CustomerMessage):
    try:
        replies = await engine.handle_customer_message(conversation_id, body.text)
    except engine.ConversationNotFound:
        raise HTTPException(status_code=404, detail="conversation not found") from None
    return {"messages": [_public(m) for m in replies]}
