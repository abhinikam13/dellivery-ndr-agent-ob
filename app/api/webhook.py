"""POST /webhooks/tms: the TMS's `ndr.created` webhook.

Accepts `{"event": "ndr.created", "data": {...ndr}}` or a bare NDR object and
hands it to `ingest_ndr` with the default tenant key. Other event types are
acknowledged and ignored so the TMS does not redeliver them. The poller is the
source of truth; this endpoint only shortens the time to first contact.
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.config import settings
from app.tms.ingest import ingest_ndr

log = logging.getLogger("app.webhook")

router = APIRouter()


def _extract_ndr(body: Any) -> dict | None:
    """The NDR inside a webhook body, None for an event we ignore. Raises 400 when malformed."""
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")
    if "event" in body:
        if body["event"] != "ndr.created":
            return None
        ndr = body.get("data")
    else:
        ndr = body
    if not isinstance(ndr, dict) or not all(isinstance(ndr.get(f), str) and ndr[f].strip()
                                            for f in ("ndr_id", "awb")):
        raise HTTPException(status_code=400, detail="expected an NDR object with ndr_id and awb")
    return ndr


@router.post("/webhooks/tms")
async def tms_webhook(request: Request) -> dict:
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="body must be JSON") from None
    ndr = _extract_ndr(body)
    if ndr is None:
        log.info("webhook event ignored: %s", body.get("event"))
        return {"ok": True, "conversation_id": None, "ignored": True}
    if not settings.tms_api_key:
        raise HTTPException(status_code=503, detail="TMS_API_KEY is not configured")
    conversation_id = await ingest_ndr(ndr, settings.tms_api_key, "webhook")
    return {"ok": True, "conversation_id": conversation_id}
