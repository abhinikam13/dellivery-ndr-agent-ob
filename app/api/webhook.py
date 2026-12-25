"""POST /webhooks/tms: the TMS's `ndr.created` webhook.

Accepts `{"event": "ndr.created", "data": {...ndr}}` or a bare NDR object.
Other event types are acknowledged and ignored so the TMS does not redeliver
them. The poller is the source of truth; this endpoint only shortens the time
to first contact.

The body is never trusted: anyone can POST here. When `WEBHOOK_SECRET` is set
the request must carry it (`X-Webhook-Secret` header or `?secret=`), and in
every case the NDR is re-read from the TMS by AWB (`GET /v1/ndr?awb=`) and only
the TMS's copy is ingested, so a forged AWB, phone or address can never start a
conversation or drive a write. The response never contains a conversation id.
"""
from __future__ import annotations

import hmac
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.config import settings
from app.tms.client import TMSError, deadline_scope, get_client
from app.tms.ingest import ingest_ndr

log = logging.getLogger("app.webhook")

router = APIRouter()

# The TMS re-read is a single lookup; the poller catches anything this misses.
WEBHOOK_LOOKUP_SECONDS = 10.0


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


def _check_secret(request: Request) -> None:
    expected = settings.webhook_secret
    if not expected:
        return
    supplied = request.headers.get("x-webhook-secret") or request.query_params.get("secret") or ""
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="invalid webhook secret")


@router.post("/webhooks/tms")
async def tms_webhook(request: Request) -> dict:
    _check_secret(request)
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="body must be JSON") from None
    claimed = _extract_ndr(body)
    if claimed is None:
        log.info("webhook event ignored: %s", body.get("event"))
        return {"ok": True, "ignored": True}
    if not settings.tms_api_key:
        raise HTTPException(status_code=503, detail="TMS_API_KEY is not configured")
    api_key = settings.tms_api_key
    try:
        with deadline_scope(WEBHOOK_LOOKUP_SECONDS):
            ndr = await get_client(api_key).get_ndr(claimed["awb"])
    except TMSError as err:
        # Acknowledge anyway: the poller ingests the NDR from the TMS on its next cycle.
        log.warning("webhook: NDR re-read failed status=%s code=%s; leaving it to the poller", err.status, err.code)
        return {"ok": True, "started": False, "deferred": True}
    if ndr is None or ndr.get("ndr_id") != claimed["ndr_id"]:
        log.warning("webhook: the TMS does not confirm this NDR; ignored")
        return {"ok": True, "ignored": True}
    conversation_id = await ingest_ndr(ndr, api_key, "webhook")
    return {"ok": True, "started": conversation_id is not None}
