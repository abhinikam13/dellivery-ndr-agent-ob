"""NDR ingestion: the poller (source of truth) and the webhook path share `ingest_ndr`.

Both dedupe on `ndr_id` through `db.upsert_ndr`, so an NDR seen by the webhook
and then by the poller (or twice by either) starts at most one conversation.
The poller walks the paginated feed a few pages per cycle, at low priority, and
keeps a page cursor in `kv` so consecutive cycles cover the whole feed and then
wrap around to page 1.
"""
from __future__ import annotations

import asyncio
import logging
import math
from urllib.parse import urlparse

from app import db
from app.config import settings
from app.tms.client import TMSError, get_client

log = logging.getLogger("app.ingest")

POLL_PER_PAGE = 50
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", ""}


def _cursor_key(tenant: str) -> str:
    return f"poll_cursor:{tenant}"


def _total_key(tenant: str) -> str:
    return f"poll_total:{tenant}"


def _webhook_key(tenant: str) -> str:
    return f"webhook_registered:{tenant}"


async def _ingest(ndr: dict, api_key: str, source: str) -> tuple[bool, str | None]:
    """Store the NDR; contact the customer if it is new. Returns (is_new, conversation_id)."""
    if not ndr.get("ndr_id") or not ndr.get("awb"):
        raise ValueError("an NDR needs ndr_id and awb")
    tenant = db.register_tenant(api_key)
    if not db.upsert_ndr(ndr, tenant, source):
        return False, None
    awb = ndr["awb"]
    db.add_timeline(awb, "NDR_INGESTED", {"ndr_id": ndr["ndr_id"], "source": source,
                                          "reason_code": ndr.get("reason_code"), "brand": ndr.get("brand")},
                    tenant=tenant)
    if not settings.auto_contact:
        return True, None
    if db.is_opted_out((ndr.get("customer") or {}).get("phone"), tenant):
        log.info("ingest skip contact (opted out) tenant=%s awb=%s", tenant, awb)
        return True, None
    if db.find_active_conversation(awb, tenant):
        log.info("ingest skip contact (conversation active) tenant=%s awb=%s", tenant, awb)
        return True, None
    from app.agent import engine  # lazy: the engine imports the TMS layer

    started = await engine.start_conversation(ndr, api_key, channel="web")
    return True, started["conversation"]["id"]


async def ingest_ndr(ndr: dict, api_key: str, source: str) -> str | None:
    """Upsert an NDR by `ndr_id`; if it is new, AUTO_CONTACT is on, the customer has not
    opted out and no conversation is active for the AWB, start one.

    Returns the conversation id if a conversation was started.
    """
    _, conversation_id = await _ingest(ndr, api_key, source)
    return conversation_id


async def poll_once(api_key: str) -> int:
    """One poll cycle: up to POLL_MAX_PAGES pages of open NDRs from the stored cursor.

    Returns the number of NDRs that were new. A failure to contact one customer is
    logged and does not stop the cycle; a TMS error ends the cycle, keeping the
    cursor at the page that failed.

    The feed is offset-paginated over ``status=open`` while NDRs keep leaving it
    (the bot itself resolves them), so later items shift onto pages already read.
    When the feed's ``total`` shrank since the last cycle, the cursor backs up by
    that many items' worth of pages first, so nothing is skipped until wrap-around.
    """
    tenant = db.register_tenant(api_key)
    client = get_client(api_key)
    page = int(db.kv_get(_cursor_key(tenant)) or 1)
    last_total = db.kv_get(_total_key(tenant))
    new = 0
    for cycle_page in range(max(1, settings.poll_max_pages)):
        envelope = await client.list_ndrs_page("open", page, POLL_PER_PAGE, priority="low")
        total = envelope.get("total")
        if cycle_page == 0 and isinstance(total, int) and last_total and page > 1:
            shrunk = int(last_total) - total
            back = math.ceil(shrunk / POLL_PER_PAGE) if shrunk > 0 else 0
            if back:
                page = max(1, page - back)
                envelope = await client.list_ndrs_page("open", page, POLL_PER_PAGE, priority="low")
        if isinstance(envelope.get("total"), int):
            db.kv_set(_total_key(tenant), str(envelope["total"]))
        for ndr in envelope.get("data") or []:
            try:
                is_new, _ = await _ingest(ndr, api_key, "poll")
            except Exception:
                log.exception("poll ingest failed tenant=%s ndr_id=%s", tenant, ndr.get("ndr_id"))
                continue
            new += is_new
        next_page = envelope.get("next_page")
        page = int(next_page) if next_page else 1
        db.kv_set(_cursor_key(tenant), str(page))
        if not next_page:
            break
    log.info("poll cycle tenant=%s new=%d next_page=%d", tenant, new, page)
    return new


async def ensure_webhook_registered(api_key: str) -> None:
    """Register `{PUBLIC_BASE_URL}/webhooks/tms` with the TMS once per tenant and URL.

    Skipped when the public URL is local (the TMS could not reach it). Failures are
    logged, not raised: the poller is the source of truth.
    """
    host = urlparse(settings.public_base_url).hostname or ""
    if host in _LOCAL_HOSTS:
        log.info("webhook registration skipped: PUBLIC_BASE_URL is local")
        return
    url = f"{settings.public_base_url}/webhooks/tms"
    tenant = db.register_tenant(api_key)
    if db.kv_get(_webhook_key(tenant)) == url:
        return
    try:
        await get_client(api_key).register_webhook(url)
    except TMSError as err:
        log.warning("webhook registration failed tenant=%s status=%s code=%s", tenant, err.status, err.code)
        return
    db.kv_set(_webhook_key(tenant), url)
    log.info("webhook registered tenant=%s url=%s", tenant, url)


async def poll_loop() -> None:
    """Background task (when POLL_ENABLED): poll the default tenant every POLL_INTERVAL_SECONDS."""
    api_key = settings.tms_api_key
    if not api_key:
        log.warning("poll loop not started: TMS_API_KEY is not set")
        return
    await ensure_webhook_registered(api_key)
    while True:
        try:
            await poll_once(api_key)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("poll cycle failed tenant=%s", db.tenant_of(api_key))
        await asyncio.sleep(settings.poll_interval_seconds)
