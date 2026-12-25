"""FastAPI entrypoint: ``uvicorn app.main:app``.

Wires the HTTP routers, the web pages and the background tasks:

* routers: TMS webhook, customer chat, ops console API, the Twilio voice
  callback (it answers 404 unless ``VOICE_ENABLED``), and the evaluation hooks
  (only when ``EVAL_HOOKS_ENABLED=true``);
* pages: ``/`` -> ``/console`` (ops desk), ``/chat/{id}`` (customer chat),
  ``/static`` assets, ``/healthz``;
* lifespan: logging with PII redaction, the database, the default tenant, the
  reminder/hand-off scheduler and (when ``POLL_ENABLED``) the TMS poller and
  webhook registration. Background tasks are cancelled on shutdown.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Coroutine

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from app import db
from app.agent.pii import install_log_redaction
from app.api import chat, ops, voice, webhook
from app.config import ROOT_DIR, settings
from app.scheduler import scheduler_loop
from app.tms import ingest

log = logging.getLogger("app.main")

WEB_DIR = ROOT_DIR / "web"
STATIC_DIR = WEB_DIR / "static"
_LOGGERS_WITH_OWN_HANDLERS = ("uvicorn", "uvicorn.error", "uvicorn.access")
# HTTP client libraries log full request bodies (customer text, addresses) at DEBUG. They stay at
# WARNING whatever LOG_LEVEL says: no address text in logs at any level.
_QUIET_LOGGERS = ("anthropic", "anthropic._base_client", "httpx", "httpx2", "httpcore", "httpcore2", "hpack")


def configure_logging() -> None:
    """Basic logging at `settings.log_level`, with phones/pincodes/digit runs redacted on every handler.

    Uvicorn's loggers have handlers of their own, so they get the filter too.
    """
    logging.basicConfig(level=settings.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    install_log_redaction()
    for name in _LOGGERS_WITH_OWN_HANDLERS:
        install_log_redaction(logging.getLogger(name))
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


async def _logged(coro: Coroutine, name: str) -> None:
    """Run a background coroutine, logging (not propagating) a crash."""
    try:
        await coro
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - a background task must not take the app down
        log.exception("background task %s crashed", name)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    db.init_db()
    tasks: list[asyncio.Task] = [asyncio.create_task(_logged(scheduler_loop(), "scheduler"), name="scheduler")]
    if settings.tms_api_key:
        db.register_tenant(settings.tms_api_key, name="default")
        if settings.poll_enabled:
            # poll_loop registers the webhook itself before its first cycle.
            tasks.append(asyncio.create_task(_logged(ingest.poll_loop(), "poller"), name="poller"))
    log.info("NDR rescue service started (eval hooks %s, polling %s)",
             "on" if settings.eval_hooks_enabled else "off",
             "on" if settings.poll_enabled and settings.tms_api_key else "off")
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _page(path: Path) -> Response:
    if not path.is_file():
        return HTMLResponse(f"<h1>{path.name} is not available</h1>", status_code=404)
    return FileResponse(path, media_type="text/html")


def create_app() -> FastAPI:
    """Build the application. The eval router is included only when `settings.eval_hooks_enabled`."""
    app = FastAPI(title="Dellivery NDR Rescue", version="1.0", lifespan=lifespan)
    app.include_router(webhook.router)
    app.include_router(chat.router)
    app.include_router(ops.router)
    app.include_router(voice.router)
    if settings.eval_hooks_enabled:
        from app.api import eval as eval_api

        app.include_router(eval_api.router)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict:
        return {"ok": True}

    @app.get("/", include_in_schema=False)
    async def index() -> RedirectResponse:
        return RedirectResponse("/console")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        # Browsers ask for /favicon.ico on their own; answer with the SVG logo instead of a 404.
        icon = STATIC_DIR / "favicon.svg"
        if not icon.is_file():
            return Response(status_code=204)
        return FileResponse(icon, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/console", include_in_schema=False)
    async def console() -> Response:
        return _page(WEB_DIR / "console.html")

    @app.get("/chat/{conversation_id}", include_in_schema=False)
    async def chat_page(conversation_id: str) -> Response:
        return _page(WEB_DIR / "chat.html")

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
