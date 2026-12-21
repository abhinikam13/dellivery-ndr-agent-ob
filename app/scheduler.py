"""Background loop for time-driven conversation work (reminders and hand-offs).

The decisions live in `engine.scheduler_tick`; this module only calls it every
`settings.scheduler_tick_seconds`. A failing tick is logged and the loop keeps
going, so one bad conversation can never stop reminders for everyone else.
"""
from __future__ import annotations

import asyncio
import logging

from app.agent import engine
from app.config import settings

log = logging.getLogger("app.scheduler")


async def scheduler_loop() -> None:
    """Run `engine.scheduler_tick()` forever, every `settings.scheduler_tick_seconds`. Cancel to stop."""
    while True:
        try:
            counts = await engine.scheduler_tick()
            if counts.get("reminders") or counts.get("handoffs"):
                log.info("scheduler tick reminders=%d handoffs=%d", counts.get("reminders", 0),
                         counts.get("handoffs", 0))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - keep the loop alive; the next tick retries
            log.exception("scheduler tick failed")
        await asyncio.sleep(settings.scheduler_tick_seconds)
