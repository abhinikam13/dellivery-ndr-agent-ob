"""Shared fixtures for the engine and HTTP-level tests.

All fixtures are opt-in (none is autouse), so other modules' tests keep their
own setup. The TMS is the canonical in-process fake (`eval/fake_tms.py`),
installed for every TMS client via `app.tms.client.set_transport`; nothing
here touches the network or needs an Anthropic key.

* `app_db`         a fresh SQLite file per test (also used by the app lifespan)
* `fast_settings`  no LLM, near-zero backoff, no client-side rate limiting
* `tms_today`      the IST business date for the TMS and `app.agent.dates`
                   (override with ``@pytest.mark.parametrize("tms_today", [...])``)
* `fake_tms`       the fake TMS, plus `lose_responses(action, times)` for
                   writes that commit but return 500
* `add_ndr`        seed an NDR into the fake TMS and get it back
* `api`            a `TestClient` for the full app with the eval hooks mounted
"""
from __future__ import annotations

import itertools
import re
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app import db
from app.agent import dates
from app.config import settings
from app.tms import client as tms_client
from eval.fake_tms import FakeTMS

API_KEY = "sk_test_engine"
TUESDAY = date(2026, 12, 22)  # window: Tue 22 .. Fri 25 (no Sunday inside)

_WRITE_PATH = re.compile(r"^/v1/shipments/[^/]+/(?P<action>[a-z-]+)$")


class EngineFakeTMS(FakeTMS):
    """`FakeTMS` that can lose the responses of one kind of write.

    `lose_responses("reattempt", 1)` makes the next re-attempt POST commit and
    then answer 500 (the sandbox's "lost response"). With a larger `times`,
    the idempotent replays of that write are lost too, so the caller has to
    reconcile by reading the shipment.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._lose: dict[str, int] = {}

    def lose_responses(self, action: str, times: int = 1) -> None:
        self._lose[action] = times

    def handle(self, request: httpx.Request) -> httpx.Response:
        match = _WRITE_PATH.match(request.url.path)
        if request.method == "POST" and match and self._lose.get(match["action"], 0) > 0:
            self._lose[match["action"]] -= 1
            self.inject_faults("lost")
        return super().handle(request)


@pytest.fixture
def app_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "app.db"
    monkeypatch.setattr(settings, "database_path", str(path))
    db.init_db(str(path))
    return path


@pytest.fixture
def fast_settings(app_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "llm_mode": "off",
        "tms_api_key": "",
        "poll_enabled": False,
        "voice_enabled": False,
        "tms_max_retries": 2,
        "tms_backoff_base_seconds": 0.001,
        "tms_backoff_cap_seconds": 0.002,
        "tms_call_deadline_seconds": 10.0,
        "tms_rate_limit_per_min": 100_000,
        "reminder_after_seconds": 1800,
        "handoff_after_reminder_seconds": 1800,
        "ops_contact": "1800-266-0000",
        "ops_token": "",
    }.items():
        monkeypatch.setattr(settings, name, value)


@pytest.fixture
def tms_today() -> date:
    return TUESDAY


@pytest.fixture
def fake_tms(fast_settings: None, tms_today: date, monkeypatch: pytest.MonkeyPatch) -> Iterator[EngineFakeTMS]:
    fake = EngineFakeTMS(today=tms_today)
    monkeypatch.setattr(dates, "ist_today", lambda: tms_today)
    tms_client.set_transport(fake.transport)
    yield fake
    tms_client.set_transport(None)


@pytest.fixture
def add_ndr(fake_tms: EngineFakeTMS) -> Callable[..., dict]:
    """`add_ndr(reason_code, language=None, brand="Bewakoof", **overrides)` -> the seeded NDR."""
    counter = itertools.count(1)

    def _add(reason_code: str = "CUSTOMER_NOT_REACHABLE", language: str | None = None, *,
             brand: str = "Bewakoof", **overrides: Any) -> dict:
        n = next(counter)
        ndr: dict[str, Any] = {
            "ndr_id": f"NDRTEST{n:05d}",
            "awb": f"DLVTEST{n:06d}",
            "brand": brand,
            "reason_code": reason_code,
            "courier_remark": "Phone switched off, no answer at door",
            "attempt_no": 1,
            "attempted_at": "2026-12-21T10:00:00.000Z",
            "payment_mode": "COD",
            "cod_amount": 1299,
            "customer": {"name": "Asha Verma", "phone": f"98765{n:05d}", "preferred_language": language},
            "address": {"line1": "12, MG Road", "city": "Pune", "pincode": "411021"},
            "items": [{"sku": "SKU1", "name": "Kurta", "qty": 1}],
        }
        ndr.update(overrides)
        fake_tms.add_ndr(ndr)
        return ndr

    return _add


@pytest.fixture
def api(fake_tms: EngineFakeTMS, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(settings, "eval_hooks_enabled", True)
    from app.main import create_app

    with TestClient(create_app()) as client:
        yield client
