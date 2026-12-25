"""KPI computation (app/metrics.py, ARCHITECTURE §8) on seeded conversations."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from app import db
from app.config import settings
from app.metrics import compute_metrics, percentile

T0 = "2026-12-22T04:00:00.000Z"


def _at(minutes: float) -> str:
    """ISO timestamp `minutes` after T0."""
    base = db.parse_iso(T0)
    assert base is not None
    return (base + timedelta(minutes=minutes)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def seed_conversation(awb: str, *, reason: str = "CUSTOMER_NOT_REACHABLE", language: str = "en",
                      brand: str = "Plum", customer_replied: bool = True, wb_action: str | None = None,
                      wb_status: str = "succeeded", **fields: Any) -> dict:
    conv = db.create_conversation(
        ndr={"ndr_id": f"NDR-{awb}", "awb": awb, "brand": brand, "reason_code": reason},
        tenant="t1", channel="web", language=language,
    )
    if customer_replied:
        db.add_message(conv["id"], "customer", "hello")
    if wb_action:
        db.upsert_writeback(f"key-{awb}", awb=awb, tenant="t1", conversation_id=conv["id"], action=wb_action,
                            payload={}, status=wb_status)
    defaults: dict[str, Any] = {"first_contact_at": T0, "outbound_messages": 2}
    return db.update_conversation(conv["id"], **{**defaults, **fields})


@pytest.fixture(autouse=True)
def fresh_db(monkeypatch: pytest.MonkeyPatch) -> None:
    db.init_db(":memory:")
    monkeypatch.setattr(settings, "usd_to_inr", 85.0)
    monkeypatch.setattr(settings, "channel_cost_inr_per_message", 0.5)


@pytest.fixture
def seeded() -> dict[str, dict]:
    return {
        # rescued: outcome + succeeded write-back, resolved in 10 minutes
        "a": seed_conversation("A", status="resolved", outcome="reattempt", wb_action="reattempt",
                               resolved_at=_at(10), llm_cost_usd=0.01),
        # rescued via address in Hindi, resolved in 30 minutes
        "b": seed_conversation("B", reason="ADDRESS_ISSUE", language="hi", status="resolved",
                               outcome="address_update", wb_action="address", resolved_at=_at(30)),
        # outcome says reattempt but the write-back failed → not rescued, not resolved
        "c": seed_conversation("C", status="needs_ops", outcome="reattempt", wb_action="reattempt",
                               wb_status="failed"),
        # RTO confirmed, resolved in 50 minutes
        "d": seed_conversation("D", reason="CUSTOMER_REFUSED", status="resolved", outcome="rto",
                               wb_action="rto", resolved_at=_at(50), outbound_messages=3),
        # opted out, resolved in 70 minutes
        "e": seed_conversation("E", language="ta", status="opted_out", outcome="opt_out", wb_action="opt_out",
                               resolved_at=_at(70), outbound_messages=1),
        # never replied, now with a human agent
        "f": seed_conversation("F", customer_replied=False, status="active", mode="human"),
        # ingested but never contacted
        "g": seed_conversation("G", brand="boAt", customer_replied=False, first_contact_at=None, outbound_messages=0),
    }


def test_empty_database_gives_zeroes_not_errors() -> None:
    m = compute_metrics()
    assert m["contacted"] == 0 and m["rescued"] == 0
    assert m["rescued_pct"] == 0.0
    assert m["median_time_to_resolve_minutes"] is None
    assert m["cost_per_rescued_inr"] is None
    assert m["writebacks"] == {"succeeded": 0, "rejected": 0, "failed": 0, "unknown": 0, "pending": 0, "replayed": 0}


def test_headline_counts(seeded) -> None:
    m = compute_metrics()
    assert m["conversations"] == 7
    assert m["contacted"] == 6
    assert m["responded"] == 5
    assert m["resolved"] == 4          # a, b, d (resolved) + e (opted_out)
    assert m["rescued"] == 2           # a, b — c's write-back failed
    assert m["rescued_pct"] == pytest.approx(33.3)
    assert m["rto_confirmed"] == 1
    assert m["opted_out"] == 1
    assert m["needs_ops"] == 1
    assert m["human_active"] == 1
    assert m["ops_queue"] == 2
    assert m["by_outcome"] == {"address_update": 1, "opt_out": 1, "pending": 2, "reattempt": 2, "rto": 1}


def test_time_to_resolve_median_and_p90(seeded) -> None:
    m = compute_metrics()
    # resolved durations: 10, 30, 50, 70 minutes
    assert m["median_time_to_resolve_minutes"] == 40.0
    assert m["p90_time_to_resolve_minutes"] == 64.0


def test_cost_per_rescued(seeded) -> None:
    m = compute_metrics()
    # outbound messages: 2+2+2+3+1+2+0 = 12 at ₹0.5; LLM: $0.01 × 85
    assert m["channel_cost_inr"] == 6.0
    assert m["llm_cost_inr"] == 0.85
    assert m["total_cost_inr"] == 6.85
    assert m["cost_per_rescued_inr"] == pytest.approx(6.85 / 2, abs=0.01)
    assert m["est_rto_cost_avoided_inr"] == 350.0


def test_rescue_requires_the_matching_outcome(seeded) -> None:
    # a succeeded payment-mode write-back on a conversation that ended in RTO is not a rescue
    seed_conversation("H", status="resolved", outcome="rto", wb_action="payment_mode", resolved_at=_at(5))
    assert compute_metrics()["rescued"] == 2


def test_breakdowns(seeded) -> None:
    m = compute_metrics()
    assert m["by_reason"]["ADDRESS_ISSUE"] == {"conversations": 1, "contacted": 1, "responded": 1, "resolved": 1,
                                               "rescued": 1, "rescued_pct": 100.0}
    cnr = m["by_reason"]["CUSTOMER_NOT_REACHABLE"]
    assert (cnr["conversations"], cnr["contacted"], cnr["rescued"]) == (5, 4, 1)
    assert cnr["rescued_pct"] == 25.0
    assert set(m["by_language"]) == {"en", "hi", "ta"}
    assert m["by_language"]["ta"]["resolved"] == 1


def test_writeback_counts_including_replays(seeded) -> None:
    # app.writeback marks a lost-response recovery with tms_replay=true
    db.add_timeline("A", "WRITEBACK_SUCCEEDED", {"tms_replay": True}, conversation_id=seeded["a"]["id"])
    db.add_timeline("A", "WRITEBACK_SUCCEEDED", {"tms_replay": False}, conversation_id=seeded["a"]["id"])
    db.add_timeline("B", "WRITEBACK_SUCCEEDED", {"tms_replay": True}, conversation_id=seeded["b"]["id"])
    wb = compute_metrics()["writebacks"]
    assert wb == {"succeeded": 4, "rejected": 0, "failed": 1, "unknown": 0, "pending": 0, "replayed": 2}
    assert compute_metrics({"language": "hi"})["writebacks"]["replayed"] == 1


def test_filters_narrow_every_figure(seeded) -> None:
    m = compute_metrics({"language": "hi"})
    assert (m["conversations"], m["rescued"], m["rescued_pct"]) == (1, 1, 100.0)
    assert m["writebacks"]["succeeded"] == 1
    assert compute_metrics({"brand": "boAt"})["contacted"] == 0
    assert compute_metrics({"reason_code": "CUSTOMER_REFUSED"})["rto_confirmed"] == 1
    assert compute_metrics({"since": "2999-01-01T00:00:00Z"})["conversations"] == 0
    assert compute_metrics({"brand": None, "language": ""})["conversations"] == 7


def test_unknown_filter_is_an_error() -> None:
    with pytest.raises(ValueError):
        compute_metrics({"colour": "red"})


@pytest.mark.parametrize(("values", "pct", "expected"), [
    ([], 50, None),
    ([7.0], 90, 7.0),
    ([1.0, 2.0, 3.0, 4.0], 50, 2.5),
    ([10.0, 30.0, 50.0, 70.0], 90, 64.0),
])
def test_percentile(values: list[float], pct: float, expected: float | None) -> None:
    assert percentile(values, pct) == expected


def test_superseded_conversations_are_left_out_of_every_kpi(seeded) -> None:
    before = compute_metrics()
    ndr = {"ndr_id": "SUP1", "awb": "SUP1", "brand": "Plum", "reason_code": "CUSTOMER_NOT_REACHABLE"}
    conv = db.create_conversation(ndr=ndr, tenant="t1", channel="eval", language="en")
    db.add_message(conv["id"], "bot", "hello")
    db.update_conversation(conv["id"], status="closed", outcome="superseded", resolved_at=db.now_iso())
    after = compute_metrics()
    for key in ("conversations", "contacted", "resolved", "rescued"):
        assert after[key] == before[key], key
    assert "superseded" not in after["by_outcome"]
