"""Pilot KPIs for the ops console (ARCHITECTURE §8).

Everything is computed from the local database, so the numbers are available
even when the TMS is down. Definitions:

* contacted      conversations with at least one outbound (bot/agent) message
* responded      conversations with at least one customer message
* resolved       status in {resolved, closed, opted_out}: a terminal outcome reached without ops
* rescued        outcome in {reattempt, address_update, prepaid} AND a succeeded write-back
                 for that conversation with action in {reattempt, address, payment_mode}
* rescued_pct    rescued / contacted, in percent
* rto_confirmed  outcome == rto
* time to resolve resolved_at - first_contact_at, in minutes (median and p90)
* cost           Σ llm_cost_usd × USD_TO_INR + Σ outbound_messages × CHANNEL_COST_INR_PER_MESSAGE
* ops queue      status == needs_ops OR mode == human (still open)

Conversations closed as ``superseded`` (an evaluation restart replaced them with
a fresh conversation for the same shipment) are left out of every number: they
are the same customer and shipment counted again, not an outcome.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable

from app import db
from app.config import settings

RESCUE_OUTCOMES: tuple[str, ...] = ("reattempt", "address_update", "prepaid")
RESCUE_WRITEBACK_ACTIONS: tuple[str, ...] = ("reattempt", "address", "payment_mode")
RESOLVED_STATUSES: frozenset[str] = frozenset({"resolved", "closed", "opted_out"})
OPEN_STATUSES: frozenset[str] = frozenset({"active", "needs_ops"})
WRITEBACK_STATUSES: tuple[str, ...] = ("succeeded", "rejected", "failed", "unknown", "pending")
EXCLUDED_OUTCOMES: tuple[str, ...] = ("superseded",)
# Midpoint of the INR 150-200 two-way freight a brand pays for every RTO (client brief).
RTO_COST_INR: float = 175.0

# Filters accepted by compute_metrics, mapped to the conversations column they constrain.
_EQUALITY_FILTERS: dict[str, str] = {
    "brand": "c.brand",
    "reason_code": "c.reason_code",
    "language": "c.language",
    "channel": "c.channel",
    "tenant": "c.tenant",
}


def compute_metrics(filters: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute the KPI snapshot for the conversations matching ``filters``.

    Supported filters (all optional, falsy values ignored): ``brand``,
    ``reason_code``, ``language``, ``channel``, ``tenant`` (exact match) and
    ``since`` / ``until`` (ISO-8601 bounds on ``created_at``, inclusive /
    exclusive). Unknown filter keys raise ``ValueError``.
    """
    where, params = _where(filters or {})
    rows = db.query(
        f"""SELECT c.id, c.status, c.mode, c.outcome, c.reason_code, c.language,
                   c.first_contact_at, c.resolved_at, c.llm_cost_usd, c.outbound_messages,
                   EXISTS(SELECT 1 FROM messages m
                          WHERE m.conversation_id = c.id AND m.sender = 'customer') AS has_customer_msg,
                   EXISTS(SELECT 1 FROM writebacks w
                          WHERE w.conversation_id = c.id AND w.status = 'succeeded'
                            AND w.action IN ({",".join("?" * len(RESCUE_WRITEBACK_ACTIONS))})) AS has_rescue_wb
            FROM conversations c {where}""",
        (*RESCUE_WRITEBACK_ACTIONS, *params),
    )
    flags = [_flags(r) for r in rows]

    totals = _summarise(flags)
    ttr = [f["ttr_minutes"] for f in flags if f["ttr_minutes"] is not None]
    llm_cost_inr = sum(float(r["llm_cost_usd"] or 0) for r in rows) * settings.usd_to_inr
    channel_cost_inr = sum(int(r["outbound_messages"] or 0) for r in rows) * settings.channel_cost_inr_per_message
    total_cost_inr = llm_cost_inr + channel_cost_inr
    rescued = totals["rescued"]

    return {
        "conversations": len(rows),
        **totals,
        "rto_confirmed": sum(1 for r in rows if r["outcome"] == "rto"),
        "opted_out": sum(1 for r in rows if r["status"] == "opted_out" or r["outcome"] == "opt_out"),
        "needs_ops": sum(1 for r in rows if r["status"] == "needs_ops"),
        "human_active": sum(1 for r in rows if r["mode"] == "human" and r["status"] in OPEN_STATUSES),
        "ops_queue": sum(1 for r in rows if r["status"] == "needs_ops"
                         or (r["mode"] == "human" and r["status"] in OPEN_STATUSES)),
        "median_time_to_resolve_minutes": _round(percentile(ttr, 50)),
        "p90_time_to_resolve_minutes": _round(percentile(ttr, 90)),
        "llm_cost_inr": round(llm_cost_inr, 2),
        "channel_cost_inr": round(channel_cost_inr, 2),
        "total_cost_inr": round(total_cost_inr, 2),
        "cost_per_rescued_inr": round(total_cost_inr / rescued, 2) if rescued else None,
        "est_rto_cost_avoided_inr": round(rescued * RTO_COST_INR, 2),
        "by_reason": _breakdown(flags, "reason_code"),
        "by_language": _breakdown(flags, "language"),
        "by_outcome": dict(sorted(Counter(r["outcome"] or "pending" for r in rows).items())),
        "writebacks": _writeback_counts(where, params),
        "generated_at": db.now_iso(),
    }


def percentile(values: Iterable[float], pct: float) -> float | None:
    """Linear-interpolated percentile (same as numpy's default); None for no data."""
    data = sorted(values)
    if not data:
        return None
    rank = (len(data) - 1) * pct / 100.0
    lo, hi = math.floor(rank), math.ceil(rank)
    return data[lo] + (data[hi] - data[lo]) * (rank - lo)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _where(filters: dict[str, Any]) -> tuple[str, list[Any]]:
    unknown = set(filters) - set(_EQUALITY_FILTERS) - {"since", "until"}
    if unknown:
        raise ValueError(f"unknown metrics filters: {sorted(unknown)}")
    clauses: list[str] = [f"COALESCE(c.outcome, '') NOT IN ({','.join('?' * len(EXCLUDED_OUTCOMES))})"]
    params: list[Any] = list(EXCLUDED_OUTCOMES)
    for key, column in _EQUALITY_FILTERS.items():
        if filters.get(key):
            clauses.append(f"{column} = ?")
            params.append(filters[key])
    if filters.get("since"):
        clauses.append("c.created_at >= ?")
        params.append(filters["since"])
    if filters.get("until"):
        clauses.append("c.created_at < ?")
        params.append(filters["until"])
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params


def _flags(row: dict[str, Any]) -> dict[str, Any]:
    contacted = int(row["outbound_messages"] or 0) > 0 or row["first_contact_at"] is not None
    resolved = row["status"] in RESOLVED_STATUSES
    ttr: float | None = None
    start, end = db.parse_iso(row["first_contact_at"]), db.parse_iso(row["resolved_at"])
    if resolved and start is not None and end is not None and end >= start:
        ttr = (end - start).total_seconds() / 60.0
    return {
        "reason_code": row["reason_code"] or "UNKNOWN",
        "language": row["language"] or "unknown",
        "contacted": contacted,
        "responded": bool(row["has_customer_msg"]),
        "resolved": resolved,
        "rescued": row["outcome"] in RESCUE_OUTCOMES and bool(row["has_rescue_wb"]),
        "ttr_minutes": ttr,
    }


def _summarise(flags: list[dict[str, Any]]) -> dict[str, Any]:
    contacted = sum(f["contacted"] for f in flags)
    rescued = sum(f["rescued"] for f in flags)
    return {
        "contacted": contacted,
        "responded": sum(f["responded"] for f in flags),
        "resolved": sum(f["resolved"] for f in flags),
        "rescued": rescued,
        "rescued_pct": round(100.0 * rescued / contacted, 1) if contacted else 0.0,
    }


def _breakdown(flags: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in flags:
        groups[f[key]].append(f)
    return {name: {"conversations": len(group), **_summarise(group)} for name, group in sorted(groups.items())}


def _writeback_counts(where: str, params: list[Any]) -> dict[str, int]:
    """Ledger rows by status, plus ``replayed``: write-backs the TMS (or a read-back) confirmed
    without a new booking, i.e. a lost response recovered through the idempotency key.

    app.writeback records these as ``WRITEBACK_SUCCEEDED`` timeline events with
    ``"tms_replay": true`` in the detail.
    """
    scope = f"SELECT c.id FROM conversations c {where}"
    if where:  # always true now (superseded conversations are excluded); kept for clarity
        wb_rows = db.query(
            f"SELECT status, COUNT(*) AS n FROM writebacks WHERE conversation_id IN ({scope}) GROUP BY status",
            tuple(params),
        )
        replay_scope, replay_params = f"AND conversation_id IN ({scope})", tuple(params)
    else:
        wb_rows = db.query("SELECT status, COUNT(*) AS n FROM writebacks GROUP BY status")
        replay_scope, replay_params = "", ()
    counts = {status: 0 for status in WRITEBACK_STATUSES}
    for r in wb_rows:
        counts[r["status"]] = int(r["n"])
    replayed = db.query_one(
        f"""SELECT COUNT(*) AS n FROM timeline_events
            WHERE type = 'WRITEBACK_SUCCEEDED' AND json_extract(detail_json, '$.tms_replay') = 1
              {replay_scope}""",
        replay_params,
    )
    counts["replayed"] = int(replayed["n"]) if replayed else 0
    return counts


def _round(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None
