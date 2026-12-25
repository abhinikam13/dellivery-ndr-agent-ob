"""SQLite persistence layer.

One file, WAL mode, a process-wide lock around writes. SQLite is plenty for a
pilot (thousands of conversations/day) and keeps deployment to a single
container. All timestamps are ISO-8601 UTC strings ("...Z").

Every function here is synchronous and fast; async callers just call them
directly (each call is a short local disk operation).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import settings

IST = timezone(timedelta(hours=5, minutes=30))

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None
_conn_path: str | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    tenant      TEXT PRIMARY KEY,          -- sha256(api_key)[:12]; never log the raw key
    api_key     TEXT NOT NULL,
    name        TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ndrs (
    ndr_id             TEXT PRIMARY KEY,
    awb                TEXT NOT NULL,
    tenant             TEXT NOT NULL,
    brand              TEXT,
    reason_code        TEXT,
    courier_remark     TEXT,
    attempt_no         INTEGER,
    attempted_at       TEXT,
    payment_mode       TEXT,
    cod_amount         REAL,
    customer_name      TEXT,
    phone              TEXT,
    preferred_language TEXT,
    address_json       TEXT,
    items_json         TEXT,
    raw_json           TEXT,
    source             TEXT,               -- poll | webhook | eval | sandbox | manual
    ingested_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_ndrs_awb ON ndrs(awb);

CREATE TABLE IF NOT EXISTS conversations (
    id                   TEXT PRIMARY KEY,
    ndr_id               TEXT,
    awb                  TEXT NOT NULL,
    tenant               TEXT NOT NULL,
    brand                TEXT,
    reason_code          TEXT,
    channel              TEXT DEFAULT 'web',   -- web | eval | voice
    language             TEXT DEFAULT 'en',    -- en | hi | hinglish | ta
    state                TEXT DEFAULT 'GREETED',
    slots_json           TEXT DEFAULT '{}',
    status               TEXT DEFAULT 'active', -- active | resolved | closed | opted_out | needs_ops | failed
    mode                 TEXT DEFAULT 'bot',    -- bot | human
    assigned_to          TEXT,
    outcome              TEXT,                  -- reattempt | address_update | prepaid | rto | opt_out | closed_abuse | no_reply | ...
    outcome_json         TEXT,
    reminder_count       INTEGER DEFAULT 0,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL,
    first_contact_at     TEXT,
    last_customer_msg_at TEXT,
    last_bot_msg_at      TEXT,
    reminder_sent_at     TEXT,
    resolved_at          TEXT,
    llm_calls            INTEGER DEFAULT 0,
    llm_input_tokens     INTEGER DEFAULT 0,
    llm_output_tokens    INTEGER DEFAULT 0,
    llm_cost_usd         REAL DEFAULT 0,
    outbound_messages    INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_conv_awb ON conversations(awb);
CREATE INDEX IF NOT EXISTS ix_conv_status ON conversations(status);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    sender          TEXT NOT NULL,      -- customer | bot | agent | system
    text            TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    meta_json       TEXT
);
CREATE INDEX IF NOT EXISTS ix_msg_conv ON messages(conversation_id, id);

CREATE TABLE IF NOT EXISTS timeline_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    awb             TEXT NOT NULL,
    tenant          TEXT,               -- every grader key gets the same AWBs: views filter by tenant
    conversation_id TEXT,
    type            TEXT NOT NULL,
    detail_json     TEXT,
    actor           TEXT,               -- system | bot | agent:<name> | customer | tms
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_tl_awb ON timeline_events(awb, id);
CREATE INDEX IF NOT EXISTS ix_tl_conv ON timeline_events(conversation_id, id);

CREATE TABLE IF NOT EXISTS writebacks (
    idempotency_key TEXT PRIMARY KEY,
    awb             TEXT NOT NULL,
    tenant          TEXT NOT NULL,
    conversation_id TEXT,
    action          TEXT NOT NULL,      -- reattempt | address | payment_mode | rto | opt_out
    payload_json    TEXT NOT NULL,
    status          TEXT NOT NULL,      -- pending | succeeded | rejected | failed | unknown
    attempts        INTEGER DEFAULT 0,
    last_error      TEXT,
    response_json   TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_wb_awb ON writebacks(awb);

-- Suppression list, per tenant: every TMS API key is a separate client environment
-- (the sandbox even gives each key its own copy of the same customers).
CREATE TABLE IF NOT EXISTS optouts (
    tenant      TEXT NOT NULL,
    phone_hash  TEXT NOT NULL,
    awb         TEXT,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (tenant, phone_hash)
);

CREATE TABLE IF NOT EXISTS kv (
    k TEXT PRIMARY KEY,
    v TEXT
);
"""


# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------

def _connect(path: str) -> sqlite3.Connection:
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db(path: str | None = None) -> None:
    """Open (or re-open) the database and create tables. Safe to call repeatedly.

    Tests call `init_db(":memory:")` or a tmp path to get an isolated database.
    """
    global _conn, _conn_path
    path = path or settings.database_path
    with _lock:
        if _conn is not None and _conn_path == path and path != ":memory:":
            return
        if _conn is not None:
            try:
                _conn.close()
            except Exception:
                pass
        _conn = _connect(path)
        _conn_path = path
        _migrate_optouts(_conn)
        _migrate_timeline_tenant(_conn)
        _conn.executescript(SCHEMA)


def _migrate_optouts(c: sqlite3.Connection) -> None:
    """Rebuild a pre-tenant `optouts` table (phone_hash-only primary key) as the per-tenant one."""
    cols = {row["name"]: row["pk"] for row in c.execute("PRAGMA table_info(optouts)")}
    if not cols or cols.get("tenant"):
        return
    c.executescript(
        """ALTER TABLE optouts RENAME TO optouts_old;
           CREATE TABLE optouts (tenant TEXT NOT NULL, phone_hash TEXT NOT NULL, awb TEXT,
                                 created_at TEXT NOT NULL, PRIMARY KEY (tenant, phone_hash));
           INSERT OR IGNORE INTO optouts(tenant, phone_hash, awb, created_at)
               SELECT COALESCE(tenant, ''), phone_hash, awb, created_at FROM optouts_old;
           DROP TABLE optouts_old;"""
    )


def _migrate_timeline_tenant(c: sqlite3.Connection) -> None:
    """Add `timeline_events.tenant` to an older database and fill it from the conversations."""
    cols = {row["name"] for row in c.execute("PRAGMA table_info(timeline_events)")}
    if not cols or "tenant" in cols:
        return
    c.executescript(
        """ALTER TABLE timeline_events ADD COLUMN tenant TEXT;
           UPDATE timeline_events SET tenant = (SELECT tenant FROM conversations c
                                                WHERE c.id = timeline_events.conversation_id)
           WHERE tenant IS NULL AND conversation_id IS NOT NULL;"""
    )


def conn() -> sqlite3.Connection:
    if _conn is None:
        init_db()
    assert _conn is not None
    return _conn


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """BEGIN IMMEDIATE ... COMMIT under the process lock."""
    with _lock:
        c = conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
            c.execute("COMMIT")
        except Exception:
            c.execute("ROLLBACK")
            raise


def execute(sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
    with _lock:
        return conn().execute(sql, params)


def query(sql: str, params: tuple | dict = ()) -> list[dict]:
    with _lock:
        return [dict(r) for r in conn().execute(sql, params).fetchall()]


def query_one(sql: str, params: tuple | dict = ()) -> dict | None:
    with _lock:
        row = conn().execute(sql, params).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_iso() -> str:
    return now_utc().isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def ist_now() -> datetime:
    return now_utc().astimezone(IST)


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


def loads(s: str | None, default: Any = None) -> Any:
    if s in (None, ""):
        return default
    return json.loads(s)


def tenant_of(api_key: str) -> str:
    """Stable, non-reversible tenant id derived from a TMS API key."""
    return hashlib.sha256(api_key.encode()).hexdigest()[:12]


def phone_hash(phone: str | None) -> str | None:
    if not phone:
        return None
    digits = "".join(ch for ch in phone if ch.isdigit())[-10:]
    return hashlib.sha256(("dlv-optout:" + digits).encode()).hexdigest()


def new_id(prefix: str = "conv") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


# ---------------------------------------------------------------------------
# Tenants
# ---------------------------------------------------------------------------

def register_tenant(api_key: str, name: str | None = None) -> str:
    tenant = tenant_of(api_key)
    execute(
        "INSERT OR IGNORE INTO tenants(tenant, api_key, name, created_at) VALUES (?,?,?,?)",
        (tenant, api_key, name, now_iso()),
    )
    return tenant


def api_key_for_tenant(tenant: str) -> str | None:
    row = query_one("SELECT api_key FROM tenants WHERE tenant=?", (tenant,))
    return row["api_key"] if row else None


# ---------------------------------------------------------------------------
# NDRs
# ---------------------------------------------------------------------------

def upsert_ndr(ndr: dict, tenant: str, source: str) -> bool:
    """Insert an NDR event. Returns True if it was new, False if already known."""
    cust = ndr.get("customer") or {}
    cur = execute(
        """INSERT OR IGNORE INTO ndrs(ndr_id, awb, tenant, brand, reason_code, courier_remark,
               attempt_no, attempted_at, payment_mode, cod_amount, customer_name, phone,
               preferred_language, address_json, items_json, raw_json, source, ingested_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            ndr["ndr_id"], ndr["awb"], tenant, ndr.get("brand"), ndr.get("reason_code"),
            ndr.get("courier_remark"), ndr.get("attempt_no"), ndr.get("attempted_at"),
            ndr.get("payment_mode"), ndr.get("cod_amount"), cust.get("name"), cust.get("phone"),
            cust.get("preferred_language"), dumps(ndr.get("address") or {}),
            dumps(ndr.get("items") or []), dumps(ndr), source, now_iso(),
        ),
    )
    return cur.rowcount == 1


def get_ndr(ndr_id: str) -> dict | None:
    row = query_one("SELECT * FROM ndrs WHERE ndr_id=?", (ndr_id,))
    return _hydrate_ndr(row)


def get_ndr_by_awb(awb: str, tenant: str | None = None) -> dict | None:
    if tenant:
        row = query_one("SELECT * FROM ndrs WHERE awb=? AND tenant=? ORDER BY ingested_at DESC LIMIT 1", (awb, tenant))
    else:
        row = query_one("SELECT * FROM ndrs WHERE awb=? ORDER BY ingested_at DESC LIMIT 1", (awb,))
    return _hydrate_ndr(row)


def _hydrate_ndr(row: dict | None) -> dict | None:
    if not row:
        return None
    row["address"] = loads(row.pop("address_json"), {})
    row["items"] = loads(row.pop("items_json"), [])
    row["raw"] = loads(row.pop("raw_json"), {})
    return row


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------

_CONV_JSON_FIELDS = {"slots": "slots_json", "outcome_detail": "outcome_json"}


def create_conversation(*, ndr: dict, tenant: str, channel: str, language: str) -> dict:
    cid = new_id("conv")
    ts = now_iso()
    execute(
        """INSERT INTO conversations(id, ndr_id, awb, tenant, brand, reason_code, channel, language,
               state, slots_json, status, mode, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,'GREETED','{}','active','bot',?,?)""",
        (cid, ndr.get("ndr_id"), ndr["awb"], tenant, ndr.get("brand"), ndr.get("reason_code"),
         channel, language, ts, ts),
    )
    return get_conversation(cid)  # type: ignore[return-value]


def get_conversation(conv_id: str) -> dict | None:
    row = query_one("SELECT * FROM conversations WHERE id=?", (conv_id,))
    return _hydrate_conv(row)


def find_active_conversation(awb: str, tenant: str) -> dict | None:
    row = query_one(
        "SELECT * FROM conversations WHERE awb=? AND tenant=? AND status IN ('active','needs_ops') "
        "ORDER BY created_at DESC LIMIT 1",
        (awb, tenant),
    )
    return _hydrate_conv(row)


def _hydrate_conv(row: dict | None) -> dict | None:
    if not row:
        return None
    row["slots"] = loads(row.pop("slots_json"), {})
    row["outcome_detail"] = loads(row.pop("outcome_json"), None)
    return row


def update_conversation(conv_id: str, **fields: Any) -> dict:
    """Update columns. `slots=` and `outcome_detail=` are JSON-encoded automatically."""
    if not fields:
        return get_conversation(conv_id)  # type: ignore[return-value]
    cols, vals = [], []
    for k, v in fields.items():
        col = _CONV_JSON_FIELDS.get(k, k)
        if col in _CONV_JSON_FIELDS.values():
            v = dumps(v) if v is not None else None
        cols.append(f"{col}=?")
        vals.append(v)
    cols.append("updated_at=?")
    vals.append(now_iso())
    vals.append(conv_id)
    execute(f"UPDATE conversations SET {', '.join(cols)} WHERE id=?", tuple(vals))
    return get_conversation(conv_id)  # type: ignore[return-value]


def add_llm_usage(conv_id: str, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
    execute(
        """UPDATE conversations SET llm_calls=llm_calls+1, llm_input_tokens=llm_input_tokens+?,
               llm_output_tokens=llm_output_tokens+?, llm_cost_usd=llm_cost_usd+? WHERE id=?""",
        (input_tokens, output_tokens, cost_usd, conv_id),
    )


def list_conversations(*, status: str | None = None, mode: str | None = None, brand: str | None = None,
                       reason_code: str | None = None, language: str | None = None,
                       outcome: str | None = None, q: str | None = None,
                       limit: int = 100, offset: int = 0) -> list[dict]:
    where, params = [], []
    for col, val in (("status", status), ("mode", mode), ("brand", brand),
                     ("reason_code", reason_code), ("language", language), ("outcome", outcome)):
        if val:
            where.append(f"{col}=?")
            params.append(val)
    if q:
        where.append("(awb LIKE ? OR id LIKE ?)")
        params += [f"%{q}%", f"%{q}%"]
    sql = "SELECT * FROM conversations"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY updated_at DESC LIMIT ? OFFSET ?"
    params += [limit, offset]
    return [_hydrate_conv(r) for r in query(sql, tuple(params))]  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

def add_message(conv_id: str, sender: str, text: str, meta: dict | None = None) -> dict:
    ts = now_iso()
    cur = execute(
        "INSERT INTO messages(conversation_id, sender, text, created_at, meta_json) VALUES (?,?,?,?,?)",
        (conv_id, sender, text, ts, dumps(meta) if meta else None),
    )
    if sender in ("bot", "agent"):
        execute(
            "UPDATE conversations SET outbound_messages=outbound_messages+1, last_bot_msg_at=?, updated_at=?, "
            "first_contact_at=COALESCE(first_contact_at, ?) WHERE id=?",
            (ts, ts, ts, conv_id),
        )
    elif sender == "customer":
        execute("UPDATE conversations SET last_customer_msg_at=?, updated_at=? WHERE id=?", (ts, ts, conv_id))
    return {"id": cur.lastrowid, "conversation_id": conv_id, "sender": sender, "text": text,
            "created_at": ts, "meta": meta}


def list_messages(conv_id: str, after_id: int = 0) -> list[dict]:
    rows = query("SELECT * FROM messages WHERE conversation_id=? AND id>? ORDER BY id", (conv_id, after_id))
    for r in rows:
        r["meta"] = loads(r.pop("meta_json"), None)
    return rows


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------

def add_timeline(awb: str, type_: str, detail: dict | None = None, *, conversation_id: str | None = None,
                 actor: str = "system", tenant: str | None = None) -> dict:
    """Record a timeline event. `tenant` defaults to the conversation's tenant."""
    ts = now_iso()
    if tenant is None and conversation_id:
        row = query_one("SELECT tenant FROM conversations WHERE id=?", (conversation_id,))
        tenant = row["tenant"] if row else None
    cur = execute(
        "INSERT INTO timeline_events(awb, tenant, conversation_id, type, detail_json, actor, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (awb, tenant, conversation_id, type_, dumps(detail or {}), actor, ts),
    )
    return {"id": cur.lastrowid, "awb": awb, "tenant": tenant, "conversation_id": conversation_id, "type": type_,
            "detail": detail or {}, "actor": actor, "created_at": ts}


def list_timeline(*, awb: str | None = None, conversation_id: str | None = None,
                  tenant: str | None = None) -> list[dict]:
    """Events for a shipment (optionally one tenant's only) or for one conversation, oldest first."""
    if awb and tenant:
        rows = query("SELECT * FROM timeline_events WHERE awb=? AND tenant=? ORDER BY id", (awb, tenant))
    elif awb:
        rows = query("SELECT * FROM timeline_events WHERE awb=? ORDER BY id", (awb,))
    else:
        rows = query("SELECT * FROM timeline_events WHERE conversation_id=? ORDER BY id", (conversation_id,))
    for r in rows:
        r["detail"] = loads(r.pop("detail_json"), {})
    return rows


# ---------------------------------------------------------------------------
# Write-back ledger (local mirror of every TMS write, keyed by idempotency key)
# ---------------------------------------------------------------------------

def get_writeback(key: str) -> dict | None:
    row = query_one("SELECT * FROM writebacks WHERE idempotency_key=?", (key,))
    if row:
        row["payload"] = loads(row.pop("payload_json"), {})
        row["response"] = loads(row.pop("response_json"), None)
    return row


def upsert_writeback(key: str, *, awb: str, tenant: str, conversation_id: str | None, action: str,
                     payload: dict, status: str, attempts_inc: int = 0, last_error: str | None = None,
                     response: dict | None = None) -> dict:
    ts = now_iso()
    execute(
        """INSERT INTO writebacks(idempotency_key, awb, tenant, conversation_id, action, payload_json, status,
               attempts, last_error, response_json, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(idempotency_key) DO UPDATE SET status=excluded.status,
               attempts=writebacks.attempts+?, last_error=excluded.last_error,
               response_json=COALESCE(excluded.response_json, writebacks.response_json),
               updated_at=excluded.updated_at""",
        (key, awb, tenant, conversation_id, action, dumps(payload), status, attempts_inc, last_error,
         dumps(response) if response is not None else None, ts, ts, attempts_inc),
    )
    return get_writeback(key)  # type: ignore[return-value]


def list_writebacks(*, awb: str | None = None, conversation_id: str | None = None,
                    tenant: str | None = None) -> list[dict]:
    if awb and tenant:
        rows = query("SELECT * FROM writebacks WHERE awb=? AND tenant=? ORDER BY created_at", (awb, tenant))
    elif awb:
        rows = query("SELECT * FROM writebacks WHERE awb=? ORDER BY created_at", (awb,))
    else:
        rows = query("SELECT * FROM writebacks WHERE conversation_id=? ORDER BY created_at", (conversation_id,))
    for r in rows:
        r["payload"] = loads(r.pop("payload_json"), {})
        r["response"] = loads(r.pop("response_json"), None)
    return rows


# ---------------------------------------------------------------------------
# Opt-outs (local suppression list, checked before ANY outbound message)
# ---------------------------------------------------------------------------

def add_optout(phone: str | None, awb: str, tenant: str) -> None:
    """Put a customer on the tenant's suppression list (idempotent)."""
    h = phone_hash(phone)
    if h:
        execute("INSERT OR IGNORE INTO optouts(tenant, phone_hash, awb, created_at) VALUES (?,?,?,?)",
                (tenant, h, awb, now_iso()))


def is_opted_out(phone: str | None, tenant: str) -> bool:
    """True if this customer opted out with this tenant (any of its shipments)."""
    h = phone_hash(phone)
    return bool(h and query_one("SELECT 1 AS x FROM optouts WHERE tenant=? AND phone_hash=?", (tenant, h)))


def get_optout(phone: str | None, tenant: str) -> dict | None:
    """Where and when this customer opted out: {"awb", "created_at"}, or None."""
    h = phone_hash(phone)
    if not h:
        return None
    return query_one("SELECT awb, created_at FROM optouts WHERE tenant=? AND phone_hash=?", (tenant, h))


# ---------------------------------------------------------------------------
# Key/value (poller cursors etc.)
# ---------------------------------------------------------------------------

def kv_get(k: str, default: str | None = None) -> str | None:
    row = query_one("SELECT v FROM kv WHERE k=?", (k,))
    return row["v"] if row else default


def kv_set(k: str, v: str) -> None:
    execute("INSERT INTO kv(k, v) VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, v))
