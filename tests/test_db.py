"""Persistence-layer behaviour other modules rely on: the per-tenant suppression list."""
from __future__ import annotations

import sqlite3

from app import db


def test_optout_is_scoped_to_the_tenant(tmp_path) -> None:
    db.init_db(str(tmp_path / "a.db"))
    db.add_optout("+91 90000 00001", "DLVA1", "tenant_a")

    assert db.is_opted_out("9000000001", "tenant_a")
    # The sandbox gives every API key its own copy of the same customers: another tenant may still write.
    assert not db.is_opted_out("9000000001", "tenant_b")

    db.add_optout("9000000001", "DLVB1", "tenant_b")
    db.add_optout("9000000001", "DLVB2", "tenant_b")  # idempotent
    assert db.is_opted_out("9000000001", "tenant_b")
    assert len(db.query("SELECT * FROM optouts")) == 2


def test_unknown_phone_is_never_opted_out(tmp_path) -> None:
    db.init_db(str(tmp_path / "b.db"))
    assert not db.is_opted_out(None, "tenant_a")
    assert not db.is_opted_out("", "tenant_a")


def test_pre_tenant_optouts_table_is_migrated(tmp_path) -> None:
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE optouts (phone_hash TEXT PRIMARY KEY, awb TEXT, tenant TEXT, created_at TEXT NOT NULL)")
    old.execute("INSERT INTO optouts VALUES (?,?,?,?)",
                (db.phone_hash("9000000001"), "DLVOLD", "tenant_a", "2026-12-20T00:00:00Z"))
    old.commit()
    old.close()

    db.init_db(str(path))

    assert db.is_opted_out("9000000001", "tenant_a")
    db.add_optout("9000000001", "DLVNEW", "tenant_b")
    assert db.is_opted_out("9000000001", "tenant_b")
