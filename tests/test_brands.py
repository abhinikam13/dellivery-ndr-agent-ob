"""Brand policy loading (app/brands.py, ARCHITECTURE §6.6)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.brands import ALL_ACTIONS, ALL_LANGUAGES, BrandConfig, all_brands, get_brand_config
from app.config import ROOT_DIR, settings

DATA_BRANDS = {json.loads(line)["brand"] for line in (ROOT_DIR / "data" / "ndr_events.jsonl").open(encoding="utf-8")}


@pytest.fixture
def brand_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the loader at a temp YAML file; returns a writer that bumps the mtime."""
    path = tmp_path / "brands.yaml"
    monkeypatch.setattr(settings, "brands_config_path", str(path))
    counter = {"n": 0}

    def write(text: str) -> Path:
        path.write_text(text, encoding="utf-8")
        counter["n"] += 1
        stamp = 1_700_000_000 + counter["n"]
        os.utime(path, (stamp, stamp))  # guarantee a new mtime even on coarse filesystems
        return path

    return write


def test_shipped_config_covers_every_brand_in_the_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "brands_config_path", str(ROOT_DIR / "config" / "brands.yaml"))
    configured = {b.name for b in all_brands()}
    assert DATA_BRANDS <= configured
    for b in all_brands():
        # The brief lets every COD customer switch to prepaid; no brand restricts the four outcomes.
        assert b.allowed_actions == {"reattempt", "address_update", "prepaid", "rto"}
        assert "en" in b.languages
        assert b.tone in {"friendly", "formal"}
    assert any(b.tone == "formal" for b in all_brands())


def test_unknown_brand_gets_default_policy_with_its_own_name(brand_file) -> None:
    brand_file("default:\n  tone: friendly\nbrands:\n  Plum: {tone: formal}\n")
    cfg = get_brand_config("Brand New Co")
    assert cfg == BrandConfig(name="Brand New Co", display_name="Brand New Co")
    assert get_brand_config(None).name == "default"
    assert get_brand_config("").display_name == "Dellivery"


def test_brands_inherit_unset_fields_from_default_and_match_case_insensitively(brand_file) -> None:
    brand_file(
        "default:\n"
        "  tone: formal\n"
        "  max_reminders: 2\n"
        "  ops_contact: '1800-000'\n"
        "brands:\n"
        "  Wakefit:\n"
        "    display_name: Wakefit Home\n"
        "    allowed_actions: [reattempt, rto]\n"
        "    languages: [hi, ta]\n"
    )
    cfg = get_brand_config("  WAKEFIT ")
    assert cfg.name == "Wakefit"
    assert cfg.display_name == "Wakefit Home"
    assert cfg.tone == "formal"
    assert cfg.max_reminders == 2
    assert cfg.ops_contact == "1800-000"
    assert cfg.allowed_actions == {"reattempt", "rto"}
    assert cfg.languages == ["hi", "ta", "en"]  # English is always the fallback


def test_missing_file_falls_back_to_builtin_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "brands_config_path", str(tmp_path / "absent.yaml"))
    assert all_brands() == []
    cfg = get_brand_config("boAt")
    assert cfg.allowed_actions == set(ALL_ACTIONS)
    assert cfg.languages == list(ALL_LANGUAGES)


def test_reloads_when_the_file_changes(brand_file) -> None:
    brand_file("brands:\n  Snitch: {tone: friendly}\n")
    assert get_brand_config("Snitch").tone == "friendly"
    brand_file("brands:\n  Snitch: {tone: formal}\n")
    assert get_brand_config("Snitch").tone == "formal"


def test_invalid_edit_keeps_the_last_good_config(brand_file, caplog: pytest.LogCaptureFixture) -> None:
    brand_file("brands:\n  Snitch: {tone: formal}\n")
    assert get_brand_config("Snitch").tone == "formal"
    brand_file("brands:\n  Snitch: {tone: shouty}\n")
    assert get_brand_config("Snitch").tone == "formal"
    assert "invalid brand config" in caplog.text
    brand_file("brands: [not, a, mapping]\n")
    assert get_brand_config("Snitch").tone == "formal"


@pytest.mark.parametrize("bad", [
    "brands:\n  X: {allowed_actions: [refund]}\n",
    "brands:\n  X: {languages: [fr]}\n",
    "brands:\n  X: {max_reminders: -1}\n",
    "brands:\n  X: {colour: red}\n",
    "brands:\n  X: {}\n  x: {}\n",
    "default: [1]\n",
])
def test_invalid_configs_are_rejected(brand_file, bad: str) -> None:
    brand_file(bad)
    assert all_brands() == []  # nothing valid was ever loaded from this path → built-in defaults


def test_returned_configs_are_copies(brand_file) -> None:
    brand_file("brands:\n  Plum: {}\n")
    get_brand_config("Plum").allowed_actions.clear()
    assert get_brand_config("Plum").allowed_actions == set(ALL_ACTIONS)


def test_to_dict_is_json_serialisable(brand_file) -> None:
    brand_file("brands:\n  Plum: {allowed_actions: [rto, reattempt]}\n")
    d = get_brand_config("Plum").to_dict()
    assert d["allowed_actions"] == ["reattempt", "rto"]
    json.dumps(d)
