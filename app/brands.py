"""Per-brand conversation policy (G2).

Each brand Dellivery ships for can tune how the agent talks to its customers:
tone (``friendly`` or ``formal``), which outcomes the agent may offer, which
reply languages are allowed, how many reminders to send and which ops number
to give out. The policy lives in ``config/brands.yaml`` (path from
``settings.brands_config_path``)::

    default:
      tone: friendly
      allowed_actions: [reattempt, address_update, prepaid, rto]
      languages: [en, hi, hinglish, ta]
      max_reminders: 1
      ops_contact: null
    brands:
      Wakefit:
        tone: formal
        allowed_actions: [reattempt, address_update, rto]

Every brand entry inherits any field it does not set from ``default``. Brand
names match case-insensitively. Brands that are not listed (and ``None``) get
the default policy, with the brand's own name as display name.

The file is read once and re-read only when its modification time changes, so
ops can edit the policy without a restart. A file that fails to parse or
validate is logged and ignored: the last good configuration stays in force
(or the built-in defaults, if nothing valid was ever loaded).
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field, replace
from typing import Any

import yaml

from app.config import settings

log = logging.getLogger(__name__)

ALL_ACTIONS: frozenset[str] = frozenset({"reattempt", "address_update", "prepaid", "rto"})
ALL_LANGUAGES: tuple[str, ...] = ("en", "hi", "hinglish", "ta")
TONES: frozenset[str] = frozenset({"friendly", "formal"})
DEFAULT_NAME = "default"


@dataclass
class BrandConfig:
    """Conversation policy for one brand.

    ``ops_contact`` of ``None`` means "use the global ``OPS_CONTACT``".
    ``languages`` lists the reply languages; a customer writing in any other
    language is answered in English.
    """

    name: str
    display_name: str
    tone: str = "friendly"
    allowed_actions: set[str] = field(default_factory=lambda: set(ALL_ACTIONS))
    languages: list[str] = field(default_factory=lambda: list(ALL_LANGUAGES))
    max_reminders: int = 1
    ops_contact: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation (sets become sorted lists)."""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "tone": self.tone,
            "allowed_actions": sorted(self.allowed_actions),
            "languages": list(self.languages),
            "max_reminders": self.max_reminders,
            "ops_contact": self.ops_contact,
        }


@dataclass(frozen=True)
class _Loaded:
    path: str
    mtime_ns: int | None
    default: BrandConfig
    brands: dict[str, BrandConfig]  # keyed by casefolded brand name


_BUILTIN_DEFAULT = BrandConfig(name=DEFAULT_NAME, display_name="Dellivery")
_state_lock = threading.Lock()
_state: _Loaded | None = None


def get_brand_config(brand: str | None) -> BrandConfig:
    """Policy for ``brand``; the default policy for unknown brands or ``None``.

    Always returns a fresh copy, so callers may mutate the result freely.
    """
    loaded = _current()
    key = (brand or "").strip()
    cfg = loaded.brands.get(key.casefold())
    if cfg is not None:
        return _copy(cfg)
    if not key:
        return _copy(loaded.default)
    return _copy(replace(loaded.default, name=key, display_name=key))


def all_brands() -> list[BrandConfig]:
    """Every configured brand (not including the default), sorted by display name."""
    loaded = _current()
    return sorted((_copy(c) for c in loaded.brands.values()), key=lambda c: c.display_name.casefold())


def default_brand_config() -> BrandConfig:
    """The policy applied to brands that are not configured."""
    return _copy(_current().default)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _copy(cfg: BrandConfig) -> BrandConfig:
    return replace(cfg, allowed_actions=set(cfg.allowed_actions), languages=list(cfg.languages))


def _mtime_ns(path: str) -> int | None:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _current() -> _Loaded:
    """Return the cached config, re-reading the file if its path or mtime changed."""
    global _state
    path = settings.brands_config_path
    mtime = _mtime_ns(path)
    state = _state
    if state is not None and state.path == path and state.mtime_ns == mtime:
        return state
    with _state_lock:
        state = _state
        if state is not None and state.path == path and state.mtime_ns == mtime:
            return state
        _state = _load(path, mtime, previous=state if state is not None and state.path == path else None)
        return _state


def _load(path: str, mtime: int | None, previous: _Loaded | None) -> _Loaded:
    if mtime is None:
        log.warning("brand config %s not found; using built-in defaults", path)
        return _Loaded(path=path, mtime_ns=None, default=_BUILTIN_DEFAULT, brands={})
    try:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        default, brands = _parse(raw)
    except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
        log.error("invalid brand config %s (%s); keeping the previous configuration", path, exc)
        if previous is not None:
            return replace(previous, mtime_ns=mtime)
        return _Loaded(path=path, mtime_ns=mtime, default=_BUILTIN_DEFAULT, brands={})
    log.info("loaded brand config for %d brands from %s", len(brands), path)
    return _Loaded(path=path, mtime_ns=mtime, default=default, brands=brands)


def _parse(raw: Any) -> tuple[BrandConfig, dict[str, BrandConfig]]:
    if not isinstance(raw, dict):
        raise ValueError("top level must be a mapping with 'default' and 'brands'")
    default_spec = raw.get(DEFAULT_NAME) or {}
    if not isinstance(default_spec, dict):
        raise ValueError("'default' must be a mapping")
    default = _build(DEFAULT_NAME, {"display_name": _BUILTIN_DEFAULT.display_name, **default_spec}, _BUILTIN_DEFAULT)
    entries = raw.get("brands") or {}
    if not isinstance(entries, dict):
        raise ValueError("'brands' must be a mapping of brand name to settings")
    brands: dict[str, BrandConfig] = {}
    for name, spec in entries.items():
        cfg = _build(str(name), spec or {}, default)
        key = cfg.name.casefold()
        if key in brands:
            raise ValueError(f"brand {name!r} is listed twice")
        brands[key] = cfg
    return default, brands


def _build(name: str, spec: Any, base: BrandConfig) -> BrandConfig:
    if not isinstance(spec, dict):
        raise ValueError(f"settings for {name!r} must be a mapping")
    unknown = set(spec) - {"display_name", "tone", "allowed_actions", "languages", "max_reminders", "ops_contact"}
    if unknown:
        raise ValueError(f"{name!r}: unknown keys {sorted(unknown)}")

    tone = str(spec.get("tone", base.tone)).strip().lower()
    if tone not in TONES:
        raise ValueError(f"{name!r}: tone must be one of {sorted(TONES)}")

    actions = set(spec.get("allowed_actions", base.allowed_actions))
    if not actions <= ALL_ACTIONS:
        raise ValueError(f"{name!r}: unknown actions {sorted(actions - ALL_ACTIONS)}")

    languages = [str(lang) for lang in spec.get("languages", base.languages)]
    if not set(languages) <= set(ALL_LANGUAGES):
        raise ValueError(f"{name!r}: unknown languages {sorted(set(languages) - set(ALL_LANGUAGES))}")
    if "en" not in languages:
        languages.append("en")  # English is the fallback reply language, so it is always allowed

    max_reminders = spec.get("max_reminders", base.max_reminders)
    if not isinstance(max_reminders, int) or isinstance(max_reminders, bool) or max_reminders < 0:
        raise ValueError(f"{name!r}: max_reminders must be a non-negative integer")

    ops_contact = spec.get("ops_contact", base.ops_contact)
    return BrandConfig(
        name=name,
        display_name=str(spec.get("display_name", name)),
        tone=tone,
        allowed_actions=actions,
        languages=languages,
        max_reminders=max_reminders,
        ops_contact=str(ops_contact) if ops_contact is not None else None,
    )
