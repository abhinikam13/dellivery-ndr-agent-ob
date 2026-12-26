"""Runtime configuration, read once from environment variables.

Every knob the service has lives here so the deployment can be tuned without
code changes. See `.env.example` for documentation of each variable.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _str(name: str, default: str = "") -> str:
    """A text setting without the stray spaces, newlines or quotes a dashboard paste can leave."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().strip("'\"").strip()


def _phone(name: str) -> str:
    """A phone number in E.164 form: "+91 98765-43210" -> "+919876543210", "0091..." -> "+91..."."""
    number = re.sub(r"[\s\-().]", "", _str(name))
    return "+" + number[2:] if number.startswith("00") else number


def _base_url(name: str, default: str) -> str:
    """This service's public origin: no trailing slash, and no "/console" pasted from the address bar."""
    url = _str(name, default).rstrip("/")
    return url[: -len("/console")].rstrip("/") if url.lower().endswith("/console") else url


@dataclass
class Settings:
    # --- TMS -----------------------------------------------------------------
    tms_base_url: str = field(default_factory=lambda: os.getenv("TMS_BASE_URL", "https://d2fx6o52qv8n2b.cloudfront.net").rstrip("/"))
    # Default tenant key used by the poller / ops console. Eval hooks pass their own key.
    tms_api_key: str = field(default_factory=lambda: os.getenv("TMS_API_KEY", ""))
    # Our own budget per sliding minute per key. The TMS allows 30; 24 leaves headroom for other
    # users of the same key (graders share theirs with us).
    tms_rate_limit_per_min: int = field(default_factory=lambda: _int("TMS_RATE_LIMIT_PER_MIN", 24))
    tms_max_retries: int = field(default_factory=lambda: _int("TMS_MAX_RETRIES", 6))
    tms_timeout_seconds: float = field(default_factory=lambda: _float("TMS_TIMEOUT_SECONDS", 10.0))
    # Hard ceiling on one logical TMS call including all retries and rate-limit waits.
    tms_call_deadline_seconds: float = field(default_factory=lambda: _float("TMS_CALL_DEADLINE_SECONDS", 60.0))
    # All TMS work for one customer message (pre-check, write, read-back) must finish within this,
    # so the reply reaches the customer (and a grader's HTTP client) in bounded time.
    tms_turn_budget_seconds: float = field(default_factory=lambda: _float("TMS_TURN_BUDGET_SECONDS", 25.0))
    tms_backoff_base_seconds: float = field(default_factory=lambda: _float("TMS_BACKOFF_BASE_SECONDS", 0.5))
    tms_backoff_cap_seconds: float = field(default_factory=lambda: _float("TMS_BACKOFF_CAP_SECONDS", 8.0))

    # --- Ingestion -----------------------------------------------------------
    poll_enabled: bool = field(default_factory=lambda: _bool("POLL_ENABLED", False))
    poll_interval_seconds: int = field(default_factory=lambda: _int("POLL_INTERVAL_SECONDS", 120))
    # Max pages fetched per poll cycle (50 NDRs each) so polling never starves write-backs.
    poll_max_pages: int = field(default_factory=lambda: _int("POLL_MAX_PAGES", 4))
    auto_contact: bool = field(default_factory=lambda: _bool("AUTO_CONTACT", True))
    # Shared secret the TMS webhook must present (header X-Webhook-Secret or ?secret=). Empty = not checked;
    # the NDR is re-read from the TMS either way, so a forged body can never start a conversation.
    webhook_secret: str = field(default_factory=lambda: os.getenv("WEBHOOK_SECRET", ""))
    public_base_url: str = field(default_factory=lambda: _base_url("PUBLIC_BASE_URL", "http://localhost:8000"))

    # --- Conversation policy ---------------------------------------------------
    reminder_after_seconds: int = field(default_factory=lambda: _int("REMINDER_AFTER_SECONDS", 30 * 60))
    handoff_after_reminder_seconds: int = field(default_factory=lambda: _int("HANDOFF_AFTER_REMINDER_SECONDS", 30 * 60))
    scheduler_tick_seconds: int = field(default_factory=lambda: _int("SCHEDULER_TICK_SECONDS", 30))
    ops_contact: str = field(default_factory=lambda: os.getenv("OPS_CONTACT", "1800-266-0000"))

    # --- LLM -----------------------------------------------------------------
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-opus-5-5"))
    # "auto" = enabled iff ANTHROPIC_API_KEY is set.
    llm_mode: str = field(default_factory=lambda: os.getenv("LLM_MODE", "auto").lower())
    # USD per million tokens, used for the cost-per-rescued-shipment metric.
    llm_input_usd_per_mtok: float = field(default_factory=lambda: _float("LLM_INPUT_USD_PER_MTOK", 4.0))
    llm_output_usd_per_mtok: float = field(default_factory=lambda: _float("LLM_OUTPUT_USD_PER_MTOK", 20.0))
    usd_to_inr: float = field(default_factory=lambda: _float("USD_TO_INR", 85.0))
    # Channel cost per outbound message (WhatsApp utility template ~ INR 0.12).
    channel_cost_inr_per_message: float = field(default_factory=lambda: _float("CHANNEL_COST_INR_PER_MESSAGE", 0.12))

    # --- App -----------------------------------------------------------------
    database_path: str = field(default_factory=lambda: os.getenv("DATABASE_PATH", str(ROOT_DIR / "data" / "app.db")))
    eval_hooks_enabled: bool = field(default_factory=lambda: _bool("EVAL_HOOKS_ENABLED", False))
    # Optional shared secret for the ops console + ops API (HTTP header X-Ops-Token or ?token=).
    ops_token: str = field(default_factory=lambda: os.getenv("OPS_TOKEN", ""))
    brands_config_path: str = field(default_factory=lambda: os.getenv("BRANDS_CONFIG_PATH", str(ROOT_DIR / "config" / "brands.yaml")))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # --- Voice (bonus) -------------------------------------------------------
    twilio_account_sid: str = field(default_factory=lambda: _str("TWILIO_ACCOUNT_SID"))
    twilio_auth_token: str = field(default_factory=lambda: _str("TWILIO_AUTH_TOKEN"))
    twilio_from_number: str = field(default_factory=lambda: _phone("TWILIO_FROM_NUMBER"))
    # Sandbox phones are fake; every call is routed to this verified number in demos.
    voice_demo_to_number: str = field(default_factory=lambda: _phone("VOICE_DEMO_TO_NUMBER"))
    voice_enabled: bool = field(default_factory=lambda: _bool("VOICE_ENABLED", False))
    # At most this many calls are placed per rolling hour (console and automatic calls together), so a
    # public demo login cannot ring the demo phone over and over or use up the Twilio credit. 0 = no limit.
    voice_max_calls_per_hour: int = field(default_factory=lambda: _int("VOICE_MAX_CALLS_PER_HOUR", 5))

    @property
    def llm_enabled(self) -> bool:
        if self.llm_mode == "off":
            return False
        if self.llm_mode == "on":
            return True
        return bool(self.anthropic_api_key)


settings = Settings()


def reload_settings() -> Settings:
    """Re-read the environment (used by tests that monkeypatch env vars)."""
    global settings
    new = Settings()
    settings.__dict__.update(new.__dict__)
    return settings
