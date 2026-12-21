"""PII masking for LLM prompts and redaction for logs (ARCHITECTURE §6.3, §4.4.3).

Legal requirement: no customer phone numbers or addresses in third-party AI
logs. ``mask`` swaps PII for numbered placeholders before any LLM call and
returns the mapping so the LLM's answer can be restored locally with
``unmask``. ``redact`` is the irreversible variant used on log records.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import Any

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Indian mobile: optional +91 / 91 / 0 prefix, 10 digits starting 6-9, optional single spaces/hyphens.
_PHONE = re.compile(r"(?<![\d+])(?:\+?91[\s-]?|0)?[6-9](?:[\s-]?\d){9}(?!\d)")
_PIN = re.compile(r"(?<!\d)\d{5,6}(?!\d)")
_DIGITS = re.compile(r"\d+(?:[/-]\d+)*")
# Times and day counts are not PII and the LLM needs them to pick a slot or date.
_KEEP = re.compile(
    r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.|baje|o'?clock)(?![a-z])|\b\d{1,2}(?=\s*(?:days?|din)\b)"
    r"|\d{1,2}(?=\s*(?:बजे|மணி|दिन))",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(r"<(?:PHONE|PIN|NUM|EMAIL|NAME)_\d+>")

_API_KEY = re.compile(r"\b(?:tms_[0-9a-fA-F]{6,}|sk-ant-[\w-]+)|(?<=Bearer )[\w.~+/=-]{8,}")
_HOUSE_NO = re.compile(r"(?:\b(?:flat|house|h\.?\s?no\.?|plot|door|no\.)|#)\s*[A-Za-z]?-?\d+[A-Za-z]?"
                       r"|\b[A-Za-z]-\d{1,4}\b", re.IGNORECASE)
# Digits touching letters or hyphens (AWBs, ids, ISO dates) are not redacted.
_LONG_DIGITS = re.compile(r"(?<![A-Za-z0-9-])\d{4,}(?![A-Za-z0-9-])")


class _Masker:
    """Assigns stable numbered placeholders per kind within one ``mask`` call."""

    def __init__(self) -> None:
        self.mapping: dict[str, str] = {}
        self._by_value: dict[tuple[str, str], str] = {}
        self._counts: dict[str, int] = {}

    def token(self, kind: str, value: str) -> str:
        key = (kind, value.lower() if kind == "NAME" else value)
        if key not in self._by_value:
            self._counts[kind] = self._counts.get(kind, 0) + 1
            placeholder = f"<{kind}_{self._counts[kind]}>"
            self._by_value[key] = placeholder
            self.mapping[placeholder] = value
        return self._by_value[key]


def _sub_outside(pattern: re.Pattern[str], text: str, repl, keep: re.Pattern[str] | None = None) -> str:
    """Substitute matches that do not overlap an existing placeholder or a ``keep`` span."""
    protected = [m.span() for m in _PLACEHOLDER.finditer(text)]
    if keep is not None:
        protected += [m.span() for m in keep.finditer(text)]

    def _repl(m: re.Match[str]) -> str:
        if any(m.start() < end and start < m.end() for start, end in protected):
            return m.group(0)
        return repl(m)

    return pattern.sub(_repl, text)


def _name_variants(names: Iterable[str]) -> list[str]:
    variants: set[str] = set()
    for name in names:
        name = (name or "").strip()
        if not name:
            continue
        variants.add(name)
        variants.update(part for part in re.split(r"\s+", name) if len(part) >= 3)
    return sorted(variants, key=len, reverse=True)


def mask(text: str, extra_names: Iterable[str] = ()) -> tuple[str, dict[str, str]]:
    """Replace PII with placeholders; return ``(masked_text, {placeholder: original})``.

    Phones → ``<PHONE_n>``, 5–6 digit runs → ``<PIN_n>``, other digit groups
    (house numbers, flat numbers) → ``<NUM_n>``, emails → ``<EMAIL_n>`` and the
    given names (full name and each part of 3+ letters) → ``<NAME_n>``.
    Clock times ("6 pm", "10 baje") and day counts ("2 days") are kept.
    The same value always maps to the same placeholder.
    """
    m = _Masker()
    out = text or ""
    out = _sub_outside(_EMAIL, out, lambda x: m.token("EMAIL", x.group(0)))
    out = _sub_outside(_PHONE, out, lambda x: m.token("PHONE", x.group(0)))
    for name in _name_variants(extra_names):
        rx = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        out = _sub_outside(rx, out, lambda x: m.token("NAME", x.group(0)))
    out = _sub_outside(_PIN, out, lambda x: m.token("PIN", x.group(0)), keep=_KEEP)
    out = _sub_outside(_DIGITS, out, lambda x: m.token("NUM", x.group(0)), keep=_KEEP)
    return out, m.mapping


def unmask(value: Any, mapping: dict[str, str]) -> Any:
    """Restore placeholders in a str / dict (values) / list / tuple, recursively.

    Unknown placeholders are left as they are; other types are returned unchanged.
    """
    if isinstance(value, str):
        return _PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), value)
    if isinstance(value, dict):
        return {k: unmask(v, mapping) for k, v in value.items()}
    if isinstance(value, list):
        return [unmask(v, mapping) for v in value]
    if isinstance(value, tuple):
        return tuple(unmask(v, mapping) for v in value)
    return value


def has_placeholder(text: str) -> bool:
    """True if ``text`` still contains a mask placeholder."""
    return bool(_PLACEHOLDER.search(text))


def redact(text: str) -> str:
    """Irreversibly strip API keys, emails, phones, house numbers, pincodes and long digit runs.

    Digits glued to letters (AWBs such as ``DLV076A100000``, ids) and short
    numbers (HTTP status codes, counts) are kept so logs stay useful.
    """
    if not text:
        return text
    text = _API_KEY.sub("[REDACTED_KEY]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    text = _PHONE.sub("[PHONE]", text)
    text = _HOUSE_NO.sub("[ADDR]", text)
    text = _PIN.sub(lambda m: "[PIN]" if _is_standalone(text, m) else m.group(0), text)
    return _LONG_DIGITS.sub("[NUM]", text)


def _is_standalone(text: str, m: re.Match[str]) -> bool:
    before = text[m.start() - 1] if m.start() else " "
    after = text[m.end()] if m.end() < len(text) else " "
    return not (before.isalnum() or after.isalnum())


def _redact_arg(value: object) -> object:
    """Redact one log-call argument; numbers and None pass through unchanged."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact(value if isinstance(value, str) else str(value))


class PIIRedactingFilter(logging.Filter):
    """Logging filter that redacts the message, its arguments and any exception text.

    Attach it to handlers (``install_log_redaction`` does this for the root
    logger) so records propagated from child loggers are covered too. The
    shape of ``record.args`` is kept (numbers stay numbers), because some
    formatters, such as uvicorn's access formatter, unpack the arguments.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.msg, str):
                record.msg = redact(record.msg)
            else:
                record.msg, record.args = redact(record.getMessage()), None
            if isinstance(record.args, tuple):
                record.args = tuple(_redact_arg(a) for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: _redact_arg(v) for k, v in record.args.items()}
            if record.exc_info and not record.exc_text:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            if record.exc_text:
                record.exc_text = redact(record.exc_text)
            if record.stack_info:
                record.stack_info = redact(record.stack_info)
        except Exception:  # a broken log call must never take the request down
            record.msg, record.args = "[unloggable record redacted]", None
        return True


def install_log_redaction(logger: logging.Logger | None = None) -> PIIRedactingFilter:
    """Install one ``PIIRedactingFilter`` on ``logger`` (default: root) and all its handlers."""
    logger = logger or logging.getLogger()
    existing = next((f for f in logger.filters if isinstance(f, PIIRedactingFilter)), None)
    flt = existing or PIIRedactingFilter()
    if existing is None:
        logger.addFilter(flt)
    for handler in logger.handlers:
        if not any(isinstance(f, PIIRedactingFilter) for f in handler.filters):
            handler.addFilter(flt)
    return flt
