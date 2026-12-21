"""Tests for PII masking and log redaction (app/agent/pii.py)."""
from __future__ import annotations

import io
import logging

import pytest

from app.agent.pii import PIIRedactingFilter, has_placeholder, install_log_redaction, mask, redact, unmask

TEXT = ("I am Ravi Kumar, call 98765 43210 or +91-9876543210, mail ravi.k@example.com. "
        "Flat 302, Shanti Apartments, B-17, pincode 560038, come at 6 pm in 2 days")


def test_mask_replaces_each_kind():
    masked, mapping = mask(TEXT, ["Ravi Kumar"])
    for secret in ("Ravi", "Kumar", "98765", "43210", "9876543210", "ravi.k@example.com", "302", "560038", "17"):
        assert secret not in masked
    assert "<NAME_1>" in masked and "<PHONE_1>" in masked and "<PHONE_2>" in masked
    assert "<EMAIL_1>" in masked and "<PIN_1>" in masked and "<NUM_1>" in masked
    assert mapping["<PIN_1>"] == "560038"
    assert mapping["<PHONE_2>"] == "+91-9876543210"


def test_mask_keeps_times_and_day_counts():
    masked, _ = mask("kal 10 baje ya 6 pm, ya in 2 days")
    assert masked == "kal 10 baje ya 6 pm, ya in 2 days"


@pytest.mark.parametrize("phone", ["9876543210", "+919876543210", "+91 98765 43210", "09876543210", "98765-43210"])
def test_phone_formats(phone):
    masked, mapping = mask(f"my number {phone} ok")
    assert masked == "my number <PHONE_1> ok"
    assert mapping == {"<PHONE_1>": phone}


def test_five_digit_pincode_is_a_pin():
    masked, mapping = mask("pincode 41102")
    assert masked == "pincode <PIN_1>"
    assert mapping["<PIN_1>"] == "41102"


def test_same_value_reuses_placeholder():
    masked, mapping = mask("411021 or 411021? and 12, 12")
    assert masked == "<PIN_1> or <PIN_1>? and <NUM_1>, <NUM_1>"
    assert len(mapping) == 2


def test_name_parts_are_masked_case_insensitively():
    masked, _ = mask("RAVI here, ravi kumar speaking", ["Ravi Kumar"])
    assert "ravi" not in masked.lower() and "kumar" not in masked.lower()


def test_unmask_roundtrip_and_nested():
    masked, mapping = mask(TEXT, ["Ravi Kumar"])
    assert unmask(masked, mapping) == TEXT
    nested = {"line1": "Flat <NUM_1>", "list": ["<PIN_1>", 3, None], "t": ("<NAME_1>",)}
    assert unmask(nested, mapping) == {"line1": "Flat 302", "list": ["560038", 3, None], "t": ("Ravi Kumar",)}


def test_unmask_leaves_unknown_placeholders():
    assert unmask("<NUM_9> left", {}) == "<NUM_9> left"
    assert has_placeholder("<NUM_9> left")
    assert not has_placeholder("Flat 302")


def test_redact_strips_pii_and_keys_but_keeps_ids():
    line = (TEXT + " key tms_abc123def456 sk-ant-api03-XYZ_1 Bearer abcdefghijk "
            "AWB DLV076A100000 status 500 on 2026-12-24 #45")
    out = redact(line)
    for secret in ("98765", "9876543210", "ravi.k@example.com", "302", "560038", "B-17", "tms_abc123def456",
                   "sk-ant-api03", "abcdefghijk", "#45"):
        assert secret not in out
    assert "DLV076A100000" in out
    assert "status 500" in out
    assert "2026-12-24" in out


def test_filter_redacts_args_and_exceptions():
    logger = logging.getLogger("test_pii_filter")
    logger.propagate = False
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(PIIRedactingFilter())
    logger.addHandler(handler)
    try:
        logger.warning("customer %s at pincode %s", "9876543210", "411021")
        try:
            raise ValueError("bad phone 9876543210")
        except ValueError:
            logger.exception("failed for 98765 43210")
    finally:
        logger.removeHandler(handler)
    out = stream.getvalue()
    assert "9876543210" not in out and "411021" not in out and "98765 43210" not in out
    assert "[PHONE]" in out and "[PIN]" in out and "ValueError" in out


def test_install_log_redaction_is_idempotent():
    logger = logging.getLogger("test_pii_install")
    handler = logging.StreamHandler(io.StringIO())
    logger.addHandler(handler)
    try:
        first = install_log_redaction(logger)
        second = install_log_redaction(logger)
        assert first is second
        assert sum(isinstance(f, PIIRedactingFilter) for f in logger.filters) == 1
        assert sum(isinstance(f, PIIRedactingFilter) for f in handler.filters) == 1
    finally:
        logger.removeHandler(handler)
        logger.filters.clear()


def test_filter_keeps_the_shape_of_args_for_formatters_that_unpack_them():
    # uvicorn's access formatter unpacks record.args (client, method, path, version, status code).
    record = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                               ("127.0.0.1:5000", "GET", "/api/ops/timeline/x?phone=9876543210", "1.1", 200),
                               None)
    assert PIIRedactingFilter().filter(record)
    client, method, path, version, status = record.args
    assert (method, version, status) == ("GET", "1.1", 200)
    assert "9876543210" not in path
    assert "9876543210" not in record.getMessage()
