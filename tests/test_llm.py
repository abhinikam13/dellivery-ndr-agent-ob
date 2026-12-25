"""Tests for the Claude fallback parser (app/agent/llm.py). No network: the client is faked."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

import pytest

from app import db
from app.agent import llm
from app.agent.nlu import ParseContext
from app.config import settings

# The customer volunteers an address before the bot asked for one: the LLM may be called, fully masked.
CTX = ParseContext(reason_code="ADDRESS_ISSUE", state="GREETED", pending_intent=None,
                   expecting=None, language_hint="hinglish")
TEXT = "mera ghar Flat 302 Shanti Apts hai, Ravi Kumar, phone 9876543210, pin 411021"


class FakeMessages:
    def __init__(self, reply: dict | None = None, *, stop_reason: str = "end_turn", error: Exception | None = None,
                 raw: str | None = None) -> None:
        self.reply, self.stop_reason, self.error, self.raw = reply, stop_reason, error, raw
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        text = self.raw if self.raw is not None else json.dumps(self.reply)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
        )


def _reply(**overrides: Any) -> dict:
    base = {"intent": "address_update", "day_offset": None, "weekday": None, "slot": None,
            "line1": "Flat <NUM_1> Shanti Apts", "landmark": None, "pincode": "<PIN_1>", "confidence": 0.8}
    base.update(overrides)
    return base


@pytest.fixture
def conv_id(monkeypatch: pytest.MonkeyPatch) -> str:
    db.init_db(":memory:")
    monkeypatch.setattr(settings, "llm_mode", "on")
    monkeypatch.setattr(settings, "llm_input_usd_per_mtok", 4.0)
    monkeypatch.setattr(settings, "llm_output_usd_per_mtok", 20.0)
    ndr = {"ndr_id": "N1", "awb": "AWB1", "brand": "Plum", "reason_code": "ADDRESS_ISSUE",
           "customer": {"name": "Ravi Kumar", "phone": "9876543210"}}
    db.upsert_ndr(ndr, "t1", "test")
    return db.create_conversation(ndr=ndr, tenant="t1", channel="eval", language="hinglish")["id"]


def _install(monkeypatch: pytest.MonkeyPatch, fake: FakeMessages) -> None:
    monkeypatch.setattr(llm, "_get_client", lambda: SimpleNamespace(messages=fake))


async def test_masks_before_call_and_unmasks_fields(monkeypatch, conv_id):
    fake = FakeMessages(_reply())
    _install(monkeypatch, fake)
    parsed = await llm.llm_parse(TEXT, CTX, conversation_id=conv_id)

    sent = json.dumps(fake.calls[0]["messages"], ensure_ascii=False)
    assert not re.search(r"\d{3,}", sent)              # no phone, pincode or flat digits
    for secret in ("9876543210", "411021", "302", "Ravi", "Kumar", "Shanti", "ghar"):
        assert secret not in sent
    assert "<PHONE_1>" in sent and "<PIN_1>" in sent and "<NAME_" in sent and "<ADDR_" in sent

    assert parsed is not None
    assert (parsed.intent, parsed.line1, parsed.pincode, parsed.source) == (
        "address_update", "Flat 302 Shanti Apts", "411021", "llm")
    assert parsed.language == "hinglish"


async def test_request_shape(monkeypatch, conv_id):
    fake = FakeMessages(_reply())
    _install(monkeypatch, fake)
    await llm.llm_parse(TEXT, CTX, conversation_id=conv_id)
    call = fake.calls[0]
    assert call["model"] == settings.llm_model
    assert call["max_tokens"] == 1024
    assert "thinking" not in call and "temperature" not in call
    assert call["output_config"]["effort"] == "low"
    schema = call["output_config"]["format"]["schema"]
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    assert "<NUM_1>" in call["system"] and "never write" in call["system"].lower()


async def test_cost_is_recorded(monkeypatch, conv_id):
    _install(monkeypatch, FakeMessages(_reply()))
    await llm.llm_parse(TEXT, CTX, conversation_id=conv_id)
    conv = db.get_conversation(conv_id)
    assert (conv["llm_calls"], conv["llm_input_tokens"], conv["llm_output_tokens"]) == (1, 1000, 200)
    assert conv["llm_cost_usd"] == pytest.approx((1000 * 4.0 + 200 * 20.0) / 1_000_000)


async def test_refusal_returns_none_but_still_bills(monkeypatch, conv_id):
    _install(monkeypatch, FakeMessages(_reply(), stop_reason="refusal"))
    assert await llm.llm_parse(TEXT, CTX, conversation_id=conv_id) is None
    assert db.get_conversation(conv_id)["llm_calls"] == 1


async def test_exception_returns_none_and_logs_type_only(monkeypatch, conv_id, caplog):
    _install(monkeypatch, FakeMessages(error=RuntimeError("boom 9876543210")))
    assert await llm.llm_parse(TEXT, CTX, conversation_id=conv_id) is None
    assert "RuntimeError" in caplog.text
    assert "9876543210" not in caplog.text and "Shanti" not in caplog.text


async def test_invalid_json_returns_none(monkeypatch, conv_id):
    _install(monkeypatch, FakeMessages(raw="not json"))
    assert await llm.llm_parse(TEXT, CTX, conversation_id=conv_id) is None


async def test_disabled_makes_no_call(monkeypatch, conv_id):
    fake = FakeMessages(_reply())
    _install(monkeypatch, fake)
    monkeypatch.setattr(settings, "llm_mode", "off")
    assert await llm.llm_parse(TEXT, CTX, conversation_id=conv_id) is None
    assert fake.calls == []


async def test_output_is_sanitised(monkeypatch, conv_id):
    reply = _reply(intent="make_coffee", slot="midnight", day_offset=99, weekday=-1,
                   line1="Flat <NUM_7>", pincode="abc", confidence=7)
    _install(monkeypatch, FakeMessages(reply))
    parsed = await llm.llm_parse(TEXT, CTX, conversation_id=conv_id)
    assert parsed is not None
    assert (parsed.intent, parsed.slot, parsed.day_offset, parsed.weekday) == ("unknown", None, None, None)
    assert parsed.line1 is None          # an invented placeholder is never passed on
    assert parsed.pincode is None
    assert parsed.confidence == 1.0


async def test_reattempt_without_conversation(monkeypatch):
    monkeypatch.setattr(settings, "llm_mode", "on")
    reply = _reply(intent="reattempt", day_offset=1, slot="evening", line1=None, pincode=None, confidence=0.9)
    _install(monkeypatch, FakeMessages(reply))
    parsed = await llm.llm_parse("tmrow aftr offc hrs", CTX)
    assert parsed is not None
    assert (parsed.intent, parsed.day_offset, parsed.slot) == ("reattempt", 1, "evening")


@pytest.mark.parametrize("pending, expecting", [("address_update", None), (None, "line1"), (None, "landmark"),
                                                 ("reattempt", "pincode"), (None, "address")])
async def test_address_collecting_turns_never_reach_the_llm(monkeypatch, conv_id, pending, expecting):
    fake = FakeMessages(_reply())
    _install(monkeypatch, fake)
    ctx = ParseContext(reason_code="ADDRESS_ISSUE", state="COLLECTING", pending_intent=pending,
                       expecting=expecting, language_hint="en")
    assert await llm.llm_parse("Flat 302, Shanti Apartments, near SBI ATM, 411021", ctx,
                               conversation_id=conv_id) is None
    assert fake.calls == []
