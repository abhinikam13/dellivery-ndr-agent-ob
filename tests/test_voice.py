"""Tests for the outbound voice call (app/voice.py) and its Twilio callback (app/api/voice.py).

Twilio is replaced by `httpx.MockTransport`; the write-back is either
monkeypatched or, in the end-to-end test, runs against the in-process fake TMS.
"""
from __future__ import annotations

import asyncio
import base64
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi import FastAPI

from app import db, voice, writeback
from app.agent import dates
from app.api import voice as voice_api
from app.config import settings

TUESDAY = date(2026, 12, 22)
API_KEY = "sk_test_voice"
BASE_URL = "https://ndr.example.com"
DEMO_TO = "+919999900000"
CUSTOMER_PHONE = "9876543210"


@pytest.fixture
def voice_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "database_path", str(tmp_path / "voice.db"))
    db.init_db(str(tmp_path / "voice.db"))
    for name, value in {
        "voice_enabled": True,
        "twilio_account_sid": "ACtest123",
        "twilio_auth_token": "twilio-secret",
        "twilio_from_number": "+15005550006",
        "voice_demo_to_number": DEMO_TO,
        "public_base_url": BASE_URL,
        "ops_contact": "1800-266-0000",
    }.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(dates, "ist_today", lambda: TUESDAY)


def make_conversation(language: str | None = "hinglish", *, api_key: str = API_KEY,
                      awb: str = "DLVVOICE0001") -> dict:
    tenant = db.register_tenant(api_key)
    ndr = {
        "ndr_id": f"NDR-{awb}", "awb": awb, "brand": "Bewakoof", "reason_code": "CUSTOMER_NOT_REACHABLE",
        "payment_mode": "COD", "cod_amount": 1299,
        "customer": {"name": "Asha Verma", "phone": CUSTOMER_PHONE, "preferred_language": language},
        "address": {"line1": "12, MG Road", "city": "Pune", "pincode": "411021"},
    }
    db.upsert_ndr(ndr, tenant, "test")
    return db.create_conversation(ndr=ndr, tenant=tenant, channel="web", language=language or "en")


class FakeTwilio:
    """Records the Calls.json request and answers like Twilio."""

    def __init__(self, status: int = 201) -> None:
        self.status = status
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status >= 300:
            return httpx.Response(self.status, json={"code": 20003, "message": "Authenticate"})
        return httpx.Response(self.status, json={"sid": "CA0123456789abcdef", "status": "queued"})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


# ---------------------------------------------------------------------------
# place_call
# ---------------------------------------------------------------------------

async def test_no_call_when_voice_disabled(voice_env, monkeypatch):
    monkeypatch.setattr(settings, "voice_enabled", False)
    twilio = FakeTwilio()
    conv = make_conversation()
    result = await voice.place_call(conv, db.get_ndr(conv["ndr_id"]), transport=twilio.transport)
    assert result == {"placed": False, "reason": "disabled"}
    assert twilio.requests == []


async def test_no_call_without_credentials(voice_env, monkeypatch):
    monkeypatch.setattr(settings, "twilio_auth_token", "")
    twilio = FakeTwilio()
    conv = make_conversation()
    result = await voice.place_call(conv, db.get_ndr(conv["ndr_id"]), transport=twilio.transport)
    assert result == {"placed": False, "reason": "not_configured"}
    assert twilio.requests == []


async def test_no_call_after_opt_out(voice_env):
    twilio = FakeTwilio()
    conv = make_conversation()
    db.add_optout(CUSTOMER_PHONE, conv["awb"], conv["tenant"])
    result = await voice.place_call(conv, db.get_ndr(conv["ndr_id"]), transport=twilio.transport)
    assert result == {"placed": False, "reason": "opted_out"}
    assert twilio.requests == []


async def test_call_request_goes_to_twilio_with_demo_number_and_menu(voice_env):
    twilio = FakeTwilio()
    conv = make_conversation("hinglish")
    result = await voice.place_call(conv, db.get_ndr(conv["ndr_id"]), transport=twilio.transport)

    assert result == {"placed": True, "sid": "CA0123456789abcdef"}
    [req] = twilio.requests
    assert req.method == "POST"
    assert str(req.url) == "https://api.twilio.com/2010-04-01/Accounts/ACtest123/Calls.json"
    assert req.headers["authorization"] == "Basic " + base64.b64encode(b"ACtest123:twilio-secret").decode()
    form = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
    assert form["To"] == DEMO_TO
    assert form["From"] == "+15005550006"
    assert CUSTOMER_PHONE not in req.content.decode()
    # Twilio trial accounts reject inline TwiML, so the call names a URL Twilio fetches the menu from.
    assert "Twiml" not in form
    assert form["Url"] == f"{BASE_URL}/api/voice/menu/{conv['id']}"
    # ...and sends nothing else: trial accounts reject every other parameter (even Method=POST).
    assert set(form) == {"To", "From", "Url"}

    [event] = [e for e in db.list_timeline(conversation_id=conv["id"]) if e["type"] == "VOICE_CALL_PLACED"]
    assert event["detail"] == {"call_sid": "CA0123456789abcdef", "language": "hi",
                               "menu_date": "2026-12-23", "demo_routed": True}
    assert CUSTOMER_PHONE not in str(event) and DEMO_TO not in str(event)

    resp = await post_menu(conv["id"])
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("application/xml")
    twiml = resp.text
    assert twiml.startswith('<?xml version="1.0" encoding="UTF-8"?><Response><Gather input="dtmf speech"')
    assert f'action="{BASE_URL}/api/voice/gather/{conv["id"]}?attempt=1"' in twiml
    assert 'language="hi-IN"' in twiml  # Hinglish customers hear Hindi
    assert "बुधवार, 23 दिसंबर" in twiml  # Tue 22 Dec -> menu offers Wed 23 Dec
    assert "Bewakoof" in twiml and "1 दबाएँ" in twiml
    assert twiml.endswith("</Gather>"
                          f'<Redirect method="POST">{BASE_URL}/api/voice/gather/{conv["id"]}?attempt=1</Redirect>'
                          "</Response>")


async def test_no_call_without_a_public_https_url(voice_env, monkeypatch):
    twilio = FakeTwilio()
    conv = make_conversation()
    for url in ("", "http://localhost:8000", "https://localhost:8000", "http://ndr.example.com"):
        monkeypatch.setattr(settings, "public_base_url", url)
        assert await voice.place_call(conv["id"], transport=twilio.transport) == {
            "placed": False, "reason": "no_public_url"}
        assert voice.configured() is False
    assert twilio.requests == []


async def test_menu_endpoint_is_signed_and_silent_for_opted_out_customers(voice_env):
    conv = make_conversation("en")
    assert (await post_menu(conv["id"], signature="forged")).status_code == 403
    assert (await post_menu("conv_missing")).status_code == 404
    db.add_optout(CUSTOMER_PHONE, "DLVOTHER", conv["tenant"])  # STOP on another parcel after the call was placed
    resp = await post_menu(conv["id"])
    assert resp.status_code == 200 and "<Say" not in resp.text and "<Hangup/>" in resp.text


@pytest.mark.parametrize(("language", "code", "snippet"), [
    ("ta", "ta-IN", "புதன், 23 டிசம்பர்"),
    ("en", "en-IN", "Press 1 for delivery on Wed, 23 Dec morning"),
    (None, "en-IN", "Press 1"),
])
async def test_call_language_follows_conversation(voice_env, language, code, snippet):
    twilio = FakeTwilio()
    conv = make_conversation(language)
    await voice.place_call(conv, db.get_ndr(conv["ndr_id"]), transport=twilio.transport)
    twiml = (await post_menu(conv["id"])).text
    assert f'language="{code}"' in twiml and snippet in twiml


async def test_call_by_conversation_id_loads_from_db(voice_env):
    twilio = FakeTwilio()
    conv = make_conversation()
    assert (await voice.place_call(conv["id"], transport=twilio.transport))["placed"] is True
    assert await voice.place_call("conv_missing", transport=twilio.transport) == {
        "placed": False, "reason": "unknown_conversation"}


async def test_twilio_errors_are_reported_not_raised(voice_env):
    conv = make_conversation()
    ndr = db.get_ndr(conv["ndr_id"])
    assert await voice.place_call(conv, ndr, transport=FakeTwilio(status=401).transport) == {
        "placed": False, "reason": "twilio_http_401", "twilio_code": 20003, "twilio_message": "Authenticate"}

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    assert await voice.place_call(conv, ndr, transport=httpx.MockTransport(boom)) == {
        "placed": False, "reason": "network_error"}
    assert not [e for e in db.list_timeline(conversation_id=conv["id"]) if e["type"] == "VOICE_CALL_PLACED"]


# ---------------------------------------------------------------------------
# Choice parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("digits", "speech", "expected"), [
    ("1", None, "1"), ("2", "", "2"), ("9", None, "9"), ("3", None, "3"), ("5", None, None), ("#", None, None),
    (None, "two", "2"), (None, "Press 1.", "1"), (None, "दो", "2"), (None, "ஒன்பது", "9"),
    (None, "teen", "3"), (None, "1 or 2", None), (None, "kal subah", None), (None, None, None),
])
def test_parse_choice(digits, speech, expected):
    assert voice_api.parse_choice(digits, speech) == expected


# ---------------------------------------------------------------------------
# Gather callback
# ---------------------------------------------------------------------------

def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(voice_api.router)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


async def post_gather(conversation_id: str, form: dict[str, str], *, attempt: int = 1,
                      signature: str | None = None) -> httpx.Response:
    path = f"/api/voice/gather/{conversation_id}?attempt={attempt}"
    params = list(form.items())
    if signature is None:
        signature = voice_api.twilio_signature(BASE_URL + path, params, settings.twilio_auth_token)
    async with _client() as client:
        return await client.post(path, data=form, headers={"X-Twilio-Signature": signature})


async def post_menu(conversation_id: str, *, signature: str | None = None) -> httpx.Response:
    """Fetch the call menu the way Twilio does when the call connects (signed POST)."""
    path = f"/api/voice/menu/{conversation_id}"
    form = {"CallSid": "CA0123456789abcdef", "CallStatus": "in-progress"}
    if signature is None:
        signature = voice_api.twilio_signature(BASE_URL + path, list(form.items()), settings.twilio_auth_token)
    async with _client() as client:
        return await client.post(path, data=form, headers={"X-Twilio-Signature": signature})


@pytest.fixture
def performed(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace the write-back with a recorder that reports success."""
    calls: list[dict] = []

    async def fake_perform(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(ok=True, status="succeeded", error_code=None)

    monkeypatch.setattr(writeback, "perform", fake_perform)
    return calls


async def test_digit_1_books_next_valid_morning(voice_env, performed):
    conv = make_conversation("hinglish")
    resp = await post_gather(conv["id"], {"CallSid": "CA1", "Digits": "1"})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/xml")
    assert performed == [{
        "conversation_id": conv["id"], "awb": conv["awb"], "api_key": API_KEY, "action": "reattempt",
        "payload": {"date": "2026-12-23", "slot": "morning"}, "actor": "voice",
    }]
    assert "<Hangup/>" in resp.text and "बुधवार, 23 दिसंबर" in resp.text and "सुबह" in resp.text
    after = db.get_conversation(conv["id"])
    assert (after["status"], after["outcome"], after["state"]) == ("resolved", "reattempt", "DONE")
    assert after["outcome_detail"] == {"date": "2026-12-23", "slot": "morning"}
    assert after["resolved_at"]


async def test_digit_2_books_evening_on_announced_day(voice_env, performed, monkeypatch):
    conv = make_conversation("en")
    # The call announced Thursday; the callback keeps that day while it is still bookable.
    db.add_timeline(conv["awb"], "VOICE_CALL_PLACED", {"menu_date": "2026-12-24"}, conversation_id=conv["id"])
    resp = await post_gather(conv["id"], {"Digits": "2"})
    assert performed[0]["payload"] == {"date": "2026-12-24", "slot": "evening"}
    assert "Thu, 24 Dec, evening" in resp.text


async def test_stale_announced_day_falls_back_to_next_valid(voice_env, performed, monkeypatch):
    conv = make_conversation("en")
    db.add_timeline(conv["awb"], "VOICE_CALL_PLACED", {"menu_date": "2026-12-23"}, conversation_id=conv["id"])
    monkeypatch.setattr(dates, "ist_today", lambda: date(2026, 12, 26))  # Saturday; Sunday is skipped
    await post_gather(conv["id"], {"Digits": "1"})
    assert performed[0]["payload"] == {"date": "2026-12-28", "slot": "morning"}


async def test_digit_9_confirms_return(voice_env, performed):
    conv = make_conversation("ta")
    resp = await post_gather(conv["id"], {"Digits": "9"})
    assert performed[0]["action"] == "rto" and performed[0]["payload"]["reason"]
    assert 'language="ta-IN"' in resp.text and "<Hangup/>" in resp.text
    assert db.get_conversation(conv["id"])["outcome"] == "rto"


async def test_digit_3_hands_to_ops_without_writing(voice_env, performed):
    conv = make_conversation("en")
    resp = await post_gather(conv["id"], {"Digits": "3"})
    assert performed == []
    assert db.get_conversation(conv["id"])["status"] == "needs_ops"
    assert "1800-266-0000" in resp.text and "<Hangup/>" in resp.text
    handed = [e for e in db.list_timeline(conversation_id=conv["id"]) if e["type"] == "HANDED_TO_OPS"]
    assert handed[0]["detail"]["reason"] == "customer_request"


async def test_unknown_choice_reprompts_once_then_hands_off(voice_env, performed):
    conv = make_conversation("en")
    first = await post_gather(conv["id"], {"Digits": "7"})
    assert "Sorry, I didn't catch that." in first.text
    assert f'action="{BASE_URL}/api/voice/gather/{conv["id"]}?attempt=2"' in first.text
    assert db.get_conversation(conv["id"])["status"] == "active"

    second = await post_gather(conv["id"], {}, attempt=2)  # silence: Twilio follows the <Redirect>
    assert "<Gather" not in second.text and "<Hangup/>" in second.text
    assert db.get_conversation(conv["id"])["status"] == "needs_ops"
    assert performed == []


async def test_failed_writeback_goes_to_ops(voice_env, monkeypatch):
    async def rejected(**kwargs):
        return SimpleNamespace(ok=False, status="rejected", error_code="ALREADY_RTO")

    monkeypatch.setattr(writeback, "perform", rejected)
    conv = make_conversation("hi")
    resp = await post_gather(conv["id"], {"Digits": "1"})
    after = db.get_conversation(conv["id"])
    assert after["status"] == "needs_ops" and after["outcome"] is None
    assert "1800-266-0000" in resp.text
    handed = [e for e in db.list_timeline(conversation_id=conv["id"]) if e["type"] == "HANDED_TO_OPS"]
    assert handed[0]["detail"] == {"channel": "voice", "reason": "writeback_rejected", "error_code": "ALREADY_RTO"}


async def test_human_mode_records_choice_for_the_agent(voice_env, performed):
    conv = make_conversation("en")
    db.update_conversation(conv["id"], mode="human")
    await post_gather(conv["id"], {"Digits": "1"})
    assert performed == []
    handed = [e for e in db.list_timeline(conversation_id=conv["id"]) if e["type"] == "HANDED_TO_OPS"]
    assert handed[0]["detail"]["reason"] == "human_mode" and handed[0]["detail"]["choice"] == "1"


async def test_resolved_or_opted_out_conversation_is_not_written_again(voice_env, performed):
    conv = make_conversation("en")
    db.update_conversation(conv["id"], status="resolved")
    resp = await post_gather(conv["id"], {"Digits": "1"})
    assert "already done" in resp.text and performed == []

    db.update_conversation(conv["id"], status="opted_out")
    resp = await post_gather(conv["id"], {"Digits": "1"})
    assert resp.text.endswith("<Response><Hangup/></Response>") and performed == []


async def test_rejects_bad_signature_unknown_conversation_and_disabled_voice(voice_env, performed, monkeypatch):
    conv = make_conversation("en")
    assert (await post_gather(conv["id"], {"Digits": "1"}, signature="forged")).status_code == 403
    assert (await post_gather("conv_missing", {"Digits": "1"})).status_code == 404
    monkeypatch.setattr(settings, "voice_enabled", False)
    assert (await post_gather(conv["id"], {"Digits": "1"})).status_code == 404
    assert performed == []


def test_twilio_signature_matches_reference_algorithm():
    # Example from Twilio's security documentation.
    url = "https://mycompany.com/myapp.php?foo=1&bar=2"
    params = [("CallSid", "CA1234567890ABCDE"), ("Caller", "+12349013030"), ("Digits", "1234"),
              ("From", "+12349013030"), ("To", "+18005551212")]
    assert voice_api.twilio_signature(url, params, "12345") == "0/KCTR6DLpKmkAf8muzZqo1nDgQ="


# ---------------------------------------------------------------------------
# End to end against the fake TMS: a retried callback never double-books
# ---------------------------------------------------------------------------

async def test_retried_callback_books_exactly_once(fake_tms, add_ndr, voice_env, monkeypatch):
    from tests.conftest import API_KEY as TMS_KEY

    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", "hi")
    tenant = db.register_tenant(TMS_KEY)
    db.upsert_ndr(ndr, tenant, "test")
    conv = db.create_conversation(ndr=ndr, tenant=tenant, channel="web", language="hi")
    fake_tms.lose_responses("reattempt", 1)  # the TMS commits the booking but the response is lost

    first = await post_gather(conv["id"], {"Digits": "2"})
    again = await post_gather(conv["id"], {"Digits": "2"})

    assert first.status_code == again.status_code == 200
    assert "शाम" in first.text and "पहले ही" in again.text
    shipment = fake_tms.shipment(ndr["awb"])
    assert shipment["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1
    assert fake_tms.double_booked() == []


# ---------------------------------------------------------------------------
# The real application: router mounted, console call button, guards
# ---------------------------------------------------------------------------

def _signed_post(api, path: str, form: dict[str, str], *, token: str = "twilio-secret"):
    """POST a Twilio request through the full app with a valid X-Twilio-Signature."""
    signature = voice_api.twilio_signature(BASE_URL + path, list(form.items()), token)
    return api.post(path, data=form, headers={"X-Twilio-Signature": signature})


def _signed_gather(api, conversation_id: str, form: dict[str, str], *, token: str = "twilio-secret"):
    """POST a Twilio key-press callback through the full app with a valid X-Twilio-Signature."""
    return _signed_post(api, f"/api/voice/gather/{conversation_id}?attempt=1", form, token=token)


@pytest.fixture
def voice_app(api, voice_env, monkeypatch):
    """The full app (create_app) with voice on and the conftest fake TMS behind every TMS call."""
    twilio = FakeTwilio()
    monkeypatch.setattr(voice, "twilio_transport", twilio.transport)
    api.twilio = twilio  # type: ignore[attr-defined]
    return api


def _eval_conversation(api, ndr: dict) -> str:
    from tests.conftest import API_KEY as TMS_KEY

    resp = api.post("/api/eval/conversations", json={"awb": ndr["awb"], "tms_api_key": TMS_KEY})
    assert resp.status_code == 200, resp.text
    return resp.json()["conversation_id"]


def test_full_app_signed_gather_writes_back_to_the_tms(voice_app, add_ndr, fake_tms):
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", "hi")
    cid = _eval_conversation(voice_app, ndr)

    resp = _signed_gather(voice_app, cid, {"CallSid": "CA1", "Digits": "1"})

    assert resp.status_code == 200 and resp.headers["content-type"].startswith("application/xml")
    assert "<Hangup/>" in resp.text and "सुबह" in resp.text
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "morning"}
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["outcome"]) == ("resolved", "reattempt")
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


def test_full_app_rejects_a_forged_or_unsigned_callback(voice_app, add_ndr, fake_tms):
    ndr = add_ndr()
    cid = _eval_conversation(voice_app, ndr)
    assert _signed_gather(voice_app, cid, {"Digits": "1"}, token="wrong-token").status_code == 403
    assert voice_app.post(f"/api/voice/gather/{cid}?attempt=1", data={"Digits": "1"}).status_code == 403
    assert fake_tms.writes_for(ndr["awb"]) == []


def test_full_app_gather_writes_nothing_for_a_phone_that_opted_out_elsewhere(voice_app, add_ndr, fake_tms):
    phone = "9123400002"
    first = add_ndr(customer={"name": "Asha", "phone": phone, "preferred_language": None})
    other = add_ndr(customer={"name": "Asha", "phone": phone, "preferred_language": None})
    cid = _eval_conversation(voice_app, first)
    stop_cid = _eval_conversation(voice_app, other)
    voice_app.post(f"/api/eval/conversations/{stop_cid}/messages", json={"text": "STOP"})

    resp = _signed_gather(voice_app, cid, {"Digits": "1"})

    assert resp.status_code == 200 and "<Say" not in resp.text
    assert fake_tms.writes_for(first["awb"]) == []


def test_ops_config_reports_feature_flags_without_secrets(voice_app, monkeypatch):
    body = voice_app.get("/api/ops/config").json()
    assert body == {"voice_enabled": True, "eval_hooks_enabled": True, "llm_enabled": False}
    monkeypatch.setattr(settings, "twilio_auth_token", "")
    assert voice_app.get("/api/ops/config").json()["voice_enabled"] is False  # enabled but not configured


def test_ops_call_endpoint_places_the_call_through_twilio(voice_app, add_ndr):
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", "ta")
    cid = _eval_conversation(voice_app, ndr)

    resp = voice_app.post(f"/api/ops/conversations/{cid}/call", json={"agent": "fatima"})

    assert resp.status_code == 200 and resp.json() == {"placed": True, "sid": "CA0123456789abcdef"}
    [req] = voice_app.twilio.requests
    form = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
    assert form["To"] == DEMO_TO and form["Url"].endswith(f"/api/voice/menu/{cid}")
    menu = _signed_post(voice_app, f"/api/voice/menu/{cid}", {"CallSid": "CA1"})
    assert menu.status_code == 200 and "/api/voice/gather/" in menu.text and 'language="ta-IN"' in menu.text
    kinds = [e["type"] for e in db.list_timeline(conversation_id=cid)]
    assert "VOICE_CALL_PLACED" in kinds and "HUMAN_ACTION" in kinds


def test_ops_call_endpoint_refuses_opted_out_and_explains_disabled_voice(voice_app, add_ndr, monkeypatch):
    ndr = add_ndr()
    cid = _eval_conversation(voice_app, ndr)
    voice_app.post(f"/api/eval/conversations/{cid}/messages", json={"text": "STOP"})
    assert voice_app.post(f"/api/ops/conversations/{cid}/call", json={"agent": "fatima"}).status_code == 409

    other = _eval_conversation(voice_app, add_ndr())
    monkeypatch.setattr(settings, "twilio_from_number", "")
    resp = voice_app.post(f"/api/ops/conversations/{other}/call", json={"agent": "fatima"})
    assert resp.status_code == 503 and "TWILIO_FROM_NUMBER" in resp.json()["detail"]
    monkeypatch.setattr(settings, "voice_enabled", False)
    resp = voice_app.post(f"/api/ops/conversations/{other}/call", json={"agent": "fatima"})
    assert resp.status_code == 503 and "VOICE_ENABLED" in resp.json()["detail"]
    assert voice_app.twilio.requests == []


async def test_gather_and_chat_confirmation_cannot_both_write(fake_tms, add_ndr, voice_env):
    """A key press racing the customer's chat "yes" on the same conversation: one writer, one booking."""
    from app.agent import engine
    from tests.conftest import API_KEY as TMS_KEY

    ndr = add_ndr()
    cid = (await engine.start_conversation(ndr, TMS_KEY, channel="eval"))["conversation"]["id"]
    await engine.handle_customer_message(cid, "thursday evening")
    await asyncio.gather(engine.handle_customer_message(cid, "yes"), post_gather(cid, {"Digits": "1"}))
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


async def test_twilio_rejection_keeps_code_and_masks_phone_numbers(voice_env):
    conv = make_conversation()

    def unverified(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={
            "code": 21219, "status": 400,
            "message": "The number +91 98765 43210 is unverified. Trial accounts may only make calls to verified numbers."})

    result = await voice.place_call(conv, db.get_ndr(conv["ndr_id"]), transport=httpx.MockTransport(unverified))
    assert result["placed"] is False and result["reason"] == "twilio_http_400"
    assert result["twilio_code"] == 21219
    assert "98765" not in result["twilio_message"] and "…3210 is unverified" in result["twilio_message"]

    def not_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<html>bad gateway</html>")

    assert await voice.place_call(conv, db.get_ndr(conv["ndr_id"]), transport=httpx.MockTransport(not_json)) == {
        "placed": False, "reason": "twilio_http_502", "twilio_code": None, "twilio_message": ""}


def test_voice_settings_survive_dashboard_paste_mistakes(monkeypatch):
    from app.config import Settings

    monkeypatch.setenv("PUBLIC_BASE_URL", "  https://demo.onrender.com/console/ \n")
    monkeypatch.setenv("TWILIO_FROM_NUMBER", " +1 (737) 555-0123 ")
    monkeypatch.setenv("VOICE_DEMO_TO_NUMBER", "0091 98765-43210")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", ' "AC123" ')
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok \n")
    s = Settings()
    assert s.public_base_url == "https://demo.onrender.com"
    assert s.twilio_from_number == "+17375550123"
    assert s.voice_demo_to_number == "+919876543210"
    assert (s.twilio_account_sid, s.twilio_auth_token) == ("AC123", "tok")

    monkeypatch.setenv("PUBLIC_BASE_URL", "https://demo.onrender.com/")
    assert Settings().public_base_url == "https://demo.onrender.com"


def test_ops_call_endpoint_explains_a_twilio_rejection(voice_app, add_ndr, monkeypatch):
    cid = _eval_conversation(voice_app, add_ndr())

    def unverified(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"code": 21219, "message": "The number +919876543210 is unverified."})

    monkeypatch.setattr(voice, "twilio_transport", httpx.MockTransport(unverified))
    resp = voice_app.post(f"/api/ops/conversations/{cid}/call", json={"agent": "fatima"})
    body = resp.json()
    assert resp.status_code == 200 and body["placed"] is False and body["twilio_code"] == 21219
    assert body["message"].startswith("Twilio rejected the call (error 21219: The number …3210 is unverified.)")
    assert "Verified Caller ID" in body["message"] and "9876543210" not in body["message"]

    monkeypatch.setattr(voice, "twilio_transport", httpx.MockTransport(lambda r: httpx.Response(500, text="oops")))
    body = voice_app.post(f"/api/ops/conversations/{cid}/call", json={"agent": "fatima"}).json()
    assert body["message"] == "Twilio rejected the call (HTTP 500)"


# A realistic Twilio callback body: many fields, mixed case, phone numbers with "+".
_REAL_FORM = {
    "AccountSid": "ACtest123", "ApiVersion": "2010-04-01", "CallSid": "CA42", "CallStatus": "in-progress",
    "Called": "+919999900000", "CalledCountry": "IN", "Caller": "+15005550006", "CallerCity": "AUSTIN",
    "Direction": "outbound-api", "From": "+15005550006", "To": "+919999900000", "ToCountry": "IN",
}


def test_callback_signed_with_the_default_port_is_accepted(voice_app, add_ndr):
    """Twilio may sign https://host:443/path for a URL named without a port; its own validators accept both."""
    cid = _eval_conversation(voice_app, add_ndr())
    path = f"/api/voice/menu/{cid}"
    for signed_url in (BASE_URL + path, "https://ndr.example.com:443" + path):
        sig = voice_api.twilio_signature(signed_url, list(_REAL_FORM.items()), "twilio-secret")
        resp = voice_app.post(path, data=_REAL_FORM, headers={"X-Twilio-Signature": sig})
        assert resp.status_code == 200 and "<Gather" in resp.text, signed_url


def test_rejected_callback_is_logged_without_values_or_token(voice_app, add_ndr, caplog):
    cid = _eval_conversation(voice_app, add_ndr())
    path = f"/api/voice/menu/{cid}"
    wrong_token = voice_api.twilio_signature(BASE_URL + path, list(_REAL_FORM.items()), "another-token")
    with caplog.at_level("WARNING", logger="app.api.voice"):
        resp = voice_app.post(path, data=_REAL_FORM, headers={"X-Twilio-Signature": wrong_token})
    assert resp.status_code == 403
    [record] = [r for r in caplog.records if "rejected voice callback" in r.getMessage()]
    text = record.getMessage()
    assert "'Called'" in text and "different auth token" in text
    assert "+919999900000" not in text and "twilio-secret" not in text and "AUSTIN" not in text
    # Unsigned requests are refused too (and an empty signature never matches).
    assert voice_app.post(path, data=_REAL_FORM).status_code == 403


def test_signature_candidates_cover_port_and_request_host(voice_env):
    from starlette.requests import Request as StarletteRequest

    scope = {"type": "http", "method": "POST", "path": "/api/voice/menu/c1", "query_string": b"",
             "headers": [(b"host", b"real.onrender.com")], "scheme": "http", "server": ("10.0.0.1", 10000)}
    urls = voice_api._signed_url_candidates(StarletteRequest(scope))
    assert urls == ["https://ndr.example.com/api/voice/menu/c1", "https://ndr.example.com:443/api/voice/menu/c1",
                    "https://real.onrender.com/api/voice/menu/c1", "https://real.onrender.com:443/api/voice/menu/c1"]


# What a Twilio trial account actually sends: no X-Twilio-Signature and only these fields.
_TRIAL_SID = "CA" + "b" * 32


def _trial_form(call_sid: str = _TRIAL_SID, account_sid: str = "ACtest123", **extra: str) -> dict[str, str]:
    return {"AccountSid": account_sid, "ApiVersion": "2010-04-01", "CallSid": call_sid,
            "CallStatus": "in-progress", "Direction": "outbound-api", "From": "+15005550006",
            "To": DEMO_TO, **extra}


def _place_trial_call(voice_app, monkeypatch, cid: str, sid: str = _TRIAL_SID) -> None:
    monkeypatch.setattr(voice, "twilio_transport", httpx.MockTransport(
        lambda r: httpx.Response(201, json={"sid": sid, "status": "queued"})))
    assert voice_app.post(f"/api/ops/conversations/{cid}/call", json={"agent": "fatima"}).json()["placed"] is True


def test_unsigned_trial_callbacks_for_our_own_call_play_the_menu_and_book(voice_app, add_ndr, fake_tms, monkeypatch):
    ndr = add_ndr()
    cid = _eval_conversation(voice_app, ndr)
    _place_trial_call(voice_app, monkeypatch, cid)

    menu = voice_app.post(f"/api/voice/menu/{cid}", data=_trial_form())
    assert menu.status_code == 200 and "<Gather" in menu.text and "<Say" in menu.text

    pressed = voice_app.post(f"/api/voice/gather/{cid}?attempt=1", data=_trial_form(Digits="1"))
    assert pressed.status_code == 200 and "<Say" in pressed.text
    assert len(fake_tms.writes_for(ndr["awb"])) == 1
    assert db.get_conversation(cid)["status"] == "resolved"


def test_unsigned_callbacks_are_refused_unless_they_name_our_recent_call(voice_app, add_ndr, monkeypatch):
    cid = _eval_conversation(voice_app, add_ndr())
    other = _eval_conversation(voice_app, add_ndr())
    _place_trial_call(voice_app, monkeypatch, cid)
    menu = f"/api/voice/menu/{cid}"

    assert voice_app.post(menu, data=_trial_form(call_sid="CA" + "c" * 32)).status_code == 403  # unknown call
    assert voice_app.post(menu, data=_trial_form(account_sid="AC" + "9" * 32)).status_code == 403  # other account
    assert voice_app.post(f"/api/voice/menu/{other}", data=_trial_form()).status_code == 403  # other conversation
    assert voice_app.post(menu, data=_trial_form(call_sid="")).status_code == 403
    # A signature that is present must be valid, even when the CallSid is right.
    assert voice_app.post(menu, data=_trial_form(), headers={"X-Twilio-Signature": "bogus"}).status_code == 403
    assert voice_app.post(menu, data=_trial_form()).status_code == 200

    # The CallSid stops working once the call is long over.
    later = db.now_utc() + timedelta(seconds=voice_api.CALL_SID_VALID_SECONDS + 60)
    monkeypatch.setattr(db, "now_utc", lambda: later)
    assert voice_app.post(menu, data=_trial_form()).status_code == 403


async def test_calls_are_capped_per_rolling_hour(voice_env, monkeypatch):
    """A public demo login cannot ring the demo phone over and over: N calls per hour, then refused."""
    monkeypatch.setattr(settings, "voice_max_calls_per_hour", 2)
    twilio = FakeTwilio()
    convs = [make_conversation() for _ in range(3)]
    for conv in convs[:2]:
        assert (await voice.place_call(conv, db.get_ndr(conv["ndr_id"]), transport=twilio.transport))["placed"]
    third = await voice.place_call(convs[2], db.get_ndr(convs[2]["ndr_id"]), transport=twilio.transport)
    assert third == {"placed": False, "reason": "rate_limited"} and len(twilio.requests) == 2

    later = db.now_utc() + timedelta(minutes=61)  # the window rolls: an hour later calls are allowed again
    monkeypatch.setattr(db, "now_utc", lambda: later)
    assert voice.calls_in_last_hour() == 0

    monkeypatch.setattr(db, "now_utc", lambda: later - timedelta(minutes=61))
    monkeypatch.setattr(settings, "voice_max_calls_per_hour", 0)  # 0 = no limit
    assert (await voice.place_call(convs[2], db.get_ndr(convs[2]["ndr_id"]), transport=twilio.transport))["placed"]


def test_ops_call_endpoint_answers_429_when_the_hourly_limit_is_reached(voice_app, add_ndr, monkeypatch):
    monkeypatch.setattr(settings, "voice_max_calls_per_hour", 1)
    first, second = _eval_conversation(voice_app, add_ndr()), _eval_conversation(voice_app, add_ndr())
    assert voice_app.post(f"/api/ops/conversations/{first}/call", json={"agent": "fatima"}).json()["placed"]
    resp = voice_app.post(f"/api/ops/conversations/{second}/call", json={"agent": "fatima"})
    assert resp.status_code == 429 and "VOICE_MAX_CALLS_PER_HOUR" in resp.json()["detail"]
    assert len(voice_app.twilio.requests) == 1


async def test_simultaneous_calls_cannot_exceed_the_hourly_cap(voice_env, monkeypatch):
    monkeypatch.setattr(settings, "voice_max_calls_per_hour", 1)
    posted = []

    async def slow_twilio(request: httpx.Request) -> httpx.Response:
        posted.append(request)
        await asyncio.sleep(0.05)  # both calls are in flight at once
        return httpx.Response(201, json={"sid": f"CA{len(posted):032d}", "status": "queued"})

    a, b = make_conversation(), make_conversation(awb="DLVVOICE0002")
    results = await asyncio.gather(
        voice.place_call(a, db.get_ndr(a["ndr_id"]), transport=httpx.MockTransport(slow_twilio)),
        voice.place_call(b, db.get_ndr(b["ndr_id"]), transport=httpx.MockTransport(slow_twilio)))
    assert sorted(r["placed"] for r in results) == [False, True] and len(posted) == 1
