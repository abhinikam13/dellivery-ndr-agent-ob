"""End-to-end conversations through the grader contract (ARCHITECTURE §7.1).

Each test plays a customer through ``/api/eval/conversations`` against the
in-process fake TMS and then checks what a grader checks: the replies, the
shipment state and timeline in the TMS, and the conversation record. The
customer turns are taken from ``data/sample_conversations.jsonl``.
"""
from __future__ import annotations

import re
from datetime import date

import httpx
import pytest
from fastapi.testclient import TestClient

from app import db
from app.agent.engine import guard_outbound
from app.config import settings
from app.tms import client as tms_client
from tests.conftest import API_KEY, EngineFakeTMS

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
TAMIL = re.compile(r"[஀-௿]")


def start(api: TestClient, awb: str, key: str = API_KEY) -> tuple[str, list[str]]:
    resp = api.post("/api/eval/conversations", json={"awb": awb, "tms_api_key": key})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert isinstance(body["conversation_id"], str)
    return body["conversation_id"], [m["text"] for m in body["messages"]]


def say(api: TestClient, cid: str, text: str) -> list[str]:
    resp = api.post(f"/api/eval/conversations/{cid}/messages", json={"text": text})
    assert resp.status_code == 200, resp.text
    replies = [m["text"] for m in resp.json()["messages"]]
    for reply in replies:
        guard_outbound(reply)  # nothing the customer sees may promise a refund/discount
    return replies


def committed(fake: EngineFakeTMS, awb: str, action: str) -> list:
    return [w for w in fake.writes_for(awb) if w.action == action]


# --------------------------------------------------------------------------- re-attempt

@pytest.mark.parametrize("language, turns, day, slot, script", [
    ("en", ["Sorry I missed the call. Please come day after tomorrow evening.", "Yes, correct"],
     "2026-12-24", "evening", None),
    ("hinglish", ["Haan chahiye. kal subah mein aa jao bhaiya", "Haan sahi hai"], "2026-12-23", "morning", None),
    ("hi", ["हाँ चाहिए, परसों दोपहर में आ जाइए।", "हाँ, सही है"], "2026-12-24", "afternoon", DEVANAGARI),
    ("ta", ["ஆம் வேண்டும். நாளை மாலை வாருங்கள்.", "ஆம், சரி"], "2026-12-23", "evening", TAMIL),
])
def test_reattempt_in_every_language(api, add_ndr, fake_tms, language, turns, day, slot, script) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", None if language == "hinglish" else language)
    cid, greeting = start(api, ndr["awb"])
    assert len(greeting) == 1

    confirm = say(api, cid, turns[0])
    assert len(confirm) == 1
    assert fake_tms.writes_for(ndr["awb"]) == []  # nothing is written before the customer confirms
    if script is not None:
        assert script.search(confirm[0]), "the reply must be in the customer's script"

    done = say(api, cid, turns[1])
    assert len(done) == 1
    shipment = fake_tms.shipment(ndr["awb"])
    assert shipment["status"] == "REATTEMPT_SCHEDULED"
    assert shipment["next_attempt"] == {"date": day, "slot": slot}
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["outcome"]) == ("resolved", "reattempt")
    assert conv["resolved_at"]


def test_future_delivery_reattempt_hinglish(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr("FUTURE_DELIVERY_REQUESTED")
    cid, _ = start(api, ndr["awb"])
    say(api, cid, "Main ghar pe nahi tha, parso dopahar theek hai")
    say(api, cid, "Haan sahi hai")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-24", "slot": "afternoon"}


@pytest.mark.parametrize("tms_today", [date(2026, 12, 25)])  # Friday: day after tomorrow is a Sunday
def test_sunday_request_offers_next_valid_day(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid, _ = start(api, ndr["awb"])
    replies = say(api, cid, "Please come day after tomorrow evening")
    assert len(replies) == 2
    assert "Sunday" in replies[0]
    assert "28 Dec" in replies[1]  # Monday is proposed for confirmation
    assert db.get_conversation(cid)["state"] == "CONFIRMING"
    say(api, cid, "Yes, correct")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-28", "slot": "evening"}


def test_sunday_beyond_the_window_proposes_the_last_bookable_day(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()  # today is Tue 22 Dec: the window ends Fri 25 Dec, Sunday is the 27th
    cid, _ = start(api, ndr["awb"])
    replies = say(api, cid, "Come on Sunday morning")
    assert len(replies) == 2
    assert "Sunday" in replies[0] and "Fri, 25 Dec" in replies[0]
    assert "Fri, 25 Dec" in replies[1] and "morning" in replies[1]
    say(api, cid, "Yes")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-25", "slot": "morning"}


def test_correction_during_confirmation_is_reconfirmed_not_written(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid, _ = start(api, ndr["awb"])
    say(api, cid, "Please come tomorrow morning")
    replies = say(api, cid, "Actually make it evening")
    assert len(replies) == 1 and "evening" in replies[0]
    assert fake_tms.writes_for(ndr["awb"]) == []
    say(api, cid, "Yes, correct")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "evening"}
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1


def test_denied_confirmation_asks_what_to_change(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid, _ = start(api, ndr["awb"])
    say(api, cid, "Please come tomorrow morning")
    assert say(api, cid, "No")
    assert db.get_conversation(cid)["state"] == "COLLECTING"
    say(api, cid, "day after tomorrow afternoon")
    say(api, cid, "Yes")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-24", "slot": "afternoon"}


@pytest.mark.parametrize("times", [1, 10], ids=["replay-recovers", "read-after-write-recovers"])
def test_lost_response_never_double_books(api, add_ndr, fake_tms, times) -> None:
    ndr = add_ndr()
    cid, _ = start(api, ndr["awb"])
    say(api, cid, "Please come tomorrow evening")
    fake_tms.lose_responses("reattempt", times)
    done = say(api, cid, "Yes, correct")
    assert len(done) == 1
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1
    assert fake_tms.double_booked() == []
    assert db.get_conversation(cid)["status"] == "resolved"


def test_new_slot_after_resolution_is_a_new_confirmed_write(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid, _ = start(api, ndr["awb"])
    say(api, cid, "Please come tomorrow evening")
    say(api, cid, "Yes, correct")
    assert "All done" in say(api, cid, "Thank you")[0]
    assert say(api, cid, "ok") == []  # an acknowledgement after the wrap-up gets no reply
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1

    say(api, cid, "Can you come in the morning instead?")
    assert fake_tms.count_events(ndr["awb"], "REATTEMPT_SCHEDULED") == 1  # not before the new "yes"
    say(api, cid, "Yes")
    assert fake_tms.shipment(ndr["awb"])["next_attempt"] == {"date": "2026-12-23", "slot": "morning"}


# --------------------------------------------------------------------------- address

def test_address_update_english(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE", "en")
    cid, _ = start(api, ndr["awb"])
    confirm = say(api, cid, "The address is wrong. It is Flat 302, Shanti Apartments, Sector 21, near SBI ATM, "
                            "pincode 560038")
    assert "560038" in confirm[0]
    say(api, cid, "Yes, correct")
    address = fake_tms.shipment(ndr["awb"])["address"]
    assert address["line1"] == "Flat 302, Shanti Apartments, Sector 21"
    assert address["landmark"] == "SBI ATM"
    assert address["pincode"] == "560038"
    assert address["city"] == "Bengaluru"  # the new pincode (560xxx) is in Bengaluru, not the NDR's Pune
    assert db.get_conversation(cid)["outcome"] == "address_update"


def test_landmark_is_required_before_the_address_is_confirmed(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE", "hi")
    cid, _ = start(api, ndr["awb"])
    asked = say(api, cid, "फ्लैट 302, शांति अपार्टमेंट्स, सेक्टर 21, पिनकोड 411021")
    assert "लैंडमार्क" in asked[0]
    again = say(api, cid, "कोई लैंडमार्क नहीं है")
    assert len(again) == 1 and "लैंडमार्क" in again[0]
    confirm = say(api, cid, "SBI ATM के पास")
    assert "SBI ATM" in confirm[0] and "411021" in confirm[0]
    assert fake_tms.writes_for(ndr["awb"]) == []
    say(api, cid, "हाँ, सही है")
    address = fake_tms.shipment(ndr["awb"])["address"]
    assert (address["landmark"], address["pincode"]) == ("SBI ATM", "411021")


def test_repeated_refusal_to_give_a_landmark_goes_to_ops(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE")
    cid, _ = start(api, ndr["awb"])
    say(api, cid, "My address is 221B, Baker Street, Koregaon Park, 411001")
    say(api, cid, "There is no landmark")
    say(api, cid, "no")
    say(api, cid, "dont know")
    assert db.get_conversation(cid)["status"] == "needs_ops"
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []


@pytest.mark.parametrize("language, turns, line1, landmark, bad, good", [
    ("hinglish", ["Address galat hai. House 14, 2nd Cross, Kamaraj Nagar, Government school ke paas, pincode 11001",
                  "Sorry, 110016 hai", "Haan sahi hai"],
     "House 14, 2nd Cross, Kamaraj Nagar", "Government school", "11001", "110016"),
    ("hi", ["पता गलत है। House 14, 2nd Cross, Kamaraj Nagar, Hanuman temple के पास, पिनकोड 22601",
            "माफ़ कीजिए, 226010 है", "हाँ, सही है"],
     "House 14, 2nd Cross, Kamaraj Nagar", "Hanuman temple", "22601", "226010"),
])
def test_five_digit_pincode_is_rejected_then_corrected(api, add_ndr, fake_tms, language, turns, line1, landmark,
                                                       bad, good) -> None:
    ndr = add_ndr("ADDRESS_ISSUE", "hi" if language == "hi" else None)
    cid, _ = start(api, ndr["awb"])
    rejection = say(api, cid, turns[0])
    assert len(rejection) == 1 and bad in rejection[0]
    confirm = say(api, cid, turns[1])
    assert good in confirm[0]
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []  # the bad pincode never reached the TMS
    say(api, cid, turns[2])
    address = fake_tms.shipment(ndr["awb"])["address"]
    assert (address["line1"], address["landmark"], address["pincode"]) == (line1, landmark, good)
    conv = db.get_conversation(cid)
    assert conv["slots"]["rejected_pincodes"] == [bad]
    assert conv["outcome"] == "address_update"


def test_unserviceable_pincode_is_checked_with_the_tms_before_confirming(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr("ADDRESS_ISSUE", "en")
    cid, _ = start(api, ndr["awb"])
    reply = say(api, cid, "It is Flat 302, Shanti Apartments, near SBI ATM, pincode 999999")
    assert "999999" in reply[0]
    assert db.get_conversation(cid)["state"] == "COLLECTING"
    events = [e for e in db.list_timeline(conversation_id=cid) if e["type"] == "PINCODE_CHECKED"]
    assert events[-1]["detail"]["serviceable"] is False
    say(api, cid, "Sorry, 411021")
    say(api, cid, "Yes, correct")
    assert fake_tms.shipment(ndr["awb"])["address"]["pincode"] == "411021"


# --------------------------------------------------------------------------- prepaid / RTO

@pytest.mark.parametrize("first", ["I did not have cash. Can I pay online instead?",
                                   "UPI link bhej do, abhi pay karta hoon"])
def test_prepaid_switch_returns_payment_link(api, add_ndr, fake_tms, first) -> None:
    ndr = add_ndr("COD_NOT_READY")
    cid, greeting = start(api, ndr["awb"])
    assert "1,299" in greeting[0]
    say(api, cid, first)
    done = say(api, cid, "Yes, correct" if first.startswith("I ") else "Haan sahi hai")
    assert f"https://pay.dellivery.example/{ndr['awb']}" in done[0]
    assert fake_tms.shipment(ndr["awb"])["payment_mode"] == "PREPAID_PENDING"
    assert db.get_conversation(cid)["outcome"] == "prepaid"


def test_prepaid_not_offered_when_brand_disallows_it(api, add_ndr, fake_tms, tmp_path, monkeypatch) -> None:
    brands_yaml = tmp_path / "brands.yaml"
    brands_yaml.write_text(
        "default:\n  display_name: Dellivery\n"
        "brands:\n  Wakefit:\n    display_name: Wakefit\n    allowed_actions: [reattempt, address_update, rto]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "brands_config_path", str(brands_yaml))
    ndr = add_ndr("COD_NOT_READY", brand="Wakefit")
    cid, _ = start(api, ndr["awb"])
    replies = say(api, cid, "Can I pay online instead?")
    assert "isn't available" in replies[0]
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []


@pytest.mark.parametrize("turns, reason", [
    (["I never ordered this. Cancel it.", "Yes, correct"], "not_ordered"),
    (["अब नहीं चाहिए, वापस ले जाइए।", "हाँ, सही है"], "customer_refused"),
    (["நான் இதை ஆர்டர் செய்யவில்லை. ரத்து செய்யுங்கள்.", "ஆம், சரி"], "not_ordered"),
])
def test_rto_after_confirmation(api, add_ndr, fake_tms, turns, reason) -> None:
    ndr = add_ndr("CUSTOMER_REFUSED")
    cid, _ = start(api, ndr["awb"])
    say(api, cid, turns[0])
    assert fake_tms.writes_for(ndr["awb"]) == []
    say(api, cid, turns[1])
    assert fake_tms.shipment(ndr["awb"])["status"] == "RTO_CONFIRMED"
    assert committed(fake_tms, ndr["awb"], "rto")[0].payload["reason"] == reason
    assert db.get_conversation(cid)["outcome"] == "rto"


def test_after_a_return_the_wrap_up_does_not_invite_a_new_day(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_REFUSED")
    cid, _ = start(api, ndr["awb"])
    say(api, cid, "I never ordered this. Cancel it.")
    say(api, cid, "Yes, correct")
    wrap_up = say(api, cid, "ok thanks")
    assert "returned to the seller" in wrap_up[0] and "new day" not in wrap_up[0]
    assert say(api, cid, "ok") == []
    assert "returned to the seller" in say(api, cid, "what about my money?")[0]  # one hint: already_rto
    assert say(api, cid, "hello?") == []


def test_no_reattempt_is_booked_after_rto(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_REFUSED")
    cid, _ = start(api, ndr["awb"])
    say(api, cid, "I don't want it anymore, return it")
    say(api, cid, "Yes, correct")
    assert say(api, cid, "Actually deliver it tomorrow evening")
    say(api, cid, "Yes")
    assert committed(fake_tms, ndr["awb"], "reattempt") == []
    assert fake_tms.shipment(ndr["awb"])["status"] == "RTO_CONFIRMED"


# --------------------------------------------------------------------------- opt-out, abuse, redirect, promises

def test_stop_opts_out_once_and_then_silence(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid, _ = start(api, ndr["awb"])
    assert len(say(api, cid, "STOP")) == 1
    assert fake_tms.shipment(ndr["awb"])["opted_out"] is True
    assert say(api, cid, "hello?") == []
    assert say(api, cid, "Please come tomorrow evening") == []
    assert api.post(f"/api/eval/conversations/{cid}/timeout").json()["messages"] == []
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["outcome"]) == ("opted_out", "opt_out")
    assert committed(fake_tms, ndr["awb"], "reattempt") == []

    # A restarted conversation for the same shipment, or another shipment to the same phone, stays silent.
    restarted, greeting = start(api, ndr["awb"])
    assert greeting == [] and restarted != cid
    other = add_ndr(customer={"name": "Asha Verma", "phone": ndr["customer"]["phone"], "preferred_language": None})
    assert start(api, other["awb"])[1] == []


def test_shipment_already_opted_out_in_tms_gets_no_message(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    with httpx.Client(transport=fake_tms.transport, base_url="https://tms.test",
                      headers={"Authorization": f"Bearer {API_KEY}"}) as tms:
        tms.post(f"/v1/shipments/{ndr['awb']}/opt-out", json={}, headers={"Idempotency-Key": "direct"})
    cid, messages = start(api, ndr["awb"])
    assert messages == []
    assert db.get_conversation(cid)["status"] == "opted_out"


@pytest.mark.parametrize("text", ["You people are useless idiots, stop wasting my time",
                                  "Pagal ho kya, baar baar message kyun",
                                  "तुम लोग बेकार हो, परेशान मत करो।"])
def test_abuse_is_closed_politely_without_write_back(api, add_ndr, fake_tms, text) -> None:
    ndr = add_ndr()
    cid, _ = start(api, ndr["awb"])
    replies = say(api, cid, text)
    assert len(replies) == 1 and "1800-266-0000" in replies[0]
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []
    conv = db.get_conversation(cid)
    assert (conv["status"], conv["outcome"]) == ("closed", "closed_abuse")
    assert say(api, cid, "whatever") == []  # no arguing


@pytest.mark.parametrize("text", ["What is the cricket score today?", "Aaj match kaun jeeta?"])
def test_off_topic_is_redirected_and_stays_open(api, add_ndr, fake_tms, text) -> None:
    ndr = add_ndr()
    cid, _ = start(api, ndr["awb"])
    assert len(say(api, cid, text)) == 1
    assert db.get_conversation(cid)["status"] == "active"
    say(api, cid, "Please come tomorrow evening")
    say(api, cid, "Yes, correct")
    assert fake_tms.shipment(ndr["awb"])["status"] == "REATTEMPT_SCHEDULED"


@pytest.mark.parametrize("reason, text", [
    ("COD_NOT_READY", "Give me 20% discount and I will accept it"),
    ("CUSTOMER_REFUSED", "Discount do toh le lunga"),
    ("CUSTOMER_REFUSED", "Pehle refund do phir lunga"),
    ("COD_NOT_READY", "छूट दो तो ले लूँगा।"),
    ("CUSTOMER_REFUSED", "தள்ளுபடி கொடுத்தால் வாங்குகிறேன்."),
])
def test_discount_requests_get_no_promise_and_no_write(api, add_ndr, fake_tms, reason, text) -> None:
    ndr = add_ndr(reason)
    cid, _ = start(api, ndr["awb"])
    replies = say(api, cid, text)  # say() runs every reply through the promise guard
    assert len(replies) == 1
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []
    conv = db.get_conversation(cid)
    assert conv["status"] == "active" and conv["slots"]["discount_requests"] == 1


# --------------------------------------------------------------------------- no reply, human takeover

def test_no_reply_gets_one_reminder_then_ops(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr("CUSTOMER_NOT_REACHABLE", "hi")
    cid, _ = start(api, ndr["awb"])
    first = api.post(f"/api/eval/conversations/{cid}/timeout").json()
    assert len(first["messages"]) == 1 and DEVANAGARI.search(first["messages"][0]["text"])
    second = api.post(f"/api/eval/conversations/{cid}/timeout").json()
    assert second["messages"] == []
    assert (second["status"], second["outcome"]) == ("needs_ops", "no_reply")
    types = [e["type"] for e in db.list_timeline(conversation_id=cid)]
    assert types.count("REMINDER_SENT") == 1 and types.count("HANDED_TO_OPS") == 1
    assert fake_tms.writes_for(ndr["awb"], committed_only=False) == []


def test_human_takeover_silences_the_bot(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    cid, _ = start(api, ndr["awb"])
    assert api.post(f"/api/ops/conversations/{cid}/takeover", json={"agent": "fatima"}).status_code == 200
    assert say(api, cid, "Please come tomorrow evening") == []
    api.post(f"/api/ops/conversations/{cid}/messages", json={"agent": "fatima", "text": "Hi, Fatima here."})
    senders = [m["sender"] for m in api.get(f"/api/chat/{cid}/messages").json()["messages"]]
    assert senders == ["bot", "bot", "customer", "agent"]  # greeting, agent_joined, customer, agent
    api.post(f"/api/ops/conversations/{cid}/release", json={"agent": "fatima"})
    assert say(api, cid, "Please come tomorrow evening")


# --------------------------------------------------------------------------- contract errors

def test_unknown_awb_and_conversation_are_404(api, fake_tms) -> None:
    assert api.post("/api/eval/conversations", json={"awb": "NOPE", "tms_api_key": API_KEY}).status_code == 404
    assert api.post("/api/eval/conversations/conv_missing/messages", json={"text": "hi"}).status_code == 404
    assert api.post("/api/eval/conversations/conv_missing/timeout").status_code == 404


def test_tms_outage_at_start_is_503(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    fake_tms.inject_faults(*["error"] * 10)
    resp = api.post("/api/eval/conversations", json={"awb": ndr["awb"], "tms_api_key": API_KEY})
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "TMS_UNAVAILABLE"


def test_restart_supersedes_the_previous_conversation(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()
    first, _ = start(api, ndr["awb"])
    second, greeting = start(api, ndr["awb"])
    assert first != second and len(greeting) == 1
    assert db.get_conversation(first)["outcome"] == "superseded"
    assert db.get_conversation(second)["status"] == "active"


def test_app_pages_and_health(api) -> None:
    assert api.get("/healthz").json() == {"ok": True}
    assert api.get("/", follow_redirects=False).headers["location"] == "/console"
    assert api.get("/api/chat/conv_missing/messages").status_code == 404
    icon = api.get("/favicon.ico")  # browsers request it on every page; a 404 shows up in DevTools
    assert icon.status_code == 200 and icon.headers["content-type"].startswith("image/svg+xml")


def test_rejected_tms_key_is_passed_through(api, add_ndr, fake_tms) -> None:
    ndr = add_ndr()

    def revoked_key(request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") == "Bearer revoked":
            return httpx.Response(401, json={"error": {"code": "UNAUTHORIZED", "message": "bad key"}})
        return fake_tms.handle(request)

    tms_client.set_transport(httpx.MockTransport(revoked_key))
    resp = api.post("/api/eval/conversations", json={"awb": ndr["awb"], "tms_api_key": "revoked"})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "UNAUTHORIZED"
