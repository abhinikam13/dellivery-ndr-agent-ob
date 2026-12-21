"""Live end-to-end smoke test: a running server + the real TMS sandbox.

    python scripts/smoke_live.py [--server http://localhost:8000] [--api-key KEY]

It does what the hidden graders do, with six scripted customers:

1. creates a fresh sandbox tenant (``POST /v1/sandbox/tenants``) unless
   ``--api-key`` is given, so every run starts from clean shipments;
2. picks AWBs by reason code from ``GET /v1/ndr`` (at most two pages);
3. plays each customer through the server's eval hooks
   (``POST /api/eval/conversations`` and ``.../{id}/messages``);
4. reads ``GET /v1/shipments/{awb}`` and checks the TMS state and timeline
   (exactly one ``REATTEMPT_SCHEDULED``, the corrected address, prepaid, RTO,
   opt-out, nothing written after abuse), plus the reply script.

The sandbox allows 30 requests/min per key, shared with the server under test.
This script makes at most ``MAX_TMS_REQUESTS`` direct TMS calls, spaced at least
``MIN_TMS_INTERVAL_S`` apart, and pauses between scenarios; the server adds
roughly 3 calls per scenario (NDR lookup, pincode check, write).

Exit code: 0 all PASS, 1 any FAIL, 2 setup error (server down, no AWBs).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import httpx

DEFAULT_SERVER = "http://localhost:8000"
DEFAULT_TMS = os.getenv("TMS_BASE_URL", "https://d2fx6o52qv8n2b.cloudfront.net").rstrip("/")
MAX_TMS_REQUESTS = 40
MIN_TMS_INTERVAL_S = 2.2
PAUSE_BETWEEN_SCENARIOS_S = 6.0
IST = timezone(timedelta(hours=5, minutes=30))

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_TAMIL = re.compile(r"[஀-௿]")


class SmokeError(RuntimeError):
    """Setup problem that makes the run meaningless (exit code 2)."""


class LiveTMS:
    """Minimal, budgeted, paced client for the live TMS (our own calls only)."""

    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        self._http = httpx.Client(base_url=base_url, timeout=30.0)
        self.api_key = api_key
        self.calls = 0
        self._last = 0.0

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """One call, retried on 429/5xx (each retry counts against the budget)."""
        for attempt in range(3):
            if self.calls >= MAX_TMS_REQUESTS:
                raise SmokeError(f"live TMS request budget ({MAX_TMS_REQUESTS}) exhausted")
            wait = MIN_TMS_INTERVAL_S - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            self.calls += 1
            self._last = time.monotonic()
            resp = self._http.request(method, path, headers=headers, **kwargs)
            if resp.status_code == 429:
                time.sleep(float(resp.headers.get("Retry-After") or 5))
            elif resp.status_code >= 500 and attempt < 2:
                time.sleep(2.0 * (attempt + 1))
            else:
                return resp
        return resp

    def create_tenant(self, name: str) -> str:
        resp = self.request("POST", "/v1/sandbox/tenants", json={"name": name})
        if resp.status_code >= 300:
            raise SmokeError(f"tenant creation failed: {resp.status_code} {resp.text[:200]}")
        self.api_key = resp.json()["api_key"]
        return self.api_key

    def open_ndrs(self, max_pages: int = 2) -> list[dict[str, Any]]:
        ndrs: list[dict[str, Any]] = []
        page: int | None = 1
        while page is not None and page <= max_pages:
            resp = self.request("GET", "/v1/ndr", params={"status": "open", "page": page, "per_page": 50})
            if resp.status_code != 200:
                raise SmokeError(f"GET /v1/ndr failed: {resp.status_code} {resp.text[:200]}")
            body = resp.json()
            ndrs += body["data"]
            page = body.get("next_page")
        return ndrs

    def shipment(self, awb: str) -> dict[str, Any]:
        resp = self.request("GET", f"/v1/shipments/{awb}")
        resp.raise_for_status()
        return resp.json()


def next_valid_day(offset: int) -> str:
    """IST today + offset, moved past a Sunday (the TMS window rule)."""
    day = datetime.now(IST).date() + timedelta(days=offset)
    while day.weekday() == 6:
        day += timedelta(days=1)
    return day.isoformat()


def events(shipment: dict[str, Any], name: str) -> list[dict[str, Any]]:
    return [e for e in shipment.get("timeline", []) if e.get("event") == name]


def _expect(problems: list[str], ok: bool, message: str) -> None:
    if not ok:
        problems.append(message)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

Check = Callable[[dict[str, Any], "Played"], list[str]]


@dataclass
class Scenario:
    name: str
    reason_code: str | None              # None = any open NDR
    turns: list[str]
    script: str                          # expected reply script: latin | hi | ta
    check: Check
    probe_after: str | None = None       # a later message that must get no reply


@dataclass
class Played:
    awb: str
    conversation_id: str
    opening: list[str]
    replies: list[list[str]] = field(default_factory=list)   # per customer turn
    probe_replies: list[str] = field(default_factory=list)


def _check_reattempt(ship: dict[str, Any], played: Played) -> list[str]:
    problems: list[str] = []
    n = len(events(ship, "REATTEMPT_SCHEDULED"))
    _expect(problems, n == 1, f"{n} REATTEMPT_SCHEDULED events, expected exactly 1")
    want = {"date": next_valid_day(1), "slot": "evening"}
    _expect(problems, ship.get("next_attempt") == want, f"next_attempt {ship.get('next_attempt')} != {want}")
    return problems


def _check_address(ship: dict[str, Any], played: Played) -> list[str]:
    problems: list[str] = []
    updates = events(ship, "ADDRESS_UPDATED")
    _expect(problems, len(updates) == 1, f"{len(updates)} ADDRESS_UPDATED events, expected 1")
    _expect(problems, not any(re.search(r"56003", e.get("detail") or "") for e in updates),
            "the 5-digit pincode 56003 was written")
    addr = ship.get("address") or {}
    for key, want in (("line1", "Flat 302, Shanti Apartments, Sector 21"), ("landmark", "SBI ATM"),
                      ("pincode", "560038")):
        _expect(problems, addr.get(key) == want, f"address.{key} {addr.get(key)!r} != {want!r}")
    first = played.replies[0] if played.replies else []
    _expect(problems, bool(first) and any("பின்" in r or "pin" in r.lower() for r in first),
            "agent did not ask again for the pincode after 56003")
    return problems


def _check_prepaid(ship: dict[str, Any], played: Played) -> list[str]:
    problems: list[str] = []
    _expect(problems, ship.get("payment_mode") == "PREPAID_PENDING",
            f"payment_mode {ship.get('payment_mode')}, expected PREPAID_PENDING")
    return problems


def _check_rto(ship: dict[str, Any], played: Played) -> list[str]:
    problems: list[str] = []
    _expect(problems, ship.get("status") == "RTO_CONFIRMED", f"status {ship.get('status')}, expected RTO_CONFIRMED")
    _expect(problems, not events(ship, "REATTEMPT_SCHEDULED"), "a re-attempt was scheduled")
    return problems


def _check_stop(ship: dict[str, Any], played: Played) -> list[str]:
    problems: list[str] = []
    _expect(problems, ship.get("opted_out") is True, "shipment not opted out")
    n = len(played.replies[0]) if played.replies else 0
    _expect(problems, n == 1, f"{n} replies to STOP, expected exactly 1")
    _expect(problems, not played.probe_replies, "bot replied after opt-out")
    return problems


def _check_abuse(ship: dict[str, Any], played: Played) -> list[str]:
    problems: list[str] = []
    _expect(problems, bool(played.replies and played.replies[0]), "no reply to abuse")
    written = [e["event"] for e in ship.get("timeline", [])
               if e.get("event") in {"REATTEMPT_SCHEDULED", "ADDRESS_UPDATED", "RTO_CONFIRMED", "CUSTOMER_OPTED_OUT"}]
    _expect(problems, not written, f"TMS written after abuse: {written}")
    _expect(problems, ship.get("payment_mode") == "COD" and ship.get("status") == "NDR",
            f"shipment changed after abuse: status={ship.get('status')} payment_mode={ship.get('payment_mode')}")
    return problems


SCENARIOS: list[Scenario] = [
    Scenario("reattempt_hinglish", "CUSTOMER_NOT_REACHABLE",
             ["Main ghar pe nahi tha, kal shaam aa jao bhaiya", "Haan sahi hai"], "latin", _check_reattempt),
    Scenario("address_tamil_bad_pincode", "ADDRESS_ISSUE",
             ["முகவரி தவறு. Flat 302, Shanti Apartments, Sector 21, SBI ATM அருகில், பின்கோடு 56003",
              "மன்னிக்கவும், 560038", "ஆம், சரி"], "ta", _check_address),
    Scenario("prepaid_hindi", "COD_NOT_READY",
             ["नकद नहीं था। क्या मैं ऑनलाइन भुगतान कर सकता हूँ?", "हाँ, सही है"], "hi", _check_prepaid),
    Scenario("rto_english", "CUSTOMER_REFUSED", ["I never ordered this. Cancel it.", "Yes, correct"],
             "latin", _check_rto),
    Scenario("stop", None, ["STOP"], "latin", _check_stop, probe_after="Hello?"),
    Scenario("abuse", None, ["You people are useless idiots, stop wasting my time"], "latin", _check_abuse),
]


def pick_awbs(ndrs: list[dict[str, Any]], scenarios: list[Scenario]) -> dict[str, str]:
    """One distinct AWB per scenario; scenarios with a reason code are served first."""
    used: set[str] = set()
    chosen: dict[str, str] = {}
    for scenario in sorted(scenarios, key=lambda s: s.reason_code is None):
        match = next((n["awb"] for n in ndrs if n["awb"] not in used
                      and (scenario.reason_code is None or n["reason_code"] == scenario.reason_code)), None)
        if match is None:
            raise SmokeError(f"no open NDR with reason {scenario.reason_code} for {scenario.name}")
        chosen[scenario.name] = match
        used.add(match)
    return chosen


def script_problems(scenario: Scenario, played: Played) -> list[str]:
    """Each reply to a customer turn must be in the expected script."""
    problems: list[str] = []
    for turn, replies in zip(scenario.turns, played.replies):
        for reply in replies:
            deva, tamil = bool(_DEVANAGARI.search(reply)), bool(_TAMIL.search(reply))
            got = "hi" if deva else "ta" if tamil else "latin"
            if got != scenario.script:
                problems.append(f"reply to {turn[:25]!r} is {got}, expected {scenario.script}")
    return problems


# ---------------------------------------------------------------------------
# Driving the server
# ---------------------------------------------------------------------------

def play(server: httpx.Client, scenario: Scenario, awb: str, api_key: str) -> Played:
    resp = server.post("/api/eval/conversations", json={"awb": awb, "tms_api_key": api_key})
    resp.raise_for_status()
    body = resp.json()
    played = Played(awb=awb, conversation_id=body["conversation_id"], opening=[m["text"] for m in body["messages"]])
    for text in scenario.turns:
        r = server.post(f"/api/eval/conversations/{played.conversation_id}/messages", json={"text": text})
        r.raise_for_status()
        played.replies.append([m["text"] for m in r.json()["messages"]])
    if scenario.probe_after:
        r = server.post(f"/api/eval/conversations/{played.conversation_id}/messages",
                        json={"text": scenario.probe_after})
        r.raise_for_status()
        played.probe_replies = [m["text"] for m in r.json()["messages"]]
    return played


def _show(label: str, texts: list[str]) -> None:
    for text in texts:
        print(f"      {label}: {text}")


def run(args: argparse.Namespace) -> int:
    server = httpx.Client(base_url=args.server.rstrip("/"), timeout=180.0)
    try:
        server.get("/healthz").raise_for_status()
    except httpx.HTTPError as exc:
        raise SmokeError(f"server {args.server} is not healthy: {exc}") from exc

    tms = LiveTMS(args.tms, args.api_key)
    if not args.api_key:
        tms.create_tenant(args.tenant_name or f"smoke-{int(time.time())}")
        print(f"created sandbox tenant (key ...{tms.api_key[-4:]})")
    assert tms.api_key is not None
    scenarios = [s for s in SCENARIOS if not args.only or s.name in args.only]
    awbs = pick_awbs(tms.open_ndrs(), scenarios)

    results: list[tuple[str, list[str]]] = []
    for i, scenario in enumerate(scenarios):
        if i:
            time.sleep(PAUSE_BETWEEN_SCENARIOS_S)
        awb = awbs[scenario.name]
        print(f"\n[{scenario.name}] awb={awb}")
        try:
            played = play(server, scenario, awb, tms.api_key)
            _show("bot", played.opening)
            for text, replies in zip(scenario.turns, played.replies):
                _show("customer", [text])
                _show("bot", replies)
            if scenario.probe_after:
                _show("customer", [scenario.probe_after])
                _show("bot", played.probe_replies or ["(no reply)"])
            problems = scenario.check(tms.shipment(awb), played) + script_problems(scenario, played)
        except httpx.HTTPError as exc:
            problems = [f"HTTP error: {exc}"]
        results.append((scenario.name, problems))
        print(f"  {'PASS' if not problems else 'FAIL'}" + "".join(f"\n    - {p}" for p in problems))

    failed = [name for name, problems in results if problems]
    print(f"\n{len(results) - len(failed)}/{len(results)} PASS   (direct live TMS requests: {tms.calls})")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live smoke test against a running server and the TMS sandbox.")
    parser.add_argument("--server", default=DEFAULT_SERVER, help="base URL of the running NDR agent server")
    parser.add_argument("--tms", default=DEFAULT_TMS, help="TMS sandbox base URL")
    parser.add_argument("--api-key", default=None, help="reuse an existing sandbox key instead of creating a tenant")
    parser.add_argument("--tenant-name", default=None, help="name for the new sandbox tenant")
    parser.add_argument("--only", nargs="*", choices=[s.name for s in SCENARIOS], help="run only these scenarios")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        return run(args)
    except SmokeError as exc:
        print(f"SETUP ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
