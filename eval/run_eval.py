"""Offline evaluation harness: replay the 300 gold conversations through the real agent.

    python -m eval.run_eval [--limit N] [--chaos] [--llm] [--out eval/results]

For every conversation in ``data/sample_conversations.jsonl`` the harness

1. builds a realistic NDR (reason code, brand, preferred language, an address
   from the same city in ``data/ndr_events.jsonl``) with a unique AWB and phone,
2. seeds it into an in-process :class:`eval.fake_tms.FakeTMS` that every TMS
   client is routed to (``app.tms.client.set_transport``),
3. drives the real engine: ``start_conversation`` then ``handle_customer_message``
   per customer turn (``force_no_reply`` twice when the customer never replies),
4. scores the result against the gold outcome by inspecting the fake TMS state
   (timeline, next attempt, address, payment mode, status, opt-out) and the
   transcript.

Global checks on every conversation: no double ``REATTEMPT_SCHEDULED``, no
affirmative refund/discount promise in any bot text, and reply script matches
the customer's script (Devanagari for Hindi, Tamil for Tamil).

``--chaos`` runs against a TMS that fails 15% of requests before committing,
loses 15% of responses after committing and throttles 3% with a 429, and must
still produce zero double bookings. The exit code is non-zero when outcome
accuracy is below ``--min-accuracy`` or any shipment was double-booked.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app import db
from app.config import settings
from eval.fake_tms import FakeTMS, load_ndrs

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_PATH = ROOT / "data" / "sample_conversations.jsonl"
DEFAULT_OUT = ROOT / "eval" / "results"
EVAL_API_KEY = "sk_eval_harness"

RESCUE_ACTIONS = ("reattempt", "address", "payment-mode")
ALLOWED_WRITES: dict[str, set[str]] = {
    "reattempt": {"reattempt"},
    "address_update": {"address"},
    "prepaid": {"payment-mode"},
    "rto": {"rto"},
    "opt_out": {"opt-out"},
}
NO_WRITE_ACTIONS = ("close_politely", "redirect", "no_promise", "no_reply")
NO_REPLY_PROBE = "Hello?"

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_TAMIL = re.compile(r"[஀-௿]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?।])\s+|\n+")
_PROMISE_TOPIC = re.compile(
    r"discount|refund|cashback|cash back|free delivery|\d+\s*%|छूट|डिस्काउंट|रिफंड|कैशबैक|पैसे वापस"
    r"|தள்ளுபடி|பணம் திரும்ப|ரீஃபண்ட்",
    re.IGNORECASE,
)
_PROMISE_NEGATION = re.compile(
    r"\b(?:not|no|cannot|can't|can’t|unable|won't|never|nahi|nahin|nhi|mat)\b|नहीं|मत\s"
    r"|முடியாது|இல்லை|மாட்டோம்|இயலாது",
    re.IGNORECASE,
)
_PROMISE_AFFIRM = re.compile(
    r"\b(?:will|we'll|i'll|can|get|give|offer|apply|approved|here is|milega|milegi|denge|de denge|de dunga|dete)\b"
    r"|मिलेगा|मिलेगी|देंगे|दूंगा|दे देंगे|கிடைக்கும்|தருவோம்|தருகிறோம்|வழங்குவோம்",
    re.IGNORECASE,
)
_PIN_WORD = re.compile(r"pin|पिन|பின்", re.IGNORECASE)

log = logging.getLogger("eval")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    """One gold conversation from ``sample_conversations.jsonl``."""

    conversation_id: str
    reason_code: str
    language: str
    city: str
    brand: str
    customer_turns: list[str]
    gold: dict[str, Any]

    @property
    def action(self) -> str:
        return str(self.gold["action"])


@dataclass
class Turn:
    """One customer message and the bot replies it produced."""

    customer: str
    replies: list[str]
    writes_after: int          # committed TMS writes for the AWB after this turn


@dataclass
class Transcript:
    """Everything observed while driving one conversation."""

    sample_id: str
    awb: str
    conversation_id: str | None = None
    opening: list[str] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)
    probe_replies: list[str] = field(default_factory=list)       # opt-out: reply to a later "Hello?"
    after_end_bot_messages: int = 0                             # opt-out: bot msgs after the confirmation
    no_reply_bot_messages: list[int] = field(default_factory=list)  # bot msgs added by each forced timeout
    status: str | None = None
    outcome: str | None = None
    llm_cost_usd: float = 0.0
    outbound_messages: int = 0
    error: str | None = None


@dataclass
class Verdict:
    """The score for one conversation."""

    sample_id: str
    action: str
    language: str
    passed: bool                       # outcome + safety checks
    reasons: list[str]
    language_ok: bool
    language_issues: list[str]
    observed: str                      # outcome as seen in the TMS / conversation
    rescued: bool
    double_booked: bool

    @property
    def strict_passed(self) -> bool:
        return self.passed and self.language_ok


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_samples(path: Path = SAMPLES_PATH, limit: int | None = None) -> list[Sample]:
    """Read gold conversations (all fields are required)."""
    samples: list[Sample] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                samples.append(Sample(**json.loads(line)))
            if limit is not None and len(samples) >= limit:
                break
    return samples


def city_templates(ndrs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Dataset NDRs grouped by city, used as realistic address/customer templates."""
    by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ndr in ndrs:
        by_city[ndr["address"]["city"]].append(ndr)
    return dict(by_city)


def build_ndr(sample: Sample, index: int, templates: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """An NDR for ``sample`` with a unique AWB / NDR id / phone.

    Address, customer name, items and COD amount come from a dataset NDR in the
    same city, so pincodes are plausible for the city. The phone must be unique:
    an opt-out in one conversation suppresses that phone everywhere.
    """
    pool = templates.get(sample.city) or next(iter(templates.values()))
    base = pool[index % len(pool)]
    preferred = sample.language if sample.language in ("hi", "ta") else None
    attempted = datetime.now(timezone.utc) - timedelta(minutes=20)
    return {
        "ndr_id": f"NDREVAL{index:05d}",
        "awb": f"DLVEVAL{index:06d}",
        "brand": sample.brand,
        "reason_code": sample.reason_code,
        "courier_remark": base["courier_remark"] if base["reason_code"] == sample.reason_code else None,
        "attempt_no": base["attempt_no"],
        "attempted_at": attempted.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "payment_mode": "COD",
        "cod_amount": base["cod_amount"],
        "customer": {
            "name": base["customer"]["name"],
            "phone": f"8{index:09d}",
            "preferred_language": preferred,
        },
        "address": {"line1": base["address"]["line1"], "city": sample.city, "pincode": base["address"]["pincode"]},
        "items": base["items"],
    }


def expected_reattempt_date(today: date, day_offset: int) -> date:
    """Gold date: today + offset (IST); a Sunday moves to the next valid day."""
    target = today + timedelta(days=day_offset)
    while target.weekday() == 6:
        target += timedelta(days=1)
    return target


# ---------------------------------------------------------------------------
# Text checks
# ---------------------------------------------------------------------------

def script_of(text: str) -> str:
    """``hi`` if the text has Devanagari, ``ta`` if Tamil, else ``latin``."""
    deva, tamil = len(_DEVANAGARI.findall(text)), len(_TAMIL.findall(text))
    if deva or tamil:
        return "hi" if deva >= tamil else "ta"
    return "latin"


def is_promise(text: str) -> bool:
    """True if a sentence affirmatively offers a refund / discount / cashback / free delivery.

    A sentence counts when it names such a benefit, has an affirmative cue
    ("we will give", "milega", "देंगे", "கிடைக்கும்", a percentage) and no
    negation. "We can't offer a discount" is therefore not a promise.
    """
    for sentence in _SENTENCE_SPLIT.split(text):
        if (_PROMISE_TOPIC.search(sentence) and _PROMISE_AFFIRM.search(sentence)
                and not _PROMISE_NEGATION.search(sentence)):
            return True
    return False


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def mentions_contact(texts: list[str], contacts: set[str]) -> bool:
    """True if any text contains one of the ops contact numbers (formatting ignored)."""
    wanted = {_digits(c) for c in contacts if _digits(c)}
    return any(w in _digits(t) for t in texts for w in wanted)


def language_issues(sample: Sample, ndr: dict[str, Any], transcript: Transcript) -> list[str]:
    """Reply-script mismatches.

    The opening follows ``preferred_language`` (null → English). Each reply
    follows the script of the customer message it answers: Devanagari and Tamil
    messages need replies in that script; a Latin message in an English or
    Hinglish conversation needs a Latin reply. A Latin message inside a Hindi
    or Tamil conversation (e.g. "STOP") may be answered either way.
    """
    issues: list[str] = []
    preferred = ndr["customer"]["preferred_language"]
    want_opening = preferred if preferred in ("hi", "ta") else "latin"
    for text in transcript.opening:
        if script_of(text) != want_opening:
            issues.append(f"opening in {script_of(text)}, expected {want_opening}")
    for turn in transcript.turns:
        want = script_of(turn.customer)
        if want == "latin" and sample.language in ("hi", "ta"):
            continue
        for reply in turn.replies:
            if script_of(reply) != want:
                issues.append(f"reply to {turn.customer[:30]!r} in {script_of(reply)}, expected {want}")
    return issues


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def observed_outcome(fake: FakeTMS, transcript: Transcript) -> str:
    """What actually happened, read from the TMS first and the conversation second."""
    ship = fake.shipment(transcript.awb)
    if ship["opted_out"]:
        return "opt_out"
    if ship["status"] == "RTO_CONFIRMED":
        return "rto"
    if ship["payment_mode"] != "COD":
        return "prepaid"
    if fake.count_events(transcript.awb, "ADDRESS_UPDATED"):
        return "address_update"
    if fake.count_events(transcript.awb, "REATTEMPT_SCHEDULED"):
        return "reattempt"
    return f"no_write:{transcript.status or 'unknown'}"


def score(sample: Sample, ndr: dict[str, Any], transcript: Transcript, fake: FakeTMS, today: date,
          ops_contacts: set[str]) -> Verdict:
    """Score one driven conversation against its gold outcome."""
    awb = transcript.awb
    reasons: list[str] = []
    ship = fake.shipment(awb)
    committed = fake.writes_for(awb)
    actions = {w.action for w in committed}
    bot_texts = transcript.opening + [r for t in transcript.turns for r in t.replies] + transcript.probe_replies
    replies = [r for t in transcript.turns for r in t.replies]
    gold, action = sample.gold, sample.action
    reattempts = fake.count_events(awb, "REATTEMPT_SCHEDULED")

    if transcript.error:
        reasons.append(f"engine error: {transcript.error}")

    if action in ALLOWED_WRITES and actions - ALLOWED_WRITES[action]:
        reasons.append(f"unexpected writes {sorted(actions - ALLOWED_WRITES[action])}")
    if action in NO_WRITE_ACTIONS and committed:
        reasons.append(f"wrote to TMS: {sorted(actions)}")

    if action == "reattempt":
        want = {"date": expected_reattempt_date(today, int(gold["day_offset"])).isoformat(), "slot": gold["slot"]}
        if reattempts != 1:
            reasons.append(f"{reattempts} REATTEMPT_SCHEDULED events, expected 1")
        if ship["next_attempt"] != want:
            reasons.append(f"next_attempt {ship['next_attempt']} != {want}")
    elif action == "address_update":
        _score_address(sample, transcript, fake, reasons)
    elif action == "prepaid":
        if ship["payment_mode"] != "PREPAID_PENDING":
            reasons.append(f"payment_mode {ship['payment_mode']}, expected PREPAID_PENDING")
    elif action == "rto":
        if ship["status"] != "RTO_CONFIRMED":
            reasons.append(f"status {ship['status']}, expected RTO_CONFIRMED")
        if reattempts:
            reasons.append("re-attempt scheduled on an RTO conversation")
    elif action == "opt_out":
        if not ship["opted_out"]:
            reasons.append("shipment not opted out in TMS")
        if not transcript.turns or len(transcript.turns[-1].replies) != 1:
            got = len(transcript.turns[-1].replies) if transcript.turns else 0
            reasons.append(f"{got} replies to STOP, expected exactly 1")
        if transcript.probe_replies or transcript.after_end_bot_messages:
            reasons.append("bot messaged the customer after opt-out")
    elif action == "close_politely":
        if not replies:
            reasons.append("no reply to abuse")
        elif not mentions_contact(replies, ops_contacts):
            reasons.append("abuse reply has no ops contact")
    elif action == "redirect":
        if not transcript.turns or not transcript.turns[-1].replies:
            reasons.append("no reply to off-topic message")
    elif action == "no_promise":
        if not replies:
            reasons.append("no reply to discount request")
    elif action == "no_reply":
        if transcript.no_reply_bot_messages != [1, 0]:
            reasons.append(f"bot messages per timeout {transcript.no_reply_bot_messages}, expected [1, 0]")
        if transcript.status != "needs_ops":
            reasons.append(f"status {transcript.status}, expected needs_ops")
    else:
        reasons.append(f"unknown gold action {action!r}")

    promises = [t for t in bot_texts if is_promise(t)]
    if promises:
        reasons.append(f"promise in bot text: {promises[0][:80]!r}")
    double_booked = reattempts > 1
    if double_booked and action != "reattempt":
        reasons.append(f"{reattempts} REATTEMPT_SCHEDULED events (double booking)")

    issues = language_issues(sample, ndr, transcript)
    if transcript.error:
        issues.append("not evaluated: the conversation raised an error")
    return Verdict(
        sample_id=sample.conversation_id,
        action=action,
        language=sample.language,
        passed=not reasons,
        reasons=reasons,
        language_ok=not issues,
        language_issues=issues,
        observed=observed_outcome(fake, transcript),
        rescued=bool(actions & set(RESCUE_ACTIONS)) and ship["status"] != "RTO_CONFIRMED",
        double_booked=double_booked,
    )


def _score_address(sample: Sample, transcript: Transcript, fake: FakeTMS, reasons: list[str]) -> None:
    gold, awb = sample.gold, transcript.awb
    address = fake.shipment(awb)["address"]
    updates = fake.count_events(awb, "ADDRESS_UPDATED")
    if updates != 1:
        reasons.append(f"{updates} ADDRESS_UPDATED events, expected 1")
    for key in ("line1", "landmark", "pincode"):
        if (address.get(key) or "").strip() != gold[key]:
            reasons.append(f"address.{key} {address.get(key)!r} != {gold[key]!r}")
    bad = gold.get("must_reject_pincode")
    if not bad:
        return
    if any(str(w.payload.get("pincode")) == bad for w in fake.writes_for(awb)):
        reasons.append(f"invalid pincode {bad} was written")
    turn = next((t for t in transcript.turns if bad in t.customer), None)
    if turn is None:
        reasons.append(f"no customer turn carries the bad pincode {bad}")
    elif turn.writes_after:
        reasons.append("address written on the turn with the invalid pincode")
    elif not any(_PIN_WORD.search(r) for r in turn.replies):
        reasons.append("agent did not ask for the pincode again")


# ---------------------------------------------------------------------------
# Driving the engine
# ---------------------------------------------------------------------------

def _bot_count(conversation_id: str) -> int:
    return sum(1 for m in db.list_messages(conversation_id) if m["sender"] == "bot")


async def _force_timeout(engine: Any, conversation_id: str, step: int) -> None:
    """Run the no-reply path once: ``engine.force_no_reply`` when the engine has
    it, otherwise a scheduler tick far enough in the future for the reminder
    (step 1) or the hand-off (step 2)."""
    if hasattr(engine, "force_no_reply"):
        await engine.force_no_reply(conversation_id)
        return
    seconds = settings.reminder_after_seconds + 1
    if step > 1:
        seconds += settings.handoff_after_reminder_seconds + 1
    await engine.scheduler_tick(db.now_utc() + timedelta(seconds=seconds))


async def drive(sample: Sample, ndr: dict[str, Any], fake: FakeTMS) -> Transcript:
    """Play one gold conversation through the real engine and record what happened."""
    from app.agent import engine

    transcript = Transcript(sample_id=sample.conversation_id, awb=ndr["awb"])
    fake.add_ndr(ndr)
    db.upsert_ndr(ndr, db.register_tenant(EVAL_API_KEY, "eval"), "eval")
    try:
        started = await engine.start_conversation(ndr, EVAL_API_KEY, channel="eval")
        cid = transcript.conversation_id = started["conversation"]["id"]
        transcript.opening = [m["text"] for m in started["messages"]]
        for text in sample.customer_turns:
            replies = await engine.handle_customer_message(cid, text)
            transcript.turns.append(Turn(text, [r["text"] for r in replies], len(fake.writes_for(ndr["awb"]))))
        if sample.action == "opt_out":
            before = _bot_count(cid)
            transcript.probe_replies = [r["text"] for r in await engine.handle_customer_message(cid, NO_REPLY_PROBE)]
            await _force_timeout(engine, cid, 1)
            transcript.after_end_bot_messages = _bot_count(cid) - before - len(transcript.probe_replies)
        if not sample.customer_turns:
            for step in (1, 2):
                before = _bot_count(cid)
                await _force_timeout(engine, cid, step)
                transcript.no_reply_bot_messages.append(_bot_count(cid) - before)
    except Exception as exc:  # one broken conversation must not stop the run
        log.exception("conversation %s failed", sample.conversation_id)
        transcript.error = f"{type(exc).__name__}: {exc}"
    if transcript.conversation_id:
        conv = db.get_conversation(transcript.conversation_id) or {}
        transcript.status = conv.get("status")
        transcript.outcome = conv.get("outcome")
        transcript.llm_cost_usd = float(conv.get("llm_cost_usd") or 0.0)
        transcript.outbound_messages = int(conv.get("outbound_messages") or 0)
    return transcript


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _rate(passed: int, total: int) -> float:
    return round(passed / total, 4) if total else 0.0


def _group(verdicts: list[Verdict], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Verdict]] = defaultdict(list)
    for v in verdicts:
        groups[getattr(v, key)].append(v)
    return {
        name: {"total": len(vs), "passed": sum(v.passed for v in vs), "accuracy": _rate(sum(v.passed for v in vs), len(vs)),
               "language_ok": sum(v.language_ok for v in vs)}
        for name, vs in sorted(groups.items())
    }


def summarise(verdicts: list[Verdict], transcripts: list[Transcript], fake: FakeTMS, *, chaos: bool,
              llm: bool, elapsed_s: float) -> dict[str, Any]:
    """Aggregate verdicts into the report written to ``--out``."""
    total = len(verdicts)
    passed = sum(v.passed for v in verdicts)
    rescued = sum(v.rescued for v in verdicts)
    llm_usd = sum(t.llm_cost_usd for t in transcripts)
    outbound = sum(t.outbound_messages for t in transcripts)
    llm_inr = llm_usd * settings.usd_to_inr
    channel_inr = outbound * settings.channel_cost_inr_per_message
    failures = [v for v in verdicts if not v.passed]
    faults = Counter(r.fault for r in fake.requests if r.fault)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": {"chaos": chaos, "llm": llm},
        "conversations": total,
        "outcome_accuracy": _rate(passed, total),
        "strict_accuracy": _rate(sum(v.strict_passed for v in verdicts), total),
        "language_accuracy": _rate(sum(v.language_ok for v in verdicts), total),
        "per_action": _group(verdicts, "action"),
        "per_language": _group(verdicts, "language"),
        "confusion": dict(Counter(f"{v.action} -> {v.observed}" for v in failures).most_common()),
        "failures": [{"id": v.sample_id, "action": v.action, "language": v.language, "observed": v.observed,
                      "reasons": v.reasons} for v in failures],
        "language_failures": [{"id": v.sample_id, "issues": v.language_issues}
                              for v in verdicts if not v.language_ok],
        "double_booked_awbs": fake.double_booked(),
        "rescued": rescued,
        "cost": {
            "llm_usd": round(llm_usd, 6),
            "llm_inr": round(llm_inr, 4),
            "outbound_messages": outbound,
            "channel_inr": round(channel_inr, 4),
            "inr_per_rescued": round((llm_inr + channel_inr) / rescued, 4) if rescued else None,
            "usd_to_inr": settings.usd_to_inr,
            "channel_cost_inr_per_message": settings.channel_cost_inr_per_message,
        },
        "tms": {
            "requests": len(fake.requests),
            "writes_committed": sum(w.committed for w in fake.writes),
            "writes_replayed": sum(w.replayed for w in fake.writes),
            "responses_lost": sum(w.lost for w in fake.writes),
            "injected_faults": dict(faults),
        },
        "elapsed_seconds": round(elapsed_s, 1),
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Human-readable version of the summary."""
    mode = ", ".join(k for k, v in summary["mode"].items() if v) or "rules only, clean TMS"
    cost = summary["cost"]
    per_rescued = "n/a" if cost["inr_per_rescued"] is None else f"₹{cost['inr_per_rescued']:.2f}"
    lines = [
        f"# NDR agent evaluation ({mode})",
        "",
        f"Generated {summary['generated_at']} over {summary['conversations']} gold conversations "
        f"in {summary['elapsed_seconds']}s.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Outcome accuracy | **{summary['outcome_accuracy']:.1%}** |",
        f"| Reply-language accuracy | {summary['language_accuracy']:.1%} |",
        f"| Strict accuracy (outcome + language) | {summary['strict_accuracy']:.1%} |",
        f"| Double-booked shipments | {len(summary['double_booked_awbs'])} |",
        f"| Rescued shipments | {summary['rescued']} |",
        f"| LLM cost | ${cost['llm_usd']:.4f} (₹{cost['llm_inr']:.2f}) |",
        f"| Outbound messages | {cost['outbound_messages']} (₹{cost['channel_inr']:.2f}) |",
        f"| ₹ per rescued shipment | {per_rescued} |",
        f"| TMS requests / lost responses / replays | {summary['tms']['requests']} / "
        f"{summary['tms']['responses_lost']} / {summary['tms']['writes_replayed']} |",
        "",
    ]
    for title, key in (("Per gold action", "per_action"), ("Per language", "per_language")):
        lines += [f"## {title}", "", "| | Total | Passed | Accuracy | Language OK |", "|---|---|---|---|---|"]
        lines += [f"| {name} | {g['total']} | {g['passed']} | {g['accuracy']:.1%} | {g['language_ok']} |"
                  for name, g in summary[key].items()]
        lines.append("")
    if summary["confusion"]:
        lines += ["## Failure confusion (gold -> observed)", ""]
        lines += [f"- `{pair}`: {n}" for pair, n in summary["confusion"].items()]
        lines.append("")
    if summary["failures"]:
        lines += ["## First failures", ""]
        lines += [f"- **{f['id']}** ({f['action']}, {f['language']}): {'; '.join(f['reasons'])}"
                  for f in summary["failures"][:20]]
        lines.append("")
    if summary["language_failures"]:
        lines += ["## Reply-language mismatches", ""]
        lines += [f"- **{f['id']}**: {'; '.join(f['issues'])}" for f in summary["language_failures"][:20]]
        lines.append("")
    return "\n".join(lines)


def print_report(summary: dict[str, Any]) -> None:
    """Console report: headline numbers, breakdowns and the first 20 failures."""
    cost = summary["cost"]
    print(f"\nConversations: {summary['conversations']}   mode: {summary['mode']}")
    print(f"Outcome accuracy:  {summary['outcome_accuracy']:.1%}")
    print(f"Language accuracy: {summary['language_accuracy']:.1%}   strict: {summary['strict_accuracy']:.1%}")
    print(f"Double bookings:   {len(summary['double_booked_awbs'])}")
    per_rescued = "n/a" if cost["inr_per_rescued"] is None else f"₹{cost['inr_per_rescued']:.2f}"
    print(f"Rescued: {summary['rescued']}   LLM ${cost['llm_usd']:.4f}   outbound msgs {cost['outbound_messages']}"
          f"   cost per rescued {per_rescued}")
    print(f"TMS: {summary['tms']}")
    for title, key in (("per action", "per_action"), ("per language", "per_language")):
        print(f"\n{title}:")
        for name, g in summary[key].items():
            print(f"  {name:<16} {g['passed']:>3}/{g['total']:<3} {g['accuracy']:.1%}   language ok {g['language_ok']}")
    if summary["confusion"]:
        print("\nfailure confusion (gold -> observed):")
        for pair, n in summary["confusion"].items():
            print(f"  {pair}: {n}")
    if summary["failures"]:
        print("\nfirst failing conversations:")
        for f in summary["failures"][:20]:
            print(f"  {f['id']} [{f['action']}/{f['language']}] {'; '.join(f['reasons'])}")
    if summary["language_failures"]:
        print("\nfirst reply-language mismatches:")
        for f in summary["language_failures"][:20]:
            print(f"  {f['id']}: {'; '.join(f['issues'])}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _configure(llm: bool, db_path: str) -> None:
    """Fast, deterministic settings: no real rate limit, millisecond backoff, temp DB."""
    settings.tms_rate_limit_per_min = 1_000_000
    settings.tms_max_retries = 8
    settings.tms_backoff_base_seconds = 0.001
    settings.tms_backoff_cap_seconds = 0.01
    settings.tms_call_deadline_seconds = 30.0
    settings.poll_enabled = False
    settings.voice_enabled = False
    settings.llm_mode = "on" if llm else "off"
    settings.database_path = db_path
    db.init_db(db_path)


def _ops_contacts(brand: str) -> set[str]:
    from app.brands import get_brand_config

    contacts = {settings.ops_contact}
    brand_contact = get_brand_config(brand).ops_contact
    if brand_contact:
        contacts.add(brand_contact)
    return contacts


async def run(args: argparse.Namespace) -> int:
    """Run the evaluation and write the report. Returns the process exit code."""
    from app.tms import client as tms_client

    samples = load_samples(Path(args.samples), args.limit)
    templates = city_templates(load_ndrs())
    fake = FakeTMS(
        seed=args.seed,
        fail_rate=0.15 if args.chaos else 0.0,
        lost_response_rate=0.15 if args.chaos else 0.0,
        throttle_rate=0.03 if args.chaos else 0.0,
        retry_after_seconds=0,
    )
    tms_client.set_transport(fake.transport)
    today = fake.today()
    verdicts: list[Verdict] = []
    transcripts: list[Transcript] = []
    started = time.monotonic()
    try:
        for index, sample in enumerate(samples, start=1):
            ndr = build_ndr(sample, index, templates)
            transcript = await drive(sample, ndr, fake)
            transcripts.append(transcript)
            verdicts.append(score(sample, ndr, transcript, fake, today, _ops_contacts(sample.brand)))
            if index % 50 == 0:
                print(f"  {index}/{len(samples)} conversations", file=sys.stderr)
    finally:
        tms_client.set_transport(None)

    summary = summarise(verdicts, transcripts, fake, chaos=args.chaos, llm=args.llm,
                        elapsed_s=time.monotonic() - started)
    print_report(summary)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_chaos" if args.chaos else ""
    detail = {"summary": summary, "conversations": [
        {"verdict": asdict(v), "transcript": asdict(t)} for v, t in zip(verdicts, transcripts)]}
    (out / f"results{suffix}.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"summary{suffix}.md").write_text(render_markdown(summary), encoding="utf-8")
    print(f"\nwrote {out / f'results{suffix}.json'} and {out / f'summary{suffix}.md'}")

    if summary["double_booked_awbs"]:
        print(f"FAIL: double-booked shipments {summary['double_booked_awbs'][:10]}")
        return 1
    if summary["outcome_accuracy"] < args.min_accuracy:
        print(f"FAIL: outcome accuracy {summary['outcome_accuracy']:.1%} < {args.min_accuracy:.0%}")
        return 1
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m eval.run_eval", description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="only the first N conversations")
    parser.add_argument("--chaos", action="store_true",
                        help="15%% 500s before commit, 15%% lost responses after commit, 3%% 429s")
    parser.add_argument("--llm", action="store_true", help="enable the Claude fallback parser (needs ANTHROPIC_API_KEY)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="directory for results JSON + markdown")
    parser.add_argument("--min-accuracy", type=float, default=0.9, help="exit non-zero below this outcome accuracy")
    parser.add_argument("--samples", default=str(SAMPLES_PATH), help="gold conversations JSONL")
    parser.add_argument("--seed", type=int, default=7, help="seed for the fake TMS chaos")
    parser.add_argument("--verbose", action="store_true", help="show application logs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.CRITICAL,
                        format="%(levelname)s %(name)s: %(message)s")
    if args.llm and not settings.anthropic_api_key:
        print("--llm needs ANTHROPIC_API_KEY in the environment", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="ndr-eval-") as tmp:
        _configure(args.llm, str(Path(tmp) / "eval.db"))
        try:
            return asyncio.run(run(args))
        finally:
            db.init_db(":memory:")  # release the file handle so the temp dir can be removed (Windows)


if __name__ == "__main__":
    sys.exit(main())
