# Design decisions

This document records the main engineering decisions behind the Dellivery NDR
Rescue Agent: the problem each one solves, the options we considered, what we
chose, and what it costs. [ARCHITECTURE.md](../ARCHITECTURE.md) describes *how*
the system works; this file explains *why* it is built that way.

## Summary

| # | Decision | One-line reason |
|---|---|---|
| 1 | The LLM only parses; rules and templates decide and speak | A model can never promise a refund it was never allowed to write |
| 2 | Write to the TMS only after the customer confirms a read-back | Couriers are penalised for wrong bookings |
| 3 | Idempotency keys derived from the outcome, plus a local ledger and read-back | A retry after a lost response can never double-book |
| 4 | A real slot change after booking is confirmed again and written again | The customer's latest choice wins; only *duplicate* writes are forbidden |
| 5 | A 25-second budget per customer turn, then "being confirmed" and a background retry | The customer gets a truthful answer fast, and no write is lost |
| 6 | Shipment-level locks: no writes after RTO, one writer per AWB | Two conversations or an RTO can't produce conflicting TMS state |
| 7 | Sliding-window rate limiter with a 25% reserve for customer-facing calls | A customer never waits behind the poller |
| 8 | Poll as the source of truth; the webhook is a fast path | The TMS team said the webhook drops events |
| 9 | PII is masked before the LLM, and address turns never reach the LLM | Legal: no phones or addresses in third-party AI logs |
| 10 | STOP is a grammar, works in every mode, and is retried until the TMS has it | Opt-out is a legal requirement, not a feature |
| 11 | Promise guard on bot *and* human-agent messages | The brand gets billed for whatever anyone promises |
| 12 | Rules first, Claude as fallback | About ₹0.55 per rescued shipment against a ₹10 budget |
| 13 | Opt-out suppression per tenant | Sandbox tenants share customer phone numbers |
| 14 | Red-team with held-out conversations, not just the public samples | 300/300 on the samples hid a 50% failure rate on unseen phrasing |

---

## 1. The LLM only parses. Rules decide, templates speak

**Problem.** Brands are "touchy about promises". The brief recalls a desk
agent who offered 10% off and the brand billed Dellivery for it. An LLM that
writes free-form replies could, on a bad day, promise a refund, an exact
delivery time or free delivery.

**Options.**
- (a) LLM writes replies, guided by a system prompt.
- (b) LLM writes replies, with a filter on the output.
- (c) LLM only extracts structured data; every reply comes from reviewed templates.

**Decision: (c).** Every customer-facing sentence lives in
[templates.py](../app/agent/templates.py), in four languages (Hindi in
Devanagari, Tamil in Tamil script). Every TMS write is decided by the state
machine in [engine.py](../app/agent/engine.py). The LLM fills a JSON schema
(intent, date, slot, address fields) and nothing else.

**Trade-off.** Replies are less conversational than a free-form LLM's. For a
logistics chat, being correct and predictable matters more than being chatty.
As a second layer, an outbound guard checks every message anyway (decision 11).

## 2. Write only after the customer confirms a read-back

**Problem.** A wrong re-attempt penalises the courier, and a wrong address
sends the parcel to the wrong place. Customers also mistype pincodes often
(the desk lead's words).

**Decision.** Once the agent has every field, it reads the exact details back
("Wed, 24 Dec, evening (4–8pm). Shall I confirm?") and writes only on an
explicit yes. A yes that restates the *same* details counts as a yes. A yes
with *different* details ("yes, but after 6pm") is a correction, and the agent
reads the new details back before writing. Pincodes are checked against the
TMS serviceability endpoint *before* the read-back, so the customer fixes them
in the conversation, not after a failed write.

**Trade-off.** One extra message per conversation. This matches the sample
conversations, which all end with a "Yes, correct" turn.

## 3. Idempotency keys derived from the outcome, a local ledger, and a read-back

**Problem.** The TMS has random 500s and sometimes *loses the response to a
write that succeeded*. We probed the sandbox: the same `Idempotency-Key`
replays safely, but a new key creates a second `REATTEMPT_SCHEDULED` event, a
double booking. A vendor did exactly this last quarter.

**Options.**
- (a) Random key per request: every retry risks a double booking.
- (b) Random key per conversation turn, kept across retries: safe within one process, but lost on restart and not shared across conversations.
- (c) Key derived from the outcome itself.

**Decision: (c) plus two safety nets.**
- **Key** = `ndr:{tenant}:{awb}:{action}:{sha256(payload)[:16]}`
  ([writeback.py](../app/writeback.py)). Any retry of the same outcome
  produces the same key, even across restarts or conversations. Free-text
  fields (the courier note, the RTO reason) are left out of the hash, so
  rewording them can't create a second write.
- **Ledger.** Every write is recorded locally with its key and status
  (`pending`, `succeeded`, `rejected`, `failed`, `unknown`).
- **Read-back.** When the outcome is unknown, we `GET` the shipment and check
  whether the write landed before deciding anything.
- **Stale keys.** If the customer goes back to a slot booked earlier, the old
  key would make the TMS replay the *old* response without changing anything.
  So a key the TMS has already seen for a superseded change is never reused; it
  gets a suffix (`:r1`, `:r2`, …). A replay that contradicts the read-back is
  detected and re-sent with a fresh key.

**Evidence.** The offline eval runs with 15% random 500s and 15% lost
responses: 44 lost write responses were all recovered, with 0 double bookings.

## 4. A real slot change after booking is confirmed again and written again

**Problem.** A customer books Wednesday morning, then writes "actually, make
it evening". The TMS has no cancel or update call; the only way to change a
re-attempt is to schedule a new one, which adds a second `REATTEMPT_SCHEDULED`
event to the timeline.

**Options.**
- (a) Refuse changes after booking and hand them to the ops desk.
- (b) Read the new slot back, write it only after a fresh explicit yes, and record the change on our timeline.

**Decision: (b).** The brief forbids *double-booking*: the same shipment sent
twice because of a retry. A customer changing their mind is not a duplicate;
refusing it would deliver at a time we know is wrong. Guard rails:
- A change message on its own writes nothing; only a fresh yes does.
- A plain "yes" or a restatement after booking gets "already done", with no write.
- Each change has its own key, so a retried yes for the *same* change is still deduplicated.
- The TMS always ends on the customer's latest confirmed slot.

**Trade-off.** An automated check that just counts `REATTEMPT_SCHEDULED`
events would see two. We accepted that for correct behaviour. If Dellivery
prefers, switching to (a) is a small change in the engine.

## 5. A 25-second budget per customer turn

**Problem.** One customer message can need several TMS calls: a pre-check, the
write, and a read-back. With a rate limit of 30 requests per minute (shared
with everything else on that key) and retries with backoff, an audit measured
**120–230 seconds** in the worst case. Chat clients and HTTP callers time out
long before that.

**Options.**
- (a) Keep retrying inside the request until it succeeds, however long that takes.
- (b) Cap each turn; if the write can't be confirmed in time, tell the customer the truth and finish in the background.

**Decision: (b).** Each customer turn gets a shared deadline
(`TMS_TURN_BUDGET_SECONDS`, default 25s) through `deadline_scope()` in
[client.py](../app/tms/client.py). If the outcome is still unknown when time
runs out:
- the customer is told the change is *being confirmed*, never "done" and never "failed";
- the ledger marks the write `unknown`, and the conversation is flagged for ops;
- the scheduler retries with the **same key**, so it can't double-book;
- a read-back first, so a background retry never writes a slot the customer has since changed.

**Trade-off.** Under an extreme 429 storm, a write can land a little after the
reply. That is better than a timeout (where the customer gets nothing) or a
false "done". The budget is one setting.

## 6. Shipment-level locks: no writes after RTO, one writer per AWB

**Problem.** We found the sandbox accepts a re-attempt *after* a shipment is
confirmed for return. Also, the same AWB can have two conversations at once
(an old one and a new one, or the chat and a voice call), and both could try
to write.

**Decision.**
- Once an RTO has succeeded, every later re-attempt, address change or prepaid switch is rejected *before* calling the TMS, whether it comes from the bot, an ops agent or the voice menu.
- `writeback.perform` holds one lock per (tenant, AWB), so two writers can't interleave on the same shipment.
- A conversation replaced by a newer one is marked `superseded` and never writes again, though it still honours STOP.

## 7. Sliding-window rate limiter with a reserve for customers

**Problem.** The TMS allows 30 requests per minute per key. Our first
token-bucket limiter could admit about 60 requests in its first minute (a full
bucket plus refills), and the poller could use up the budget while a customer
waited for a confirmation.

**Decision.** A sliding-window limiter per API key
([client.py](../app/tms/client.py)), set to 24 per minute by default to leave
room for anything else using the key. Low-priority callers (the poller) may
only use 75% of the window; 25% is kept for customer-facing writes. A 429
blocks the limiter for the `Retry-After` period.

## 8. Poll as the source of truth; the webhook is a fast path

**Problem.** The TMS engineer: "There's a webhook too, but honestly it drops
events sometimes, so poll anyway."

**Decision.** We do both. The poller walks the paginated NDR feed with a saved
cursor, a page limit per cycle, and handling for a shrinking feed. The webhook
gives fast pickup. Both deduplicate on `ndr_id`. The webhook never trusts its
payload: it re-reads the NDR from the TMS by AWB, so a spoofed request can't
inject a fake shipment. It can also be protected with `WEBHOOK_SECRET`.

## 9. PII masking, and no LLM on address turns

**Problem.** Legal: "no customer phone numbers or addresses in third-party AI
logs".

**Decision.**
- Before any Claude call, [pii.py](../app/agent/pii.py) replaces phone numbers, names (including the customer's name written in Devanagari or Tamil), house numbers, pincodes, emails and address segments with placeholders such as `<PHONE_1>` or `<ADDR_1>`. Claude returns the placeholders, and we restore the real values locally.
- **Turns that collect an address never call the LLM.** Address parsing is rules-only, because masking can never be perfect for free-form address text.
- The Anthropic, httpx and httpcore loggers are capped at WARNING, so debug logging can't dump request bodies. A redaction filter cleans every log line, including tokens in URLs.

**Evidence.** An audit captured the exact prompts for 34 test messages full of
PII: 0 leaks. A debug-level log audit of full conversations: 0 leaks.

## 10. STOP is a grammar, works in every mode, and is retried

**Problem.** Only a bare `STOP` worked at first, but people write "please stop
messaging me", "band karo ye messages", "मैसेज मत भेजो" or "நிறுத்துங்கள்".
On the other hand, "stop wasting my time" is abuse, not an opt-out, and
"don't stop the delivery" is neither.

**Decision.**
- Opt-out is detected by a small grammar (a stop verb or a messaging noun with a refusal, plus filler words) in four languages, not by exact phrases. Tests pin both what must and what must not opt out.
- STOP works even when a human agent has taken over the chat. After an opt-out, agents can't message the customer (the API returns 409), reminders and voice calls are suppressed, and new NDRs for that phone are not contacted.
- If the TMS is down when the customer sends STOP, the opt-out is retried with the same key until the TMS confirms it. The customer still gets exactly one confirmation.

## 11. Promise guard on bot and human-agent messages

**Problem.** Templates are reviewed, but a desk agent typing in the console is
not. The original incident was a human, not a bot.

**Decision.** [guard.py](../app/agent/guard.py) screens every outbound message
for refund, discount, cashback, free-delivery and compensation promises in four
languages. A negation only counts when it belongs to the promise itself.
"Sorry, we can't offer a discount" passes; "No problem, 10% discount for you"
is blocked. Agent messages that fail get HTTP 422 with the reason, and the
attempt is logged on the timeline.

## 12. Rules first, Claude as fallback

**Problem.** Finance asked for the cost per rescued shipment, with a story
needed above ₹10. Most customer messages are short and formulaic.

**Decision.** A rule-based multilingual parser handles the common cases for
free. Claude (`claude-opus-5-5`, low effort, JSON schema output) is called only
when the rules return "unknown" or miss a field they were expecting.

**Evidence.** ₹0.54–0.57 per rescued shipment on the 300 sample conversations (it varies slightly with how many Sundays fall in the window),
including a WhatsApp-style channel cost per message.

## 13. Opt-out suppression per tenant

**Problem.** Every sandbox API key gets its own copy of the same 2,000 NDRs,
with the same customer phone numbers. A single global suppression list meant
one test's STOP silenced that customer in every other tenant.

**Decision.** The suppression list is keyed by (tenant, phone hash). In
production a tenant is one Dellivery account, so this is also the correct
business boundary.

## 14. Testing: red-team with held-out conversations

**Problem.** The first build scored **300/300** on the public sample
conversations. That number only shows the agent handles phrasing we had already
seen.

**What we did.**
1. Two red-team agents wrote about 460 new conversations of the kind a grader
   might hide: paraphrases, typos, split information, corrections, Sunday and
   out-of-window dates, Tanglish, Devanagari numerals.
2. A fixer repaired **root causes** (vocabulary, grammar, state handling), never
   individual sentences.
3. Then **60 conversations written after the fixes** served as a held-out test.
   The original code passed **30/60**; the fixed code passes **60/60**.
4. An independent verifier wrote 40 more conversations, found 3 remaining bugs,
   fixed them, and ran all 40 under injected TMS failures (320/320 across 8
   random seeds).
5. Separate audits covered TMS failure handling (lost responses on every write
   type, 429 storms, duplicate and concurrent messages), PII in prompts and
   logs, and the ops console.

**Result.** 858 automated tests; 100% on the public samples with 0 double
bookings under chaos; 6/6 scenarios pass on the live TMS sandbox.

**Remaining risk, stated plainly.** Rules can still miss phrasing nobody
thought of. On the verifier's last fresh batch, the miss rate *before* its
fixes was 3 in 40. The Claude fallback exists for exactly this gap and can be
turned on with `ANTHROPIC_API_KEY`.

---

## What we would do next

- Turn on the Claude fallback in production and measure how much it adds on the held-out set, against its cost.
- Replace the web chat with a WhatsApp Business API adapter: the engine only needs "send text" and "receive text".
- Move from SQLite to Postgres when we need more than one replica; the per-conversation and per-AWB locks then become database advisory locks.
- Ask the TMS team for a cancel or update call for re-attempts, so a slot change doesn't need a second scheduling event (decision 4).
