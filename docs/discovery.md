# Discovery note: NDR rescue pilot (M1)

Sources: `data/client_brief.md` (brief), `data/kickoff_transcript.md` (kick-off), and stats computed from `data/ndr_events.jsonl` (2,000 NDRs) and `data/sample_conversations.jsonl` (300 gold conversations).

## 1. Users

| User | Need |
|---|---|
| **NDR desk** (40 agents, Gurugram) | Stop cold-calling from a spreadsheet. Handle only what the bot can't. |
| **Fatima**, desk lead | See every conversation and take any over. End abusive chats politely. |
| **Ritu**, head of last-mile ops | Lower RTO, a rescued count, and ₹ cost per rescue. Over ₹10 she "needs a story for finance". |
| **Brands** (10, each 8–12% of the feed) | Lower RTO, and no promises. A brand billed Dellivery for a desk-offered 10% discount. |
| **End customers** | A short chat in their own language and script. STOP honoured. |
| **Couriers** | No double-booked re-attempts, because they get penalised for them. |
| **Karan**, TMS team | Stay within 30 req/min per key, send `Idempotency-Key` on writes, don't break the sandbox. |

## 2. Today's process

The desk calls NDR customers from a spreadsheet. It reaches **~35%**, "usually after the courier has already marked the shipment for return" (brief). Each RTO costs **₹150–200**, and the pilot brands' RTO rate is **31%**. What the feed shows:

- **Reason mix:** not reachable 37.9%, address issue 23.1%, future delivery 13.5%, refused 13.3%, COD not ready 12.2%.
- **Second attempts:** 50.8% of NDRs are already on their second attempt, so there is little slack.
- **Address issues:** pincode mismatch 38%, missing house number 33%, landmark needed 29%.
- **Refusals:** 49% say "not ordered".
- **`preferred_language`:** hi 33.8%, en 22.6%, ta 13.0%, **null 30.7%**. The TMS has no Hinglish value, yet Hinglish is 29% of the sample chats. Reply language must therefore be detected from each message.
- **Spread:** 10 cities at roughly 10% each. All shipments are COD (median ₹899).

## 3. Pain points

1. Contact comes too late, and reach is low.
2. Language mismatch: Hinglish in the north, Tamil in Tamil Nadu, Devanagari Hindi among older UP and Bihar customers.
3. The TMS is flaky: 500s, 30 req/min, dropped webhooks. A vendor's retried reschedule once double-booked a courier.
4. Wrong or unserviceable pincodes.
5. Legal: no phone numbers or addresses in third-party AI logs, and STOP must be honoured.
6. No live view, rescue count or unit cost.

## 4. Success metrics

| Metric | Baseline | 4-week target |
|---|---|---|
| RTO rate, pilot brands | 31% | **< 24%** |
| Re-attempt success | unknown (ask Ritu) | **> 70%** |
| Median time to resolve | unknown (hours to days) | **< 2 h** |
| Contacted within 30 min of NDR | ~0% | > 95% |
| Reach (customer replied) | ~35% (calls) | > 50% |
| Rescued % (re-attempt / address / prepaid written back) | n/a | tracked; 61% of gold chats are rescuable |
| ₹ per rescued shipment | unknown | **< ₹10** |
| Opt-out rate | n/a | < 5%, 100% honoured |
| Ops takeover rate | 100% manual | < 25% |
| Double-booked re-attempts | ≥ 1 last quarter | **0** |

Every release runs `eval/run_eval.py`. It checks outcome accuracy on the 300 gold chats (32% re-attempt, 18% address, 10% prepaid, 9% RTO, 30% edge cases) and the reply script per language. It also confirms no promise text and zero double bookings under injected 500s and lost responses.

## 5. Pilot scope

**In:** chat contact within minutes in English, Hinglish, Hindi or Tamil. The agent can arrange a re-attempt (today to +3 days, no Sunday, three slots), an address fix (house number, landmark and a serviceable 6-digit pincode), a switch to prepaid (the TMS sends the link), or an RTO confirmation. It confirms before writing, writes back idempotently, honours STOP, closes abuse politely, sends one reminder and then hands off to ops. The ops console supports takeover and shows KPIs.

**Out:** refunds, discounts or free delivery. No real WhatsApp BSP in week 1: web chat first, Telegram as a stretch. No courier app changes. No voice beyond a bonus nudge. No address geocoding. No fraud adjudication: if a customer insists they didn't order, we mark RTO and don't argue.

## 6. Assumptions

- TMS dates are IST, and the window is today to +3 (verified on the sandbox).
- The courier app reads TMS changes on its next run.
- Sandbox phones are fake, so the pilot channel is web chat.
- The policy is one reminder, after which ops takes over.
- Tone and allowed actions vary per brand (`config/brands.yaml`).

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| 500s, 429s or lost responses cause a **double booking** | Deterministic `Idempotency-Key` per (tenant, AWB, action, payload), a write ledger, and a read-back check before any retry. One token bucket per key. The chaos eval must show 0 double bookings. |
| Webhook drops | Polling is the source of truth. Both paths dedupe on `ndr_id`. |
| PII / legal | Mask phones, names, house numbers and pincodes before any LLM call. Redact logs. |
| Off-brand promises | All replies are templated, and an outbound guard blocks promise wording. The LLM only parses. |
| Wrong language | Detect script and lexicon on every message. Checked per language in the eval. |
| Abuse | Polite close with the ops number. No write-back. |
| Opt-out compliance | TMS opt-out, a local suppression list, exactly one confirmation. |
| "Not ordered" (fraud or family orders) | Confirm once, then RTO. Ops can review. |
| Pincode errors | Check 6 digits and `/v1/pincodes`, then read back. 20% of gold address chats start with a bad pincode. |
| LLM cost and latency | Rules first, LLM as fallback. Channel cost is about ₹0.12 per message. |
| Rate limit | A full scan is 40 pages, more than one minute of budget. Polling is capped per cycle and keeps 25% of tokens for writes. |

## 8. Rollout

1. **Shadow (week 1):** the bot drafts, the desk sends, and we compare against the desk's judgement.
2. **Two brands (weeks 2–3):** one friendly-tone and one formal-tone brand. The desk handles hand-offs, and Fatima reviews KPIs daily.
3. **All brands (week 4):** once RTO is trending below 24% with zero double bookings.

## 9. Open questions

- **Ritu:** What are today's re-attempt success rate and time to resolve? Which two brands go first? Does the ₹10 ceiling include desk time?
- **Karan:** What is the webhook payload and its retry policy? Is there a signal when the courier marks RTO? Do idempotency keys expire? Why does the TMS accept a re-attempt after `RTO_CONFIRMED`?
- **Fatima:** Which ops number and hours should customers get? Should "talk to a human" go straight to the queue?
