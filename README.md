# Dellivery NDR Rescue Agent

An AI agent that rescues failed cash-on-delivery deliveries.

About 18% of cash-on-delivery shipments fail on the first attempt. Each
failure raises an **NDR** (non-delivery report) in the courier company's
transport management system (TMS). Left alone, most NDRs end as a **return to
origin (RTO)**, which costs the brand ₹150–200 in two-way freight. This agent
contacts the customer in a WhatsApp-style chat in their own language: English,
Hindi, Hinglish (Hindi typed in English letters) or Tamil. It works out the fix:

- a new delivery slot;
- a corrected address, with a pincode check;
- a switch to prepaid;
- or a confirmed return.

It reads the fix back to the customer, writes it to the TMS only after they
confirm, and shows everything to the NDR desk in a live ops console. A desk
agent can take over any conversation, or have the agent phone the customer
with a voice menu.

> Built by **Abhishek Nikam** for the **India AI Open, Round 2** (forward deployed engineer build), integrating with Dellivery's TMS sandbox.

**Live deployment:** <https://dellivery-ndr-rescue-tqze.onrender.com>
(free plan: the first request after about 15 idle minutes can take up to a minute)

### Test login

| What | Value |
|---|---|
| Ops console | <https://dellivery-ndr-rescue-tqze.onrender.com/console?token=ndr-demo-b3ebc5942de4> |
| Console token (`OPS_TOKEN`) | `ndr-demo-b3ebc5942de4` (paste it on the lock screen if you open `/console` directly) |
| Desk agent name | any name, e.g. `Reviewer` (typed in the console's top bar; recorded on every action) |

In the console, click **Simulate NDR** to create a failed delivery and open the
customer's chat, then reply as the customer. The data is sandbox data with fake
customers. This is a demo-only credential for a sandbox console, not a secret: it
gives no access to the TMS key or the Twilio account, and it will be changed after judging. **Call customer** rings the project's own verified test phone, not
yours, and is limited to a few calls per hour.
- **Try it without the token:** get a free TMS sandbox key (no sign-up) and
  talk to the live agent in three `curl` commands. See
  [Grader endpoints](#grader-endpoints).

---

## Results

| Result | Value |
|---|---|
| Outcome accuracy on the 300 public sample conversations ([data/sample_conversations.jsonl](data/sample_conversations.jsonl), 4 languages; the agent was developed against this set) | **100%** (300/300); reply language correct in 100% ([summary](eval/results/summary.md)). Reproduce with `python -m eval.run_eval` |
| Same run with injected TMS failures (500s, lost write responses, 429s) | **100%**, with **0 double bookings**: 44 lost write responses, all 44 safely replayed ([summary](eval/results/summary_chaos.md)) |
| Cost per rescued shipment (rules-first parsing, channel cost included) | **≈₹0.54** (varies slightly with the calendar), against the client's ₹10 ceiling ([docs/discovery.md](docs/discovery.md)) |
| Automated tests | **1,467** passing, no network needed |
| Live end-to-end check against the real TMS sandbox | **6/6** scenarios pass, locally and on the deployment |
| Outbound voice call (Twilio trial account) | Tested end to end on the deployment: menu, key press, re-attempt written to the TMS. On a trial account, demo calls ring one verified test phone, not the caller's own |

All reported results use the built-in rules engine. The Claude fallback is
optional. Beyond the public samples, the agent was also tested against
held-out conversations written separately from the code (see [Tests and evaluation](#tests-and-evaluation)).

---

## What was built

Requirement IDs follow the hackathon brief: **M** = must-have, **G** = good-to-have.

| Requirement | What it does | Where |
|---|---|---|
| **M1** Discovery note | What we learned from the brief, the kickoff call and probing the live TMS | [docs/discovery.md](docs/discovery.md) |
| **M2** TMS client | Retries with backoff, a sliding-window rate limiter, pagination, idempotent writes, read-back on lost responses | [app/tms/client.py](app/tms/client.py), [app/writeback.py](app/writeback.py) |
| **M3** Conversation agent | Opening message per NDR reason, 4 languages, structured outcome, confirmation, one reminder, polite close | [app/agent/](app/agent/) |
| **M4** Write-back + timeline | Every step of every shipment recorded and shown in the console | [app/writeback.py](app/writeback.py), `timeline_events` |
| **M5** Ops console | Live list, filters, conversation view, human takeover, KPIs | [web/console.html](web/console.html), [app/api/ops.py](app/api/ops.py), [app/metrics.py](app/metrics.py) |
| **M6** Safety | PII masked before any LLM call and in logs, no refund or discount promises, STOP opt-out | [app/agent/pii.py](app/agent/pii.py), [app/agent/guard.py](app/agent/guard.py) |
| **G1** Evaluation harness | 300 sample conversations, accuracy, and ₹ per rescued shipment, with optional chaos | [eval/](eval/) |
| **G2** Per-brand config | Tone, allowed actions and languages per brand | [config/brands.yaml](config/brands.yaml) |
| **Bonus** | Replies in Devanagari and Tamil script, pincode serviceability check, outbound voice call | templates, `check_pincode`, [app/voice.py](app/voice.py) |

---

## Feature status

| Feature | Status | Notes |
|---|---|---|
| M1 Discovery note | ✅ Done | [docs/discovery.md](docs/discovery.md) |
| M2 TMS client (retries, backoff, rate limit, pagination, idempotent writes) | ✅ Done | Tested with injected 500s, lost responses and 429s |
| M3 Conversation agent in English, Hindi, Hinglish, Tamil | ✅ Done | Also understands Tanglish (Tamil in English letters) and replies in Tamil script |
| M3 Structured outcome, confirmation, one reminder, polite close | ✅ Done | Re-attempt, address update, prepaid switch, return (RTO), opt-out, hand-off |
| M4 Write-back and per-shipment timeline | ✅ Done | Every step shown in the console timeline |
| M5 Ops console: live list, filters, conversation view, takeover, metrics | ✅ Done | Live updates; desk writes to the TMS |
| M6 PII masking, no promises, STOP opt-out | ✅ Done | Waiver wording is blocked in English and Hinglish only |
| G1 Evaluation harness with ₹ per rescued shipment | ✅ Done | 300 conversations, normal and chaos |
| G2 Per-brand config | ✅ Done | Tone, allowed actions, languages |
| Bonus: replies in Devanagari and Tamil script | ✅ Live | |
| Bonus: pincode serviceability check | ✅ Live | Checked with the TMS before an address is written |
| Bonus: outbound voice call (Twilio) | ✅ Live | Trial account: calls ring one verified test phone; max calls per hour |
| Claude fallback parser | ⚠️ Built, optional | Unit-tested with a mocked API; all reported results use the rules engine |
| Real WhatsApp Business channel | ❌ Not built | Out of scope: the brief asks for a WhatsApp-style web chat; the engine is channel-agnostic |
| Address sent in two pieces (house number, then street) | ⚠️ Partial | The street can be saved as the landmark; the read-back lets the customer correct it |

---

## How it works

```
TMS NDR (poll / webhook) ─▶ ingest (dedupe) ─▶ greeting in the customer's language
customer: "kal shaam ko bhej do"   ─▶ rules-based parser (Claude fallback, PII-masked)
agent:    "Kal, Budhwar 23 Dec, shaam (4–8pm). Confirm karun? HAAN / NAHI"
customer: "Haan sahi hai"          ─▶ POST /reattempt  (Idempotency-Key derived from the outcome)
                                      500 or lost response? retry with the SAME key, then read the shipment back
agent:    "Ho gaya! Delivery Budhwar 23 Dec shaam ko hogi."  ─▶ timeline + console KPIs
```

**Key design choices.** Each one is detailed in [docs/decisions.md](docs/decisions.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

- **Rules decide, the LLM only parses.** Every customer-facing sentence is a
  reviewed template in four languages. A model never writes replies, so it
  can't promise a refund.
- **Confirm before every write.** Each TMS change is read back to the
  customer first, because couriers are penalised for wrong bookings.
- **No double bookings.** Idempotency keys are derived from *what* is written,
  so a retry after a lost response reuses the same key. A local write ledger
  and a read-back from the TMS settle any write whose outcome is unknown.
- **Fast, truthful replies.** All TMS work for one customer message fits a
  25-second budget. A write the TMS can't confirm in time is reported as
  "being confirmed" and retried in the background with the same key.
- **Rate-limit aware.** The TMS allows 30 requests a minute per key. The
  client keeps a reserve so background polling never delays a customer's write.
- **The TMS is the source of truth.** Our SQLite database holds conversation
  state and the audit trail. When the two could disagree, the TMS wins.

---

## Run it locally

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

# Get a TMS sandbox key (each key gets its own 2,000 NDRs)
curl -s -X POST https://d2fx6o52qv8n2b.cloudfront.net/v1/sandbox/tenants \
     -H 'Content-Type: application/json' -d '{"name":"ndr-agent"}'

cp .env.example .env        # set TMS_API_KEY to the api_key above
uvicorn app.main:app --port 8000 --env-file .env
```

Open <http://localhost:8000/console> and click **Simulate NDR**. A failed
delivery is created in the TMS sandbox and the customer's chat opens in a new
tab. Reply as the customer in any of the four languages, for example "kal
shaam ko bhej do", "change my address" or "STOP". The console updates live as
the agent confirms and writes to the TMS.

### Configuration

The main settings are below. Every variable is documented in [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `TMS_API_KEY` | – | Default TMS tenant for polling, the console and simulation |
| `EVAL_HOOKS_ENABLED` | `false` | Mounts the grader endpoints under `/api/eval/` |
| `POLL_ENABLED` | `false` | Polls the TMS for open NDRs in the background (webhooks are also handled) |
| `AUTO_CONTACT` | `true` | Starts a conversation for every new NDR |
| `OPS_TOKEN` | – | If set, the console and ops API require this token (`X-Ops-Token` header or `?token=`) |
| `ANTHROPIC_API_KEY` / `LLM_MODE` | – / `auto` | Enables Claude as the fallback parser (`claude-opus-5-5`; change with `LLM_MODEL`) |
| `REMINDER_AFTER_SECONDS` / `HANDOFF_AFTER_REMINDER_SECONDS` | `1800` / `1800` | One reminder after 30 minutes of silence, then hand-off to the ops desk |
| `TMS_RATE_LIMIT_PER_MIN` | `24` | Our budget per minute per key; the TMS allows 30 |
| `TMS_TURN_BUDGET_SECONDS` | `25` | Time limit for all TMS work for one customer message |
| `WEBHOOK_SECRET` | – | If set, `POST /webhooks/tms` must carry it in `X-Webhook-Secret` |
| `VOICE_ENABLED`, `TWILIO_*`, `PUBLIC_BASE_URL` | off | Outbound voice call; see [Outbound voice call](#outbound-voice-call) |
| `VOICE_MAX_CALLS_PER_HOUR` | `5` | Cap on voice calls per rolling hour (console and automatic together); `0` = no limit |

---

## Grader endpoints

These are the endpoints the hackathon's automated graders use. They're
enabled with `EVAL_HOOKS_ENABLED=true`, which is on in the live deployment.
Anyone can use them to talk to the live agent in three steps.

**1. Get a free TMS sandbox key.** The hackathon's TMS sandbox gives one to
anyone, with no sign-up. Each key comes with its own 2,000 failed deliveries.

```bash
curl -s -X POST https://d2fx6o52qv8n2b.cloudfront.net/v1/sandbox/tenants \
  -H 'Content-Type: application/json' -d '{"name":"my-test"}'
# → {"tenant_id":"t…","api_key":"tms_…","ndr_events":2000}
```

**2. Pick a failed delivery (its AWB).**

```bash
curl -s "https://d2fx6o52qv8n2b.cloudfront.net/v1/ndr?status=open&per_page=5" \
  -H "Authorization: Bearer tms_…"
# → {"data":[{"awb":"DLV…100000","brand":"Wakefit","reason_code":"CUSTOMER_NOT_REACHABLE", …}, …]}
```

**3. Start a conversation and reply as the customer.**

```bash
curl -s -X POST https://dellivery-ndr-rescue-tqze.onrender.com/api/eval/conversations \
  -H 'Content-Type: application/json' \
  -d '{"awb":"DLV…100000","tms_api_key":"tms_…"}'
# → {"conversation_id":"conv_…","messages":[{"text":"Hi Kavya, we tried delivering your Wakefit order…"}]}

curl -s -X POST https://dellivery-ndr-rescue-tqze.onrender.com/api/eval/conversations/conv_…/messages \
  -H 'Content-Type: application/json' -d '{"text":"parso subah theek hai"}'
# → {"messages":[{"text":"Ek baar check kar lijiye: aapki delivery Somvar, 28 Dec, subah (9am–12pm) ke liye
#    schedule karein. Confirm kar doon? 'Haan' ya 'Nahi' likhiye."}]}
```

Reply "haan" to confirm. Then check the shipment in the TMS
(`GET https://d2fx6o52qv8n2b.cloudfront.net/v1/shipments/{awb}` with the same
`Authorization` header) to see the new delivery slot written.

`awb` is the shipment's air-waybill (tracking) number from the sandbox. A
reply returns only after any TMS write for that message has been attempted,
including retries and the read-back, within the 25-second turn budget. A
write the TMS still hasn't confirmed by then is reported as "being confirmed"
and retried in the background with the same key. Each `tms_api_key` is a
separate tenant: conversations, opt-outs and the timeline are kept apart per key.

To try these endpoints on a local server, set `EVAL_HOOKS_ENABLED=true` in `.env`.

---

## Tests and evaluation

```bash
python -m pytest -q                  # unit and end-to-end tests against an in-process fake TMS
python -m eval.run_eval              # the 300 sample conversations: outcome accuracy, ₹ per rescued shipment
python -m eval.run_eval --chaos      # the same, with injected 500s, lost write responses and 429s
python -m eval.run_eval --llm        # with Claude as the fallback parser (needs ANTHROPIC_API_KEY)
python scripts/smoke_live.py --server http://localhost:8000   # six scenarios against the LIVE TMS sandbox
```

The live smoke test drives the server through the grader endpoints, so start
the server with `EVAL_HOOKS_ENABLED=true` (in `.env`) first.

Beyond the public samples, the agent was tested on held-out conversations
written separately from the code: mixed slot-and-address messages, Hinglish
chat spellings, Tanglish, abuse, STOP variants and TMS chaos. That way it
isn't tuned only to the samples.

---

## Safety

- **No customer PII reaches the LLM.** Phone numbers, names, house numbers,
  pincodes and address text are swapped for placeholders before any Claude
  call and restored locally. While the agent is collecting an address, the
  LLM isn't called at all. Logs pass through a redaction filter, and the ops
  token is redacted from logged URLs.
- **No promises.** An outbound guard blocks refund, discount, cashback,
  compensation, guarantee and free-delivery wording in all four languages,
  and waiver wording in English and Hinglish. It applies to the bot's messages and to messages typed by desk
  agents.
- **STOP is final, in every mode.** STOP and its variations ("please stop
  messaging", "band karo ye messages", "மெசேஜ் அனுப்ப வேண்டாம்") opt the
  customer out in the TMS and in a local suppression list, even while a desk
  agent owns the chat. After one confirmation there are no more messages,
  reminders or calls. If the TMS is down, the opt-out is retried until it lands.
- **No writes after a return.** Once a shipment is confirmed for return to
  the seller, nothing else is booked for it. Writes for one shipment are
  serialised.
- **Protected console.** When `OPS_TOKEN` is set, the console and ops API
  require it. The grader endpoints, customer chat links and health check stay open.
  The demo token above is public on purpose; it only reaches sandbox data, and
  voice calls are capped by `VOICE_MAX_CALLS_PER_HOUR`.

---

## Outbound voice call

If a customer doesn't answer on chat, the agent can phone them. A voice menu
in English, Hindi or Tamil offers:

| Key | Action |
|---|---|
| 1 | Morning delivery on the next valid day |
| 2 | Evening delivery on the next valid day |
| 3 | Talk to the team |
| 9 | Return the parcel |

The choice is written to the TMS through the same confirmed, idempotent
write-back as the chat, and never for a customer who opted out. A call starts
automatically when a silent conversation is handed to the desk, or a desk
agent can press **Call customer** in the console.

Configuration (Twilio):

| Variable | Value |
|---|---|
| `VOICE_ENABLED` | `true` |
| `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN` | From the Twilio console |
| `TWILIO_FROM_NUMBER` | The Twilio number, in international format (E.164), e.g. `+1…` |
| `VOICE_DEMO_TO_NUMBER` | The phone that receives demo calls, in international format, e.g. `+91…` |
| `PUBLIC_BASE_URL` | The service's public https address, e.g. `https://your-service.onrender.com` |

- **Demo routing.** Sandbox NDR phone numbers are fake, so every call goes to
  `VOICE_DEMO_TO_NUMBER`, never to the number on the NDR. On a Twilio trial
  account, that number must be a verified caller ID.
- **Callback endpoints.** Twilio fetches the menu from
  `{PUBLIC_BASE_URL}/api/voice/menu/{id}` and posts the key press to
  `{PUBLIC_BASE_URL}/api/voice/gather/{id}`.
- **Signed callbacks** must carry a valid `X-Twilio-Signature`.
- **Trial accounts:**
  - Twilio sends their callbacks unsigned. An unsigned callback is accepted
    only if it names a call this server placed for that conversation in the
    last 15 minutes.
  - They accept only `To`, `From` and `Url` when a call is created, so the
    menu is served from a URL rather than sent inline.
- **Without full configuration** nothing is dialled. The console hides the
  button, and the API explains what's missing.

---

## Deployment

The repo includes a `Dockerfile` and a Render blueprint (`render.yaml`).

```bash
docker build -t ndr-agent .
docker run -p 8000:8000 -e TMS_API_KEY=tms_... -e EVAL_HOOKS_ENABLED=true ndr-agent
```

On Render, choose **New → Blueprint** with this repository and set
`TMS_API_KEY`. The blueprint:
- turns on the grader endpoints;
- keeps background polling off;
- generates a random `OPS_TOKEN` for the console. (The live demo replaced it with
  the public demo token shown under [Test login](#test-login).)

Any container host works the same way: run one container and expose `$PORT`.

The deployment uses Render's free plan, which has two consequences:

- **No persistent disk.** The SQLite database starts empty after a restart or
  redeploy. Shipment state lives in the TMS, and idempotency keys are derived
  from the outcome, so a reset can't cause a double booking. Only
  conversation history and console metrics are lost.
- **Sleeps when idle**, as noted at the top of this page.

A production pilot would use a paid instance with a persistent disk, or a
managed database.

---

## Known limitations

- **Address sent in pieces:** if a customer sends the house number first and
  the street in a separate message, the street can be saved as the landmark.
  The read-back shows the customer the address before anything is written.
- **Slot change after booking:** the change is confirmed and written again,
  so the TMS timeline shows two `REATTEMPT_SCHEDULED` events. This is
  deliberate: the latest confirmed choice wins, and true duplicates never
  happen.
- **Messages after a booking:** a WhatsApp chat can't be locked, so the bot
  stops answering instead. The first "ok" or "thanks" gets one wrap-up line;
  later acknowledgements get no reply, and an unclear message gets one hint on
  how to change the booking or reach the team. A real change (new day or
  address), "talk to a person" or "stop" is always handled.
- **Shared phone numbers in the sandbox:** every simulated NDR has the same
  phone number. **Simulate NDR** gives each demo customer its own fake number,
  so one STOP doesn't silence the rest.
- **Voice on a trial account** can only call verified numbers.

---

## AI usage log

This project was built with AI assistance, and the app itself can optionally call an LLM.

**During development**, Abhishek led the project and used **Claude Code** (Anthropic's AI coding agent) as a pair programmer to implement it:

| Area | Abhishek (author) | Claude Code (AI) |
|---|---|---|
| Planning | Owned the implementation plan: started from the brief's requirements and reference architecture, set scope and build order, and approved each phase before it started | Drafted ARCHITECTURE.md and the modules to that plan |
| Product decisions | Made every product call: confirm before every write, re-confirm a slot change after booking, the 25-second turn budget, the Render free plan, a public demo login with a voice-call cap | Implemented them and explained the options and trade-offs |
| Code reviews | Asked for a review of each part (TMS client, conversation agent, safety, ops console, docs) and decided which findings to fix | Ran the reviews and red-team tests and reported findings with evidence |
| Testing | Tested manually in the console and chat, and found real bugs this way: address-change requests, a slot-and-address message, the demo opt-out bleed, wording issues | Wrote the automated tests (unit, end-to-end, held-out conversations, browser UI tests) and fixed the bugs found |
| Twilio voice | Solved the Twilio integration: set up the account, ran every live call, and pulled the Render logs (`403`, then `signature header present=False`) that pinpointed each failure, through to a working call | Turned each finding into a code fix (trial-safe call request, unsigned-callback check, clearer errors) |
| Deployment | Deployed on Render, configured the environment and ran the live checks | Wrote the Dockerfile and Render blueprint, and diagnosed deploy issues from logs |

Every change was verified before committing: the full test suite (1,467 tests), the 300-conversation eval
(normal and chaos) and live checks against the real TMS sandbox.

**At runtime**, the agent is rules-first. Claude (`claude-opus-5-5`) is an optional fallback parser for
messages the rules can't understand. It only extracts structured fields; it never writes a reply. Customer
PII is masked before every call, and address turns are never sent. The eval results were produced with
`LLM_MODE=off`, and the live deployment runs without an Anthropic API key, so the fallback is off there too.

---

## Repository layout

```
app/
  main.py            FastAPI app, background poller and scheduler
  config.py, db.py   settings; SQLite schema and data access
  tms/               TMS client (rate limit, retries, pagination) and NDR ingestion
  writeback.py       idempotent outcome → TMS writes, ledger, reconciliation
  agent/             language detection, NLU, LLM fallback, PII masking, dates, templates, engine
  api/               grader endpoints, customer chat, ops console API, webhook, voice
  brands.py, metrics.py, scheduler.py, voice.py
web/                 ops console and WhatsApp-style customer chat (no build step)
config/brands.yaml   per-brand tone, allowed actions and languages
eval/                fake TMS with chaos, and the 300-conversation harness
scripts/             live smoke test against the real TMS sandbox
docs/discovery.md    M1 discovery note
data/                pilot pack: NDR events, sample conversations, client brief, kickoff transcript
```

See [docs/decisions.md](docs/decisions.md) for the 16 key design decisions (problem, options, choice and
cost of each), and [ARCHITECTURE.md](ARCHITECTURE.md) for the full design: the conversation
state machine, TMS integration, module contracts and metrics.
