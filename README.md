# Dellivery NDR Rescue Agent

An AI agent that rescues failed cash-on-delivery deliveries. When a courier
can't deliver a parcel, the TMS raises an **NDR** (non-delivery report). The
agent contacts the customer on a WhatsApp-style chat in their own language
(English, Hinglish, Hindi or Tamil). It works out the fix: a new delivery
slot, a corrected address with a pincode check, a switch to prepaid, or a
confirmed return. It reads that back to the customer for confirmation, then
writes the result to the transport management system with idempotent,
retry-safe calls. The NDR desk watches everything live in an ops console and
can take over any conversation.

> Built for the India AI Open — Round 2 (FDE build): a 5-day placement at Dellivery.

<!-- RESULTS:START -->
| Result | Value |
|---|---|
| Sample-conversation outcome accuracy (300 conversations, 4 languages) | **100%** (300/300), reply language correct in 100% |
| Same run under chaos (injected 500s, lost write responses, 429s) | **100%**, **0 double bookings** |
| ₹ cost per rescued shipment (rules-first parsing, channel cost included) | **₹0.54–0.57** depending on the calendar (finance threshold: ₹10) |
| Automated tests | 1,445 passing, no network needed |
| Live smoke test against the real TMS sandbox | 6/6 scenarios pass, locally and on the Render deployment |
| Outbound voice call (Twilio, from the deployed console) | Verified end to end: menu, key press, re-attempt written to the TMS |
<!-- RESULTS:END -->

---

## What's inside

| Requirement | Where |
|---|---|
| **M1** Discovery note | [docs/discovery.md](docs/discovery.md) |
| **M2** TMS client: retries, backoff, rate limit, pagination, idempotent writes | [app/tms/client.py](app/tms/client.py), [app/writeback.py](app/writeback.py) |
| **M3** Conversation agent: per-reason openers, 4 languages, structured outcomes, confirmation, one reminder, polite close | [app/agent/](app/agent/) |
| **M4** Write-back + per-shipment timeline | [app/writeback.py](app/writeback.py), `timeline_events` table, console shipment panel |
| **M5** Ops console: live list, filters, conversation view, human takeover, metrics | [web/console.html](web/console.html), [app/api/ops.py](app/api/ops.py), [app/metrics.py](app/metrics.py) |
| **M6** Safety: PII masking, no promises, STOP opt-out | [app/agent/pii.py](app/agent/pii.py), [app/agent/templates.py](app/agent/templates.py), `engine.guard_outbound` |
| **G1** Eval harness on 300 conversations + ₹ per rescued shipment | [eval/run_eval.py](eval/run_eval.py) |
| **G2** Per-brand config: tone, allowed actions, languages | [config/brands.yaml](config/brands.yaml), [app/brands.py](app/brands.py) |
| **Bonus** Replies in Devanagari and Tamil script, pincode serviceability check, outbound voice call (Twilio) | templates, `check_pincode`, [app/voice.py](app/voice.py) |

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design, the state machine and the
module contracts.

## How it works (one shipment)

```
TMS NDR (poll / webhook) ─▶ ingest (dedupe by ndr_id) ─▶ greeting in customer's language
customer: "kal shaam ko bhej do"         ─▶ rules NLU (Claude fallback, PII-masked)
agent:    "Kal, Budhwar 23 Dec, shaam (4–8pm) — confirm karun? HAAN / NAHI"
customer: "Haan sahi hai"                ─▶ POST /reattempt  (Idempotency-Key: ndr:{tenant}:{awb}:reattempt:{hash})
                                             500 / lost response? retry with SAME key → reconcile via GET shipment
agent:    "Ho gaya! Delivery Budhwar 23 Dec shaam ko hogi."  ─▶ timeline + ops metrics
```

## Quick start (local)

Requirements: Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

# get a TMS sandbox key (each key gets its own 2,000 NDRs)
curl -s -X POST https://d2fx6o52qv8n2b.cloudfront.net/v1/sandbox/tenants \
     -H 'Content-Type: application/json' -d '{"name":"ndr-agent"}'

cp .env.example .env        # put the api_key in TMS_API_KEY; ANTHROPIC_API_KEY is optional
# load the env file however you like, e.g. `set -a; source .env; set +a`
uvicorn app.main:app --reload --port 8000
```

Open <http://localhost:8000/console> and click **Simulate NDR**. A customer
chat opens in a new tab. Reply as the customer in any of the four languages
and watch the console update live.

### Environment flags that matter

| Variable | Default | Purpose |
|---|---|---|
| `TMS_API_KEY` | – | default tenant for polling, the console and simulation |
| `EVAL_HOOKS_ENABLED` | `false` | mounts `/api/eval/*` for the automated graders |
| `POLL_ENABLED` | `false` | polls `/v1/ndr?status=open` in the background (webhooks are also handled) |
| `AUTO_CONTACT` | `true` | start a conversation for every new NDR |
| `ANTHROPIC_API_KEY` / `LLM_MODE` | – / `auto` | enables Claude as the fallback parser (`claude-opus-5-5` by default, `LLM_MODEL` to change) |
| `REMINDER_AFTER_SECONDS` / `HANDOFF_AFTER_REMINDER_SECONDS` | `1800` / `1800` | one reminder after 30 min of silence, then hand to ops |
| `OPS_TOKEN` | – | protects the console and ops API (`?token=` once, then kept in the session) |
| `TMS_RATE_LIMIT_PER_MIN` | `24` | our own budget per sliding minute per key (the TMS allows 30; the rest is headroom for other users of the key) |
| `TMS_TURN_BUDGET_SECONDS` | `25` | all TMS work for one customer message finishes within this; an unconfirmed write is then reported as "being confirmed" and retried in the background |
| `WEBHOOK_SECRET` | – | if set, `POST /webhooks/tms` must carry it (`X-Webhook-Secret`); the NDR is re-read from the TMS either way |
| `VOICE_ENABLED` and `TWILIO_*` | `false` | outbound voice call (bonus), see below |

Every variable is documented in [.env.example](.env.example).

### Reviewer access to the ops console

The console and the ops API are protected by `OPS_TOKEN` when it is set. On
Render the blueprint generates a random value: open the service's
**Environment** tab, copy `OPS_TOKEN`, and open
`https://<your-service>.onrender.com/console?token=<value>` once (the token is
then kept for the browser session). Put that link in the submission so
reviewers can get in. The demo blueprint keeps the background poller off, so
the console shows only the conversations you (or the graders) start, not the
sandbox's 2,000 NDRs.

## Evaluation hooks (graders)

Enabled with `EVAL_HOOKS_ENABLED=true`:

```bash
curl -s -X POST localhost:8000/api/eval/conversations \
  -H 'Content-Type: application/json' \
  -d '{"awb":"DLV076A100000","tms_api_key":"tms_..."}'
# → {"conversation_id":"conv_…","messages":[{"text":"Hi Kavya, we tried delivering your Wakefit order…"}]}

curl -s -X POST localhost:8000/api/eval/conversations/conv_…/messages \
  -H 'Content-Type: application/json' -d '{"text":"parso subah theek hai"}'
# → {"messages":[{"text":"…confirm karun? HAAN / NAHI"}]}
```

A reply returns only after any TMS write-back for that message has finished
(including retries and reconciliation).

## Tests and evaluation

```bash
python -m pytest -q                         # unit + end-to-end tests against an in-process fake TMS
python -m eval.run_eval                     # 300 sample conversations → outcome accuracy, ₹/rescued
python -m eval.run_eval --chaos             # same, with injected 500s and lost write responses
python -m eval.run_eval --llm               # use Claude as the fallback parser (needs ANTHROPIC_API_KEY)
python scripts/smoke_live.py                # drives a running server against the LIVE TMS sandbox
```

## Deploy

The repo ships a `Dockerfile` and a `render.yaml`.

```bash
docker build -t ndr-agent .
docker run -p 8000:8000 -e TMS_API_KEY=tms_... -e EVAL_HOOKS_ENABLED=true ndr-agent
```

To deploy on Render: **New → Blueprint**, point it at this repo, and set
`TMS_API_KEY` (and optionally `ANTHROPIC_API_KEY`). `render.yaml` uses the
**free plan** and turns on the eval hooks. Any container host (Railway,
Fly.io, Cloud Run) works the same way: run one container and expose `$PORT`.

What the free plan means:

* **The database resets on every redeploy or restart.** The SQLite file
  lives on the container's own disk, so console history and metrics start
  empty again. Nothing that matters for correctness is lost: shipment state
  lives in the TMS, and idempotency keys are derived from the outcome, so a
  reset can never cause a double booking.
* **The service sleeps after about 15 minutes without traffic**, and the first
  request after that can take up to a minute. Open
  `https://<your-service>.onrender.com/healthz` shortly before a demo or a
  grading run to wake it up.
* For a real pilot, switch to `plan: starter` and add a persistent disk at
  `/var/data`, which keeps the database across restarts.

## Safety guarantees

* **No customer PII reaches the LLM.** Phone numbers, names (also the NDR
  name written in Devanagari or Tamil, and names introduced as "my brother
  Rahul Mehta"), house numbers, pincodes, spelled-out numbers and address
  text (building, street, area and landmark names) are swapped for
  placeholders before any Claude call and restored locally. While the bot is
  collecting an address, the LLM is not called at all. Logs pass through a
  redaction filter, HTTP client libraries are kept at WARNING whatever
  `LOG_LEVEL` says, and the ops token is redacted from logged URLs.
* **No promises.** Every customer-facing sentence is a reviewed template in
  four languages. The model extracts information but never writes replies.
  An outbound guard blocks refund, discount, cashback, compensation, waiver,
  guarantee, free-delivery and money-back wording in all four languages, on
  bot messages and on messages typed by desk agents (the API answers 422).
* **STOP is final, in every mode.** `STOP` and its phrasings ("please stop
  messaging", "band karo ye messages", "மெசேஜ் அனுப்ப வேண்டாம்") call the TMS
  opt-out endpoint and add the phone hash to a local suppression list, even
  while a desk agent owns the chat. The customer gets exactly one
  confirmation and nothing after it: no reminders, no new conversations, no
  agent messages, no voice calls. If the TMS is down, the opt-out is retried
  until it lands.
* **No double bookings.** Idempotency keys are derived from the outcome
  itself, so they are identical across retries; a key the TMS may hold for an
  older change is never reused for a new one. Writes for one shipment are
  serialised, nothing is booked after a return (RTO), and a local write
  ledger plus a read-after-write check cover lost responses. A write the TMS
  cannot confirm is reported as "being confirmed", never as failed or done.

## Outbound voice call (bonus)

When a customer does not answer on chat, the agent can call them: an IVR menu
in their language (English, Hindi or Tamil) offers 1 morning delivery on the
next valid day, 2 evening, 3 talk to the team, 9 return the parcel. The key
press (or a spoken answer) is written to the TMS through the same idempotent
write-back as the chat, under the conversation's lock, and never for a
customer who opted out. The call is placed automatically when a silent
conversation is handed to ops, or by a desk agent with **Call customer** in
the console (`POST /api/ops/conversations/{id}/call`; the button appears only
when voice is configured, see `GET /api/ops/config`).

Setup with a Twilio trial account:

1. Sign up at twilio.com (trial). Note the **Account SID** and **Auth Token**,
   and get a trial phone number (the caller ID).
2. Under *Verified Caller IDs*, verify the phone you will answer. A trial
   account can call verified numbers only. Sandbox NDR phones are fake, so
   every call goes to this number (`VOICE_DEMO_TO_NUMBER`), never to the
   number on the NDR.
3. Set the variables (Render: *Environment*; locally: `.env`):

   | Variable | Value |
   |---|---|
   | `VOICE_ENABLED` | `true` |
   | `TWILIO_ACCOUNT_SID` | `AC...` |
   | `TWILIO_AUTH_TOKEN` | the auth token (it also verifies Twilio's callbacks) |
   | `TWILIO_FROM_NUMBER` | your Twilio number, E.164 (`+1...`) |
   | `VOICE_DEMO_TO_NUMBER` | your verified phone, E.164 (`+91...`) |
   | `PUBLIC_BASE_URL` | the public **https** origin of this service, exactly as Twilio reaches it |

4. `PUBLIC_BASE_URL` must be public and exact. When the call connects, Twilio
   fetches the menu from `{PUBLIC_BASE_URL}/api/voice/menu/{conversation_id}`
   and posts the key press to `{PUBLIC_BASE_URL}/api/voice/gather/{conversation_id}`.
   Both are rejected (403) unless their `X-Twilio-Signature` matches that URL. Twilio trial
   accounts send these callbacks unsigned; an unsigned one is accepted only when its `CallSid`
   is a call this server placed, in the last 15 minutes, for that conversation and account.
   The menu is served by URL rather than sent inline because Twilio trial
   accounts reject inline TwiML. Without a public https URL the app refuses to
   dial and says why. Locally, use a tunnel (for example `ngrok http 8000`) and
   set `PUBLIC_BASE_URL` to the tunnel's https URL.
5. Open a conversation in the console and press **Call customer**.

Without these variables nothing is dialled: the console hides the button and
the API answers 503 with what is missing.

## Repository layout

```
app/
  main.py            FastAPI app, background poller + scheduler
  config.py db.py    settings, SQLite schema + data access
  tms/               TMS client (rate limit, retries, pagination) and ingestion
  writeback.py       idempotent outcome → TMS writes, ledger, reconciliation
  agent/             language, nlu, llm, pii, dates, templates, engine
  api/               eval hooks, customer chat, ops console API, webhook, voice
  brands.py metrics.py scheduler.py voice.py
web/                 ops console + WhatsApp-style customer chat (no build step)
config/brands.yaml   per-brand tone / allowed actions / languages
eval/                fake TMS with chaos + 300-conversation harness
scripts/             live smoke test
docs/discovery.md    M1 discovery note
data/                pilot pack (NDR events, sample conversations, brief, transcript)
```
