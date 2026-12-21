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
| ₹ cost per rescued shipment (rules-first parsing, channel cost included) | **₹0.54** (finance threshold: ₹10) |
| Automated tests | 579 passing, no network needed |
| Live smoke test against the real TMS sandbox | 6/6 scenarios pass |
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

Every variable is documented in [.env.example](.env.example).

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
`TMS_API_KEY` (and optionally `ANTHROPIC_API_KEY`). `render.yaml` turns on the
eval hooks and mounts a disk for the SQLite database. Any container host
(Railway, Fly.io, Cloud Run) works the same way: run one container and expose
`$PORT`.

## Safety guarantees

* **No customer PII reaches the LLM.** Phone numbers, names, house numbers,
  pincodes and digit runs are swapped for placeholders before any Claude
  call and restored locally. Logs pass through a redaction filter.
* **No promises.** Every customer-facing sentence is a reviewed template in
  four languages. The model extracts information but never writes replies.
  An outbound guard blocks any refund, discount or free-delivery promise.
* **STOP is final.** A bare `STOP` calls the TMS opt-out endpoint and adds
  the phone hash to a local suppression list. The customer gets exactly one
  confirmation and nothing after it: no reminders, no new conversations.
* **No double bookings.** Idempotency keys are derived from the outcome
  itself, so they are identical across retries. A local write ledger and a
  read-after-write check against the shipment cover lost responses.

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
