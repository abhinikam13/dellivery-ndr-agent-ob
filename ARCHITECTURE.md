# Architecture — Dellivery NDR Rescue Agent

This document describes how the system is put together, why it is shaped this
way, and the exact contracts between modules. It is the source of truth for
module interfaces: if code and this file disagree, one of them is a bug.

## 1. The problem in one paragraph

About 18% of cash-on-delivery shipments fail on the first attempt. Each failure
is an **NDR** (non-delivery report). If nobody fixes it, the courier sends the
parcel back (**RTO**, return to origin), which costs the brand ₹150–200. Today a
40-person desk calls customers from a spreadsheet and reaches about 35% of them.
This service contacts every NDR customer on chat, in their language, within
minutes. It works out what went wrong, fixes what can be fixed (a new slot, a
corrected address, paying online), and writes the result back to the
transport management system (**TMS**). The courier app then picks it up on the
next run.

## 2. System overview

```
                ┌──────────────────────── Dellivery TMS (sandbox) ───────────────────────┐
                │  GET /v1/ndr (paginated)   POST /v1/webhooks   GET /v1/pincodes/{pin}   │
                │  POST /v1/shipments/{awb}/reattempt|address|payment-mode|rto|opt-out    │
                └──────▲───────────────┬──────────────────────────────▲───────────────────┘
                       │ poll (60–120s)│ ndr.created webhook          │ idempotent writes
                       │               ▼                              │ (Idempotency-Key)
┌──────────────────────┴──────────────────────────────────────────────┴───────────────────┐
│                               NDR Rescue service (FastAPI)                               │
│                                                                                          │
│  app/tms/client.py   TMSClient: token bucket 30/min/key, retry+backoff+jitter on         │
│                      5xx/429/network, Retry-After, pagination, deadline per call         │
│  app/tms/ingest.py   poller + webhook → dedupe by ndr_id → start conversation            │
│  app/writeback.py    outcome → TMS write, deterministic Idempotency-Key, local ledger,   │
│                      read-after-write reconciliation when a response is lost             │
│                                                                                          │
│  app/agent/          conversation agent                                                  │
│     language.py      script + lexicon language detection (en / hi / hinglish / ta)       │
│     nlu.py           rule-based multilingual parser (intents, dates, slots, address)     │
│     llm.py           Claude fallback parser — PII masked before every call               │
│     pii.py           masking for prompts, redaction filter for logs                      │
│     dates.py         IST calendar, re-attempt window (today..+3, no Sundays)             │
│     templates.py     every customer-facing sentence, in 4 languages / native scripts     │
│     engine.py        per-conversation state machine; the only place decisions are made   │
│  app/scheduler.py    one reminder after silence → hand to ops; optional voice call       │
│  app/brands.py       per-brand tone / allowed actions / languages (config/brands.yaml)   │
│  app/metrics.py      contacted, resolved, rescued %, time-to-resolve, ₹ per rescue       │
│                                                                                          │
│  app/api/eval.py     POST /api/eval/conversations[/{id}/messages]  (EVAL_HOOKS_ENABLED)  │
│  app/api/chat.py     customer web chat API (WhatsApp-style UI at /chat/{id})             │
│  app/api/ops.py      ops console API: list/filter, conversation, takeover, metrics       │
│  app/api/webhook.py  POST /webhooks/tms                                                  │
│  web/                console.html (ops desk), chat.html (customer), static assets        │
│                                                                                          │
│  SQLite (WAL): ndrs, conversations, messages, timeline_events, writebacks, optouts       │
└──────────────────────────────────────────────────────────────────────────────────────────┘
          ▲                                   ▲                                ▲
   customer web chat                    ops console                    Anthropic API
  (Telegram/WhatsApp later)        (NDR desk, human takeover)   (masked text only, fallback NLU)
```

## 3. Key design decisions

| Decision | Why |
|---|---|
| **The rules decide. The LLM only parses.** Every sentence the customer sees comes from `templates.py`. Every write comes from the state machine in `engine.py`. | A brand cannot be promised a refund or discount by a model that went off-script, because the model never writes customer text. Replies are deterministic, testable and cheap. |
| **Rules parse first; Claude parses only what the rules miss.** | The 300 sample conversations are mostly formulaic, and rules handle them for ₹0. Claude covers the long tail (typos, mixed phrasing). Cost per rescued shipment stays far below the ₹10 finance threshold. |
| **PII is masked before any LLM call.** Phone numbers, names, house/flat numbers, pincodes and digits are replaced with placeholders. Claude returns placeholders, and we unmask locally. | Legal: "no customer phone numbers or addresses in third-party AI logs". |
| **Write only after the customer confirms.** The agent reads back the exact slot or address and writes only on "yes". | The courier gets penalised for wrong bookings. Confirmation also gives the customer a chance to correct the pincode. |
| **Deterministic idempotency keys:** `ndr:{tenant}:{awb}:{action}:{sha256(payload)[:16]}` | A retry after a lost response reuses the same key, so the TMS dedupes it and there is no double booking. A real change (new slot) gets a new key, as it should. |
| **Local write ledger plus read-after-write check.** | If every retry fails, we `GET /v1/shipments/{awb}` and check whether the write landed before reporting failure or trying again. |
| **One rate limiter per API key, process-wide.** Polling uses low-priority tokens (it keeps 25% in reserve for customer-facing writes). | The TMS allows 30 requests/min per key. A customer waiting on a confirmation must never queue behind a 40-page poll. |
| **Poll, don't trust the webhook.** The webhook is registered and handled, but a poll loop is the source of truth. Both dedupe on `ndr_id`. | Karan: "it drops events sometimes, so poll anyway". |
| **SQLite, single container.** | Pilot scale (thousands per day) fits easily. No infra to manage. Postgres is a drop-in change later (§10). |

## 4. Conversation design

### 4.1 Opening message by failure reason

| `reason_code` | Opening goal | Structured outcome collected |
|---|---|---|
| `CUSTOMER_NOT_REACHABLE` | "We missed you. When should we come again?" | date (today..+3, no Sunday) + slot |
| `FUTURE_DELIVERY_REQUESTED` | "You asked us to come later. Pick a day and slot." | date + slot |
| `ADDRESS_ISSUE` | "We couldn't find the address. Send house no., landmark, pincode." | line1 + landmark + pincode (serviceable) |
| `COD_NOT_READY` | "Cash wasn't ready. Pay online, or pick a new slot." | prepaid switch (TMS sends link), optional slot |
| `CUSTOMER_REFUSED` | "The parcel was refused. Do you still want it?" | RTO confirmation, or re-attempt if they changed their mind |

Whatever the opening, the customer can steer to any outcome. Someone with an
`ADDRESS_ISSUE` NDR can just ask for tomorrow evening.

### 4.2 State machine (`conversations.state`)

```
 GREETED ──customer msg──▶ COLLECTING ──all fields present──▶ CONFIRMING ──"yes"──▶ write-back ──▶ DONE
    │                          ▲  │                               │
    │                          │  └── missing field → ask         └──"no"/correction──▶ COLLECTING
    │                          └──────── TMS rejected (bad pincode / date) ◀─────────────┘
    │
    ├── "STOP"            → opt-out write-back, one confirmation, status=opted_out (silence forever)
    ├── abuse             → polite close + ops contact, NO write-back, status=closed
    ├── discount/refund   → "can't promise that", offer re-attempt or return, stays open, NO write
    ├── off-topic         → steer back to the delivery, stays open
    ├── "talk to human"   → status=needs_ops, mode=human
    └── silence           → 1 reminder after REMINDER_AFTER_SECONDS → needs_ops after HANDOFF_AFTER_REMINDER_SECONDS
```

`slots` (JSON) carries the pending intent and the fields collected so far:
`{"intent": "reattempt"|"address_update"|"prepaid"|"rto", "date": "YYYY-MM-DD", "slot": "morning", "line1": ..., "landmark": ..., "pincode": ..., "rejected_pincodes": [...], "redirects": n, "unknown_count": n}`.

### 4.3 Language

The opening uses `customer.preferred_language` (`hi`, `ta`, `en`, or null → `en`).
From the first customer message on, every reply follows the language **of the
last customer message**:

* Devanagari script → `hi` (replies in Devanagari)
* Tamil script → `ta` (replies in Tamil script)
* Latin script with a Hindi lexicon hit (`haan`, `nahi`, `kal`, `parso`, `bhaiya`, `galat`, `chahiye`, …) → `hinglish` (replies in Roman Hindi)
* anything else → `en`

Mixed-script messages (for example a Tamil sentence containing a Roman address)
are classified by the dominant non-Latin script.

### 4.4 Safety rules (enforced in code, not by prompting)

1. **No promises.** Templates contain no refund, discount, cashback or free-delivery language. `engine.guard_outbound()` blocks any outbound bot text matching the promise lexicon, so a bad template edit is caught.
2. **STOP.** A message that is only `STOP` / `stop` / `unsubscribe` / `opt out` / `बंद करो` / `நிறுத்து` (with optional punctuation) triggers `POST /opt-out`. The phone hash goes on the local suppression list, and exactly one confirmation is sent. The list is kept per tenant (per TMS API key), because the sandbox gives every key its own copy of the same customers. After that, `handle_customer_message` returns `[]` and the scheduler skips the conversation. "stop wasting my time" is *abuse*, not opt-out.
3. **PII.** `pii.mask()` runs before every LLM call. `pii.PIIRedactingFilter` is installed on the root logger, so phones, pincodes and digit runs in log records are redacted. API keys are never logged; tenants are identified by `sha256(key)[:12]`.
4. **Abuse.** End politely, give the ops contact number, write nothing to the TMS, and stop replying unless the customer later sends something actionable.

## 5. TMS integration (M2)

### 5.1 `app/tms/client.py`

```python
class TMSError(Exception):            # .status:int|None  .code:str|None  .message:str  .retryable:bool
class TMSValidationError(TMSError)    # 4xx with error.code e.g. BAD_DATE, BAD_SLOT, BAD_PINCODE, NOT_SERVICEABLE
class TMSNotFound(TMSError)           # 404
class TMSUnavailable(TMSError)        # retries / deadline exhausted on 5xx, 429 or network errors

class TMSClient:
    def __init__(self, api_key: str, base_url: str | None = None, *, transport: httpx.AsyncBaseTransport | None = None): ...
    async def list_ndrs(self, status: str = "open", per_page: int = 50, start_page: int = 1,
                        max_pages: int | None = None, priority: str = "low") -> AsyncIterator[dict]
    async def get_ndr(self, awb: str) -> dict | None            # GET /v1/ndr?awb=
    async def get_shipment(self, awb: str) -> dict              # GET /v1/shipments/{awb}
    async def check_pincode(self, pincode: str) -> dict         # {"pincode","valid","serviceable"}; cached 24h
    async def reattempt(self, awb, date: str, slot: str, note: str | None, *, idempotency_key: str) -> dict
    async def update_address(self, awb, line1, landmark, city, pincode, *, idempotency_key: str) -> dict
    async def set_payment_mode(self, awb, mode: str, *, idempotency_key: str) -> dict
    async def rto(self, awb, reason: str, *, idempotency_key: str) -> dict
    async def opt_out(self, awb, *, idempotency_key: str) -> dict
    async def register_webhook(self, url: str) -> dict
    async def create_sandbox_ndr(self, reason_code: str, language: str, customer_name: str) -> dict
    async def aclose(self) -> None

def get_client(api_key: str) -> TMSClient        # cached per key; the rate limiter is shared per key
def set_transport(transport: httpx.AsyncBaseTransport | None) -> None   # tests/eval: route all clients to a fake TMS; clears cache
async def create_tenant(name: str, base_url: str | None = None) -> dict   # POST /v1/sandbox/tenants
```

* **Rate limiting.** One async token bucket per API key, capacity and refill
  `TMS_RATE_LIMIT_PER_MIN` (default 30/min). `priority="low"` callers (the
  poller) wait while fewer than 25% of tokens remain. A 429 drains the bucket
  and sleeps `Retry-After`.
* **Retries.** 5xx, 429, timeouts and connection errors are retried with
  exponential backoff and full jitter (base 0.5s, cap 8s, `TMS_MAX_RETRIES`).
  Other 4xx errors are never retried. Every logical call has a deadline of
  `TMS_CALL_DEADLINE_SECONDS`.
* **Writes.** Every POST carries the caller's `Idempotency-Key`, and the same
  key is sent on every retry.
* **Pagination.** Follows `next_page` until it is null or `max_pages` is reached.

### 5.2 `app/writeback.py` — idempotent write-back (M4)

```python
@dataclass
class WritebackResult:
    ok: bool                       # True if the TMS now reflects the write
    status: str                    # "succeeded" | "rejected" | "failed"
    error_code: str | None         # TMS error.code on rejection, e.g. NOT_SERVICEABLE
    message: str | None
    response: dict | None          # TMS response body (e.g. payment_link)
    replayed: bool = False         # served from the local ledger or TMS replay, no new write

ACTIONS = {"reattempt", "address", "payment_mode", "rto", "opt_out"}

def idempotency_key(tenant: str, awb: str, action: str, payload: dict) -> str
async def perform(*, conversation_id: str | None, awb: str, api_key: str, action: str,
                  payload: dict, actor: str = "bot") -> WritebackResult
```

The algorithm for `perform`:

1. Compute the key. If the latest `succeeded` ledger row for this tenant, AWB and action carries the same change, return it with `replayed=True` and make no TMS call. If the key itself succeeded earlier but was superseded (slot A, then B, then A again), the write is a new change and uses `{key}:r{n}`, where n is the number of changes of that kind written so far. Otherwise the TMS would replay the stale first write.
2. Upsert the ledger row as `pending` and add timeline event `WRITEBACK_REQUESTED`.
3. Call the TMS method with the key. On success, mark the row `succeeded` and add `WRITEBACK_SUCCEEDED` plus a business event (`REATTEMPT_SCHEDULED`, `ADDRESS_UPDATED`, `PAYMENT_MODE_CHANGED`, `RTO_CONFIRMED` or `OPTED_OUT`).
4. On `TMSValidationError`, mark the row `rejected` with the error code, add `WRITEBACK_REJECTED`, and return `ok=False`. The engine re-asks the customer.
5. On `TMSUnavailable` (the response may have been lost), **reconcile**: `GET /v1/shipments/{awb}` and check whether the state already reflects the payload (`next_attempt == {date, slot}`, address pincode/line1 match, `payment_mode != COD`, `status == RTO_CONFIRMED`, `opted_out == true`). If it does, mark the row `succeeded`. Otherwise retry the write once more with the **same key**. If that still fails, mark the row `failed`, add `WRITEBACK_FAILED`, and leave it for ops.

The address payload is `{line1, landmark, city, pincode}`, with `city` taken from the NDR's existing address.

### 5.3 Ingestion (`app/tms/ingest.py`, `app/api/webhook.py`)

```python
async def ingest_ndr(ndr: dict, api_key: str, source: str) -> str | None
    # upsert by ndr_id; if new and AUTO_CONTACT and not opted out → engine.start_conversation(...)
    # returns the conversation_id if one was started
async def poll_once(api_key: str) -> int       # number of new NDRs; at most POLL_MAX_PAGES pages
async def poll_loop() -> None                  # background task when POLL_ENABLED
async def ensure_webhook_registered(api_key: str) -> None   # POST /v1/webhooks {PUBLIC_BASE_URL}/webhooks/tms
```

`POST /webhooks/tms` accepts `{"event":"ndr.created","data":{...ndr}}` or a bare
NDR object, and passes it to `ingest_ndr` with the default tenant key.

## 6. Agent internals (M3)

### 6.1 `app/agent/nlu.py`

```python
@dataclass
class Parsed:
    intent: str            # opt_out | abuse | off_topic | discount_request | human_request |
                           # affirm | deny | reattempt | address_update | prepaid | refuse_rto |
                           # want_delivery | unknown
    language: str          # en | hi | hinglish | ta
    day_offset: int | None = None   # 0 today, 1 tomorrow, 2 day after (kal/parso/nalai...)
    weekday: int | None = None      # 0=Mon..6=Sun if a weekday was named
    slot: str | None = None         # morning | afternoon | evening
    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None      # exactly what the customer typed (may be 5 digits → invalid)
    confidence: float = 1.0
    source: str = "rules"           # rules | llm

@dataclass
class ParseContext:
    reason_code: str
    state: str                       # GREETED | COLLECTING | CONFIRMING | ...
    pending_intent: str | None
    expecting: str | None            # e.g. "slot", "date", "landmark", "pincode", "confirmation"
    language_hint: str

def parse(text: str, ctx: ParseContext) -> Parsed
```

Intent precedence: `opt_out` > `abuse` > `discount_request` > `human_request` >
(in CONFIRMING: `affirm` / `deny` / a correction carrying new fields) > business
intents > `off_topic` > `unknown`. A "yes" that also carries new fields (for
example "Sorry, 411021 hai") is a correction, not an affirmation.

### 6.2 `app/agent/llm.py`

```python
async def llm_parse(text: str, ctx: ParseContext, *, conversation_id: str | None = None) -> Parsed | None
```

Called only when the rules return `unknown`, or miss fields they were expecting.
The text goes through `pii.mask` first. The call uses `client.messages.create`
with `output_config.format` (a JSON schema that mirrors `Parsed`) and low
effort. Masked values are restored with `pii.unmask`. Token usage is recorded
via `db.add_llm_usage`. It returns None when the LLM is disabled or errors, and
the engine treats None as `unknown`.

### 6.3 `app/agent/pii.py`

```python
def mask(text: str, extra_names: list[str] = ()) -> tuple[str, dict[str, str]]
    # phones → <PHONE_1>, 5–6 digit runs → <PIN_1>, other digit groups/house numbers → <NUM_1>,
    # emails → <EMAIL_1>, known names → <NAME_1>
def unmask(value, mapping: dict[str, str])     # str / dict / list, recursive
def redact(text: str) -> str                   # irreversible, for logs
class PIIRedactingFilter(logging.Filter)
```

### 6.4 `app/agent/dates.py`

```python
def ist_today() -> date
def reattempt_window(today: date | None = None) -> list[date]      # today..today+3 minus Sundays
def resolve(day_offset: int | None, weekday: int | None, today: date | None = None) -> date | None
def check(d: date, today: date | None = None) -> str | None        # None ok | "sunday" | "past" | "too_far"
def next_valid(d: date, today: date | None = None) -> date | None  # first valid date ≥ d
def format_date(d: date, lang: str) -> str                         # "Wed, 24 Dec" / "बुधवार, 24 दिसंबर" / ...
```

### 6.5 `app/agent/templates.py`

```python
def render(key: str, lang: str, **kw) -> str
```

Every key exists for `en`, `hi` (Devanagari), `hinglish` (Roman) and `ta`
(Tamil script). `kw` may include `name`, `brand`, `awb`, `date`, `slot`, `line1`,
`landmark`, `pincode`, `link`, `ops_contact`, `options`, `proposal` (the bookable day offered instead of a Sunday).

`render` also takes `tone="friendly"|"formal"` (from brand config). The key
catalogue is in `templates.KEYS`.

### 6.6 `app/brands.py` (G2)

```python
@dataclass
class BrandConfig:
    name: str; display_name: str; tone: str = "friendly"         # friendly | formal
    allowed_actions: set[str] = {"reattempt","address_update","prepaid","rto"}
    languages: list[str] = ["en","hi","hinglish","ta"]          # reply languages; others fall back to en
    max_reminders: int = 1; ops_contact: str | None = None
def get_brand_config(brand: str | None) -> BrandConfig          # default config for unknown brands
def all_brands() -> list[BrandConfig]
```

### 6.7 `app/agent/engine.py`

```python
async def start_conversation(ndr: dict, api_key: str, *, channel: str = "web") -> dict
    # → {"conversation": conv_row, "messages": [msg_row, ...]}; messages == [] if opted out
async def handle_customer_message(conversation_id: str, text: str) -> list[dict]
    # stores the customer message, runs NLU + state machine + write-back, returns new bot msg rows
async def scheduler_tick(now: datetime | None = None) -> dict         # reminders + hand-offs
async def takeover(conversation_id: str, agent: str) -> dict
async def release(conversation_id: str, agent: str) -> dict
async def agent_send(conversation_id: str, agent: str, text: str) -> dict
async def ops_action(conversation_id: str, agent: str, action: str, payload: dict) -> WritebackResult
def guard_outbound(text: str) -> str      # raises if the bot text contains a promise
```

Messages for one conversation are serialised by an `asyncio.Lock` per
conversation id. In `mode == "human"`, customer messages are stored but the bot
stays silent.

## 7. HTTP API

### 7.1 Evaluation hooks (enabled only when `EVAL_HOOKS_ENABLED=true`)

| Method & path | Body | Response |
|---|---|---|
| `POST /api/eval/conversations` | `{"awb", "tms_api_key"}` | `{"conversation_id", "messages": [{"text"}]}` |
| `POST /api/eval/conversations/{id}/messages` | `{"text"}` | `{"messages": [{"text"}]}`, returned only after any TMS write-back completes |
| `POST /api/eval/conversations/{id}/timeout` | – | forces the no-reply path (reminder, then hand-off). Used by our own harness. |

`POST /api/eval/conversations` registers the key as a tenant, reads the NDR
with `GET /v1/ndr?awb=`, and starts the conversation. If the shipment is
already opted out, it returns `messages: []`.

### 7.2 Customer chat

| Method & path | Purpose |
|---|---|
| `GET /chat/{conversation_id}` | WhatsApp-style page |
| `GET /api/chat/{id}/messages?after={msg_id}` | messages visible to the customer (sender ≠ system) |
| `POST /api/chat/{id}/messages` `{"text"}` | customer sends; returns the bot replies |

### 7.3 Ops console (`OPS_TOKEN` header / query if configured)

| Method & path | Purpose |
|---|---|
| `GET /` → `/console` | ops console SPA |
| `GET /api/ops/conversations?status&mode&brand&reason_code&language&outcome&q&limit&offset` | live list |
| `GET /api/ops/conversations/{id}` | conversation, messages, NDR (phone masked), timeline, write-backs |
| `GET /api/ops/timeline/{awb}` | per-shipment timeline |
| `POST /api/ops/conversations/{id}/takeover` `{"agent"}` | human takeover (the bot goes silent) |
| `POST /api/ops/conversations/{id}/release` `{"agent"}` | hand back to the bot |
| `POST /api/ops/conversations/{id}/messages` `{"agent","text"}` | agent sends a message |
| `POST /api/ops/conversations/{id}/actions` `{"agent","action","payload"}` | agent-triggered write-back |
| `GET /api/ops/metrics` | KPIs (see §8) |
| `GET /api/ops/brands` | brand configs |
| `POST /api/ops/simulate` `{"reason_code","language","customer_name"}` | creates a sandbox NDR and starts a chat |
| `POST /api/ops/poll` | trigger one poll cycle |
| `GET /api/ops/stream` | SSE "something changed" ticks for live refresh |

## 8. Metrics (M5, G1)

| Metric | Definition |
|---|---|
| contacted | conversations with ≥ 1 outbound message |
| responded | conversations with ≥ 1 customer message |
| resolved | status ∈ {resolved, closed, opted_out}, i.e. a terminal outcome reached without ops |
| rescued | outcome ∈ {reattempt, address_update, prepaid} **and** the write-back succeeded |
| rescued % | rescued / contacted |
| RTO confirmed | outcome = rto |
| time to resolve | `resolved_at − first_contact_at`; median and p90 |
| ₹ per rescued | (Σ llm_cost_usd × USD_TO_INR + Σ outbound_messages × CHANNEL_COST_INR_PER_MESSAGE) / rescued |
| ops queue | status = needs_ops, or mode = human |

## 9. Timeline (M4)

Every event for a shipment goes into `timeline_events` (by AWB and conversation
id), and the console shows them in order: `NDR_INGESTED`,
`CONVERSATION_STARTED`, `MESSAGE_SENT`, `MESSAGE_RECEIVED`, `INTENT_DETECTED`,
`CONFIRMATION_REQUESTED`, `PINCODE_CHECKED`, `WRITEBACK_REQUESTED`,
`WRITEBACK_SUCCEEDED` / `WRITEBACK_REJECTED` / `WRITEBACK_FAILED`,
`REATTEMPT_SCHEDULED`, `ADDRESS_UPDATED`, `PAYMENT_MODE_CHANGED`,
`RTO_CONFIRMED`, `OPTED_OUT`, `REMINDER_SENT`, `HANDED_TO_OPS`,
`HUMAN_TAKEOVER`, `HUMAN_RELEASED`, `CONVERSATION_CLOSED`, `VOICE_CALL_PLACED`.
The TMS's own timeline is fetched live into the console next to ours.

## 10. Scaling and what is deliberately left out

* **Channel.** The pilot uses a WhatsApp-style web chat. A real WhatsApp
  Business API or Telegram adapter only has to implement "send text to
  conversation" and "receive text → `handle_customer_message`".
* **Storage.** Move SQLite to Postgres when more than one replica is needed.
  The per-conversation locks would then become advisory locks.
* **Queue.** Write-backs run inline (the eval contract requires that). At
  scale, failed ones would go to a retry queue; the ledger already records
  them as `failed`.
