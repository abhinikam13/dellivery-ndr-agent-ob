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
│  app/tms/client.py   TMSClient: sliding window 24/min/key, retry+backoff+jitter on       │
│                      5xx/429/network, Retry-After, pagination, deadline per call + turn  │
│  app/tms/ingest.py   poller + webhook → dedupe by ndr_id → start conversation            │
│  app/writeback.py    outcome → TMS write, deterministic Idempotency-Key, local ledger,   │
│                      one writer per AWB, no write after RTO, read-after-write checks     │
│                                                                                          │
│  app/agent/          conversation agent                                                  │
│     language.py      script + lexicon language detection (en / hi / hinglish / ta)       │
│     nlu.py           rule-based multilingual parser (intents, dates, slots, address)     │
│     llm.py           Claude fallback parser — PII masked before every call               │
│     pii.py           masking for prompts, redaction filter for logs                      │
│     dates.py         IST calendar, re-attempt window (today..+3, no Sundays)             │
│     templates.py     every customer-facing sentence, in 4 languages / native scripts     │
│     guard.py         blocks promises (refund/discount/…) in any outbound text            │
│     pincodes.py      city from a pincode's 3-digit prefix (560xxx → Bengaluru)           │
│     engine.py        per-conversation state machine; the only place decisions are made   │
│  app/scheduler.py    one reminder after silence → hand to ops; optional voice call       │
│  app/brands.py       per-brand tone / allowed actions / languages (config/brands.yaml)   │
│  app/metrics.py      contacted, resolved, rescued %, time-to-resolve, ₹ per rescue       │
│                                                                                          │
│  app/api/eval.py     POST /api/eval/conversations[/{id}/messages]  (EVAL_HOOKS_ENABLED)  │
│  app/api/chat.py     customer web chat API (WhatsApp-style UI at /chat/{id})             │
│  app/api/ops.py      ops console API: list/filter, conversation, takeover, actions,      │
│                      call customer, simulate, config, metrics, live stream               │
│  app/api/webhook.py  POST /webhooks/tms (NDR re-read from the TMS, never trusted)        │
│  app/voice.py        outbound Twilio call (To/From/Url only), demo number, menu TwiML    │
│  app/api/voice.py    Twilio callbacks: /api/voice/menu/{id} (menu) + /gather/{id} (key)  │
│  web/                console.html (ops desk), chat.html (customer), static assets        │
│                                                                                          │
│  SQLite (WAL): tenants, ndrs, conversations, messages, timeline_events, writebacks,      │
│                optouts, kv                                                               │
└──────────────────────────────────────────────────────────────────────────────────────────┘
          ▲                                   ▲                                ▲
   customer web chat                    ops console                    Anthropic API
  (Telegram/WhatsApp later)        (NDR desk, human takeover)   (masked text only, fallback NLU)
```

## 3. Key design decisions

The full reasoning behind each decision (problem, options considered, choice, cost) is in
[docs/decisions.md](docs/decisions.md).

| Decision | Why |
|---|---|
| **The rules decide. The LLM only parses.** Every sentence the customer sees comes from `templates.py`. Every write comes from the state machine in `engine.py`. | A brand cannot be promised a refund or discount by a model that went off-script, because the model never writes customer text. Replies are deterministic, testable and cheap. |
| **Rules parse first; Claude parses only what the rules miss.** | The 300 sample conversations are mostly formulaic, and rules handle them for ₹0. Claude covers the long tail (typos, mixed phrasing). Cost per rescued shipment stays far below the ₹10 finance threshold. |
| **PII is masked before any LLM call.** Phone numbers, names, house/flat numbers, pincodes, digits and address text are replaced with placeholders, and address-collecting turns are never sent. Claude returns placeholders, and we unmask locally. | Legal: "no customer phone numbers or addresses in third-party AI logs". |
| **Write only after the customer confirms.** The agent reads back the exact slot or address and writes only on "yes". | The courier gets penalised for wrong bookings. Confirmation also gives the customer a chance to correct the pincode. |
| **Deterministic idempotency keys:** `ndr:{tenant}:{awb}:{action}:{sha256(payload)[:16]}` | A retry after a lost response reuses the same key, so the TMS dedupes it and there is no double booking. A real change (new slot) gets a new key, as it should. A key the TMS may already hold for an older change is never sent for a new one (`:r{n}` suffix), because the TMS would replay the stale write. |
| **Local write ledger plus read-after-write check.** | If every retry fails, we `GET /v1/shipments/{awb}` and check whether the write landed before reporting failure or trying again. |
| **One sliding-window rate limiter per API key, process-wide, at 24/min.** Polling uses low-priority slots (it keeps 25% in reserve for customer-facing writes). | The TMS allows 30 requests per sliding minute per key, and graders call it with the same key we use for them. A token bucket would allow 60 in the first minute. A customer waiting on a confirmation must never queue behind a 40-page poll. |
| **A time budget per customer turn** (`TMS_TURN_BUDGET_SECONDS`, 25 s) covers the pre-check, the write and the read-back. | Each call has its own 60 s deadline, so four calls in a row could take minutes. A grader's HTTP client times out long before that. A write that is not confirmed within the budget is reported truthfully ("being confirmed") and retried in the background with the same key. |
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
    │                       (with a request in the same message: refuse, then read the request back)
    ├── off-topic         → steer back to the delivery, stays open
    ├── "talk to human"   → status=needs_ops, mode=human
    └── silence           → 1 reminder after REMINDER_AFTER_SECONDS → needs_ops after HANDOFF_AFTER_REMINDER_SECONDS
```

**After DONE.** A chat can't be locked (on WhatsApp the customer can always type), so the bot stops answering
instead of repeating itself (`_after_done`). The first message that asks for nothing new ("ok", "thanks", "hi")
gets one wrap-up line (`all_set` with what was written; `all_set_rto` after a return, with no invitation to pick a
day). After that, acknowledgements (yes/no, thanks-words in all four languages, emoji only, a restatement of what
was written) get no reply (`REPLY_SKIPPED` on the timeline). An unclear message or a question gets one
`after_done_hint` (how to change the booking or reach the team; `already_rto` after a return), then no reply to
further unclear messages. A real change (a different day or address) is read back and written after a fresh yes,
and its own resolution gets a new wrap-up; "talk to a person" and STOP are always handled.

`slots` (JSON) carries the pending intent and the fields collected so far:
`{"intent": "reattempt"|"address_update"|"prepaid"|"rto", "date": "YYYY-MM-DD", "slot": "morning", "line1": ..., "landmark": ..., "pincode": ..., "city": ..., "pending_reattempt": {"date": ..., "slot": ...}, "rejected_pincodes": [...], "redirects": n, "unknown_count": n}`.

**A day and an address together** ("kal sham, 7th cross rd hoodi, blr ye address pe"). The address goes first,
the day is kept in `slots.pending_reattempt` (also when it comes later, while the address is collected or read
back, or when an unconfirmed re-attempt read-back is interrupted by an address change). The first reply says the
time was noted (`reattempt_noted`). A Sunday is swapped for the nearest bookable day right away and said so (`reattempt_noted_sunday`). A day outside the window is not claimed as noted; the customer is told they will be asked for a day once the address is saved (`reattempt_noted_unavailable`). Right after the address write succeeds, the same turn reads the day back
on its own (`confirm_reattempt_next`, or `confirm_reattempt_sunday` proposing the next bookable day when it was
a Sunday; a day outside the window asks for another day); it is written only after its own yes. A failed or
rejected address write never moves on to the day, and a day already booked is not read back again. "Naya
address nahi chahiye" / "I don't want to change the address" drops an unwritten address change and books the
noted day instead; it is never a return request.

**Address pieces.** line1 must carry a house/flat/door number: an ordinal or a street, sector, lane or floor
number ("7th cross", "Sector 15", "Lane 3") is not one, and a street alone gets `ask_house_number*` (with the
landmark and/or pincode if those are missing too). While collecting, pieces add up, house number first and
without repeating a part ("7th cross rd hoodi" + "house no 42" → "house no 42, 7th cross rd hoodi"). Once a
whole address was collected, a new line corrects it: a full line with its own number replaces it ("no, it is
Flat 9, Lake View Apartments"), a bare number replaces only the number, and a street keeps the number. The city
travels in its own field: city names and shorthand (`blr`, `bombay`, `dilli`, `hyd`, `madras`, `ggn`, `cal` …)
are taken out of line1 (also when named before the address: "mumbai ka address: flat 12, ..."), and a city other
than the NDR's is read back ("City: Mumbai") and written. When no city is named, the new pincode's three-digit prefix gives the city (`app/agent/pincodes.py`: 560xxx is Bengaluru, 411xxx is Pune …). If that city differs from the NDR's, it is written and read back the same way, so a Bengaluru pincode on a Mumbai NDR is not written with "Mumbai". An unknown prefix keeps the NDR's city. The request itself is not a piece ("address badal do,
flat 701" gives "flat 701"), and initials stay in the street name ("J.P. Nagar").

### 4.3 Language

The opening uses `customer.preferred_language` (`hi`, `ta`, `en`, or null → `en`).
From the first customer message on, every reply follows the language **of the
last customer message**:

* Devanagari script → `hi` (replies in Devanagari)
* Tamil script → `ta` (replies in Tamil script)
* Latin script with a Hindi lexicon hit (`haan`, `nahi`, `kal`, `parso`, `bhaiya`, `galat`, `chahiye`, …,
  and chat spellings such as `krdo`, `kro`, `nhi`, `chaiye`, `gya`) → `hinglish` (replies in Roman Hindi).
  Ambiguous words (`do`, `hai`, `naya`, `h` …) count only when they outnumber English function words; in a
  Hindi or Hinglish conversation a tie stays `hinglish`
* a short Latin message with no cue (`ok`, `yes`) or an address on its own keeps the conversation's language
  (block letters, "9th main" and a landmark's name such as "near Art of Living" do not count as English)
* Latin script with an unambiguous Roman-Tamil (Tanglish) word (`naalai`, `kaalai`, `anuppunga`, `vendam`, `mugavari`, `sevvai` …), at least as many as strong Hindi cues → `ta` (replies in Tamil script) from any conversation language; ambiguous Tanglish words (`sari`, `illa`, `veedu` …) keep `ta` only in a Tamil conversation
* anything else → `en`

Mixed-script messages (for example a Tamil sentence containing a Roman address)
are classified by the dominant non-Latin script.

### 4.4 Safety rules (enforced in code, not by prompting)

1. **No promises.** Templates contain no refund, discount, cashback or free-delivery language. `engine.guard_outbound()` (`app/agent/guard.py`) blocks outbound text that promises a refund, discount, cashback, compensation, waiver, guarantee, free delivery/gift, "% off" or money back, in all four languages. A mention passes only when a negation belongs to it: earlier in its clause or list ("I can't offer discounts, refunds or free delivery") or right after it ("छूट नहीं दे सकते"). A negation elsewhere ("10% discount, don't worry") does not count. It runs on every bot message (with the customer's own read-back values, such as a landmark called "Discount Bazaar", left out) and on every message a desk agent types (`PromiseBlocked`, HTTP 422, timeline `AGENT_MESSAGE_BLOCKED`).
2. **STOP.** A message that is only an opt-out request triggers `POST /opt-out`: `STOP` / `unsubscribe` / `opt out` / `बंद करो` / `நிறுத்து`, or a short grammar of a stop verb or a refused messaging noun plus filler words ("please stop messaging me", "Remove me from your list", "band karo ye messages", "mujhe message mat karo", "मुझे और मैसेज नहीं चाहिए", "இனி மெசேஜ் அனுப்ப வேண்டாம்"). Any other content word (a date, "delivery", "wasting my time", "back") means it is not an opt-out. The phone hash goes on the local suppression list, and exactly one confirmation is sent. The list is kept per tenant (per TMS API key), because the sandbox gives every key its own copy of the same customers. After that, `handle_customer_message` returns `[]`, the scheduler skips the conversation, agent messages are refused (409) and no voice call is placed. STOP works in every mode: while a desk agent owns the chat, the rules still check each customer message for an opt-out (and nothing else). If the TMS opt-out write is not confirmed, it is retried with the same key on the customer's next message, on every scheduler tick and on the next eval start for that AWB, until the TMS shows `opted_out`. "stop wasting my time" is *abuse*, not opt-out.
3. **PII.** `pii.mask()` runs before every LLM call and also masks address text and names (§6.3). While the bot is collecting an address, the LLM is not called at all. `pii.PIIRedactingFilter` is installed on the root logger, so phones, pincodes, digit runs and `?token=` / `?secret=` query values in log records are redacted. The `anthropic`, `httpx` and `httpcore` loggers stay at WARNING whatever `LOG_LEVEL` says, because at DEBUG they log full request bodies. API keys are never logged; tenants are identified by `sha256(key)[:12]`.
4. **Abuse.** End politely, give the ops contact number, write nothing to the TMS, and stop replying unless the customer later sends something actionable. Profanity always ends the chat; an insult or complaint that comes with a request ("Stupid of me, I missed the call. Tomorrow evening please", "kya bakwas hai, kal subah bhejo") is served politely instead.
5. **"I already paid."** We cannot verify a payment, so nothing is switched and no second link is sent: the bot says the order still shows cash on delivery, puts the conversation in the ops queue (`needs_ops`, timeline `HANDED_TO_OPS` reason `payment_claim`) and can still book a new delivery day.

## 5. TMS integration (M2)

### 5.1 `app/tms/client.py`

```python
class TMSError(Exception):            # .status:int|None  .code:str|None  .message:str  .retryable:bool
class TMSValidationError(TMSError)    # 4xx with error.code e.g. BAD_DATE, BAD_SLOT, BAD_PINCODE, NOT_SERVICEABLE
class TMSNotFound(TMSError)           # 404
class TMSUnavailable(TMSError)        # retries / deadline exhausted on 5xx, 429 or network errors;
                                      # .maybe_committed is False only if no attempt can have reached the TMS

class TMSClient:
    def __init__(self, api_key: str, base_url: str | None = None, *, transport: httpx.AsyncBaseTransport | None = None): ...
    async def list_ndrs(self, status: str = "open", per_page: int = 50, start_page: int = 1,
                        max_pages: int | None = None, priority: str = "low") -> AsyncIterator[dict]
    async def get_ndr(self, awb: str) -> dict | None            # GET /v1/ndr?awb=
    async def list_ndrs_page(self, status: str = "open", page: int = 1, per_page: int = 50,
                             priority: str = "low") -> dict   # one page: data, total, next_page
    async def get_shipment(self, awb: str, *, max_retries: int | None = None,
                           priority: str = "high") -> dict  # GET /v1/shipments/{awb}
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
def deadline_scope(seconds: float)               # context manager: every TMS call inside finishes in time
def remaining_budget() -> float | None           # seconds left in the innermost scope
def set_transport(transport: httpx.AsyncBaseTransport | None) -> None   # tests/eval: route all clients to a fake TMS; clears cache
async def create_tenant(name: str, base_url: str | None = None) -> dict   # POST /v1/sandbox/tenants
```

* **Rate limiting.** One async sliding-window limiter per API key: at most
  `TMS_RATE_LIMIT_PER_MIN` (default 24) requests in any 60 s, matching how the
  TMS counts its 30/min. `priority="low"` callers (the poller and the ops console's live shipment panel) wait while fewer
  than 25% of the window is free. A 429 blocks the limiter for `Retry-After`.
  A wait that would pass the call's deadline raises `TMSUnavailable(RATE_LIMITED)`
  at once instead of sleeping.
* **Retries.** 5xx, 429, timeouts and connection errors are retried with
  exponential backoff and full jitter (base 0.5s, cap 8s, `TMS_MAX_RETRIES`).
  Other 4xx errors are never retried. Every logical call has a deadline of
  `TMS_CALL_DEADLINE_SECONDS`, shortened by any enclosing `deadline_scope`.
  The engine wraps each customer turn in `TMS_TURN_BUDGET_SECONDS` (25 s), and
  optional reads get less (the write pre-check 5 s with one retry, the eval
  start's opted-out read 5 s).
* **Writes.** Every POST carries the caller's `Idempotency-Key`, and the same
  key is sent on every retry.
* **Pagination.** Follows `next_page` until it is null or `max_pages` is reached.

### 5.2 `app/writeback.py` — idempotent write-back (M4)

```python
@dataclass
class WritebackResult:
    ok: bool                       # True if the TMS now reflects the write
    status: str                    # "succeeded" | "rejected" | "failed" | "unknown"
    error_code: str | None         # TMS error.code on rejection, e.g. NOT_SERVICEABLE
    message: str | None
    response: dict | None          # TMS response body (e.g. payment_link)
    replayed: bool = False         # served from the local ledger or TMS replay, no new write
    retryable: bool (property)     # status == "unknown": retry later with the same key

ACTIONS = {"reattempt", "address", "payment_mode", "rto", "opt_out"}

def idempotency_key(tenant: str, awb: str, action: str, payload: dict) -> str
async def perform(*, conversation_id: str | None, awb: str, api_key: str, action: str,
                  payload: dict, actor: str = "bot") -> WritebackResult
async def retry_unknown(*, conversation_id, awb, api_key, action, actor="system") -> WritebackResult | None
def remember_shipment(tenant: str, awb: str, shipment: dict) -> None      # snapshot for pre-checks
def shipment_snapshot(tenant: str, awb: str, max_age: float | None = 120) -> dict | None
```

The algorithm for `perform` (all of it under one lock per tenant and AWB, so two
conversations or an ops action can never interleave their writes for a shipment):

1. **Never after a return.** For `reattempt`, `address` and `payment_mode`, a succeeded `rto` row in the ledger for this AWB means `rejected` / `ALREADY_RTO`, before any replay or TMS call.
2. **Choose the key.** Look at the ledger rows of this action that were sent to the TMS at least once (any status). If the latest one that was not rejected carries the same change: when it `succeeded`, return it with `replayed=True` and make no TMS call; otherwise (it is `unknown`, `failed` or `pending`) retry it with **its** key. For a different change, use the base key, or `{key}:r{n}` with the smallest n the TMS has never been sent: a key the TMS may hold for an older change would be replayed (slot A, then B, then A again; or an A whose outcome was never known).
3. Upsert the ledger row as `pending` and add timeline event `WRITEBACK_REQUESTED`.
4. **Pre-check (re-attempt only).** Use the shipment snapshot if it is younger than 120 s (the eval start and every successful write store one), else read the shipment with a 5 s budget and one retry, else fall back to an older snapshot. `RTO_CONFIRMED` means `ALREADY_RTO`; a shipment that already has the slot means `succeeded` (`verified_by: precheck`).
5. **Write** with the key, inside the turn budget minus a reserve for the read-back. On success, mark the row `succeeded` and add `WRITEBACK_SUCCEEDED` plus a business event (`REATTEMPT_SCHEDULED`, `ADDRESS_UPDATED`, `PAYMENT_MODE_CHANGED`, `RTO_CONFIRMED` or `OPTED_OUT`). A replayed response is checked: if its body shows another change, or the pre-check showed another state and a read-back does not show this change, the replay is stale. The key is then marked spent and the write is sent once more with a fresh key.
6. On `TMSValidationError`, mark the row `rejected` with the error code, add `WRITEBACK_REJECTED`, and return `ok=False`. The engine re-asks the customer.
7. On `TMSUnavailable` (the response may have been lost), **reconcile**: `GET /v1/shipments/{awb}` and check whether the state already reflects the payload (`next_attempt == {date, slot}`, address pincode/line1 match, `payment_mode != COD`, `status == RTO_CONFIRMED`, `opted_out == true`). If it does, mark the row `succeeded`. If the read shows it did not land and budget is left, retry the write once more with the **same key**. Otherwise mark the row **`unknown`**, add `WRITEBACK_FAILED` with `outcome: unknown`, and return `status="unknown"`. The engine tells the customer the request is being confirmed (`writeback_pending`), never that it failed, and the scheduler retries it with the same key.

The address payload is `{line1, landmark, city, pincode}`. `city` is the city the customer named, else the city of the new pincode's prefix when it differs from the NDR's (`app/agent/pincodes.py`), else the NDR's existing city. A desk agent's address action defaults to the NDR's city.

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
NDR object. The body is never trusted: when `WEBHOOK_SECRET` is set the request
must carry it, and in every case the NDR is re-read from the TMS by AWB and only
the TMS's copy (with a matching `ndr_id`) goes to `ingest_ndr` with the default
tenant key. The response is `{"ok", "started"}` (or `{"ok", "ignored"}` for an event that is not an NDR or not confirmed by the TMS, and `{"ok", "started": false, "deferred": true}` when the TMS re-read fails and the poller is left to ingest it), never a conversation id.

The poller pages through `status=open`, which shrinks as NDRs are resolved. When
the feed's `total` dropped since the last cycle, the cursor backs up by that many
items' worth of pages first, so later NDRs that shifted onto pages already read
are not skipped until wrap-around.

## 6. Agent internals (M3)

### 6.1 `app/agent/nlu.py`

```python
@dataclass
class Parsed:
    intent: str            # opt_out | abuse | off_topic | discount_request | human_request |
                           # affirm | deny | reattempt | address_update | prepaid | refuse_rto |
                           # want_delivery | already_paid | greeting | unknown
    language: str          # en | hi | hinglish | ta
    day_offset: int | None = None   # 0 today, 1 tomorrow, 2 day after (kal/parso/nalai...)
    weekday: int | None = None      # 0=Mon..6=Sun if a weekday was named
    slot: str | None = None         # morning | afternoon | evening
    line1: str | None = None
    landmark: str | None = None
    pincode: str | None = None      # exactly what the customer typed (may be 5 digits → invalid)
    confidence: float = 1.0
    source: str = "rules"           # rules | llm
    affirmed: bool = False          # a correction-looking message that also said "yes"
    city: str | None = None         # canonical city named with the address ("blr" -> "Bengaluru")
    keep_address: bool = False      # "don't change the address" / "naya address nahi chahiye"

@dataclass
class ParseContext:
    reason_code: str
    state: str                       # GREETED | COLLECTING | CONFIRMING | ...
    pending_intent: str | None
    expecting: str | None            # e.g. "slot", "date", "landmark", "pincode", "confirmation"
    language_hint: str

def parse(text: str, ctx: ParseContext) -> Parsed
```

Intent precedence: `opt_out` > `abuse` > `discount_request` > `already_paid` > `human_request` >
(in CONFIRMING: `affirm` / `deny` / a correction carrying new fields) > business
intents > `off_topic` > a bare yes/no > `greeting` > `unknown`. A "yes" that also carries new fields (for
example "Sorry, 411021 hai") is a correction, not an affirmation. A yes that
restates fields ("Yes, tomorrow evening is perfect", "Haan kal subah theek hai")
comes back as the correction intent with `affirmed=True`; the engine writes only
if every field equals what was read back, otherwise it reads back the new values.
At an RTO or prepaid read-back, repeating the request ("I'm sure. I did not
order it") is a yes; "haan bhej do" ("yes, send it") never confirms a return.

An address change asked for without an address ("change my address", "I moved", "address change krdo",
"पता बदलना है", "முகவரி மாற்ற வேண்டும்") is `address_update` with no fields, whatever the reason code; the
engine then asks for the address. "Same address" / "address sahi hai" / "address galat nahi hai" are not
changes, and news that it happened ("address update ho gaya, thanks") is not a new request. An explicit
change or a new address beats a date in the same message; "wrong address, come tomorrow" books the day.
At the address read-back such a request is not a yes: the bot asks what to change, keeping what it has.
After an address was written, it starts a fresh address (nothing is written before the new read-back's yes).
"Send it to my office address instead" is a change; "Don't change the date, change the address" is a change
(a "don't change" covers only the words it governs). Words that point at the address ("ye address pe", "is
pate par", "to this address", "deliver here", "इस पते पर", "இந்த முகவரிக்கு") and day words typed into the
street without a comma are not part of line1. `has_house_number`, `house_number_span`, `is_unit_only` and
`canonical_city` are exported for the engine. `app/agent/pincodes.city_for_pincode(pin)` maps a pincode's first three
digits to its city (560 → Bengaluru, 411 → Pune; unknown prefixes return None). When the customer names no city and a
new pincode belongs to another city than the NDR's, the engine writes that city and reads it back ("City: Bengaluru").

Dates: relative days (aaj/kal/parso, tomorrow and its typos, நாளை, Tanglish
"naalai"), weekdays (also Tanglish: thingal, sevvai, budhan, viyazhan, velli, sani, nyayiru) and absolute dates ("24th", "24 Dec", "23/12", "24 तारीख",
"டிசம்பர் 24", "Christmas") are all read; the customer's last non-negated
mention wins ("I'm busy tomorrow, come on Thursday" is Thursday). Greetings
("Good morning") never set a slot, and an hour range ("the 9am-12pm one") takes
the slot of its start hour.

### 6.2 `app/agent/llm.py`

```python
async def llm_parse(text: str, ctx: ParseContext, *, conversation_id: str | None = None) -> Parsed | None
```

Called only when the rules return `unknown`, or miss fields they were expecting,
and never while the bot is collecting an address (`pending_intent ==
"address_update"` or `expecting` in address/line1/landmark/pincode): the rules
extract those fields, and an address must not reach a third-party AI log.
The text goes through `pii.mask` first. The call uses `client.messages.create`
with `output_config.format` (a JSON schema that mirrors `Parsed`) and low
effort. Masked values are restored with `pii.unmask`. Token usage is recorded
via `db.add_llm_usage`. It returns None when the LLM is disabled or errors, and
the engine treats None as `unknown`.

### 6.3 `app/agent/pii.py`

```python
def mask(text: str, extra_names: list[str] = ()) -> tuple[str, dict[str, str]]
    # phones → <PHONE_1>, 5–6 digit runs → <PIN_1>, other digit groups/house numbers and
    # spelled-out numbers → <NUM_1>, emails → <EMAIL_1>; known names (also written in Devanagari
    # or Tamil, matched by consonant skeleton) and names after a cue ("my brother Rahul Mehta",
    # "mera naam Priya") → <NAME_1>; address text → <ADDR_1>: every comma/line segment with an
    # address word (road, nagar, apartments, near, landmark, के पास, பக்கம்...) is masked except the
    # structural words (near, landmark, pincode...), and capitalised words next to a number
    # ("Pune 411021", "B-404 Lodha Palava") are masked too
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
(Tamil script). `kw` may include `name`, `brand`, `amount` (COD amount), `date`, `slot`, `line1`,
`landmark`, `city` (read back as "City: X"), `pincode`, `link`, `ops_contact`, `options`, `proposal` (the bookable day offered instead of a Sunday), `asked` (the Sunday the customer asked for) and `summary` (what was already done, used by `already_done`, `all_set` and `after_done_hint`).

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
async def scheduler_tick(now: datetime | None = None) -> dict         # reminders + hand-offs (+ writes_retried)
async def force_no_reply(conversation_id: str) -> list[dict]         # eval /timeout: reminder now, else hand-off
async def takeover(conversation_id: str, agent: str) -> dict
async def release(conversation_id: str, agent: str) -> dict
async def agent_send(conversation_id: str, agent: str, text: str) -> dict
    # needs mode == "human" (ValueError → 409), no opt-out (ConversationOptedOut → 409),
    # no promise (PromiseBlocked → 422)
async def ops_action(conversation_id: str, agent: str, action: str, payload: dict) -> WritebackResult
    # an opted-out conversation stays opted_out after an ops write
def guard_outbound(text: str) -> str      # raises PromiseBlocked (a ValueError) if the text makes a promise
def is_suppressed(conv: dict) -> bool     # the customer opted out (this or any shipment of the tenant)
def conversation_lock(conversation_id: str) -> asyncio.Lock   # shared with the voice callback
```

Messages for one conversation are serialised by an `asyncio.Lock` per
conversation id (the chat, the scheduler, ops actions and the voice callback
all take it). In `mode == "human"`, customer messages are stored but the bot
stays silent, except that an opt-out is still honoured. A conversation closed as
`superseded` (a newer eval conversation owns the shipment) never reopens or
writes. `scheduler_tick` also retries unconfirmed writes: opt-outs until the TMS
has them, and confirmed outcomes left `unknown` (at most 5 times, then ops).
A background retry only re-sends what the customer said yes to: a new read-back
clears the pending write.

## 7. HTTP API

### 7.1 Evaluation hooks (enabled only when `EVAL_HOOKS_ENABLED=true`)

| Method & path | Body | Response |
|---|---|---|
| `POST /api/eval/conversations` | `{"awb", "tms_api_key"}` | `{"conversation_id", "messages": [{"text"}]}` |
| `POST /api/eval/conversations/{id}/messages` | `{"text"}` | `{"messages": [{"text"}]}`, returned only after any TMS write-back completes |
| `POST /api/eval/conversations/{id}/timeout` | – | `{"messages": [{"text"}], "status", "outcome"}`: forces the no-reply path (reminder, then hand-off). Used by our own harness. |

`POST /api/eval/conversations` registers the key as a tenant, reads the NDR
with `GET /v1/ndr?awb=` and the shipment with `GET /v1/shipments/{awb}` (5 s budget), and starts the conversation.
If the TMS says the shipment is opted out, the opt-out is recorded locally and it returns `messages: []`. An earlier
STOP the TMS never confirmed is re-sent first. Errors: 404 `NDR_NOT_FOUND`, 503 `TMS_UNAVAILABLE`, a 401/403 from the
TMS passed through.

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
| `GET /healthz` | `{"ok": true}`, open without the ops token; Render's health check |
| `GET /api/ops/conversations?status&mode&brand&reason_code&language&outcome&q&limit&offset` | live list |
| `GET /api/ops/conversations/{id}?include_tms=` | conversation (with `suppressed` and `optout`: `{"awb", "at", "here"}`, which says whether the STOP came on this shipment or another), messages, NDR (phone masked), this tenant's timeline and write-backs, live TMS shipment. The lookup is cached 15 s and sent at low priority so the bot's write-backs go first; `include_tms=false` skips it |
| `GET /api/ops/timeline/{awb}?tenant=` | per-shipment timeline and ledger for one tenant, with the TMS's own timeline (`tms_timeline`) |
| `POST /api/ops/conversations/{id}/takeover` `{"agent"}` | human takeover (the bot goes silent); 409 if the customer opted out |
| `POST /api/ops/conversations/{id}/release` `{"agent"}` | hand back to the bot |
| `POST /api/ops/conversations/{id}/messages` `{"agent","text"}` | agent sends a message: 409 unless taken over or if the customer opted out, 422 if it promises a refund/discount/compensation |
| `POST /api/ops/conversations/{id}/actions` `{"agent","action","payload"}` | agent-triggered write-back |
| `GET /api/ops/conversations/{id}/pincodes/{pincode}` | `{"pincode", "valid", "serviceable"}` from the TMS, so the address dialog catches an unserviceable pincode before the write |
| `POST /api/ops/conversations/{id}/call` `{"agent"}` | place the outbound voice call now: `{"placed": true, "sid"}` (timeline `HUMAN_ACTION` voice_call); 409 if opted out; 503 with the missing setting when voice is disabled, not configured or `PUBLIC_BASE_URL` is not a public https URL; otherwise `{"placed": false, "reason", "message"}`. A Twilio rejection also carries `twilio_code` / `twilio_message` and a fix hint for common errors (e.g. 21219 unverified number), with phone numbers masked |
| `GET /api/ops/config` | `{"voice_enabled", "eval_hooks_enabled", "llm_enabled"}` (no secrets). `voice_enabled` is true only when voice is fully configured: `VOICE_ENABLED`, Twilio credentials and numbers, and a public https `PUBLIC_BASE_URL`. The console shows **Call customer** only then |
| `GET /api/ops/metrics?brand&reason_code&language&channel&since&until` | KPIs (see §8) |
| `GET /api/ops/brands` | brand configs |
| `POST /api/ops/simulate` `{"reason_code","language" (en/hi/ta),"customer_name"}` | creates a sandbox NDR, gives it its own fake demo phone (so a STOP in one demo chat does not silence the next) and starts a chat: `{"conversation_id", "awb", "chat_url"}` |
| `POST /api/ops/poll` | trigger one poll cycle |
| `GET /api/ops/stream` | SSE "something changed" ticks for live refresh |

Voice callback (bonus, `app/api/voice.py`, mounted always, 404 unless `VOICE_ENABLED`):

| Method & path | Purpose |
|---|---|
| `POST /api/voice/menu/{id}` | Twilio fetches the call's menu TwiML here when the call connects (the call names this URL). Same authentication as the gather callback. The menu offers the next valid day in the customer's language. Twilio hangs up silently if the customer opted out or the conversation was superseded since the call was placed, says "already done" for a resolved conversation, and hands to ops when no day can be booked. |
| `POST /api/voice/gather/{id}?attempt=n` | Twilio posts the caller's key press (`Digits`) or speech (`SpeechResult`). A signed callback's `X-Twilio-Signature` (HMAC with `TWILIO_AUTH_TOKEN`) must match the URL Twilio called. The check tries `PUBLIC_BASE_URL` and the request's own host origin, each with and without the default port (`:443`), plus path and query. Anything else gets 403, and every callback gets 403 when no auth token is set. An unsigned callback (Twilio trial accounts do not sign) must name a `CallSid` this server placed for this conversation within `CALL_SID_VALID_SECONDS` (15 minutes), and its `AccountSid` must equal `TWILIO_ACCOUNT_SID`. A rejected callback is logged with field names only. Under the conversation lock: 1/2 book the day announced on the call (or the next valid day if that one can no longer be booked) morning/evening, 9 confirms RTO, 3 hands to ops; anything else replays the menu once, then ops. Nothing is written for a suppressed customer, a superseded or a resolved conversation, and in human mode the choice is recorded and handed to the agent without a write. Writes go through `writeback.perform`. |

`app.voice.place_call(conversation)` rings `VOICE_DEMO_TO_NUMBER` (sandbox phones
are fake) through Twilio's Calls API. The request carries only `To`, `From` and `Url`, because Twilio trial
accounts reject anything else (`Twiml`, `Method`, `StatusCallback`). `Url` is `{PUBLIC_BASE_URL}/api/voice/menu/{id}`,
so Twilio fetches the menu in the customer's language when the call connects. `PUBLIC_BASE_URL` must therefore be a
public https origin (otherwise `no_public_url`). A Twilio rejection is returned, not raised, as
`twilio_http_<status>` with Twilio's error code and message (phone numbers masked). A placed call records
`VOICE_CALL_PLACED` (`call_sid`, `language`, `menu_date`). It is called by the
scheduler when a silent conversation is handed to ops (`VOICE_ENABLED`) and by
the console's **Call customer** button.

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
| ops queue | status = needs_ops, or mode = human while still open (active / needs_ops) |
| est. RTO cost avoided | rescued × ₹175 (midpoint of the ₹150–200 two-way RTO freight) |

Conversations closed as `superseded` (an evaluation restart replaced them) are
left out of every metric: they are the same shipment counted again.

## 9. Timeline (M4)

Every event for a shipment goes into `timeline_events` (by AWB and conversation
id), and the console shows them in order: `NDR_INGESTED`,
`CONVERSATION_STARTED`, `MESSAGE_SENT`, `MESSAGE_RECEIVED`, `INTENT_DETECTED`,
`CONFIRMATION_REQUESTED`, `PINCODE_CHECKED`, `WRITEBACK_REQUESTED`,
`WRITEBACK_SUCCEEDED` / `WRITEBACK_REJECTED` / `WRITEBACK_FAILED`,
`REATTEMPT_SCHEDULED`, `ADDRESS_UPDATED`, `PAYMENT_MODE_CHANGED`,
`RTO_CONFIRMED`, `OPTED_OUT`, `REMINDER_SENT`, `HANDED_TO_OPS`,
`HUMAN_TAKEOVER`, `HUMAN_RELEASED`, `CONVERSATION_CLOSED`, `VOICE_CALL_PLACED`,
`AGENT_MESSAGE_BLOCKED`, `HUMAN_ACTION`, `OUTBOUND_BLOCKED`, `CONVERSATION_REOPENED`,
`SKIPPED_OPTED_OUT` (started for a suppressed customer, nothing sent), `REATTEMPT_NOTED` (a day given with an address
change, kept until the address is written), `REATTEMPT_RESUMED` (that day read back after the address write),
`WRAP_UP_SENT` (the one wrap-up line after a resolution) and `REPLY_SKIPPED` (a message after the wrap-up that
got no reply).
Every event carries the tenant, and the console shows only the conversation's
tenant: every TMS key gets the same AWBs, so another grader's booking must never
appear in this one's view. The TMS's own timeline is fetched live into the
console next to ours.

## 10. Scaling and what is deliberately left out

* **Channel.** The pilot uses a WhatsApp-style web chat. A real WhatsApp
  Business API or Telegram adapter only has to implement "send text to
  conversation" and "receive text → `handle_customer_message`".
* **Storage.** Move SQLite to Postgres when more than one replica is needed.
  The per-conversation locks would then become advisory locks.
* **Queue.** Write-backs run inline (the eval contract requires that), within
  the turn budget. Unconfirmed ones (`unknown`) and opt-outs the TMS has not
  confirmed are retried by the scheduler tick with the same key; at scale this
  becomes a proper retry queue over the same ledger rows.

## 11. Data model

One SQLite file (`DATABASE_PATH`) in WAL mode, created on startup by
`app/db.py` (`CREATE TABLE IF NOT EXISTS`). The TMS stays the system of record
for shipments. This database is the agent's memory (conversation state), a
cache of NDRs and the audit trail. Every NDR, conversation, timeline event,
write-back and opt-out carries `tenant` (`sha256(api_key)[:12]`), because each
TMS key is a separate client environment, and the sandbox gives every key the
same AWBs and phone numbers. Messages are scoped by their conversation.

```
tenants ──< ndrs ──< conversations ──< messages
                          │  └──────< timeline_events >── (also keyed by awb)
                          └──────────< writebacks       (one row per idempotency key)
optouts  (tenant, phone_hash)        kv  (poller cursor, webhook registration, shipment snapshots)
```

| Table | Key | Main columns | Written by | Read by |
|---|---|---|---|---|
| `tenants` | `tenant` | `api_key`, `name` | eval hook, poller, simulate | write-back (key for the tenant), console |
| `ndrs` | `ndr_id` | `awb`, `tenant`, `brand`, `reason_code`, `payment_mode`, `cod_amount`, `customer_name`, `phone`, `preferred_language`, `address_json`, `source` | ingest (poll / webhook / eval / sandbox / manual) | engine (opening message, read-backs), console |
| `conversations` | `id` | `ndr_id`, `awb`, `tenant`, `channel` (web/eval; `voice` is reserved: a call stays on its web conversation), `language`, `state`, `slots_json` (collected slot/address, pending re-attempt), `status`, `mode` (bot/human), `assigned_to`, `outcome`, `outcome_json`, `reminder_count`, timestamps, LLM token and cost counters, `outbound_messages` | engine, ops actions, voice callbacks | engine, console, metrics |
| `messages` | `id` | `conversation_id`, `sender` (customer/bot/agent/system), `text`, `meta_json` | engine, desk agents, voice callbacks | chat UI, console |
| `timeline_events` | `id` | `awb`, `tenant`, `conversation_id`, `type` (see §9), `detail_json`, `actor` | engine, write-back, voice, ops | console timeline (M4), metrics, voice (menu day, CallSid check, call limit) |
| `writebacks` | `idempotency_key` | `awb`, `tenant`, `action`, `payload_json`, `status` (pending/succeeded/rejected/failed/unknown), `attempts`, `last_error`, `response_json` | `writeback.perform` | key choice for retries, scheduler retries, console, metrics |
| `optouts` | (`tenant`, `phone_hash`) | `awb` (where the STOP was sent), `created_at` | STOP handling | every outbound path (chat, reminders, desk, voice) |
| `kv` | `k` | `v` | poller, webhook registration, write-back (`shipment:{tenant}:{awb}` snapshots) | poller, write-back pre-checks |

Notes:

- **Phone numbers in `optouts` are hashed.** The raw NDR phone sits only in
  `ndrs`, a shipment snapshot in `kv` can hold the current address, and logs
  are redacted.
- **`tenants.api_key`** is kept so that background work (scheduler retries,
  console writes) can act for the right tenant. It's never logged; only the
  hash is used in keys and views.
- **On the free Render plan** the file isn't persistent (no disk). A reset
  loses conversation history and console metrics, never correctness:
  idempotency keys are derived from the outcome, and shipment state is read
  back from the TMS.

## 12. Trade-offs

| Decision | What we gain | What it costs |
|---|---|---|
| Rules decide, the LLM only parses; replies are templates | No invented promises; predictable, testable replies; ≈₹0.54 per rescue | Replies are less flexible; every new phrasing or language needs template and lexicon work |
| Rules first, Claude only as fallback | Near-zero LLM cost and latency; works with no API key | Rules need a held-out red-team to avoid overfitting to the samples; the long tail depends on the fallback |
| Confirm before every write | No wrong bookings, so no courier penalties | One extra turn per outcome; some customers drop before saying "yes" |
| Outcome-derived idempotency keys, ledger, read-back | 0 double bookings under lost responses and 500s | More code paths (stale-replay detection, `:r{n}` keys); extra TMS reads on unknown outcomes |
| A slot change after booking is confirmed and written again | The customer's latest choice always wins | The TMS timeline shows two `REATTEMPT_SCHEDULED` events for one shipment |
| 25-second turn budget, then "being confirmed" + background retry | Graders and customers get a timely, truthful reply | A few writes settle after the reply; the scheduler must keep retrying them |
| Rate limiter at 24/min with a 25% reserve for customer writes | Customers never wait behind polling or console browsing | Polling a full 2,000-NDR backlog takes longer |
| Poll as the source of truth; webhook as fast path | No missed NDRs when the webhook drops events | Up to one poll interval of extra latency when the webhook misses |
| SQLite in a single container | Zero infrastructure; one file; easy to inspect | One replica only; the free plan resets it; Postgres needed to scale out |
| PII masked, and no LLM on address turns | No phone numbers or addresses in third-party AI logs | Address parsing must be fully rule-based |
| Per-tenant opt-outs | One grader's STOP never silences another tenant's customer | A real customer must opt out once per client environment |
| Optional `OPS_TOKEN` (shared secret) | A public URL doesn't expose the console, and grader hooks stay open | No per-agent accounts or roles; production would use SSO |
| Voice: demo number only, `VOICE_MAX_CALLS_PER_HOUR` | Safe public demo: no calls to fake NDR numbers, no runaway Twilio spend | Reviewers can't receive the call themselves on a trial account |
| Unsigned Twilio trial callbacks accepted by CallSid | Voice works on a free trial account | Weaker than a signature; limited to calls this server placed for that conversation within 15 minutes |
