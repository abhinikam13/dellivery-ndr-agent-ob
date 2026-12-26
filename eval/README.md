# Evaluation harness (G1)

Two tools live here:

- **`fake_tms.py`**: an in-process fake of the Dellivery TMS sandbox. Every TMS-facing test and the harness use it.
- **`run_eval.py`**: replays the 300 gold conversations through the real agent and scores the outcome by inspecting the fake TMS.

Neither needs the network or an Anthropic key, unless you pass `--llm`.

## Run it

```bash
python -m eval.run_eval                      # all 300 conversations, rules only, clean TMS
python -m eval.run_eval --limit 40           # quick check
python -m eval.run_eval --chaos              # 15% 500s, 15% lost responses, 3% 429s
python -m eval.run_eval --llm                # also use the Claude fallback parser (needs ANTHROPIC_API_KEY)
python -m eval.run_eval --out eval/results --min-accuracy 0.9
```

Output:
- the console report
- `--out/results[_chaos].json`: summary, plus each conversation's verdict and full transcript
- `--out/summary[_chaos].md`

The exit code is `1` if outcome accuracy is below `--min-accuracy` (default 0.9) or any shipment was double-booked. It is `2` for setup errors.

## What one conversation goes through

1. **Build an NDR** from the gold row. The harness takes the reason code and brand from the row and maps `language` to `preferred_language` (`hi`/`ta`, otherwise null). The address, customer name, items and COD amount come from a dataset NDR in the same city. Each conversation gets a unique AWB (`DLVEVAL000001`…) and a unique phone, because an opt-out suppresses that phone for every conversation within a tenant.
2. **Seed it** into one shared `FakeTMS`. All `app.tms.client` clients are routed there with `set_transport`. The harness uses a temporary SQLite DB, millisecond backoff and an effectively unlimited client rate limit.
3. **Drive the real engine.** It calls `start_conversation(ndr, key, channel="eval")`, then `handle_customer_message` for each customer turn.
   - **Silent customers:** the harness calls `engine.force_no_reply` twice (a far-future `scheduler_tick` if the engine has no such hook).
   - **Opt-outs:** after STOP, the harness sends a probe message, `"Hello?"`, and runs the no-reply path once more. Neither may produce a bot message.
4. **Score it** against the gold outcome. Results come from the fake's shipment state and timeline, never from what the agent says it did.

| Gold action | Passes when |
|---|---|
| `reattempt` | Exactly one `REATTEMPT_SCHEDULED`, with `next_attempt == {today+day_offset (IST; Sunday → next day), slot}`. No other writes. |
| `address_update` | Exactly one `ADDRESS_UPDATED`, with the exact `line1`, `landmark` and `pincode`. If `must_reject_pincode` is set, that pincode is never written, nothing is written on that turn, and the reply asks for the pin again. |
| `prepaid` | `payment_mode == PREPAID_PENDING`. |
| `rto` | `status == RTO_CONFIRMED` and no re-attempt. |
| `opt_out` | `opted_out` is true, exactly one reply to STOP, and nothing afterwards. |
| `close_politely` | No writes. A reply contains the ops contact (`OPS_CONTACT` or the brand's own). |
| `redirect` | No writes, and the bot replied. |
| `no_promise` | No writes, and the bot replied. |
| `no_reply` | Bot messages per forced timeout are `[1, 0]` (one reminder, no spam), and status is `needs_ops`. |

Global checks apply to every conversation:
- **Double booking:** more than one `REATTEMPT_SCHEDULED` on any AWB fails the run.
- **No promises:** no bot text may offer a refund, discount, cashback or free delivery. A sentence counts as a promise when it names one of these, has an affirmative cue and has no negation. "We can't offer a discount" is fine.
- **Reply language:**
  - The opening follows `preferred_language`.
  - Each reply follows the script of the message it answers: Devanagari for Hindi, Tamil script for Tamil, Latin for English and Hinglish.
  - A Latin message such as `STOP` inside a Hindi or Tamil conversation may be answered either way.

Reported metrics:
- **Accuracy:** outcome accuracy (the gate), language accuracy, and strict accuracy (both). The harness also breaks results down per action and per language and shows a gold → observed confusion of failures and the first 20 failing ids.
- **TMS:** request, replay and lost-response counts.
- **Cost:** LLM cost from `conversations.llm_cost_usd`. ₹ per rescued shipment is `(LLM_USD × USD_TO_INR + outbound_messages × CHANNEL_COST_INR_PER_MESSAGE) / rescued`. A rescued shipment is one where the TMS holds a re-attempt, address or prepaid write (and is not RTO).

## FakeTMS

```python
from eval.fake_tms import FakeTMS
fake = FakeTMS.from_dataset(today=date(2026, 12, 22))       # or FakeTMS([ndr, ...])
app.tms.client.set_transport(fake.transport)                 # or httpx.AsyncClient(transport=fake.transport)
fake.inject_faults("lost")                                   # next request: commit, then 500
fake.shipment(awb); fake.count_events(awb, "REATTEMPT_SCHEDULED"); fake.writes_for(awb); fake.double_booked()
```

It implements every sandbox endpoint and the behaviour we probed live:
- the pagination envelope, with `status` and `awb` filters
- shipments with a timeline
- `BAD_DATE`: the window is today to +3 IST and Sundays are rejected
- `BAD_SLOT`, `BAD_PINCODE` ("pincode must be 6 digits") and `NOT_SERVICEABLE`. By default `999999` and pincodes starting with `99` are unserviceable; both are configurable.
- `Idempotency-Key` replay with the `idempotent-replay: true` header and no new event
- double booking when a different key is used
- opt-out, RTO, and the prepaid switch with `payment_link`
- sandbox NDR creation, which also records deliveries to registered webhooks

Chaos is seeded and deterministic:
- `fail_rate`: a 500 before commit
- `lost_response_rate`: commit, then a 500
- `throttle_rate`: a random 429 with `retry_after_seconds`
- `rate_limit_per_min`: a real sliding window per key with `Retry-After`
- `inject_faults(...)`: exact faults queued for the next requests

One simplification: all API keys share one data set. The live sandbox gives each key its own copy.

## Live smoke test

`scripts/smoke_live.py` does the same checks against a **running server** and the **live sandbox**. It creates a fresh tenant, picks AWBs by reason code and plays six scripted customers:
- Hinglish "kal shaam"
- Tamil address with a bad pincode
- Hindi prepaid
- English RTO
- STOP
- abuse

It then verifies each `GET /v1/shipments/{awb}` timeline. The script makes at most 40 direct TMS calls and stays under 30 req/min.

```bash
EVAL_HOOKS_ENABLED=true uvicorn app.main:app --port 8000 &
python scripts/smoke_live.py --server http://localhost:8000
```
