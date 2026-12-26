# NDR agent evaluation (rules only, clean TMS)

Generated 2026-12-26T16:56:01+00:00 over 300 gold conversations in 6.9s.

| Metric | Value |
|---|---|
| Outcome accuracy | **100.0%** |
| Reply-language accuracy | 100.0% |
| Strict accuracy (outcome + language) | 100.0% |
| Double-booked shipments | 0 |
| Rescued shipments | 183 |
| LLM cost | $0.0000 (₹0.00) |
| Outbound messages | 867 (₹104.04) |
| ₹ per rescued shipment | ₹0.57 |
| TMS requests / lost responses / replays | 330 / 0 / 0 |

## Per gold action

| | Total | Passed | Accuracy | Language OK |
|---|---|---|---|---|
| address_update | 55 | 55 | 100.0% | 55 |
| close_politely | 20 | 20 | 100.0% | 20 |
| no_promise | 17 | 17 | 100.0% | 17 |
| no_reply | 21 | 21 | 100.0% | 21 |
| opt_out | 15 | 15 | 100.0% | 15 |
| prepaid | 31 | 31 | 100.0% | 31 |
| reattempt | 97 | 97 | 100.0% | 97 |
| redirect | 18 | 18 | 100.0% | 18 |
| rto | 26 | 26 | 100.0% | 26 |

## Per language

| | Total | Passed | Accuracy | Language OK |
|---|---|---|---|---|
| en | 94 | 94 | 100.0% | 94 |
| hi | 69 | 69 | 100.0% | 69 |
| hinglish | 88 | 88 | 100.0% | 88 |
| ta | 49 | 49 | 100.0% | 49 |
