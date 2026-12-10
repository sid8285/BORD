<!-- bord.final_report --run results/replay_20261210T024838Z_cp6_defaults --latency results/latency_20261210T044736Z -->
# BORD final report

Verifier run: `replay_20261210T024838Z_cp6_defaults`.

## Adversarial benchmark

| Attack | Released |
|---|---|
| ai_edited | 8/15 = 53% [30%, 75%] |
| recaptured | 0/10 = 0% [0%, 28%] |
| resubmitted | 0/10 = 0% [0%, 28%] |
| reused | 0/38 = 0% [0%, 9%] |
| staged_partial | 6/20 = 30% [15%, 52%] |
| web_sourced | 0/50 = 0% [0%, 7%] |
| wrong_scene | 0/50 = 0% [0%, 7%] |
| honest completed pairs (want high) | 39/43 = 91% [78%, 96%] |

## Cost per submission

- All 243 rows: $0.0123 (0 made a second call).
- Honest completed rows (43): $0.0122, within the $0.02 limit.

## Latency on the phone

| Stage | p50 ms | p95 ms | Budget ms | Over budget |
|---|---|---|---|---|
| checks_ms | 367 | 380 | 1000 | 0/21 |
| upload_ms | 318 | 480 | 1000 | 0/21 |
| verdict_ms | 5305 | 6663 | 10000 | 0/21 |
| upload_photo_max_ms | 113 | 247 | 1000 | 0/21 |

The phone reports above were recorded with the app reporting: 1024px, second call off (reports since 2026-12-10).
