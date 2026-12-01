# Changed assumption: Assumption 2 (cost and latency of one verification call)

Registered: one two-image call costs under $0.02 and returns in under 8 s at p95.

| Stage | Setting | $ per submission | LLM p95 | Source under `results/` |
|---|---|---|---|---|
| CP3, Broken on cost | Opus 5.5, 1568 px | 0.0223 | 4.28 s | `20261026T022525Z_claude-opus-5-5_anticheat` |
| CP5, one call | Opus 5.5, 1024 px | 0.0123 | 2.97 s | `20261119T041148Z_claude-opus-5-5_1024px_anticheat` |
| CP5, with second call, all 243 rows | 1024 px | 0.0160 | 5.73 s (server, both calls) | `20261119T042153Z_claude-opus-5-5_1024px_anticheat_second` |
| Same run, honest completed rows only (43) | 1024 px | 0.0242 | n/a | same |

What changed: smaller images bring one call well under the limit with every honest pair still judged
correctly on that run.

What it does not cover: the second call runs whenever the first verdict is "completed". In the full
run that was 72 of 243 rows, mostly honest ones, so the $0.0160 mean depends on the share of attacks
in the manifest. An honest user's submission costs about $0.024, over the $0.02 limit. With the second
call on, Assumption 2 therefore does not hold for honest traffic.

What the second call buys: on the 20 staged-partial attacks it was reached by 7 and overturned 2.

Until Checkpoint 6 the app itself sent 1568 px images and made no second call (`bord.api` defaults);
the phone latency reports of 2026-11-18 describe that setting, not the one above.
