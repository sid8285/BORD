# Checkpoint 6 results

Every number here is recomputed by `python -m bord.verify_outputs` from the committed file it names.
Settings: what the app ran is recorded by the app itself (`GET /api/health`, and a `server` block in
every phone latency report): Claude Opus 5.5, 1024 px on every call, second call off, task scene cut
0.35, single-scene too-similar flag above 0.95.

## Assumption 6 on tasks collected after the cuts were fixed

The cuts were fixed on 2026-12-01 (commit 49f85c3); these tasks were collected on 2026-12-10.

| Type | Not released | Source |
|---|---|---|
| Multi-view, replayed | 0/10 = 0% [0%, 28%] | `results/tasks_20261210T045112Z_claude-opus-5-5` |
| Multi-view, as seen on the phone | 1/10 (mvr06, held by the model's verdict) | `data/replayed_cp6/tasks.jsonl` (`app.reported_on_phone`) |
| Time-spread, live app decisions | 2/11 = 18% [5%, 48%] | `results/a6_live_20261210T044734Z` |
| CP5 baseline, live app decisions (1568 px, cut 0.45) | 6/15 and 6/15 | `results/a6_live_20261210T025142Z` |

The 10 multi-view tasks were captured in the app with these settings, but the server ran without
`BORD_COLLECT_DIR`, so their live decisions were not saved (`data/replayed_cp6/README.md`). They were
rebuilt from the upload folder and replayed through the same pipeline; the replay released all 10,
the phone had held 1. The 2 time-spread tasks not released were both stopped by the check-in scene
check (0.30, chosen in-sample at CP5), not by the new 0.35 before/after cut; one was a request for
more evidence that was redone and released, and both attempts are counted. Ten or eleven tasks per
type meets the CP5 commitment, not the register's 20 per type, so neither status is significant.

## Phone latency with the shipped settings

`results/latency_20261210T044736Z` (21 submissions since 2026-12-10, all `1024px, second call off`):
submit to decision p50 5.31 s, p95 6.66 s (budget 10 s, 0 over); upload per task p95 0.48 s and
slowest single photo p95 0.25 s (budget 1 s per photo, was 4.0 s per task at CP5); in-browser
checks p95 0.38 s.

## Benchmark, cost, second call, detectors

See [final_report.md](final_report.md) (benchmark as shipped, cost, latency),
[changed_assumption_a2.md](changed_assumption_a2.md) (cost and the second call) and the register
([assumptions.md](assumptions.md)) for the detectors and the too-similar flag.

## Photos

`results/photo_check_20261210T044736Z`: 399 committed photos, none with GPS; the 84 new app frames
carry no camera make, model or capture time.

## Android Chrome (Assumption 3)

`data/device_tests.jsonl`, last line (2026-12-10): the `/?device-test` page in Chrome on a Samsung
phone captured a 768x1024 JPEG with 0 EXIF tags and no camera make, model, capture time or C2PA
marker, in 57 ms. Android Chrome frames carry no EXIF at all; iPhone frames carry 1 tag, so
Assumption 3 stays Weakened.
