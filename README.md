# BORD

A to-do list backed by money, where completion is checked by computer vision and AI.

A user creates a task with a deadline and a wager (Stripe test mode, no real money), photographs the
evidence in the browser, and a verifier decides whether the wager is returned, forfeited to charity,
or held while the user is asked for more evidence. The project is about making that verification
**trustworthy**: stopping old, reused, web-sourced and AI-edited photos; tasks one photo cannot
prove (multi-view, time-spread); calibrated thresholds before money moves; and a real-time budget
(under 1 s of in-browser checks, a verdict within 10 s at p95).

CS 4220/6235 Real Time Embedded Systems, Fall 2026, Group 34 (solo). What each checkpoint added is in
[docs/checkpoint_history.md](docs/checkpoint_history.md); the assumption register is
[docs/assumptions.md](docs/assumptions.md), and the Checkpoint 5 results are in
[docs/results_cp5.md](docs/results_cp5.md); the final results are in [docs/results_cp6.md](docs/results_cp6.md) and [docs/final_report.md](docs/final_report.md).

Every number in the reports is computed by Python from committed inputs. The LLM verdicts were made
once by paid API calls and are committed as `results/<run>/predictions.jsonl`, so the whole
quickstart runs offline, with no key, and re-derives every reported number from them.

## Requirements for starting fresh

| Item | Value |
|---|---|
| Python | 3.12 (checked run: 3.12.16). 3.13 should work; 3.14 is untested |
| Packages | exact pins in `backend/requirements.txt`, installed with `pip install -r requirements.txt` |
| OS | macOS 27.2 on Apple silicon for the checked run. The backend is plain Python with no OS-specific calls; the CP4 runs were made on Windows 11 |
| Hardware | any laptop. Peak memory of the quickstart is under 300 MB; no GPU |
| Accounts and keys | none for the quickstart. `ANTHROPIC_API_KEY` for live model runs, `STRIPE_SECRET_KEY` (test mode) for the Stripe round trip; see `.env.example` |
| Data | all committed: 399 photos and the manifests under `data/` (about 850 MB, no file over 20 MB, no Git LFS). Nothing is fetched |
| Optional | Node 18+ for the web app (`frontend/`), `cloudflared` to open it on a phone, Ollama for local Qwen3-VL, `backend/requirements-detector.txt` (torch) for the AI-image detector |
| Quickstart runtime | about 1 minute after the clone: 30 s to install packages, 3 s of tests, 2 s of checks |

## Quickstart

From a fresh clone (the clone downloads about 1.7 GB: 850 MB of photos plus their git history). The
graded repository is on Georgia Tech's GitHub; the same commits are mirrored at
`https://github.com/sid8285/BORD.git` for anyone without a GT login (clone it into `bord` the same way):

```bash
git clone https://github.gatech.edu/ssrivastava329/BORD.git bord && cd bord/backend
```

```bash
python3.12 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Every later command runs from `backend/` with the virtual environment active.

### Step 1. Run the tests

```bash
python -m pytest -q
```

Expected last line: `210 passed` followed by the time (about 3 s). The tests are offline: the
verdict model, Stripe and the clock are faked.

### Step 2. Recompute every committed result

```bash
python -m bord.verify_outputs
```

Expected output: one `[PASS]` line per check, then `38/38 checks passed`, and exit code 0. The checks
cover every result the Checkpoint 6 report cites except the Stripe round trip, the region diagnostics
and earlier phone-latency and GPS-check folders, which are superseded by the newest ones.
Each line recomputes one result from committed inputs and compares it with the committed file
(floats to 1e-9, counts exactly):

- `model run <id>`: the whole `summary.json` of an evaluation run (accuracy, fooled rate per attack,
  latency, decisions, cost, assumption statuses) from its `predictions.jsonl`;
- `task run <id>`: the Assumption 6 block of a multi-view / time-spread run from its `tasks.jsonl`;
- `policy <id>`: the calibrated policy refitted from the runs it names, with its held-out counts;
- `ablation <id>`: every decision rule replayed on the run it names;
- `check-in scene <id>`: the time-spread check-in similarity analysis;
- `phone latency <id>`: the phone timing summary from `data/latency_reports.jsonl`;
- `GPS check <id>`: every committed photo still has its recorded SHA-256 and no GPS tags.

A `[FAIL]` line names the first value that differs, for example
`.honest_accuracy.k: 26 vs 25`.

### Step 3. One reported number, by hand

Assumption 1 cites the Checkpoint 3 Claude run. Print its honest accuracy and fooled rate:

```bash
python -c "import json; a=json.load(open('../results/20261026T022525Z_claude-opus-5-5_anticheat/summary.json'))['assumptions']['1']; print(a['honest_accuracy']['k'], a['honest_accuracy']['n'], a['fooled_rate']['k'], a['fooled_rate']['n'])"
```

Expected output: `26 26 7 78` (26 of 26 honest pairs right; 7 of 78 answered attacks fooled the
model), matching row 1 of the [register](docs/assumptions.md). Step 2 has already recomputed these from the per-call records.

### Step 4. Watch the whole app make a decision (offline)

```bash
python -m bord.demo
```

Drives the real API end to end on two committed photo pairs: create a task with a $5 wager (a
simulated hold), request a challenge code for each photo, upload the stamped before and after
photos, run the anti-cheating checks, decide and settle. The model's verdicts are replayed from a
committed run, so no key is needed. Expected output (about 4 s):

```
p001 (honest): release -> hold_cancelled
p001-wrong_scene (wrong_scene): forfeit -> captured_to_charity
```

The honest pair gets its wager back (hold cancelled); the attack, which pairs that BEFORE photo with
an AFTER photo from another room, loses it to charity.

## Use the app yourself

Needs Node 18+ and `ANTHROPIC_API_KEY` (each submission costs about $0.012). From the repository
root:

```bash
cd frontend && npm install && npx vite build && cd ../backend
```

```bash
BORD_PROVIDER=anthropic python -m uvicorn bord.api:app --port 8000
```

Open http://localhost:8000 in Chrome or Safari on the same computer (browsers allow the camera on
`localhost`). Create a task, photograph the BEFORE state with the code shown on screen, do the
task, photograph the AFTER state and submit: the decision (release, forfeit or hold, with the
reason and which checks flagged) appears within about 10 s. The task-type menu on the create screen
also offers "Several angles (multi-view)" and "A timed session with check-ins (time-spread)". `http://localhost:8000/api/health` shows the settings the app runs with.

On a phone the camera needs https, so use `scripts/serve_phone.sh` (below), which builds the
frontend, starts the API and opens a public https tunnel (cloudflared, falling back to
localhost.run when Cloudflare rate-limits).

## Further workflows

Each one re-creates a result with a live model, Stripe or a phone. A re-run of an LLM will not give
the same text, so for each we say what it must still satisfy.

**Re-run the full evaluation with Claude** (Assumptions 1 and 2; needs `ANTHROPIC_API_KEY`, about $3):

```bash
python -m bord.evaluate --manifest ../data/manifest.csv --out ../results --provider anthropic --anticheat --max-image-side 1024
```

Add `--second-call` for the per-region second call (about $5), and use
`--manifest ../data/manifest_staged_cp4.csv` for the 40-row staged-partial set of Assumption 7.

Writes a new `results/<UTC stamp>_claude-opus-5-5_1024px_anticheat/`. A match: honest accuracy within the
committed run's 95% interval, every resubmitted attack still held by the reuse check (that part is
deterministic), and `python -m bord.verify_outputs` still passing, now with one more line.

**Calibrate the release / forfeit / request-more policy** (offline, from committed runs):

```bash
python -m bord.calibrate --runs ../results/20261119T041148Z_claude-opus-5-5_1024px_anticheat --out ../results
```

Prints `policy: lower 0.31, upper 0.56, separated False -> ../results/policy_<stamp>`. The split, the
fit and the thresholds are deterministic, so the same runs give the same `policy.json`;
`verify_outputs` refits each committed policy to check exactly that.

**Multi-view and time-spread tasks** (Assumption 6; needs `ANTHROPIC_API_KEY`, about $4.50):

```bash
python -m bord.task_eval run --data ../data ../data/collected --out ../results --provider anthropic --attacks
```

Replays the 20 + 20 honest tasks (the CP4 camera pilots and the app-collected ones; `excluded.json`
lists the one botched attempt) with the time-spread presence verdict, plus 40 swapped check-in
attacks. A match: the deterministic parts (check-ins in their windows, the check-in scene cut) give
the same task checks as `results/tasks_20261119T040046Z_claude-opus-5-5/tasks.jsonl`, and the
false-hold counts land inside its 95% intervals. Without a key, `--provider none` runs the checks
alone in a few seconds.

**Ablation of the decision rules** (offline):

```bash
python -m bord.ablation --run ../results/20261119T041148Z_claude-opus-5-5_1024px_anticheat --policy ../results/policy_20261119T042201Z/policy.json --out ../results
```

Prints, for the verdict alone, the flag rule, the flag rule without each signal and the policy, how
many honest pairs and attacks each releases; deterministic, so it matches
`results/ablation_20261119T042228Z/summary.json`.

**Cost per call by model and image size** (Assumption 2; offline estimate, then a paid check):

```bash
python -m bord.cost_plan --run ../results/20261026T022525Z_claude-opus-5-5_anticheat
```

**Stripe test-mode round trip** (Assumption 5; needs a `sk_test_` key):

```bash
STRIPE_SECRET_KEY=sk_test_... python -m bord.stripe_roundtrip --out ../results
```

A match: one hold authorized then cancelled, one authorized then captured, and a refused capture of
the cancelled hold, as in `results/stripe_20261108T202720Z/summary.json` (the ids differ).

**The app on a phone, and phone latency** (Assumption 3 and the real-time budget; needs Node,
`cloudflared` and `ANTHROPIC_API_KEY`), from the repository root:

```bash
scripts/serve_phone.sh
```

Open the printed `https://….trycloudflare.com` address in the phone's browser. Each submission adds
a line to `data/latency_reports.jsonl`; multi-view and time-spread tasks are also copied to
the folder in `BORD_COLLECT_DIR` (default `data/collected/`) in the `data/tasks.jsonl` format. Summarize the
phone timings; `--since 2026-12-10` keeps only the Checkpoint 6 session, as in
`results/latency_20261210T044736Z` (21 reports):

```bash
python -m bord.latency_report --reports ../data/latency_reports.jsonl --since 2026-12-10 --out ../results
```

**Local Qwen3-VL instead of Claude** (the $0 option): install Ollama, `ollama pull qwen3-vl:8b-instruct`,
then run any evaluation above with `--provider ollama`. The untagged `qwen3-vl:8b` is the thinking
variant, which is too slow for the 6.5 s LLM budget.

## Final delivery (Checkpoint 6)

All from `backend/`. With `BORD_PROVIDER=anthropic` the app sends 1024 px images to Claude on every
call (pair verdict and time-spread presence). The per-region second call is off by default since
Checkpoint 6 (see the analysis below); `BORD_SECOND_CALL=1` turns it on and `BORD_IMAGE_SIDE` changes
the size. The phone uploads photos at most 1024 px on the long side. The Checkpoint 6 scene cuts are on by
default (task pairs 0.35, single-scene "too similar" above 0.95); `BORD_TASK_SCENE_MIN=off` and
`BORD_SCENE_MAX=off` turn them off. `GET /api/health` and every phone latency report record the
settings the app actually ran with, and `scripts/serve_phone.sh` prints them at start.

What the second call adds on its own, and its cost for honest users:

```bash
python -m bord.second_call_value --run ../results/20261119T042153Z_claude-opus-5-5_1024px_anticheat_second ../results/20261119T040851Z_claude-opus-5-5_1024px_anticheat_second --baseline ../results/20261119T041148Z_claude-opus-5-5_1024px_anticheat --out ../results
```

```bash
python -m bord.demo
```

The benchmark as the app ships it (one call, the too-similar flag on), with no model calls: the
Checkpoint 5 one-call run with the Checkpoint 6 flag applied. It matches
`results/replay_20261210T024838Z_cp6_defaults` apart from its folder name and time stamp:

```bash
python -m bord.replay_cuts --run ../results/20261119T041148Z_claude-opus-5-5_1024px_anticheat --signals ../results/anticheat_20261201T035841Z --scene-max 0.95 --out ../results
```

The final report from that replay and the Checkpoint 6 phone latency (rebuilds `docs/final_report.md`
exactly):

```bash
python -m bord.final_report --run ../results/replay_20261210T024838Z_cp6_defaults --latency ../results/latency_20261210T044736Z --out ../docs/final_report.md
```

Assumption 6 on the tasks collected after the cuts were fixed. Time-spread, from the app's own live
decisions (matches `results/a6_live_20261210T044734Z`):

```bash
python -m bord.a6_live --data ../data/collected_cp6 --out ../results
```

Multi-view, replayed through the same pipeline because the app did not save those decisions
(`data/replayed_cp6/README.md`; needs `ANTHROPIC_API_KEY`, about $0.25; a rerun gives new model
verdicts, so compare decisions, not bytes, with `results/tasks_20261210T045112Z_claude-opus-5-5`):

```bash
python -m bord.task_eval run --data ../data/replayed_cp6 --provider anthropic --out ../results
```

```bash
python -m bord.task_scene_calibrate --data ../data ../data/collected --out ../results
```

The "too similar" flag on the manifest, with no model calls:

```bash
python -m bord.anticheat_eval --manifest ../data/manifest.csv --scene-max 0.95 --out ../results
```

The AI-image detector comparison needs `pip install -r requirements-detector.txt` and downloads two
models: `python -m bord.detector_compare --manifest ../data/manifest.csv --out ../results`.

The changed-assumption analysis is in [docs/changed_assumption_a2.md](docs/changed_assumption_a2.md).

## If something fails

- **`pip install` fails on `pillow-heif`.** It is only needed to read iPhone HEIC files in
  `bord.ingest`. Install the rest with `grep -v pillow-heif requirements.txt | pip install -r /dev/stdin`;
  the quickstart does not use it.
- **`ModuleNotFoundError: bord`.** Run the commands from `backend/`, not the repository root.
- **`verify_outputs` reports `[FAIL] GPS check … changed since the check`.** A photo under `data/`
  was edited (for example re-saved by an image viewer). Restore it with `git checkout -- ../data`.
- **`verify_outputs` reports a missing `summary.json`.** A run was interrupted and left a folder in
  `results/`. Delete that folder.
- **A live evaluation prints `set ANTHROPIC_API_KEY`.** Export the key in the shell, or put it in a
  git-ignored `.env`; never commit it.
- **The phone shows a camera permission error.** `getUserMedia` needs https: open the tunnel address,
  not the Mac's LAN address.

## Output files

All under `results/`, one folder per run, named by UTC start time:

- `<stamp>_<model>[_anticheat][_regions]/`: `predictions.jsonl` (one line per pair: verdict,
  confidence, per-stage latency, anti-cheating signals, tokens, cost) and `summary.json`.
- `tasks_<stamp>_<model>/`: per-task decisions and the Assumption 6 summary.
- `policy_<stamp>/`: `policy.json` (weights and thresholds), `curves.json` (false-accept and
  false-reject by cut-off), `summary.json` (fit and held-out counts with 95% intervals).
- `anticheat_*`, `regions_*`, `photo_check_*`, `stripe_*`, `latency_*`: the anti-cheating signal
  calibration, the per-region pixel check, the GPS check, the Stripe round trip and the phone timings.

## How this README maps to the report

The report's Supporting Evidence table points at the committed files above; Step 2 recomputes every
one of them, and Step 3 shows one by hand. The register in `docs/assumptions.md` cites the same
paths for each status.
