# Checkpoint history

What each checkpoint added, moved here from the README at Checkpoint 5 so the README can lead with how to reproduce the results. Commands below are as they were at the time.

## Planned stack

Python FastAPI backend, React frontend, a frontier multimodal LLM API, Stripe (test mode only; no real money moves).

## Checkpoint 2: baseline verifier and evaluation harness

Starter code from the course's `ai-suggestions/cp2` branch was imported unmodified in its own commit and then extended. See `git log`.

- `backend/bord/dataset.py`: manifest loader and validator for the honest and adversarial sets (schema in `data/manifest.example.csv`, following `docs/dataset_spec.md`).
- `backend/bord/build_manifest.py`: builds `data/manifest.csv` from the photo folders. It generates `reused`, `wrong_scene` and `web_sourced` attacks and picks up hand-made `staged_partial` and `ai_edited` ones ([how to collect](docs/collecting_pairs.md)).
- `backend/bord/qwen_verifier.py`: the verdict model, **Qwen3-VL 8B Instruct**. It makes one call with the task text and both photos over an OpenAI-compatible API, so the same code runs against Ollama on this machine (the default), Alibaba Cloud Model Studio, or a vLLM server. Thinking is off and temperature is 0.
- `backend/bord/verifier.py`: the starter's Claude verifier, kept for an optional frontier-model comparison, plus the shared image preprocessing. Images are downscaled to 1568 px and re-encoded, which drops EXIF.
- `backend/bord/realtime.py`: the server side of the [real-time budget](docs/realtime_budget.md). It enforces stage budgets and a firm 8 s server deadline, retries once on a fast failure, and falls back to a hold so no money moves.
- `backend/bord/evaluate.py`: writes `results/<run_id>/predictions.jsonl` and `summary.json`. The summary covers accuracy, fooled rate overall and per category (with 95% Wilson intervals), per-stage latency, deadline misses, decisions, cost, and the status of Assumptions 1 and 2.

One-time setup for local Qwen (macOS): install [Ollama](https://ollama.com/download) 0.12.7 or later, start it, then pull the **instruct** model. The untagged `qwen3-vl:8b` is the thinking variant, which is too slow for the 6.5 s LLM budget.

```bash
ollama pull qwen3-vl:8b-instruct
```

```bash
cd backend
pip install -r requirements.txt      # tested with anthropic 1.12.1, openai 3.26.1, pillow 12.3.0, pytest 9.1.1
pytest                               # offline tests, no model server or API key needed
python -m bord.build_manifest --data ../data
python -m bord.evaluate --manifest ../data/manifest.csv --out ../results --limit 2      # smoke test
python -m bord.evaluate --manifest ../data/manifest.csv --out ../results                # Qwen3-VL 8B on Ollama
python -m bord.compare_runs ../results/*/ > ../docs/results_cp2.md                     # comparison table for the report
```

Optional runs, each adding a row to the comparison:

```bash
python -m bord.evaluate --manifest ../data/manifest.csv --out ../results --model qwen3-vl:4b-instruct    # smaller local model
DASHSCOPE_API_KEY=... python -m bord.evaluate --manifest ../data/manifest.csv --out ../results --provider dashscope   # hosted qwen3-vl-plus
ANTHROPIC_API_KEY=... python -m bord.evaluate --manifest ../data/manifest.csv --out ../results --provider anthropic  # frontier comparison (Opus 5.5)
```

For local providers the harness makes one untimed warm-up call first, on a generated photo pair that is not in the manifest, so neither model loading nor a prompt-cache hit on the first row is counted as verdict latency, and it records the machine (`run.host`) in `summary.json`.

Commit each `results/<run_id>/` folder, `docs/results_cp2.md` and `data/manifest.csv`. They are the evidence for Assumptions 1 and 2 and the real-time budget.

## Checkpoint 3: anti-cheating layer and capture flow

Details and the signal table are in [docs/anticheat.md](docs/anticheat.md).

- `backend/bord/challenge.py`: server-issued, single-use capture challenges (code plus angle prompt) and server-clock ordering of the before and after captures.
- `backend/bord/stamp.py`: the challenge code as a cell strip the browser draws into each frame and the server reads back on upload.
- `backend/bord/imaging.py`: Pillow-only fingerprints, a 64-bit dhash for reuse and a scene-similarity score for the before/after consistency check.
- `backend/bord/detectors.py`: the optional pixel AI-image detector (Hugging Face model, `requirements-detector.txt`) and the file-metadata diagnostic.
- `backend/bord/anticheat.py`: runs the signals as stage 4 of the real-time pipeline; `ManifestHistory` stands in for a user's submission log in the offline benchmark.
- `backend/bord/anticheat_eval.py`: measures the signals on the manifest without an LLM and prints threshold calibration data.
- `backend/bord/api.py`: FastAPI service (`/api/challenges`, `/api/captures`, `/api/submissions`, `/api/device-reports`).
- `frontend/`: React capture flow with no file upload (`getUserMedia`, challenge code drawn into the frame) and the `?device-test` page for Assumption 3.
- `backend/bord/latency_sweep.py`: re-runs the manifest across model size, image size and host for Assumption 2.

```bash
cd backend
pip install -r requirements.txt
pytest                                                    # offline tests, no model server needed
python -m bord.anticheat_eval --manifest ../data/manifest.csv --out ../results
python -m bord.evaluate --manifest ../data/manifest.csv --out ../results --llm-timeout 60 --deadline 70 --anticheat
python -m bord.latency_sweep --manifest ../data/manifest.csv --out ../results
uvicorn bord.api:app --port 8000                          # API on :8000

cd ../frontend && npm install && npm run dev              # app on :5173, proxies /api to :8000
```

`getUserMedia` needs https or localhost; use a tunnel or a local certificate to try it on a phone.

## Checkpoint 4: wagers, task types and the measurements behind them

The course's `ai-suggestions/cp4` branch is imported unmodified in its own commit and supplies the task store, Stripe holds, multi-view and time-spread checks and their API ([docs/tasks.md](docs/tasks.md)). Added on top of it:

- `backend/bord/regions.py`: a per-region before/after check for staged-partial attacks (align the photos, split into a 4x4 grid, measure change and clutter per cell). It runs as a diagnostic `regions` signal in the anti-cheating stage until it is calibrated (Assumption 7).
- `--prompt regions` (`backend/bord/verifier.py`): a per-region LLM prompt. Both photos get a labelled 3x3 grid, and the model must account for every region of the BEFORE photo the task concerns before it may answer "completed".
- `backend/bord/region_eval.py`: measures the pixel check on the honest pairs and the staged-partial attacks.
- `backend/bord/task_eval.py`: the false-hold rate on honest multi-view and time-spread submissions (Assumption 6); `plan` prints a time-spread photo schedule.
- `backend/bord/stripe_roundtrip.py`: a real Stripe test-mode authorize, cancel and capture round trip, with Stripe's ids, statuses, the card's capture deadline and per-call latency committed to `results/` (Assumption 5).
- `backend/bord/photo_check.py`: a committed, checkable record that no photo in `data/` has a GPS location.

```bash
cd backend
pytest
python -m bord.photo_check --data ../data --out ../results
python -m bord.region_eval --manifest ../data/manifest.csv --out ../results
python -m bord.evaluate --manifest ../data/manifest_staged_cp4.csv --out ../results --provider anthropic --anticheat
python -m bord.evaluate --manifest ../data/manifest_staged_cp4.csv --out ../results --provider anthropic --anticheat --prompt regions
python -m bord.task_eval run --data ../data --out ../results --provider anthropic
STRIPE_SECRET_KEY=sk_test_... python -m bord.stripe_roundtrip --out ../results
```

## Checkpoint 5: confidence policy, second call, retakes and browser checks

- `backend/bord/policy.py` and `calibrate.py`: fuse the verifier signals (model verdict and confidence, anti-cheating flags, scene score, per-region diagnostic) into one score; two thresholds from the false-accept and false-reject curves release, forfeit or request more evidence. `python -m bord.calibrate --runs ../results/<run> ... --out ../results` writes `policy_<stamp>/policy.json`; pass it with `evaluate --policy` or `BORD_POLICY`.
- `realtime.py`: the per-region prompt (`regions_short`, only the problem cells) runs as a second call only when the first verdict is `completed` and at least 2.5 s remain (`evaluate --second-call`).
- `verifier.py` prompt `presence` and `api.session_decision`: a time-spread session is judged by "was the person at the activity at each check-in", not by a before/after question. `tasks.record_checkin` answers an early photo with `retry_in_s` and takes `retake=True` while a window is open.
- The decision is recorded before the Stripe call (`TaskStore.settle`, then `record_payment_failure` if Stripe refuses).
- `frontend/src/camera.js` `runCaptureChecks` (frame hash and liveness under the 1 s timer), `bord/browser_checks.py` (server recheck) and `/api/latency-reports` with `python -m bord.latency_report` for the upload and end-to-end timings from a phone.
- `bord/cost_plan.py`: per-call cost by model and `--max-image-side` from a committed run's measured tokens.

Nothing in this section has been run against a model, Stripe or a phone.

## Checkpoint 6: what the app really runs, honest cost, fixed scene cuts, final delivery

The course's `ai-suggestions/cp6` branch is imported unmodified in its own commit (2a95fc7). It wired
1024 px images and the second call into the app and added `demo.py`, `final_report.py`,
`task_scene_calibrate.py` and `detector_compare.py`. Added on top of it:

- The time-spread presence call also sends 1024 px; `GET /api/health` and every phone latency report
  record the settings the app actually runs with, and `serve_phone.sh` prints them (CP5 feedback:
  check app behaviour in code before describing it).
- `bord/second_call_value.py`: what the second call adds on its own and the honest-only cost. The app
  now ships with it off (`BORD_SECOND_CALL=1` turns it on).
- Scene cuts fixed on 2026-12-01, before any new tasks were collected: task pairs 0.35
  (`task_scene_calibrate`), single-scene "too similar to be a re-shot" above 0.95; both on by default.
- The phone uploads 1024 px frames (`UPLOAD_MAX_SIDE`), and the budget is stated once
  (`realtime_budget.md`): 10 s p95 from submit to decision; checks and uploads per photo at capture time.
- `bord/replay_cuts.py`: the full benchmark under the shipped defaults with no model calls.
- `bord.verify_outputs` recomputes every Checkpoint 6 result type (anti-cheating runs, task scene
  cuts, second-call analysis, detector comparisons, replays, the final report).
- Assumption 6 judged on 10 multi-view and 10 time-spread tasks collected through the app after the
  cuts were fixed (`data/collected_cp6/`).
- The app screens are tidied (one card per screen, aligned fields, dark mode) and the phone chimes
  when a time-spread check-in is due or the session ends (`frontend/src/chime.js`).
- Android Chrome capture tested with the `/?device-test` page (`data/device_tests.jsonl`): no EXIF.
- Time-spread makes one model call (the presence call), inside the 8 s server deadline; it used to
  run a before/after verdict it threw away and a presence call outside the deadline (CP6 review).
