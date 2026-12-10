# Real-time budget

## Current definition (Checkpoint 6)

| # | Stage | Runs on | Budget | Inside the 10 s? |
|---|---|---|---|---|
| 1 | Capture checks (liveness, frame hash), per photo | Browser, at capture time | 1.0 s per photo | No: before the submit tap |
| 2 | Upload, per photo, at most 1024 px | Browser to server, at capture time | 1.0 s per photo | No: before the submit tap |
| 3 | Preprocess (decode, orient, re-encode at 1024 px) | Server | 0.5 s | Yes |
| 4 | Anti-cheating checks | Server | 0.5 s | Yes |
| 5 | LLM verdict call (Claude Opus 5.5 at 1024 px; Qwen3-VL locally is the $0 option) | Server to model | 6.5 s | Yes |
| 6 | Decision recorded; Stripe settles right after | Server | 0.5 s | Yes |
| | **Verdict deadline: submit tap to decision on screen** | | **10 s at p95** | server share 8.0 s |

The details and the Checkpoint 6 measurements are in the last section. The sections below keep the
Checkpoint 2 design as it was submitted; where they differ (upload inside the 10 s, 1568 px, Qwen3-VL
as the verdict model), this definition replaces them.


BORD's verdict is a **firm real-time deadline**: within **10 s at p95** of the user tapping "submit", the system must either act on a verdict (return or forfeit the wager) or put the submission on hold. A verdict that arrives after the deadline is discarded rather than acted on. Money never moves on a late, failed, or low-confidence verdict.

## Checkpoint 2 budget (history; replaced by the definition above)

| # | Stage | Runs on | Budget | How it is enforced | On a miss |
|---|---|---|---|---|---|
| 1 | Capture checks (liveness, frame hash) | Browser | 1.0 s | Browser timer (CP3/CP4) | Re-prompt the capture |
| 2 | Upload two photos | Browser to server | 1.0 s | `fetch` timeout (CP4) | Retry upload once, then hold |
| 3 | Preprocess (decode, orient, downscale to 1568 px, re-encode) | Server | 0.5 s | Measured per call (`stages.preprocess_s`) | Counted against the deadline |
| 4 | Anti-cheating checks ([anticheat.md](anticheat.md)) | Server | 0.5 s | Measured per call (`stages.anticheat_s`); `summary.json` counts overruns | A flag turns a release into a hold |
| 5 | LLM verdict call (Qwen3-VL 8B, local) | Server to model server | 6.5 s first attempt | Request timeout (`--llm-timeout`) | One retry if time remains, else hold |
| 6 | Decision and Stripe capture/cancel | Server | 0.5 s | Reserved (`Budget.decision_s`) | Hold; the authorization stays valid for 7 days (Assumption 5) |
| | **Total** | | **10.0 s** | | |

Stages 3 to 6 are the **server budget of 8.0 s**. `backend/bord/realtime.py` enforces it and the evaluation harness measures it.

## Deadline handling (`RealtimeVerifier`)

1. Start the server clock when the submission arrives.
2. Preprocess both photos and record the time.
3. Call the LLM with a 6.5 s request timeout.
4. If the call fails fast with a retryable error (connection error, rate limit, 5xx or overload) and at least 2.0 s of the server budget remain after reserving 0.5 s for the decision, retry once with the remaining time as the timeout. A timed-out first call leaves too little time, so it goes straight to a hold. Refusals and unparseable output are not retried.
5. Decide. Return the wager if the verdict is `completed` with confidence at or above `release_min_conf`. Forfeit it if the verdict is `not_completed` with confidence at or above `forfeit_min_conf`. Otherwise hold. In CP2 both thresholds are 0, so the raw baseline is measured. CP5 calibrates them.
6. If the total server time exceeds 8.0 s, the decision becomes a hold whatever the verdict was. This makes the deadline firm.

The SDK timeout bounds each network phase, not total wall-clock time, so a slow response can overrun it slightly. Step 6 is the guarantee that a late verdict never moves money.

## Local inference and cold starts

The verdict model runs on the same machine, through Ollama. That removes network round-trips and provider queueing from stage 5. What's left is compute time on known hardware, which the run records in `summary.json` under `run.host`.

The first request after Ollama starts also loads the weights, which takes seconds and isn't representative of steady-state latency. The harness therefore makes one **untimed warm-up call** before a run, on a generated photo pair that is not in the manifest (so the first timed row is not a prompt-cache hit), and records its latency separately (`run.warmup`). In deployment, the server keeps the model loaded. A cold model counts as a failure mode, and a request that hits one ends as a hold.

## What the harness logs

`results/<run_id>/predictions.jsonl` has one line per submission with `stages` (preprocess, LLM and decision seconds), `attempts`, `deadline_missed` and `decision`. `summary.json` reports:

- `stage_latency_s`: p50, p95 and max per stage
- `latency_s`: end-to-end server time
- `realtime`: deadline misses and their rate, retries, holds and their rate, e2e p95 against the 8.0 s server deadline
- `decisions`: release, forfeit and hold counts for the honest and adversarial sets
- `adversarial_released`: how often a cheating attempt would have actually returned the wager, with a 95% interval

## Measured so far

- Preprocessing a 12 MP worst-case JPEG (random noise, 4032×3024) took about 0.41 s per photo after a JPEG reduced-scale decode was added, down from about 1.07 s. That is roughly 0.8 s for two photos, over the 0.5 s stage budget. Real photos compress better and decode faster, and the first evaluation run will show whether the budget holds. If it doesn't, the fix is to downscale in the browser before upload (CP4), which also shortens stage 2.
- On the real CP2 photos (iPhone 16 Pro, up to 5712×4284), preprocessing both photos of a submission took 0.20 s at p95 (`stage_latency_s.preprocess_s`, run `20261012T012236Z`), within the 0.5 s stage budget.
- The LLM stage (Qwen3-VL 8B through Ollama on an Apple M4 Pro, 48 GB) took 9.60 s at p50 and 10.42 s at p95 with the timeout relaxed to 60 s (run `20261012T012236Z`). That is over the 6.5 s stage budget and the 8 s Assumption 2 threshold (Broken).
- Under the real budget (run `20261012T011713Z`), every one of the 46 submissions hit the 6.5 s timeout and ended as a hold, with a server p95 of 6.70 s. No deadline was missed and no money would have moved.

## Checkpoint 6: one definition of the budget

Checkpoint 5 counted the upload (stage 2) inside the 10 s while `docs/results_cp5.md` said uploads
are not on the verdict path. From Checkpoint 6 there is one definition:

- **Verdict deadline: 10 s at p95 from the submit tap to the decision on screen** (`verdict_ms` in
  the phone latency reports). The server's share stays 8.0 s (`Budget.server_deadline_s`); the other
  2 s cover the submit request's round trip and drawing the result.
- **Stages 1 and 2 run at capture time, before the submit tap**, once per photo, so they are judged
  per photo: capture checks 1 s and upload 1 s for each photo (`checks_ms` and
  `upload_photo_max_ms`, the slowest photo of a task). They are not part of the 10 s.
- The phone now uploads at most 1024 px on the long side (`frontend/src/camera.js`,
  `UPLOAD_MAX_SIDE`), the size the server sends to the model, about a third of the bytes of a
  full 1920 px frame. Stage 3 still decodes and re-encodes each photo but no longer has to shrink it.

`bord.latency_report` still reports the summed `upload_ms` per task, for comparison with Checkpoint 5.
