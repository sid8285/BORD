"""Server side of the in-browser capture checks (Checkpoint 5, real-time stage 1 and 2).

The browser (frontend/src/camera.js ``runCaptureChecks``) takes two cheap measurements of the live
stream under a 1 s timer, before the upload:

- a 64-bit difference hash of the frame it is about to upload (the same layout as bord.imaging.dhash:
  9x8 grayscale, row-major, one bit per "left pixel brighter than right neighbour");
- a liveness score: the mean absolute luminance change between two frames taken ~120 ms apart on a
  tiny 32x24 grid. A camera pointed at a real scene shows sensor noise and hand motion; a stream
  replaying a still image does not.

It uploads both with the photo, together with how long the checks took. The server never trusts
them: it recomputes the hash from the received bytes and keeps the browser's numbers as evidence.
"""

from __future__ import annotations

from pathlib import Path

from .imaging import file_dhash, hamming

# The browser downsamples the frame with the canvas's bilinear filter and the server with a box
# filter, so the two hashes of one photo differ in a few bits; a different photo differs in ~32.
HASH_MAX_DISTANCE = 12
# Mean absolute change (0-255 scale) between two live frames. A still image served as a stream
# is exactly 0; sensor noise alone gives well above 0.3.
LIVENESS_MIN = 0.3
CHECKS_BUDGET_MS = 1000.0  # docs/realtime_budget.md stage 1


def parse_hash(text: str) -> int | None:
    """The browser's hash as 16 hex characters; None when absent or malformed."""
    text = (text or "").strip().lower()
    if len(text) != 16:
        return None
    try:
        return int(text, 16)
    except ValueError:
        return None


def browser_report(path: Path, frame_hash: str, liveness: float | None, checks_ms: float | None) -> dict | None:
    """What the server concluded about one capture's browser checks, or None when the client sent none."""
    claimed = parse_hash(frame_hash)
    if claimed is None and liveness is None and checks_ms is None:
        return None
    distance = None if claimed is None else hamming(claimed, file_dhash(path))
    return {
        "hash_ok": distance is not None and distance <= HASH_MAX_DISTANCE,
        "hash_distance": distance,
        "liveness": liveness,
        "live": None if liveness is None else liveness >= LIVENESS_MIN,
        "checks_ms": checks_ms,
        "within_budget": None if checks_ms is None else checks_ms <= CHECKS_BUDGET_MS,
    }
