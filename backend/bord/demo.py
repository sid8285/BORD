"""End-to-end demo with no key, phone or network (Checkpoint 6).

    python -m bord.demo

Drives the real API (task, simulated wager hold, challenges, stamped captures, anti-cheating
checks, decision, settlement) on committed photos. The model verdicts are REPLAYED from a
committed run, and the challenge strip is drawn by Python as the browser would draw it.
Needs the packages in requirements.txt (httpx for the in-process client).
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageOps

from . import stamp
from .api import create_app
from .challenge import ChallengeStore
from .dataset import Submission, load_manifest
from .payments import SimulatedHolds
from .tasks import TaskStore
from .verifier import VerifierResult

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUN = REPO / "results" / "20261119T041148Z_claude-opus-5-5_1024px_anticheat"


class ReplayModel:
    """Answers with the committed verdict of whichever pair is set in ``pair_id``."""

    model = "replay"

    def __init__(self, rows: dict[str, dict]):
        self.rows = rows
        self.pair_id = ""

    def prepare(self, sub):
        return []

    def call(self, sub, content, timeout_s):
        row = self.rows[self.pair_id]
        return VerifierResult(sub.pair_id, row["verdict"], row["confidence"], row.get("reason") or "", 0.0,
                              model="replay")


def stamped_jpeg(path: Path, code: str) -> bytes:
    with Image.open(path) as img:
        frame = ImageOps.exif_transpose(img).convert("RGB")
    frame.thumbnail((1920, 1920))
    buf = io.BytesIO()
    stamp.draw(frame, code).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def run_one(client: TestClient, clock: list[float], sub: Submission) -> dict:
    user = f"demo-{sub.pair_id}"
    task = client.post("/api/tasks", json={"user_id": user, "description": sub.task_description,
                                           "wager_cents": 500, "deadline_s": 3600}).json()["task"]

    def capture(role: str, path: Path) -> str:
        ch = client.post("/api/challenges", json={"user_id": user, "role": role}).json()
        r = client.post("/api/captures",
                        data={"user_id": user, "role": role, "challenge_id": ch["id"], "code": ch["code"]},
                        files={"photo": ("frame.jpg", stamped_jpeg(path, ch["code"]), "image/jpeg")})
        r.raise_for_status()
        return r.json()["capture_id"]

    before = capture("before", sub.before_path)
    clock[0] += 60.0  # the task takes a minute on the server clock
    after = capture("after", sub.after_path)
    r = client.post(f"/api/tasks/{task['id']}/submit",
                    json={"user_id": user, "before_capture_ids": [before], "after_capture_ids": [after]})
    r.raise_for_status()
    return r.json()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline end-to-end demo on committed photos.")
    p.add_argument("--manifest", default=REPO / "data" / "manifest.csv", type=Path)
    p.add_argument("--run", default=DEFAULT_RUN, type=Path)
    p.add_argument("--pairs", nargs="+", help="pair ids; default: the first honest pair and one wrong-scene attack")
    args = p.parse_args(argv)

    lines = (args.run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    rows = {r["pair_id"]: r for r in map(json.loads, filter(str.strip, lines)) if r.get("verdict")}
    subs = {s.pair_id: s for s in load_manifest(args.manifest) if s.pair_id in rows}
    chosen = args.pairs or [next(i for i, s in subs.items() if not s.is_adversarial and s.label == "completed"),
                            next(i for i, s in subs.items() if s.adversarial_category == "wrong_scene")]

    model = ReplayModel(rows)
    clock = [1000.0]
    now = lambda: clock[0]  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(model, Path(tmp) / "uploads", ChallengeStore(clock=now),
                         device_log=Path(tmp) / "device.jsonl", tasks=TaskStore(clock=now),
                         holds=SimulatedHolds(clock=now))
        client = TestClient(app)
        for pair_id in chosen:
            model.pair_id = pair_id
            out = run_one(client, clock, subs[pair_id])
            kind = subs[pair_id].adversarial_category or "honest"
            print(f"{pair_id} ({kind}): {out['decision']} -> {out['money']['event']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
