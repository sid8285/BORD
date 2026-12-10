"""Replay a committed model run under the Checkpoint 6 app defaults, with no model calls.

    python -m bord.replay_cuts --run ../results/20261119T041148Z_claude-opus-5-5_1024px_anticheat \
        --signals ../results/anticheat_20261201T035841Z --scene-max 0.95 --out ../results

The run must be one-call (no second call), as the app runs since Checkpoint 6. The model's verdicts
and costs are kept exactly; the only change is the "too similar to be a re-shot" flag: a
single-scene row whose committed scene similarity (from the anti-cheating run ``--signals``, the
same photos) is above ``--scene-max`` gets the scene_consistency flag, and a flag turns a release
into a hold, as bord.realtime does. Writes predictions.jsonl and a summary.json from
bord.evaluate.summarize, so bord.verify_outputs recomputes it like any model run.
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from .evaluate import summarize


def scene_scores(signals_dir: Path) -> dict[str, float]:
    out = {}
    for line in (signals_dir / "signals.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            for s in r["anticheat"]["signals"]:
                if s["name"] == "scene_consistency" and s["score"] is not None:
                    out[r["pair_id"]] = s["score"]
    return out


def replay(rows: list[dict], scores: dict[str, float], scene_max: float) -> list[dict]:
    out = []
    for row in rows:
        r = copy.deepcopy(row)
        if (r.get("extra") or {}).get("second_call"):
            raise ValueError(f"{r['pair_id']}: run made a second call; replay a one-call run")
        score = scores.get(r["pair_id"])
        if score is not None and score > scene_max and r.get("anticheat"):
            ac = r["anticheat"]
            for s in ac.get("signals", []):
                if s["name"] == "scene_consistency":
                    s["flagged"] = True
                    s["detail"] += f"; Checkpoint 6: above {scene_max}, too similar to be a re-shot"
            if "scene_consistency" not in ac.get("flagged_by", []):
                ac["flagged_by"] = [*ac.get("flagged_by", []), "scene_consistency"]
            ac["flagged"] = True
            if r.get("decision") == "release":
                r["decision"] = "hold"
            r["extra"] = {**(r.get("extra") or {}), "replay": f"scene_max {scene_max}"}
        out.append(r)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Replay a run under the Checkpoint 6 cuts.")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--signals", required=True, type=Path)
    p.add_argument("--scene-max", default=0.95, type=float)
    p.add_argument("--out", default=Path("results"), type=Path)
    args = p.parse_args(argv)

    base = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (args.run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()]
    new = replay(rows, scene_scores(args.signals), args.scene_max)
    started = datetime.now(timezone.utc)
    run_id = "replay_" + started.strftime("%Y%m%dT%H%M%SZ") + "_cp6_defaults"
    out = args.out / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new), encoding="utf-8")
    meta = {**base["run"], "run_id": run_id, "replay_of": args.run.name, "replay_signals": args.signals.name,
            "scene_max_score": args.scene_max, "replayed_at": started.isoformat(),
            "note": "model verdicts and costs copied from replay_of; only the scene_max flag is new"}
    summary = {"run": meta, **summarize(new, server_deadline_s=meta.get("server_deadline_s", 8.0))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    changed = [r["pair_id"] for r, o in zip(new, rows) if r["decision"] != o["decision"]]
    print(f"decisions changed: {changed}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
