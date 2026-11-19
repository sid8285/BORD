"""How well the pixel scene check tells a session's own check-ins from other sessions' (Checkpoint 5).

``bord.task_checks.check_time_spread`` holds a session when a check-in's scene similarity to the
start photo (``bord.imaging.scene_similarity``) is under ``AntiCheatConfig.scene_min_score``. On the
first sessions collected with the app, that rule held honest sessions whose check-ins were taken
hand-held or with the front camera. This measures the rule on every committed honest session:

- honest: each check-in against its own session's start photo;
- swapped (a free attack, like ``wrong_scene`` for pairs): each check-in against every *other*
  session's start photo, i.e. a check-in photographed somewhere else. Sessions in the same room
  make some swaps look alike, so this is a hard negative set, not a clean one.

For each cut-off it reports how many honest check-ins would be flagged and how many swapped ones
caught, with 95% Wilson intervals. Offline and deterministic::

    python -m bord.checkin_scene_eval --data ../data ../data/collected --out ../results
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .anticheat import AntiCheatConfig
from .evaluate import _proportion
from .imaging import load_thumb, scene_similarity

CUTS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


def sessions(data_dirs: list[Path]) -> list[tuple[Path, dict]]:
    out = []
    for d in data_dirs:
        ex = json.loads((d / "excluded.json").read_text(encoding="utf-8")) if (d / "excluded.json").exists() else {}
        for line in (d / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["task_type"] == "time_spread" and r["task_id"] not in ex:
                    out.append((d, r))
    return out


def scores(rows: list[tuple[Path, dict]]) -> tuple[list[dict], list[float]]:
    honest, swapped = [], []
    starts = [load_thumb(d / r["before"]) for d, r in rows]
    checkins = [[load_thumb(d / c) for c in r["checkins"]] for d, r in rows]
    for i, (d, r) in enumerate(rows):
        for k, c in enumerate(checkins[i]):
            honest.append({"task_id": r["task_id"], "checkin": k + 1, "source": r.get("source", "camera"),
                           "score": round(scene_similarity(starts[i], c)["score"], 4)})
        for j in range(len(rows)):
            if j != i:
                swapped.extend(round(scene_similarity(starts[i], c)["score"], 4) for c in checkins[j])
    return honest, swapped


def summarize(honest: list[dict], swapped: list[float]) -> dict:
    h = [x["score"] for x in honest]
    return {
        "n_sessions": len({x["task_id"] for x in honest}),
        "n_honest_checkins": len(h), "n_swapped_checkins": len(swapped),
        "current_cut": AntiCheatConfig().scene_min_score,
        "by_cut": [{"cut": t,
                    "honest_flagged": _proportion(sum(s < t for s in h), len(h)),
                    "swapped_caught": _proportion(sum(s < t for s in swapped), len(swapped))} for t in CUTS],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Scene check on honest vs swapped time-spread check-ins.")
    p.add_argument("--data", nargs="+", type=Path, default=[Path("data")])
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    honest, swapped = scores(sessions(args.data))
    out = args.out / ("checkin_scene_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "honest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in honest), encoding="utf-8")
    summary = {"data": [str(d) for d in args.data], **summarize(honest, swapped)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for row in summary["by_cut"]:
        print(f"cut {row['cut']:.2f}: honest flagged {row['honest_flagged']['k']}/{row['honest_flagged']['n']}, "
              f"swapped caught {row['swapped_caught']['k']}/{row['swapped_caught']['n']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
