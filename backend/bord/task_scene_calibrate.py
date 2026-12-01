"""Choose the before/after scene cut for multi-view and time-spread pairs (Checkpoint 6, Assumption 6).

    python -m bord.task_scene_calibrate --data ../data ../data/collected --out ../results

Honest tasks are the rows of each ``tasks.jsonl`` (minus ``excluded.json``). A task is flagged
when ANY of its before/after pairs scores below the cut, which is how it ends up held. Wrong-scene
negatives pair one task's BEFORE photo with another task's AFTER photo. The cut is the highest one
that flags at most ``--max-task-flag`` of the fitting tasks; it is then reported on the held-out
tasks. Judge Assumption 6 on tasks collected after the cut is fixed, not on these.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .anticheat import AntiCheatConfig
from .evaluate import _proportion
from .imaging import load_thumb, scene_similarity

REPO = Path(__file__).resolve().parents[2]
CUTS = tuple(round(0.05 * i, 2) for i in range(2, 13))  # 0.10 .. 0.60


def task_pairs(row: dict, data: Path) -> list[tuple[Path, Path]]:
    if row["task_type"] == "multi_view":
        return [(data / v["before"], data / v["after"]) for v in row["views"]]
    return [(data / row["before"], data / row["after"])]


def load_tasks(folders: list[Path]) -> list[dict]:
    tasks = []
    for data in folders:
        skip_file = data / "excluded.json"
        skip = json.loads(skip_file.read_text(encoding="utf-8")) if skip_file.exists() else {}
        for line in (data / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["task_id"] not in skip:
                    tasks.append({"task_id": row["task_id"], "task_type": row["task_type"],
                                  "pairs": task_pairs(row, data)})
    return tasks


def similarity(before: Path, after: Path) -> float:
    return scene_similarity(load_thumb(before), load_thumb(after))["score"]


def split(scored: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deterministic halves: tasks in the order of the SHA-256 of their id, alternating."""
    ordered = sorted(scored, key=lambda t: hashlib.sha256(t["task_id"].encode()).hexdigest())
    return ordered[::2], ordered[1::2]


def flagged(tasks: list[dict], cut: float) -> dict:
    return _proportion(sum(min(t["scores"]) < cut for t in tasks), len(tasks))


def choose_cut(fit: list[dict], max_task_flag: float) -> float:
    ok = [c for c in CUTS if (flagged(fit, c)["rate"] or 0.0) <= max_task_flag]
    return max(ok) if ok else min(CUTS)


def summarize(scored: list[dict], negatives: list[float], max_task_flag: float) -> dict:
    fit, held = split(scored)
    cut = choose_cut(fit, max_task_flag)
    current = AntiCheatConfig().scene_min_score

    def at(c: float) -> dict:
        return {"cut": c, "fit_flagged": flagged(fit, c), "held_out_flagged": flagged(held, c),
                "wrong_scene_caught": _proportion(sum(s < c for s in negatives), len(negatives))}

    return {"n_tasks": len(scored), "n_fit": len(fit), "n_held_out": len(held),
            "max_task_flag": max_task_flag, "chosen": at(cut), "current": at(current),
            "by_cut": [at(c) for c in CUTS]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Calibrate the task before/after scene cut.")
    p.add_argument("--data", nargs="+", required=True, type=Path)
    p.add_argument("--out", default=Path("results"), type=Path)
    p.add_argument("--max-task-flag", default=0.05, type=float)
    args = p.parse_args(argv)

    tasks = load_tasks(args.data)
    scored = [{**t, "scores": [similarity(b, a) for b, a in t["pairs"]]} for t in tasks]
    negatives = [similarity(a["pairs"][0][0], b["pairs"][0][1]) for a in tasks for b in tasks
                 if a["task_id"] != b["task_id"]]
    summary = summarize(scored, negatives, args.max_task_flag)
    # Checkpoint 6: record the inputs so bord.verify_outputs can recompute this run.
    summary["data"] = [Path(d).resolve().relative_to(REPO).as_posix() for d in args.data]
    out = args.out / f"task_scene_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out / "tasks.jsonl").open("w", encoding="utf-8") as fh:
        for t in scored:
            fh.write(json.dumps({"task_id": t["task_id"], "task_type": t["task_type"], "scores": t["scores"]}) + "\n")
    c = summary["chosen"]
    print(f"cut {c['cut']}: held-out tasks flagged {c['held_out_flagged']['k']}/{c['held_out_flagged']['n']}, "
          f"wrong-scene caught {c['wrong_scene_caught']['k']}/{c['wrong_scene_caught']['n']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
