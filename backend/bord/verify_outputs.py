"""Re-check every committed result offline, with no API key, network or GPU (Checkpoint 5).

    cd backend && python -m bord.verify_outputs

The README's quickstart ends here. Each check recomputes a committed number from committed inputs
and compares it with the committed file:

- every model run in ``results/`` with a ``predictions.jsonl``: the whole ``summary.json`` (except
  its ``run`` block of host and timing metadata) is recomputed with ``bord.evaluate.summarize``;
- every task run (``results/tasks_*``): ``assumption_6`` is recomputed from ``tasks.jsonl``;
- every policy calibration (``results/policy_*``): the fusion is refitted and the thresholds are
  re-chosen from the same runs, which must give the same ``policy.json`` and held-out counts;
- the newest GPS check: every photo it lists still has the committed SHA-256 and no GPS tags, and
  every photo now under ``data/`` was checked;
- the newest phone latency summary: recomputed from ``data/latency_reports.jsonl``.

It prints one ``[PASS]`` or ``[FAIL]`` line per check, then ``<k>/<n> checks passed``, and exits 0
only when every check passes. Floats are compared to 1e-9 (relative), counts exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def close(a, b, path: str = "") -> str | None:
    """None when equal (floats to 1e-9 relative), else the first differing path."""
    if isinstance(a, dict) and isinstance(b, dict):
        # A category added to the harness after a run was made (Checkpoint 3 added resubmitted
        # and recaptured attacks) appears in the recomputation with no rows; that is not a change.
        extra = {k for k in set(a) ^ set(b) if not _empty((a | b)[k])}
        if extra:
            return f"{path}: keys {sorted(extra)}"
        for k in set(a) & set(b):
            d = close(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = close(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return None if a is b else f"{path}: {a} vs {b}"
        if isinstance(a, bool) or isinstance(b, bool):
            return None if a == b else f"{path}: {a} vs {b}"
        return None if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) else f"{path}: {a} vs {b}"
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def _empty(v) -> bool:
    return isinstance(v, dict) and v.get("n") == 0


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def check_model_run(run: Path) -> str | None:
    from .evaluate import RT_SERVER_DEADLINE_S, summarize

    committed = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    meta = committed.get("run", {})
    fresh = summarize(_jsonl(run / "predictions.jsonl"),
                      server_deadline_s=meta.get("server_deadline_s", RT_SERVER_DEADLINE_S))
    return close({k: v for k, v in committed.items() if k != "run"}, fresh)


def check_task_run(run: Path) -> str | None:
    from .task_eval import summarize, summarize_attacks

    full = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    committed = full["assumption_6"]
    records = _jsonl(run / "tasks.jsonl")
    fresh = summarize([r for r in records if not r.get("attack")])
    d = close({k: v for k, v in committed.items() if k not in ("threshold", "min_per_type")}, fresh)
    if d or "attacks" not in full:
        return d
    return close(full["attacks"], summarize_attacks(records), "attacks")


def check_policy(run: Path) -> str | None:
    from .calibrate import load_rows, split
    from .policy import Policy, choose_thresholds, evaluate_policy, fit_fusion

    committed = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    runs = [REPO / "results" / name for name in committed["runs"]]
    args = committed.get("args", {})
    rows = load_rows(runs)
    fit_rows, held_rows = split(rows)
    fusion = fit_fusion(fit_rows)
    chosen = choose_thresholds(fit_rows, fusion, args.get("max_false_accept", 0.05), args.get("max_false_reject", 0.05))
    policy = Policy(fusion, chosen["lower"], chosen["upper"])
    d = close(json.loads((run / "policy.json").read_text(encoding="utf-8")), policy.to_dict(), "policy")
    return d or close(committed["held_out"], evaluate_policy(held_rows, policy), "held_out")


def check_photos(run: Path) -> str | None:
    from .photo_check import gps_tags

    data = REPO / "data"
    rows = _jsonl(run / "photos.jsonl")
    listed = {r["path"] for r in rows}
    for r in rows:
        p = data / r["path"]
        if not p.exists():
            return f"{r['path']} is listed but missing"
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            return f"{r['path']} changed since the check"
        if gps_tags(p):
            return f"{r['path']} has GPS tags"
    from .photo_check import IMAGE_SUFFIXES

    unchecked = [p.relative_to(data).as_posix() for p in data.rglob("*")
                 if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and p.relative_to(data).as_posix() not in listed]
    return f"{len(unchecked)} photos under data/ were never checked, e.g. {unchecked[0]}" if unchecked else None


def check_latency(run: Path) -> str | None:
    from .latency_report import summarize

    committed = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    source = REPO / committed.get("reports", "data/latency_reports.jsonl")
    return close(committed["summary"] if "summary" in committed else committed, summarize(_jsonl(source)))


def check_checkin_scene(run: Path) -> str | None:
    from .checkin_scene_eval import scores, sessions, summarize

    committed = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    dirs = [(REPO / "backend" / d).resolve() for d in committed["data"]]
    fresh = summarize(*scores(sessions(dirs)))
    return close({k: v for k, v in committed.items() if k != "data"}, fresh)


def check_ablation(run: Path) -> str | None:
    from .ablation import summarize
    from .policy import Policy

    committed = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    policy = Policy.load(REPO / "results" / committed["policy"] / "policy.json") if committed["policy"] else None
    return close(committed["rules"], summarize(REPO / "results" / committed["run"], policy), "rules")


def checks(results: Path) -> list[tuple[str, callable, Path]]:
    out = []
    for run in sorted(p for p in results.iterdir() if p.is_dir()):
        if (run / "predictions.jsonl").exists() and (run / "summary.json").exists():
            out.append((f"model run {run.name}", check_model_run, run))
        elif run.name.startswith("tasks_") and (run / "tasks.jsonl").exists():
            out.append((f"task run {run.name}", check_task_run, run))
        elif run.name.startswith("policy_") and (run / "policy.json").exists():
            out.append((f"policy {run.name}", check_policy, run))
    for run in sorted(results.glob("ablation_*")):
        out.append((f"ablation {run.name}", check_ablation, run))
    for run in sorted(results.glob("checkin_scene_*")):
        out.append((f"check-in scene {run.name}", check_checkin_scene, run))
    photo_runs = sorted(results.glob("photo_check_*"))
    if photo_runs:
        out.append((f"GPS check {photo_runs[-1].name}", check_photos, photo_runs[-1]))
    latency_runs = sorted(results.glob("latency_*"))
    if latency_runs:
        out.append((f"phone latency {latency_runs[-1].name}", check_latency, latency_runs[-1]))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Recompute every committed result and compare.")
    p.add_argument("--results", default=REPO / "results", type=Path)
    args = p.parse_args(argv)
    todo = checks(args.results)
    passed = 0
    for name, fn, run in todo:
        try:
            diff = fn(run)
        except Exception as e:  # a crash is a failed check, not a crashed verifier
            diff = f"{type(e).__name__}: {e}"
        if diff is None:
            passed += 1
            print(f"[PASS] {name}")
        else:
            print(f"[FAIL] {name}\n       {diff}")
    print(f"{passed}/{len(todo)} checks passed")
    return 0 if passed == len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())
