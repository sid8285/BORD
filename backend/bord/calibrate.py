"""Calibrate the confidence policy from committed runs (Checkpoint 5).

    python -m bord.calibrate --runs ../results/20261026T022525Z_claude-opus-5-5_anticheat \
        ../results/20261109T002513Z_claude-opus-5-5_anticheat --out ../results

Reads each run's ``predictions.jsonl``, fits the fusion weights on half of the rows (split by
base pair so an attack and its honest pair never straddle the split), picks the two thresholds
from the false-accept / false-reject curves on that half, and reports the policy on the other
half. Writes ``policy.json`` (loadable with ``Policy.load``), ``curves.json`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .policy import Policy, choose_thresholds, curves, evaluate_policy, fit_fusion


def load_rows(runs: list[Path]) -> list[dict]:
    rows = []
    for run in runs:
        for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row["_run"] = run.name
                rows.append(row)
    return rows


def split_key(row: dict) -> str:
    """Rows of one honest pair and the attacks built from it share a key."""
    return str(row.get("base_pair_id") or row["pair_id"])


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deterministic, balanced split by base pair: an honest pair and every attack built from it
    land on the same side. Keys are taken in order of their SHA-256 and each goes to the side that
    has fewer rows so far. (The course branch sent each key by the parity of one hash byte, which
    gave 51 fitting rows against 94 held out on the Checkpoint 4 runs.)"""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(split_key(r), []).append(r)
    fit, held = [], []
    for key in sorted(groups, key=lambda k: hashlib.sha256(k.encode()).hexdigest()):
        (fit if len(fit) <= len(held) else held).extend(groups[key])
    return fit, held


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fit the fusion and choose the two thresholds.")
    p.add_argument("--runs", nargs="+", required=True, type=Path, help="results/<run_id> folders")
    p.add_argument("--out", default=Path("results"), type=Path)
    p.add_argument("--max-false-accept", default=0.05, type=float)
    p.add_argument("--max-false-reject", default=0.05, type=float)
    args = p.parse_args(argv)

    rows = load_rows(args.runs)
    fit_rows, held_rows = split(rows)
    fusion = fit_fusion(fit_rows)
    chosen = choose_thresholds(fit_rows, fusion, args.max_false_accept, args.max_false_reject)
    policy = Policy(fusion, chosen["lower"], chosen["upper"])

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / f"policy_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    policy.save(out / "policy.json")
    (out / "curves.json").write_text(json.dumps(curves(fit_rows, fusion), indent=1), encoding="utf-8")
    summary = {
        "runs": [r.name for r in args.runs],
        "args": {"max_false_accept": args.max_false_accept, "max_false_reject": args.max_false_reject},
        "n_rows": len(rows), "n_fit": len(fit_rows), "n_held_out": len(held_rows),
        "thresholds": chosen,
        "fit": evaluate_policy(fit_rows, policy),
        "held_out": evaluate_policy(held_rows, policy),
        "weights": fusion.weights,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"policy: lower {policy.lower}, upper {policy.upper}, separated {chosen['separated']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
