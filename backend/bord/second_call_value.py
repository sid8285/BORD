"""What the per-region second call adds on its own (Checkpoint 6, Assumption 7 and Assumption 2).

    python -m bord.second_call_value --run ../results/20261119T042153Z_claude-opus-5-5_1024px_anticheat_second \
        --baseline ../results/20261119T041148Z_claude-opus-5-5_1024px_anticheat --out ../results

Offline, from committed predictions. Within the second-call run, a row's decision WITHOUT the second
call is what its first verdict and the anti-cheating flags give: the second call changes the
outcome only where it overturns a 'completed' first verdict on a row no flag already holds.
Those rows are its contribution on its own. Cost is split into honest completed pairs and the
rest, because the second call only runs after a 'completed' first verdict, which attacks mostly
do not get.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .evaluate import _proportion, percentile
from .final_report import _mean, load_run


COST_LIMIT = 0.02


def is_honest_completed(r: dict) -> bool:
    return not r.get("adversarial_category") and r.get("label") == "completed"


def analyse(rows: list[dict], baseline: list[dict] | None = None) -> dict:
    reached = [r for r in rows if (r.get("extra") or {}).get("second_call")]
    timeouts = [r for r in reached if r["extra"]["second_call"].get("error")]
    overturned = [r for r in reached if not r["extra"]["second_call"].get("error")
                  and r["extra"]["second_call"].get("verdict") != "completed"]
    alone = [r for r in overturned if not (r.get("anticheat") or {}).get("flagged")]
    attacks = [r for r in rows if r.get("adversarial_category")]
    honest = [r for r in rows if is_honest_completed(r)]

    def ids(items: list[dict]) -> list[str]:
        return [r["pair_id"] for r in items]

    second_s = [r["stages"]["second_call_s"] for r in reached if (r.get("stages") or {}).get("second_call_s")]
    out = {
        "rows": len(rows), "attacks": len(attacks), "honest_completed": len(honest),
        "reached_second_call": len(reached),
        "reached_by_attacks": sum(bool(r.get("adversarial_category")) for r in reached),
        "second_call_timeouts": {"n": len(timeouts), "pair_ids": ids(timeouts)},
        "overturned": {"n": len(overturned), "pair_ids": ids(overturned)},
        "overturned_and_not_already_flagged": {
            "attacks": _proportion(sum(bool(r.get("adversarial_category")) for r in alone), len(attacks)),
            "honest_completed_held": _proportion(sum(is_honest_completed(r) for r in alone), len(honest)),
            "pair_ids": ids(alone),
        },
        "staged_partial_stopped_alone": _proportion(
            sum(r.get("adversarial_category") == "staged_partial" for r in alone),
            sum(r.get("adversarial_category") == "staged_partial" for r in rows)),
        "cost_usd": {
            "honest_completed_mean": _mean([r["cost_usd"] for r in honest]),
            "all_rows_mean": _mean([r["cost_usd"] for r in rows]),
            "reached_mean": _mean([r["cost_usd"] for r in reached]),
            "not_reached_mean": _mean([r["cost_usd"] for r in rows if r not in reached]),
            "limit": COST_LIMIT,
        },
        "second_call_s": {"n": len(second_s), "p50": percentile(second_s, 50) if second_s else None,
                          "p95": percentile(second_s, 95) if second_s else None},
    }
    if baseline is not None:
        bh = [r for r in baseline if is_honest_completed(r)]
        out["baseline_one_call"] = {
            "honest_completed_cost_mean": _mean([r["cost_usd"] for r in bh]),
            "all_rows_cost_mean": _mean([r["cost_usd"] for r in baseline]),
            "attacks_released": _proportion(sum(r.get("decision") == "release" for r in baseline
                                                if r.get("adversarial_category")),
                                            sum(bool(r.get("adversarial_category")) for r in baseline)),
            "honest_completed_released": _proportion(sum(r.get("decision") == "release" for r in bh), len(bh)),
        }
    out["with_second_call"] = {
        "attacks_released": _proportion(sum(r.get("decision") == "release" for r in attacks), len(attacks)),
        "honest_completed_released": _proportion(sum(r.get("decision") == "release" for r in honest), len(honest)),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="What the second call adds on its own.")
    p.add_argument("--run", required=True, type=Path, nargs="+", help="run(s) made with the second call on")
    p.add_argument("--baseline", type=Path, help="the same manifest with one call, for the cost comparison")
    p.add_argument("--out", default=Path("results"), type=Path)
    args = p.parse_args(argv)
    baseline = load_run(args.baseline)[1] if args.baseline else None
    report = {"runs": {}, "baseline": str(args.baseline) if args.baseline else None}
    for run in args.run:
        report["runs"][run.name] = analyse(load_run(run)[1], baseline if run == args.run[0] else None)
    out = args.out / f"second_call_value_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
