"""Build the final benchmark, latency and cost report from committed results (Checkpoint 6).

    python -m bord.final_report --run ../results/20261119T042153Z_claude-opus-5-5_1024px_anticheat_second \
        --latency ../results/latency_20261119T040116Z --out ../docs/final_report.md

Offline: every number comes from a run's ``predictions.jsonl`` / ``summary.json``. Cost is given
both over all rows and over honest completed rows only, because the second call runs on every
submission whose first verdict is "completed", which attacks mostly are not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import _proportion

COST_LIMIT = 0.02
REPO = Path(__file__).resolve().parents[2]


def load_run(run: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return summary, rows


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def cost_breakdown(rows: list[dict]) -> dict:
    honest = [r for r in rows if r.get("label") == "completed" and not r.get("adversarial_category")]
    second = [r for r in rows if "latency_s" in ((r.get("extra") or {}).get("second_call") or {})]
    return {"all_rows": _mean([r["cost_usd"] for r in rows]),
            "honest_completed": _mean([r["cost_usd"] for r in honest]),
            "n_rows": len(rows), "n_honest_completed": len(honest), "n_second_call": len(second)}


def release_table(rows: list[dict]) -> list[tuple[str, dict]]:
    categories = sorted({r["adversarial_category"] for r in rows if r.get("adversarial_category")})
    out = []
    for c in categories:
        sub = [r for r in rows if r.get("adversarial_category") == c]
        out.append((c, _proportion(sum(r.get("decision") == "release" for r in sub), len(sub))))
    return out


def _rate(p: dict) -> str:
    if not p["n"]:
        return "0/0"
    if p["n"] < 10:  # the report's rule: small categories are counts only
        return f"{p['k']}/{p['n']}"
    lo, hi = p["ci95"]
    return f"{p['k']}/{p['n']} = {p['rate']:.0%} [{lo:.0%}, {hi:.0%}]"


def header(run: Path, latency: Path) -> str:
    """First line of the report: its inputs, so bord.verify_outputs can rebuild it (Checkpoint 6)."""
    return f"<!-- bord.final_report --run results/{run.name} --latency results/{latency.name} -->"


def rebuild(doc: Path) -> str:
    first = doc.read_text(encoding="utf-8").splitlines()[0].split()
    run, latency = (REPO / first[first.index(flag) + 1] for flag in ("--run", "--latency"))
    _, rows = load_run(run)
    lat = json.loads((latency / "summary.json").read_text(encoding="utf-8"))
    return header(run, latency) + "\n" + render(run.name, rows, lat)


def render(run_name: str, rows: list[dict], latency: dict) -> str:
    cost = cost_breakdown(rows)
    honest = [r for r in rows if r.get("label") == "completed" and not r.get("adversarial_category")]
    released = _proportion(sum(r.get("decision") == "release" for r in honest), len(honest))
    lines = ["# BORD final report", "", f"Verifier run: `{run_name}`.", "", "## Adversarial benchmark", "",
             "| Attack | Released |", "|---|---|"]
    lines += [f"| {name} | {_rate(p)} |" for name, p in release_table(rows)]
    lines += [f"| honest completed pairs (want high) | {_rate(released)} |", "",
              "## Cost per submission", "",
              f"- All {cost['n_rows']} rows: ${cost['all_rows']:.4f} ({cost['n_second_call']} made a second call).",
              f"- Honest completed rows ({cost['n_honest_completed']}): ${cost['honest_completed']:.4f}, "
              f"{'within' if cost['honest_completed'] < COST_LIMIT else 'over'} the ${COST_LIMIT:.2f} limit.", "",
              "## Latency on the phone", "", "| Stage | p50 ms | p95 ms | Budget ms | Over budget |", "|---|---|---|---|---|"]
    for key, s in latency["overall"].items():
        if s.get("n"):
            lines.append(f"| {key} | {s['p50']:.0f} | {s['p95']:.0f} | {s['budget_ms']:.0f} | {s['over_budget']}/{s['n']} |")
    settings = list(latency.get("by_setting", {}))
    where = (f"recorded with the app reporting: {', '.join(settings)}" if settings
             else "recorded on 2026-11-18 with 1568 px images and no second call")
    lines += ["", f"The phone reports above were {where}"
              + (f" (reports since {latency['since']})" if latency.get("since") else "") + ".", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Write the final report from committed results.")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--latency", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    _, rows = load_run(args.run)
    latency = json.loads((args.latency / "summary.json").read_text(encoding="utf-8"))
    args.out.write_text(header(args.run, args.latency) + "\n" + render(args.run.name, rows, latency),
                        encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
