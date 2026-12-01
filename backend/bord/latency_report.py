"""Summarize phone latency reports against the 10 s real-time budget (Checkpoint 5).

    python -m bord.latency_report --reports ../data/latency_reports.jsonl --out ../results

``/api/latency-reports`` appends one line per submission from a phone: the in-browser checks
(budget 1 s), the upload of both photos (budget 1 s) and the whole verdict from the tap on
"submit" to the decision on screen (budget 10 s at p95). This tool reports p50 / p95 / max of each
against its budget, per network type, and counts how many submissions ran over.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .evaluate import percentile

BUDGETS_MS = {"checks_ms": 1000.0, "upload_ms": 1000.0, "verdict_ms": 10000.0}
# Checkpoint 6: reports since then also carry the slowest single photo upload, judged per photo.
EXTRA_MS = {"upload_photo_max_ms": 1000.0}
MIN_REPORTS = 20  # fewer than this and a p95 is just the maximum


def stats(values: list[float], budget_ms: float) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values),
        "budget_ms": budget_ms,
        "over_budget": sum(v > budget_ms for v in values),
        "p95_within_budget": percentile(values, 95) <= budget_ms,
        "enough_reports": len(values) >= MIN_REPORTS,
    }


def summarize(rows: list[dict]) -> dict:
    out = {"n_reports": len(rows), "overall": {}, "by_connection": {}, "by_setting": {}}
    for key, budget in BUDGETS_MS.items():
        out["overall"][key] = stats([r[key] for r in rows if r.get(key) is not None], budget)
    for key, budget in EXTRA_MS.items():
        if any(r.get(key) is not None for r in rows):
            out["overall"][key] = stats([r[key] for r in rows if r.get(key) is not None], budget)
    settings: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        srv = r.get("server") or {}
        name = (f"{srv.get('image_side')}px, second call {'on' if srv.get('second_call') else 'off'}"
                if srv else "not recorded (before Checkpoint 6)")
        settings[name].append(r)
    for name, items in sorted(settings.items()):
        out["by_setting"][name] = {
            key: stats([r[key] for r in items if r.get(key) is not None], budget) for key, budget in BUDGETS_MS.items()
        }
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r.get("connection") or "unknown"].append(r)
    for conn, items in sorted(groups.items()):
        out["by_connection"][conn] = {
            key: stats([r[key] for r in items if r.get(key) is not None], budget) for key, budget in BUDGETS_MS.items()
        }
    verdict = out["overall"]["verdict_ms"]
    out["assumption_note"] = (
        "no verdict_ms reports" if not verdict["n"] else
        f"end-to-end p95 {verdict['p95']:.0f} ms against 10000 ms on {verdict['n']} phone submissions"
        + ("" if verdict["enough_reports"] else f" (fewer than {MIN_REPORTS}: not a p95 yet)")
    )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Summarize /api/latency-reports lines.")
    p.add_argument("--reports", required=True, type=Path)
    p.add_argument("--out", default=Path("results"), type=Path)
    p.add_argument("--since", help="only reports at or after this ISO time, e.g. 2026-12-02 (Checkpoint 6)")
    args = p.parse_args(argv)
    rows = [json.loads(line) for line in args.reports.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.since:
        rows = [r for r in rows if r.get("at", "") >= args.since]
    summary = summarize(rows)
    if args.since:
        summary["since"] = args.since  # bord.verify_outputs applies the same filter
    out = args.out / f"latency_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary["assumption_note"])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
