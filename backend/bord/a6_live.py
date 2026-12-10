"""Assumption 6 from the app's own live decisions (Checkpoint 6).

    python -m bord.a6_live --data ../data/collected_cp6 --out ../results

Every multi-view and time-spread task done in the app is copied to a collect folder with the
decision the app made at the time, in real time, with the settings it ran (``app.decision``,
bord.collect). This counts, per type, the honest completed tasks the app did not release, with a
95% Wilson interval, against the 10% target. Rows listed in ``excluded.json`` are left out (each
with its reason). Offline and deterministic; bord.verify_outputs recomputes it.

Checkpoint 6 judges the scene cuts fixed on 2026-12-01 only on tasks collected after that date
(CP5 feedback), so the folder holds only those tasks.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .evaluate import _check, _proportion, _significant

REPO = Path(__file__).resolve().parents[2]
TYPES = ("multi_view", "time_spread")
MAX_FALSE_HOLD = 0.10


def load(folder: Path) -> tuple[list[dict], dict]:
    skip_file = folder / "excluded.json"
    skip = json.loads(skip_file.read_text(encoding="utf-8")) if skip_file.exists() else {}
    rows = [json.loads(x) for x in (folder / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in rows if r["task_id"] not in skip], skip


def summarize(rows: list[dict]) -> dict:
    out = {}
    for t in TYPES:
        sub = [r for r in rows if r["task_type"] == t]
        held = _proportion(sum((r.get("app") or {}).get("decision") != "release" for r in sub), len(sub))
        rate, ci = held["rate"], held["ci95"]
        point_ok = None if rate is None else rate <= MAX_FALSE_HOLD
        ci_all = None if ci is None else ci[1] <= MAX_FALSE_HOLD
        ci_any = None if ci is None else ci[0] <= MAX_FALSE_HOLD
        out[t] = {"false_hold": held, "status": _check(point_ok, ci_all, ci_any),
                  "significant": _significant(point_ok, ci_all, ci_any),
                  "decisions": {d: sum((r.get("app") or {}).get("decision") == d for r in sub)
                                for d in ("release", "hold", "request_more", "forfeit")},
                  "not_released": [{"task_id": r["task_id"], "description": r.get("description"),
                                    "decision": (r.get("app") or {}).get("decision"),
                                    "reason": (r.get("app") or {}).get("reason")}
                                   for r in sub if (r.get("app") or {}).get("decision") != "release"]}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Assumption 6 from the app's live decisions.")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", default=Path("results"), type=Path)
    args = p.parse_args(argv)
    rows, skip = load(args.data)
    summary = {"data": args.data.resolve().relative_to(REPO).as_posix(), "threshold": MAX_FALSE_HOLD,
               "excluded": skip, "n_tasks": len(rows), "assumption_6": summarize(rows)}
    out = args.out / f"a6_live_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for t in TYPES:
        h = summary["assumption_6"][t]["false_hold"]
        print(f"{t}: {h['k']}/{h['n']} not released -> {summary['assumption_6'][t]['status']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
