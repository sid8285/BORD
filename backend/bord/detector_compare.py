"""Run two pixel detectors on the same AI edits and honest photos (Checkpoint 6, Assumption 4).

    pip install -r requirements-detector.txt
    python -m bord.detector_compare --manifest ../data/manifest.csv --out ../results

Reports, per detector and for "either flags", the AI edits detected and the honest completed
AFTER photos flagged, with 95% intervals.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .dataset import load_manifest
from .detectors import HFImageDetector
from .evaluate import _proportion

DEFAULT_MODELS = ("umm-maybe/AI-image-detector", "Organika/sdxl-detector")


def summarize(records: list[dict], names: list[str], threshold: float) -> dict:
    def share(rows: list[dict], used: list[str]) -> dict:
        return _proportion(sum(any(r["scores"][n] >= threshold for n in used) for r in rows), len(rows))

    edits = [r for r in records if r["group"] == "ai_edited"]
    honest = [r for r in records if r["group"] == "honest"]
    out = {n: {"detected": share(edits, [n]), "honest_flagged": share(honest, [n])} for n in names}
    out["either"] = {"detected": share(edits, names), "honest_flagged": share(honest, names)}
    return out


def main(argv: list[str] | None = None, make_detector=HFImageDetector) -> int:
    p = argparse.ArgumentParser(description="Compare AI-image detectors (Assumption 4).")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", default=Path("results"), type=Path)
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument("--ai-min", default=0.5, type=float)
    args = p.parse_args(argv)

    rows = []
    for s in load_manifest(args.manifest):
        if s.adversarial_category == "ai_edited":
            rows.append((s, "ai_edited"))
        elif not s.is_adversarial and s.label == "completed":
            rows.append((s, "honest"))
    detectors = {m: make_detector(m) for m in args.models}
    records = [{"pair_id": s.pair_id, "group": g,
                "scores": {m: d.score(s.after_path) for m, d in detectors.items()}} for s, g in rows]

    out = args.out / f"detectors_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    summary = {"manifest": str(args.manifest), "ai_min_score": args.ai_min,
               "detectors": summarize(records, args.models, args.ai_min)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["detectors"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
