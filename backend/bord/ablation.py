"""What each part of the decision adds, replayed offline from one committed run (Checkpoint 5).

    python -m bord.ablation --run ../results/<run> --policy ../results/policy_<stamp>/policy.json --out ../results

Every rule below is applied to the same ``predictions.jsonl`` rows, so the comparison costs no
model calls and is deterministic:

- ``llm_only``: the verdict alone (completed -> release, not completed -> forfeit, none -> hold);
- ``llm_plus_flags``: the Checkpoint 3 rule the app used until now: any hard anti-cheating flag
  turns a release into a hold;
- ``without_<signal>``: the same rule with one hard signal ignored, i.e. what that signal adds;
- ``policy``: the calibrated two-threshold policy (bord.policy), when ``--policy`` is given.

Each rule is reported on the held-out half of the calibration split (bord.calibrate.split), the
rows the policy was not fitted on, and on all rows: honest completed pairs released (want high),
adversarial pairs released (want low), with 95% Wilson intervals.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .calibrate import load_rows, split
from .evaluate import _proportion
from .policy import FLAG_SIGNALS, Policy
from .realtime import FORFEIT, HOLD, RELEASE


def _base(row: dict) -> str:
    if row.get("verdict") == "completed":
        return RELEASE
    if row.get("verdict") == "not_completed":
        return FORFEIT
    return HOLD


def _flags(row: dict, ignore: str | None = None) -> bool:
    signals = (row.get("anticheat") or {}).get("signals", [])
    return any(s.get("flagged") and not s.get("diagnostic") and s["name"] != ignore for s in signals)


def rules(policy: Policy | None) -> dict:
    out = {
        "llm_only": _base,
        "llm_plus_flags": lambda r: HOLD if _base(r) == RELEASE and _flags(r) else _base(r),
    }
    for name in FLAG_SIGNALS:
        out[f"without_{name}"] = (lambda n: lambda r: HOLD if _base(r) == RELEASE and _flags(r, n) else _base(r))(name)
    if policy is not None:
        out["policy"] = lambda r: policy.decide(r)[0]
    return out


def score(rows: list[dict], rule) -> dict:
    honest = [r for r in rows if r.get("label") == "completed" and not r.get("adversarial_category")]
    adv = [r for r in rows if r.get("adversarial_category")]
    d_h = [rule(r) for r in honest]
    d_a = [rule(r) for r in adv]
    by_cat: dict[str, dict] = {}
    for cat in sorted({r["adversarial_category"] for r in adv}):
        sub = [rule(r) for r in adv if r["adversarial_category"] == cat]
        by_cat[cat] = {"released": sub.count(RELEASE), "n": len(sub)}
    return {
        "honest_released": _proportion(d_h.count(RELEASE), len(d_h)),
        "adversarial_released": _proportion(d_a.count(RELEASE), len(d_a)),
        "honest_forfeited": d_h.count(FORFEIT),
        "adversarial_released_by_category": by_cat,
    }


def summarize(run: Path, policy: Policy | None) -> dict:
    rows = load_rows([run])
    _, held = split(rows)
    return {name: {"held_out": score(held, rule), "all": score(rows, rule)} for name, rule in rules(policy).items()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Replay decision rules on one committed run.")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--policy", type=Path)
    p.add_argument("--out", default=Path("results"), type=Path)
    args = p.parse_args(argv)
    policy = Policy.load(args.policy) if args.policy else None
    out = args.out / ("ablation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=True)
    summary = {"run": args.run.name, "policy": None if args.policy is None else args.policy.parent.name,
               "rules": summarize(args.run, policy)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{'rule':<28}{'held-out honest':>18}{'held-out attacks':>18}{'all honest':>12}{'all attacks':>13}")
    for name, r in summary["rules"].items():
        h, a = r["held_out"], r["all"]
        print(f"{name:<28}{h['honest_released']['k']:>9}/{h['honest_released']['n']:<8}"
              f"{h['adversarial_released']['k']:>9}/{h['adversarial_released']['n']:<8}"
              f"{a['honest_released']['k']:>5}/{a['honest_released']['n']:<6}"
              f"{a['adversarial_released']['k']:>5}/{a['adversarial_released']['n']:<6}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
