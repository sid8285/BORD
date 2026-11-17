"""Plan the cost fix for Assumption 2 (Checkpoint 5): under $0.02 per two-photo call.

Checkpoint 4 measured a mean $0.0223 per default call (about 5,200 input tokens at a 1568 px long
side with Claude Opus 5.5) and $0.0280 per per-region call. Image tokens scale with pixel area, so
two cheap levers exist: fewer pixels (``--max-image-side``) and a smaller Claude model
(PRICES_PER_MTOK). This tool turns a committed run's measured tokens into a table of what each
combination should cost, so the combinations worth a paid run are chosen from data::

    python -m bord.cost_plan --run ../results/20261026T022525Z_claude-opus-5-5_anticheat

The estimate is a plan, not a result: it assumes input tokens = text overhead + image tokens that
scale with (side / measured side)^2, and output tokens unchanged. The paid re-run with
``--max-image-side`` and ``--model`` is what Assumption 2 will cite.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .verifier import MAX_IMAGE_SIDE, PRICES_PER_MTOK

MAX_COST_USD = 0.02
TEXT_OVERHEAD_TOKENS = 350  # system prompt + task text + labels; the rest of the input is images
SIDES = (1568, 1280, 1024, 768, 640)


def measured_tokens(run: Path) -> dict:
    """Mean input and output tokens over the calls of a run that reached the model."""
    rows = [json.loads(line) for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("input_tokens")]
    if not rows:
        raise ValueError(f"{run} has no calls with token counts")
    side = json.loads((run / "summary.json").read_text(encoding="utf-8")).get("run", {}).get("max_image_side", MAX_IMAGE_SIDE)
    return {
        "n": len(rows),
        "input": sum(r["input_tokens"] for r in rows) / len(rows),
        "output": sum(r["output_tokens"] for r in rows) / len(rows),
        "side": side,
    }


def estimate(model: str, side: int, tokens: dict) -> dict:
    image_tokens = max(0.0, tokens["input"] - TEXT_OVERHEAD_TOKENS) * (side / tokens["side"]) ** 2
    in_tok = TEXT_OVERHEAD_TOKENS + image_tokens
    in_price, out_price = PRICES_PER_MTOK[model]
    cost = (in_tok * in_price + tokens["output"] * out_price) / 1_000_000
    return {"model": model, "side": side, "input_tokens": round(in_tok), "cost_usd": round(cost, 5),
            "under_budget": cost < MAX_COST_USD}


def plan(tokens: dict) -> list[dict]:
    return [estimate(m, s, tokens) for m in PRICES_PER_MTOK for s in SIDES]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Estimate per-call cost by model and image size from a committed run.")
    p.add_argument("--run", required=True, type=Path, help="results/<run_id> folder with predictions.jsonl")
    args = p.parse_args(argv)
    tokens = measured_tokens(args.run)
    print(f"measured over {tokens['n']} calls: {tokens['input']:.0f} input and {tokens['output']:.0f} output tokens "
          f"at {tokens['side']} px")
    print(f"{'model':<20}{'side':>6}{'input tok':>11}{'$/call':>10}  under ${MAX_COST_USD}")
    for row in plan(tokens):
        print(f"{row['model']:<20}{row['side']:>6}{row['input_tokens']:>11}{row['cost_usd']:>10.4f}  "
              f"{'yes' if row['under_budget'] else 'no'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
