"""Confidence policy (Checkpoint 5): fuse the verifier signals into one score and apply two thresholds.

Until Checkpoint 4 the decision was the raw verdict, and every anti-cheating flag could only turn
a release into a hold. This module replaces that with a calibrated score::

    score  = P(the task was really completed)  in [0, 1]
    score >= upper  -> release         (wager returned)
    score <= lower  -> forfeit         (wager donated)
    otherwise       -> request_more    (no money moves; the user is asked for more evidence)

The score is a logistic combination of the signals the pipeline already logs in every
``predictions.jsonl`` row (``verdict``, ``confidence``, ``anticheat.signals``). ``fit_fusion``
learns the weights from labelled rows (honest completed pairs against adversarial and
not-completed ones); ``choose_thresholds`` picks ``lower`` and ``upper`` from the measured
false-accept and false-reject curves, with 95% Wilson intervals (bord.evaluate.wilson_interval).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .realtime import FORFEIT, HOLD, RELEASE, REQUEST_MORE

# Hard signals: a flag here is evidence of an attack, not a style difference.
FLAG_SIGNALS = ("challenge", "stamp", "server_timestamps", "reuse", "scene_consistency", "ai_image",
                "browser_checks")
# Diagnostic signals carry a numeric score used as a soft feature (never as a gate).
SOFT_SIGNALS = ("regions",)

FEATURES = ("bias", "llm", "n_flags", "scene_score", "regions_score", "region_flag", "ai_score")


def _signals(row: dict) -> dict[str, dict]:
    return {s["name"]: s for s in (row.get("anticheat") or {}).get("signals", [])}


def features(row: dict) -> dict[str, float] | None:
    """Feature vector of one prediction row, or None when the model gave no verdict.

    ``llm`` is the model's belief that the task was done, rescaled to [-1, 1]: the prompt asks for
    the confidence that the *verdict* is correct, so P(completed) is c for "completed" and 1 - c
    for "not completed", and ``llm = 2 * P(completed) - 1``. An unsure answer (c = 0.5) of either
    verdict sits at 0, a confident "completed" at +1 and a confident "not completed" at -1.
    """
    verdict, conf = row.get("verdict"), row.get("confidence")
    if verdict is None or conf is None:
        return None
    sig = _signals(row)
    n_flags = sum(1 for n in FLAG_SIGNALS if (sig.get(n) or {}).get("flagged"))
    scene = (sig.get("scene_consistency") or {}).get("score")
    regions = sig.get("regions") or {}
    ai = (sig.get("ai_image") or {}).get("score")
    return {
        "bias": 1.0,
        "llm": (2.0 * float(conf) - 1.0) if verdict == "completed" else (1.0 - 2.0 * float(conf)),
        "n_flags": float(n_flags),
        "scene_score": 0.0 if scene is None else float(scene) - 0.5,  # centred on a neutral similarity
        "regions_score": float(regions.get("score") or 0.0),
        "region_flag": 1.0 if regions.get("flagged") else 0.0,
        "ai_score": 0.0 if ai is None else float(ai),
    }


@dataclass
class Fusion:
    """Logistic weights over FEATURES. The defaults are a hand-set prior (the model dominates,
    each hard flag costs about as much as a confident verdict gains); ``fit_fusion`` replaces them."""

    weights: dict[str, float] = field(default_factory=lambda: {
        "bias": 0.0, "llm": 4.0, "n_flags": -3.0, "scene_score": 1.5,
        "regions_score": -1.0, "region_flag": -0.5, "ai_score": -1.0,
    })

    def score(self, row: dict) -> float | None:
        f = features(row)
        if f is None:
            return None
        z = sum(self.weights.get(k, 0.0) * v for k, v in f.items())
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def to_dict(self) -> dict:
        return {"weights": self.weights}

    @classmethod
    def from_dict(cls, d: dict) -> "Fusion":
        return cls(weights=dict(d["weights"]))


@dataclass(frozen=True)
class Policy:
    """Two thresholds on the fused score. ``lower < upper``; the band between them asks for more evidence."""

    fusion: Fusion
    lower: float = 0.15
    upper: float = 0.85

    def __post_init__(self):
        if not 0.0 <= self.lower <= self.upper <= 1.0:
            raise ValueError(f"need 0 <= lower <= upper <= 1, got {self.lower}, {self.upper}")

    def decide(self, row: dict) -> tuple[str, float | None]:
        """(decision, score). No verdict (timeout, refusal) or a hard anti-cheating flag on a
        would-be release is a hold, as before: a flag never forfeits by itself."""
        score = self.fusion.score(row)
        if score is None:
            return HOLD, None
        if score >= self.upper:
            flagged = (row.get("anticheat") or {}).get("flagged")
            return (HOLD if flagged else RELEASE), score
        if score <= self.lower:
            return FORFEIT, score
        return REQUEST_MORE, score

    def to_dict(self) -> dict:
        return {"fusion": self.fusion.to_dict(), "lower": self.lower, "upper": self.upper}

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        return cls(Fusion.from_dict(d["fusion"]), d["lower"], d["upper"])

    @classmethod
    def load(cls, path: Path) -> "Policy":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def result_row(result) -> dict:
    """A VerifierResult as the dict ``features`` reads (same shape as a predictions.jsonl line)."""
    return {"verdict": result.verdict, "confidence": result.confidence, "anticheat": result.anticheat}


# --- fitting ---------------------------------------------------------------------------------


def is_positive(row: dict) -> bool:
    """Ground truth: the task was really done. Adversarial rows and not-completed labels are negatives."""
    return row.get("label") == "completed" and not row.get("adversarial_category")


def fit_fusion(rows: Iterable[dict], epochs: int = 800, lr: float = 0.3, l2: float = 0.01) -> Fusion:
    """Batch gradient descent for an L2-regularised logistic regression (no numpy needed).

    Rows without a verdict are skipped: they are holds whatever the weights are.
    """
    data = [(features(r), 1.0 if is_positive(r) else 0.0) for r in rows]
    data = [(f, y) for f, y in data if f is not None]
    if not data:
        raise ValueError("no rows with a verdict to fit")
    w = {k: 0.0 for k in FEATURES}
    n = len(data)
    for _ in range(epochs):
        grad = {k: 0.0 for k in FEATURES}
        for f, y in data:
            z = sum(w[k] * f[k] for k in FEATURES)
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            for k in FEATURES:
                grad[k] += (p - y) * f[k]
        for k in FEATURES:
            reg = 0.0 if k == "bias" else l2 * w[k]
            w[k] -= lr * (grad[k] / n + reg)
    return Fusion(weights=w)


# --- thresholds from the measured curves ------------------------------------------------------


def _prop(k: int, n: int) -> dict:
    from .evaluate import wilson_interval  # lazy: bord.evaluate imports this module

    return {"k": k, "n": n, "rate": (k / n if n else None), "ci95": wilson_interval(k, n)}


def curves(rows: Sequence[dict], fusion: Fusion, steps: int = 101) -> list[dict]:
    """For every cut-off t: the false-accept rate (negatives scored >= t, would be released) and
    the false-reject rate (positives scored <= t, would be forfeited)."""
    scored = [(fusion.score(r), is_positive(r)) for r in rows]
    scored = [(s, y) for s, y in scored if s is not None]
    pos = [s for s, y in scored if y]
    neg = [s for s, y in scored if not y]
    out = []
    for i in range(steps):
        t = i / (steps - 1)
        out.append({
            "t": round(t, 4),
            "false_accept": _prop(sum(s >= t for s in neg), len(neg)),
            "false_reject": _prop(sum(s <= t for s in pos), len(pos)),
        })
    return out


def choose_thresholds(
    rows: Sequence[dict],
    fusion: Fusion,
    max_false_accept: float = 0.05,
    max_false_reject: float = 0.05,
) -> dict:
    """Pick the two cut-offs from the false-accept / false-reject curves.

    ``u`` is the lowest cut-off whose false-accept point rate is at most ``max_false_accept`` (a
    wager is only returned at or above it); ``l`` is the highest cut-off whose false-reject rate is
    at most ``max_false_reject`` (a wager is only forfeited at or below it). Both always exist (at
    t = 1 nothing is released, at t = 0 nothing is forfeited), so both targets are always met on
    the fitting rows; what varies is how many submissions fall in between and are asked for more
    evidence.

    - ``l < u``: the classes overlap. ``lower = l``, ``upper = u``, and the band between them is
      the request-more-evidence zone.
    - ``l >= u``: the classes are separated on these rows by a gap with no row in it. The gap
      itself becomes the band (``lower = u``, ``upper = l``), so a new submission that scores in
      the gap is asked for more evidence instead of being decided on a margin never observed.

    ``separated`` reports which case it was. (The course branch treated ``l >= u`` as infeasible
    and collapsed the band, which is backwards: that is the easy case.)"""
    cs = curves(rows, fusion)
    u = next((c["t"] for c in cs if (c["false_accept"]["rate"] or 0.0) <= max_false_accept), 1.0)
    l = next((c["t"] for c in reversed(cs) if (c["false_reject"]["rate"] or 0.0) <= max_false_reject), 0.0)
    separated = l >= u
    lower, upper = (u, l) if separated else (l, u)
    at_upper = next(c for c in cs if c["t"] == upper)
    at_lower = next(c for c in cs if c["t"] == lower)
    return {
        "lower": lower, "upper": upper, "feasible": True, "separated": separated,
        "targets": {"max_false_accept": max_false_accept, "max_false_reject": max_false_reject},
        "false_accept_at_upper": at_upper["false_accept"],
        "false_reject_at_lower": at_lower["false_reject"],
    }


def evaluate_policy(rows: Sequence[dict], policy: Policy) -> dict:
    """Counts of each decision for positives and negatives under a policy, with 95% intervals."""
    out = {"positives": {}, "negatives": {}}
    pos = [r for r in rows if is_positive(r)]
    neg = [r for r in rows if not is_positive(r)]
    for name, subset in (("positives", pos), ("negatives", neg)):
        decisions = [policy.decide(r)[0] for r in subset]
        out[name] = {d: _prop(decisions.count(d), len(subset)) for d in (RELEASE, FORFEIT, REQUEST_MORE, HOLD)}
    return out


def asdict_policy(policy: Policy) -> dict:
    return asdict(policy)
