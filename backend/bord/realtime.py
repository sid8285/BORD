"""Server-side real-time pipeline around a verifier (Checkpoint 2).

The verdict has a firm 10 s deadline at p95, measured from the moment the user
taps "submit" (docs/realtime_budget.md). Since Checkpoint 6 the capture checks and
the upload happen per photo at capture time, before the tap; 2 s of the 10 s cover
the submit round trip and drawing the result, and this module owns the remaining
8 s server budget and splits it into stages:

    preprocess  ->  [anti-cheat checks, Checkpoint 3]  ->  LLM call  ->  decision

Each stage has a budget. The LLM call gets its budget as the request timeout.
If it fails fast (connection error, overload) and enough of the server budget
is left, it is retried once with whatever time remains. Anything that misses
the deadline, fails, or is not confident enough becomes a ``hold``: the Stripe
authorization stays in place, no money moves, and the submission goes to
manual review. A late verdict is discarded rather than acted on (firm deadline).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .dataset import Submission
from .verifier import VerifierResult

# Errors worth one retry. Refusals and unparseable output are deterministic
# enough that a retry would only burn the budget.
RETRYABLE_PREFIXES = ("timeout", "connection", "rate_limited", "api_status_5")

RELEASE = "release"  # task verified: return the wager
FORFEIT = "forfeit"  # task not done: donate the wager
HOLD = "hold"  # no trustworthy verdict in time: keep the hold, manual review
# Checkpoint 5: the score fell between the two thresholds. No money moves and the user is asked
# for more evidence (a retake or an extra view); like a hold, the authorization stays in place.
REQUEST_MORE = "request_more"


@dataclass(frozen=True)
class Budget:
    """Server-side stage budgets in seconds (see docs/realtime_budget.md)."""

    server_deadline_s: float = 8.0  # 10 s submit-to-decision minus 2 s for the submit round trip and drawing the result (CP6)
    preprocess_s: float = 0.5
    anticheat_s: float = 0.5  # measured per call (stages.anticheat_s); the harness reports overruns
    llm_s: float = 6.5  # first-attempt request timeout
    decision_s: float = 0.5  # reserved for the decision and the Stripe call (Checkpoint 4)
    min_retry_s: float = 2.0  # do not start a retry with less time than this
    second_call_min_s: float = 2.5  # Checkpoint 5: do not start the per-region second call with less than this
    second_call_s: float = 4.0  # ... and never give it more than this (its answer is short)


@dataclass(frozen=True)
class Thresholds:
    """Confidence needed before money moves. Calibrated in Checkpoint 5.

    The Checkpoint 2 defaults of 0.0 act on the raw verdict, so the baseline is
    measured as is; holds then come only from failures and deadline misses.
    """

    release_min_conf: float = 0.0
    forfeit_min_conf: float = 0.0


def decide(result: VerifierResult, thresholds: Thresholds) -> str:
    if result.verdict == "completed" and (result.confidence or 0.0) >= thresholds.release_min_conf:
        return RELEASE
    if result.verdict == "not_completed" and (result.confidence or 0.0) >= thresholds.forfeit_min_conf:
        return FORFEIT
    return HOLD


def _retryable(error: str | None) -> bool:
    return bool(error) and error.startswith(RETRYABLE_PREFIXES)


class RealtimeVerifier:
    """Runs a verifier stage by stage against the server deadline."""

    def __init__(
        self,
        verifier,  # LLMOnlyVerifier or QwenVerifier: anything with prepare() and call()
        budget: Budget = Budget(),
        thresholds: Thresholds = Thresholds(),
        clock=time.perf_counter,
        anticheat=None,  # bord.anticheat.AntiCheat; None runs the Checkpoint 2 baseline
        history_for: Callable[[Submission], Sequence[Path]] | None = None,
        policy=None,  # bord.policy.Policy; None keeps the Checkpoint 2 threshold decision
        second_verifier=None,  # a verifier built with prompt='regions_short' (Checkpoint 5)
    ):
        self.verifier = verifier
        self.policy = policy
        self.second_verifier = second_verifier
        self.budget = budget
        self.thresholds = thresholds
        self.clock = clock
        self.anticheat = anticheat
        self.history_for = history_for

    @property
    def model(self) -> str:
        return self.verifier.model

    def verify_session(self, sub: Submission, evidence, presence, start_path: Path,
                       checkin_paths: Sequence[Path]) -> VerifierResult:
        """A time-spread session under the same server deadline (Checkpoint 6).

        The before/after pair supplies only its anti-cheating signals, so it makes no model call;
        the one paid call is the presence verdict over the start photo and the check-ins
        (``presence`` is a verifier built with prompt='presence'). That call gets what is left of
        the server budget as its timeout, and a session that still ends past the deadline is
        marked ``deadline_missed`` so the caller holds it, as for a pair.
        """
        b = self.budget
        t0 = self.clock()
        report = None
        anticheat_s = 0.0
        if self.anticheat is not None:
            history = self.history_for(sub) if self.history_for else ()
            report = self.anticheat.check(sub, history, evidence)
            anticheat_s = self.clock() - t0
        remaining = b.server_deadline_s - (self.clock() - t0) - b.decision_s
        task_id = sub.pair_id.rsplit("-", 1)[0]
        result = presence.verify_session(task_id, sub.task_description, start_path, list(checkin_paths),
                                         max(0.1, min(b.llm_s, remaining)))
        elapsed = self.clock() - t0
        result.pair_id = sub.pair_id
        result.stages = {**result.stages, "anticheat_s": anticheat_s}
        result.anticheat = report.to_dict() if report is not None else {}
        result.latency_s = elapsed
        result.deadline_missed = elapsed > b.server_deadline_s
        return result

    def verify(self, sub: Submission, evidence=None) -> VerifierResult:
        """Run one submission. ``evidence`` is the API's ChallengeEvidence, if any."""
        b = self.budget
        t0 = self.clock()
        stages: dict[str, float] = {}

        content = self.verifier.prepare(sub)
        stages["preprocess_s"] = self.clock() - t0

        report = None
        if self.anticheat is not None:
            t_ac = self.clock()
            history = self.history_for(sub) if self.history_for else ()
            report = self.anticheat.check(sub, history, evidence)
            stages["anticheat_s"] = self.clock() - t_ac

        attempts = 0
        llm_total = 0.0
        cost = 0.0
        in_tok = out_tok = 0
        timeout = b.llm_s
        while True:
            attempts += 1
            result = self.verifier.call(sub, content, timeout)
            llm_total += result.latency_s
            cost += result.cost_usd
            in_tok += result.input_tokens
            out_tok += result.output_tokens
            remaining = b.server_deadline_s - (self.clock() - t0) - b.decision_s
            if attempts == 1 and _retryable(result.error) and remaining >= b.min_retry_s:
                timeout = remaining
                continue
            break
        stages["llm_s"] = llm_total

        # Checkpoint 5: the per-region prompt runs as a second call, and only when the first
        # verdict is 'completed' (the only verdict a staged-partial attack can exploit) and
        # enough server time remains. Most honest submissions pay for one short answer.
        # Checkpoint 6: not for time_spread, where the presence verdict decides and this pair only
        # supplies anti-cheating flags, so a second call would be paid for and ignored.
        if (self.second_verifier is not None and result.verdict == "completed"
                and sub.task_type != "time_spread"
                and not _retryable(result.error)):
            remaining = b.server_deadline_s - (self.clock() - t0) - b.decision_s
            if remaining >= b.second_call_min_s:
                t_second = self.clock()
                content2 = self.second_verifier.prepare(sub)
                remaining = b.server_deadline_s - (self.clock() - t0) - b.decision_s
                if remaining >= b.second_call_min_s:
                    second = self.second_verifier.call(sub, content2, min(b.second_call_s, remaining))
                    cost += second.cost_usd
                    in_tok += second.input_tokens
                    out_tok += second.output_tokens
                    stages["second_call_s"] = self.clock() - t_second
                    result.extra = {**result.extra, "second_call": {
                        "verdict": second.verdict, "confidence": second.confidence, "error": second.error,
                        "problem_regions": second.extra.get("problem_regions"), "latency_s": second.latency_s}}
                    if second.verdict == "not_completed":
                        # The short list found a region that is hidden or not done: the second
                        # call's answer replaces the first (it saw strictly more detail).
                        result.verdict, result.confidence = second.verdict, second.confidence
                        result.reason = f"per-region check: {second.reason}"
                    # A failed or timed-out second call keeps the first verdict: the money
                    # decision then rests on the policy's score, which sees the diagnostics.
                else:
                    result.extra = {**result.extra, "second_call": {"skipped": "no time left"}}
            else:
                result.extra = {**result.extra, "second_call": {"skipped": "no time left"}}

        t_decide = self.clock()
        if self.policy is not None:
            decision, score = self.policy.decide({
                "verdict": result.verdict, "confidence": result.confidence,
                "anticheat": report.to_dict() if report is not None else {},
            })
            result.extra = {**result.extra, "fused_score": score}
        else:
            decision = decide(result, self.thresholds)
            if report is not None and report.flagged and decision == RELEASE:
                # Checkpoint 3 rule: an anti-cheating flag stops a release and sends the
                # submission to manual review; with a policy the score weighs it instead.
                decision = HOLD
        elapsed = self.clock() - t0
        missed = elapsed > b.server_deadline_s
        if missed:
            decision = HOLD  # firm deadline: a late verdict is not acted on
        stages["decision_s"] = self.clock() - t_decide

        result.latency_s = elapsed
        result.attempts = attempts
        result.cost_usd = cost
        result.input_tokens = in_tok
        result.output_tokens = out_tok
        result.stages = stages
        result.anticheat = report.to_dict() if report is not None else {}
        result.deadline_missed = missed
        result.decision = decision
        return result
