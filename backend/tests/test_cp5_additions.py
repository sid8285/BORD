"""Tests for the Checkpoint 5 additions: the confidence policy and its calibration, the per-region
second call, time-spread retakes and presence decisions, the browser-check report, and the cost plan."""

import random
from types import SimpleNamespace

from imgutil import jpeg_bytes, smooth_scene

from bord import cost_plan
from bord.api import session_decision
from bord.browser_checks import HASH_MAX_DISTANCE, browser_report
from bord.dataset import Submission
from bord.imaging import file_dhash
from bord.latency_report import summarize
from bord.policy import Fusion, Policy, choose_thresholds, features, fit_fusion
from bord.realtime import FORFEIT, HOLD, RELEASE, REQUEST_MORE, Budget, RealtimeVerifier
from bord.task_checks import combine_decisions
from bord.tasks import TaskStore
from bord.verifier import PROMPTS, VerifierResult


def row(verdict, conf, flags=(), scene=0.8, label="completed", category=None):
    signals = [{"name": n, "flagged": True, "score": None, "detail": "", "diagnostic": False} for n in flags]
    signals.append({"name": "scene_consistency", "flagged": False, "score": scene, "detail": "", "diagnostic": False})
    return {"verdict": verdict, "confidence": conf, "label": label, "adversarial_category": category,
            "anticheat": {"flagged": bool(flags), "signals": signals}}


def test_features_signed_confidence_and_no_verdict():
    assert abs(features(row("completed", 0.9))["llm"] - 0.8) < 1e-9
    assert abs(features(row("not_completed", 0.8))["llm"] + 0.6) < 1e-9
    assert features(row("completed", 0.5))["llm"] == features(row("not_completed", 0.5))["llm"] == 0.0
    assert features({"verdict": None, "confidence": None}) is None


def test_policy_has_three_outcomes_and_a_flag_never_releases():
    policy = Policy(Fusion(), lower=0.2, upper=0.8)
    assert policy.decide(row("completed", 0.97))[0] == RELEASE
    assert policy.decide(row("not_completed", 0.97))[0] == FORFEIT
    assert policy.decide(row("completed", 0.55))[0] == REQUEST_MORE
    flagged = row("completed", 0.99)
    flagged["anticheat"]["flagged"] = True
    assert policy.decide(flagged)[0] == HOLD
    assert policy.decide({"verdict": None, "confidence": None})[0] == HOLD


def test_fit_and_thresholds_separate_clean_data_with_a_band_between():
    rng = random.Random(3)
    rows = []
    for _ in range(40):
        rows.append(row("completed", rng.uniform(0.85, 1.0)))
        rows.append(row("not_completed", rng.uniform(0.7, 1.0), label="not_completed", category="wrong_scene"))
    for _ in range(6):
        rows.append(row("completed", rng.uniform(0.8, 0.95), flags=("reuse",), category="reused"))
    fusion = fit_fusion(rows)
    assert fusion.weights["llm"] > 0 and fusion.weights["n_flags"] < 0
    chosen = choose_thresholds(rows, fusion, max_false_accept=0.0, max_false_reject=0.0)
    assert chosen["feasible"] and chosen["lower"] < chosen["upper"]
    policy = Policy(fusion, chosen["lower"], chosen["upper"])
    assert all(policy.decide(r)[0] != RELEASE for r in rows if r["adversarial_category"])


def test_policy_roundtrips_through_json(tmp_path):
    policy = Policy(Fusion(), 0.1, 0.9)
    policy.save(tmp_path / "p.json")
    assert Policy.load(tmp_path / "p.json").to_dict() == policy.to_dict()


def test_combine_decisions_request_more_only_without_failures():
    assert combine_decisions([RELEASE, REQUEST_MORE]) == REQUEST_MORE
    assert combine_decisions([REQUEST_MORE, HOLD]) == HOLD
    assert combine_decisions([REQUEST_MORE, FORFEIT]) == HOLD
    assert combine_decisions([RELEASE, RELEASE]) == RELEASE


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_checkin_too_early_says_when_to_retry_and_retake_replaces_inside_window():
    clock = Clock()
    s = TaskStore(clock=clock, rng=random.Random(1))
    task = s.create("u1", "study", "time_spread", 500, 7200, session_s=1800, n_checkins=3)
    s.activate(task.id, "h1")
    s.start_session(task.id, "u1")
    opens, closes = task.checkin_window(0)
    early = s.record_checkin(task.id, "u1", "c0", opens - 10, "p0")
    assert not early["ok"] and abs(early["retry_in_s"] - 10) < 0.2
    assert s.record_checkin(task.id, "u1", "c1", opens + 1, "p1")["ok"]
    assert not s.record_checkin(task.id, "u1", "c2", opens + 5, "p2")["ok"]
    again = s.record_checkin(task.id, "u1", "c3", opens + 5, "p3", retake=True)
    assert again["ok"] and again["retaken"] and task.checkins[0]["path"] == "p3"
    assert not s.record_checkin(task.id, "u1", "c4", closes + 1, "p4", retake=True)["ok"]


def test_request_more_returns_the_task_to_active_and_payment_failure_becomes_a_hold():
    clock = Clock()
    s = TaskStore(clock=clock, rng=random.Random(2))
    task = s.create("u1", "tidy", "single_scene", 500, 600)
    s.activate(task.id, "h1")
    s.begin_submit(task.id, "u1")
    task = s.settle(task.id, "request_more", "unsure")
    assert task.status == "active" and task.settled_at is None
    s.begin_submit(task.id, "u1")
    s.settle(task.id, "release", "ok")
    task = s.record_payment_failure(task.id, "stripe down")
    assert task.status == "held" and "stripe down" in task.reason


def test_session_decision():
    def res(verdict, conf):
        return SimpleNamespace(verdict=verdict, confidence=conf)

    assert session_decision(res(None, None), False) == HOLD
    assert session_decision(res("completed", 0.95), False) == RELEASE
    assert session_decision(res("completed", 0.95), True) == HOLD
    assert session_decision(res("completed", 0.5), False) == REQUEST_MORE
    assert session_decision(res("not_completed", 0.95), False) == FORFEIT
    assert session_decision(res("not_completed", 0.5), False) == REQUEST_MORE


def test_new_prompts_are_registered_with_grids_and_schemas():
    assert {"regions_short", "presence"} <= set(PROMPTS)
    system, schema = PROMPTS["regions_short"]
    assert "ONLY" in system and "problem_regions" in schema["properties"]
    assert "checkins" in PROMPTS["presence"][1]["properties"]


def test_browser_report_matches_hash_and_flags_a_different_photo(tmp_path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    a.write_bytes(jpeg_bytes(smooth_scene(1, (320, 240))))
    b.write_bytes(jpeg_bytes(smooth_scene(9, (320, 240))))
    claimed = format(file_dhash(a), "016x")
    ok = browser_report(a, claimed, 2.0, 400.0)
    assert ok["hash_ok"] and ok["live"] and ok["within_budget"]
    other = browser_report(b, claimed, 0.0, 1500.0)
    assert not other["live"] and not other["within_budget"]
    assert other["hash_distance"] > HASH_MAX_DISTANCE and not other["hash_ok"]
    assert browser_report(a, "", None, None) is None


class FakeVerifier:
    """prepare() and call() like LLMOnlyVerifier, with a scripted answer."""

    def __init__(self, verdict, confidence=0.9, latency=0.1, problem_regions=None):
        self.model = "fake"
        self.answer = (verdict, confidence, latency, problem_regions)
        self.calls = 0

    def prepare(self, sub):
        return []

    def call(self, sub, content, timeout):
        self.calls += 1
        verdict, conf, latency, problems = self.answer
        return VerifierResult(pair_id=sub.pair_id, verdict=verdict, confidence=conf, reason="r",
                              latency_s=latency, model="fake", cost_usd=0.01, extra={"problem_regions": problems})


def sub(tmp_path):
    p = tmp_path / "x.jpg"
    p.write_bytes(jpeg_bytes(smooth_scene(4, (160, 120))))
    return Submission("s1", "honest", "single_scene", "tidy", p, p, "completed", None, None, "browser", "", "")


def test_second_call_runs_only_after_completed_and_can_overturn_it(tmp_path):
    s = sub(tmp_path)
    first = FakeVerifier("completed")
    second = FakeVerifier("not_completed", 0.8, problem_regions=[{"cell": "A1", "problem": "not_visible", "note": "n"}])
    rt = RealtimeVerifier(first, budget=Budget(), second_verifier=second)
    out = rt.verify(s)
    assert second.calls == 1 and out.verdict == "not_completed" and out.decision == FORFEIT
    assert out.cost_usd == 0.02 and out.extra["second_call"]["problem_regions"]

    second2 = FakeVerifier("completed")
    out = RealtimeVerifier(FakeVerifier("not_completed"), second_verifier=second2).verify(s)
    assert second2.calls == 0 and out.decision == FORFEIT


def test_second_call_is_skipped_when_the_deadline_is_near(tmp_path):
    s = sub(tmp_path)
    ticks = iter([0.0, 0.0, 0.0, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5])
    second = FakeVerifier("not_completed")
    rt = RealtimeVerifier(FakeVerifier("completed"), second_verifier=second, clock=lambda: next(ticks, 7.5))
    out = rt.verify(s)
    assert second.calls == 0 and out.extra["second_call"]["skipped"]


def test_cost_plan_scales_image_tokens_by_area():
    tokens = {"n": 10, "input": 5200.0, "output": 100.0, "side": 1568}
    big = cost_plan.estimate("claude-opus-5-5", 1568, tokens)
    small = cost_plan.estimate("claude-opus-5-5", 768, tokens)
    assert abs(big["cost_usd"] - 0.0228) < 0.0005 and not big["under_budget"]
    assert small["cost_usd"] < big["cost_usd"] and small["under_budget"]
    assert cost_plan.estimate("claude-haiku-5-5", 1568, tokens)["under_budget"]


def test_latency_report_flags_p95_over_budget_and_small_samples():
    rows = [{"checks_ms": 300, "upload_ms": 400 + i, "verdict_ms": 6000 + 100 * i, "connection": "4g"} for i in range(25)]
    summary = summarize(rows)
    assert summary["overall"]["verdict_ms"]["p95_within_budget"] and summary["overall"]["verdict_ms"]["enough_reports"]
    assert "25 phone submissions" in summary["assumption_note"]
    assert not summarize(rows[:5])["overall"]["verdict_ms"]["enough_reports"]


def test_an_unsure_not_completed_never_forfeits_under_the_default_prior():
    policy = Policy(Fusion(), lower=0.2, upper=0.8)
    assert policy.decide(row("not_completed", 0.5))[0] == REQUEST_MORE
    assert policy.decide(row("not_completed", 0.55))[0] == REQUEST_MORE


def test_overlapping_scores_keep_both_targets_and_put_the_overlap_in_the_band():
    rng = random.Random(5)
    rows = [row("completed", rng.uniform(0.6, 1.0)) for _ in range(30)]
    rows += [row("completed", rng.uniform(0.5, 0.8), label="not_completed", category="staged_partial") for _ in range(30)]
    fusion = fit_fusion(rows)
    chosen = choose_thresholds(rows, fusion, max_false_accept=0.05, max_false_reject=0.05)
    assert not chosen["separated"] and chosen["lower"] < chosen["upper"]
    assert chosen["false_accept_at_upper"]["rate"] <= 0.05
    assert chosen["false_reject_at_lower"]["rate"] <= 0.05


def test_ablation_rules_count_what_each_signal_adds():
    from bord.ablation import rules, score

    honest = row("completed", 0.9)
    reused = row("completed", 0.9, flags=("reuse",), category="reused")
    reused["anticheat"]["signals"][0]["name"] = "reuse"
    staged = row("completed", 0.9, category="staged_partial")
    r = rules(None)
    assert score([honest, reused, staged], r["llm_only"])["adversarial_released"]["k"] == 2
    assert score([honest, reused, staged], r["llm_plus_flags"])["adversarial_released"]["k"] == 1
    assert score([honest, reused, staged], r["without_reuse"])["adversarial_released"]["k"] == 2
    assert score([honest, reused, staged], r["llm_plus_flags"])["honest_released"]["k"] == 1
