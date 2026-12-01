"""Tests for Checkpoint 6: app wiring of the CP5 settings, the new scene cuts and the reports."""

from imgutil import jpeg_bytes, smooth_scene

from bord.anticheat import AntiCheat, AntiCheatConfig
from bord.dataset import Submission
from bord.detector_compare import summarize as detector_summary
from bord.final_report import cost_breakdown
from bord.task_scene_calibrate import choose_cut


def _sub(tmp_path, task_type):
    path = tmp_path / "a.jpg"
    path.write_bytes(jpeg_bytes(smooth_scene(1)))
    return Submission(pair_id="x", set="honest", task_type=task_type, task_description="t", before_path=path,
                      after_path=path, label="completed", adversarial_category=None, base_pair_id=None,
                      capture_source="phone", before_captured_at="", after_captured_at="")


def _scene_flag(config, sub):
    return AntiCheat(config).check(sub).signal("scene_consistency").flagged


def test_too_similar_flag_is_off_by_default_and_single_scene_only(tmp_path):
    single = _sub(tmp_path, "single_scene")
    assert not _scene_flag(AntiCheatConfig(), single)
    assert _scene_flag(AntiCheatConfig(scene_max_score=0.95), single)
    assert not _scene_flag(AntiCheatConfig(scene_max_score=0.95), _sub(tmp_path, "multi_view"))


def test_cut_is_the_highest_within_the_flag_budget():
    fit = [{"task_id": str(i), "scores": [0.52]} for i in range(19)] + [{"task_id": "low", "scores": [0.22]}]
    assert choose_cut(fit, 0.05) == 0.5


def test_honest_cost_is_reported_apart_from_the_mix():
    honest = {"label": "completed", "adversarial_category": None, "cost_usd": 0.025,
              "extra": {"second_call": {"latency_s": 1.0}}}
    attack = {"label": "not_completed", "adversarial_category": "reused", "cost_usd": 0.012, "extra": {}}
    out = cost_breakdown([honest, attack, attack])
    assert out["honest_completed"] == 0.025 and out["all_rows"] < 0.02 and out["n_second_call"] == 1


def test_either_detector_counts_the_union():
    records = [{"group": "ai_edited", "scores": {"a": 0.9, "b": 0.1}},
               {"group": "ai_edited", "scores": {"a": 0.1, "b": 0.9}},
               {"group": "honest", "scores": {"a": 0.1, "b": 0.1}}]
    out = detector_summary(records, ["a", "b"], 0.5)
    assert out["a"]["detected"]["k"] == 1 and out["either"]["detected"]["k"] == 2


def test_app_uses_1024px_and_the_second_call_with_claude(tmp_path, monkeypatch):
    from bord.api import create_app

    monkeypatch.setenv("BORD_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.delenv("BORD_IMAGE_SIDE", raising=False)
    monkeypatch.delenv("BORD_SECOND_CALL", raising=False)
    app = create_app(upload_dir=tmp_path / "u", device_log=tmp_path / "d.jsonl")
    pipeline = app.state.bord.pipeline
    assert pipeline.verifier.max_image_side == 1024
    assert pipeline.second_verifier.prompt == "regions_short"
    assert pipeline.second_verifier.max_image_side == 1024
