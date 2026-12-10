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


def test_app_uses_1024px_and_the_second_call_only_when_asked(tmp_path, monkeypatch):
    from bord.api import create_app

    monkeypatch.setenv("BORD_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.delenv("BORD_IMAGE_SIDE", raising=False)
    monkeypatch.delenv("BORD_SECOND_CALL", raising=False)
    app = create_app(upload_dir=tmp_path / "u", device_log=tmp_path / "d.jsonl")
    assert app.state.bord.pipeline.verifier.max_image_side == 1024
    assert app.state.bord.pipeline.second_verifier is None  # Checkpoint 6: off by default
    monkeypatch.setenv("BORD_SECOND_CALL", "1")
    app = create_app(upload_dir=tmp_path / "u", device_log=tmp_path / "d.jsonl")
    pipeline = app.state.bord.pipeline
    assert pipeline.second_verifier.prompt == "regions_short"
    assert pipeline.second_verifier.max_image_side == 1024


def test_presence_call_also_uses_1024px_and_settings_are_reported(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from bord.api import create_app

    monkeypatch.setenv("BORD_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.delenv("BORD_IMAGE_SIDE", raising=False)
    monkeypatch.delenv("BORD_SECOND_CALL", raising=False)
    app = create_app(upload_dir=tmp_path / "u", device_log=tmp_path / "d.jsonl")
    assert app.state.bord.presence.max_image_side == 1024
    client = TestClient(app)
    settings = client.get("/api/health").json()["settings"]
    assert settings["image_side"] == 1024 and settings["second_call"] is False
    assert settings["presence_image_side"] == 1024
    client.post("/api/latency-reports", json={"verdict_ms": 5000, "upload_ms": 900,
                                              "upload_photo_max_ms": 500, "photos": 2})
    import json
    line = json.loads((tmp_path / "latency_reports.jsonl").read_text().splitlines()[-1])
    assert line["server"]["image_side"] == 1024 and line["photos"] == 2


def test_second_call_can_be_turned_off(tmp_path, monkeypatch):
    from bord.api import create_app

    monkeypatch.setenv("BORD_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.setenv("BORD_SECOND_CALL", "0")
    app = create_app(upload_dir=tmp_path / "u", device_log=tmp_path / "d.jsonl")
    assert app.state.bord.pipeline.second_verifier is None
    assert app.state.bord.settings()["second_call"] is False


def test_latency_report_groups_by_setting():
    from bord.latency_report import summarize

    rows = [{"verdict_ms": 5000, "upload_ms": 800},
            {"verdict_ms": 6000, "upload_ms": 900, "upload_photo_max_ms": 450,
             "server": {"image_side": 1024, "second_call": False}}]
    out = summarize(rows)
    assert set(out["by_setting"]) == {"not recorded (before Checkpoint 6)", "1024px, second call off"}
    assert out["overall"]["upload_photo_max_ms"]["n"] == 1


def test_second_call_value_counts_only_unflagged_overturns():
    from bord.second_call_value import analyse

    def row(pid, cat, label, second, flagged, cost=0.02):
        return {"pair_id": pid, "adversarial_category": cat, "label": label, "cost_usd": cost,
                "decision": "release", "anticheat": {"flagged": flagged},
                "extra": {"second_call": second} if second else {}, "stages": {}}

    rows = [row("a", "staged_partial", "not_completed", {"verdict": "not_completed"}, False),
            row("b", "staged_partial", "not_completed", {"verdict": "not_completed"}, True),
            row("c", None, "completed", {"verdict": None, "error": "timeout"}, False),
            row("d", None, "completed", None, False, cost=0.01)]
    out = analyse(rows)
    assert out["overturned"]["n"] == 2
    assert out["overturned_and_not_already_flagged"]["pair_ids"] == ["a"]
    assert out["second_call_timeouts"]["n"] == 1
    assert abs(out["cost_usd"]["honest_completed_mean"] - 0.015) < 1e-9


def test_app_uses_the_fixed_checkpoint6_cuts(monkeypatch):
    from bord.api import create_app

    monkeypatch.delenv("BORD_TASK_SCENE_MIN", raising=False)
    monkeypatch.delenv("BORD_SCENE_MAX", raising=False)
    from bord.api import _env_anticheat
    cfg = _env_anticheat().config
    assert cfg.task_scene_min == 0.35 and cfg.scene_max_score == 0.95
    monkeypatch.setenv("BORD_SCENE_MAX", "off")
    assert _env_anticheat().config.scene_max_score is None


def test_replay_cuts_holds_only_too_similar_releases():
    from bord.replay_cuts import replay

    def row(pid, decision):
        return {"pair_id": pid, "decision": decision, "extra": {},
                "anticheat": {"flagged": False, "flagged_by": [],
                              "signals": [{"name": "scene_consistency", "flagged": False, "detail": "x"}]}}

    out = replay([row("a", "release"), row("b", "release"), row("c", "forfeit")],
                 {"a": 0.97, "b": 0.90, "c": 0.99}, 0.95)
    assert [r["decision"] for r in out] == ["hold", "release", "forfeit"]
    assert out[0]["anticheat"]["flagged_by"] == ["scene_consistency"]


def test_a6_live_counts_app_decisions_per_type():
    from bord.a6_live import summarize

    rows = [{"task_id": "a", "task_type": "multi_view", "app": {"decision": "release"}},
            {"task_id": "b", "task_type": "multi_view", "app": {"decision": "hold", "reason": "x"}},
            {"task_id": "c", "task_type": "time_spread", "app": {"decision": "release"}}]
    out = summarize(rows)
    assert out["multi_view"]["false_hold"]["k"] == 1 and out["multi_view"]["false_hold"]["n"] == 2
    assert out["multi_view"]["not_released"][0]["task_id"] == "b"
    assert out["time_spread"]["false_hold"]["k"] == 0


def test_live_run_without_a_key_stops_with_the_readme_message(tmp_path, monkeypatch):
    import pytest
    from bord.verifier import require_api_key
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="set ANTHROPIC_API_KEY"):
        require_api_key(env_file=tmp_path / "missing.env")
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=        # empty, as in .env.example\n")
    with pytest.raises(SystemExit, match="set ANTHROPIC_API_KEY"):
        require_api_key(env_file=env)
    env.write_text("STRIPE_SECRET_KEY=x\nANTHROPIC_API_KEY=sk-ant-test  # comment\n")
    require_api_key(env_file=env)
    import os
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-test"
