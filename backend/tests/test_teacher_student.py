"""Tests for Claude Code Opus 5.5 provider, StudentPolicy, and Agent-as-Teacher loop."""
from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from studio import author_providers, claude_provider, storage, teacher_student
from studio.adapters.simulation import default_waypoints, record
from studio.schemas import Scene
from studio.student_policy import PolicyTrainConfig, load_checkpoint, save_checkpoint, train_student_policy


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    monkeypatch.setattr(
        author_providers,
        "codex_status",
        lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"},
    )
    monkeypatch.setattr(
        claude_provider,
        "claude_status",
        lambda: {"id": "claude", "name": "Claude Code (Opus 5.5 · high)", "model": "claude-opus-5-5", "effort": "high", "configured": True, "message": "Test fixture"},
    )
    monkeypatch.setattr(
        teacher_student,
        "claude_status",
        lambda: {"id": "claude", "name": "Claude Code (Opus 5.5 · high)", "model": "claude-opus-5-5", "effort": "high", "configured": True, "message": "Test fixture"},
    )
    from studio.main import app
    with TestClient(app) as c:
        yield c


def test_student_policy_trains_saves_loads_and_predicts_chunks(tmp_path):
    episodes = []
    for dx in (-0.06, 0.0, 0.06):
        sc = Scene(seed=10, cube_x=-0.22 + dx, cube_y=-0.08, variation=0.0)
        episodes.append(record(sc, default_waypoints(sc)))
    cfg = PolicyTrainConfig(epochs=25, hidden_dim=64, num_blocks=1, chunk_size=4, execute_steps=4, obs_noise_std=0.001)
    policy, metrics = train_student_policy(episodes, cfg)
    assert metrics["gradient_updates"] > 0
    assert metrics["val_pos_rmse_cm"] < 5.0
    assert metrics["val_gripper_accuracy"] > 0.7

    ckpt_dir = save_checkpoint(tmp_path / "ckpt", policy, {"policy_id": "test123", "paradigm": "fine-tuned", "fixed_weights": False})
    reloaded, manifest = load_checkpoint(ckpt_dir)
    assert reloaded.weight_sha256() == policy.weight_sha256()
    assert manifest["paradigm"] == "fine-tuned"
    assert manifest["fixed_weights"] is False

    frame0 = episodes[0]["frames"][0]
    chunk = reloaded.predict_chunk(frame0, None, [0.28, 0.05, 0.07])
    assert len(chunk) == 4
    assert all(k in chunk[0] for k in ("x", "y", "z", "gripper", "closed"))


def test_teacher_student_loop_improves_student_over_single_demo_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    scene = Scene(seed=42, variation=0.10)
    run_rec = storage.save("teacher_student_run", {
        "name": "Unit test teacher-student",
        "scene": scene.model_dump(),
        "task_id": None,
        "max_iterations": 1,
        "dev_episodes": 4,
        "holdout_episodes": 6,
        "target_dev_pass_rate": 0.95,
        "eval_horizon_steps": 180,
        "status": "queued",
        "teacher_model": "claude-opus-5-5",
        "teacher_effort": "high",
        "dev_seeds": [20000, 20001, 20002, 20003],
        "holdout_seeds": [30000, 30001, 30002, 30003, 30004, 30005],
        "stress_start_seed": 31000,
        "baselines": None,
        "iterations": [],
        "best_policy_id": None,
        "message": "queued",
    })
    seen_briefs = []

    def fake_opus_planner(brief):
        seen_briefs.append(brief)
        # Ensure zero holdout leakage into teacher prompt!
        assert "30000" not in str(brief)
        return {
            "hypothesis": "Stratified 2D workspace grid with eef_delta action chunking closes spatial coverage gap.",
            "num_synthetic_episodes": 20,
            "sampling_strategy": "stratified_grid",
            "clearance_range": [0.18, 0.22],
            "friction_range": [0.5, 1.3],
            "grasp_z_offset_m": 0.0,
            "release_z_m": 0.068,
            "approach_speed_scale": 1.1,
            "dagger_rollouts": 4,
            "keep_previous_dataset": True,
            "train_config": {
                "action_space": "eef_delta",
                "hidden_dim": 96,
                "num_blocks": 2,
                "chunk_size": 4,
                "execute_steps": 2,
                "epochs": 80,
                "batch_size": 128,
                "learning_rate": 0.004,
                "weight_decay": 0.0001,
                "obs_noise_std": 0.002,
                "gripper_loss_weight": 0.4,
                "seed": 11,
            },
        }, {"model": "claude-opus-5-5", "effort": "high"}

    result = teacher_student.run_teacher_student_loop(run_rec["id"], threading.Event(), planner_fn=fake_opus_planner)
    assert result["status"] == "completed", result
    for policy in storage.all_records("student_policy"):
        assert policy["dataset_sha256"]
        assert policy["evaluation_split"] == {
            "dev_seeds": result["dev_seeds"], "holdout_seeds": result["holdout_seeds"],
        }
    assert len(seen_briefs) == 1
    assert len(result["iterations"]) == 2
    iter0_rate = result["iterations"][0]["holdout"]["pass_rate"]
    iter1_rate = result["iterations"][1]["holdout"]["pass_rate"]
    assert iter1_rate > iter0_rate, (iter0_rate, iter1_rate)
    assert teacher_student.active_policy_file().is_file()


def test_teacher_student_api_status_and_policy_download(client):
    st = client.get("/api/teacher-student/status")
    assert st.status_code == 200
    assert st.json()["claude"]["model"] == "claude-opus-5-5"
    assert st.json()["claude"]["effort"] == "high"
    assert client.get("/api/teacher-student/runs").status_code == 200
    assert client.get("/api/teacher-student/policies").status_code == 200


# ---------------------------------------------------------------------------
# Cancel, activation and error recording on fixture runs
# ---------------------------------------------------------------------------

def _queued_fixture_run(**overrides):
    scene = Scene(seed=42, variation=0.10)
    return storage.save("teacher_student_run", {
        "name": "Unit test fixture run",
        "scene": scene.model_dump(),
        "task_id": None,
        "max_iterations": 2,
        "dev_episodes": 2,
        "holdout_episodes": 4,
        "target_dev_pass_rate": 0.95,
        "eval_horizon_steps": 120,
        "status": "queued",
        "teacher_model": "claude-opus-5-5",
        "teacher_effort": "high",
        "dev_seeds": [20000, 20001],
        "holdout_seeds": [30000, 30001, 30002, 30003],
        "stress_start_seed": 31000,
        "baselines": None,
        "iterations": [],
        "best_policy_id": None,
        "message": "queued",
        **overrides,
    })


def test_cancel_before_start_runs_nothing_and_activates_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    run = _queued_fixture_run()
    event = threading.Event()
    event.set()
    called = []
    result = teacher_student.run_teacher_student_loop(run["id"], event, planner_fn=lambda brief: called.append(brief))
    assert result["status"] == "cancelled", result
    assert "error" not in result and "finished_at" in result
    assert called == [] and result["iterations"] == []
    assert storage.all_records("student_policy") == []
    assert not teacher_student.active_policy_file().exists()


@pytest.mark.parametrize("how", ["claude_turn_cancelled", "plan_returned_after_cancel"])
def test_cancel_during_planner_call_ends_cancelled_without_activation(tmp_path, monkeypatch, how):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    run = _queued_fixture_run()
    event = threading.Event()
    calls = []

    def planner(brief):
        calls.append(brief)
        event.set()
        if how == "claude_turn_cancelled":
            # What ClaudeCodeSession raises when the event is set during a turn.
            raise claude_provider.ClaudeCancelled("Claude Opus 5.5 run was cancelled.")
        return {"hypothesis": "A valid plan that arrives after the cancel request."}, {"model": "claude-opus-5-5", "effort": "high"}

    result = teacher_student.run_teacher_student_loop(run["id"], event, planner_fn=planner)
    assert result["status"] == "cancelled", result          # not "failed", and not "completed"
    assert "error" not in result and "error_type" not in result
    assert len(calls) == 1
    assert len(result["iterations"]) == 1                    # the 1-demo baseline finished and is kept; no iteration 1
    assert result["best_policy_id"] == result["iterations"][0]["policy_id"]
    assert len(storage.all_records("student_policy")) == 1
    assert not teacher_student.active_policy_file().exists()
    assert run["id"] not in teacher_student._cancelled


def test_failed_run_records_error_type_and_activates_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    run = _queued_fixture_run()

    def planner(brief):
        raise RuntimeError("/host/path/secret detail")

    result = teacher_student.run_teacher_student_loop(run["id"], threading.Event(), planner_fn=planner)
    assert result["status"] == "failed"
    assert result["error_type"] == "RuntimeError"
    assert result["error"] == "RuntimeError: Teacher-student run failed."
    assert not teacher_student.active_policy_file().exists()

    # A parse error from Claude Code stays a ClaudeTeacherError (a failure), distinct from a cancel.
    assert issubclass(claude_provider.ClaudeCancelled, claude_provider.ClaudeTeacherError)
    parse_run = _queued_fixture_run()

    def parse_error(brief):
        raise claude_provider.ClaudeTeacherError("Could not parse response from Claude Code.")

    parsed = teacher_student.run_teacher_student_loop(parse_run["id"], threading.Event(), planner_fn=parse_error)
    assert parsed["status"] == "failed" and parsed["error_type"] == "ClaudeTeacherError"
    assert parsed["error"] == "Could not parse response from Claude Code."


def test_claude_session_raises_cancelled_when_the_event_is_already_set(tmp_path):
    session = claude_provider.ClaudeCodeSession(tmp_path, "system", {})
    event = threading.Event()
    event.set()
    with pytest.raises(claude_provider.ClaudeCancelled):
        session._exec_cli("prompt", event=event)
    assert list(tmp_path.iterdir()) == []                    # no process was started and nothing was written


def test_activation_writes_the_active_file_atomically_and_refuses_unservable_policies(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    folder = teacher_student.policies_root() / "ckpt"
    folder.mkdir()
    (folder / "manifest.json").write_text("{}", encoding="utf-8")
    servable = storage.save("student_policy", {"name": "fixture policy", "checkpoint_dir": str(folder), "policy_sha256": "abc"})
    blocked = storage.save("student_policy", {"name": "code-scene policy", "checkpoint_dir": str(folder), "policy_sha256": "def",
                                              "kind": "code_scene", "servable": False})

    with pytest.raises(ValueError, match="cannot be served"):
        teacher_student.activate_policy(blocked["id"])
    assert not teacher_student.active_policy_file().exists()

    payload = teacher_student.activate_policy(servable["id"])
    assert payload["policy_id"] == servable["id"]
    import json
    assert json.loads(teacher_student.active_policy_file().read_text())["policy_sha256"] == "abc"
    assert sorted(p.name for p in teacher_student.policies_root().iterdir()) == ["active.json", "ckpt"]   # no temporary file left


def test_fixture_summary_is_worded_from_the_measured_rates():
    summary = teacher_student._fixture_summary
    gain = summary(2, "claude-opus-5-5", 0.25, 0.75, 0.5)
    assert gain == ("Completed 2 Opus 5.5 teacher iteration(s). Frozen holdout pass rate went from 25% (iter 0) "
                    "to 75% (best checkpoint), above the 50% Replay baseline.")
    # The best checkpoint matched replay: the message must not read as a win over it.
    matched = summary(3, "claude-opus-5-5", 0.0, 0.9, 0.9)
    assert "went from 0% (iter 0) to 90% (best checkpoint), the same as the 90% Replay baseline." in matched
    flat = summary(1, "default-plan", 0.5, 0.5, 0.75)
    assert flat == ("Completed 1 teacher iteration(s). No gain on the frozen holdout: 50% at iter 0 and 50% for the best checkpoint, "
                    "below the 75% Replay baseline.")
    lower = summary(1, "default-plan", 0.5, 0.25, 0.25)
    assert "Frozen holdout pass rate is lower for the best checkpoint: 50% at iter 0 and 25%" in lower
    for text in (gain, matched, flat, lower):
        assert "improved" not in text


def test_completed_run_does_not_activate_when_another_server_changed_its_record(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    run = _queued_fixture_run(max_iterations=1)

    def planner(brief):
        # What a second server started on the same data folder does to a run it believes is orphaned.
        storage.update("teacher_student_run", run["id"], status="interrupted")
        return {
            "hypothesis": "A small valid plan.", "num_synthetic_episodes": 4, "dagger_rollouts": 0,
            "train_config": {"epochs": 10, "hidden_dim": 32, "num_blocks": 1, "chunk_size": 4, "execute_steps": 2},
        }, {"model": "claude-opus-5-5", "effort": "high"}

    result = teacher_student.run_teacher_student_loop(run["id"], threading.Event(), planner_fn=planner)
    assert result["status"] == "completed", result
    assert len(result["iterations"]) == 2
    assert "was not activated" in result["message"] and "improved" not in result["message"]
    assert not teacher_student.active_policy_file().exists()


def test_policy_and_status_responses_carry_no_host_path(client):
    folder = teacher_student.policies_root() / "ckpt"
    folder.mkdir()
    (folder / "manifest.json").write_text("{}", encoding="utf-8")
    (folder / "dataset.zip").write_bytes(b"zip")
    by_path = storage.save("student_policy", {"name": "fixture policy", "checkpoint_dir": str(folder), "policy_sha256": "abc"})
    by_name = storage.save("student_policy", {"name": "code-scene policy", "checkpoint_dir": "ckpt", "policy_sha256": "def",
                                              "kind": "code_scene", "servable": False})
    assert teacher_student.checkpoint_folder(by_path) == folder == teacher_student.checkpoint_folder(by_name)
    teacher_student.activate_policy(by_path["id"])

    listed = client.get("/api/teacher-student/policies").json()
    assert {p["id"] for p in listed} == {by_path["id"], by_name["id"]}
    status = client.get("/api/teacher-student/status").json()
    assert status["active_policy"]["policy_id"] == by_path["id"]
    for payload in (listed, status):
        assert "checkpoint_dir" not in str(payload) and str(storage.ROOT) not in str(payload)
    # A record that stores only the folder name still serves its dataset.
    assert client.get(f"/api/teacher-student/policies/{by_name['id']}/dataset").content == b"zip"
