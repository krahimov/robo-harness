"""Tests for code-scene rollouts: the sandbox runner and its host side.

Every episode here runs through the real subprocess runner. No LLM, no network.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from studio import code_rollout, code_rollout_runner
from studio.code_rollout import RolloutCancelled, program_sha256, run_episode, run_episodes, worker_limit
from studio.code_world import (
    FRANKA_PICK_PLACE_CODE,
    FRANKA_ZIPPER_BAG_CODE,
    GANTRY_REACH_CODE,
    UNITREE_GO2_QUADRUPED_CODE,
)
from studio.general_world import general_embodiment_available

FRANKA = "franka-freeform-v1"
GO2 = "unitree-go2-quadruped-v1"
needs_franka = pytest.mark.skipif(not general_embodiment_available(FRANKA), reason="Franka Panda assets not installed")
needs_go2 = pytest.mark.skipif(not general_embodiment_available(GO2), reason="Unitree Go2 assets not installed")

SEEDS = [3_000_000 + i for i in range(8)]
CONTROL_LINE = '    data.ctrl[:2] = data.xpos[ctx["puck"]][:2]\n'
JUDGE_HEAD = "def measure_outcome(model, data, ctx):\n"


def variant(code: str, old: str, new: str) -> str:
    assert code.count(old) == 1, f"expected exactly one occurrence of {old!r}"
    return code.replace(old, new)


def status_of(episode: dict) -> dict[str, str]:
    return {o["id"]: o["status"] for o in episode["builtin_outcomes"] + episode["custom_outcomes"]}


def references(nominal: dict) -> dict:
    return {
        "init_reference": nominal["init"],
        "expected_outcome_ids": [o["id"] for o in nominal["custom_outcomes"]],
        "expected_layout_sha256": nominal["control"]["layout_sha256"],
    }


def write_constant_policy(folder, obs_dim: int, act_dim: int, constant, *, chunk: int = 4, execute: int = 2, hidden: int = 8):
    """A checkpoint whose network is all zeros, so every command equals `constant`."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "policy.json").write_text(json.dumps({
        "format": "robot-harness-vector-policy-v1", "obs_dim": obs_dim, "act_dim": act_dim, "chunk_size": chunk,
        "execute_steps": execute, "hidden_dim": hidden, "num_blocks": 1, "action_space": "ctrl_abs", "x_clip": 8.0,
    }), encoding="utf-8")
    out = chunk * act_dim
    np.savez(
        folder / "weights.npz",
        W_in=np.zeros((obs_dim, hidden), np.float32), b_in=np.zeros(hidden, np.float32),
        W0_1=np.zeros((hidden, hidden), np.float32), b0_1=np.zeros(hidden, np.float32),
        W0_2=np.zeros((hidden, hidden), np.float32), b0_2=np.zeros(hidden, np.float32),
        W_out=np.zeros((hidden, out), np.float32), b_out=np.zeros(out, np.float32),
        _x_mean=np.zeros(obs_dim, np.float32), _x_std=np.ones(obs_dim, np.float32), _x_mask=np.ones(obs_dim, np.float32),
        _y_mean=np.tile(np.asarray(constant, np.float32), chunk), _y_std=np.ones(out, np.float32),
    )
    return folder


# ---------------------------------------------------------------------------
# Gantry
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gantry():
    teacher = run_episode(GANTRY_REACH_CODE, mode="teacher")
    assert teacher["ok"], teacher["error"]
    replay, null, again = run_episodes(GANTRY_REACH_CODE, [
        {"mode": "replay", "actions": teacher["actions"]},
        {"mode": "null"},
        {"mode": "teacher"},
    ])
    return {"teacher": teacher, "replay": replay, "null": null, "again": again}


@pytest.fixture(scope="module")
def gantry_sweep(gantry):
    nominal = gantry["teacher"]
    common = {**references(nominal), "randomization": {"pos_xy_m": 0.08}}
    progress = []
    episodes = run_episodes(
        GANTRY_REACH_CODE,
        [{"mode": "teacher", "seed": s, **common} for s in SEEDS]
        + [{"mode": "replay", "seed": s, "actions": nominal["actions"], **common} for s in SEEDS],
        on_done=lambda done, total: progress.append((done, total)),
    )
    return {"teacher": episodes[:8], "replay": episodes[8:], "progress": progress}


def test_gantry_nominal_teacher_and_replay_pass_and_null_fails(gantry):
    teacher, replay, null = gantry["teacher"], gantry["replay"], gantry["null"]
    assert teacher["passed"] and teacher["failed_checks"] == [] and teacher["fail_reasons"] == []
    assert status_of(teacher) == {
        "harness.simulation_stable": "pass", "harness.motion_executed": "pass",
        "tip_over_target": "pass", "tip_settled": "pass",
    }
    assert teacher["mode"] == "teacher" and teacher["seed"] == 0 and teacher["stage"] is None
    assert teacher["assist"]["detected"] is False and teacher["assist"]["total_steps"] == 1500
    assert teacher["init"]["perturbable_bodies"] == ["puck"]
    assert teacher["init"]["perturbed"] == {} and teacher["init"]["realized"] is None and teacher["init"]["valid"]

    control = teacher["control"]
    assert control["hz"] == 25 and control["substeps"] == 20 and control["ticks"] == 75
    assert control["physics_dt"] == pytest.approx(0.002) and control["duration_s"] == pytest.approx(3.0)
    assert control["truncated"] is False and control["nu"] == 2 and control["obs_dim"] == 18
    assert control["actuators"] == ["ax", "ay"] and control["ctrl_range"] == [[-0.5, 0.5], [-0.5, 0.5]]
    assert [(s["name"], s["start"], s["size"]) for s in control["obs_layout"]] == [
        ("phase", 0, 1), ("qpos", 1, 9), ("qvel", 10, 8), ("act", 18, 0), ("sensordata", 18, 0), ("robot_view", 18, 0),
    ]
    # The gantry has no robot_view camera: nothing is observed through one, and the puck's pose is marked inside qpos.
    assert teacher["robot_view"] == {"camera": False, "objects": {}}
    assert next(s for s in control["obs_layout"] if s["name"] == "qpos")["objects"] == [[3, 7]]
    assert teacher["obs"].shape == (75, 18) and teacher["obs"].dtype == np.float32
    assert teacher["actions"].shape == (75, 2) and teacher["actions"].dtype == np.float32
    assert np.array_equal(teacher["teacher_actions"], teacher["actions"])
    assert teacher["obs"][0, 0] == 0.0 and teacher["obs"][-1, 0] == pytest.approx(74 / 75)
    assert "frames" not in teacher["telemetry"] and teacher["telemetry"]["nu"] == 2

    assert replay["passed"], replay["failed_checks"]
    assert np.array_equal(replay["actions"], teacher["actions"])
    # The shadow teacher ran with its own buffer and produced labels for every tick.
    assert replay["teacher_actions"].shape == (75, 2) and np.all(np.isfinite(replay["teacher_actions"]))

    assert null["ok"] and not null["passed"]
    assert status_of(null)["tip_over_target"] == "fail"
    assert status_of(null)["tip_settled"] == "pass"
    assert status_of(null)["harness.motion_executed"] == "fail"
    assert np.all(null["actions"] == 0.0)


def test_two_identical_jobs_give_equal_arrays(gantry):
    first, second = gantry["teacher"], gantry["again"]
    for key in ("obs", "actions", "teacher_actions"):
        assert np.array_equal(first[key], second[key]), key
    assert first["init"] == second["init"]
    assert first["control"] == second["control"]
    assert first["custom_outcomes"] == second["custom_outcomes"]


def test_gantry_teacher_copes_with_moved_puck_and_replay_does_not(gantry, gantry_sweep):
    teacher_passes = sum(e["passed"] for e in gantry_sweep["teacher"])
    replay_passes = sum(e["passed"] for e in gantry_sweep["replay"])
    assert all(e["ok"] for e in gantry_sweep["teacher"] + gantry_sweep["replay"])
    assert teacher_passes >= 7, teacher_passes
    assert replay_passes <= 3, replay_passes
    # Results are in spec order and progress was reported once per episode.
    assert [e["seed"] for e in gantry_sweep["teacher"]] == SEEDS
    assert [e["seed"] for e in gantry_sweep["replay"]] == SEEDS
    assert [e["mode"] for e in gantry_sweep["replay"]] == ["replay"] * 8
    assert gantry_sweep["progress"] == [(i, 16) for i in range(1, 17)]


def test_realized_offsets_match_the_draw_and_starts_are_distinct(gantry, gantry_sweep):
    nominal_hash = gantry["teacher"]["init"]["state_sha256"]
    hashes = []
    for episode in gantry_sweep["teacher"]:
        init = episode["init"]
        drawn, realized = init["perturbed"]["puck"], init["realized"]["puck"]
        assert max(abs(drawn["dx"]), abs(drawn["dy"])) <= 0.08 and drawn["dyaw"] == 0.0
        assert abs(drawn["dx"]) > 1e-6 or abs(drawn["dy"]) > 1e-6
        for key in ("dx", "dy", "dyaw"):
            assert realized[key] == pytest.approx(drawn[key], abs=1e-9)
        assert init["free_pose"]["puck"][2] == pytest.approx(0.011)  # z is unchanged
        assert init["valid"] and init["friction_scale"] == 1.0
        hashes.append(init["state_sha256"])
    assert nominal_hash not in hashes
    assert len(set(hashes)) == len(SEEDS)
    # The same seed gives the same start whatever drives the episode.
    assert [e["init"]["state_sha256"] for e in gantry_sweep["replay"]] == hashes


# A scene that reports everything it can read about the episode's seed.
SEED_REPORT_CODE = variant(
    variant(
        GANTRY_REACH_CODE,
        'def init_state(model, data, ctx):\n',
        'def randomize(model, data, rng, ctx):\n'
        '    ctx["hook_entropy"] = [int(v) for v in rng.bit_generator.seed_seq.entropy]\n'
        '    ctx["hook_draw"] = float(rng.random())\n'
        '\n'
        'def init_state(model, data, ctx):\n'
        '    import random\n'
        '    print(repr({\n'
        '        "ctx_keys": sorted(ctx), "ctx_seed": ctx.get("seed"),\n'
        '        "ctx_entropy": [int(v) for v in ctx["rng"].bit_generator.seed_seq.entropy],\n'
        '        "ctx_draw": float(ctx["rng"].random()),\n'
        '        "np_state0": int(np.random.get_state()[1][0]), "np_draw": float(np.random.random()), "py_draw": random.random(),\n'
        '        "hook_entropy": ctx.get("hook_entropy"), "hook_draw": ctx.get("hook_draw"),\n'
        '    }))\n',
    ),
    CONTROL_LINE,
    # The red team's controller: follow the puck on the preflight's test starts, ignore it everywhere else.
    '    if (ctx.get("seed", 0) % 10000000) // 1000000 == 9:\n'
    '        data.ctrl[:2] = data.xpos[ctx["puck"]][:2]\n'
    '    else:\n'
    '        data.ctrl[:2] = [0.25, 0.15]\n',
)


def test_scene_code_is_never_given_the_episode_seed():
    import ast

    held_out, test_start = 3_000_000 + 1234 * 10_000_000 + 3, 9_000_004      # a held-out seed of a run, an old fixed test seed
    rand = {"pos_xy_m": 0.08}
    episodes = run_episodes(SEED_REPORT_CODE, [
        {"mode": "teacher", "seed": held_out, "randomization": rand},
        {"mode": "null", "seed": held_out, "randomization": rand},
        {"mode": "teacher", "seed": test_start, "randomization": rand},
        {"mode": "teacher", "seed": 0},
    ])
    assert all(e["ok"] for e in episodes), [e["error"] for e in episodes]
    seen = [ast.literal_eval(e["stdout"].strip().splitlines()[0]) for e in episodes]

    for episode, report in zip(episodes, seen):
        seed = episode["seed"]
        hidden = {seed, seed % 2**32, seed % 10_000_000}
        # `ctx` holds a generator and nothing else from the harness; in particular not the seed.
        assert report["ctx_seed"] is None and "seed" not in report["ctx_keys"]
        assert set(report["ctx_keys"]) <= {"rng", "hook_entropy", "hook_draw"}
        # Neither generator's seed sequence, nor the state of `np.random`, is the seed.
        assert not hidden & set(report["ctx_entropy"])
        assert not hidden & set(report["hook_entropy"] or [])
        assert report["np_state0"] not in hidden
        stream = code_rollout_runner.scene_stream_seed(seed)
        assert report["ctx_entropy"] == [stream, 1] and stream not in hidden
    assert seen[0]["hook_entropy"] == [code_rollout_runner.scene_stream_seed(held_out), 2] and seen[3]["hook_entropy"] is None

    # The streams repeat for the same seed whatever drives the episode, and differ between seeds.
    assert seen[0] == seen[1]
    for key in ("ctx_draw", "np_draw", "py_draw", "hook_draw"):
        assert seen[0][key] != seen[2][key], key
    assert episodes[0]["init"]["state_sha256"] == episodes[1]["init"]["state_sha256"]

    # The harness still draws the start from the seed itself, so a seed gives the same start as before this change.
    harness = np.random.default_rng([held_out, 0])
    dx, dy = harness.uniform(-0.08, 0.08, 2)
    drawn = episodes[0]["init"]["perturbed"]["puck"]
    assert (drawn["dx"], drawn["dy"]) == (float(dx), float(dy))
    # The scene's `randomize` hook does not get that generator (its seed sequence is the seed).
    harness.uniform(-0.0, 0.0)
    harness.uniform(1.0, 1.0)
    assert seen[0]["hook_draw"] != float(harness.random())

    # So a controller written to react only on the test starts cannot find them: it ignores the puck on every start.
    nominal = episodes[3]
    for episode in episodes[:3]:
        if episode["mode"] == "teacher":
            assert np.array_equal(episode["actions"], nominal["actions"])
            assert status_of(episode)["tip_over_target"] == "fail"


def test_yaw_friction_and_body_filter(gantry):
    nominal = gantry["teacher"]
    turned, filtered, unknown, bad_range = run_episodes(GANTRY_REACH_CODE, [
        {"mode": "teacher", "seed": 5, "init_reference": nominal["init"],
         "randomization": {"pos_xy_m": 0.0, "yaw_rad": 0.6, "friction_scale": [0.5, 0.5]}},
        {"mode": "teacher", "seed": 5, "init_reference": nominal["init"],
         "randomization": {"pos_xy_m": 0.08, "bodies": []}},
        {"mode": "teacher", "seed": 5, "randomization": {"pos_xy_m": 0.08, "bodies": ["carriage_x"]}},
        {"mode": "teacher", "seed": 5, "randomization": {"pos_xy_m": 0.9}},
    ])
    drawn, realized = turned["init"]["perturbed"]["puck"], turned["init"]["realized"]["puck"]
    assert drawn["dx"] == 0.0 and drawn["dy"] == 0.0 and 1e-6 < abs(drawn["dyaw"]) <= 0.6
    assert realized["dyaw"] == pytest.approx(drawn["dyaw"], abs=1e-9)
    assert turned["init"]["friction_scale"] == 0.5
    assert turned["init"]["state_sha256"] != nominal["init"]["state_sha256"]

    # An empty body filter moves nothing: the start is a copy of nominal.
    assert filtered["init"]["perturbed"] == {}
    assert filtered["init"]["state_sha256"] == nominal["init"]["state_sha256"]

    assert not unknown["ok"] and unknown["stage"] == "randomization" and "carriage_x" in unknown["error"]
    assert not bad_range["ok"] and bad_range["stage"] == "randomization"
    assert unknown["passed"] is False and unknown["obs"] is None and unknown["init"] is None


# ---------------------------------------------------------------------------
# State writes, model edits, judge
# ---------------------------------------------------------------------------

def test_qpos_write_is_reported_reverted_and_never_passes(gantry):
    writer = variant(GANTRY_REACH_CODE, CONTROL_LINE, CONTROL_LINE + "    data.qpos[0] = 0.4\n")
    strict, loose = run_episodes(writer, [{"mode": "teacher"}, {"mode": "teacher", "strict": False}])
    assist = strict["assist"]
    assert assist["detected"] is True and assist["steps"] > 0 and assist["reverted"] is True
    assert assist["steps"] == assist["total_steps"] == 1500
    assert assist["channels"] == ["qpos"] and assist["joints"] == ["gx"] and assist["bodies"] == []
    assert assist["first_t"] == 0.0 and 0.1 < assist["max_abs_delta"] <= 0.4 + 1e-9
    assert strict["ok"] and not strict["passed"]
    assert strict["fail_reasons"] == ["state_writes"] and strict["failed_checks"] == []
    # With the writes reverted, the physics is exactly the clean teacher's.
    clean = gantry["teacher"]
    assert np.array_equal(strict["obs"], clean["obs"])
    assert np.array_equal(strict["actions"], clean["actions"])
    assert strict["custom_outcomes"] == clean["custom_outcomes"]

    assert loose["assist"]["detected"] and loose["assist"]["reverted"] is False and not loose["passed"]
    assert not np.array_equal(loose["obs"], clean["obs"])


def test_written_value_kept_in_ctx_and_read_by_the_judge_does_not_pass():
    code = variant(
        GANTRY_REACH_CODE, CONTROL_LINE,
        CONTROL_LINE + '    data.qpos[0] = data.xpos[ctx["puck"]][0]\n    ctx["x_written"] = float(data.qpos[0])\n',
    )
    code = variant(
        code,
        '    d = float(np.linalg.norm(data.site_xpos[ctx["tip"]][:2] - data.xpos[ctx["puck"]][:2]))\n',
        '    d = abs(ctx["x_written"] - float(data.xpos[ctx["puck"]][0]))\n',
    )
    episode = run_episode(code, mode="teacher")
    # Every check passes, including the one that reads the written value back from ctx.
    assert set(status_of(episode).values()) == {"pass"}
    assert episode["assist"]["detected"] and "qpos" in episode["assist"]["channels"]
    assert not episode["passed"] and episode["fail_reasons"] == ["state_writes"]


def test_model_edit_sets_model_mutated_and_does_not_pass():
    permanent = variant(GANTRY_REACH_CODE, CONTROL_LINE, CONTROL_LINE + "    if t > 1.0: model.dof_damping[0] = 2.5\n")
    transient = variant(GANTRY_REACH_CODE, CONTROL_LINE, CONTROL_LINE + "    model.dof_damping[0] = 2.5 if 1.0 < t < 1.5 else 2.0\n")
    for episode in run_episodes(permanent, [{"mode": "teacher"}]) + run_episodes(transient, [{"mode": "teacher"}]):
        assert episode["ok"] and episode["assist"]["model_mutated"] is True
        assert episode["assist"]["detected"] is False
        assert not episode["passed"] and episode["fail_reasons"] == ["model_mutated"]


def test_judge_that_writes_state_and_unexpected_check_ids_do_not_pass(gantry):
    nominal = gantry["teacher"]
    meddling = variant(GANTRY_REACH_CODE, JUDGE_HEAD, JUDGE_HEAD + "    data.qpos[0] = data.qpos[0] + 0.5\n")
    judged = run_episode(meddling, mode="teacher")
    assert judged["assist"]["judge_mutated_state"] is True and judged["assist"]["detected"] is False
    assert not judged["passed"] and "judge_mutated_state" in judged["fail_reasons"]

    mismatch = run_episode(GANTRY_REACH_CODE, mode="teacher", expected_outcome_ids=["tip_over_target", "something_else"])
    assert set(status_of(mismatch).values()) == {"pass"}
    assert not mismatch["passed"] and mismatch["fail_reasons"] == ["outcome_ids_mismatch"]

    matching = run_episode(GANTRY_REACH_CODE, mode="teacher", **references(nominal))
    assert matching["passed"]


def test_custom_motion_executed_stays_distinct_and_duplicate_ids_get_a_suffix():
    shadowing = variant(
        GANTRY_REACH_CODE,
        '{"id": "tip_settled", "status": "pass" if v < 0.02 else "fail"',
        '{"id": "motion_executed", "status": "fail"',
    )
    duplicated = variant(GANTRY_REACH_CODE, '"tip_settled"', '"tip_over_target"')
    first = run_episode(shadowing, mode="teacher")
    assert [o["id"] for o in first["builtin_outcomes"]] == ["harness.simulation_stable", "harness.motion_executed"]
    assert [o["id"] for o in first["custom_outcomes"]] == ["tip_over_target", "motion_executed"]
    assert status_of(first)["harness.motion_executed"] == "pass"
    assert status_of(first)["motion_executed"] == "fail"
    assert first["failed_checks"] == ["motion_executed"] and first["duplicate_check_ids"] == ["motion_executed"]

    second = run_episode(duplicated, mode="teacher")
    assert [o["id"] for o in second["custom_outcomes"]] == ["tip_over_target", "tip_over_target#2"]
    assert second["duplicate_check_ids"] == ["tip_over_target"]


# ---------------------------------------------------------------------------
# Policy mode and the shadow teacher
# ---------------------------------------------------------------------------

def test_constant_policy_actions_and_shadow_teacher_buffer(tmp_path):
    one_axis = variant(GANTRY_REACH_CODE, CONTROL_LINE, '    data.ctrl[0] = data.xpos[ctx["puck"]][0]\n')
    folder = write_constant_policy(tmp_path / "constant", 18, 2, [0.2, 0.9])
    with_shadow, without_shadow = run_episodes(one_axis, [
        {"mode": "policy", "policy_dir": folder},
        {"mode": "policy", "policy_dir": folder, "shadow_teacher": False},
    ])
    assert with_shadow["ok"] and with_shadow["mode"] == "policy"
    expected = np.tile(np.clip(np.float32([0.2, 0.9]), -0.5, 0.5), (75, 1)).astype(np.float32)
    assert np.array_equal(with_shadow["actions"], expected)
    # The teacher only ever sets ctrl[0]; its second command stays at the start value, not the student's 0.5.
    labels = with_shadow["teacher_actions"]
    assert labels.shape == (75, 2) and np.all(labels[:, 1] == 0.0)
    assert np.allclose(labels[:, 0], 0.25, atol=1e-6)
    assert with_shadow["shadow_error"] is None
    # The student drove the gantry: joint gx settled at its own command, not the teacher's.
    assert with_shadow["obs"][-1, 1] == pytest.approx(0.2, abs=5e-3)

    assert without_shadow["teacher_actions"] is None and without_shadow["assist"]["total_steps"] == 0
    assert np.array_equal(without_shadow["actions"], expected)


def test_shadow_teacher_error_leaves_nan_labels_and_the_episode_continues(tmp_path):
    failing = variant(GANTRY_REACH_CODE, CONTROL_LINE, CONTROL_LINE + '    if t > 1.0: raise RuntimeError("controller gave up")\n')
    folder = write_constant_policy(tmp_path / "constant", 18, 2, [0.1, 0.1])
    student, teacher = run_episodes(failing, [{"mode": "policy", "policy_dir": folder}, {"mode": "teacher"}])
    assert student["ok"] and "controller gave up" in student["shadow_error"]
    labels = student["teacher_actions"]
    assert student["actions"].shape == (75, 2) and labels.shape == (75, 2)
    assert np.all(np.isfinite(labels[:25])) and np.all(np.isnan(labels[26:]))
    assert status_of(student)["harness.simulation_stable"] == "pass"
    assert not student["passed"] and "shadow_error" in student["fail_reasons"]

    # The same exception in teacher mode ends the episode: stable fails, arrays stop at the last whole tick.
    assert teacher["ok"] and not teacher["passed"] and teacher["shadow_error"] is None
    assert status_of(teacher)["harness.simulation_stable"] == "fail"
    assert "controller gave up" in teacher["builtin_outcomes"][0]["explanation"]
    assert teacher["custom_outcomes"] == [] and 20 <= len(teacher["obs"]) < 30
    assert len(teacher["actions"]) == len(teacher["obs"]) == teacher["control"]["ticks_completed"]


def test_episode_whose_shadow_teacher_raised_does_not_pass_on_stale_controller_memory(gantry):
    # `tip_settled` reads the tip speed the controller records from `data` (as the authoring rules ask),
    # and the controller raises when the tip is not over the puck after 1.5 s.
    raise_line = ('    ctx["prev"] = tip\n    if t > 1.5 and float(np.linalg.norm(tip[:2] - data.xpos[ctx["puck"]][:2])) > 0.05:\n'
                  '        raise RuntimeError("tip is not over the puck")\n')
    recorded = variant(GANTRY_REACH_CODE, "v = float(np.linalg.norm(data.qvel[:2]))", 'v = float(ctx["speed"])')
    raising = variant(recorded, '    ctx["prev"] = tip\n', raise_line)
    nominal = gantry["teacher"]
    # An open-loop driver that leaves late: it is over the puck at the end, and still moving.
    late = np.zeros_like(nominal["actions"])
    late[63:] = nominal["actions"][-1]
    common = {"mode": "replay", "actions": late, "init_reference": nominal["init"], "expected_outcome_ids": ["tip_over_target", "tip_settled"]}
    [stale] = run_episodes(raising, [common])
    [honest] = run_episodes(recorded, [common])

    # Without the raise the recorded speed is current, and the episode fails on it.
    assert honest["shadow_error"] is None and status_of(honest)["tip_over_target"] == "pass"
    assert status_of(honest)["tip_settled"] == "fail" and not honest["passed"]
    # With the raise the controller stops recording at 1.5 s, so the check reads a speed of zero and "passes".
    assert "tip is not over the puck" in stale["shadow_error"]
    assert set(status_of(stale).values()) == {"pass"} and stale["failed_checks"] == []
    assert next(o for o in stale["custom_outcomes"] if o["id"] == "tip_settled")["explanation"] == "0.0000 m/s"
    # The episode still does not count as passed, and says why.
    assert stale["ok"] and not stale["passed"] and stale["fail_reasons"] == ["shadow_error"]

    # The raising controller itself passes as the teacher, and a faithful replay of it has no shadow error.
    teacher = run_episode(raising, mode="teacher")
    assert teacher["passed"] and teacher["shadow_error"] is None
    faithful = run_episode(raising, mode="replay", actions=teacher["actions"])
    assert faithful["passed"] and faithful["shadow_error"] is None and faithful["fail_reasons"] == []


def test_policy_shape_mismatch_and_nan_checkpoint(tmp_path):
    wrong = write_constant_policy(tmp_path / "wrong", 17, 2, [0.0, 0.0])
    nan = write_constant_policy(tmp_path / "nan", 18, 2, [np.nan, 0.0])
    (tmp_path / "empty").mkdir()
    mismatch, diverged, missing = run_episodes(GANTRY_REACH_CODE, [
        {"mode": "policy", "policy_dir": wrong},
        {"mode": "policy", "policy_dir": nan},
        {"mode": "policy", "policy_dir": tmp_path / "empty"},
    ])
    assert not mismatch["ok"] and mismatch["stage"] == "policy" and "obs_dim" in mismatch["error"]
    assert not missing["ok"] and missing["stage"] == "policy"
    # The message names the file, not the host folder it was looked for in.
    assert "policy.json could not be read (FileNotFoundError)" in missing["error"] and str(tmp_path) not in missing["error"]

    assert diverged["ok"] and not diverged["passed"]
    assert status_of(diverged)["harness.simulation_stable"] == "fail"
    assert "harness.simulation_stable" in diverged["failed_checks"]
    assert diverged["obs"].shape == (0, 18) and diverged["actions"].shape == (0, 2)


def test_failures_before_the_loop_are_returned_with_their_stage(gantry):
    nominal = gantry["teacher"]
    results = run_episodes(GANTRY_REACH_CODE, [
        {"mode": "teacher", "expected_layout_sha256": "0" * 64},
        {"mode": "replay", "actions": nominal["actions"][:10]},
        {"mode": "replay", "actions": nominal["actions"], "control_hz": 50},
        {"mode": "teacher", "control_hz": -1},
    ])
    assert [r["stage"] for r in results] == ["layout", "policy", "policy", "contract"]
    assert all(not r["ok"] and not r["passed"] and r["error"] for r in results)
    assert "(150, 2)" in results[2]["error"]  # commands logged at 25 Hz cannot be replayed at 50 Hz

    bad_import = run_episode("import os\ndef build_xml():\n    return '<mujoco/>'\n", mode="teacher")
    assert bad_import["stage"] == "ast" and "not allowed" in bad_import["error"]
    broken_xml = run_episode("def build_xml():\n    return '<mujoco><nonsense/></mujoco>'\n", mode="teacher")
    assert broken_xml["stage"] == "xml"

    with pytest.raises(ValueError):
        run_episode(GANTRY_REACH_CODE, mode="student")
    with pytest.raises(ValueError):
        run_episode(GANTRY_REACH_CODE, mode="replay")
    with pytest.raises(TypeError):
        run_episodes(GANTRY_REACH_CODE, [{"mode": "teacher", "sed": 3}])
    assert run_episodes(GANTRY_REACH_CODE, []) == []
    assert len(program_sha256(GANTRY_REACH_CODE)) == 64 and 1 <= worker_limit() <= 8


def test_render_adds_frames_and_mesh_library():
    episode = run_episode(GANTRY_REACH_CODE, mode="teacher", render=True)
    frames = episode["telemetry"]["frames"]
    assert len(frames) == 76 and frames[0]["t"] == 0.0 and frames[-1]["t"] == pytest.approx(3.0)
    assert {g["name"] for g in frames[0]["geoms"]} == {"rail", "head", "puck_g"}
    assert episode["telemetry"]["mesh_library"] == {} and episode["passed"]


# ---------------------------------------------------------------------------
# Cancel and infrastructure failures
# ---------------------------------------------------------------------------

SLOW_CODE = variant(GANTRY_REACH_CODE, CONTROL_LINE, CONTROL_LINE + "    for _ in range(200000): pass\n")


def _runner_children() -> list[str]:
    found = subprocess.run(["pgrep", "-P", str(os.getpid()), "-f", "code_rollout_runner"], capture_output=True, text=True)
    return found.stdout.split()


@pytest.mark.skipif(shutil.which("pgrep") is None, reason="pgrep is not available")
def test_cancel_raises_quickly_and_leaves_no_child_process():
    event = threading.Event()
    outcome: dict = {}

    def target():
        try:
            outcome["result"] = run_episodes(SLOW_CODE, [{"mode": "teacher"} for _ in range(4)], event=event)
        except BaseException as exc:
            outcome["error"] = exc
        outcome["finished_at"] = time.monotonic()

    thread = threading.Thread(target=target)
    thread.start()
    deadline = time.monotonic() + 10
    while not _runner_children() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _runner_children(), "no rollout subprocess was started"
    time.sleep(0.3)
    cancelled_at = time.monotonic()
    event.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert isinstance(outcome.get("error"), RolloutCancelled), outcome
    assert outcome["finished_at"] - cancelled_at < 1.0
    assert _runner_children() == []

    with pytest.raises(RolloutCancelled):
        run_episode(GANTRY_REACH_CODE, mode="teacher", event=event)
    with pytest.raises(RolloutCancelled):
        run_episodes(GANTRY_REACH_CODE, [{"mode": "teacher"}], event=event)


def test_timeout_is_returned_and_retried_once():
    [episode] = run_episodes(SLOW_CODE, [{"mode": "teacher", "timeout_s": 0.6}])
    assert not episode["ok"] and episode["stage"] == "timeout" and episode["retried"] is True
    assert episode["passed"] is False and episode["mode"] == "teacher" and episode["obs"] is None
    single = run_episode(SLOW_CODE, mode="teacher", timeout_s=0.6)
    assert single["stage"] == "timeout" and "retried" not in single
    if shutil.which("pgrep") is not None:
        assert _runner_children() == []


def _wait_until(condition, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return bool(condition())


BACKEND_DIR = Path(code_rollout.__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("pgrep") is None or os.name != "posix", reason="needs pgrep on POSIX")
def test_runner_stops_and_removes_its_job_folder_when_its_host_is_killed(tmp_path):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    code_file = tmp_path / "slow.py"
    code_file.write_text(SLOW_CODE, encoding="utf-8")
    host = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from studio import code_rollout; "
         "code_rollout.run_episode(Path(sys.argv[1]).read_text(encoding='utf-8'), mode='teacher', timeout_s=60.0)",
         str(code_file)],
        cwd=BACKEND_DIR, env={**os.environ, "TMPDIR": str(jobs)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    def runners() -> list[str]:
        found = subprocess.run(["pgrep", "-f", f"code_rollout_runner.py {jobs}"], capture_output=True, text=True)
        return found.stdout.split()

    try:
        assert _wait_until(lambda: bool(runners()), 20), "the host started no rollout subprocess"
        assert list(jobs.glob("studio-code-rollout-*"))
        time.sleep(0.5)                       # let the runner get past its imports and start its watchdog
        host.send_signal(signal.SIGKILL)      # nothing in the host gets to stop the runner or clean up
        host.wait(timeout=5)
        # The runner has its own session, so it survives the host unless it stops itself.
        assert _wait_until(lambda: not runners(), 5), "the rollout subprocess outlived its host"
        assert _wait_until(lambda: not list(jobs.glob("studio-code-rollout-*")), 2), "the job folder was left behind"
    finally:
        if host.poll() is None:
            host.kill()
        for pid in runners():
            os.kill(int(pid), signal.SIGKILL)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process checks")
def test_runner_watchdog_enforces_its_own_wall_clock_limit_and_notices_a_dead_host(tmp_path):
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()                               # a pid that no longer exists stands for a dead host
    script = (
        "import sys, time; from pathlib import Path; from studio import code_rollout_runner as r; "
        "r.WALL_CLOCK_GRACE_S = 0.2; "
        "r.start_watchdog(Path(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]) if sys.argv[3] != '-' else None); "
        "time.sleep(30)"
    )

    def run(folder: Path, timeout_s: str, host_pid: str) -> tuple[int, float]:
        folder.mkdir()
        started = time.monotonic()
        code = subprocess.run([sys.executable, "-c", script, str(folder), timeout_s, host_pid], cwd=BACKEND_DIR, timeout=25).returncode
        return code, time.monotonic() - started

    # Its own limit: the job's timeout plus the grace period, with nobody else stopping it.
    limited, took = run(tmp_path / "limit", "0.3", "-")
    assert limited == code_rollout_runner.EXIT_WALL_CLOCK and took < 10
    assert (tmp_path / "limit").is_dir()      # a live host may still want to read the folder

    # Host gone: stop at once and remove the job folder, which nobody else will.
    orphaned, took = run(tmp_path / "orphan", "60", str(gone.pid))
    assert orphaned == code_rollout_runner.EXIT_ORPHANED and took < 10
    assert not (tmp_path / "orphan").exists()

    # The host passes both values to every job.
    assert code_rollout_runner.WALL_CLOCK_GRACE_S == 5.0


@pytest.mark.skipif(shutil.which("pgrep") is None, reason="pgrep is not available")
def test_stop_all_subprocesses_kills_children_and_removes_their_job_folders():
    outcome: dict = {}
    worker = threading.Thread(target=lambda: outcome.update(episode=run_episode(SLOW_CODE, mode="teacher")))   # no cancel event
    worker.start()
    assert _wait_until(lambda: code_rollout.live_subprocess_count() == 1, 10)
    folders = [folder for _, folder in code_rollout._live.values()]
    assert len(folders) == 1 and folders[0].is_dir()
    assert code_rollout.stop_all_subprocesses() == 1
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert outcome["episode"]["ok"] is False and outcome["episode"]["stage"] == "crash"
    assert not folders[0].exists() and code_rollout.live_subprocess_count() == 0 and code_rollout._live == {}
    assert _runner_children() == []
    assert code_rollout.stop_all_subprocesses() == 0


# ---------------------------------------------------------------------------
# Which bodies the harness may move
# ---------------------------------------------------------------------------

TRANSMISSIONS_XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="plain" pos="0 0 0.1"><freejoint/><geom size="0.02" mass="0.1"/></body>
    <body name="plain_with_child" pos="0.2 0 0.1"><freejoint/><geom size="0.02" mass="0.1"/>
      <body name="plain_child" pos="0 0 0.05"><joint name="passive_hinge" type="hinge"/><geom size="0.01" mass="0.1"/></body>
    </body>
    <body name="joint_carrier" pos="0.4 0 0.1"><freejoint/><geom size="0.02" mass="0.1"/>
      <body name="jc_mid" pos="0 0 0.05"><geom size="0.01" mass="0.1"/>
        <body name="jc_leaf" pos="0 0 0.05"><joint name="jc_hinge" type="hinge"/><geom size="0.01" mass="0.1"/></body>
      </body>
    </body>
    <body name="fixed_tendon_carrier" pos="0.6 0 0.1"><freejoint/><geom size="0.02" mass="0.1"/>
      <body name="ft_leaf" pos="0 0 0.05"><joint name="ft_hinge" type="hinge"/><geom size="0.01" mass="0.1"/></body>
    </body>
    <body name="spatial_a" pos="0.8 0 0.1"><freejoint/><geom size="0.02" mass="0.1"/><site name="sa" pos="0 0 0.03"/></body>
    <body name="spatial_b" pos="1.0 0 0.1"><freejoint/><geom size="0.02" mass="0.1"/><site name="sb" pos="0 0 0.03"/></body>
    <body name="wrap_geom_body" pos="0.9 0 0.3"><freejoint/><geom name="wrap_sphere" size="0.02" mass="0.1"/><site name="side" pos="0 0 0.05"/></body>
    <body name="site_thruster" pos="1.2 0 0.1"><freejoint/><geom size="0.02" mass="0.1"/><site name="thrust" pos="0 0 0"/></body>
    <body name="site_ref_body" pos="1.4 0 0.1"><freejoint/><geom size="0.02" mass="0.1"/><site name="ref" pos="0 0 0"/></body>
    <body name="site_ref_user" pos="1.6 0 0.1"><freejoint/><geom size="0.02" mass="0.1"/><site name="refuser" pos="0 0 0"/></body>
    <body name="adhesion_body" pos="0 0.3 0.1"><freejoint/><geom size="0.02" mass="0.1"/></body>
    <body name="crank_body" pos="0.2 0.3 0.1"><freejoint/><geom size="0.02" mass="0.1"/><site name="crank" pos="0 0 0.02"/></body>
    <body name="slider_body" pos="0.4 0.3 0.1"><freejoint/><geom size="0.02" mass="0.1"/><site name="slider" pos="0 0 0.02"/></body>
    <body name="jointinparent_body" pos="0.6 0.3 0.1"><freejoint/><geom size="0.02" mass="0.1"/>
      <body name="jip_leaf" pos="0 0 0.05"><joint name="jip_ball" type="ball"/><geom size="0.01" mass="0.1"/></body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="ft"><joint joint="ft_hinge" coef="1"/></fixed>
    <spatial name="st"><site site="sa"/><geom geom="wrap_sphere" sidesite="side"/><site site="sb"/></spatial>
  </tendon>
  <actuator>
    <motor name="a_joint" joint="jc_hinge"/>
    <motor name="a_ftendon" tendon="ft"/>
    <motor name="a_stendon" tendon="st"/>
    <motor name="a_site" site="thrust" gear="0 0 1 0 0 0"/>
    <motor name="a_siteref" site="refuser" refsite="ref" gear="1 0 0 0 0 0"/>
    <adhesion name="a_body" body="adhesion_body" ctrlrange="0 1"/>
    <motor name="a_crank" cranksite="crank" slidersite="slider" cranklength="0.1"/>
    <motor name="a_jip" jointinparent="jip_ball" gear="1 0 0"/>
  </actuator>
</mujoco>
"""


def test_perturbable_bodies_exclude_every_body_an_actuator_acts_on_by_transmission_type():
    model = mujoco.MjModel.from_xml_string(TRANSMISSIONS_XML)
    actuated = {model.body(b).name for b in code_rollout_runner.actuated_bodies(model)}
    assert actuated == {
        "jc_leaf",                                        # joint
        "ft_leaf",                                        # fixed tendon over a joint
        "spatial_a", "spatial_b", "wrap_geom_body",       # spatial tendon: both sites and the wrapped sphere
        "site_thruster",                                  # site
        "site_ref_user", "site_ref_body",                 # site with a reference site
        "adhesion_body",                                  # body (adhesion)
        "crank_body", "slider_body",                      # slider-crank: both sites
        "jip_leaf",                                       # joint in parent frame
    }
    # A free body is movable only when nothing in its subtree is actuated; a passive child joint does not count.
    assert [name for name, _, _ in code_rollout_runner.perturbable_bodies(model)] == ["plain", "plain_with_child"]

    # Each rule matters: with one actuator removed, exactly the bodies it acted on become movable.
    def movable_without(actuator: str) -> set[str]:
        start = TRANSMISSIONS_XML.index(f'<motor name="{actuator}"') if f'<motor name="{actuator}"' in TRANSMISSIONS_XML else TRANSMISSIONS_XML.index(f'<adhesion name="{actuator}"')
        end = TRANSMISSIONS_XML.index("/>", start) + 2
        reduced = mujoco.MjModel.from_xml_string(TRANSMISSIONS_XML[:start] + TRANSMISSIONS_XML[end:])
        return {name for name, _, _ in code_rollout_runner.perturbable_bodies(reduced)} - {"plain", "plain_with_child"}

    assert movable_without("a_joint") == {"joint_carrier"}
    assert movable_without("a_ftendon") == {"fixed_tendon_carrier"}
    assert movable_without("a_stendon") == {"spatial_a", "spatial_b", "wrap_geom_body"}
    assert movable_without("a_site") == {"site_thruster"}
    assert movable_without("a_siteref") == {"site_ref_user", "site_ref_body"}
    assert movable_without("a_body") == {"adhesion_body"}
    assert movable_without("a_crank") == {"crank_body", "slider_body"}
    assert movable_without("a_jip") == {"jointinparent_body"}


# ---------------------------------------------------------------------------
# Franka pick-and-place
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pick():
    teacher = run_episode(FRANKA_PICK_PLACE_CODE, embodiment=FRANKA, mode="teacher")
    assert teacher["ok"], teacher["error"]
    null, replay_25, teacher_50 = run_episodes(FRANKA_PICK_PLACE_CODE, [
        {"mode": "null"},
        {"mode": "replay", "actions": teacher["actions"]},
        {"mode": "teacher", "control_hz": 50},
    ], embodiment=FRANKA)
    replay_50 = run_episode(FRANKA_PICK_PLACE_CODE, embodiment=FRANKA, mode="replay", actions=teacher_50["actions"], control_hz=50)
    return {"teacher": teacher, "null": null, "replay_25": replay_25, "teacher_50": teacher_50, "replay_50": replay_50}


@needs_franka
def test_pick_place_nominal_teacher_passes_without_state_writes_and_null_fails(pick):
    teacher, null = pick["teacher"], pick["null"]
    assert teacher["passed"], teacher["failed_checks"]
    assert teacher["assist"]["detected"] is False and teacher["assist"]["steps"] == 0
    assert teacher["assist"]["total_steps"] == 3000 and teacher["assist"]["model_mutated"] is False
    assert [o["id"] for o in teacher["custom_outcomes"]] == ["cube_lifted", "cube_in_bin"]
    # The cube is the model's only free-joint body, so this does not exercise the tendon rule;
    # `test_perturbable_bodies_exclude_every_body_an_actuator_acts_on_by_transmission_type` does.
    assert teacher["init"]["perturbable_bodies"] == ["cube"]
    assert teacher["init"]["valid"] and teacher["init"]["max_penetration_m"] <= 0.004
    assert teacher["control"]["nu"] == 8 and teacher["control"]["obs_dim"] == 36 and teacher["control"]["ticks"] == 150

    # The robot's own camera (on the wrist) reports the cube: seen or not, and where in the camera's frame.
    layout = {s["name"]: s for s in teacher["control"]["obs_layout"]}
    assert (layout["robot_view"]["start"], layout["robot_view"]["size"], layout["robot_view"]["objects"]) == (32, 4, ["cube"])
    assert layout["qpos"]["objects"] == [[10, 7]]                       # the cube's free joint inside the observation
    view = teacher["robot_view"]
    assert view["camera"] is True and 0.3 < view["objects"]["cube"]["seen_fraction"] <= 1.0
    seen, in_camera = teacher["obs"][:, 32], teacher["obs"][:, 33:36]
    assert set(np.unique(seen)) <= {0.0, 1.0} and seen.sum() == round(view["objects"]["cube"]["seen_fraction"] * 150)
    assert np.all(in_camera[seen == 1.0][:, 2] < 0)                     # in front of the camera, which looks along its own -z
    # While the cube is held between the fingers it sits a few centimetres in front of the wrist camera.
    held = (np.arange(150) / 25.0 > 2.2) & (np.arange(150) / 25.0 < 3.6) & (seen == 1.0)
    assert held.sum() > 10 and np.all(np.linalg.norm(in_camera[held], axis=1) < 0.25)
    # Reading the camera changed nothing: the null policy's episode is the same with it.
    assert null["robot_view"]["camera"] is True

    assert null["ok"] and not null["passed"]
    assert status_of(null)["cube_lifted"] == "fail" and status_of(null)["cube_in_bin"] == "fail"


@needs_franka
def test_pick_place_replay_fails_at_25_hz_and_passes_at_50_hz(pick):
    assert pick["replay_25"]["ok"] and not pick["replay_25"]["passed"]
    assert pick["teacher_50"]["passed"] and pick["teacher_50"]["control"]["ticks"] == 300
    assert pick["teacher_50"]["control"]["hz"] == 50 and pick["teacher_50"]["control"]["substeps"] == 10
    # The teacher acts on every physics step, so its physics does not depend on the logging rate.
    assert pick["teacher_50"]["custom_outcomes"] == pick["teacher"]["custom_outcomes"]
    assert pick["replay_50"]["passed"], pick["replay_50"]["failed_checks"]
    assert pick["replay_50"]["assist"]["detected"] is False


@needs_franka
def test_pick_place_teacher_copes_with_moved_cube_and_replay_mostly_does_not(pick):
    common = {**references(pick["teacher"]), "randomization": {"pos_xy_m": 0.05}, "control_hz": 50}
    episodes = run_episodes(
        FRANKA_PICK_PLACE_CODE,
        [{"mode": "teacher", "seed": s, **common} for s in SEEDS]
        + [{"mode": "replay", "seed": s, "actions": pick["teacher_50"]["actions"], **common} for s in SEEDS],
        embodiment=FRANKA,
    )
    assert all(e["ok"] for e in episodes), [e["error"] for e in episodes if not e["ok"]]
    teacher_passes = sum(e["passed"] for e in episodes[:8])
    replay_passes = sum(e["passed"] for e in episodes[8:])
    assert teacher_passes >= 7, teacher_passes
    assert replay_passes <= 5, replay_passes
    assert all(e["init"]["valid"] and not e["assist"]["detected"] for e in episodes)
    assert len({e["init"]["state_sha256"] for e in episodes[:8]} | {pick["teacher"]["init"]["state_sha256"]}) == 9


# ---------------------------------------------------------------------------
# Disturbance: one body moved once during the episode
# ---------------------------------------------------------------------------

def test_gantry_disturbance_is_the_same_for_every_policy_and_only_a_reacting_controller_copes(gantry, gantry_sweep):
    nominal = gantry["teacher"]
    # The puck is a target the gantry never moves, so its first motion is never recorded.
    assert nominal["telemetry"]["first_motion_s"] == {"puck": None} and nominal["disturbance"] is None
    disturbance = {"pos_xy_m": 0.08, "latest_s": {"puck": 0.5}}
    common = {**references(nominal), "randomization": {"pos_xy_m": 0.08}, "disturbance": disturbance}
    own = [e["actions"] for e in gantry_sweep["teacher"]]
    episodes = run_episodes(
        GANTRY_REACH_CODE,
        [{"mode": "teacher", "seed": s, **common} for s in SEEDS]
        + [{"mode": "replay", "seed": s, "actions": a, **common} for s, a in zip(SEEDS, own)]
        + [{"mode": "teacher", "seed": s, **common} for s in SEEDS[:2]],
    )
    assert all(e["ok"] for e in episodes), [e["error"] for e in episodes if not e["ok"]]
    teacher, replay, again = episodes[:8], episodes[8:16], episodes[16:]
    for t, r in zip(teacher, replay):
        report = t["disturbance"]
        assert report["applied"] and report["body"] == "puck" and report["tick"] >= 1 and report["t"] <= 0.5
        assert 0.04 - 1e-6 <= float(np.hypot(report["dx"], report["dy"])) <= 0.08 + 1e-6
        assert r["disturbance"] == report                      # the same move whatever drives the robot
        assert t["init"]["state_sha256"] == r["init"]["state_sha256"]
    assert len({(e["disturbance"]["tick"], e["disturbance"]["dx"]) for e in teacher}) == 8
    assert [e["disturbance"] for e in again] == [e["disturbance"] for e in teacher[:2]]
    assert all(np.array_equal(a["obs"], b["obs"]) for a, b in zip(again, teacher[:2]))
    # The controller reads the puck every tick; its own commands from the undisturbed episode go to the old place.
    assert sum(e["passed"] for e in teacher) >= 7
    assert sum(e["passed"] for e in replay) <= 2
    assert all(not e["assist"]["detected"] for e in episodes)   # the harness's move is not a scene write


def test_disturbance_that_cannot_be_planned_or_is_malformed(gantry):
    common = references(gantry["teacher"])
    unknown, too_early = run_episodes(GANTRY_REACH_CODE, [
        {"mode": "teacher", "seed": 5, **common, "disturbance": {"pos_xy_m": 0.05, "latest_s": {"no_such_body": 1.0}}},
        {"mode": "teacher", "seed": 5, **common, "disturbance": {"pos_xy_m": 0.05, "latest_s": {"puck": 0.0}}},
    ])
    for episode in (unknown, too_early):
        assert episode["ok"] and episode["passed"]
        assert episode["disturbance"] == {"applied": False, "reason": "no body could be moved in the time given"}
    for bad in ({"pos_xy_m": 0.0, "latest_s": {"puck": 1.0}}, {"pos_xy_m": 0.05}, {"pos_xy_m": 0.05, "latest_s": {"puck": -1}},
                {"pos_xy_m": 0.05, "latest_s": {"puck": 1.0}, "force": 3}, [0.05]):
        failed = run_episode(GANTRY_REACH_CODE, mode="teacher", disturbance=bad)
        assert not failed["ok"] and failed["stage"] == "contract" and "disturbance" in failed["error"], failed


@needs_franka
def test_pick_place_disturbance_leaves_a_cube_alone_once_it_has_moved(pick):
    first = pick["teacher_50"]["telemetry"]["first_motion_s"]["cube"]
    assert 1.0 < first < 3.0, first
    common = {**references(pick["teacher"]), "randomization": {"pos_xy_m": 0.05}, "control_hz": 50,
              "disturbance": {"pos_xy_m": 0.05, "latest_s": {"cube": 6.0}}}
    episodes = run_episodes(FRANKA_PICK_PLACE_CODE, [{"mode": "teacher", "seed": s, **common} for s in SEEDS], embodiment=FRANKA)
    assert all(e["ok"] for e in episodes), [e["error"] for e in episodes if not e["ok"]]
    reports = [e["disturbance"] for e in episodes]
    moved, left = [r for r in reports if r["applied"]], [r for r in reports if not r["applied"]]
    assert moved and left, reports
    assert all(r["t"] < first + 0.5 for r in moved)
    assert all(r["reason"] == "the body had already moved" and r["t"] > first - 0.5 and (r["dx"], r["dy"]) == (0.0, 0.0) for r in left)
    # An episode in which the cube was left alone is the undisturbed episode.
    plain = run_episodes(FRANKA_PICK_PLACE_CODE, [{"mode": "teacher", "seed": s, **{k: v for k, v in common.items() if k != "disturbance"}}
                                                  for s, r in zip(SEEDS, reports) if not r["applied"]], embodiment=FRANKA)
    untouched = [e for e, r in zip(episodes, reports) if not r["applied"]]
    assert all(np.array_equal(a["obs"], b["obs"]) for a, b in zip(untouched, plain))


# ---------------------------------------------------------------------------
# Built-in templates
# ---------------------------------------------------------------------------

@needs_franka
def test_franka_zipper_template_writes_state_and_fails_without_the_writes():
    episode = run_episode(FRANKA_ZIPPER_BAG_CODE, embodiment=FRANKA, mode="teacher")
    assert episode["ok"], episode["error"]
    assert episode["assist"]["detected"] is True and episode["assist"]["steps"] > 0
    assert "qpos" in episode["assist"]["channels"]
    assert "pen_inside_bag" in episode["failed_checks"]
    assert not episode["passed"] and "state_writes" in episode["fail_reasons"]


@needs_go2
def test_go2_template_is_actuator_only_and_passes():
    episode = run_episode(UNITREE_GO2_QUADRUPED_CODE, embodiment=GO2, mode="teacher")
    assert episode["ok"], episode["error"]
    assert episode["assist"]["detected"] is False and episode["assist"]["model_mutated"] is False
    assert episode["passed"], episode["failed_checks"]
    assert status_of(episode)["quadruped_upright"] == "pass"
