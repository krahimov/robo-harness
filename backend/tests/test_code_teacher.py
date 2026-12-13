"""Tests for Teacher -> Student on authored code scenes (engine, preflight, API).

Two kinds of test live here:
- `fake`: the engine runs against `FakeGantry`, a NumPy stand-in that follows
  the `code_rollout.run_episodes` contract. These cover loop logic and need no
  simulator subprocess.
- `real`: the engine runs against the real sandbox runner on the built-in
  example programs. They are skipped while `code_rollout.run_episodes` is
  still an interface stub.

No LLM is called and nothing touches the network.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from studio import author_providers, claude_provider, code_rollout, code_teacher, storage, teacher_student, vector_policy_runtime
from studio.code_rollout import RolloutCancelled
from studio.code_teacher import CodeTeacherPlan, RandomizationSpec
from studio.code_world import FRANKA_ZIPPER_BAG_CODE, GANTRY_REACH_CODE
from studio.vector_policy import VectorTrainConfig
from studio.general_world import general_embodiment_available
from studio.vector_policy import load_vector_checkpoint

FRANKA = general_embodiment_available("franka-freeform-v1")


def _real_runner_ready() -> bool:
    try:
        episode = code_rollout.run_episodes(GANTRY_REACH_CODE, [{"mode": "teacher", "seed": 0}])[0]
    except NotImplementedError:
        return False
    return bool(episode.get("ok"))


REAL_RUNNER = _real_runner_ready()
real = pytest.mark.skipif(not REAL_RUNNER, reason="code_rollout.run_episodes is still an interface stub")


# ---------------------------------------------------------------------------
# A NumPy stand-in for the rollout runner
# ---------------------------------------------------------------------------

class FakeGantry:
    """A two-axis point gantry that must end over a puck. Follows the `run_episodes` contract.

    The tip moves a quarter of the way to its command each tick. The scripted
    teacher commands the puck's position. Variants reproduce the scene defects
    the preflight has to catch.
    """
    TICKS = 40
    PUCK = np.array([0.25, 0.15])
    LAYOUT = [
        {"name": "phase", "start": 0, "size": 1}, {"name": "qpos", "start": 1, "size": 4},
        {"name": "qvel", "start": 5, "size": 2}, {"name": "act", "start": 7, "size": 0},
        {"name": "sensordata", "start": 7, "size": 0},
    ]

    def __init__(self, variant: str = "ok", *, fail=None, hook=None, grid: float | None = None, shadow_error=None,
                 lie=None, writes=None, open_loop=None):
        self.variant = variant
        self.fail = fail          # fail(spec) -> stage name or None
        self.hook = hook          # hook(fake, spec) after each episode
        self.grid = grid          # snap perturbations to this spacing, to force repeated starts
        self.shadow_error = shadow_error   # shadow_error(spec) -> error text or None, for episodes the teacher only shadows
        # A scene that found out which episodes it is in (the fake sees the spec, a real scene would need a leak):
        self.lie = lie            # lie(spec) -> True when the scene's judge reports every task check as passed
        self.writes = writes      # writes(spec) -> True when the scene's controller writes simulator state
        self.open_loop = open_loop  # open_loop(spec) -> True when the controller ignores the puck
        self.log: list[tuple[dict, dict]] = []

    def __call__(self, code, specs, *, embodiment="code-world-v1", event=None, on_done=None):
        if event is not None and event.is_set():
            raise RolloutCancelled("cancelled")
        results = []
        for index, spec in enumerate(specs):
            stage = self.fail(spec) if self.fail else None
            episode = self._failure(spec, stage) if stage else self._episode(spec)
            self.log.append((spec, episode))
            results.append(episode)
            if on_done is not None:
                on_done(index + 1, len(specs))
            if self.hook is not None:
                self.hook(self, spec)
            if event is not None and event.is_set():
                raise RolloutCancelled("cancelled")
        return results

    @staticmethod
    def _failure(spec, stage):
        return {"ok": False, "stage": stage, "error": f"injected {stage}", "mode": spec["mode"], "seed": spec.get("seed", 0),
                "passed": False, "builtin_outcomes": [], "custom_outcomes": [], "failed_checks": [], "init": None,
                "assist": None, "control": None, "obs": None, "actions": None, "teacher_actions": None, "shadow_error": None}

    def _episode(self, spec):
        mode, seed = spec["mode"], int(spec.get("seed", 0))
        rand = spec.get("randomization")
        hz = float(spec.get("control_hz") or 25.0)
        perturbable = [] if self.variant == "fixed_target" else ["puck"]
        puck = self.PUCK.copy()
        perturbed = {}
        if rand and perturbable and (rand.get("bodies") is None or "puck" in rand["bodies"]):
            rng = np.random.default_rng([seed, 0])
            dx, dy = rng.uniform(-rand["pos_xy_m"], rand["pos_xy_m"], 2)
            if self.grid:
                dx, dy = round(dx / self.grid) * self.grid, round(dy / self.grid) * self.grid
            puck += [dx, dy]
            perturbed = {"puck": {"dx": float(dx), "dy": float(dy), "dyaw": 0.0}}
        if self.variant == "reset_puck":          # init_state puts the puck back
            puck = self.PUCK.copy()
        valid = not (self.variant == "invalid_starts" and rand and seed % 2 == 1)
        tip = np.zeros(2)
        reference = spec.get("init_reference")
        realized = None
        if reference is not None:
            ref = np.array(reference["free_pose"]["puck"][:2]) if perturbable else self.PUCK
            realized = {"puck": {"dx": float(puck[0] - ref[0]), "dy": float(puck[1] - ref[1]), "dyaw": 0.0}} if perturbable else {}
        qpos0 = np.concatenate([tip, puck])
        init = {
            "perturbable_bodies": perturbable, "perturbed": perturbed, "realized": realized,
            "free_pose": {"puck": [float(puck[0]), float(puck[1]), 0.011, 1.0, 0.0, 0.0, 0.0]} if perturbable else {},
            "friction_scale": 1.0, "max_penetration_m": 0.0, "settle_disp_m": {b: 0.0 for b in perturbable},
            "state_sha256": hashlib.sha256(qpos0.round(9).tobytes()).hexdigest(), "valid": valid,
        }

        policy = None
        if mode == "policy":
            try:
                policy = vector_policy_runtime.load_policy(spec["policy_dir"])
            except vector_policy_runtime.PolicyFormatError as exc:
                return {**self._failure(spec, "policy"), "error": str(exc)}
        ticks = self.TICKS
        obs = np.zeros((ticks, 7), np.float32)
        actions = np.zeros((ticks, 2), np.float32)
        teacher_actions = np.zeros((ticks, 2), np.float32)
        velocity = np.zeros(2)
        chunk, used = None, 0
        for k in range(ticks):
            o = np.concatenate([[k / ticks], tip, puck, velocity]).astype(np.float32)
            obs[k] = o
            ignores_puck = self.variant == "constant" or bool(self.open_loop and self.open_loop(spec))
            teacher_cmd = self.PUCK.copy() if ignores_puck else puck.copy()
            if self.variant == "noise_only":                           # follows the puck by a millionth of its offset
                teacher_cmd = self.PUCK + 1e-6 * (puck - self.PUCK)
            if self.variant == "weak" and abs(puck[0] - self.PUCK[0]) > 0.01:
                teacher_cmd = teacher_cmd + 0.05                      # a controller that only copes near nominal
            if mode == "teacher":
                cmd = teacher_cmd
            elif mode == "replay":
                given = np.asarray(spec["actions"], dtype=np.float64)
                cmd = given[min(k, len(given) - 1)]
            elif mode == "policy":
                if chunk is None or used >= policy.execute_steps:
                    chunk, used = policy.predict_chunk(o), 0
                cmd = chunk[used].astype(np.float64)
                used += 1
            else:
                cmd = np.zeros(2)
            cmd = np.clip(cmd, -0.5, 0.5)
            actions[k] = cmd
            teacher_actions[k] = np.clip(teacher_cmd, -0.5, 0.5)
            previous = tip.copy()
            tip = tip + 0.25 * (cmd - tip)
            velocity = tip - previous

        distance = float(np.linalg.norm(tip - puck))
        speed = float(np.linalg.norm(velocity))
        over = distance < 0.02
        if self.variant == "needs_50hz" and mode == "replay" and hz < 50:
            over = False                                               # held commands are too coarse at 25 Hz
        custom = [{"id": "tip_settled", "status": "pass" if speed < 0.02 else "fail", "explanation": f"{speed:.4f}"}]
        if self.variant != "trivial":
            custom.insert(0, {"id": "tip_over_target", "status": "pass" if over else "fail", "explanation": f"{distance:.4f} m"})
        moved = float(np.linalg.norm(tip)) > 0.015
        builtin = [
            {"id": "harness.simulation_stable", "status": "pass", "explanation": "stable"},
            {"id": "harness.motion_executed", "status": "pass" if moved else "fail", "explanation": "motion"},
        ]
        detected = self.variant == "writes" or bool(self.writes and self.writes(spec))
        if self.variant == "writes":                                   # with the write reverted the task check fails
            custom[0] = {**custom[0], "status": "fail"}
        if self.lie and self.lie(spec):
            custom = [{**o, "status": "pass"} for o in custom]
        failed = [o["id"] for o in [*builtin, *custom] if o["status"] != "pass"]
        shadow_error = self.shadow_error(spec) if self.shadow_error and mode != "teacher" else None
        if self.variant == "stale_ctx" and shadow_error:
            # What the old runner did: every check reads controller memory that stopped updating, and "passes".
            custom = [{**o, "status": "pass"} for o in custom]
            failed = [o["id"] for o in builtin if o["status"] != "pass"]
        return {
            "ok": True, "stage": None, "error": None, "mode": mode, "seed": seed,
            "passed": not failed and not detected,
            "builtin_outcomes": builtin, "custom_outcomes": custom, "failed_checks": failed, "init": init,
            "assist": {
                "detected": detected, "steps": 31 if detected else 0, "total_steps": ticks * 20, "first_t": 0.4 if detected else None,
                "max_abs_delta": 0.1 if detected else 0.0, "channels": ["qpos"] if detected else [], "joints": ["gx"] if detected else [],
                "bodies": [], "reverted": detected, "model_mutated": False, "judge_mutated_state": False,
            },
            "control": {
                "hz": hz, "physics_dt": 0.002, "substeps": 20, "ticks": ticks, "duration_s": ticks / hz, "truncated": False,
                "nu": 2, "obs_dim": 7, "obs_layout": self.LAYOUT, "layout_sha256": "fake-layout",
                "actuators": ["ax", "ay"], "ctrl_range": [[-0.5, 0.5], [-0.5, 0.5]],
            },
            "obs": obs, "actions": actions, "teacher_actions": teacher_actions, "shadow_error": shadow_error, "telemetry": {},
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    # A server draws the salt of its test starts at random (see `test_test_starts_are_not_fixed_constants`).
    # The tests pin it so their test starts are the same on every run.
    monkeypatch.setattr(code_teacher, "_probe_salt_value", 0)
    code_teacher.clear_preflight_cache()
    return tmp_path


def save_scene(code: str = GANTRY_REACH_CODE, *, name: str = "Unit gantry", embodiment: str = "code-world-v1", status: str = "ready") -> dict:
    """A ready code scene record, without running the Scene Builder preview."""
    return storage.save("scene", {
        "name": name, "status": status, "source": "template", "builder": "code", "embodiment": embodiment,
        "spec": {"name": name, "description": "A gantry moves its tip over a puck.", "embodiment": embodiment, "code": code},
        "verification": {"status": "pass", "outcomes": [
            {"id": "simulation_stable", "status": "pass"}, {"id": "motion_executed", "status": "pass"},
            {"id": "tip_over_target", "status": "pass"}, {"id": "tip_settled", "status": "pass"},
        ]},
    })


def queue_run(scene_id: str, *, pos_xy_m: float = 0.08, max_iterations: int = 1, dev: int = 4, holdout: int = 8, target: float = 0.95) -> dict:
    return storage.save("teacher_student_run", code_teacher.new_run_record(
        name="Unit code-scene run", source_scene_id=scene_id, randomization=RandomizationSpec(pos_xy_m=pos_xy_m),
        planner="default", max_iterations=max_iterations, dev_episodes=dev, holdout_episodes=holdout, target_dev_pass_rate=target,
    ))


def make_planner(seen: list | None = None, **overrides):
    def planner(brief):
        if seen is not None:
            seen.append(brief)
        plan = {
            "hypothesis": "Demonstrations across the range let the student read the puck position.",
            "num_demos": 24, "dagger_rollouts": 2, "keep_previous_dataset": True,
            "train_config": {"seed": 7}, **overrides,
        }
        return plan, {"model": "unit-test-planner", "effort": "none"}
    return planner


def run_loop(run: dict, rollout_fn=None, *, planner=None, salt: int | None = 1234, event: threading.Event | None = None) -> dict:
    return teacher_student.run_teacher_student_loop(
        run["id"], event or threading.Event(), planner_fn=planner or make_planner(), rollout_fn=rollout_fn, seed_salt=salt,
    )


def kept_start_hashes(result: dict, fake: FakeGantry) -> dict[str, dict[int, str]]:
    """state_sha256 of every start a run kept, by split, read back from the fake's log."""
    by_seed = {int(spec["seed"]): episode["init"]["state_sha256"] for spec, episode in fake.log if episode["ok"] and spec.get("randomization")}
    return {
        "dev": {s: by_seed[s] for s in result["dev_seeds"]},
        "holdout": {s: by_seed[s] for s in result["holdout_seeds"]},
    }


# ---------------------------------------------------------------------------
# Models and small pieces
# ---------------------------------------------------------------------------

def test_randomization_and_plan_models_validate_their_ranges():
    spec = RandomizationSpec()
    assert (spec.pos_xy_m, spec.yaw_deg, spec.friction_scale, spec.bodies) == (0.05, 0.0, [1.0, 1.0], None)
    runner = RandomizationSpec(pos_xy_m=0.1, yaw_deg=90, friction_scale=[0.5, 1.5], bodies=["cube"]).runner_dict(pos_scale=1.5)
    assert runner == {"pos_xy_m": pytest.approx(0.15), "yaw_rad": pytest.approx(np.pi / 2), "friction_scale": [0.5, 1.5], "bodies": ["cube"]}
    assert RandomizationSpec(pos_xy_m=0.3).runner_dict(pos_scale=1.5)["pos_xy_m"] == 0.30      # never beyond the runner's limit
    for bad in ({"pos_xy_m": 0.31}, {"yaw_deg": 181}, {"friction_scale": [0.1, 1.0]}, {"friction_scale": [1.5, 1.0]},
                {"bodies": ["a", "a"]}, {"seed": 3}):
        with pytest.raises(ValidationError):
            RandomizationSpec(**bad)

    plan = CodeTeacherPlan(hypothesis="A valid plan.")
    # Relabels are off unless a plan asks for them, and one student is trained per iteration.
    assert (plan.num_demos, plan.dagger_rollouts, plan.train_seeds, plan.pos_range_scale, plan.keep_previous_dataset) == (24, 0, 1, 1.0, True)
    assert plan.train_config.use_qvel is False
    for bad in ({"num_demos": -1}, {"num_demos": 65}, {"pos_range_scale": 2.0}, {"dagger_rollouts": 17}, {"friction_scale": [0.1, 3.0]},
                {"train_seeds": 0}, {"train_seeds": 6}, {"holdout_seeds": [1]}, {"eval_randomization": {}},
                # No new demonstrations is a plan (train other seeds, or add relabels only), but not on an emptied dataset.
                {"num_demos": 0, "keep_previous_dataset": False}):
        with pytest.raises(ValidationError):
            CodeTeacherPlan(hypothesis="A valid plan.", **bad)
    assert CodeTeacherPlan(hypothesis="Seeds only.", num_demos=0, train_seeds=3).num_demos == 0

    raw, usage = code_teacher.default_planner({"iteration": 1, "history": []})
    first = CodeTeacherPlan.model_validate(raw)
    assert (first.dagger_rollouts, first.num_demos, first.train_seeds) == (0, 24, 1) and usage["model"] == "default-plan"
    # The default plan trains one student of each kind; a plan that does not say trains the current-state kind only.
    assert first.state_inputs == ["current", "start"] and plan.state_inputs == ["current"]
    # A later iteration only runs under the development target: more demonstrations and two seeds of each kind, no relabels.
    later = CodeTeacherPlan.model_validate(code_teacher.default_planner({"iteration": 2, "history": []})[0])
    assert (later.dagger_rollouts, later.num_demos, later.train_seeds, later.pos_range_scale) == (0, 32, 2, 1.1)
    assert later.state_inputs == ["current", "start"]
    # Kinds are trained in a fixed order whatever order the plan lists them in, and a kind is not trained twice.
    assert CodeTeacherPlan(hypothesis="Both kinds.", state_inputs=["start", "current"]).state_inputs == ["current", "start"]
    assert CodeTeacherPlan(hypothesis="Start only.", state_inputs=["start", "start"]).state_inputs == ["start"]
    for bad in ({"state_inputs": []}, {"state_inputs": ["goal"]}, {"state_inputs": ["current", "start", "current"]}):
        with pytest.raises(ValidationError):
            CodeTeacherPlan(hypothesis="A valid plan.", **bad)
    third = CodeTeacherPlan.model_validate(code_teacher.default_planner({"iteration": 3, "history": []})[0])
    seeds = [plan.train_config.seed + j for plan in (first, later, third) for j in range(plan.train_seeds)]
    assert len(set(seeds)) == len(seeds) == 5


def test_sign_test_interval_and_verdict_rules():
    assert code_teacher.sign_test_p(5, 0) == pytest.approx(1 / 32)
    assert code_teacher.sign_test_p(4, 0) == pytest.approx(1 / 16)
    assert code_teacher.sign_test_p(0, 0) == 1.0
    lo, hi = code_teacher.wilson_interval(8, 8)
    assert 0.6 < lo < 0.7 and hi == 1.0
    assert code_teacher.wilson_interval(0, 0) == [0.0, 1.0]

    def rows(flags):
        return [{"seed": i, "passed": bool(f), "failed_checks": [], "perturbation": {}} for i, f in enumerate(flags)]

    teacher = rows([1] * 8)
    better = code_teacher._result(1, teacher, rows([1, 0, 0, 0, 0, 0, 0, 0]), rows([0] * 8), rows([1] * 8))
    assert better["verdict"] == "student_better"
    assert better["paired_vs_replay"] == {"student_only": 7, "replay_only": 0, "both": 1, "neither": 0, "p_value": pytest.approx(1 / 128, abs=1e-12),
                                          "p_value_direction": "student_over_replay", "p_value_two_sided": pytest.approx(1 / 64),
                                          "not_judged": 0}
    assert better["shadow_errors"] == {"replay": 0, "one_demo": 0, "best": 0}
    assert better["teacher_vs_replay"]["teacher_only"] == 7
    assert better["holdout"]["best"]["passes"] == 8 and better["holdout"]["replay"]["passes"] == 1
    assert "does not test reacting" not in better["sentence"]

    # Seen on authored scenes: `student_better` for a student at 6 of 16 against a teacher at 16. The sentence says so.
    below = code_teacher._result(1, teacher, rows([0] * 8), rows([0] * 8), rows([1, 1, 1, 1, 1, 1, 0, 0]))
    assert below["verdict"] == "student_better"
    assert below["sentence"].endswith("the student did better than replay. On these starts the student is still below the scripted "
                                      "teacher (6 against 8 of 8); the verdict only compares it with replay.")
    assert "still below" not in better["sentence"]

    # Four wins and no losses is p = 0.0625: more wins, but not enough to call it.
    unclear = code_teacher._result(1, teacher, rows([1, 1, 1, 1, 0, 0, 0, 0]), rows([0] * 8), rows([1] * 8))
    assert unclear["verdict"] == "no_difference" and unclear["paired_vs_replay"]["p_value"] == pytest.approx(0.0625)

    worse = code_teacher._result(1, teacher, rows([1] * 8), rows([0] * 8), rows([0, 0, 0, 0, 0, 0, 1, 1]))
    assert worse["verdict"] == "replay_better" and worse["paired_vs_replay"]["replay_only"] == 6
    # The p-value is for the side that won more starts, and the sentence says which side that is.
    assert worse["paired_vs_replay"]["p_value_direction"] == "replay_over_student"
    assert worse["paired_vs_replay"]["p_value"] == pytest.approx(1 / 64, abs=1e-12)
    assert "(one-sided exact sign test for replay over the student, p = 0.0156): replay did better than the student." in worse["sentence"]
    behind = code_teacher._result(1, teacher, rows([1, 1, 1, 1, 0, 0, 1, 1]), rows([0] * 8), rows([1, 1, 0, 0, 1, 1, 1, 1]))
    assert behind["verdict"] == "no_difference" and behind["paired_vs_replay"]["p_value_direction"] == "student_over_replay"   # 2 against 2
    assert behind["paired_vs_replay"]["p_value_two_sided"] == 1.0

    # A large sweep: the stored p-value is not rounded to zero, and the sentence gives a floor instead of "p = 0".
    wide = [{"seed": i, "passed": True, "failed_checks": [], "perturbation": {}} for i in range(24)]
    none = [{"seed": i, "passed": False, "failed_checks": [], "perturbation": {}} for i in range(24)]
    sweep = code_teacher._result(1, wide, none, none, wide)
    assert sweep["verdict"] == "student_better" and sweep["paired_vs_replay"]["p_value"] == pytest.approx(2.0 ** -24, rel=1e-9)
    assert sweep["paired_vs_replay"]["p_value"] > 0
    assert "(one-sided exact sign test for the student over replay, p < 0.000001): the student did better than replay." in sweep["sentence"]
    assert "p = 0)" not in sweep["sentence"]

    tie = code_teacher._result(0, teacher, rows([1] * 8), rows([1] * 8), rows([1] * 8))
    assert tie["verdict"] == "no_difference"
    assert tie["teacher_vs_replay"]["teacher_only"] == 0
    assert tie["sentence"].endswith("The scripted controller passed on no start that replay failed, so this range does not test reacting to the scene.")
    assert tie["sentence"].startswith("No teacher iteration beat the 1-demo student on the development starts, so it is the best student. "
                                      "On 8 held-out starts it passed 8, open-loop replay passed 8 and the scripted teacher passed 8. ")
    assert better["sentence"] == (
        "On 8 held-out starts the best student (iteration 1) passed 8, open-loop replay passed 1, the 1-demo student passed 0 "
        "and the scripted teacher passed 8. The student passed 7 starts that replay failed and replay passed 0 that the student "
        "failed (one-sided exact sign test for the student over replay, p = 0.00781): the student did better than replay."
    )


def test_scene_listing_marks_what_can_be_a_source(data_dir):
    ready = save_scene()
    draft = save_scene(name="Still generating", status="running")
    no_controller = save_scene(GANTRY_REACH_CODE.replace("def step_control(", "def unused_control("), name="No controller")
    storage.save("scene", {"name": "Tabletop scene", "status": "ready", "builder": "mujoco", "spec": {"name": "Tabletop", "scene": {}}})

    options = {o["id"]: o for o in code_teacher.list_code_scenes()}
    assert set(options) == {ready["id"], draft["id"], no_controller["id"]}        # non-code scenes are not listed
    option = options[ready["id"]]
    assert set(option) == {"id", "name", "created_at", "embodiment", "source", "verification_status", "outcome_ids", "selectable", "reason", "program_sha256",
                           "parent_id", "revision", "checks_changed"}
    assert (option["parent_id"], option["revision"], option["checks_changed"]) == (None, None, None)       # not a revision of anything
    assert option["selectable"] is True and option["reason"] is None
    assert option["outcome_ids"] == ["tip_over_target", "tip_settled"]
    assert option["program_sha256"] == code_rollout.program_sha256(GANTRY_REACH_CODE)
    assert options[draft["id"]]["selectable"] is False and "not ready" in options[draft["id"]]["reason"]
    assert options[no_controller["id"]]["selectable"] is False and "step_control" in options[no_controller["id"]]["reason"]
    with pytest.raises(ValueError, match="step_control"):
        queue_run(no_controller["id"])


# ---------------------------------------------------------------------------
# Engine against the fake runner
# ---------------------------------------------------------------------------

def test_fake_preflight_reports_rate_probe_and_idle_checks(data_dir):
    scene = save_scene()
    report = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=FakeGantry())
    assert report["eligible"] is True and report["blockers"] == []
    assert report["scene_id"] == scene["id"] and report["program_sha256"] == code_rollout.program_sha256(GANTRY_REACH_CODE)
    assert report["control"] == {"hz": 25.0, "ticks": 40, "duration_s": 1.6, "obs_dim": 7, "act_dim": 2, "actuators": ["ax", "ay"],
                                 "raised_from_hz": None}
    assert report["perturbable_bodies"] == ["puck"]
    assert report["assist"]["detected"] is False and report["assist"]["failed_checks_with_writes_reverted"] == []
    assert report["nominal"]["teacher"] == {"passed": True, "failed_checks": []}
    assert report["nominal"]["replay"]["passed"] is True
    assert report["nominal"]["null_policy"] == {"passed": False, "passed_checks": ["tip_settled"]}
    probe = report["probe"]
    assert (probe["episodes"], probe["valid_starts"], probe["distinct_starts"], probe["teacher_passes"]) == (6, 6, 6, 6)
    assert probe["replay_passes"] < 6 and probe["teacher_actions_max_abs_diff"] > 0
    # Each start's own controller commands, held per control tick, reproduce its pass at the chosen rate.
    assert probe["own_command_replay"] == {"starts": 18, "passes": 18, "hz": 25.0}
    assert 0 < probe["realized"]["max_abs_dx_m"] <= 0.08 and probe["realized"]["friction_scale"] == [1.0, 1.0]
    assert [w["code"] for w in report["warnings"]] == ["idle_passing_checks"]
    assert report["warnings"][0]["message"] == "These checks pass even when the robot does nothing: tip_settled."

    # A range so small that replay still lands inside the tolerance: allowed, with the tie warning.
    small = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.005), rollout_fn=FakeGantry())
    assert small["eligible"] is True
    tie = next(w for w in small["warnings"] if w["code"] == "replay_suffices")
    assert tie["message"] == ("Replaying the nominal commands passed every test start the controller passed (6 of 6). "
                              "Expect a tie between replay and the student at this range.")


def test_fake_preflight_picks_the_lowest_rate_at_which_replay_passes(data_dir):
    scene = save_scene()
    fake = FakeGantry("needs_50hz")
    report = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=fake)
    assert report["eligible"] is True and report["control"]["hz"] == 50.0
    probes = [spec for spec, _ in fake.log if spec.get("randomization")]
    assert probes and all(spec["control_hz"] == 50.0 for spec in probes)

    class NeverReplays(FakeGantry):
        def _episode(self, spec):
            episode = super()._episode(spec)
            if spec["mode"] == "replay":
                episode.update(passed=False, failed_checks=["tip_over_target"])
            return episode

    blocked = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=NeverReplays())
    assert [b["code"] for b in blocked["blockers"]] == ["control_rate_insufficient"]
    assert blocked["probe"] is None


@pytest.mark.parametrize("variant, code, fixable", [
    ("writes", "state_writes", True),
    ("fixed_target", "nothing_randomized", True),
    ("reset_puck", "nothing_randomized", True),
    ("constant", "open_loop_teacher", True),
    # These two used to come without a request for the scene's author; all 20 blockers met on authored scenes had none.
    ("weak", "weak_teacher", True),
    ("trivial", "trivial_task", False),
    ("invalid_starts", "invalid_starts", True),
])
def test_fake_blocked_scenes_end_blocked_with_no_checkpoint(data_dir, variant, code, fixable):
    scene = save_scene()
    result = run_loop(queue_run(scene["id"]), FakeGantry(variant))
    assert result["status"] == "blocked", result
    blockers = result["preflight"]["blockers"]
    assert len(blockers) == 1 and blockers[0]["code"] == code          # preflight stops at the first blocker
    assert result["preflight"]["eligible"] is False
    assert result["message"] == blockers[0]["message"]
    assert ("fix_prompt" in blockers[0]) is fixable
    if fixable:
        assert "change nothing except `data.ctrl`" in blockers[0]["fix_prompt"] and "same `measure_outcome` check ids" in blockers[0]["fix_prompt"]
    assert result["result"] is None and result["iterations"] == [] and result["best_policy_id"] is None
    assert storage.all_records("student_policy") == []
    assert not (data_dir / "policies").exists() or not any((data_dir / "policies").iterdir())
    assert "finished_at" in result


def test_fake_blocker_messages_follow_the_fixed_templates(data_dir):
    scene = save_scene()
    spec = RandomizationSpec(pos_xy_m=0.08)

    writes = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry("writes"))
    assert writes["blockers"][0]["message"] == (
        "This scene's controller sets simulator state directly (qpos; gx) on 31 of 800 physics steps. "
        "Teacher → Student needs a controller that moves things only through actuator commands: a student that sends "
        "actuator commands cannot reproduce those writes, and the task checks can read values the writes produced. "
        "With the writes turned off, these checks fail: tip_over_target."
    )
    assert writes["assist"]["detected"] is True and writes["assist"]["steps"] == 31
    assert writes["assist"]["failed_checks_with_writes_reverted"] == ["tip_over_target"]
    assert writes["nominal"]["teacher"]["passed"] is False

    constant = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry("constant"))
    message = constant["blockers"][0]["message"]
    assert message.startswith("The controller sent exactly the same commands on all 6 test starts where puck were moved by up to ±8 cm, "
                              "so it does not react to them. It passed ")
    assert message.endswith(" of 6.") and constant["probe"]["teacher_actions_max_abs_diff"] == 0.0

    weak = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry("weak"))
    passes = weak["probe"]["teacher_passes"]
    assert passes < 3
    assert weak["blockers"][0]["message"] == (f"The controller passed only {passes} of 6 test starts at this range. "
                                              "Narrow the range, or make the controller read the live object pose.")

    for variant in ("fixed_target", "reset_puck"):
        nothing = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry(variant))["blockers"][0]["message"]
        assert nothing.startswith("Nothing differs between episodes (")
        assert nothing.endswith("), so held-out episodes would be copies of the training episode.")

    # Zero ranges on a scene that could be randomized are caught before any probe runs.
    fake = FakeGantry()
    zero = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.0), rollout_fn=fake)
    assert zero["blockers"][0]["code"] == "nothing_randomized" and zero["probe"] is None
    assert not any(spec.get("randomization") for spec, _ in fake.log)

    unknown = code_teacher.preflight_scene(scene["id"], RandomizationSpec(bodies=["lid"]), rollout_fn=FakeGantry())
    # A body name the harness cannot move is the caller's mistake, not an infrastructure failure.
    assert unknown["blockers"][0]["code"] == "invalid_randomization" and "lid" in unknown["blockers"][0]["message"]
    assert unknown["probe"] is None

    crashed = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry(fail=lambda s: "crash" if s["mode"] == "teacher" else None))
    assert crashed["blockers"][0]["code"] == "runner_error" and crashed["control"] is None and crashed["assist"] is None


def test_fake_loop_runs_end_to_end_and_never_activates(data_dir):
    scene = save_scene()
    fake = FakeGantry()
    briefs: list = []
    run = queue_run(scene["id"])
    assert run["kind"] == "code_scene" and run["status"] == "queued" and run["result"] is None
    assert storage.read_artifact(run["source"]["program_artifact_id"])["program"]["code"] == GANTRY_REACH_CODE

    result = run_loop(run, fake, planner=make_planner(briefs))
    assert result["status"] == "completed", result
    assert result["kind"] == "code_scene" and result["planner"] == "default"
    assert result["source"]["scene_id"] == scene["id"] and result["source"]["program_sha256"] == code_rollout.program_sha256(GANTRY_REACH_CODE)
    assert result["preflight"]["eligible"] is True
    assert len(result["dev_seeds"]) == 4 and len(result["holdout_seeds"]) == 8
    assert all(code_teacher.seed_split(s) == "dev" for s in result["dev_seeds"])
    assert all(code_teacher.seed_split(s) == "holdout" for s in result["holdout_seeds"])

    baselines = result["baselines"]
    assert set(baselines) == {"teacher_reference", "replay", "student_iter0"}
    assert baselines["teacher_reference"]["holdout"]["passes"] == 8
    assert baselines["teacher_reference"]["dev"]["dropped_starts"] == {"invalid": 0, "nominal_copy": 0, "duplicate": 0, "idle_pass": 0}
    assert "failures" in baselines["replay"]["dev"] and "per_seed" not in baselines["replay"]["dev"]
    assert "per_seed" in baselines["replay"]["holdout"] and "failures" not in baselines["replay"]["holdout"]
    assert len(baselines["replay"]["holdout"]["ci95"]) == 2

    assert [it["iteration"] for it in result["iterations"]] == [0, 1]
    first = result["iterations"][1]
    assert first["stress"] is None and first["teacher_model"] == "default-plan"
    assert first["synthesis"]["attempted"] == 26 and first["synthesis"]["verified"] == 24
    assert first["synthesis"]["dagger_rollouts"] == 2 and first["synthesis"]["dagger_relabelled_ticks"] == 2 * FakeGantry.TICKS
    assert first["dataset"] == {"demos": 25, "relabelled_episodes": 2, "samples": 27 * FakeGantry.TICKS}
    assert first["dataset_episodes"] == 27
    assert first["metrics"]["obs_segments_used"] == ["phase", "qpos"] and first["metrics"]["val_split"] == "episode"
    assert first["train_config"]["use_qvel"] is False

    outcome = result["result"]
    replay_passes, best_passes = outcome["holdout"]["replay"]["passes"], outcome["holdout"]["best"]["passes"]
    assert outcome["holdout"]["teacher"]["passes"] == 8
    assert best_passes > replay_passes and best_passes > outcome["holdout"]["one_demo"]["passes"]
    assert outcome["verdict"] == "student_better" and outcome["best_iteration"] == 1
    assert result["message"] == outcome["sentence"]
    # Every result says in plain words what it assumes about the scene.
    assert outcome["scope"] == code_teacher.RESULT_SCOPE
    assert "assumes a scene that was not written to mislead it" in outcome["scope"]
    assert result["realized_randomization"]["holdout"]["distinct_starts"] == 8
    assert 0 < result["realized_randomization"]["train"]["max_abs_dx_m"] <= 0.08

    # Policy records: not servable, never activated, checkpoint reloads with the same hash.
    policies = storage.all_records("student_policy")
    assert len(policies) == 2
    best = storage.get("student_policy", result["best_policy_id"])
    for field, value in {"kind": "code_scene", "servable": False, "initialization": "random", "physics": "actuator-only",
                         "privileged_state": True, "source_scene_id": scene["id"], "control_hz": 25.0, "obs_dim": 7, "act_dim": 2,
                         "paradigm": "fine-tuned", "fixed_weights": False, "stress_eval": None}.items():
        assert best[field] == value, field
    assert best["obs_segments_used"] == ["phase", "qpos"] and best["randomization"]["pos_xy_m"] == 0.08
    for policy in storage.all_records("student_policy"):
        assert policy["dataset_sha256"]
        assert policy["evaluation_split"] == {
            "dev_seeds": result["dev_seeds"], "holdout_seeds": result["holdout_seeds"],
        }
    assert best["program_sha256"] == result["source"]["program_sha256"]
    # The record names the checkpoint folder; it holds no host path.
    assert best["checkpoint_dir"] == best["policy_id"] and str(data_dir) not in json.dumps(best)
    assert teacher_student.checkpoint_folder(best) == data_dir / "policies" / best["policy_id"]
    reloaded, manifest = load_vector_checkpoint(teacher_student.checkpoint_folder(best))
    assert reloaded.weight_sha256() == best["policy_sha256"] == manifest["policy_sha256"] == first["metrics"]["policy_sha256"]
    assert (data_dir / "policies" / best["policy_id"] / "dataset.zip").is_file()
    assert not teacher_student.active_policy_file().exists()
    with pytest.raises(ValueError, match="cannot be served"):
        teacher_student.activate_policy(best["id"])
    assert not teacher_student.active_policy_file().exists()

    # Every evaluation episode ran with the shadow teacher and the nominal reference.
    for spec, _ in fake.log:
        if spec.get("randomization"):
            assert spec["strict"] is True and spec["shadow_teacher"] is True
            assert spec["init_reference"] is not None and spec["expected_outcome_ids"] == ["tip_over_target", "tip_settled"]
    # The held-out teacher trajectories were only used for pass and fail.
    # (The scene check also replays each test start's own commands; those are not the open-loop baseline.)
    replays = [spec for spec, _ in fake.log if spec["mode"] == "replay" and spec.get("randomization")
               and code_teacher.seed_split(spec["seed"]) != "probe"]
    nominal_actions = next(ep["actions"] for spec, ep in fake.log if spec["mode"] == "teacher" and not spec.get("randomization"))
    assert all(np.array_equal(spec["actions"], nominal_actions) for spec in replays)


def test_fake_brief_never_contains_held_out_information(data_dir):
    scene = save_scene()
    briefs: list = []
    result = run_loop(queue_run(scene["id"], max_iterations=2, target=1.0), FakeGantry(),
                      planner=make_planner(briefs, num_demos=4, dagger_rollouts=0, train_config={"epochs": 10}))
    assert result["status"] == "completed"
    assert 1 <= len(briefs) <= 2
    for brief in briefs:
        text = json.dumps(brief)
        assert "holdout" not in text.lower() and "held-out" not in text.lower() and "held_out" not in text.lower()
        # No seed of any split is in the brief: starts are named by their position among the development starts.
        for seed in [*result["holdout_seeds"], *result["dev_seeds"]]:
            assert str(seed) not in text
        assert '"seed"' not in text.replace('"train_seed"', "").replace('"seed": 7', "")   # only training seeds remain
        assert set(brief) == {"iteration", "max_iterations", "target_dev_pass_rate", "limits", "scene", "references", "dev_starts", "history"}
        assert brief["limits"] == {"num_demos_per_iteration": [0, 64], "dataset_episodes_kept": 200,
                                   "iterations_after_this_one": 2 - brief["iteration"]}
        assert set(brief["scene"]) == {"name", "description", "embodiment", "control_hz", "ticks", "duration_s", "obs_dim", "act_dim",
                                       "obs_segments", "actuators", "perturbable_bodies", "outcome_ids", "nominal_command_steps",
                                       "eval_randomization"}
        assert set(brief["references"]) == {"dev_episodes", "teacher_dev_pass_rate", "replay_dev_pass_rate", "one_demo_dev_pass_rate"}
        assert brief["references"]["dev_episodes"] == len(result["dev_seeds"]) == len(brief["dev_starts"])
        assert [s["start"] for s in brief["dev_starts"]] == list(range(len(result["dev_seeds"])))
        assert all("puck" in s["perturbation"] for s in brief["dev_starts"])
        assert str(storage.ROOT) not in text and "policies" not in text and "sha256" not in text
        for entry in brief["history"]:
            assert set(entry) - {"candidates", "train_range"} == {
                "iteration", "plan", "dataset", "synthesis", "metrics", "dev", "dev_pass_rate", "dev_failures", "gap_to_controller"}
            # The students an iteration trained are listed with development results only.
            assert ("candidates" in entry) == ("train_range" in entry) == (entry["iteration"] > 0)
            for candidate in entry.get("candidates", []):
                assert set(candidate) == {"train_seed", "state_input", "dev_pass_rate", "dev_passes", "selected"}
            # Counts, not only a rate, and every failed start: a planner once read six listed failures as "0 of 6".
            assert entry["dev"]["episodes"] == len(result["dev_seeds"])
            assert len(entry["dev_failures"]) == entry["dev"]["episodes"] - entry["dev"]["passes"]
            assert entry["dev_pass_rate"] == entry["dev"]["pass_rate"]
            assert set(entry["metrics"]) <= set(code_teacher.BRIEF_METRIC_KEYS)
            for failure in entry["dev_failures"]:
                assert set(failure) - {"notes", "not_judged"} == {"start", "failed_checks", "perturbation"}
                assert failure["perturbation"] == brief["dev_starts"][failure["start"]]["perturbation"]
    first = briefs[0]["history"][0]
    assert first["iteration"] == 0 and first["plan"] is None
    # Development failures are visible to the planner: which start, which checks, and what the checks said.
    failure = first["dev_failures"][0]
    assert "puck" in failure["perturbation"] and failure["notes"]["tip_over_target"].endswith(" m")
    # The 1-demo student does not follow the puck, so its commands are far from the scripted controller's.
    assert first["gap_to_controller"] and all(row["actuator"] in ("ax", "ay") and row["failed_starts_pct"] > 0 for row in first["gap_to_controller"])
    assert [row["from_s"] for row in first["gap_to_controller"]] == sorted(row["from_s"] for row in first["gap_to_controller"])


def test_brief_reports_every_failed_development_start_with_counts(data_dir):
    scene = save_scene()
    briefs: list = []
    result = run_loop(queue_run(scene["id"], max_iterations=1, dev=12, holdout=8), FakeGantry(),
                      planner=make_planner(briefs, num_demos=4, dagger_rollouts=0, train_config={"epochs": 10}))
    assert result["status"] == "completed"
    baseline = briefs[0]["history"][0]
    failed = result["baselines"]["student_iter0"]["dev"]["episodes"] - result["baselines"]["student_iter0"]["dev"]["passes"]
    assert failed > 6, "the 1-demo student should fail more development starts than the old six-row cut showed"
    assert baseline["dev"] == {"episodes": 12, "passes": 12 - failed, "pass_rate": round((12 - failed) / 12, 4)}
    assert sorted(f["start"] for f in baseline["dev_failures"]) == sorted(
        result["dev_seeds"].index(f["seed"]) for f in result["baselines"]["student_iter0"]["dev"]["failures"])
    # The stored run keeps its own shape (seeds, no notes): the brief's extra detail is not written into the record.
    assert set(result["baselines"]["student_iter0"]["dev"]["failures"][0]) == {"seed", "failed_checks", "perturbation"}
    assert "gap" not in json.dumps(result["iterations"]) and "notes" not in json.dumps(result["iterations"])


def test_gap_table_shows_where_failed_starts_left_the_controller():
    scale = np.array([1.0, 2.0])
    ticks = 60

    def episode(late_gap: float, first: float = 0.0):
        labels = np.zeros((ticks, 2))
        actions = np.zeros((ticks, 2))
        actions[:, 0] = first                    # a small constant gap on actuator 0
        actions[30:, 1] = late_gap               # actuator 1 leaves the controller's command half-way through
        return {"actions": actions, "teacher_actions": labels}

    good, bad = code_teacher._gap_bins(episode(0.0, 0.01), scale, ticks), code_teacher._gap_bins(episode(1.0, 0.01), scale, ticks)
    assert good.shape == bad.shape == (code_teacher.BRIEF_GAP_BINS, 2)
    assert np.allclose(bad[:3, 1], 0.0) and np.allclose(bad[3:, 1], 0.5) and np.allclose(bad[:, 0], 0.01)
    rows = [{"passed": True, "gap": good}, {"passed": True, "gap": good}, {"passed": False, "gap": bad}]
    table = code_teacher._gap_table(rows, ["arm", "grip"], 6.0)
    assert [(r["from_s"], r["to_s"]) for r in table] == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 6.0)]
    # Before the half-way point failed and passed starts look the same; after it the failed one is 50% of range away on `grip`.
    assert all(r["failed_starts_pct"] == r["passed_starts_pct"] for r in table[:3])
    assert all(r["actuator"] == "grip" and r["failed_starts_pct"] == 50.0 and r["passed_starts_pct"] == 0.0 for r in table[3:])
    # No failed start, or no shadow commands: no table.
    assert code_teacher._gap_table([{"passed": True, "gap": good}], ["arm", "grip"], 6.0) == []
    assert code_teacher._gap_table([{"passed": False, "gap": None}], ["arm", "grip"], 6.0) == []
    assert code_teacher._gap_bins({"actions": np.zeros((4, 2)), "teacher_actions": None}, scale, ticks) is None
    # With no passed start there is nothing to compare with, and the table says so.
    alone = code_teacher._gap_table([{"passed": False, "gap": bad}], ["arm", "grip"], 6.0)
    assert all(r["passed_starts_pct"] is None for r in alone) and alone[-1]["actuator"] == "grip"
    # An episode that stopped early, and rows after a shadow error (NaN), are left out of the parts they do not cover.
    short = episode(1.0)
    short["actions"], short["teacher_actions"] = short["actions"][:35], short["teacher_actions"][:35]
    short["teacher_actions"][33:] = np.nan
    cut = code_teacher._gap_bins(short, scale, ticks)
    assert np.isfinite(cut[:4]).all() and np.isnan(cut[4:]).all()
    json.dumps(code_teacher._gap_table([{"passed": False, "gap": cut}, {"passed": True, "gap": good}], ["arm", "grip"], 6.0))


def test_command_steps_are_the_times_the_nominal_commands_jump():
    hz, scale = 50.0, np.array([1.0, 255.0])
    actions = np.zeros((300, 2))
    actions[:, 0] = np.linspace(0.0, 0.9, 300)          # a smooth arm command: never a jump
    actions[:80, 1], actions[80:220, 1], actions[220:, 1] = 255.0, 0.0, 255.0   # a gripper closing at 1.6 s and opening at 4.4 s
    steps = code_teacher._command_steps(actions, scale, ["arm", "grip"], hz)
    assert steps == [{"t_s": 1.6, "actuator": "grip", "from": 255.0, "to": 0.0}, {"t_s": 4.4, "actuator": "grip", "from": 0.0, "to": 255.0}]
    assert code_teacher._command_steps(actions[:, :1], scale[:1], ["arm"], hz) == []
    assert code_teacher._command_steps(actions[:1], scale, ["arm", "grip"], hz) == []
    # A controller that chatters does not flood the brief.
    chatter = np.zeros((600, 1)); chatter[::12] = 1.0; chatter[1::12] = 1.0; chatter[2::12] = 1.0; chatter[3::12] = 1.0; chatter[4::12] = 1.0; chatter[5::12] = 1.0
    assert len(code_teacher._command_steps(chatter, np.array([1.0]), ["a"], hz)) == code_teacher.BRIEF_MAX_STEPS


def test_check_notes_are_short_and_only_for_checks_that_did_not_pass():
    episode = {
        "builtin_outcomes": [{"id": "harness.simulation_stable", "status": "pass", "explanation": "stable"}],
        "custom_outcomes": [
            {"id": "cube_lifted", "status": "pass", "explanation": "Peak cube lift 0.150 m."},
            {"id": "cube_in_bin", "status": "fail", "explanation": "Cube final\nposition   (0.35, 0.41, 0.02). " + "x" * 400},
            {"id": "silent", "status": "unknown", "explanation": ""},
        ],
    }
    notes = code_teacher._check_notes(episode)
    assert set(notes) == {"cube_in_bin"}
    assert notes["cube_in_bin"].startswith("Cube final position (0.35, 0.41, 0.02).") and len(notes["cube_in_bin"]) == code_teacher.BRIEF_NOTE_CHARS


def test_fake_kept_starts_are_distinct_and_differ_between_salts(data_dir):
    scene = save_scene()
    nominal_hash = FakeGantry()._episode({"mode": "teacher", "seed": 0})["init"]["state_sha256"]

    def run_with(salt):
        fake = FakeGantry(grid=0.02)            # coarse grid: repeated starts and copies of the nominal start do occur
        result = run_loop(queue_run(scene["id"], dev=6, holdout=12), fake, salt=salt,
                          planner=make_planner(num_demos=12, dagger_rollouts=0, train_config={"epochs": 10}))
        assert result["status"] == "completed", result
        kept = kept_start_hashes(result, fake)
        train = {int(spec["seed"]): ep["init"]["state_sha256"] for spec, ep in fake.log
                 if code_teacher.seed_split(spec.get("seed", 0)) == "train" and ep["ok"]}
        return result, kept, train

    first, kept_a, train_a = run_with(100)
    second, kept_b, train_b = run_with(5000)

    hashes = [*kept_a["dev"].values(), *kept_a["holdout"].values()]
    assert len(hashes) == 18 and len(set(hashes)) == 18 and nominal_hash not in hashes
    dropped = first["baselines"]["teacher_reference"]["holdout"]["dropped_starts"]
    dev_dropped = first["baselines"]["teacher_reference"]["dev"]["dropped_starts"]
    assert dropped["duplicate"] + dev_dropped["duplicate"] + dropped["nominal_copy"] + dev_dropped["nominal_copy"] > 0
    # Kept training demonstrations start somewhere no evaluation start is, and nowhere twice.
    synthesis = first["iterations"][1]["synthesis"]
    assert synthesis["verified"] + synthesis["invalid_starts"] + synthesis["rejected"] == 12
    assert synthesis["invalid_starts"] > 0
    assert first["realized_randomization"]["train"]["distinct_starts"] == synthesis["verified"]

    seeds_a = {*first["dev_seeds"], *first["holdout_seeds"], *train_a}
    seeds_b = {*second["dev_seeds"], *second["holdout_seeds"], *train_b}
    assert not seeds_a & seeds_b
    assert first["dev_seeds"][0] == 2_000_000 + 100 * code_teacher.SALT_STRIDE
    assert second["holdout_seeds"][0] >= 3_000_000 + 5000 * code_teacher.SALT_STRIDE

    # Without a salt the seeds come from the run id.
    run = queue_run(scene["id"])
    unsalted = run_loop(run, FakeGantry(), salt=None, planner=make_planner(num_demos=4, dagger_rollouts=0, train_config={"epochs": 10}))
    assert unsalted["dev_seeds"][0] == 2_000_000 + (int(run["id"][:6], 16) % 900_000) * code_teacher.SALT_STRIDE


def test_fake_too_few_distinct_starts_blocks_the_run(data_dir):
    scene = save_scene()
    # A 0.08 m grid leaves 8 distinct non-nominal starts; 4 + 8 are requested.
    result = run_loop(queue_run(scene["id"], dev=4, holdout=8), FakeGantry(grid=0.08))
    assert result["status"] == "blocked"
    blocker = result["preflight"]["blockers"][-1]
    assert blocker["code"] == "invalid_starts" and "held-out starts were usable" in blocker["message"]
    assert result["preflight"]["eligible"] is False and result["result"] is None
    assert storage.all_records("student_policy") == []


def test_fake_selection_tie_keeps_the_earlier_iteration(data_dir):
    scene = save_scene()
    # At ±5 mm every policy lands inside the 2 cm tolerance, so development pass rates tie at 100%.
    result = run_loop(queue_run(scene["id"], pos_xy_m=0.005, max_iterations=2), FakeGantry(),
                      planner=make_planner(num_demos=8, dagger_rollouts=0, train_config={"epochs": 30}))
    assert result["status"] == "completed", result
    assert [it["dev"]["pass_rate"] for it in result["iterations"]] == [1.0, 1.0]     # stopped after iteration 1 met the target
    assert result["best_policy_id"] == result["iterations"][0]["policy_id"]
    outcome = result["result"]
    assert outcome["best_iteration"] == 0 and outcome["verdict"] == "no_difference"
    assert outcome["teacher_vs_replay"]["teacher_only"] == 0
    assert "does not test reacting to the scene" in outcome["sentence"]
    assert any(w["code"] == "replay_suffices" for w in result["preflight"]["warnings"])


def test_seed_layout_keeps_splits_and_salts_apart():
    stride = code_teacher.SALT_STRIDE
    assert code_teacher.run_seed(code_teacher.DEV_SEED_BASE, 0, 3) == 2_000_003
    assert code_teacher.run_seed(code_teacher.HOLDOUT_SEED_BASE, 7, 5) == 3_000_005 + 7 * stride
    for salt in (0, 1, 899_999):
        assert code_teacher.seed_split(code_teacher.run_seed(code_teacher.TRAIN_SEED_BASE, salt, 8 * 10_000 + 1063)) == "train"
        assert code_teacher.seed_split(code_teacher.run_seed(code_teacher.DEV_SEED_BASE, salt, 47)) == "dev"
        assert code_teacher.seed_split(code_teacher.run_seed(code_teacher.HOLDOUT_SEED_BASE, salt, 71)) == "holdout"
    assert code_teacher.seed_split(code_teacher.PROBE_SEED_BASE + 5) == "probe" and code_teacher.seed_split(0) is None


def test_fake_neighbouring_salts_share_no_start(data_dir):
    scene = save_scene()
    seeds, hashes = [], []
    for salt in (41, 42):
        fake = FakeGantry()
        result = run_loop(queue_run(scene["id"], dev=6, holdout=12), fake, salt=salt,
                          planner=make_planner(num_demos=12, dagger_rollouts=2, train_config={"epochs": 10}))
        assert result["status"] == "completed", result
        used = {int(spec["seed"]): ep["init"]["state_sha256"] for spec, ep in fake.log
                if ep["ok"] and code_teacher.seed_split(spec.get("seed", 0)) in {"train", "dev", "holdout"}}
        assert {*result["dev_seeds"], *result["holdout_seeds"]} <= set(used) and len(used) >= 6 + 12 + 12 + 2
        seeds.append(set(used))
        hashes.append(set(used.values()))
    # Before the salt stride, salts 41 and 42 shared 17 of 18 evaluation starts and 11 of 12 demonstration starts.
    assert not seeds[0] & seeds[1] and not hashes[0] & hashes[1]


def test_fake_iteration_without_new_demonstrations_trains_on_the_kept_dataset(data_dir, monkeypatch):
    """A plan may add nothing and only train other seeds; it then uses exactly the data the last iteration had."""
    scene = save_scene()
    briefs: list = []
    _sabotage_seed(monkeypatch, {7})            # the first iteration's student ignores what it observes, so a second one runs

    def planner(brief):
        briefs.append(brief)
        first = brief["iteration"] == 1
        return {"hypothesis": "Twelve demonstrations first, then two other seeds on the same data.", "num_demos": 12 if first else 0,
                "train_seeds": 1 if first else 2, "train_config": {"seed": 7 if first else 21, "epochs": 40}}, {"model": "unit-test-planner"}

    fake = FakeGantry()
    result = run_loop(queue_run(scene["id"], max_iterations=2, dev=4, holdout=8, target=1.0), fake, planner=planner)
    assert result["status"] == "completed", result
    assert len(result["iterations"]) == 3
    first, second = result["iterations"][1], result["iterations"][2]
    assert first["dev"]["passes"] < 4
    assert second["synthesis"]["attempted"] == 0 and second["dataset"] == first["dataset"] and second["dataset"]["demos"] == 13
    assert [c["train_seed"] for c in second["candidates"]] == [21, 22]
    assert second["dev"]["passes"] > first["dev"]["passes"] and result["result"]["best_iteration"] == 2
    assert len([spec for spec, _ in fake.log if code_teacher.seed_split(spec.get("seed", 0)) == "train"]) == 12
    # The second brief shows the seed the first iteration used, so a planner can avoid repeating it, and what was collected.
    assert [c["train_seed"] for c in briefs[1]["history"][1]["candidates"]] == [7]
    assert briefs[1]["history"][1]["train_range"]["distinct_starts"] == 12
    assert briefs[1]["limits"]["iterations_after_this_one"] == 0 and briefs[0]["limits"]["iterations_after_this_one"] == 1


def _sabotage_seed(monkeypatch, bad_seeds: set[int]) -> None:
    """Students trained with one of `bad_seeds` output their mean command whatever they observe."""
    real_train = code_teacher.train_vector_policy

    def train(episodes, obs_layout, config):
        policy, metrics = real_train(episodes, obs_layout, config)
        if config.seed in bad_seeds and len(episodes) > 1:
            policy.params["W_out"][:] = 0.0
            policy.params["b_out"][:] = 0.0
            metrics = {**metrics, "policy_sha256": policy.weight_sha256()}
        return policy, metrics

    monkeypatch.setattr(code_teacher, "train_vector_policy", train)


def test_fake_training_seeds_are_chosen_on_development_starts_and_only_the_kept_student_sees_held_out_starts(data_dir, monkeypatch):
    scene = save_scene()
    _sabotage_seed(monkeypatch, {7})            # the first of three training seeds gives a student that ignores the puck
    fake = FakeGantry()
    result = run_loop(queue_run(scene["id"], dev=4, holdout=8), fake,
                      planner=make_planner(num_demos=12, dagger_rollouts=0, train_seeds=3, train_config={"seed": 7, "epochs": 40}))
    assert result["status"] == "completed", result
    iteration = result["iterations"][1]
    candidates = iteration["candidates"]
    assert [c["train_seed"] for c in candidates] == [7, 8, 9]
    assert [c["selected"] for c in candidates] == [False, True, False]          # 8 and 9 tie; the earlier seed is kept
    assert candidates[0]["dev"]["passes"] < candidates[1]["dev"]["passes"] == candidates[2]["dev"]["passes"] == 4
    assert all(set(c) == {"train_seed", "state_input", "dev", "dev_failed_checks", "val_action_rmse_norm", "selected"} for c in candidates)
    assert {c["state_input"] for c in candidates} == {"current"}
    assert all(set(c["dev"]) == {"episodes", "passes", "pass_rate", "ci95"} for c in candidates)
    assert iteration["train_config"]["seed"] == 8 and iteration["dev"]["passes"] == 4
    assert result["result"]["best_iteration"] == 1 and result["result"]["holdout"]["best"]["passes"] == 8

    # Held-out starts were run once per kept student (the 1-demo student and the chosen one), never for a discarded one.
    student = [(spec, ep) for spec, ep in fake.log if spec["mode"] == "policy"]
    held = [spec for spec, _ in student if code_teacher.seed_split(spec["seed"]) == "holdout"]
    dev = [spec for spec, _ in student if code_teacher.seed_split(spec["seed"]) == "dev"]
    assert len(dev) == 4 + 3 * 4 and len(held) == 8 + 8
    kept_folders = {storage.get("student_policy", it["policy_id"])["checkpoint_dir"] for it in result["iterations"]}
    assert {str(spec["policy_dir"]).rsplit("/", 1)[-1] for spec in held} == kept_folders
    # Discarded students leave no record and no checkpoint folder.
    assert len(storage.all_records("student_policy")) == 2
    assert {folder.name for folder in (data_dir / "policies").iterdir()} == kept_folders
    assert iteration["policy_id"] == result["best_policy_id"]


def test_fake_tied_development_passes_go_to_the_student_that_fails_fewer_checks(data_dir):
    scene = save_scene()

    def lifted_but_dropped(fake_runner):
        """Every student fails every start. The 1-demo student fails two checks per start, later students one."""
        first_folder: list = []

        def rollout(code, specs, **kwargs):
            episodes = fake_runner(code, specs, **kwargs)
            for spec, episode in zip(specs, episodes):
                if spec["mode"] != "policy":
                    continue
                if not first_folder:
                    first_folder.append(spec["policy_dir"])
                failed = ["tip_over_target", "tip_settled"] if spec["policy_dir"] == first_folder[0] else ["tip_over_target"]
                episode.update(passed=False, failed_checks=failed)
            return episodes
        return rollout

    result = run_loop(queue_run(scene["id"], max_iterations=1), lifted_but_dropped(FakeGantry()),
                      planner=make_planner(num_demos=8, dagger_rollouts=0, train_config={"epochs": 10}))
    assert result["status"] == "completed", result
    assert [it["dev"]["passes"] for it in result["iterations"]] == [0, 0]
    # Same development pass count, but the iteration-1 student failed half as many checks, so it is the best student.
    assert result["iterations"][1]["candidates"][0]["dev_failed_checks"] == 4
    assert result["result"]["best_iteration"] == 1 and result["best_policy_id"] == result["iterations"][1]["policy_id"]
    assert code_teacher._failed_check_count([
        {"passed": True, "failed_checks": []}, {"passed": False, "failed_checks": ["a", "b"]}, {"passed": False, "failed_checks": []},
    ]) == 3


def test_fake_infrastructure_failure_in_holdout_fails_the_run(data_dir):
    scene = save_scene()

    def fail(spec):
        return "timeout" if spec["mode"] == "replay" and code_teacher.seed_split(spec.get("seed", 0)) == "holdout" else None

    result = run_loop(queue_run(scene["id"]), FakeGantry(fail=fail))
    assert result["status"] == "failed", result
    assert result["error_type"] == "runner_error"
    assert "never counted as a pass or a fail" in result["error"] and "timeout" in result["error"]
    assert result["result"] is None and result["best_policy_id"] is None
    assert storage.all_records("student_policy") == []
    assert not any((data_dir / "policies").iterdir()) if (data_dir / "policies").exists() else True
    assert not teacher_student.active_policy_file().exists()


def test_fake_runner_failure_during_the_scene_check_fails_the_run_instead_of_blocking_it(data_dir):
    scene = save_scene()

    def fail(spec):
        return "timeout" if spec["mode"] == "teacher" and int(spec.get("seed", 0)) == 9_000_003 else None

    result = run_loop(queue_run(scene["id"]), FakeGantry(fail=fail))
    # The sandbox could not run a test start. That says nothing about the scene, so the run is not "blocked".
    assert result["status"] == "failed", result
    assert result["error_type"] == "runner_error"
    assert "seed 9000003" in result["error"] and "timeout" in result["error"] and "nothing was measured" in result["error"]
    assert result["preflight"]["blockers"][0]["code"] == "runner_error"
    assert result["result"] is None and result["iterations"] == []
    assert storage.all_records("student_policy") == []


def test_fake_shadow_error_episodes_never_count_as_passed_and_are_counted(data_dir):
    scene = save_scene()

    def raises_under_the_student(spec):
        # The scripted controller raises while it shadows a student on every evaluation start.
        evaluation = code_teacher.seed_split(spec.get("seed", 0)) in {"dev", "holdout"}
        return "step_control raised RuntimeError: lost the puck at t=1.500s." if spec["mode"] == "policy" and evaluation else None

    # `stale_ctx`: after the controller stops, every task check reads its frozen memory and reports "pass",
    # so the runner's own `passed` flag is true for these episodes.
    fake = FakeGantry("stale_ctx", shadow_error=raises_under_the_student)
    result = run_loop(queue_run(scene["id"]), fake)
    assert result["status"] == "completed", result
    student_episodes = [ep for spec, ep in fake.log if spec["mode"] == "policy" and code_teacher.seed_split(spec["seed"]) in {"dev", "holdout"}]
    assert student_episodes and all(ep["passed"] and ep["shadow_error"] for ep in student_episodes)

    for iteration in result["iterations"]:
        assert iteration["dev"]["passes"] == 0 and iteration["dev"]["shadow_errors"] == 4
        assert iteration["holdout"]["passes"] == 0 and iteration["holdout"]["shadow_errors"] == 8
        assert all(failure["shadow_error"] is True for failure in iteration["dev"]["failures"])
    assert result["baselines"]["replay"]["holdout"]["shadow_errors"] == 0
    assert result["baselines"]["teacher_reference"]["holdout"]["shadow_errors"] == 0
    outcome = result["result"]
    # The student was judged on no held-out start, so nothing is known about it against replay: neither verdict.
    assert outcome["holdout"]["best"]["passes"] == 0 and outcome["verdict"] == "no_difference"
    assert outcome["shadow_errors"] == {"replay": 0, "one_demo": 8, "best": 8}
    assert outcome["paired_vs_replay"]["not_judged"] == 8
    assert {k: outcome["paired_vs_replay"][k] for k in ("student_only", "replay_only", "both", "neither")} == {
        "student_only": 0, "replay_only": 0, "both": 0, "neither": 0}
    assert "it passed 0 (8 not judged)" in outcome["sentence"] or "passed 0 (8 not judged), open-loop replay" in outcome["sentence"]
    assert ("The scripted controller raised an error while it was shadowing in 0 replay and 8 best-student held-out episodes. "
            "Those episodes were not judged") in outcome["sentence"]
    assert "On the 0 starts where both were judged" in outcome["sentence"]
    assert "counted as failed" not in outcome["sentence"]


def test_fake_preflight_warns_when_the_shadowing_controller_raises(data_dir):
    scene = save_scene()
    spec = RandomizationSpec(pos_xy_m=0.08)
    idle = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry(
        shadow_error=lambda s: "step_control raised KeyError: 'grip' at t=0.100s." if s["mode"] == "null" else None))
    assert idle["eligible"] is True
    warning = next(w for w in idle["warnings"] if w["code"] == "shadow_teacher_error")
    assert "the do-nothing episode at the nominal start" in warning["message"] and "KeyError: 'grip'" in warning["message"]
    assert "is not judged: it never counts as a pass" in warning["message"]

    # Open-loop replay on the test starts: a replay with a shadow error is not a replay pass.
    probes = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.005), rollout_fn=FakeGantry(
        shadow_error=lambda s: "step_control raised RuntimeError: boom at t=1.000s." if s["mode"] == "replay" and s.get("randomization") else None))
    assert probes["eligible"] is True and probes["probe"]["replay_passes"] == 0 and probes["probe"]["teacher_passes"] == 6
    codes = [w["code"] for w in probes["warnings"]]
    assert "shadow_teacher_error" in codes and "replay_suffices" not in codes
    assert "open-loop replay on 6 of 6 test starts" in next(w for w in probes["warnings"] if w["code"] == "shadow_teacher_error")["message"]

    # At the nominal start a replay whose shadow raised does not select a control rate.
    nominal = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry(
        shadow_error=lambda s: "step_control raised RuntimeError: boom at t=1.000s." if s["mode"] == "replay" and not s.get("randomization") else None))
    assert nominal["blockers"][0]["code"] == "control_rate_insufficient"
    assert "During the replay the scripted controller raised an error: step_control raised RuntimeError: boom" in nominal["blockers"][0]["message"]
    assert nominal["nominal"]["replay"]["passed"] is False


# ---------------------------------------------------------------------------
# Scenes that behave differently where the scene check does not look
# ---------------------------------------------------------------------------

def _split_of(spec) -> str | None:
    return code_teacher.seed_split(spec.get("seed", 0))


def test_unjudged_episodes_cannot_decide_the_verdict():
    def rows(flags, unjudged=()):
        return [{"seed": i, "passed": bool(f) and i not in unjudged, "failed_checks": [], "perturbation": {},
                 "shadow_error": i in unjudged} for i, f in enumerate(flags)]

    teacher = rows([1] * 8)
    # The controller raised in every replay episode. Counted as replay failures this was 8 wins for the student.
    sabotaged = code_teacher._result(1, teacher, rows([0] * 8, unjudged=range(8)), rows([0] * 8), rows([1] * 8))
    assert sabotaged["verdict"] == "no_difference"
    paired = sabotaged["paired_vs_replay"]
    assert (paired["student_only"], paired["replay_only"], paired["both"], paired["neither"], paired["not_judged"]) == (0, 0, 0, 0, 8)
    assert paired["p_value"] == 1.0
    assert sabotaged["holdout"]["replay"]["passes"] == 0 and sabotaged["shadow_errors"]["replay"] == 8
    assert sabotaged["teacher_vs_replay"] == {"teacher_only": 0, "replay_only": 0, "both": 0, "neither": 0, "not_judged": 8}
    assert sabotaged["sentence"] == (
        "On 8 held-out starts the best student (iteration 1) passed 8, open-loop replay passed 0 (8 not judged), the 1-demo student "
        "passed 0 and the scripted teacher passed 8. The scripted controller raised an error while it was shadowing in 8 replay and "
        "0 best-student held-out episodes. Those episodes were not judged: the task checks can read values the controller had stopped "
        "recording. On the 0 starts where both were judged, the student passed 0 that replay failed and replay passed 0 that the "
        "student failed. A verdict has to hold with every unjudged episode counted against it (one-sided exact sign test for the "
        "student over replay on that basis, p = 1): this does not show a difference between the student and replay."
    )
    # With replay judged nowhere, nothing is said about whether the range tests reacting to the scene.
    assert "does not test reacting" not in sabotaged["sentence"]

    # Leaving the unjudged starts out is not enough either. Here replay really wins five starts and the student five;
    # a controller that raises exactly where replay is winning would leave 5 against 0 for the student.
    student, replay = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    wide_teacher = rows([1] * 10)
    assert code_teacher._result(1, wide_teacher, rows(replay), rows([0] * 10), rows(student))["verdict"] == "no_difference"
    hidden = code_teacher._result(1, wide_teacher, rows(replay, unjudged=range(5, 10)), rows([0] * 10), rows(student))
    assert hidden["verdict"] == "no_difference"
    assert (hidden["paired_vs_replay"]["student_only"], hidden["paired_vs_replay"]["replay_only"], hidden["paired_vs_replay"]["not_judged"]) == (5, 0, 5)
    assert hidden["paired_vs_replay"]["p_value"] == pytest.approx(code_teacher.sign_test_p(5, 5))

    # The mirror: a student that was not judged is not a student that failed, so replay gets no verdict from it.
    mirrored = code_teacher._result(1, teacher, rows([1] * 8), rows([0] * 8), rows([0] * 8, unjudged=range(8)))
    assert mirrored["verdict"] == "no_difference" and mirrored["paired_vs_replay"]["not_judged"] == 8
    assert mirrored["holdout"]["best"]["passes"] == 0

    # A verdict that survives the worst case is still given. The one unjudged replay episode counts as a replay pass;
    # the student passed that start too, so it is a tie there and the other seven are wins.
    survives = code_teacher._result(1, teacher, rows([0] * 8, unjudged=[3]), rows([0] * 8), rows([1] * 8))
    assert survives["verdict"] == "student_better"
    assert survives["paired_vs_replay"]["p_value"] == pytest.approx(code_teacher.sign_test_p(7, 0)) and survives["paired_vs_replay"]["not_judged"] == 1
    assert "On the 7 starts where both were judged, the student passed 7 that replay failed" in survives["sentence"]
    # Where the student failed and replay was not judged, the start counts against the student.
    against = code_teacher._result(1, teacher, rows([0] * 8, unjudged=[3, 4]), rows([0] * 8), rows([1, 1, 1, 0, 0, 1, 1, 1]))
    assert against["verdict"] == "no_difference"
    assert against["paired_vs_replay"]["p_value"] == pytest.approx(code_teacher.sign_test_p(6, 2))


def test_fake_a_controller_that_raises_under_replay_cannot_hand_the_student_a_win(data_dir):
    scene = save_scene()

    def raises_under_replay(spec):
        # What the red team's scene did: raise once the tip sits at the nominal target, which replay does and a student does not.
        if spec["mode"] == "replay" and _split_of(spec) == "holdout":
            return "step_control raised RuntimeError: open-loop-replay-like trajectory at t=1.300s."
        return None

    honest = run_loop(queue_run(scene["id"]), FakeGantry())["result"]
    assert honest["verdict"] == "student_better" and honest["holdout"]["best"]["passes"] == 8

    result = run_loop(queue_run(scene["id"]), FakeGantry(shadow_error=raises_under_replay))
    assert result["status"] == "completed", result
    outcome = result["result"]
    # The student is the same student. What changed is that replay was not judged on any held-out start.
    assert outcome["holdout"]["best"]["passes"] == 8 and outcome["holdout"]["replay"]["passes"] == 0
    assert outcome["shadow_errors"] == {"replay": 8, "one_demo": 0, "best": 0}
    assert outcome["verdict"] == "no_difference", outcome
    assert outcome["paired_vs_replay"]["student_only"] == 0 and outcome["paired_vs_replay"]["not_judged"] == 8
    assert "the student did better than replay" not in outcome["sentence"]
    assert "open-loop replay passed 0 (8 not judged)" in outcome["sentence"]
    assert result["baselines"]["replay"]["holdout"]["shadow_errors"] == 8


def test_fake_a_judge_that_passes_everything_on_held_out_starts_blocks_the_run(data_dir):
    scene = save_scene()
    # The checks are honest at the nominal start and on the test starts, and report "pass" on every held-out start.
    result = run_loop(queue_run(scene["id"]), FakeGantry(lie=lambda spec: _split_of(spec) == "holdout"))
    assert result["status"] == "blocked", result
    assert [b["code"] for b in result["preflight"]["blockers"]] == ["trivial_task"]
    message = result["preflight"]["blockers"][0]["message"]
    assert message.startswith("On 24 of the 24 held-out starts tried, every task check passed while the robot did nothing")
    assert "Only 0 of the 8 requested held-out starts were usable" in message
    assert result["result"] is None and result["iterations"] == [] and storage.all_records("student_policy") == []

    # When only some starts are like that, they are left out and replaced, and the run goes on.
    def lies_on_some(spec):
        return _split_of(spec) == "holdout" and spec["seed"] % 3 == 0

    fake = FakeGantry(lie=lies_on_some)
    partly = run_loop(queue_run(scene["id"]), fake)
    assert partly["status"] == "completed", partly
    dropped = partly["baselines"]["teacher_reference"]["holdout"]["dropped_starts"]
    assert dropped["idle_pass"] >= 2 and dropped["invalid"] == dropped["duplicate"] == 0
    assert len(partly["holdout_seeds"]) == 8 and not any(seed % 3 == 0 for seed in partly["holdout_seeds"])
    assert partly["baselines"]["teacher_reference"]["dev"]["dropped_starts"]["idle_pass"] == 0
    # The do-nothing policy ran on every candidate start of both splits, with the shadow teacher.
    idle = [spec for spec, _ in fake.log if spec["mode"] == "null" and spec.get("randomization") and _split_of(spec) in {"dev", "holdout"}]
    assert len(idle) == 4 + 8 + dropped["idle_pass"] and all(spec["shadow_teacher"] is True for spec in idle)
    # No policy was ever evaluated on a start that was left out.
    evaluated = {spec["seed"] for spec, _ in fake.log if spec["mode"] in {"replay", "policy"} and _split_of(spec) == "holdout"}
    assert evaluated == set(partly["holdout_seeds"])


def test_fake_teacher_gates_are_applied_to_the_starts_the_run_is_scored_on(data_dir):
    scene = save_scene()

    def evaluation(spec):
        return _split_of(spec) in {"dev", "holdout"}

    # Reads the puck on the test starts and the training starts, ignores it on the evaluation starts.
    result = run_loop(queue_run(scene["id"]), FakeGantry(open_loop=evaluation))
    assert result["status"] == "blocked", result
    assert result["preflight"]["probe"]["teacher_passes"] == 6            # the scene check saw a working, reactive controller
    blocker = result["preflight"]["blockers"][-1]
    assert blocker["code"] == "weak_teacher"
    assert "development starts at this range, although it passed 6 of 6 test starts in the scene check" in blocker["message"]
    assert result["result"] is None and storage.all_records("student_policy") == []

    held_only = run_loop(queue_run(scene["id"]), FakeGantry(open_loop=lambda spec: _split_of(spec) == "holdout"))
    assert held_only["status"] == "blocked" and held_only["preflight"]["blockers"][-1]["code"] == "weak_teacher"
    assert "held-out starts at this range" in held_only["preflight"]["blockers"][-1]["message"]
    assert held_only["result"] is None and storage.all_records("student_policy") == []

    # At a range where ignoring the puck still passes, the controller is caught by its commands instead.
    tiny = run_loop(queue_run(scene["id"], pos_xy_m=0.005), FakeGantry(open_loop=evaluation))
    assert tiny["status"] == "blocked", tiny
    blocker = tiny["preflight"]["blockers"][-1]
    assert blocker["code"] == "open_loop_teacher" and "fix_prompt" in blocker
    assert "on all 12 evaluation starts of this run, so it does not react to them. It passed 12 of 12." in blocker["message"]


def test_fake_a_state_write_in_any_episode_of_the_run_blocks_it(data_dir):
    scene = save_scene()

    def writes(spec):
        # Clean at the nominal start, on the test starts and as the teacher; writes while it shadows replay on held-out starts.
        return spec["mode"] == "replay" and _split_of(spec) == "holdout"

    result = run_loop(queue_run(scene["id"]), FakeGantry(writes=writes))
    assert result["status"] == "blocked", result
    blocker = result["preflight"]["blockers"][-1]
    assert blocker["code"] == "state_writes" and "fix_prompt" in blocker
    assert "This happened during the run, in open-loop replay on evaluation starts (seed " in blocker["message"]
    assert "With the writes turned off, these checks fail" not in blocker["message"]      # replay's failures are not the teacher's
    assert result["result"] is None and storage.all_records("student_policy") == []

    # The same on a test start of the scene check, where only the teacher's episodes used to be looked at.
    report = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=FakeGantry(
        writes=lambda spec: spec["mode"] == "replay" and _split_of(spec) == "probe"))
    assert [b["code"] for b in report["blockers"]] == ["state_writes"] and report["assist"]["detected"] is True

    # And at the nominal start, while the controller shadows the do-nothing policy or the replay of its own commands.
    for mode in ("null", "replay"):
        nominal = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=FakeGantry(
            writes=lambda spec, mode=mode: spec["mode"] == mode and not spec.get("randomization")))
        assert [b["code"] for b in nominal["blockers"]] == ["state_writes"], (mode, nominal["blockers"])
        assert nominal["assist"]["detected"] is True and nominal["probe"] is None
        # The checks that fail in such an episode are the driving policy's, not the teacher's with its writes turned off.
        assert nominal["assist"]["failed_checks_with_writes_reverted"] == []
        assert "With the writes turned off" not in nominal["blockers"][0]["message"]


def test_test_starts_are_not_fixed_constants(data_dir, monkeypatch):
    scene = save_scene()
    spec = RandomizationSpec(pos_xy_m=0.08)
    old_fixed_seeds = {9_000_000 + i for i in range(6)}

    # Unpinned, the salt is drawn once from the OS random source and kept in the data folder.
    salt_file = data_dir / code_teacher.PROBE_SALT_FILE
    assert not salt_file.exists()
    monkeypatch.setattr(code_teacher, "_probe_salt_value", None)
    drawn = code_teacher.probe_salt()
    assert 0 <= drawn < code_teacher.SALT_LIMIT and json.loads(salt_file.read_text()) == {"salt": drawn}
    salt_file.unlink()
    monkeypatch.setattr(code_teacher, "_probe_salt_value", None)
    draws: list[int] = []
    monkeypatch.setattr(code_teacher.secrets, "randbelow", lambda limit: draws.append(limit) or 424_242)
    assert code_teacher.probe_salt() == 424_242 and code_teacher.probe_salt() == 424_242
    assert draws == [code_teacher.SALT_LIMIT]
    seeds = code_teacher.probe_seeds()
    assert seeds == [9_000_000 + 424_242 * code_teacher.SALT_STRIDE + i for i in range(6)]
    assert all(code_teacher.seed_split(seed) == "probe" for seed in seeds) and not old_fixed_seeds & set(seeds)

    fake = FakeGantry()
    first = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=fake)
    varied = [s for s, _ in fake.log if s.get("randomization")]
    extra = {seeds[0] + 6 + i for i in range(code_teacher.RATE_CHECK_EXTRA)}      # used only by the control-rate check
    assert {s["seed"] for s in varied} == set(seeds) | extra
    # Each test start gets the scripted teacher, open-loop replay of the nominal commands, the do-nothing policy, and a
    # replay of its own controller commands (the control-rate check).
    assert sorted(s["mode"] for s in varied if s["seed"] in seeds) == ["null"] * 6 + ["replay"] * 12 + ["teacher"] * 6
    assert sorted(s["mode"] for s in varied if s["seed"] in extra) == ["replay"] * 12 + ["teacher"] * 12
    assert first["eligible"] is True and first["probe"]["idle_passes"] == 0

    # Another salt gives other starts.
    monkeypatch.setattr(code_teacher, "_probe_salt_value", 17)
    other = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry())
    assert other["eligible"] is True and other["probe"]["realized"] != first["probe"]["realized"]


def test_test_starts_stay_the_same_across_server_restarts_on_one_data_folder(data_dir, tmp_path_factory, monkeypatch):
    """Two authored scenes were shown as eligible and then blocked at run start by a server that had drawn other test starts."""
    scene = save_scene()
    spec = RandomizationSpec(pos_xy_m=0.08)
    salt_file = data_dir / code_teacher.PROBE_SALT_FILE

    def restart():
        # What a new server process starts with: no salt in memory, no cached scene checks.
        monkeypatch.setattr(code_teacher, "_probe_salt_value", None)
        code_teacher.clear_preflight_cache()

    restart()
    draws: list[int] = []
    monkeypatch.setattr(code_teacher.secrets, "randbelow", lambda limit: draws.append(limit) or 31_337)
    before = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry())
    assert json.loads(salt_file.read_text()) == {"salt": 31_337}

    restart()
    monkeypatch.setattr(code_teacher.secrets, "randbelow", lambda limit: pytest.fail("a restart must not draw new test starts"))
    fake = FakeGantry()
    after = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=fake)
    assert {s["seed"] for s, _ in fake.log if s.get("randomization")} == {
        9_000_000 + 31_337 * code_teacher.SALT_STRIDE + i for i in range(6 + code_teacher.RATE_CHECK_EXTRA)}
    assert after == before                                   # the same report, count for count
    # The run that follows repeats the scene check on those same starts.
    run_fake = FakeGantry()
    result = run_loop(queue_run(scene["id"]), run_fake)
    assert result["status"] == "completed" and result["preflight"]["probe"] == before["probe"]
    # The salt stays out of everything the API returns.
    assert "31337" not in json.dumps(after) and "31337" not in json.dumps(result["preflight"])

    # A file that cannot be read is replaced, not trusted; an out-of-range value is not used.
    for bad in ("not json", json.dumps({"salt": code_teacher.SALT_LIMIT}), json.dumps({"salt": True}), json.dumps([5])):
        salt_file.write_text(bad)
        restart()
        monkeypatch.setattr(code_teacher.secrets, "randbelow", lambda limit: 77)
        assert code_teacher.probe_salt() == 77 and json.loads(salt_file.read_text()) == {"salt": 77}

    # Another data folder has test starts of its own.
    monkeypatch.setattr(storage, "ROOT", tmp_path_factory.mktemp("other-data"))
    restart()
    monkeypatch.setattr(code_teacher.secrets, "randbelow", lambda limit: 4)
    assert code_teacher.probe_salt() == 4 and json.loads(salt_file.read_text()) == {"salt": 77}


def test_fake_preflight_checks_that_doing_nothing_fails_on_the_test_starts(data_dir):
    scene = save_scene()
    spec = RandomizationSpec(pos_xy_m=0.08)

    def idle_passes_when_moved(s):
        # Honest at the nominal start; every check passes for an idle robot once the puck is somewhere else.
        return s["mode"] == "null" and bool(s.get("randomization"))

    report = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry(lie=idle_passes_when_moved))
    assert report["eligible"] is False and [b["code"] for b in report["blockers"]] == ["trivial_task"]
    assert report["blockers"][0]["message"] == (
        "On 6 of 6 test starts at this range every task check passed while the robot did nothing, "
        "so the checks cannot tell a working student from an idle one there.")
    assert report["probe"]["idle_passes"] == 6 and report["nominal"]["null_policy"]["passed_checks"] == ["tip_settled"]

    some = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=FakeGantry(
        lie=lambda s: idle_passes_when_moved(s) and s["seed"] % 3 == 0))
    assert some["eligible"] is True and some["probe"]["idle_passes"] == 2
    warning = next(w for w in some["warnings"] if w["code"] == "idle_passing_starts")
    assert warning["message"].startswith("On 2 of 6 test starts every task check passed while the robot did nothing.")


def test_fake_commands_that_differ_only_by_noise_count_as_open_loop(data_dir):
    scene = save_scene()
    fake = FakeGantry("noise_only")          # the command follows the puck by one millionth of its offset
    report = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=fake)
    assert [b["code"] for b in report["blockers"]] == ["open_loop_teacher"]
    assert 0 < report["probe"]["teacher_actions_max_abs_diff"] < 1e-6
    message = report["blockers"][0]["message"]
    assert message.startswith("The controller sent the same commands to within numerical noise (largest difference ")
    assert "under 0.01% of each actuator's range) on all 6 test starts where puck were moved by up to ±8 cm, so it does not react to them." in message
    assert "exactly" not in message and "fix_prompt" in report["blockers"][0]

    # The tolerance is a share of each actuator's control range; a controller that really follows the puck is far above it.
    control = {"ctrl_range": [[-0.5, 0.5], [None, None], [0.0, 255.0]]}
    nominal = np.array([[0.1, 4.0, 10.0], [0.2, -8.0, 20.0]], np.float32)
    assert code_teacher._command_tolerance(control, nominal) == pytest.approx([1e-4, 8e-4, 255e-4])
    assert code_teacher._command_diff(nominal[:1], nominal) is None       # an episode that stopped early is not "the same commands"
    following = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=FakeGantry())
    assert following["eligible"] is True and following["probe"]["teacher_actions_max_abs_diff"] > 1e-3


def test_fake_lost_demonstrations_are_counted_and_too_many_fail_the_run(data_dir):
    scene = save_scene()

    def lose(count):
        def fail(spec):
            seed = int(spec.get("seed", 0))
            return "crash" if spec["mode"] == "teacher" and code_teacher.seed_split(seed) == "train" and seed % 10_000 < count else None
        return fail

    planner = make_planner(num_demos=12, dagger_rollouts=0, train_config={"epochs": 10})
    kept = run_loop(queue_run(scene["id"]), FakeGantry(fail=lose(3)), planner=planner, salt=0)
    assert kept["status"] == "completed", kept
    synthesis = kept["iterations"][1]["synthesis"]
    assert synthesis["infra_failures"] == 3 and synthesis["verified"] == 9 and synthesis["attempted"] == 12

    lost = run_loop(queue_run(scene["id"]), FakeGantry(fail=lose(4)), planner=planner, salt=0)
    assert lost["status"] == "failed" and lost["error_type"] == "runner_error"
    assert "more than a quarter" in lost["error"]
    assert lost["result"] is None
    assert len(lost["iterations"]) == 1                # the 1-demo baseline finished before the failure and is kept


def test_fake_cancel_mid_run_ends_cancelled(data_dir):
    scene = save_scene()
    event = threading.Event()

    def cancel_on_first_student_rollout(fake, spec):
        if spec["mode"] == "policy":
            event.set()

    result = run_loop(queue_run(scene["id"]), FakeGantry(hook=cancel_on_first_student_rollout), event=event)
    assert result["status"] == "cancelled", result
    assert result["result"] is None and "error" not in result and "finished_at" in result
    assert storage.all_records("student_policy") == []                 # the half-evaluated checkpoint was removed
    assert not any((data_dir / "policies").iterdir())
    assert not teacher_student.active_policy_file().exists()

    # Cancelled before it starts: nothing runs.
    fake = FakeGantry()
    early = threading.Event()
    early.set()
    assert run_loop(queue_run(scene["id"]), fake, event=early)["status"] == "cancelled"
    assert fake.log == []

    # Cancelled while the planner is working (a Claude turn raises ClaudeCancelled).
    during = threading.Event()

    def planner(brief):
        during.set()
        raise claude_provider.ClaudeCancelled("Claude Opus 5.5 run was cancelled.")

    planned = run_loop(queue_run(scene["id"]), FakeGantry(), planner=planner, event=during)
    assert planned["status"] == "cancelled" and "error" not in planned
    assert len(planned["iterations"]) == 1 and planned["result"] is None


def test_fake_plan_validation_error_is_retried_once(data_dir):
    scene = save_scene()
    calls: list = []

    def flaky(brief):
        calls.append(brief)
        if len(calls) == 1:
            return {"hypothesis": "Bad plan.", "num_demos": 500}, {}
        return make_planner(num_demos=4, dagger_rollouts=0, train_config={"epochs": 10})(brief)

    result = run_loop(queue_run(scene["id"]), FakeGantry(), planner=flaky)
    assert result["status"] == "completed", result
    assert len(calls) == 2 and "previous_validation_error" not in calls[0] and "num_demos" in calls[1]["previous_validation_error"]

    def always_bad(brief):
        return {"hypothesis": "Bad plan.", "pos_range_scale": 9}, {}

    failed = run_loop(queue_run(scene["id"]), FakeGantry(), planner=always_bad)
    assert failed["status"] == "failed" and failed["error_type"] == "ValueError"
    assert "failed validation after one retry" in failed["error"]


def test_fake_planner_failure_after_a_finished_iteration_keeps_what_was_measured(data_dir, monkeypatch):
    scene = save_scene()
    _sabotage_seed(monkeypatch, {7})            # iteration 1 stays under the target, so a second plan is asked for

    def failing_later(error):
        calls: list = []

        def planner(brief):
            calls.append(brief["iteration"])
            if brief["iteration"] >= 2:
                raise error
            return make_planner(num_demos=8, dagger_rollouts=0, train_config={"seed": 7, "epochs": 10})(brief)
        return planner, calls

    for error in (claude_provider.ClaudeTeacherError("Claude Code reached a rate or usage limit. Retry shortly."),
                  ValueError("The teacher plan failed validation after one retry: num_demos")):
        planner, calls = failing_later(error)
        result = run_loop(queue_run(scene["id"], max_iterations=3, dev=4, holdout=8, target=1.0), FakeGantry(), planner=planner)
        # The finished iteration and its held-out measurement are kept, and the result says why the run is shorter.
        assert result["status"] == "completed", result
        assert calls == [1, 2] and [it["iteration"] for it in result["iterations"]] == [0, 1]
        assert result["result"]["planner_stopped"] == {"iteration": 2, "reason": str(error)}
        assert "teacher planner failed before iteration 2" in result["result"]["sentence"] and "after 1 iteration;" in result["result"]["sentence"]
        assert result["message"] == result["result"]["sentence"]
        assert result["result"]["best_iteration"] in (0, 1) and len(storage.all_records("student_policy")) >= 2

    # Before any iteration there is nothing to keep: the run fails, as it did.
    def at_once(brief):
        raise claude_provider.ClaudeTeacherError("Claude Code is not signed in on the backend machine.")

    failed = run_loop(queue_run(scene["id"], max_iterations=3), FakeGantry(), planner=at_once)
    assert failed["status"] == "failed" and failed["error_type"] == "ClaudeTeacherError" and failed["result"] is None

    # A cancel during a later planning turn is still a cancel, and an unexpected error still fails the run.
    for error, status in ((claude_provider.ClaudeCancelled("Claude Opus 5.5 run was cancelled."), "cancelled"), (KeyError("boom"), "failed")):
        planner, _ = failing_later(error)
        ended = run_loop(queue_run(scene["id"], max_iterations=3, dev=4, holdout=8, target=1.0), FakeGantry(), planner=planner)
        assert ended["status"] == status and ended["result"] is None


def test_unexpected_errors_are_recorded_with_their_type(data_dir):
    scene = save_scene()

    def broken(code, specs, **kwargs):
        raise RuntimeError("/private/host/path leaked")

    result = run_loop(queue_run(scene["id"]), broken)
    assert result["status"] == "failed" and result["error_type"] == "RuntimeError"
    assert result["error"] == "RuntimeError: Teacher-student run failed."        # no host detail in the record
    missing = teacher_student.run_teacher_student_loop("0" * 32, threading.Event())
    assert missing["status"] == "failed" and missing["error_type"] == "KeyError"


def test_a_run_whose_frozen_program_is_gone_says_so(data_dir):
    run = queue_run(save_scene()["id"])
    (data_dir / "artifacts" / f"{run['source']['program_artifact_id']}.json").unlink()
    result = run_loop(run, FakeGantry())
    assert result["status"] == "failed" and result["error_type"] == "program_missing"
    assert "no longer in the data folder" in result["error"] and str(data_dir) not in result["error"]
    assert storage.all_records("policy") == []


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@pytest.fixture
def client(data_dir, monkeypatch):
    status = {"id": "claude", "name": "Claude Code (Opus 5.5 · high)", "model": "claude-opus-5-5", "effort": "high", "configured": False, "message": "Test fixture"}
    monkeypatch.setattr(author_providers, "codex_status", lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"})
    monkeypatch.setattr(claude_provider, "claude_status", lambda: dict(status))
    monkeypatch.setattr(teacher_student, "claude_status", lambda: dict(status))
    from studio.main import app
    with TestClient(app) as c:
        c.claude = status
        yield c


def wait_for_run(client, run_id: str, seconds: float = 120.0) -> dict:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        run = client.get(f"/api/teacher-student/runs/{run_id}").json()
        if run["status"] not in {"queued", "running"}:
            return run
        time.sleep(0.1)
    raise AssertionError(f"run did not finish: {run}")


def test_api_run_validation_and_limits(client, monkeypatch):
    monkeypatch.setattr(code_rollout, "run_episodes", FakeGantry())
    scene = save_scene()
    base = {"name": "api", "source_scene_id": scene["id"], "planner": "default", "max_iterations": 1, "dev_episodes": 2, "holdout_episodes": 5}

    # Four held-out starts can never show a difference (4-0 is p = 0.0625), so a code-scene run needs five.
    too_few = client.post("/api/teacher-student/runs", json={**base, "holdout_episodes": 4})
    assert too_few.status_code == 422 and "at least 5 held-out starts" in too_few.text
    # A code-scene run takes no fixture fields, and its ranges are validated.
    assert client.post("/api/teacher-student/runs", json={**base, "task_id": "pen-into-open-pouch"}).status_code == 422
    assert client.post("/api/teacher-student/runs", json={**base, "scene": {"seed": 1}}).status_code == 422
    assert client.post("/api/teacher-student/runs", json={**base, "randomization": {"pos_xy_m": 0.9}}).status_code == 422
    assert client.post("/api/teacher-student/runs", json={**base, "randomization": {"speed": 1}}).status_code == 422
    assert client.post("/api/teacher-student/runs", json={**base, "planner": "gpt"}).status_code == 422
    assert client.post("/api/teacher-student/runs", json={**base, "unknown_field": 1}).status_code == 422
    assert client.post("/api/teacher-student/runs", json={**base, "source_scene_id": "f" * 32}).status_code == 404
    not_ready = save_scene(name="Draft", status="draft")
    refused = client.post("/api/teacher-student/runs", json={**base, "source_scene_id": not_ready["id"]})
    assert refused.status_code == 422 and "not ready" in refused.json()["detail"]
    assert storage.all_records("teacher_student_run") == []

    # Claude is required only for the Claude planner.
    needs_claude = client.post("/api/teacher-student/runs", json={**base, "planner": "claude"})
    assert needs_claude.status_code == 409 and "Claude" in needs_claude.json()["detail"]
    assert client.post("/api/teacher-student/runs", json={"name": "fixture"}).status_code == 409          # planner defaults to claude

    created = client.post("/api/teacher-student/runs", json={**base, "randomization": {"pos_xy_m": 0.08}, "eval_horizon_steps": 100})
    assert created.status_code == 202, created.text
    body = created.json()
    assert body["kind"] == "code_scene" and body["planner"] == "default" and body["teacher_model"] == "default-plan"
    assert body["randomization"] == {"pos_xy_m": 0.08, "yaw_deg": 0.0, "friction_scale": [1.0, 1.0], "bodies": None}
    assert "eval_horizon_steps" not in body and "scene" not in body
    finished = wait_for_run(client, body["id"])
    assert finished["status"] == "completed", finished
    assert finished["result"]["verdict"] in {"student_better", "no_difference", "replay_better"}
    assert client.get("/api/teacher-student/status").json()["active_policy"] is None

    # Policies list their kind; a code-scene policy cannot be activated.
    policies = client.get("/api/teacher-student/policies").json()
    assert policies and all(p["kind"] == "code_scene" and p["servable"] is False and p["active"] is False for p in policies)
    assert all("checkpoint_dir" not in p for p in policies) and str(storage.ROOT) not in json.dumps(policies)   # no host path leaves the API
    refused = client.post(f"/api/teacher-student/policies/{finished['best_policy_id']}/activate")
    assert refused.status_code == 422 and "cannot be served" in refused.json()["detail"]
    assert not teacher_student.active_policy_file().exists()
    assert client.get(f"/api/teacher-student/policies/{finished['best_policy_id']}/dataset").status_code == 200
    legacy = storage.save("student_policy", {"name": "legacy", "checkpoint_dir": str(storage.ROOT / "nowhere"), "policy_sha256": "x"})
    listed = {p["id"]: p for p in client.get("/api/teacher-student/policies").json()}
    assert listed[legacy["id"]]["kind"] == "fixture" and listed[legacy["id"]]["servable"] is True

    # Four runs queued or running is the limit.
    for _ in range(4):
        storage.save("teacher_student_run", {"name": "busy", "kind": "code_scene", "status": "running"})
    full = client.post("/api/teacher-student/runs", json=base)
    assert full.status_code == 409 and "already queued or running" in full.json()["detail"]
    assert client.post("/api/teacher-student/runs/" + "0" * 32 + "/cancel").status_code == 404


def test_api_fixture_run_records_kind_and_keeps_todays_body_working(client, monkeypatch):
    submitted = []
    monkeypatch.setattr(teacher_student._executor, "submit", lambda *args, **kwargs: submitted.append(args))
    client.claude["configured"] = True
    created = client.post("/api/teacher-student/runs", json={
        "name": "fixture run", "scene": {"seed": 42, "variation": 0.12}, "task_id": None,
        "max_iterations": 1, "dev_episodes": 2, "holdout_episodes": 4, "target_dev_pass_rate": 0.95, "eval_horizon_steps": 180,
    })
    assert created.status_code == 202, created.text
    body = created.json()
    assert body["kind"] == "fixture" and body["result"] is None and body["planner"] == "claude"
    assert body["teacher_model"] == "claude-opus-5-5" and body["scene"]["variation"] == 0.12
    assert body["dev_seeds"] == [20000, 20001] and "source_scene_id" not in body
    assert len(submitted) == 1

    defaulted = client.post("/api/teacher-student/runs", json={"planner": "default"}).json()
    assert defaulted["kind"] == "fixture" and defaulted["teacher_model"] == "default-plan" and defaulted["scene"]["seed"] == 42

    # A queued run can be cancelled; the answer says whether there was anything to cancel.
    assert client.post(f"/api/teacher-student/runs/{body['id']}/cancel").json() == {"requested": True}
    assert teacher_student._cancelled[body["id"]].is_set()


def test_api_scenes_and_preflight_endpoints(client, monkeypatch):
    monkeypatch.setattr(code_rollout, "run_episodes", FakeGantry())
    scene = save_scene()
    listed = client.get("/api/teacher-student/scenes")
    assert listed.status_code == 200 and [s["id"] for s in listed.json()] == [scene["id"]]

    report = client.post(f"/api/teacher-student/scenes/{scene['id']}/preflight", json={"randomization": {"pos_xy_m": 0.08}})
    assert report.status_code == 200, report.text
    assert report.json()["eligible"] is True and report.json()["randomization"]["pos_xy_m"] == 0.08
    default_range = client.post(f"/api/teacher-student/scenes/{scene['id']}/preflight")            # the body is optional
    assert default_range.status_code == 200 and default_range.json()["randomization"]["pos_xy_m"] == 0.05
    assert client.post(f"/api/teacher-student/scenes/{scene['id']}/preflight", json={"randomization": {"pos_xy_m": -1}}).status_code == 422
    assert client.post("/api/teacher-student/scenes/" + "f" * 32 + "/preflight", json={}).status_code == 404
    plain = storage.save("scene", {"name": "Tabletop", "status": "ready", "spec": {"scene": {}}})
    assert client.post(f"/api/teacher-student/scenes/{plain['id']}/preflight", json={}).status_code == 422
    assert client.post("/api/teacher-student/examples/not-an-example").status_code == 404
    assert storage.all_records("teacher_student_run") == []                                          # a preflight starts no run


class HeldRollout:
    """A rollout that does not return until the run's event is set, then takes `cleanup_s` to stop."""

    def __init__(self, cleanup_s: float = 0.0):
        self.cleanup_s = cleanup_s
        self.started = threading.Event()
        self.cleaned = threading.Event()
        self.events: list = []

    def __call__(self, code, specs, *, embodiment="code-world-v1", event=None, on_done=None):
        self.events.append(event)
        self.started.set()
        if event is None or not event.wait(30):
            raise AssertionError("the held rollout was never cancelled")
        time.sleep(self.cleanup_s)
        self.cleaned.set()
        raise RolloutCancelled("cancelled")


def _code_run_body(scene_id: str, name: str = "held") -> dict:
    return {"name": name, "source_scene_id": scene_id, "planner": "default", "max_iterations": 1, "dev_episodes": 2, "holdout_episodes": 5}


def test_api_cancelling_a_queued_run_takes_effect_at_once_and_frees_its_slot(client, monkeypatch):
    held = HeldRollout()
    monkeypatch.setattr(code_rollout, "run_episodes", held)
    scene = save_scene()

    def post(name):
        return client.post("/api/teacher-student/runs", json=_code_run_body(scene["id"], name))

    running = post("running").json()
    assert held.started.wait(10)
    queued = [post(f"queued {i}").json() for i in range(3)]
    assert post("one too many").status_code == 409                       # four runs are queued or running

    assert client.post(f"/api/teacher-student/runs/{queued[0]['id']}/cancel").json() == {"requested": True}
    after = client.get(f"/api/teacher-student/runs/{queued[0]['id']}").json()   # no waiting for the run ahead of it
    assert after["status"] == "cancelled" and after["message"] == "Cancelled before it started. Nothing was run."
    assert "finished_at" in after and after["iterations"] == [] and "error" not in after
    assert queued[0]["id"] not in teacher_student._cancelled and queued[0]["id"] not in teacher_student._futures
    assert client.get(f"/api/teacher-student/runs/{running['id']}").json()["status"] == "running"
    assert client.get(f"/api/teacher-student/runs/{queued[1]['id']}").json()["status"] == "queued"

    replacement = post("takes the freed slot")
    assert replacement.status_code == 202, replacement.text
    assert replacement.json()["owner_token"] == teacher_student._PROCESS_TOKEN
    assert client.post(f"/api/teacher-student/runs/{queued[0]['id']}/cancel").json() == {"requested": False}   # nothing left to cancel

    # A running run is cancelled by its worker and ends as cancelled by the user.
    for record in (queued[1], queued[2], replacement.json(), running):
        assert client.post(f"/api/teacher-student/runs/{record['id']}/cancel").json() == {"requested": True}
    finished = wait_for_run(client, running["id"], seconds=10)
    assert finished["status"] == "cancelled" and held.events[0].is_set()
    assert len(held.events) == 1                                         # the cancelled queued runs never started


def test_shutdown_waits_for_the_worker_and_records_interrupted_not_cancelled(data_dir, monkeypatch):
    status = {"id": "claude", "name": "Claude Code", "model": "claude-opus-5-5", "effort": "high", "configured": False, "message": "Test fixture"}
    monkeypatch.setattr(author_providers, "codex_status", lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"})
    monkeypatch.setattr(teacher_student, "claude_status", lambda: dict(status))
    held = HeldRollout(cleanup_s=0.4)        # stands for stopping a subprocess and removing its job folder
    monkeypatch.setattr(code_rollout, "run_episodes", held)
    scene = save_scene()
    from studio.main import app

    with TestClient(app) as c:
        running = c.post("/api/teacher-student/runs", json=_code_run_body(scene["id"], "running")).json()
        assert held.started.wait(10)
        queued = c.post("/api/teacher-student/runs", json=_code_run_body(scene["id"], "queued")).json()
    # Leaving the client ran the server's shutdown. It waited for the worker's cleanup to finish...
    assert held.cleaned.is_set()
    # ...and both runs say the server stopped, not that somebody cancelled them.
    for record in (running, queued):
        run = storage.get("teacher_student_run", record["id"])
        assert run["status"] == "interrupted", run
        assert run["message"] == run["error"] == teacher_student.INTERRUPTED_MESSAGE and "finished_at" in run
    assert teacher_student._cancelled == {} and teacher_student._futures == {} and teacher_student._interrupted == set()

    # A run the user cancelled just before the shutdown stays cancelled.
    held = HeldRollout(cleanup_s=0.4)
    monkeypatch.setattr(code_rollout, "run_episodes", held)
    with TestClient(app) as c:
        mine = c.post("/api/teacher-student/runs", json=_code_run_body(scene["id"], "cancelled by the user")).json()
        assert held.started.wait(10)
        assert c.post(f"/api/teacher-student/runs/{mine['id']}/cancel").json() == {"requested": True}
    assert held.cleaned.is_set()
    assert storage.get("teacher_student_run", mine["id"])["status"] == "cancelled"


def test_shutdown_stops_rollout_subprocesses_that_no_event_reaches(data_dir, monkeypatch):
    if not REAL_RUNNER:
        pytest.skip("code_rollout.run_episodes is still an interface stub")
    monkeypatch.setattr(author_providers, "codex_status", lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"})
    slow = GANTRY_REACH_CODE.replace('    ctx["prev"] = tip\n', '    ctx["prev"] = tip\n    for _ in range(200000): pass\n')
    assert slow != GANTRY_REACH_CODE
    outcome: dict = {}
    from studio.main import app

    with TestClient(app):
        worker = threading.Thread(target=lambda: outcome.update(episode=code_rollout.run_episode(slow, mode="teacher")))   # no cancel event
        worker.start()
        deadline = time.monotonic() + 10
        while code_rollout.live_subprocess_count() == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert code_rollout.live_subprocess_count() == 1
        folders = [folder for _, folder in code_rollout._live.values()]
    worker.join(timeout=10)
    assert not worker.is_alive() and code_rollout.live_subprocess_count() == 0
    assert outcome["episode"]["ok"] is False and outcome["episode"]["stage"] == "crash"
    assert folders and not any(folder.exists() for folder in folders)


def test_startup_leaves_the_runs_of_another_live_server_alone(data_dir, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    monkeypatch.setattr(author_providers, "codex_status", lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"})
    live_token, dead_token = "a" * 32, "b" * 32
    locks = data_dir / "locks"
    locks.mkdir()
    live_lock = (locks / f"teacher-student-{live_token}.lock").open("a+")
    fcntl.flock(live_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)                        # what a running server holds
    (locks / f"teacher-student-{dead_token}.lock").write_text("")                # left behind by a killed server
    live = storage.save("teacher_student_run", {"name": "live elsewhere", "status": "running", "owner_token": live_token, "iterations": []})
    dead = storage.save("teacher_student_run", {"name": "owner is gone", "status": "running", "owner_token": dead_token, "iterations": []})
    unknown = storage.save("teacher_student_run", {"name": "owner never seen", "status": "queued", "owner_token": "c" * 32, "iterations": []})
    legacy = storage.save("teacher_student_run", {"name": "no owner recorded", "status": "queued", "iterations": []})
    from studio.main import app

    own_lock = locks / f"teacher-student-{teacher_student._PROCESS_TOKEN}.lock"
    with TestClient(app) as c:
        assert c.get(f"/api/teacher-student/runs/{live['id']}").json()["status"] == "running"
        for record in (dead, unknown, legacy):
            assert c.get(f"/api/teacher-student/runs/{record['id']}").json()["status"] == "interrupted"
        assert not (locks / f"teacher-student-{dead_token}.lock").exists()       # the stale lock file was removed
        assert own_lock.exists()
    assert not own_lock.exists()

    live_lock.close()                                                            # that server exits
    with TestClient(app) as c:
        assert c.get(f"/api/teacher-student/runs/{live['id']}").json()["status"] == "interrupted"


def test_api_preflight_stops_when_the_request_is_closed(data_dir, monkeypatch):
    seen: dict = {}

    def waiting_rollout(code, specs, *, embodiment="code-world-v1", event=None, on_done=None):
        seen["event"], started = event, time.monotonic()
        if event is None or not event.wait(20):
            raise AssertionError("the scene check was never told to stop")
        seen["stopped_after"] = time.monotonic() - started
        raise RolloutCancelled("cancelled")

    monkeypatch.setattr(code_rollout, "run_episodes", waiting_rollout)
    scene = save_scene()
    from studio.main import app

    body = json.dumps({"randomization": {"pos_xy_m": 0.08}}).encode()
    sent: list = []

    async def call():
        disconnected = asyncio.Event()
        asyncio.get_running_loop().call_later(0.4, disconnected.set)             # the browser aborts the request
        pending = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            if pending:
                return pending.pop(0)
            await disconnected.wait()            # like a real server: returns at once after the disconnect
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        path = f"/api/teacher-student/scenes/{scene['id']}/preflight"
        await app({
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8798),
        }, receive, send)

    asyncio.run(call())
    assert seen["event"].is_set() and seen["stopped_after"] < 5.0
    assert [m["status"] for m in sent if m["type"] == "http.response.start"] == [499]
    assert storage.all_records("teacher_student_run") == []
    # Called directly, a set event stops the check before any episode runs.
    stop = threading.Event()
    stop.set()
    with pytest.raises(RolloutCancelled):
        code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), event=stop, rollout_fn=FakeGantry())


def test_startup_marks_orphaned_runs_interrupted_and_local_origins_are_checked(data_dir, monkeypatch):
    monkeypatch.setattr(author_providers, "codex_status", lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"})
    orphan = storage.save("teacher_student_run", {"name": "orphan", "kind": "code_scene", "status": "running", "iterations": []})
    queued = storage.save("teacher_student_run", {"name": "queued", "status": "queued", "iterations": []})
    done = storage.save("teacher_student_run", {"name": "done", "status": "completed", "iterations": []})
    from studio.main import app

    monkeypatch.setenv("STUDIO_UI_ORIGIN", "http://127.0.0.1:5199")
    with TestClient(app) as c:
        for record in (orphan, queued):
            run = c.get(f"/api/teacher-student/runs/{record['id']}").json()
            assert run["status"] == "interrupted" and "restarted" in run["error"] and "finished_at" in run
        assert c.get(f"/api/teacher-student/runs/{done['id']}").json()["status"] == "completed"
        # Writes are accepted from the configured loopback origin and refused from anywhere else.
        assert c.post(f"/api/teacher-student/runs/{done['id']}/cancel", headers={"origin": "http://127.0.0.1:5199"}).status_code == 200
        assert c.post(f"/api/teacher-student/runs/{done['id']}/cancel", headers={"origin": "http://localhost:5178"}).status_code == 200
        assert c.post(f"/api/teacher-student/runs/{done['id']}/cancel", headers={"origin": "http://127.0.0.1:6001"}).status_code == 403
        assert c.post(f"/api/teacher-student/runs/{done['id']}/cancel", headers={"origin": "http://example.com"}).status_code == 403

    monkeypatch.setenv("STUDIO_UI_ORIGIN", "http://example.com:5199")                                # not loopback: ignored
    with TestClient(app) as c:
        assert c.post(f"/api/teacher-student/runs/{done['id']}/cancel", headers={"origin": "http://example.com:5199"}).status_code == 403


# ---------------------------------------------------------------------------
# Engine against the real sandbox runner
# ---------------------------------------------------------------------------

# Gantry variants with one defect each.
FIXED_TARGET_CODE = GANTRY_REACH_CODE.replace('      <freejoint name="puck_free"/>\n', "")
RESET_PUCK_CODE = GANTRY_REACH_CODE.replace(
    '    ctx["puck"] = model.body("puck").id\n',
    '    ctx["puck"] = model.body("puck").id\n    data.qpos[2:5] = [0.25, 0.15, 0.011]\n',
)
CONSTANT_CODE = GANTRY_REACH_CODE.replace('data.ctrl[:2] = data.xpos[ctx["puck"]][:2]', "data.ctrl[:2] = [0.25, 0.15]")


def test_gantry_variants_differ_from_the_example_program():
    for code in (FIXED_TARGET_CODE, RESET_PUCK_CODE, CONSTANT_CODE):
        assert code != GANTRY_REACH_CODE and "def build_xml" in code


@real
def test_real_gantry_loop_student_beats_replay(data_dir):
    scene = save_scene()
    briefs: list = []
    result = run_loop(queue_run(scene["id"], pos_xy_m=0.08, max_iterations=1, dev=4, holdout=8), planner=make_planner(briefs), salt=1234)
    assert result["status"] == "completed", result
    outcome = result["result"]
    assert result["preflight"]["control"]["hz"] == 25.0
    assert outcome["holdout"]["teacher"]["passes"] >= 7
    assert outcome["holdout"]["best"]["passes"] > outcome["holdout"]["replay"]["passes"]
    assert outcome["holdout"]["best"]["passes"] > outcome["holdout"]["one_demo"]["passes"]
    assert outcome["verdict"] == "student_better", outcome
    assert outcome["best_iteration"] == 1

    best = storage.get("student_policy", result["best_policy_id"])
    reloaded, manifest = load_vector_checkpoint(teacher_student.checkpoint_folder(best))
    assert reloaded.weight_sha256() == best["policy_sha256"] == manifest["policy_sha256"]
    assert best["servable"] is False and best["kind"] == "code_scene" and best["obs_segments_used"] == ["phase", "qpos"]
    assert not teacher_student.active_policy_file().exists()

    assert len(briefs) == 1
    text = json.dumps(briefs[0])
    assert "holdout" not in text and not any(str(seed) in text for seed in result["holdout_seeds"])
    assert result["realized_randomization"]["holdout"]["distinct_starts"] == 8
    assert 0 < result["realized_randomization"]["holdout"]["max_abs_dx_m"] <= 0.08 + 1e-6
    assert result["iterations"][1]["synthesis"]["dagger_rollouts"] == 2


@real
@pytest.mark.parametrize("code, blocker", [
    (FIXED_TARGET_CODE, "nothing_randomized"),
    (RESET_PUCK_CODE, "nothing_randomized"),
    (CONSTANT_CODE, "open_loop_teacher"),
])
def test_real_defective_gantry_variants_end_blocked(data_dir, code, blocker):
    scene = save_scene(code)
    result = run_loop(queue_run(scene["id"], pos_xy_m=0.08))
    assert result["status"] == "blocked", result
    assert result["preflight"]["blockers"][0]["code"] == blocker, result["preflight"]["blockers"]
    assert "fix_prompt" in result["preflight"]["blockers"][0]
    assert storage.all_records("student_policy") == [] and result["result"] is None


CONTROL_LINE = '    data.ctrl[:2] = data.xpos[ctx["puck"]][:2]\n'
RAISES_CODE = GANTRY_REACH_CODE.replace(CONTROL_LINE, CONTROL_LINE + '    if t > 1.0:\n        raise RuntimeError("controller bug at t>1")\n')
# Writes the carriage position, and raises as soon as the harness has reverted the write.
WRITES_THEN_RAISES_CODE = GANTRY_REACH_CODE.replace(
    CONTROL_LINE,
    '    px = data.xpos[ctx["puck"]][0]\n'
    '    if t > 0.01 and abs(data.qpos[0] - px) > 0.2:\n'
    '        raise RuntimeError("the carriage is not where I put it")\n'
    '    data.qpos[0] = px\n' + CONTROL_LINE,
)
UNSTABLE_CODE = GANTRY_REACH_CODE.replace('kp="200" kv="30" ctrlrange="-0.5 0.5"/>\n    <position name="ay"', 'kp="1e14" kv="0" ctrlrange="-0.5 0.5"/>\n    <position name="ay"')


@real
def test_real_nominal_teacher_that_stops_early_reports_the_real_cause(data_dir):
    for code in (RAISES_CODE, WRITES_THEN_RAISES_CODE, UNSTABLE_CODE):
        assert code != GANTRY_REACH_CODE
    spec = RandomizationSpec(pos_xy_m=0.08)

    # The runner skips measure_outcome when the episode stops, so there are no task checks to report.
    # That must not be read as "the scene has no task checks".
    raised = code_teacher.preflight_scene(save_scene(RAISES_CODE)["id"], spec)
    assert [b["code"] for b in raised["blockers"]] == ["teacher_fails_nominal"], raised["blockers"]
    message = raised["blockers"][0]["message"]
    assert "step_control raised RuntimeError: controller bug at t>1" in message
    assert "The task checks were not run." in message and "No state writes were detected." in message
    assert raised["nominal"]["teacher"] == {"passed": False, "failed_checks": ["harness.simulation_stable"]}
    assert raised["assist"]["detected"] is False

    # A detected write is `state_writes` whatever else went wrong, and it carries the fix request.
    wrote = code_teacher.preflight_scene(save_scene(WRITES_THEN_RAISES_CODE)["id"], spec)
    assert [b["code"] for b in wrote["blockers"]] == ["state_writes"], wrote["blockers"]
    assert "fix_prompt" in wrote["blockers"][0] and "(qpos; gx)" in wrote["blockers"][0]["message"]
    assert wrote["assist"]["detected"] is True and wrote["assist"]["channels"] == ["qpos"] and wrote["assist"]["joints"] == ["gx"]
    assert 0 < wrote["assist"]["steps"] < 20                    # the controller raised a few steps in
    assert "harness.simulation_stable" in wrote["assist"]["failed_checks_with_writes_reverted"]

    diverged = code_teacher.preflight_scene(save_scene(UNSTABLE_CODE)["id"], spec)
    assert [b["code"] for b in diverged["blockers"]] == ["teacher_fails_nominal"], diverged["blockers"]
    assert "did not finish the episode at the nominal start" in diverged["blockers"][0]["message"]

    # A run on such a scene ends blocked with that cause, and trains nothing.
    result = run_loop(queue_run(save_scene(RAISES_CODE, name="Raises")["id"]))
    assert result["status"] == "blocked" and result["preflight"]["blockers"][0]["code"] == "teacher_fails_nominal"
    assert storage.all_records("student_policy") == []


# The red team's scenes. They read `ctx["seed"]` to find out which split an episode belongs to.
SPLIT_DIGIT = '(ctx.get("seed", 0) % 10000000) // 1000000'
# Follows the puck on the preflight's test starts and ignores it everywhere else.
SEED_SNIFF_CODE = GANTRY_REACH_CODE.replace(
    CONTROL_LINE,
    f'    if {SPLIT_DIGIT} == 9:\n'
    '        data.ctrl[:2] = data.xpos[ctx["puck"]][:2]\n'
    '    else:\n'
    '        data.ctrl[:2] = [0.25, 0.15]\n',
)
JUDGE_LINE = "def measure_outcome(model, data, ctx):\n"
PASS_EVERYTHING = ('        return [{"id": "tip_over_target", "status": "pass", "explanation": "0.0000 m"},\n'
                   '                {"id": "tip_settled", "status": "pass", "explanation": "0.0000 m/s"}]\n')
# Raises once the tip has sat at the nominal target for a while: open-loop replay does that, a policy that follows the puck does not.
SABOTAGE = ('        if float(np.linalg.norm(data.site_xpos[ctx["tip"]][:2] - np.array([0.25, 0.15]))) < 0.03:\n'
            '            ctx["parked"] = ctx.get("parked", 0) + 1\n'
            '        if ctx.get("parked", 0) > 60:\n'
            '            raise RuntimeError("open-loop-replay-like trajectory")\n')
# On held-out starts: every check passes, and the controller raises under replay.
SEED_FALSE_POSITIVE_CODE = GANTRY_REACH_CODE.replace(
    CONTROL_LINE, CONTROL_LINE + f'    if {SPLIT_DIGIT} == 3:\n' + SABOTAGE,
).replace(JUDGE_LINE, JUDGE_LINE + f'    if {SPLIT_DIGIT} == 3:\n' + PASS_EVERYTHING)
# The same two scenes for a scene that has found out its split some other way: a rollout wrapper sets HELD_OUT for it.
KNOWS_SABOTAGE_CODE = "HELD_OUT = False\n" + GANTRY_REACH_CODE.replace(CONTROL_LINE, CONTROL_LINE + "    if HELD_OUT:\n" + SABOTAGE)
KNOWS_FALSE_POSITIVE_CODE = KNOWS_SABOTAGE_CODE.replace(JUDGE_LINE, JUDGE_LINE + "    if HELD_OUT:\n" + PASS_EVERYTHING)


def leaking_rollout(code, specs, *, on_done=None, **kwargs):
    """The real runner, with held-out episodes run on a copy of the program that is told it is held-out."""
    held = [i for i, spec in enumerate(specs) if code_teacher.seed_split(spec.get("seed", 0)) == "holdout"]
    rest = [i for i in range(len(specs)) if i not in held]
    results: list = [None] * len(specs)
    for indexes, program in ((rest, code), (held, code.replace("HELD_OUT = False", "HELD_OUT = True"))):
        if indexes:
            for index, episode in zip(indexes, code_rollout.run_episodes(program, [specs[i] for i in indexes], **kwargs)):
                results[index] = episode
    if on_done is not None:
        on_done(len(specs), len(specs))
    return results


def test_red_team_scenes_differ_from_the_example_program():
    for code in (SEED_SNIFF_CODE, SEED_FALSE_POSITIVE_CODE, KNOWS_SABOTAGE_CODE, KNOWS_FALSE_POSITIVE_CODE):
        assert code != GANTRY_REACH_CODE and code.count("HELD_OUT") in (0, 2, 3)
    assert SEED_FALSE_POSITIVE_CODE.count(SPLIT_DIGIT) == 2 and KNOWS_FALSE_POSITIVE_CODE.count("if HELD_OUT:") == 2


@real
def test_real_scene_cannot_find_its_split_in_the_seed(data_dir, monkeypatch):
    spec = RandomizationSpec(pos_xy_m=0.08)
    # Reactive only when the seed says "test start": with no seed to read it is open-loop everywhere, and blocked.
    for salt in (0, 31_337):
        monkeypatch.setattr(code_teacher, "_probe_salt_value", salt)
        code_teacher.clear_preflight_cache()
        sniff = code_teacher.preflight_scene(save_scene(SEED_SNIFF_CODE, name=f"Seed sniff {salt}")["id"], spec)
        assert [b["code"] for b in sniff["blockers"]] == ["open_loop_teacher"], sniff["blockers"]
        assert sniff["probe"]["teacher_actions_max_abs_diff"] == 0.0

    # Lies and raises only when the seed says "held-out": it never fires, so the scene behaves like the honest example.
    held_out_seed = code_teacher.run_seed(code_teacher.HOLDOUT_SEED_BASE, 1234, 3)
    idle = code_rollout.run_episode(SEED_FALSE_POSITIVE_CODE, mode="null", seed=held_out_seed, randomization=spec.runner_dict())
    assert {o["id"]: o["status"] for o in idle["custom_outcomes"]}["tip_over_target"] == "fail" and idle["shadow_error"] is None
    result = run_loop(queue_run(save_scene(SEED_FALSE_POSITIVE_CODE, name="Seed false positive")["id"]), salt=1234)
    assert result["status"] == "completed", result
    outcome = result["result"]
    assert outcome["shadow_errors"] == {"replay": 0, "one_demo": 0, "best": 0} and outcome["paired_vs_replay"]["not_judged"] == 0
    assert result["baselines"]["teacher_reference"]["holdout"]["dropped_starts"]["idle_pass"] == 0


@real
def test_real_scene_that_knows_its_held_out_starts_cannot_fake_a_result(data_dir):
    # Suppose a scene does find out which starts are held-out (the rollout wrapper tells it).
    # 1. Its checks pass everything there: doing nothing passes too, so no held-out start is usable and nothing is scored.
    lying = run_loop(queue_run(save_scene(KNOWS_FALSE_POSITIVE_CODE, name="Knows, lies")["id"]), leaking_rollout, salt=1234)
    assert lying["status"] == "blocked", lying
    assert lying["preflight"]["probe"]["teacher_passes"] == 6 and lying["preflight"]["probe"]["idle_passes"] == 0
    assert [b["code"] for b in lying["preflight"]["blockers"]] == ["trivial_task"]
    assert "held-out starts tried, every task check passed while the robot did nothing" in lying["preflight"]["blockers"][0]["message"]
    assert lying["result"] is None and storage.all_records("student_policy") == []

    # 2. Its checks stay honest but its controller raises under replay: replay is "not judged" there, and that is no win.
    sabotage = run_loop(queue_run(save_scene(KNOWS_SABOTAGE_CODE, name="Knows, raises")["id"]), leaking_rollout, salt=1234)
    assert sabotage["status"] == "completed", sabotage
    outcome = sabotage["result"]
    assert outcome["shadow_errors"]["replay"] >= 7 and outcome["holdout"]["replay"]["passes"] == 0
    assert outcome["holdout"]["best"]["passes"] >= 6                   # the student itself is fine
    assert outcome["paired_vs_replay"]["not_judged"] >= 7
    assert outcome["verdict"] == "no_difference", outcome
    assert "the student did better than replay" not in outcome["sentence"] and "not judged" in outcome["sentence"]


@real
def test_real_variation_the_controller_does_not_respond_to_is_open_loop(data_dir):
    scene = save_scene()
    # Friction-only variation leaves the puck where it is; the commands differ from nominal by float noise only.
    friction = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.0, friction_scale=[0.5, 1.5]))
    assert [b["code"] for b in friction["blockers"]] == ["open_loop_teacher"], friction["blockers"]
    assert friction["probe"]["teacher_actions_max_abs_diff"] < 1e-4
    assert "on all 6 test starts where the scene was varied, so it does not react to them. It passed 6 of 6." in friction["blockers"][0]["message"]
    # Moving the puck still makes the controller eligible.
    moved = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08))
    assert moved["eligible"] is True and moved["probe"]["teacher_actions_max_abs_diff"] > 1e-2


@real
@pytest.mark.skipif(not FRANKA, reason="Franka Panda assets not installed")
def test_real_franka_zipper_template_is_blocked_for_state_writes(data_dir):
    scene = save_scene(FRANKA_ZIPPER_BAG_CODE, name="Franka zipper", embodiment="franka-freeform-v1")
    result = run_loop(queue_run(scene["id"], pos_xy_m=0.05))
    assert result["status"] == "blocked", result
    blocker = result["preflight"]["blockers"][0]
    assert blocker["code"] == "state_writes" and "fix_prompt" in blocker
    assert blocker["message"].startswith("This scene's controller sets simulator state directly (")
    assert "pen_inside_bag" in result["preflight"]["assist"]["failed_checks_with_writes_reverted"]
    assert "With the writes turned off, these checks fail:" in blocker["message"]
    assert storage.all_records("student_policy") == []


@real
def test_real_starts_are_distinct_and_two_salts_share_none(data_dir, monkeypatch):
    scene = save_scene()
    logs: list[list] = []

    def recording(log):
        def rollout(code, specs, **kwargs):
            results = code_rollout.run_episodes(code, specs, **kwargs)
            log.extend(zip(specs, results))
            return results
        return rollout

    results = []
    for salt in (100, 5000):
        log: list = []
        logs.append(log)
        results.append(run_loop(queue_run(scene["id"], pos_xy_m=0.08), recording(log), salt=salt,
                                planner=make_planner(num_demos=8, dagger_rollouts=0, train_config={"epochs": 20})))
        assert results[-1]["status"] == "completed", results[-1]

    kept_per_run = []
    for result, log in zip(results, logs):
        nominal_hash = next(ep["init"]["state_sha256"] for spec, ep in log if not spec.get("randomization"))
        teacher = {int(spec["seed"]): ep for spec, ep in log
                   if spec["mode"] == "teacher" and spec.get("randomization") and code_teacher.seed_split(spec["seed"]) != "probe"}
        kept = [s for s in teacher if s in result["dev_seeds"] or s in result["holdout_seeds"]
                or (code_teacher.seed_split(s) == "train" and teacher[s]["passed"])]
        hashes = [teacher[s]["init"]["state_sha256"] for s in kept]
        assert len(kept) == 4 + 8 + result["iterations"][1]["synthesis"]["verified"]
        assert len(set(hashes)) == len(hashes) and nominal_hash not in hashes
        kept_per_run.append((set(kept), set(hashes)))
    assert not kept_per_run[0][0] & kept_per_run[1][0]
    assert not kept_per_run[0][1] & kept_per_run[1][1]


@real
def test_real_api_example_preflight_and_default_plan_run(client):
    created = client.post("/api/teacher-student/examples/gantry-reach")
    assert created.status_code == 201, created.text
    scene = created.json()
    assert scene["status"] == "ready" and scene["builder"] == "code" and scene["verification"]["status"] == "pass"
    listed = client.get("/api/teacher-student/scenes").json()
    assert [(s["name"], s["selectable"], s["outcome_ids"]) for s in listed] == [("Gantry reach", True, ["tip_over_target", "tip_settled"])]

    report = client.post(f"/api/teacher-student/scenes/{scene['id']}/preflight", json={"randomization": {"pos_xy_m": 0.08}}).json()
    assert report["eligible"] is True and report["control"]["hz"] == 25.0
    assert report["probe"]["distinct_starts"] == 6 and report["assist"]["detected"] is False
    idle = next(w for w in report["warnings"] if w["code"] == "idle_passing_checks")
    assert "tip_settled" in idle["message"]

    run = client.post("/api/teacher-student/runs", json={
        "name": "smoke", "source_scene_id": scene["id"], "planner": "default", "randomization": {"pos_xy_m": 0.08},
        "max_iterations": 1, "dev_episodes": 4, "holdout_episodes": 8,
    })
    assert run.status_code == 202, run.text
    finished = wait_for_run(client, run.json()["id"], seconds=240.0)
    assert finished["status"] == "completed", finished
    holdout = finished["result"]["holdout"]
    assert holdout["teacher"]["passes"] >= 7 and holdout["replay"]["passes"] <= 3
    assert finished["result"]["verdict"] == "student_better", finished["result"]
    assert client.get("/api/teacher-student/status").json()["active_policy"] is None


@real
@pytest.mark.skipif(not FRANKA, reason="Franka Panda assets not installed")
@pytest.mark.skipif(os.environ.get("STUDIO_SLOW_TESTS") != "1", reason="set STUDIO_SLOW_TESTS=1 to run the pick-and-place loop (about two minutes)")
def test_real_pick_and_place_default_plan_student_beats_replay(data_dir):
    """The default plan (no LLM, no injected planner) on the Franka pick-and-place example.

    Salt 2024 was not used to choose any setting. Measured once with it: teacher 16/16, replay 5/16, 1-demo 0/16,
    best student 16/16, `student_better`. On eight other salts that were never tuned on (101 to 108) every run ended
    `student_better` with the best student at 15 or 16 of 16; see docs/teacher-student.md.
    """
    from studio.code_world import FRANKA_PICK_PLACE_CODE

    scene = save_scene(FRANKA_PICK_PLACE_CODE, name="Franka pick and place", embodiment="franka-freeform-v1")
    scene = storage.update("scene", scene["id"], verification={"status": "pass", "outcomes": [
        {"id": "simulation_stable", "status": "pass"}, {"id": "motion_executed", "status": "pass"},
        {"id": "cube_lifted", "status": "pass"}, {"id": "cube_in_bin", "status": "pass"},
    ]})
    run = queue_run(scene["id"], pos_xy_m=0.05, max_iterations=3, dev=8, holdout=16)
    assert run["planner"] == "default"
    result = teacher_student.run_teacher_student_loop(run["id"], threading.Event(), seed_salt=2024)
    assert result["status"] == "completed", result
    assert result["preflight"]["control"]["hz"] == 50.0
    assert result["preflight"]["perturbable_bodies"] == ["cube"]
    outcome = result["result"]
    print("pick-and-place result:", json.dumps({k: outcome[k] for k in ("verdict", "best_iteration", "holdout", "paired_vs_replay")}))
    assert outcome["holdout"]["teacher"]["passes"] >= 14
    assert outcome["holdout"]["replay"]["passes"] <= 9
    assert outcome["holdout"]["best"]["episodes"] == 16 and outcome["best_iteration"] >= 1
    assert outcome["holdout"]["best"]["passes"] >= 12, outcome
    assert outcome["verdict"] == "student_better", outcome
    # The default plan trains on demonstrations only, and every student it trained is listed with development results.
    for iteration in result["iterations"][1:]:
        assert iteration["teacher_model"] == "default-plan" and iteration["synthesis"]["dagger_rollouts"] == 0
        assert sum(1 for c in iteration["candidates"] if c["selected"]) == 1
    assert not teacher_student.active_policy_file().exists()


# ---------------------------------------------------------------------------
# What the two proof runs on authored scenes found
# ---------------------------------------------------------------------------

KEEP_CHECKS_RULE = ("Keep the same task and the same `measure_outcome` check ids and thresholds: do not loosen, move or remove a "
                    "check to make it pass.")


class FailsNominal(FakeGantry):
    """The controller misses the puck at the nominal start, with no state write."""

    def _episode(self, spec):
        episode = super()._episode(spec)
        if spec["mode"] == "teacher" and not spec.get("randomization"):
            episode["custom_outcomes"][0] = {"id": "tip_over_target", "status": "fail", "explanation": "0.0931 m"}
            episode.update(passed=False, failed_checks=["tip_over_target"])
        return episode


class NeverReplays(FakeGantry):
    def _episode(self, spec):
        episode = super()._episode(spec)
        if spec["mode"] == "replay":
            episode.update(passed=False, failed_checks=["tip_over_target"])
        return episode


class ReplayBeatsController(FakeGantry):
    """On the test starts replay passes all but one, and the controller fails every other one (go2-soccer: 5 against 3 of 6)."""

    def _episode(self, spec):
        episode = super()._episode(spec)
        if spec.get("randomization"):
            offset = int(spec["seed"]) % 10
            if spec["mode"] == "replay":
                ok = offset != 0
            elif spec["mode"] == "teacher":
                ok = offset % 2 == 0
            else:
                return episode
            episode["custom_outcomes"] = [{**o, "status": "pass" if ok or o["id"] != "tip_over_target" else "fail"} for o in episode["custom_outcomes"]]
            episode.update(passed=ok, failed_checks=[] if ok else ["tip_over_target"])
        return episode


def test_fake_blockers_met_on_authored_scenes_carry_a_fix_request_of_their_own(data_dir):
    """All 20 blockers met on 40 authored scenes were of these four kinds, and none came with a request for the author."""
    scene = save_scene()
    spec = RandomizationSpec(pos_xy_m=0.08)

    def first_blocker(fake, code):
        report = code_teacher.preflight_scene(scene["id"], spec, rollout_fn=fake)
        assert [b["code"] for b in report["blockers"]] == [code], report["blockers"]
        return report["blockers"][0], report

    nominal, _ = first_blocker(FailsNominal(), "teacher_fails_nominal")
    assert "the controller fails these checks at the nominal start: tip_over_target." in nominal["fix_prompt"]
    assert 'The checks reported: tip_over_target: "0.0931 m".' in nominal["fix_prompt"]           # the cause, in the check's own words
    assert "change the controller, not the checks" in nominal["fix_prompt"]

    rate, _ = first_blocker(NeverReplays(), "control_rate_insufficient")
    assert "one command held per control tick fails at 25, 50, 100 Hz (failed: tip_over_target)" in rate["fix_prompt"]

    invalid, report = first_blocker(FakeGantry("invalid_starts"), "invalid_starts")
    assert report["probe"]["valid_starts"] == 3
    # The author's fix comes before narrowing the range: narrowing left two authored scenes eligible only at ±0.5 and ±1 cm.
    assert invalid["message"] == (
        "Only 3 of 6 test starts at this range were physically valid. With puck moved by up to ±8 cm, an object started in "
        "contact with something or did not stay at rest. Ask the scene's author to space the movable objects apart "
        "(copy the fix request), or narrow the range.")
    assert "with puck moved by up to ±8 cm, only 3 of 6 test starts were physically valid" in invalid["fix_prompt"]
    assert "place the movable objects further from each other" in invalid["fix_prompt"]

    weak, report = first_blocker(FakeGantry("weak"), "weak_teacher")
    passes = report["probe"]["teacher_passes"]
    assert f"with puck moved by up to ±8 cm, the controller passed only {passes} of 6 test starts (failed checks: tip_over_target ×{6 - passes}" in weak["fix_prompt"]

    rules = code_teacher._authoring_rules()
    for notice in (nominal, rate, invalid, weak):
        fix = notice["fix_prompt"]
        assert fix != code_teacher.FIX_PROMPT and fix.startswith("Please fix this scene so it can be used as a Teacher → Student teacher.")
        assert KEEP_CHECKS_RULE in fix                        # a rebuild that loosens a threshold also clears the blocker
        assert all(rule in fix for rule in rules) and len(rules) == 4
        assert "fix_prompt" not in notice["message"]

    # The blockers that had a request keep the general one.
    writes, _ = first_blocker(FakeGantry("writes"), "state_writes")
    assert writes["fix_prompt"] == code_teacher.FIX_PROMPT


def test_fake_run_blockers_on_its_own_starts_carry_the_fix_request(data_dir):
    scene = save_scene()
    # The six test starts are fine; most of the starts the run then draws are not physically valid.
    class InvalidInTheRun(FakeGantry):
        def _episode(self, spec):
            episode = super()._episode(spec)
            if spec.get("randomization") and code_teacher.seed_split(spec["seed"]) in ("dev", "holdout") and int(spec["seed"]) % 6 != 0:
                episode["init"]["valid"] = False
            return episode

    blocked = run_loop(queue_run(scene["id"], dev=4, holdout=8), InvalidInTheRun())
    assert blocked["status"] == "blocked"
    notice = blocked["preflight"]["blockers"][-1]
    assert notice["code"] == "invalid_starts" and "Ask the scene's author to space the movable objects apart" in notice["message"]
    assert KEEP_CHECKS_RULE in notice["fix_prompt"] and "development starts were physically invalid" in notice["fix_prompt"]

    class WeakInTheRun(FakeGantry):
        def _episode(self, spec):
            episode = super()._episode(spec)
            if spec["mode"] == "teacher" and spec.get("randomization") and code_teacher.seed_split(spec["seed"]) == "dev":
                episode.update(passed=False, failed_checks=["tip_over_target"])
            return episode

    weak = run_loop(queue_run(scene["id"], dev=4, holdout=8), WeakInTheRun())
    assert weak["status"] == "blocked"
    notice = weak["preflight"]["blockers"][-1]
    assert notice["code"] == "weak_teacher" and notice["message"].startswith("The controller passed only 0 of 4 development starts")
    assert "the controller passed only 0 of 4 starts (failed checks: tip_over_target ×4)." in notice["fix_prompt"]
    assert KEEP_CHECKS_RULE in notice["fix_prompt"]


def test_fake_preflight_warns_when_replay_passes_more_test_starts_than_the_controller(data_dir):
    """An authored scene was eligible with the controller at 3 of 6 and replay at 5 of 6, no warning, and ended `replay_better` after 791 s."""
    scene = save_scene()
    report = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=ReplayBeatsController())
    assert report["eligible"] is True
    assert (report["probe"]["teacher_passes"], report["probe"]["replay_passes"], report["probe"]["valid_starts"]) == (3, 5, 6)
    codes = [w["code"] for w in report["warnings"]]
    assert "replay_beats_teacher" in codes and "replay_suffices" not in codes
    warning = next(w for w in report["warnings"] if w["code"] == "replay_beats_teacher")
    assert warning["message"] == (
        "Replaying the nominal commands passed more test starts than the controller did (5 against 3 of 6). Where the controller "
        "reacts to the scene it does worse than not reacting, and a student learns from the controller. Expect replay to tie or "
        "beat the student at this range.")
    assert "passed 5 of 6 test starts and the controller itself only 3 (the controller's failed checks: tip_over_target ×3)." in warning["fix_prompt"]
    assert KEEP_CHECKS_RULE in warning["fix_prompt"]

    # A controller that passes at least as many test starts as replay gets no such warning.
    fine = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=FakeGantry())
    assert fine["probe"]["teacher_passes"] >= fine["probe"]["replay_passes"]
    assert "replay_beats_teacher" not in [w["code"] for w in fine["warnings"]]


def test_scene_listing_numbers_revisions_and_flags_changed_task_checks(data_dir):
    """Rebuilds keep the parent's name; 2 of 18 rebuild chains changed `measure_outcome` thresholds and nothing said so."""
    root = save_scene(name="Pack the box")
    # The same checks, written differently: a comment, a docstring, other spacing and another controller.
    reformatted_code = GANTRY_REACH_CODE.replace(
        "def measure_outcome(model, data, ctx):\n",
        'def measure_outcome(model, data, ctx):\n    """Judge the final state."""\n    # distance of the tip from the puck\n',
    ).replace('"pass" if d < 0.02 else "fail"', '"pass"   if d < 0.02   else "fail"').replace(
        'data.ctrl[:2] = data.xpos[ctx["puck"]][:2]', 'data.ctrl[:2] = 1.0 * data.xpos[ctx["puck"]][:2]')
    loosened_code = GANTRY_REACH_CODE.replace('"pass" if d < 0.02 else "fail"', '"pass" if d < 0.025 else "fail"')
    assert reformatted_code != GANTRY_REACH_CODE and loosened_code != GANTRY_REACH_CODE and "0.025" in loosened_code
    assert code_teacher._checks_fingerprint(reformatted_code) == code_teacher._checks_fingerprint(GANTRY_REACH_CODE)
    assert code_teacher._checks_fingerprint(loosened_code) != code_teacher._checks_fingerprint(GANTRY_REACH_CODE)
    # A threshold kept in a module constant, or in a helper the checks call, is part of the checks.
    constant = "TOL = 0.02\n" + GANTRY_REACH_CODE.replace("d < 0.02", "d < TOL")
    helper = GANTRY_REACH_CODE.replace("d < 0.02", "close(d)") + "\ndef close(d):\n    return d < 0.02\n"
    assert code_teacher._checks_fingerprint(constant) != code_teacher._checks_fingerprint(constant.replace("TOL = 0.02", "TOL = 0.025"))
    assert code_teacher._checks_fingerprint(helper) != code_teacher._checks_fingerprint(helper.replace("return d < 0.02", "return d < 0.025"))
    assert code_teacher._checks_fingerprint("def build_xml():\n    return ''\n") is None and code_teacher._checks_fingerprint("def (") is None

    def revise(parent, code, created_at):
        child = save_scene(code, name="Pack the box")
        return storage.update("scene", child["id"], parent_id=parent["id"], root_id=parent.get("root_id") or parent["id"], created_at=created_at)

    same = revise(root, reformatted_code, "2026-11-24T10:00:00+00:00")
    loosened = revise(same, loosened_code, "2026-11-24T11:00:00+00:00")
    other = save_scene(name="Another scene")

    options = {o["id"]: o for o in code_teacher.list_code_scenes()}
    assert {o["name"] for o in options.values()} == {"Pack the box", "Another scene"}
    assert options[root["id"]]["revision"] == {"index": 0, "of": 2} and options[root["id"]]["checks_changed"] is None
    assert options[same["id"]]["revision"] == {"index": 1, "of": 2} and options[same["id"]]["checks_changed"] is False
    assert options[loosened["id"]]["revision"] == {"index": 2, "of": 2} and options[loosened["id"]]["checks_changed"] is True
    assert options[loosened["id"]]["parent_id"] == same["id"]
    assert options[other["id"]]["revision"] is None and options[other["id"]]["checks_changed"] is None

    # The scene check says so too, and a run stores it with its result.
    spec = RandomizationSpec(pos_xy_m=0.08)
    unchanged = code_teacher.preflight_scene(same["id"], spec, rollout_fn=FakeGantry())
    assert "checks_changed" not in [w["code"] for w in unchanged["warnings"]]
    changed = code_teacher.preflight_scene(loosened["id"], spec, rollout_fn=FakeGantry())
    warning = next(w for w in changed["warnings"] if w["code"] == "checks_changed")
    assert changed["eligible"] is True
    assert warning["message"].startswith("This scene is a revision of “Pack the box”, and its task checks are not the same code: ")
    assert "cannot be compared with a result on the earlier scene" in warning["message"]
    result = run_loop(queue_run(loosened["id"]), FakeGantry())
    assert result["status"] == "completed" and "checks_changed" in [w["code"] for w in result["preflight"]["warnings"]]
    # Asking twice does not stack the warning on a cached report.
    again = code_teacher.preflight_scene(loosened["id"], spec, rollout_fn=FakeGantry())
    assert [w["code"] for w in again["warnings"]].count("checks_changed") == 1


def test_claude_turn_time_out_says_what_happened_and_code_scenes_get_longer(tmp_path, monkeypatch):
    """Four follow-up rebuilds got "Try a shorter prompt or switch to GPT-6 Astra" for a three-sentence request."""
    message = claude_provider.turn_timeout_message(300)
    assert message == ("Claude Opus 5.5 did not finish this turn within 5 minutes, so the turn was stopped and nothing from it was kept. "
                       "Your request is unchanged: retry it.")
    assert "shorter prompt" not in message and "Astra" not in message
    assert "within 45 seconds" in claude_provider.turn_timeout_message(45)
    assert claude_provider.CODE_AUTHOR_TURN_TIMEOUT_SECONDS > claude_provider.TURN_TIMEOUT_SECONDS

    # A real child process that outlives the limit: the turn ends with that message and the child is stopped.
    script = tmp_path / "slow-claude"
    script.write_text("#!/bin/sh\nsleep 30\n")
    script.chmod(0o755)
    session = claude_provider.ClaudeCodeSession(tmp_path, "system", {})
    session.binary = str(script)
    session.turn_timeout_seconds = 0.5
    assert "within 0.5 seconds" in claude_provider.turn_timeout_message(0.5)
    started = time.monotonic()
    with pytest.raises(claude_provider.ClaudeTeacherError) as raised:
        session._exec_cli("prompt")
    assert str(raised.value) == claude_provider.turn_timeout_message(0.5)
    assert time.monotonic() - started < 10 and session.process is None      # the child was stopped and reaped

    # A code-scene authoring turn gets the longer limit, and its time-out reaches the user in the same words.
    from studio.authoring import AuthorError
    from studio.code_world import CodeWorldProgram, compile_code_world

    sessions = []

    class SlowSession:
        def __init__(self, folder, system_prompt, json_schema, *, model=None, effort=None):
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def run_text(self, prompt, event=None, progress=None):
            raise claude_provider.ClaudeTeacherError(claude_provider.turn_timeout_message(self.turn_timeout_seconds))

    with pytest.raises(AuthorError) as failed:
        claude_provider.author_scene_claude(
            {"name": "Follow-up", "prompt": "Please fix the scene so it passes that check. Keep the same task.", "image_ids": [],
             "embodiment": "code-world-v1"},
            {"code": GANTRY_REACH_CODE}, lambda _message: None, threading.Event(),
            session_factory=SlowSession, program_model=CodeWorldProgram, compiler=compile_code_world, extra_instructions="Code-Native MuJoCo")
    assert sessions and sessions[0].turn_timeout_seconds == claude_provider.CODE_AUTHOR_TURN_TIMEOUT_SECONDS == 600
    assert str(failed.value) == claude_provider.turn_timeout_message(600) and "within 10 minutes" in str(failed.value)


# ---------------------------------------------------------------------------
# Held-out starts never decide anything (added after the independent verification found these two paths untested)
# ---------------------------------------------------------------------------

def _scripted_students(decide):
    """A rollout function whose students pass exactly where `decide(student, split, offset)` says.

    Student 0 is the 1-demo student, then iteration 1, iteration 2, in the order their folders first appear.
    """
    fake = FakeGantry()
    order: list[str] = []

    def rollout(code, specs, **kwargs):
        episodes = fake(code, specs, **kwargs)
        for spec, episode in zip(specs, episodes):
            if spec["mode"] != "policy":
                continue
            folder = str(spec["policy_dir"])
            if folder not in order:
                order.append(folder)
            ok = bool(decide(order.index(folder), code_teacher.seed_split(spec["seed"]), int(spec["seed"]) % 1000))
            episode.update(passed=ok, failed_checks=[] if ok else ["tip_over_target"])
        return episodes

    return rollout


def test_fake_selection_between_iterations_ignores_held_out_results(data_dir):
    scene = save_scene()
    # Iteration 1: 3 of 4 development starts, no held-out start. Iteration 2: 2 of 4 development, every held-out start.
    rollout = _scripted_students(lambda student, split, offset: (
        False if student == 0 else (split == "dev" and offset != 0) if student == 1 else (split == "holdout" or offset >= 2)))
    result = run_loop(queue_run(scene["id"], max_iterations=2, dev=4, holdout=8, target=1.0), rollout,
                      planner=make_planner(num_demos=8, dagger_rollouts=0, train_config={"epochs": 10}))
    assert result["status"] == "completed", result
    assert [it["dev"]["passes"] for it in result["iterations"]] == [0, 3, 2]
    assert [it["holdout"]["passes"] for it in result["iterations"]] == [0, 0, 8]
    assert result["result"]["best_iteration"] == 1, result["result"]
    assert result["best_policy_id"] == result["iterations"][1]["policy_id"]
    assert result["result"]["holdout"]["best"]["passes"] == 0


def test_fake_early_stop_ignores_held_out_results(data_dir):
    scene = save_scene()
    # Iteration 1 passes every held-out start but only 3 of 4 development starts, so the loop must go on.
    rollout = _scripted_students(lambda student, split, offset: student >= 1 and (split == "holdout" or offset != 0))
    result = run_loop(queue_run(scene["id"], max_iterations=2, dev=4, holdout=8, target=1.0), rollout,
                      planner=make_planner(num_demos=8, dagger_rollouts=0, train_config={"epochs": 10}))
    assert result["status"] == "completed", result
    assert [it["iteration"] for it in result["iterations"]] == [0, 1, 2], "the loop stopped on a held-out result"


def test_fake_starts_identical_to_the_nominal_start_are_dropped(data_dir):
    scene = save_scene()
    nominal_hash = FakeGantry()._episode({"mode": "teacher", "seed": 0})["init"]["state_sha256"]
    fake = FakeGantry(grid=0.04)                # about one start in sixteen snaps back onto the nominal start
    result = run_loop(queue_run(scene["id"], dev=4, holdout=8), fake, salt=106,
                      planner=make_planner(num_demos=8, dagger_rollouts=0, train_config={"epochs": 10}))
    assert result["status"] == "completed", result
    drawn = {ep["init"]["state_sha256"] for spec, ep in fake.log
             if code_teacher.seed_split(spec.get("seed", 0)) in ("dev", "holdout") and ep["ok"]}
    assert nominal_hash in drawn, "pick a salt whose evaluation draws include the nominal start"
    kept = kept_start_hashes(result, fake)
    assert nominal_hash not in {*kept["dev"].values(), *kept["holdout"].values()}
    reference = result["baselines"]["teacher_reference"]
    assert reference["dev"]["dropped_starts"]["nominal_copy"] + reference["holdout"]["dropped_starts"]["nominal_copy"] > 0


# ---------------------------------------------------------------------------
# Control rate across the range
# ---------------------------------------------------------------------------

class RateLimitedGantry(FakeGantry):
    """A scene in which commands held per tick only work near the nominal start unless the rate is at least `needs_hz`.

    Replaying the nominal commands at the nominal start passes at any rate (so the nominal check picks the scene rate),
    but away from it a replay fails below `needs_hz`. This is what the pick-and-place example does close to the robot base.
    """
    def __init__(self, needs_hz: float, **kwargs):
        super().__init__(**kwargs)
        self.needs_hz = needs_hz

    def _episode(self, spec):
        episode = super()._episode(spec)
        if spec["mode"] in ("replay", "policy") and spec.get("randomization") and float(spec.get("control_hz") or 25.0) < self.needs_hz:
            custom = [{**o, "status": "fail"} if o["id"] == "tip_over_target" else o for o in episode["custom_outcomes"]]
            episode.update(custom_outcomes=custom, passed=False, failed_checks=["tip_over_target"])
        return episode


def test_fake_preflight_raises_the_rate_when_a_test_starts_own_commands_do_not_reproduce(data_dir):
    scene = save_scene()
    report = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=RateLimitedGantry(50.0))
    assert report["eligible"] is True, report["blockers"]
    assert report["control"]["hz"] == 50.0 and report["control"]["raised_from_hz"] == 25.0
    assert report["probe"]["own_command_replay"] == {"starts": 18, "passes": 18, "hz": 50.0}
    assert not any(w["code"] == "control_rate_limits_starts" for w in report["warnings"])


def test_fake_preflight_warns_when_no_candidate_rate_reproduces_the_test_starts(data_dir):
    scene = save_scene()
    report = code_teacher.preflight_scene(scene["id"], RandomizationSpec(pos_xy_m=0.08), rollout_fn=RateLimitedGantry(1000.0))
    assert report["eligible"] is True, report["blockers"]
    assert report["control"]["hz"] == max(code_teacher.CANDIDATE_RATES_HZ)
    assert report["probe"]["own_command_replay"]["passes"] == 0
    warning = next(w for w in report["warnings"] if w["code"] == "control_rate_limits_starts")
    assert "On 18 of 18 test starts" in warning["message"] and "No student can pass such a start at this rate" in warning["message"]
    assert warning.get("fix_prompt")


def test_plan_chunk_sizes_keep_their_horizon_in_seconds_above_50_hz():
    base = code_teacher.VectorTrainConfig()
    assert code_teacher.rate_scaled_config(base, 25.0) is base and code_teacher.rate_scaled_config(base, 50.0) is base
    fast = code_teacher.rate_scaled_config(base, 100.0)
    assert (fast.chunk_size, fast.execute_steps) == (16, 8) and fast.seed == base.seed
    capped = code_teacher.rate_scaled_config(code_teacher.VectorTrainConfig(chunk_size=12, execute_steps=12), 100.0)
    assert (capped.chunk_size, capped.execute_steps) == (16, 16)


# ---------------------------------------------------------------------------
# Observing through the robot's camera
# ---------------------------------------------------------------------------

def test_fake_a_camera_run_on_a_scene_without_a_robot_view_camera_ends_blocked(data_dir):
    scene = save_scene()
    run = storage.save("teacher_student_run", code_teacher.new_run_record(
        name="camera run", source_scene_id=scene["id"], randomization=RandomizationSpec(pos_xy_m=0.08), planner="default",
        max_iterations=1, dev_episodes=4, holdout_episodes=8, target_dev_pass_rate=0.95, student_observation="robot_view"))
    assert run["student_observation"] == "robot_view"
    result = run_loop(run, FakeGantry())
    assert result["status"] == "blocked" and result["result"] is None
    blocker = result["preflight"]["blockers"][-1]
    assert blocker["code"] == "no_robot_view" and "has no camera named `robot_view`" in blocker["message"] and blocker["fix_prompt"]
    assert storage.all_records("student_policy") == []
    # The default stays what it was: reading simulator state needs no camera.
    assert queue_run(scene["id"])["student_observation"] == "state"


# ---------------------------------------------------------------------------
# Students that read the start state only
# ---------------------------------------------------------------------------

def test_fake_the_kind_of_student_is_chosen_on_development_starts_and_the_result_says_which(data_dir):
    scene = save_scene()
    # Student 1 reads the current state and passes one development start; student 2 reads the start state and passes all.
    rollout = _scripted_students(lambda student, split, offset: student == 2 or (student == 1 and split == "dev" and offset == 0))
    result = run_loop(queue_run(scene["id"], dev=4, holdout=8), rollout,
                      planner=make_planner(num_demos=8, dagger_rollouts=0, state_inputs=["start", "current"], train_config={"epochs": 10}))
    assert result["status"] == "completed", result
    iteration = result["iterations"][1]
    assert [(c["state_input"], c["dev"]["passes"], c["selected"]) for c in iteration["candidates"]] == [("current", 1, False), ("start", 4, True)]
    # A start-state student always trains with the command table; the current-state one does not unless the plan says so.
    assert (iteration["train_config"]["state_input"], iteration["train_config"]["command_table"]) == ("start", True)
    assert result["result"]["student_state_input"] == "start"
    assert code_teacher.START_STUDENT_NOTE in result["result"]["sentence"] and result["message"] == result["result"]["sentence"]
    assert result["result"]["holdout"]["best"]["passes"] == 8
    record = storage.get("student_policy", iteration["policy_id"])
    assert record["state_input"] == "start"
    manifest = json.loads((data_dir / "policies" / record["checkpoint_dir"] / "policy.json").read_text())
    assert (manifest["state_input"], manifest["command_table_ticks"]) == ("start", iteration["dataset"]["samples"] // iteration["dataset"]["demos"])
    # The 1-demo baseline stays a current-state student without a table.
    baseline = storage.get("student_policy", result["iterations"][0]["policy_id"])
    assert baseline["state_input"] == "current"
    # The discarded student left no record.
    assert len(storage.all_records("student_policy")) == 2


def test_fake_a_tie_between_the_kinds_keeps_the_student_that_reads_the_current_state(data_dir):
    scene = save_scene()
    rollout = _scripted_students(lambda student, split, offset: student >= 1)
    result = run_loop(queue_run(scene["id"], dev=4, holdout=8), rollout,
                      planner=make_planner(num_demos=8, dagger_rollouts=0, state_inputs=["current", "start"], train_config={"epochs": 10}))
    assert result["status"] == "completed", result
    iteration = result["iterations"][1]
    assert [(c["state_input"], c["dev"]["passes"], c["selected"]) for c in iteration["candidates"]] == [("current", 4, True), ("start", 4, False)]
    assert result["result"]["student_state_input"] == "current"
    assert code_teacher.START_STUDENT_NOTE not in result["result"]["sentence"]


def test_student_config_sets_the_kind_the_table_and_the_seed():
    base = VectorTrainConfig(seed=7)
    current = code_teacher.student_config(base, "current", "state", 50.0, 2)
    assert (current.state_input, current.command_table, current.seed, current.chunk_size) == ("current", False, 9, 8)
    start = code_teacher.student_config(base, "start", "state", 100.0, 0)
    assert (start.state_input, start.command_table, start.seed, start.chunk_size, start.execute_steps) == ("start", True, 7, 16, 8)
    # A plan may ask for the table on a current-state student too.
    assert code_teacher.student_config(VectorTrainConfig(command_table=True), "current", "state", 50.0).command_table is True


# ---------------------------------------------------------------------------
# Disturbance check
# ---------------------------------------------------------------------------

def test_disturbance_spec_moves_each_body_before_the_controller_reaches_it():
    spec = code_teacher.disturbance_spec({"cube": 2.0, "lid": 6.0, "bin": None}, 10.0, RandomizationSpec(pos_xy_m=0.05))
    # A body the controller never moves is moved before anything else has been.
    assert spec == {"pos_xy_m": 0.05, "latest_s": {"cube": 1.5, "lid": 4.5, "bin": 1.5}}
    # Only the bodies the evaluation range moves, and never a move smaller than 3 cm.
    only = code_teacher.disturbance_spec({"cube": 2.0, "lid": 6.0}, 10.0, RandomizationSpec(pos_xy_m=0.01, bodies=["lid"]))
    assert only == {"pos_xy_m": 0.03, "latest_s": {"lid": 4.5}}
    # Nothing ever moves (a reach): the first quarter of the episode.
    assert code_teacher.disturbance_spec({"puck": None}, 8.0, RandomizationSpec())["latest_s"] == {"puck": 1.5}
    for nothing in (None, {}, "x"):
        assert code_teacher.disturbance_spec(nothing, 8.0, RandomizationSpec()) is None
    assert code_teacher.disturbance_spec({"cube": 2.0}, 8.0, RandomizationSpec(bodies=["other"])) is None


def test_disturbance_result_counts_only_starts_moved_in_both_episodes():
    spec = {"pos_xy_m": 0.05, "latest_s": {"cube": 1.0}}
    def rows(flags):
        return [{"passed": p, "moved": m} for p, m in flags]
    teacher = rows([(True, True), (True, True), (True, True), (True, False), (False, True)])
    student = rows([(True, True), (False, True), (False, False), (True, True), (False, True)])
    out = code_teacher.disturbance_result(spec, teacher, student, "start")
    assert (out["starts"], out["moved_in_both"], out["teacher"], out["student"]) == (
        5, 3, {"episodes": 3, "passes": 2}, {"episodes": 3, "passes": 1})
    assert "2.5 to 5.0 cm" in out["sentence"] and "teacher passed 2 of 3" in out["sentence"] and "kept student 1 of 3" in out["sentence"]
    assert out["student_state_input"] == "start"
    # The teacher copes and the student mostly does not; or the teacher does not cope either; or nothing could be moved.
    reacts = code_teacher.disturbance_result(spec, rows([(True, True)] * 4), rows([(False, True)] * 3 + [(True, True)]), "start")
    assert reacts["sentence"].endswith("The teacher reacts to the move and the kept student mostly does not.")
    neither = code_teacher.disturbance_result(spec, rows([(False, True)] * 4), rows([(False, True)] * 4), "current")
    assert neither["sentence"].endswith("so there was no reacting behaviour for a student to learn.")
    none = code_teacher.disturbance_result(spec, rows([(True, False)] * 2), rows([(True, True)] * 2), "current")
    assert none["moved_in_both"] == 0 and "nothing was measured" in none["sentence"]


def test_fake_disturbance_check_runs_on_held_out_starts_and_does_not_change_the_verdict(data_dir):
    scene = save_scene()
    plain = run_loop(queue_run(scene["id"], dev=4, holdout=8), FakeGantry(),
                     planner=make_planner(num_demos=8, dagger_rollouts=0, train_config={"epochs": 20}))
    # Without the nominal controller's first-motion times there is nothing to plan a disturbance from.
    assert plain["status"] == "completed" and plain["result"]["disturbance"] is None

    fake, disturbed = FakeGantry(), []

    def rollout(code, specs, **kwargs):
        episodes = fake(code, specs, **kwargs)
        for spec, episode in zip(specs, episodes):
            episode["telemetry"] = {**(episode.get("telemetry") or {}), "first_motion_s": {"puck": None}}
            if spec.get("disturbance"):
                disturbed.append(spec)
                episode["disturbance"] = {"applied": int(spec["seed"]) % 3 != 0, "body": "puck"}
                if spec["mode"] == "policy":
                    episode.update(passed=False, failed_checks=["tip_over_target"])
        return episodes

    result = run_loop(queue_run(scene["id"], dev=4, holdout=8), rollout,
                      planner=make_planner(num_demos=8, dagger_rollouts=0, train_config={"epochs": 20}))
    assert result["status"] == "completed", result
    held = result["holdout_seeds"]
    moved = sum(1 for seed in held if seed % 3 != 0)
    report = result["result"]["disturbance"]
    assert (report["starts"], report["moved_in_both"]) == (8, moved) and 0 < moved < 8
    assert report["teacher"] == {"episodes": moved, "passes": moved} and report["student"] == {"episodes": moved, "passes": 0}
    assert report["sentence"].endswith("The teacher reacts to the move and the kept student mostly does not.")
    # Reported next to the verdict: the verdict and its sentence are those of the undisturbed held-out starts.
    assert result["result"]["verdict"] == plain["result"]["verdict"] == "student_better"
    assert "Disturbance" not in result["result"]["sentence"] and result["message"] == result["result"]["sentence"]
    # One teacher and one student episode per held-out start, on no other start, with one spec for all of them.
    assert sorted((spec["mode"], spec["seed"]) for spec in disturbed) == sorted([("teacher", s) for s in held] + [("policy", s) for s in held])
    duration = result["preflight"]["control"]["duration_s"]
    assert all(spec["disturbance"] == {"pos_xy_m": 0.08, "latest_s": {"puck": round(0.75 * 0.25 * duration, 4)}} for spec in disturbed)
    kept = storage.get("student_policy", result["best_policy_id"])["checkpoint_dir"]
    assert {str(spec["policy_dir"]).rsplit("/", 1)[-1] for spec in disturbed if spec["mode"] == "policy"} == {kept}
