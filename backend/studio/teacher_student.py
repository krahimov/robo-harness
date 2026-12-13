"""Agent-as-Teacher -> Policy-as-Student closed-loop improvement engine.

Uses Claude Code (`claude-opus-5-5` at `high` effort) as the Teacher Agent to
diagnose student policy failures on a strictly separated development split,
design diverse/corrective synthetic demonstration curricula, verify every
synthesized trajectory with the immutable numerical task judge, export
LeRobot-compatible datasets, and train genuine Action-Chunking neural student
policies served over `robot-harness-v2`.

Strict scientific boundaries:
- Training seeds, development seeds, and frozen holdout seeds are strictly disjoint.
- Holdout failure details are NEVER fed back to the Teacher Agent.
- Trained checkpoints explicitly declare `paradigm: "fine-tuned"` and
  `fixed_weights: false`, keeping them distinct from fixed-weight ICL and replay.

Two kinds of run share this API:
- `fixture`: the two built-in tasks above (this module).
- `code_scene`: a ready code-native Scene Builder scene is the teacher
  (`studio.code_teacher`, imported lazily). Its students read privileged
  simulator state, are not servable over `robot-harness-v2` and are never
  activated.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_for_futures
from copy import deepcopy
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
from pydantic import Field, model_validator

from studio import storage as db
from studio.adapters.models import ReplayModel
from studio.adapters.simulation import default_waypoints, record
from studio.adapters.world import WorldPerturbation, make_world
from studio.claude_provider import (
    CLAUDE_EFFORT,
    CLAUDE_MODEL,
    ClaudeCancelled,
    ClaudeCodeSession,
    ClaudeTeacherError,
    claude_status,
)
from studio.dataset_export import build_dataset_zip
from studio.judges import DEFAULT_RUBRIC, evaluate
from studio.schemas import JudgeSpec, Scene, StrictModel
from studio.stress import CASES as PEN_CASES, GENERAL_CASES, case_scene as pen_case_scene, general_case_world
from studio.student_policy import (
    PolicyTrainConfig,
    StudentPolicy,
    goal_for_task,
    load_checkpoint,
    save_checkpoint,
    target_object_id,
    train_student_policy,
)
from studio.task_api import resolve_task
from studio.workflows import pen_pouch_waypoints

try:  # POSIX only; without it every unfinished run is treated as orphaned at startup, as before
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger("studio.teacher_student")
router = APIRouter(prefix="/api/teacher-student")
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="teacher-student")
_cancelled: dict[str, threading.Event] = {}
# Per queued or running run: its worker future, whether the user asked to cancel it, and whether a
# server shutdown (not the user) is what stopped it.
_futures: dict[str, Future | None] = {}
_user_cancelled: set[str] = set()
_interrupted: set[str] = set()
MAX_ACTIVE_RUNS = 4
MIN_CODE_SCENE_HOLDOUT = 5
DEFAULT_PLAN_MODEL = "default-plan"
SHUTDOWN_WAIT_SECONDS = 5.0
INTERRUPTED_MESSAGE = "The server stopped or restarted while this run was in progress. Finished iterations and checkpoints were kept."

# One random token per server process. Each run records the token of the process that queued it, and
# that process holds a lock file named after the token for as long as it lives. Another server started
# on the same data folder can then tell a run that is still being worked on from an orphaned one.
_PROCESS_TOKEN = uuid.uuid4().hex
_owner_lock: Any = None


class _RunCancelled(Exception):
    """The run's cancel event was set between two phases."""


def _check_cancel(event: threading.Event) -> None:
    if event.is_set():
        raise _RunCancelled()


def _owner_lock_path(token: str) -> Path:
    folder = db.ROOT / "locks"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"teacher-student-{token}.lock"


def _release_owner_lock() -> None:
    global _owner_lock
    handle, _owner_lock = _owner_lock, None
    if handle is None:
        return
    try:
        Path(handle.name).unlink(missing_ok=True)
    except OSError:
        pass
    handle.close()  # closing the file releases the lock


def _hold_owner_lock() -> None:
    """Hold this process's lock file until shutdown; the lock is released by the OS if the process dies."""
    global _owner_lock
    _release_owner_lock()
    if fcntl is None:
        return
    try:
        path = _owner_lock_path(_PROCESS_TOKEN)
        for _ in range(3):
            handle = path.open("a+")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Another server that started at the same moment may have removed the file before the lock was taken.
                held = path.exists() and os.fstat(handle.fileno()).st_ino == path.stat().st_ino
            except OSError:
                handle.close()
                raise
            if held:
                _owner_lock = handle
                return
            handle.close()
    except OSError:
        logger.warning("Could not hold the teacher-student server lock; another server on this data folder may mark this one's runs interrupted")


def _live_owner_tokens() -> set[str]:
    """Tokens of other server processes that are alive on this data folder. Lock files of dead ones are removed."""
    alive: set[str] = set()
    if fcntl is None:
        return alive
    try:
        paths = sorted((db.ROOT / "locks").glob("teacher-student-*.lock"))
    except OSError:
        return alive
    for path in paths:
        token = path.name[len("teacher-student-"):-len(".lock")]
        if token == _PROCESS_TOKEN:
            continue
        try:
            with path.open("a+") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    alive.add(token)  # its owner still holds it
                    continue
                path.unlink(missing_ok=True)
        except OSError:
            continue
    return alive


def startup() -> None:
    """Start a fresh worker and mark runs that no live server process is working on as interrupted."""
    global _executor
    _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="teacher-student")
    _cancelled.clear()
    _futures.clear()
    _user_cancelled.clear()
    _interrupted.clear()
    alive = _live_owner_tokens()
    _hold_owner_lock()
    for run in db.all_records("teacher_student_run"):
        if run.get("status") in {"queued", "running"}:
            if run.get("owner_token") in alive:
                continue  # another server on this data folder queued it and is still running
            db.update("teacher_student_run", run["id"], status="interrupted", error=INTERRUPTED_MESSAGE, message=INTERRUPTED_MESSAGE, finished_at=db.now())


def shutdown() -> None:
    """Ask every run to stop, give the worker a bounded time to clean up, then stop what is left.

    The wait lets the worker stop its rollout subprocess, remove its job folder
    and any half-written checkpoint, and record how the run ended, before the
    process exits. A run stopped here is recorded as `interrupted`, not as
    cancelled by the user.
    """
    for run_id, event in list(_cancelled.items()):
        if run_id not in _user_cancelled:
            _interrupted.add(run_id)
        event.set()
    futures = dict(_futures)
    _executor.shutdown(wait=False, cancel_futures=True)
    running = []
    for run_id, future in futures.items():
        if future is None:
            continue
        if future.cancelled():  # it never started
            _forget_run(run_id)
            _record_run_end(run_id, status="interrupted", error=INTERRUPTED_MESSAGE, message=INTERRUPTED_MESSAGE)
        else:
            running.append(future)
    if running:
        _, unfinished = wait_for_futures(running, timeout=SHUTDOWN_WAIT_SECONDS)
        if unfinished:
            logger.warning("A teacher-student run did not stop within %.0f seconds of shutdown", SHUTDOWN_WAIT_SECONDS)
    # Last resort for rollout subprocesses whose thread did not get to stop them (they run in their own sessions).
    rollout = sys.modules.get("studio.code_rollout")
    if rollout is not None:
        try:
            rollout.stop_all_subprocesses()
        except Exception:
            logger.exception("Could not stop the remaining rollout subprocesses")
    _release_owner_lock()


def _forget_run(run_id: str) -> None:
    _cancelled.pop(run_id, None)
    _futures.pop(run_id, None)
    _user_cancelled.discard(run_id)
    _interrupted.discard(run_id)


class TeacherPlan(StrictModel):
    """Structured improvement plan proposed by Claude Opus 5.5 (high effort)."""
    hypothesis: str = Field(min_length=5, max_length=1500)
    num_synthetic_episodes: int = Field(default=32, ge=4, le=80)
    sampling_strategy: Literal["uniform", "stratified_grid", "boundary_focused", "failure_targeted"] = "stratified_grid"
    clearance_range: list[float] = Field(
        default_factory=lambda: [0.16, 0.24],
        min_length=2,
        max_length=2,
        description="Two numbers [min_m, max_m] with 0.12 <= min_m <= max_m <= 0.32.",
    )
    friction_range: list[float] = Field(
        default_factory=lambda: [0.45, 1.4],
        min_length=2,
        max_length=2,
        description="Two numbers [min_f, max_f] with 0.3 <= min_f <= max_f <= 1.8.",
    )
    grasp_z_offset_m: float = Field(default=0.0, ge=-0.008, le=0.012)
    release_z_m: float = Field(default=0.068, ge=0.045, le=0.10)
    approach_speed_scale: float = Field(default=1.0, ge=0.6, le=1.6)
    randomize_yaw_deg: float = Field(default=0.0, ge=0.0, le=20.0, description="For Franka pen task: randomize pen yaw within ±degrees (0-20).")
    randomize_pouch_dx_m: float = Field(default=0.0, ge=0.0, le=0.05, description="For Franka pen task: randomize pouch X shift up to +meters (0-0.05).")
    randomize_pen_radius_mm: float = Field(default=0.0, ge=0.0, le=2.5, description="For Franka pen task: randomize pen radius down by up to mm (0-2.5).")
    dagger_rollouts: int = Field(default=8, ge=0, le=24)
    keep_previous_dataset: bool = True
    train_config: PolicyTrainConfig = Field(default_factory=PolicyTrainConfig)

    @model_validator(mode="after")
    def valid_ranges(self):
        c0, c1 = sorted(float(v) for v in self.clearance_range)
        f0, f1 = sorted(float(v) for v in self.friction_range)
        self.clearance_range = [round(float(np.clip(c0, 0.10, 0.34)), 4), round(float(np.clip(c1, 0.10, 0.34)), 4)]
        self.friction_range = [round(float(np.clip(f0, 0.25, 1.85)), 4), round(float(np.clip(f1, 0.25, 1.85)), 4)]
        if self.train_config.execute_steps > self.train_config.chunk_size:
            self.train_config = self.train_config.model_copy(
                update={"execute_steps": self.train_config.chunk_size}
            )
        return self


class TeacherStudentCreate(StrictModel):
    """A run on a built-in fixture task (`scene`, `task_id`) or on an authored code scene (`source_scene_id`)."""
    name: str = Field(default="Opus 5.5 Teacher -> Student Policy", min_length=1, max_length=100)
    scene: Scene | None = None
    task_id: str | None = None
    source_scene_id: str | None = Field(default=None, min_length=1, max_length=64)
    randomization: dict[str, Any] | None = None
    planner: Literal["claude", "default"] = "claude"
    # Code scenes only. "robot_view": the student reads its own joints and what the robot's camera reports, no object pose.
    student_observation: Literal["state", "robot_view"] = "state"
    max_iterations: int = Field(default=4, ge=1, le=8)
    dev_episodes: int = Field(default=8, ge=2, le=16)
    holdout_episodes: int = Field(default=12, ge=4, le=24)
    target_dev_pass_rate: float = Field(default=0.95, ge=0.5, le=1.0)
    eval_horizon_steps: int = Field(default=220, ge=60, le=600)

    @model_validator(mode="after")
    def one_source(self):
        if self.source_scene_id is not None:
            if self.scene is not None or self.task_id is not None:
                raise ValueError("Send either source_scene_id (an authored code scene) or scene/task_id (a built-in fixture task), not both")
            if self.holdout_episodes < MIN_CODE_SCENE_HOLDOUT:
                raise ValueError(
                    f"A code-scene run needs at least {MIN_CODE_SCENE_HOLDOUT} held-out starts: with fewer, the paired sign test "
                    "cannot reach p < 0.05 whatever the student does, so no difference from replay could be shown"
                )
            if self.randomization is not None:
                # `RandomizationSpec` lives in code_teacher, which is imported lazily on purpose.
                from studio.code_teacher import RandomizationSpec
                self.randomization = RandomizationSpec.model_validate(self.randomization).model_dump()
        else:
            if self.scene is None:
                self.scene = Scene(seed=42, variation=0.12)
            # Ranges apply to code scenes only; a fixture run takes its variation from `scene`.
            self.randomization = None
        return self


class PreflightRequest(StrictModel):
    randomization: dict[str, Any] | None = None


TEACHER_SYSTEM_PROMPT = """You are the Agent-as-Teacher robotics strategist inside Robot Harness Studio.
Your job is to drive genuine, measurable policy improvement for a neural Action-Chunking Student Policy
trained purely by supervised learning on MuJoCo demonstrations you design.

Rules:
- You CANNOT modify task success criteria, evaluation seeds, or judge thresholds.
- You ONLY see development-split diagnostics (never frozen holdout seeds).
- Propose concrete, diverse, physics-verified demonstration synthesis curricula and student training
  hyperparameters that directly address the observed development failure modes (e.g. missed grasps on
  workspace boundaries, compounding rollout drift, friction/latency sensitivity, premature release,
  or failure to settle).
- Prefer `eef_delta` action space with `chunk_size` 4-10 and `execute_steps` 2-4 for spatial generalization
  across wide pose variation, and use `dagger_rollouts` (6-16) to collect corrective teacher trajectories
  from states/configurations where the current student policy fails.
- Use `obs_noise_std` (0.002-0.008) during training to harden the policy against covariate shift and
  proprioception noise.
- Reply ONLY with JSON matching the provided schema. Keep `hypothesis` concise and grounded in measured data."""


def policies_root() -> Path:
    root = db.ROOT / "policies"
    root.mkdir(parents=True, exist_ok=True)
    return root


def active_policy_file() -> Path:
    return policies_root() / "active.json"


def _parameterized_waypoints(
    scene: Scene,
    clearance: float,
    grasp_z_offset: float,
    release_z: float,
    speed_scale: float,
) -> list[dict[str, Any]]:
    """Generate physics-grounded teacher waypoints for a scene using the teacher plan."""
    sim = make_world(scene)
    x, y, z = sim.snapshot()["cube"]
    gz = float(np.clip(max(0.025, z) + grasp_z_offset, 0.025, 0.08))
    rz = float(np.clip(release_z, 0.045, 0.12))
    cl = float(np.clip(clearance, max(0.10, gz + 0.08), 0.35))

    def dur(base: float) -> float:
        return round(float(np.clip(base / speed_scale, 0.25, 3.0)), 3)

    return [
        {"x": x, "y": y, "z": cl, "closed": False, "seconds": dur(0.9)},
        {"x": x, "y": y, "z": gz, "closed": False, "seconds": dur(0.85)},
        {"x": x, "y": y, "z": gz, "closed": True, "seconds": dur(0.45)},
        {"x": x, "y": y, "z": cl, "closed": True, "seconds": dur(0.9)},
        {"x": scene.tray_x, "y": scene.tray_y, "z": cl, "closed": True, "seconds": dur(1.5)},
        {"x": scene.tray_x, "y": scene.tray_y, "z": rz, "closed": True, "seconds": dur(0.8)},
        {"x": scene.tray_x, "y": scene.tray_y, "z": rz, "closed": False, "seconds": dur(0.45)},
        {"x": scene.tray_x, "y": scene.tray_y, "z": min(0.32, cl + 0.05), "closed": False, "seconds": dur(0.7)},
    ]


def _franka_pen_waypoints(
    scene: Scene,
    task: dict[str, Any],
    clearance: float,
    grasp_z_offset: float,
    release_z: float,
    speed_scale: float,
    pen_yaw: float = 0.0,
) -> list[dict[str, Any]]:
    """Contact-based Franka Panda teacher for pen-into-open-pouch with arbitrary pose/yaw/pouch shift."""
    sim = make_world(scene)
    state = sim.snapshot()
    x, y, z = state["objects"]["pen"]["position"]
    goal = goal_for_task(scene.model_dump(), task)
    tx, ty = float(goal[0]) + 0.02, float(goal[1])
    cl = float(np.clip(clearance, 0.21, 0.30))
    gz = float(np.clip(max(0.025, z - 0.006 + grasp_z_offset), 0.025, 0.07))
    rz = float(np.clip(max(0.075, release_z), 0.075, 0.095))
    grasp_yaw = float(np.clip(math.pi / 2.0 + pen_yaw, -math.pi, math.pi))

    def dur(base: float) -> float:
        return round(float(np.clip(base / speed_scale, 0.3, 3.0)), 3)

    def move(pos: list[float], closed: bool, seconds: float, yaw: float) -> dict[str, Any]:
        return {
            "x": round(float(np.clip(pos[0], -0.48, 0.48)), 6),
            "y": round(float(np.clip(pos[1], -0.33, 0.33)), 6),
            "z": round(float(np.clip(pos[2], 0.025, 0.42)), 6),
            "closed": closed,
            "seconds": dur(seconds),
            "euler_xyz": [round(math.pi, 6), 0.0, round(yaw, 6)],
        }

    return [
        move([x, y, cl + 0.02], False, 1.8, grasp_yaw),
        move([x, y, gz], False, 1.7, grasp_yaw),
        move([x, y, gz], True, 0.9, grasp_yaw),
        move([x, y, cl], True, 2.0, grasp_yaw),
        move([x, y, cl], True, 0.9, 0.0),
        move([tx, ty, cl], True, 1.5, 0.0),
        move([tx, ty, rz], True, 1.1, 0.0),
        move([tx, ty, rz], False, 1.2, 0.0),
        move([tx, ty, min(0.30, cl + 0.03)], False, 0.9, 0.0),
    ]


def _record_recovery_from_prefix(
    scene: Scene,
    task: dict[str, Any],
    prefix_actions: list[dict[str, Any]],
    clearance: float,
    grasp_z_offset: float,
    release_z: float,
    speed_scale: float,
) -> dict[str, Any]:
    """DAgger-style corrective teacher: roll out student prefix, then recover to task completion."""
    sim = make_world(scene)
    frames = [sim.snapshot()]
    actions: list[dict[str, Any]] = []
    for act in prefix_actions:
        item = {"x": float(act["x"]), "y": float(act["y"]), "z": float(act["z"]), "closed": bool(act["closed"])}
        actions.append(item)
        frames.append(sim.step(item))

    # From the perturbed state reached by the student, synthesize a corrective recovery trajectory.
    cur = frames[-1]
    cx, cy, cz = cur["cube"]
    gz = float(np.clip(max(0.025, cz) + grasp_z_offset, 0.025, 0.08))
    rz = float(np.clip(release_z, 0.045, 0.12))
    cl = float(np.clip(clearance, max(0.10, gz + 0.08), 0.35))

    def dur(base: float) -> float:
        return round(float(np.clip(base / speed_scale, 0.25, 3.0)), 3)

    if cur.get("attached"):
        waypoints = [
            {"x": cur["ee"][0], "y": cur["ee"][1], "z": max(cur["ee"][2], cl), "closed": True, "seconds": dur(0.6)},
            {"x": scene.tray_x, "y": scene.tray_y, "z": cl, "closed": True, "seconds": dur(1.3)},
            {"x": scene.tray_x, "y": scene.tray_y, "z": rz, "closed": True, "seconds": dur(0.7)},
            {"x": scene.tray_x, "y": scene.tray_y, "z": rz, "closed": False, "seconds": dur(0.45)},
            {"x": scene.tray_x, "y": scene.tray_y, "z": min(0.32, cl + 0.05), "closed": False, "seconds": dur(0.6)},
        ]
    else:
        waypoints = [
            {"x": cur["ee"][0], "y": cur["ee"][1], "z": max(cur["ee"][2], cl), "closed": False, "seconds": dur(0.5)},
            {"x": float(np.clip(cx, -0.45, 0.45)), "y": float(np.clip(cy, -0.30, 0.30)), "z": cl, "closed": False, "seconds": dur(0.8)},
            {"x": float(np.clip(cx, -0.45, 0.45)), "y": float(np.clip(cy, -0.30, 0.30)), "z": gz, "closed": False, "seconds": dur(0.75)},
            {"x": float(np.clip(cx, -0.45, 0.45)), "y": float(np.clip(cy, -0.30, 0.30)), "z": gz, "closed": True, "seconds": dur(0.45)},
            {"x": float(np.clip(cx, -0.45, 0.45)), "y": float(np.clip(cy, -0.30, 0.30)), "z": cl, "closed": True, "seconds": dur(0.8)},
            {"x": scene.tray_x, "y": scene.tray_y, "z": cl, "closed": True, "seconds": dur(1.3)},
            {"x": scene.tray_x, "y": scene.tray_y, "z": rz, "closed": True, "seconds": dur(0.7)},
            {"x": scene.tray_x, "y": scene.tray_y, "z": rz, "closed": False, "seconds": dur(0.45)},
            {"x": scene.tray_x, "y": scene.tray_y, "z": min(0.32, cl + 0.05), "closed": False, "seconds": dur(0.6)},
        ]

    # Only retain the corrective suffix (from the student-visited state onward) for clean supervision.
    suffix_frames = [frames[-1]]
    suffix_actions: list[dict[str, Any]] = []
    prev = {"x": cur["ee"][0], "y": cur["ee"][1], "z": cur["ee"][2], "closed": bool(cur["closed"])}
    for wp in waypoints:
        steps = max(1, round(wp["seconds"] * sim.frequency))
        for i in range(steps):
            frac = (i + 1) / steps
            act = {
                "x": round(prev["x"] + (wp["x"] - prev["x"]) * frac, 7),
                "y": round(prev["y"] + (wp["y"] - prev["y"]) * frac, 7),
                "z": round(prev["z"] + (wp["z"] - prev["z"]) * frac, 7),
                "closed": wp["closed"],
            }
            suffix_actions.append(act)
            suffix_frames.append(sim.step(act))
        prev = wp
    for _ in range(15):
        suffix_actions.append(suffix_actions[-1])
        suffix_frames.append(sim.step(suffix_actions[-1]))

    return {
        "scene": scene.model_dump(),
        "task": task,
        "xml": sim.source,
        "frames": suffix_frames,
        "actions": suffix_actions,
        "frequency": sim.frequency,
    }


def evaluate_policy_episode(
    policy: StudentPolicy | None,
    replay_demo: dict[str, Any] | None,
    scene: Scene,
    task: dict[str, Any],
    horizon_steps: int,
    perturbation: WorldPerturbation | None = None,
) -> dict[str, Any]:
    """Run one closed-loop episode in MuJoCo and return numerical evaluation & diagnostics."""
    sim = make_world(scene, perturbation=perturbation)
    frames = [sim.snapshot()]
    actions: list[dict[str, Any]] = []
    goal = goal_for_task(scene.model_dump(), task)
    obj_id = policy.object_id if policy is not None else target_object_id(task, scene.model_dump())

    def _obj_pos_att(f: dict[str, Any]) -> tuple[list[float], bool]:
        objs = f.get("objects") or {}
        if obj_id in objs:
            return objs[obj_id]["position"], bool(objs[obj_id].get("attached", False))
        return f["cube"], bool(f.get("attached", False))

    if policy is not None:
        exec_k = max(1, min(policy.config.execute_steps, policy.config.chunk_size))
        chunk: list[dict[str, Any]] = []
        prev_obs: dict[str, Any] | None = None
        closed_dur = 0.0
        attached_dur = 0.0
        prev_closed = bool(frames[0].get("closed", False))
        _, prev_attached = _obj_pos_att(frames[0])
        dt_step = 1.0 / max(1.0, float(sim.frequency))
        for step_idx in range(horizon_steps):
            cur_f = frames[-1]
            cur_closed = bool(cur_f.get("closed", False))
            _, cur_attached = _obj_pos_att(cur_f)
            if step_idx > 0:
                closed_dur = closed_dur + dt_step if cur_closed == prev_closed else 0.0
                attached_dur = attached_dur + dt_step if cur_attached == prev_attached else 0.0
                prev_closed, prev_attached = cur_closed, cur_attached
            if not chunk:
                obs = sim.observe(cur_f) if hasattr(sim, "observe") else cur_f
                chunk = policy.predict_chunk(
                    obs, prev_obs, goal,
                    closed_duration_s=closed_dur,
                    attached_duration_s=attached_dur,
                )[:exec_k]
                prev_obs = obs
            raw = chunk.pop(0)
            cur_ee = frames[-1]["ee"]
            act: dict[str, Any] = {
                "x": round(float(np.clip(np.clip(raw["x"], -0.5, 0.5), cur_ee[0] - 0.12, cur_ee[0] + 0.12)), 7),
                "y": round(float(np.clip(np.clip(raw["y"], -0.35, 0.35), cur_ee[1] - 0.12, cur_ee[1] + 0.12)), 7),
                "z": round(float(np.clip(np.clip(raw["z"], 0.025, 0.45), cur_ee[2] - 0.12, cur_ee[2] + 0.12)), 7),
                "closed": bool(raw["closed"]),
            }
            if policy.control_yaw:
                act["euler_xyz"] = raw.get("euler_xyz") or [round(math.pi, 6), 0.0, 0.0]
                act["gripper"] = float(np.clip(raw.get("gripper", float(act["closed"])), 0.0, 1.0))
            actions.append(act)
            frames.append(sim.step(act))
    else:
        assert replay_demo is not None
        model = ReplayModel([replay_demo], frames[0])
        for _ in range(min(horizon_steps, len(model.actions))):
            act = model.act(frames[-1])
            actions.append(act)
            frames.append(sim.step(act))

    artifact = {
        "scene": scene.model_dump(),
        "task": task,
        "xml": sim.source,
        "frames": frames,
        "actions": actions,
        "frequency": sim.frequency,
    }
    judge = JudgeSpec(name="Numerical checks", rubric=DEFAULT_RUBRIC).model_dump()
    verdict = evaluate(artifact, judge)
    attached_frames = sum(1 for f in frames if _obj_pos_att(f)[1])
    start_pos, _ = _obj_pos_att(frames[0])
    final_pos, _ = _obj_pos_att(frames[-1])
    tray_dist_cm = float(np.linalg.norm(np.array(final_pos[:2]) - np.array(goal[:2])) * 100.0)
    failed_checks = [o["id"] for o in verdict["outcomes"] if o["status"] != "pass"]
    return {
        "seed": scene.seed,
        "status": verdict["status"],
        "passed": verdict["status"] == "pass",
        "failed_checks": failed_checks,
        "attached_frames": attached_frames,
        "start_cube": start_pos,
        "final_cube": final_pos,
        "tray_dist_cm": round(tray_dist_cm, 2),
        "actions": actions,
    }


def evaluate_split(
    policy: StudentPolicy | None,
    replay_demo: dict[str, Any] | None,
    base_scene: Scene,
    task_id: str | None,
    seeds: list[int],
    horizon_steps: int,
) -> dict[str, Any]:
    results = []
    for seed in seeds:
        scene = base_scene.model_copy(update={"seed": seed})
        task = resolve_task(scene, task_id)
        results.append(evaluate_policy_episode(policy, replay_demo, scene, task, horizon_steps))
    passes = sum(1 for r in results if r["passed"])
    failures = [
        {
            "seed": r["seed"],
            "failed_checks": r["failed_checks"],
            "attached_frames": r["attached_frames"],
            "start_cube": [round(v, 3) for v in r["start_cube"]],
            "final_cube": [round(v, 3) for v in r["final_cube"]],
            "tray_dist_cm": r["tray_dist_cm"],
        }
        for r in results
        if not r["passed"]
    ]
    return {
        "episodes": len(results),
        "passes": passes,
        "pass_rate": round(passes / max(1, len(results)), 4),
        "mean_tray_dist_cm": round(float(np.mean([r["tray_dist_cm"] for r in results])), 2) if results else 0.0,
        "failures": failures,
    }


def evaluate_general_stress(
    policy: StudentPolicy | None,
    replay_demo: dict[str, Any] | None,
    base_scene: Scene,
    task_id: str | None,
    start_seed: int,
    horizon_steps: int,
) -> dict[str, Any]:
    cases_out = []
    if task_id == "pen-into-open-pouch" and base_scene.embodiment == "franka-panda-v1":
        # Zero out pen random jitter on predeclared pen-v1 stress cases so each case isolates its fixture change.
        clean_base = base_scene.model_copy(update={
            "variation": 0.0,
            "objects": [o.model_copy(update={"variation": 0.0}) for o in base_scene.objects],
        })
        base_task = resolve_task(clean_base, task_id)
        for idx, case in enumerate(PEN_CASES):
            seed = start_seed + idx
            adj_scene, adj_task = pen_case_scene(clean_base, base_task, case, seed)
            res = evaluate_policy_episode(policy, replay_demo, adj_scene, adj_task, horizon_steps)
            cases_out.append({
                "id": case["id"],
                "label": case["label"],
                "passed": res["passed"],
                "failed_checks": res["failed_checks"],
                "tray_dist_cm": res["tray_dist_cm"],
            })
    else:
        for idx, case in enumerate(GENERAL_CASES):
            seed = start_seed + idx
            task = resolve_task(base_scene, task_id)
            adj_scene, adj_task, pert = general_case_world(base_scene, task, case, seed)
            adj_scene = adj_scene.model_copy(update={"variation": 0.0})
            res = evaluate_policy_episode(policy, replay_demo, adj_scene, adj_task, horizon_steps, perturbation=pert)
            cases_out.append({
                "id": case["id"],
                "label": case["label"],
                "passed": res["passed"],
                "failed_checks": res["failed_checks"],
                "tray_dist_cm": res["tray_dist_cm"],
            })
    passes = sum(1 for c in cases_out if c["passed"])
    return {
        "episodes": len(cases_out),
        "passes": passes,
        "pass_rate": round(passes / max(1, len(cases_out)), 4),
        "cases": cases_out,
    }


def synthesize_curriculum(
    base_scene: Scene,
    task_id: str | None,
    plan: TeacherPlan,
    seed_offset: int,
    dev_failures: list[dict[str, Any]],
    prev_policy: StudentPolicy | None,
    horizon_steps: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute Opus 5.5's synthesis plan in MuJoCo and retain ONLY judge-verified passes."""
    rng = np.random.default_rng(seed_offset + 9187)
    judge = JudgeSpec(name="Synthesis verification", rubric=DEFAULT_RUBRIC).model_dump()
    verified: list[dict[str, Any]] = []
    attempted = 0
    rejected = 0
    dagger_verified = 0

    n = plan.num_synthetic_episodes
    is_franka_pen = task_id == "pen-into-open-pouch" and base_scene.embodiment == "franka-panda-v1"

    if is_franka_pen:
        pen_obj = next(o for o in base_scene.objects if o.id == "pen")
        var = max(float(pen_obj.variation or 0.0), 0.02)
        clean_base = base_scene.model_copy(update={
            "variation": 0.0,
            "objects": [o.model_copy(update={"variation": 0.0}) for o in base_scene.objects],
        })
        base_task = resolve_task(clean_base, task_id)
        grid_side = max(2, int(round(n ** 0.5)))
        for i in range(n):
            attempted += 1
            seed = seed_offset + i
            clearance = float(rng.uniform(max(0.21, plan.clearance_range[0]), max(0.22, plan.clearance_range[1])))
            if plan.sampling_strategy == "stratified_grid":
                gx = (i % grid_side) / max(1, grid_side - 1) * 2.0 - 1.0
                gy = ((i // grid_side) % grid_side) / max(1, grid_side - 1) * 2.0 - 1.0
                pen_dx = gx * var + float(rng.uniform(-0.004, 0.004))
                pen_dy = gy * var + float(rng.uniform(-0.004, 0.004))
            elif plan.sampling_strategy == "failure_targeted" and dev_failures:
                tf = dev_failures[i % len(dev_failures)]
                pen_dx = (tf["start_cube"][0] - pen_obj.position[0]) + float(rng.uniform(-0.006, 0.006))
                pen_dy = (tf["start_cube"][1] - pen_obj.position[1]) + float(rng.uniform(-0.006, 0.006))
            else:
                pen_dx = float(rng.uniform(-var, var))
                pen_dy = float(rng.uniform(-var, var))
            pen_dx = float(np.clip(pen_dx, -0.025, 0.025))
            pen_dy = float(np.clip(pen_dy, -0.020, 0.020))
            yaw_rad = float(rng.uniform(-plan.randomize_yaw_deg, plan.randomize_yaw_deg) * math.pi / 180.0) if plan.randomize_yaw_deg > 0 else 0.0
            pouch_dx = float(rng.uniform(0.0, plan.randomize_pouch_dx_m)) if plan.randomize_pouch_dx_m > 0 else 0.0
            radius = max(0.0055, 0.008 - float(rng.uniform(0.0, plan.randomize_pen_radius_mm / 1000.0))) if plan.randomize_pen_radius_mm > 0 else 0.008

            # Build aligned pen+supports+pouch fixture using the exact stress case transform.
            case_dict: dict[str, Any] = {"pen_dx": pen_dx}
            if abs(yaw_rad) > 1e-4:
                case_dict["yaw"] = yaw_rad
            if abs(radius - 0.008) > 1e-5:
                case_dict["radius"] = radius
            if pouch_dx > 1e-4:
                case_dict["pouch_dx"] = pouch_dx
            syn_scene, syn_task = pen_case_scene(clean_base, base_task, case_dict, seed)
            # Also apply small Y shift to pen & pen_rest_* together so supports stay underneath the pen.
            if abs(pen_dy) > 1e-5:
                sval = syn_scene.model_dump()
                for o in sval["objects"]:
                    if o["id"] == "pen":
                        o["position"][1] += pen_dy
                for p in sval["props"]:
                    if p["name"].startswith("pen_rest_"):
                        p["position"][1] += pen_dy
                syn_scene = Scene.model_validate(sval)

            wps = _franka_pen_waypoints(
                syn_scene, syn_task, clearance, plan.grasp_z_offset_m, plan.release_z_m, plan.approach_speed_scale, pen_yaw=yaw_rad
            )
            artifact = record(syn_scene, wps)
            artifact["task"] = syn_task
            if evaluate(artifact, judge)["status"] == "pass":
                verified.append(artifact)
            else:
                rejected += 1
        return verified, {
            "attempted": attempted,
            "verified": len(verified),
            "rejected": rejected,
            "dagger_verified": dagger_verified,
        }

    var = max(base_scene.variation, 0.04)
    grid_side = max(2, int(round(n ** 0.5)))

    for i in range(n):
        attempted += 1
        seed = seed_offset + i
        friction = round(float(rng.uniform(plan.friction_range[0], plan.friction_range[1])), 3)
        clearance = float(rng.uniform(plan.clearance_range[0], plan.clearance_range[1]))

        # Choose starting cube offset according to Opus 5.5's sampling strategy (disjoint from dev/holdout seeds).
        if plan.sampling_strategy == "stratified_grid":
            gx = (i % grid_side) / max(1, grid_side - 1) * 2.0 - 1.0
            gy = ((i // grid_side) % grid_side) / max(1, grid_side - 1) * 2.0 - 1.0
            dx = gx * var + float(rng.uniform(-0.012, 0.012))
            dy = gy * var + float(rng.uniform(-0.012, 0.012))
        elif plan.sampling_strategy == "boundary_focused":
            angle = float(rng.uniform(0, 2 * np.pi))
            radius = float(rng.uniform(0.65, 1.05)) * var
            dx, dy = radius * float(np.cos(angle)), radius * float(np.sin(angle))
        elif plan.sampling_strategy == "failure_targeted" and dev_failures:
            target_fail = dev_failures[i % len(dev_failures)]
            # Sample *around* the failed region using new training seeds (never duplicating dev seeds).
            fx, fy = target_fail["start_cube"][0], target_fail["start_cube"][1]
            dx = (fx - base_scene.cube_x) + float(rng.uniform(-0.025, 0.025))
            dy = (fy - base_scene.cube_y) + float(rng.uniform(-0.025, 0.025))
        else:
            dx = float(rng.uniform(-var, var))
            dy = float(rng.uniform(-var, var))

        cx = round(float(np.clip(base_scene.cube_x + dx, -0.4, 0.0)), 5)
        cy = round(float(np.clip(base_scene.cube_y + dy, -0.25, 0.25)), 5)
        # Small training jitter around nominal scene (variation=0 since we sample explicit training coordinates).
        syn_scene = base_scene.model_copy(update={
            "seed": seed,
            "variation": 0.0,
            "cube_x": cx,
            "cube_y": cy,
            "friction": friction,
        })
        task = resolve_task(syn_scene, task_id)
        wps = _parameterized_waypoints(syn_scene, clearance, plan.grasp_z_offset_m, plan.release_z_m, plan.approach_speed_scale)
        artifact = record(syn_scene, wps)
        artifact["task"] = task
        if evaluate(artifact, judge)["status"] == "pass":
            verified.append(artifact)
        else:
            rejected += 1

    # Optional DAgger-style corrective teacher rollouts on fresh training seeds.
    if prev_policy is not None and plan.dagger_rollouts > 0:
        for j in range(plan.dagger_rollouts):
            attempted += 1
            seed = seed_offset + 500 + j
            dx = float(rng.uniform(-var, var))
            dy = float(rng.uniform(-var, var))
            syn_scene = base_scene.model_copy(update={
                "seed": seed,
                "variation": 0.0,
                "cube_x": round(float(np.clip(base_scene.cube_x + dx, -0.4, 0.0)), 5),
                "cube_y": round(float(np.clip(base_scene.cube_y + dy, -0.25, 0.25)), 5),
                "friction": round(float(rng.uniform(plan.friction_range[0], plan.friction_range[1])), 3),
            })
            task = resolve_task(syn_scene, task_id)
            probe = evaluate_policy_episode(prev_policy, None, syn_scene, task, min(horizon_steps, 140))
            if probe["passed"]:
                continue
            # Take a short prefix of the student's drifting rollout (20-50 steps), then run corrective recovery.
            prefix_len = int(rng.integers(15, min(55, max(16, len(probe["actions"])))))
            clearance = float(rng.uniform(plan.clearance_range[0], plan.clearance_range[1]))
            rec_artifact = _record_recovery_from_prefix(
                syn_scene, task, probe["actions"][:prefix_len],
                clearance, plan.grasp_z_offset_m, plan.release_z_m, plan.approach_speed_scale,
            )
            if evaluate(rec_artifact, judge)["status"] == "pass":
                verified.append(rec_artifact)
                dagger_verified += 1
            else:
                rejected += 1

    return verified, {
        "attempted": attempted,
        "verified": len(verified),
        "rejected": rejected,
        "dagger_verified": dagger_verified,
    }


def _persist_policy(
    policy: StudentPolicy,
    *,
    name: str,
    run_id: str,
    iteration: int,
    episodes: list[dict[str, Any]],
    metrics: dict[str, Any],
    dev_seeds: list[int],
    holdout_seeds: list[int],
    dev_eval: dict[str, Any],
    holdout_eval: dict[str, Any],
    stress_eval: dict[str, Any],
    teacher_model: str,
    teacher_effort: str,
    hypothesis: str,
) -> dict[str, Any]:
    policy_id = uuid.uuid4().hex
    folder = policies_root() / policy_id
    records = [
        {"id": f"syn-{i:04d}", "source": f"teacher:{teacher_model}", "artifact": ep}
        for i, ep in enumerate(episodes)
    ]
    zip_bytes = build_dataset_zip(f"{name}-iter-{iteration}", records, include_images=False)
    dataset_sha256 = hashlib.sha256(zip_bytes).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dataset.zip").write_bytes(zip_bytes)

    metadata = {
        "policy_id": policy_id,
        "run_id": run_id,
        "iteration": iteration,
        "name": name,
        "kind": "fixture",
        "servable": True,
        "paradigm": "fine-tuned",
        "fixed_weights": False,
        "teacher_model": teacher_model,
        "teacher_effort": teacher_effort,
        "hypothesis": hypothesis,
        "training_episodes": len(episodes),
        "dataset_sha256": dataset_sha256,
        "metrics": metrics,
        "dev_eval": {k: v for k, v in dev_eval.items() if k != "failures"},
        "holdout_eval": {k: v for k, v in holdout_eval.items() if k != "failures"},
        "stress_eval": stress_eval,
        "checkpoint_dir": str(folder),
    }
    save_checkpoint(folder, policy, metadata)
    # Only the evaluation record receives the split. The learner and checkpoint
    # files receive no evaluation seeds.
    return db.save("student_policy", {
        **metadata, "policy_sha256": policy.weight_sha256(),
        "evaluation_split": {"dev_seeds": dev_seeds, "holdout_seeds": holdout_seeds},
    })


def checkpoint_folder(record: dict[str, Any]) -> Path:
    """Folder that holds a policy's checkpoint.

    Fixture records store a host path. Code-scene records store only the folder
    name, which is resolved under the data folder's `policies/`.
    """
    stored = Path(str(record.get("checkpoint_dir") or record.get("policy_id") or record["id"]))
    return stored if stored.is_absolute() else policies_root() / stored.name


def _without_host_path(record: dict[str, Any]) -> dict[str, Any]:
    """A policy or active-policy record as the API returns it: without the checkpoint's host path."""
    return {key: value for key, value in record.items() if key != "checkpoint_dir"}


def _fixture_summary(teacher_iterations: int, teacher_model: str, iter0_rate: float, best_rate: float, replay_rate: float) -> str:
    """The closing message of a fixture run, worded from the measured held-out pass rates."""
    start, best, replay = (round(rate * 100) for rate in (iter0_rate, best_rate, replay_rate))
    if best_rate > iter0_rate:
        change = f"Frozen holdout pass rate went from {start}% (iter 0) to {best}% (best checkpoint)"
    elif best_rate == iter0_rate:
        change = f"No gain on the frozen holdout: {start}% at iter 0 and {best}% for the best checkpoint"
    else:
        change = f"Frozen holdout pass rate is lower for the best checkpoint: {start}% at iter 0 and {best}% for the checkpoint selected on the dev split"
    relation = "above" if best_rate > replay_rate else "the same as" if best_rate == replay_rate else "below"
    return (
        f"Completed {teacher_iterations} {'Opus 5.5 ' if teacher_model == CLAUDE_MODEL else ''}teacher iteration(s). "
        f"{change}, {relation} the {replay}% Replay baseline."
    )


def activate_policy(policy_id: str) -> dict[str, Any]:
    record = db.get("student_policy", policy_id)
    if record.get("servable") is False:
        raise ValueError(
            "This policy was trained on an authored code scene. It reads privileged simulator state and cannot be served over robot-harness-v2."
        )
    folder = checkpoint_folder(record)
    if not (folder / "manifest.json").is_file():
        raise ValueError("Policy checkpoint files are missing on disk")
    payload = {
        "policy_id": record["id"],
        "name": record["name"],
        "checkpoint_dir": str(folder),
        "policy_sha256": record["policy_sha256"],
        "activated_at": db.now(),
    }
    # Write-then-rename, so a reader never sees a half-written file.
    target = active_policy_file()
    temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    from studio.adapters import policy_v2
    policy_v2.clear_status_cache()
    return payload


def _default_fixture_planner(brief: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The `planner: "default"` plan for fixture runs: `TeacherPlan` defaults, no LLM call."""
    return (
        {"hypothesis": "Default plan (no LLM): a stratified grid of verified demonstrations across the start range, with the default student settings."},
        {"model": DEFAULT_PLAN_MODEL, "effort": "none"},
    )


def _record_run_end(run_id: str, **changes: Any) -> dict[str, Any]:
    try:
        return db.update("teacher_student_run", run_id, **changes, finished_at=db.now())
    except Exception:
        logger.exception("Could not record the end of teacher-student run %s", run_id)
        return {"id": run_id, **changes}


def run_teacher_student_loop(
    run_id: str,
    event: threading.Event,
    *,
    planner_fn=None,
    rollout_fn=None,
    seed_salt: int | None = None,
) -> dict[str, Any]:
    """Execute one Teacher -> Student run, dispatching on the record's `kind`.

    `code_scene` runs go to `studio.code_teacher`; a record without `kind` is a
    fixture run. `rollout_fn` and `seed_salt` apply to code-scene runs only.
    """
    try:
        try:
            kind = db.get("teacher_student_run", run_id).get("kind") or "fixture"
        except Exception as exc:
            logger.exception("Teacher-student run %s could not be loaded", run_id)
            message = str(exc) if isinstance(exc, (KeyError, ValueError)) else f"{type(exc).__name__}: Teacher-student run failed."
            return _record_run_end(run_id, status="failed", error=message, error_type=type(exc).__name__, message=message)
        if kind == "code_scene":
            from studio import code_teacher
            result = code_teacher.run_code_scene_loop(run_id, event, planner_fn=planner_fn, rollout_fn=rollout_fn, seed_salt=seed_salt)
        else:
            result = _run_fixture_loop(run_id, event, planner_fn=planner_fn)
        if run_id in _interrupted and result.get("status") == "cancelled":
            # The server's shutdown set the event, not the user: say so, as a restart would.
            result = _record_run_end(run_id, status="interrupted", error=INTERRUPTED_MESSAGE, message=INTERRUPTED_MESSAGE)
        return result
    finally:
        _forget_run(run_id)


def _run_fixture_loop(
    run_id: str,
    event: threading.Event,
    *,
    planner_fn=None,
) -> dict[str, Any]:
    """Execute the full Agent-as-Teacher -> Policy-as-Student loop on a built-in fixture task."""
    progress: dict[str, Any] = {}
    try:
        _check_cancel(event)
        run = db.get("teacher_student_run", run_id)
        scene = Scene(**run["scene"])
        task_id = run.get("task_id")
        horizon = int(run["eval_horizon_steps"])
        dev_seeds: list[int] = run["dev_seeds"]
        holdout_seeds: list[int] = run["holdout_seeds"]
        stress_start_seed: int = run["stress_start_seed"]
        if planner_fn is None and run.get("planner") == "default":
            planner_fn = _default_fixture_planner
        uses_claude = planner_fn is None
        default_plan = run.get("planner") == "default"
        teacher_model = DEFAULT_PLAN_MODEL if default_plan else CLAUDE_MODEL
        teacher_effort = "none" if default_plan else CLAUDE_EFFORT

        db.update("teacher_student_run", run_id, status="running", message="Evaluating Stage 0 baselines (1-demo Replay & 1-demo Student)...")

        # Stage 0: Single nominal seed demonstration + Baseline evaluations.
        seed0_scene = scene.model_copy(update={
            "variation": 0.0,
            "objects": [o.model_copy(update={"variation": 0.0}) for o in scene.objects],
        })
        seed0_task = resolve_task(seed0_scene, task_id)
        if task_id == "pen-into-open-pouch" and scene.embodiment == "franka-panda-v1":
            base_wps = pen_pouch_waypoints(seed0_scene)
        else:
            base_wps = default_waypoints(seed0_scene)
        base_artifact = record(seed0_scene, base_wps)
        base_artifact["task"] = seed0_task
        replay_demo = {"id": "baseline-seed-demo", "artifact": base_artifact}

        _check_cancel(event)
        replay_dev = evaluate_split(None, replay_demo, scene, task_id, dev_seeds, horizon)
        _check_cancel(event)
        replay_holdout = evaluate_split(None, replay_demo, scene, task_id, holdout_seeds, horizon)
        _check_cancel(event)
        replay_stress = evaluate_general_stress(None, replay_demo, scene, task_id, stress_start_seed, horizon)
        _check_cancel(event)

        # Iteration 0 Student: trained ONLY on the single nominal demonstration.
        iter0_cfg = PolicyTrainConfig(epochs=60, hidden_dim=96, num_blocks=1, chunk_size=4, execute_steps=4, obs_noise_std=0.0)
        iter0_policy, iter0_metrics = train_student_policy([base_artifact], iter0_cfg)
        _check_cancel(event)
        iter0_dev = evaluate_split(iter0_policy, None, scene, task_id, dev_seeds, horizon)
        _check_cancel(event)
        iter0_holdout = evaluate_split(iter0_policy, None, scene, task_id, holdout_seeds, horizon)
        _check_cancel(event)
        iter0_stress = evaluate_general_stress(iter0_policy, None, scene, task_id, stress_start_seed, horizon)
        _check_cancel(event)

        iter0_record = _persist_policy(
            iter0_policy,
            name=f"{run['name']} · iter 0 (1-demo baseline)",
            run_id=run_id,
            iteration=0,
            episodes=[base_artifact],
            metrics=iter0_metrics,
            dev_seeds=dev_seeds,
            holdout_seeds=holdout_seeds,
            dev_eval=iter0_dev,
            holdout_eval=iter0_holdout,
            stress_eval=iter0_stress,
            teacher_model="baseline-single-demo",
            teacher_effort="none",
            hypothesis="Baseline student trained on a single nominal demonstration before Agent-as-Teacher synthesis.",
        )

        iterations: list[dict[str, Any]] = [{
            "iteration": 0,
            "teacher_model": "baseline-single-demo",
            "hypothesis": "Baseline student trained on 1 nominal demonstration (no Agent-as-Teacher loop).",
            "dataset_episodes": 1,
            "synthesis": {"attempted": 1, "verified": 1, "rejected": 0, "dagger_verified": 0},
            "train_config": iter0_cfg.model_dump(),
            "metrics": iter0_metrics,
            "dev": iter0_dev,
            "holdout": {k: v for k, v in iter0_holdout.items() if k != "failures"},
            "stress": iter0_stress,
            "policy_id": iter0_record["id"],
        }]
        baselines = {
            "replay": {
                "dev": {k: v for k, v in replay_dev.items() if k != "failures"},
                "holdout": {k: v for k, v in replay_holdout.items() if k != "failures"},
                "stress": replay_stress,
            },
            "student_iter0": {
                "policy_id": iter0_record["id"],
                "dev": {k: v for k, v in iter0_dev.items() if k != "failures"},
                "holdout": {k: v for k, v in iter0_holdout.items() if k != "failures"},
                "stress": iter0_stress,
            },
        }
        best_policy_id = iter0_record["id"]
        progress.update(iterations=iterations, best_policy_id=best_policy_id)
        best_dev_score = iter0_dev["pass_rate"]
        best_stress_score = iter0_stress["pass_rate"]
        best_holdout_rate = iter0_holdout["pass_rate"]
        current_policy = iter0_policy
        accumulated_episodes: list[dict[str, Any]] = [base_artifact]
        dev_history_for_teacher = [{
            "iteration": 0,
            "dataset_episodes": 1,
            "train_config": iter0_cfg.model_dump(),
            "val_pos_rmse_cm": iter0_metrics["val_pos_rmse_cm"],
            "val_gripper_accuracy": iter0_metrics["val_gripper_accuracy"],
            "dev_pass_rate": iter0_dev["pass_rate"],
            "dev_mean_tray_dist_cm": iter0_dev["mean_tray_dist_cm"],
            "dev_failures": iter0_dev["failures"][:6],
        }]

        db.update(
            "teacher_student_run",
            run_id,
            baselines=baselines,
            iterations=iterations,
            best_policy_id=best_policy_id,
            message=f"Baselines complete: Replay holdout {round(replay_holdout['pass_rate']*100)}%, Iter-0 Student holdout {round(iter0_holdout['pass_rate']*100)}%. Starting {'Claude Opus 5.5' if uses_claude else 'the'} teacher loop...",
        )
        _check_cancel(event)

        # Stage 1..K: Claude Opus 5.5 (high effort) iterative Agent-as-Teacher -> Student training loop.
        with tempfile.TemporaryDirectory(prefix="studio-claude-teacher-") as tmpdir:
            session_ctx = None
            if planner_fn is None:
                session_ctx = ClaudeCodeSession(
                    Path(tmpdir),
                    TEACHER_SYSTEM_PROMPT,
                    TeacherPlan.model_json_schema(),
                    model=CLAUDE_MODEL,
                    effort=CLAUDE_EFFORT,
                )
                session_ctx.__enter__()
            try:
                for it in range(1, int(run["max_iterations"]) + 1):
                    _check_cancel(event)
                    db.update(
                        "teacher_student_run",
                        run_id,
                        message=(
                            f"Iteration {it}: Consulting Claude Opus 5.5 (high effort) to design synthesis curriculum & training config..."
                            if uses_claude else f"Iteration {it}: Taking the teacher plan for the synthesis curriculum & training config..."
                        ),
                    )
                    pen_obj = next((o for o in scene.objects if o.id == "pen"), None)
                    scene_brief: dict[str, Any] = {
                        "embodiment": scene.embodiment,
                        "task_id": task_id or "block-to-tray",
                        "variation_m": scene.variation,
                        "friction": scene.friction,
                    }
                    if pen_obj is not None:
                        scene_brief.update(
                            pen_nominal=pen_obj.position,
                            pen_variation_m=pen_obj.variation,
                            goal_center=goal_for_task(scene.model_dump(), seed0_task),
                            note="Articulated Franka Panda two-finger contact physics (no weld). Consider randomize_yaw_deg, randomize_pouch_dx_m, randomize_pen_radius_mm, and clearance_range >= 0.22 m for obstacle/rim clearance.",
                        )
                    else:
                        scene_brief.update(
                            cube_nominal=[scene.cube_x, scene.cube_y],
                            tray=[scene.tray_x, scene.tray_y],
                        )
                    brief = {
                        "iteration": it,
                        "max_iterations": run["max_iterations"],
                        "target_dev_pass_rate": run["target_dev_pass_rate"],
                        "scene": scene_brief,
                        "task": resolve_task(scene, task_id)["description"],
                        "replay_dev_pass_rate": replay_dev["pass_rate"],
                        "history": dev_history_for_teacher,
                    }
                    if planner_fn is not None:
                        raw_plan, usage = planner_fn(brief)
                        plan = TeacherPlan.model_validate(raw_plan)
                    else:
                        plan = None
                        last_val_err = None
                        for _retry in range(2):
                            prompt_payload = brief if last_val_err is None else {**brief, "previous_validation_error": last_val_err}
                            raw_plan, usage = session_ctx.run(json.dumps(prompt_payload, ensure_ascii=False), event=event)
                            try:
                                plan = TeacherPlan.model_validate(raw_plan)
                                break
                            except Exception as exc:
                                last_val_err = str(exc)
                        if plan is None:
                            raise ValueError(f"TeacherPlan validation failed after retry: {last_val_err}")
                    # A cancel requested while the planner was working stops here, before any synthesis.
                    _check_cancel(event)

                    db.update(
                        "teacher_student_run",
                        run_id,
                        message=f"Iteration {it}: Synthesizing & verifying {plan.num_synthetic_episodes} demos (+{plan.dagger_rollouts} DAgger probes)...",
                    )
                    last_dev_failures = dev_history_for_teacher[-1]["dev_failures"]
                    new_verified, syn_stats = synthesize_curriculum(
                        scene,
                        task_id,
                        plan,
                        seed_offset=10000 + it * 1000,
                        dev_failures=last_dev_failures,
                        prev_policy=current_policy,
                        horizon_steps=horizon,
                    )
                    _check_cancel(event)
                    if plan.keep_previous_dataset:
                        train_episodes = [*accumulated_episodes, *new_verified]
                    else:
                        train_episodes = list(new_verified) or list(accumulated_episodes)
                    # Cap dataset size cleanly so training stays fast on CPU while preserving newest verified data.
                    if len(train_episodes) > 160:
                        train_episodes = train_episodes[-160:]
                    accumulated_episodes = train_episodes

                    db.update(
                        "teacher_student_run",
                        run_id,
                        message=f"Iteration {it}: Training Action-Chunking Student Policy on {len(train_episodes)} verified demos...",
                    )
                    student, metrics = train_student_policy(train_episodes, plan.train_config)
                    _check_cancel(event)

                    db.update(
                        "teacher_student_run",
                        run_id,
                        message=f"Iteration {it}: Evaluating student policy on dev split, frozen holdouts, and general-v1 stress suite...",
                    )
                    dev_eval = evaluate_split(student, None, scene, task_id, dev_seeds, horizon)
                    _check_cancel(event)
                    holdout_eval = evaluate_split(student, None, scene, task_id, holdout_seeds, horizon)
                    _check_cancel(event)
                    stress_eval = evaluate_general_stress(student, None, scene, task_id, stress_start_seed, horizon)
                    _check_cancel(event)

                    policy_rec = _persist_policy(
                        student,
                        name=f"{run['name']} · iter {it}",
                        run_id=run_id,
                        iteration=it,
                        episodes=train_episodes,
                        metrics=metrics,
                        dev_seeds=dev_seeds,
                        holdout_seeds=holdout_seeds,
                        dev_eval=dev_eval,
                        holdout_eval=holdout_eval,
                        stress_eval=stress_eval,
                        teacher_model=teacher_model,
                        teacher_effort=teacher_effort,
                        hypothesis=plan.hypothesis,
                    )

                    iterations.append({
                        "iteration": it,
                        "teacher_model": teacher_model,
                        "teacher_effort": teacher_effort,
                        "hypothesis": plan.hypothesis,
                        "dataset_episodes": len(train_episodes),
                        "synthesis": syn_stats,
                        "plan": plan.model_dump(),
                        "teacher_usage": usage,
                        "metrics": metrics,
                        "dev": dev_eval,
                        "holdout": {k: v for k, v in holdout_eval.items() if k != "failures"},
                        "stress": stress_eval,
                        "policy_id": policy_rec["id"],
                    })
                    dev_history_for_teacher.append({
                        "iteration": it,
                        "hypothesis": plan.hypothesis,
                        "dataset_episodes": len(train_episodes),
                        "synthesis": syn_stats,
                        "train_config": plan.train_config.model_dump(),
                        "val_pos_rmse_cm": metrics["val_pos_rmse_cm"],
                        "val_gripper_accuracy": metrics["val_gripper_accuracy"],
                        "dev_pass_rate": dev_eval["pass_rate"],
                        "dev_mean_tray_dist_cm": dev_eval["mean_tray_dist_cm"],
                        "dev_failures": dev_eval["failures"][:6],
                    })
                    current_policy = student

                    # Model selection strictly uses dev split (plus stress tie-breaker), NEVER holdout!
                    if (dev_eval["pass_rate"], -dev_eval["mean_tray_dist_cm"]) >= (best_dev_score, -999.0):
                        if dev_eval["pass_rate"] > best_dev_score or (
                            dev_eval["pass_rate"] == best_dev_score and stress_eval["pass_rate"] >= best_stress_score
                        ):
                            best_dev_score = dev_eval["pass_rate"]
                            best_stress_score = stress_eval["pass_rate"]
                            best_holdout_rate = holdout_eval["pass_rate"]
                            best_policy_id = policy_rec["id"]
                    progress.update(iterations=iterations, best_policy_id=best_policy_id)

                    db.update(
                        "teacher_student_run",
                        run_id,
                        iterations=iterations,
                        best_policy_id=best_policy_id,
                        message=f"Iteration {it} finished: Dev {round(dev_eval['pass_rate']*100)}%, Frozen Holdout {round(holdout_eval['pass_rate']*100)}%, Stress {round(stress_eval['pass_rate']*100)}%.",
                    )
                    if dev_eval["pass_rate"] >= float(run["target_dev_pass_rate"]) and stress_eval["pass_rate"] >= 0.83:
                        break
            finally:
                if session_ctx is not None:
                    session_ctx.__exit__(None, None, None)

        # A cancel that arrives after the last iteration still ends the run as cancelled, without activation.
        _check_cancel(event)
        # Activate the best checkpoint for live robot-harness-v2 serving. Only a completed run activates.
        final_status = "completed"
        summary = _fixture_summary(len(iterations) - 1, teacher_model, iter0_holdout["pass_rate"], best_holdout_rate, replay_holdout["pass_rate"])
        # Another server started on the same data folder may have marked this run (for example as
        # interrupted). The work is finished and recorded, but the serving checkpoint is not switched then.
        if db.get("teacher_student_run", run_id).get("status") == "running":
            activate_policy(best_policy_id)
        else:
            summary += " The best checkpoint was not activated, because the run record was changed by another server process while the run was in progress."
        return db.update(
            "teacher_student_run",
            run_id,
            status=final_status,
            best_policy_id=best_policy_id,
            iterations=iterations,
            message=summary,
            finished_at=db.now(),
        )
    except (_RunCancelled, ClaudeCancelled):
        # Cancelled between phases or during a Claude turn: keep what finished, activate nothing.
        done = max(0, len(progress.get("iterations") or []) - 1)
        return _record_run_end(
            run_id,
            status="cancelled",
            message=f"Cancelled after {done} finished teacher iteration(s). Saved checkpoints were kept; no policy was activated.",
            **progress,
        )
    except Exception as exc:
        logger.exception("Teacher-student run %s failed (%s)", run_id, type(exc).__name__)
        msg = str(exc) if isinstance(exc, (ClaudeTeacherError, ValueError)) else f"{type(exc).__name__}: Teacher-student run failed."
        return _record_run_end(run_id, status="failed", error=msg, error_type=type(exc).__name__, message=msg)


@router.get("/status")
def teacher_student_status():
    active = None
    if active_policy_file().is_file():
        try:
            active = json.loads(active_policy_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            active = None
    return {
        "claude": claude_status(),
        "active_policy": _without_host_path(active) if isinstance(active, dict) else None,
        "policy_count": len(db.all_records("student_policy")),
        "run_count": len(db.all_records("teacher_student_run")),
    }


@router.get("/runs")
def list_runs():
    return db.all_records("teacher_student_run")


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    return db.get("teacher_student_run", run_id)


@router.get("/scenes")
def list_code_scenes():
    """Code-native Scene Builder scenes, with whether each can be a Teacher -> Student source."""
    from studio import code_teacher
    return code_teacher.list_code_scenes()


@router.post("/scenes/{scene_id}/preflight")
async def preflight_code_scene(scene_id: str, http_request: Request, request: PreflightRequest | None = None):
    """Check a code scene at the given ranges. Runs sandboxed episodes, so it can take a while.

    The check stops when the caller closes the request (the UI does on every
    range change), so abandoned checks do not keep the rollout slots busy.
    """
    from studio import code_teacher
    from studio.code_rollout import RolloutCancelled
    randomization = code_teacher.RandomizationSpec.model_validate((request.randomization if request else None) or {})
    event = threading.Event()
    work = asyncio.ensure_future(run_in_threadpool(code_teacher.preflight_scene, scene_id, randomization, event=event))
    # The request body has been read, so the only message still to come is the client's disconnect
    # (`Request.is_disconnected` cannot be used here: it does not see a disconnect behind the origin middleware).
    closed = asyncio.ensure_future(http_request.receive())
    for task in (work, closed):
        task.add_done_callback(lambda finished: finished.cancelled() or finished.exception())  # never left unretrieved
    try:
        await asyncio.wait({work, closed}, return_when=asyncio.FIRST_COMPLETED)
        if not work.done() and not closed.cancelled() and closed.exception() is None and closed.result().get("type") == "http.disconnect":
            event.set()
        return await work
    except RolloutCancelled:
        return JSONResponse({"detail": "The scene check was stopped because the request was closed."}, status_code=499)
    finally:
        event.set()  # also when this handler itself is cancelled
        closed.cancel()


@router.post("/examples/{key}", status_code=201)
def create_example_scene(key: str):
    """Create one of the actuator-only example scenes (`gantry-reach`, `franka-pick-place`)."""
    from studio import code_teacher
    if key not in code_teacher.EXAMPLE_KEYS:
        raise HTTPException(404, f"Unknown example scene. Available: {', '.join(code_teacher.EXAMPLE_KEYS)}.")
    try:
        return code_teacher.create_example_scene(key)
    except ValueError as exc:
        detail = str(exc).strip().splitlines()[0][:400] if str(exc).strip() else "no detail"
        raise HTTPException(409, f"The example scene could not be built on this machine: {detail}") from None


@router.post("/runs", status_code=202)
def create_run(spec: TeacherStudentCreate):
    if spec.planner == "claude" and not claude_status()["configured"]:
        raise HTTPException(409, "Sign in with Claude Code on the backend machine to run Opus 5.5 Agent-as-Teacher, or choose the default plan.")
    active = sum(1 for r in db.all_records("teacher_student_run") if r.get("status") in {"queued", "running"})
    if active >= MAX_ACTIVE_RUNS:
        raise HTTPException(409, f"{MAX_ACTIVE_RUNS} Teacher → Student runs are already queued or running. Wait for one to finish or cancel it.")
    if spec.source_scene_id is not None:
        from studio import code_teacher
        body = code_teacher.new_run_record(
            name=spec.name,
            source_scene_id=spec.source_scene_id,
            randomization=code_teacher.RandomizationSpec.model_validate(spec.randomization or {}),
            planner=spec.planner,
            max_iterations=spec.max_iterations,
            dev_episodes=spec.dev_episodes,
            holdout_episodes=spec.holdout_episodes,
            target_dev_pass_rate=spec.target_dev_pass_rate,
            student_observation=spec.student_observation,
        )
        record = db.save("teacher_student_run", {**body, "owner_token": _PROCESS_TOKEN})
    else:
        if spec.scene.embodiment == "franka-panda-v1":
            from studio.adapters.franka import available as franka_available
            if not franka_available():
                raise HTTPException(409, "Franka Panda assets are not installed. Run `python3 integrations/icrt/prepare_franka.py` first.")
        dev_seeds = list(range(20000, 20000 + spec.dev_episodes))
        holdout_seeds = list(range(30000, 30000 + spec.holdout_episodes))
        default_plan = spec.planner == "default"
        record = db.save("teacher_student_run", {
            **spec.model_dump(exclude={"source_scene_id", "randomization", "student_observation"}),
            "kind": "fixture",
            "status": "queued",
            "owner_token": _PROCESS_TOKEN,
            "teacher_model": DEFAULT_PLAN_MODEL if default_plan else CLAUDE_MODEL,
            "teacher_effort": "none" if default_plan else CLAUDE_EFFORT,
            "dev_seeds": dev_seeds,
            "holdout_seeds": holdout_seeds,
            "stress_start_seed": 31000,
            "baselines": None,
            "iterations": [],
            "best_policy_id": None,
            "result": None,
            "message": "Queued Agent-as-Teacher -> Policy-as-Student run.",
        })
    event = _cancelled[record["id"]] = threading.Event()
    _futures[record["id"]] = _executor.submit(run_teacher_student_loop, record["id"], event)
    return record


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str):
    run = db.get("teacher_student_run", run_id)
    event = _cancelled.get(run_id)
    if event is not None:
        _user_cancelled.add(run_id)
        event.set()
        future = _futures.get(run_id)
        # A run that has not started yet is cancelled now. Behind a long run it would otherwise stay
        # `queued`, and keep counting towards the limit, until the worker reached it.
        if isinstance(future, Future) and future.cancel():
            _forget_run(run_id)
            _record_run_end(run_id, status="cancelled", message="Cancelled before it started. Nothing was run.")
    return {"requested": run.get("status") in {"queued", "running"}}


@router.get("/policies")
def list_policies():
    active_id = None
    if active_policy_file().is_file():
        try:
            active_id = json.loads(active_policy_file().read_text(encoding="utf-8")).get("policy_id")
        except (OSError, ValueError):
            pass
    # Records written before `kind` and `servable` existed are fixture policies.
    return [
        {"kind": "fixture", "servable": True, **_without_host_path(p), "active": p["id"] == active_id}
        for p in db.all_records("student_policy")
    ]


@router.post("/policies/{policy_id}/activate")
def activate_policy_endpoint(policy_id: str):
    record = db.get("student_policy", policy_id)
    if record.get("servable") is False:
        raise HTTPException(422, "This policy was trained on an authored code scene. It reads privileged simulator state and cannot be served over robot-harness-v2.")
    return activate_policy(policy_id)


@router.get("/policies/{policy_id}/dataset")
def download_policy_dataset(policy_id: str):
    rec = db.get("student_policy", policy_id)
    path = checkpoint_folder(rec) / "dataset.zip"
    if not path.is_file():
        raise HTTPException(404, "Dataset archive not found for this policy")
    return FileResponse(path, media_type="application/zip", filename=f"teacher-student-{policy_id[:8]}.zip")
