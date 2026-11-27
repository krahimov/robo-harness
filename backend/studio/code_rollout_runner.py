"""Isolated subprocess runner for one Teacher -> Student episode of a code scene.

Launched as `python code_rollout_runner.py <job_dir>` with `cwd=job_dir` and the
same stripped environment as `code_world_runner.py`, whose AST validation,
builtins, robot loader and limits it reuses. One process runs one episode.

Inputs in `job_dir` (read into memory, then unlinked):

- `job.json`: `code`, `menagerie_dir`, `embodiment`, `mode`, `seed`,
  `randomization`, `control_hz`, `strict`, `shadow_teacher`, `render`,
  `init_reference`, `expected_outcome_ids`, `expected_layout_sha256`, and
  the optional `timeout_s` and `host_pid` (see "Lifetime" below).
- `actions.npy`: replay mode only, `(ticks, nu)` float32.
- `policy/policy.json` and `policy/weights.npz`: policy mode only.

Outputs: `result.json`, and `episode.npz` (`obs`, `actions`, optional
`teacher_actions`) when the episode ran.

Modes: `teacher` (the scene's own `step_control` drives), `replay` (logged
commands applied open loop), `policy` (a learned vector policy), `null` (the
post-init command held). In the last three the scene's controller can still
run as a shadow with its own command buffer: it keeps the scene's `ctx`
bookkeeping alive and gives per-tick labels, but its commands are not applied.

What the harness guarantees:

- A controller may change nothing but `data.ctrl`. Every physics step the
  simulator state is compared before and after `step_control`; any change is
  counted and, when `strict`, reverted before the step. An episode with a
  detected change never counts as passed.
- `measure_outcome` runs under the same guard, and the model is hashed after
  `init_state` and again after `measure_outcome`.
- When the shadow controller raises, it is switched off for the rest of the
  episode and the episode does not count as passed: checks that read values
  the controller records in `ctx` would be reading stale values. Such an
  episode was not judged; the host must not read it as a failure of the
  policy that was driving (see `code_teacher._result`).
- Scene code is never given the episode seed. The seed says which split of a
  run an episode belongs to, and a scene that could read it could behave one
  way on the starts that are checked before a run and another way on the
  held-out starts. `ctx` holds only `rng`, a per-episode generator, and that
  generator, the generator handed to the scene's `randomize` hook, and the
  global `random` and `np.random` streams are all seeded from a SHA-256
  digest of the seed. They repeat for the same seed in every mode, so the
  teacher, replay and a student see the same start.

Lifetime: the host stops this process at `timeout_s`. So that it cannot
outlive a host that died first, the process also stops itself when the host
process is gone (it then removes its job folder, which nobody else will) or
when `timeout_s` plus a short grace period has passed.

Sharing a process with scene code is hygiene, not a security boundary.
"""
from __future__ import annotations

import os

if __name__ == "__main__":
    # One episode is single-threaded work; keep BLAS from spawning a pool per subprocess.
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_var, "1")

import builtins as _builtins
import hashlib
import io
import json
import math
import random
import shutil
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

try:  # launched by path: the studio folder is sys.path[0]
    import code_world_runner as base
    import vector_policy_runtime as policy_runtime
except ImportError:  # imported as part of the package
    from studio import code_world_runner as base
    from studio import vector_policy_runtime as policy_runtime

MODES = ("teacher", "replay", "policy", "null")
MAX_OBS_DIM = 512
MAX_NU = 64
MAX_SENSOR_VALUES = 64
MAX_RESULT_BYTES = 4 * 1024 * 1024
MAX_RENDER_RESULT_BYTES = 48 * 1024 * 1024
MAX_EPISODE_BYTES = 16 * 1024 * 1024
MAX_CONTROL_HZ = 10_000.0
MAX_OUTCOMES = 12
MAX_NAMES = 32

# Lifetime watchdog (see the module docstring).
WATCHDOG_POLL_S = 0.25
WALL_CLOCK_GRACE_S = 5.0
EXIT_WALL_CLOCK = 124
EXIT_ORPHANED = 125

RANDOMIZATION_KEYS = frozenset({"pos_xy_m", "yaw_rad", "friction_scale", "bodies"})
MAX_POS_XY_M = 0.30
FRICTION_SCALE_BOUNDS = (0.25, 2.0)

# init.valid thresholds: (penetration m, settle displacement m).
INIT_LIMITS_ABSOLUTE = (0.004, 0.03)
INIT_LIMITS_OVER_REFERENCE = (0.003, 0.02)
SETTLE_SECONDS = 0.2
UNSETTLED_M = 1.0e6  # reported when the passive settle check itself diverged

# Thresholds of the preview's `motion_executed` check (code_world.py).
MOTION_BODY_M = 0.015
MOTION_JOINT = 0.05

BUILTIN_STABLE = "harness.simulation_stable"
BUILTIN_MOTION = "harness.motion_executed"
# Ids a scene's own checks must not use: the preview's built-in and physics-audit checks, and this runner's built-ins.
RESERVED_CHECK_IDS = frozenset({
    "simulation_stable", "motion_executed", "physics_actuators_only", "physics_no_penetration",
    BUILTIN_STABLE, BUILTIN_MOTION,
})

EXTRA_BUILTINS = (
    "hasattr", "ArithmeticError", "AssertionError", "AttributeError", "FloatingPointError", "LookupError",
    "NotImplementedError", "OverflowError", "StopIteration", "ZeroDivisionError",
)

_S = mujoco.mjtState
STATE_SIG = int(
    _S.mjSTATE_FULLPHYSICS | _S.mjSTATE_QFRC_APPLIED | _S.mjSTATE_XFRC_APPLIED
    | _S.mjSTATE_EQ_ACTIVE | _S.mjSTATE_MOCAP_POS | _S.mjSTATE_MOCAP_QUAT
)
# Reported channel for each state component. History and plugin state are
# actuator-internal state, so they are reported with `act`.
_CHANNEL_OF_BIT = {
    int(_S.mjSTATE_TIME): "time",
    int(_S.mjSTATE_QPOS): "qpos",
    int(_S.mjSTATE_QVEL): "qvel",
    int(_S.mjSTATE_ACT): "act",
    int(_S.mjSTATE_QFRC_APPLIED): "applied_force",
    int(_S.mjSTATE_XFRC_APPLIED): "applied_force",
    int(_S.mjSTATE_EQ_ACTIVE): "eq_active",
    int(_S.mjSTATE_MOCAP_POS): "mocap",
    int(_S.mjSTATE_MOCAP_QUAT): "mocap",
}
CHANNEL_ORDER = ("qpos", "qvel", "act", "time", "mocap", "eq_active", "applied_force")

# Small physics arrays compared every control tick. The full model is hashed
# once after init_state and once after measure_outcome.
_MODEL_FIELDS = (
    "body_mass", "body_inertia", "body_pos", "body_quat", "body_ipos", "body_iquat", "body_gravcomp",
    "geom_pos", "geom_quat", "geom_size", "geom_friction", "geom_solref", "geom_solimp", "geom_margin", "geom_gap",
    "geom_contype", "geom_conaffinity", "geom_condim", "geom_priority", "geom_solmix",
    "jnt_pos", "jnt_axis", "jnt_range", "jnt_stiffness", "jnt_solref", "jnt_solimp", "jnt_margin", "jnt_limited",
    "qpos0", "qpos_spring",
    "dof_damping", "dof_armature", "dof_frictionloss", "dof_solref", "dof_solimp",
    "tendon_stiffness", "tendon_damping", "tendon_frictionloss", "tendon_range", "tendon_lengthspring",
    "tendon_solref_lim", "tendon_solimp_lim", "tendon_margin", "tendon_limited",
    "actuator_gainprm", "actuator_biasprm", "actuator_dynprm", "actuator_gear", "actuator_ctrlrange",
    "actuator_forcerange", "actuator_ctrllimited", "actuator_forcelimited", "actuator_gaintype",
    "actuator_biastype", "actuator_dyntype",
    "eq_data", "eq_solref", "eq_solimp", "eq_active0",
    "site_pos", "site_quat",
)
_OPTION_FIELDS = (
    "timestep", "gravity", "wind", "magnetic", "density", "viscosity", "impratio", "tolerance", "ls_tolerance",
    "noslip_tolerance", "ccd_tolerance", "o_margin", "o_solref", "o_solimp", "o_friction", "integrator", "cone",
    "jacobian", "solver", "iterations", "ls_iterations", "noslip_iterations", "ccd_iterations", "disableflags",
    "enableflags", "disableactuator",
)
_BAD_STATE_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL,
)


class EpisodeStopped(Exception):
    """The episode ended early (divergence, scene exception, non-finite command)."""


def _fail(stage: str, error: Any, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "stage": stage, "error": str(error)[:2000], **extra}


def _exc(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _tb() -> str:
    return traceback.format_exc()[-2000:]


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats with None so the result is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def scene_stream_seed(seed: int) -> int:
    """The value every random stream that scene code can reach is seeded from.

    A digest of the episode seed, not the seed: the same seed gives the same
    streams in every mode, and nothing scene code can read (the generator's
    seed sequence, the state of `np.random`) is the seed or a simple function
    of it.
    """
    digest = hashlib.sha256(b"robot-harness scene streams v1:" + str(int(seed)).encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big")


def scene_builtins() -> dict[str, Any]:
    """The preview sandbox builtins plus `hasattr` and the common exception names."""
    allowed = base._safe_builtins()
    for name in EXTRA_BUILTINS:
        allowed[name] = getattr(_builtins, name)
    return allowed


# ---------------------------------------------------------------------------
# Lifetime
# ---------------------------------------------------------------------------

def start_watchdog(job_dir: Path, timeout_s: Any, host_pid: Any) -> None:
    """Stop this process when its host is gone or its wall-clock limit has passed.

    The host normally stops the runner itself. This covers a host that was
    killed first: the runner has its own session, so nothing else would stop
    it or remove its job folder.
    """
    limit = _number(timeout_s)
    deadline = time.monotonic() + limit + WALL_CLOCK_GRACE_S if limit is not None and limit > 0 else None
    parent = os.getppid()
    host = host_pid if isinstance(host_pid, int) and not isinstance(host_pid, bool) and host_pid > 1 else None

    def orphaned() -> bool:
        if os.getppid() != parent:
            return True
        if host is not None and os.name == "posix":
            try:
                os.kill(host, 0)
            except ProcessLookupError:
                return True
            except OSError:
                return False
        return False

    def watch() -> None:
        while True:
            time.sleep(WATCHDOG_POLL_S)
            if orphaned():
                shutil.rmtree(job_dir, ignore_errors=True)
                os._exit(EXIT_ORPHANED)
            if deadline is not None and time.monotonic() >= deadline:
                os._exit(EXIT_WALL_CLOCK)

    threading.Thread(target=watch, name="rollout-watchdog", daemon=True).start()


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _take(path: Path) -> bytes | None:
    """Read a file into memory and unlink it. Missing file -> None."""
    try:
        blob = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        path.unlink()
    except OSError:
        pass
    return blob


def read_inputs(job_dir: Path) -> tuple[dict[str, Any], bytes | None, bytes | None, bytes | None]:
    job_blob = _take(job_dir / "job.json")
    if job_blob is None:
        raise FileNotFoundError(f"{job_dir / 'job.json'} is missing")
    actions_blob = _take(job_dir / "actions.npy")
    policy_blob = _take(job_dir / "policy" / policy_runtime.POLICY_FILE)
    weights_blob = _take(job_dir / "policy" / policy_runtime.WEIGHTS_FILE)
    try:
        (job_dir / "policy").rmdir()
    except OSError:
        pass
    return json.loads(job_blob.decode("utf-8")), actions_blob, policy_blob, weights_blob


def parse_randomization(raw: Any) -> dict[str, Any] | None:
    """Validate the job's randomization. Raises ValueError with a readable reason."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("randomization must be null or an object")
    unknown = sorted(set(raw) - RANDOMIZATION_KEYS)
    if unknown:
        raise ValueError(f"randomization has unknown keys: {', '.join(map(str, unknown))}")
    pos = _number(raw.get("pos_xy_m", 0.0))
    if pos is None or not 0.0 <= pos <= MAX_POS_XY_M:
        raise ValueError(f"randomization.pos_xy_m must be a number from 0 to {MAX_POS_XY_M}")
    yaw = _number(raw.get("yaw_rad", 0.0))
    if yaw is None or not 0.0 <= yaw <= math.pi + 1e-9:
        raise ValueError("randomization.yaw_rad must be a number from 0 to pi")
    friction = raw.get("friction_scale")
    if friction is None:
        friction = [1.0, 1.0]
    if not isinstance(friction, (list, tuple)) or len(friction) != 2:
        raise ValueError("randomization.friction_scale must be [lo, hi]")
    lo, hi = _number(friction[0]), _number(friction[1])
    f_min, f_max = FRICTION_SCALE_BOUNDS
    if lo is None or hi is None or not f_min <= lo <= hi <= f_max:
        raise ValueError(f"randomization.friction_scale must be [lo, hi] with {f_min} <= lo <= hi <= {f_max}")
    bodies = raw.get("bodies")
    if bodies is not None:
        if not isinstance(bodies, (list, tuple)) or any(not isinstance(name, str) for name in bodies):
            raise ValueError("randomization.bodies must be null or a list of body names")
        bodies = list(dict.fromkeys(bodies))
    return {"pos_xy_m": pos, "yaw_rad": min(yaw, math.pi), "friction_scale": (lo, hi), "bodies": bodies}


# ---------------------------------------------------------------------------
# Model inspection
# ---------------------------------------------------------------------------

def model_sha256(model: mujoco.MjModel) -> str:
    """SHA-256 of the whole compiled model as `mj_saveModel` serializes it."""
    buffer = np.empty(mujoco.mj_sizeModel(model), np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return hashlib.sha256(buffer).hexdigest()


def model_fingerprint(model: mujoco.MjModel) -> bytes:
    """Bytes of the small physics arrays (body, geom, joint, dof, tendon, actuator, equality, options)."""
    parts = []
    for name in _MODEL_FIELDS:
        array = getattr(model, name, None)
        if array is not None:
            parts.append(np.ascontiguousarray(array).tobytes())
    for name in _OPTION_FIELDS:
        value = getattr(model.opt, name, None)
        if value is not None:
            parts.append(np.asarray(value, dtype=np.float64).tobytes())
    return b"".join(parts)


def _body_name(model: mujoco.MjModel, body_id: int) -> str:
    return model.body(body_id).name or f"body_{body_id}"


def _joint_name(model: mujoco.MjModel, joint_id: int) -> str:
    return model.joint(joint_id).name or f"joint_{joint_id}"


def actuated_bodies(model: mujoco.MjModel) -> set[int]:
    """Bodies an actuator acts on directly, by transmission type."""
    trn, wrap = mujoco.mjtTrn, mujoco.mjtWrap
    out: set[int] = set()
    for a in range(model.nu):
        kind = int(model.actuator_trntype[a])
        first, second = int(model.actuator_trnid[a, 0]), int(model.actuator_trnid[a, 1])
        if kind in (int(trn.mjTRN_JOINT), int(trn.mjTRN_JOINTINPARENT)):
            out.add(int(model.jnt_bodyid[first]))
        elif kind == int(trn.mjTRN_TENDON):
            start = int(model.tendon_adr[first])
            for w in range(start, start + int(model.tendon_num[first])):
                wrap_type, obj = int(model.wrap_type[w]), int(model.wrap_objid[w])
                if wrap_type == int(wrap.mjWRAP_JOINT):
                    out.add(int(model.jnt_bodyid[obj]))
                elif wrap_type == int(wrap.mjWRAP_SITE):
                    out.add(int(model.site_bodyid[obj]))
                elif wrap_type in (int(wrap.mjWRAP_SPHERE), int(wrap.mjWRAP_CYLINDER)):
                    out.add(int(model.geom_bodyid[obj]))
        elif kind in (int(trn.mjTRN_SITE), int(trn.mjTRN_SLIDERCRANK)):
            out.add(int(model.site_bodyid[first]))
            if second >= 0:
                out.add(int(model.site_bodyid[second]))
        elif kind == int(trn.mjTRN_BODY):
            out.add(first)
    return out


def _ancestors(model: mujoco.MjModel, body_id: int) -> set[int]:
    chain = {body_id}
    while body_id > 0:
        body_id = int(model.body_parentid[body_id])
        chain.add(body_id)
    return chain


def perturbable_bodies(model: mujoco.MjModel) -> list[tuple[str, int, int]]:
    """Free-joint bodies with no actuated body in their subtree, as (name, body id, qpos address), by body id."""
    blocked: set[int] = set()
    for body_id in actuated_bodies(model):
        blocked |= _ancestors(model, body_id)
    found = []
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            body_id = int(model.jnt_bodyid[j])
            if body_id not in blocked:
                found.append((_body_name(model, body_id), body_id, int(model.jnt_qposadr[j])))
    return sorted(found, key=lambda item: item[1])


def _ctrl_bounds(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    limited = model.actuator_ctrllimited.astype(bool)
    lo = np.where(limited, model.actuator_ctrlrange[:, 0], -np.inf)
    hi = np.where(limited, model.actuator_ctrlrange[:, 1], np.inf)
    return lo, hi


ROBOT_VIEW_CAMERA = "robot_view"
ROBOT_VIEW_ASPECT = 4.0 / 3.0          # image width over height assumed for the field-of-view test
MAX_VIEW_OBJECTS = 16
VIEW_VALUES = 4                        # per object: seen (0 or 1), then x, y, z in the camera's frame


class RobotView:
    """What the robot's own camera (`robot_view`) can tell about the movable objects.

    This is an ideal detector, not pixels: for each movable object it gives the object's position in the camera's
    frame while the object's centre is inside the field of view and nothing stands between it and the camera. While
    an object is not seen, its last seen position is kept and its `seen` value is 0 (all zeros before a first sighting).
    Reading it changes nothing in the simulator.
    """

    def __init__(self, model: mujoco.MjModel):
        self.camera = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, ROBOT_VIEW_CAMERA))
        self.objects = perturbable_bodies(model)[:MAX_VIEW_OBJECTS] if self.camera >= 0 else []
        self.size = VIEW_VALUES * len(self.objects)
        self.values = np.zeros(self.size, dtype=np.float64)
        self.seen_ticks = np.zeros(len(self.objects), dtype=np.int64)
        self.seen_first = [False] * len(self.objects)
        self.ticks = 0
        if self.camera >= 0:
            self.tan_y = math.tan(math.radians(float(model.cam_fovy[self.camera])) / 2.0)
            self.tan_x = self.tan_y * ROBOT_VIEW_ASPECT
            self.camera_body = int(model.cam_bodyid[self.camera])
            self._hit = np.array([-1], dtype=np.int32)

    def sees(self, model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> tuple[bool, np.ndarray]:
        origin = data.cam_xpos[self.camera]
        offset = data.xpos[body_id] - origin
        in_camera = offset @ data.cam_xmat[self.camera].reshape(3, 3)       # a MuJoCo camera looks along its own -z
        depth = -float(in_camera[2])
        if depth <= 0.01 or abs(in_camera[0]) > depth * self.tan_x or abs(in_camera[1]) > depth * self.tan_y:
            return False, in_camera
        distance = float(np.linalg.norm(offset))
        hit_distance = mujoco.mj_ray(model, data, origin, offset / distance, None, 1, self.camera_body, self._hit)
        if hit_distance >= 0 and hit_distance < distance - 1e-4:
            hit_body = int(model.geom_bodyid[int(self._hit[0])])
            if body_id not in _ancestors(model, hit_body):                  # something else is in the way
                return False, in_camera
        return True, in_camera

    def observe(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        for index, (_, body_id, _) in enumerate(self.objects):
            seen, in_camera = self.sees(model, data, body_id)
            base = VIEW_VALUES * index
            self.values[base] = 1.0 if seen else 0.0
            if seen:
                self.values[base + 1 : base + 4] = in_camera
                self.seen_ticks[index] += 1
                if self.ticks == 0:
                    self.seen_first[index] = True
        self.ticks += 1
        return self.values

    def report(self) -> dict[str, Any]:
        return {
            "camera": self.camera >= 0,
            "objects": {
                name: {"seen_at_start": bool(self.seen_first[i]), "seen_fraction": round(float(self.seen_ticks[i]) / max(1, self.ticks), 4)}
                for i, (name, _, _) in enumerate(self.objects)
            },
        }


def describe_layout(model: mujoco.MjModel) -> dict[str, Any]:
    """Observation and action layout of the compiled model, with a hash that pins it.

    The `qpos` segment lists where the movable objects' poses sit inside it (`objects`: observation index and
    length of each free joint), so a student that observes through the robot's camera can leave them out.
    """
    n_sensor = min(int(model.nsensordata), MAX_SENSOR_VALUES)
    view = RobotView(model)
    obs_layout, start = [], 0
    for name, size in (("phase", 1), ("qpos", int(model.nq)), ("qvel", int(model.nv)), ("act", int(model.na)), ("sensordata", n_sensor),
                       (ROBOT_VIEW_CAMERA, view.size)):
        item: dict[str, Any] = {"name": name, "start": start, "size": size}
        if name == "qpos":
            item["objects"] = [[start + adr, 7] for _, _, adr in perturbable_bodies(model)]
        if name == ROBOT_VIEW_CAMERA:
            item["objects"] = [name_ for name_, _, _ in view.objects]
        obs_layout.append(item)
        start += size
    lo, hi = _ctrl_bounds(model)
    actuators = [model.actuator(a).name or f"actuator_{a}" for a in range(model.nu)]
    ctrl_range = [
        [float(lo[a]) if math.isfinite(lo[a]) else None, float(hi[a]) if math.isfinite(hi[a]) else None]
        for a in range(model.nu)
    ]
    pinned = {
        "nq": int(model.nq), "nv": int(model.nv), "na": int(model.na), "nu": int(model.nu),
        "obs_layout": obs_layout, "actuators": actuators, "ctrl_range": ctrl_range,
        "joints": [[_joint_name(model, j), int(model.jnt_type[j])] for j in range(model.njnt)],
        "physics_dt": float(model.opt.timestep),
    }
    digest = hashlib.sha256(json.dumps(pinned, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "nu": int(model.nu), "obs_dim": start, "obs_layout": obs_layout, "layout_sha256": digest,
        "actuators": actuators, "ctrl_range": ctrl_range,
    }


# ---------------------------------------------------------------------------
# State-write detection
# ---------------------------------------------------------------------------

class StateGuard:
    """Snapshots the simulator state around scene calls and attributes any change."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.size = mujoco.mj_stateSize(model, STATE_SIG)
        self.before = np.empty(self.size)
        self.after = np.empty(self.size)
        self.segments: list[tuple[int, int, int]] = []
        start = 0
        for index in range(32):
            bit = 1 << index
            if STATE_SIG & bit:
                size = mujoco.mj_stateSize(model, bit)
                self.segments.append((bit, start, size))
                start += size
        if start != self.size:
            raise RuntimeError("state component sizes do not add up to the snapshot size")
        self.qpos_joint = np.zeros(model.nq, dtype=int)
        for j in range(model.njnt):
            adr = int(model.jnt_qposadr[j])
            width = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}.get(int(model.jnt_type[j]), 1)
            self.qpos_joint[adr:adr + width] = j
        self.steps = 0
        self.first_t: float | None = None
        self.max_abs_delta = 0.0
        self.channels: set[str] = set()
        self.joints: dict[str, None] = {}
        self.bodies: dict[str, None] = {}

    def snapshot(self, data: mujoco.MjData) -> None:
        mujoco.mj_getState(self.model, data, self.before, STATE_SIG)

    def changed(self, data: mujoco.MjData) -> bool:
        mujoco.mj_getState(self.model, data, self.after, STATE_SIG)
        return not np.array_equal(self.after, self.before)

    def restore(self, data: mujoco.MjData) -> None:
        mujoco.mj_setState(self.model, data, self.before, STATE_SIG)

    def _add_joint(self, joint_id: int) -> None:
        model = self.model
        self.joints.setdefault(_joint_name(model, joint_id), None)
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            self.bodies.setdefault(_body_name(model, int(model.jnt_bodyid[joint_id])), None)

    def record(self, t: float) -> None:
        """Account for the difference between the last snapshot and the last `changed` read."""
        model = self.model
        self.steps += 1
        if self.first_t is None:
            self.first_t = t
        differs = self.after != self.before
        with np.errstate(invalid="ignore", over="ignore"):
            delta = np.abs(self.after - self.before)[differs]
        finite = delta[np.isfinite(delta)]
        self.max_abs_delta = max(self.max_abs_delta, float(finite.max()) if finite.size else 0.0)
        if finite.size != delta.size:
            self.max_abs_delta = max(self.max_abs_delta, float(np.finfo(np.float32).max))
        for bit, start, size in self.segments:
            hits = np.nonzero(differs[start:start + size])[0]
            if not hits.size:
                continue
            self.channels.add(_CHANNEL_OF_BIT.get(bit, "act"))
            if bit == int(_S.mjSTATE_QPOS):
                for joint_id in dict.fromkeys(int(j) for j in self.qpos_joint[hits]):
                    self._add_joint(joint_id)
            elif bit in (int(_S.mjSTATE_QVEL), int(_S.mjSTATE_QFRC_APPLIED)):
                for joint_id in dict.fromkeys(int(j) for j in model.dof_jntid[hits]):
                    self._add_joint(joint_id)
            elif bit == int(_S.mjSTATE_XFRC_APPLIED):
                for body_id in dict.fromkeys(int(i) // 6 for i in hits):
                    self.bodies.setdefault(_body_name(model, body_id), None)
            elif bit in (int(_S.mjSTATE_MOCAP_POS), int(_S.mjSTATE_MOCAP_QUAT)):
                width = 3 if bit == int(_S.mjSTATE_MOCAP_POS) else 4
                for mocap_id in dict.fromkeys(int(i) // width for i in hits):
                    for body_id in np.nonzero(model.body_mocapid == mocap_id)[0]:
                        self.bodies.setdefault(_body_name(model, int(body_id)), None)
            elif bit == int(_S.mjSTATE_EQ_ACTIVE):
                for eq_id in (int(i) for i in hits):
                    self._add_equality(eq_id)

    def _add_equality(self, eq_id: int) -> None:
        model = self.model
        obj_type = int(model.eq_objtype[eq_id])
        for obj in (int(model.eq_obj1id[eq_id]), int(model.eq_obj2id[eq_id])):
            if obj < 0:
                continue
            if obj_type == int(mujoco.mjtObj.mjOBJ_BODY):
                self.bodies.setdefault(_body_name(model, obj), None)
            elif obj_type == int(mujoco.mjtObj.mjOBJ_SITE):
                self.bodies.setdefault(_body_name(model, int(model.site_bodyid[obj])), None)
            elif obj_type == int(mujoco.mjtObj.mjOBJ_JOINT):
                self._add_joint(obj)

    def report(self, total_steps: int, strict: bool) -> dict[str, Any]:
        return {
            "detected": self.steps > 0,
            "steps": self.steps,
            "total_steps": total_steps,
            "first_t": None if self.first_t is None else round(self.first_t, 6),
            "max_abs_delta": float(self.max_abs_delta),
            "channels": [name for name in CHANNEL_ORDER if name in self.channels],
            "joints": list(self.joints)[:MAX_NAMES],
            "bodies": list(self.bodies)[:MAX_NAMES],
            "reverted": bool(strict and self.steps > 0),
        }


# ---------------------------------------------------------------------------
# Start state
# ---------------------------------------------------------------------------

def _yaw_between(quat: np.ndarray, reference: np.ndarray) -> float:
    """World-z rotation angle that takes `reference` to `quat`, in (-pi, pi]."""
    inverse = np.empty(4)
    relative = np.empty(4)
    mujoco.mju_negQuat(inverse, np.asarray(reference, dtype=float))
    mujoco.mju_mulQuat(relative, np.asarray(quat, dtype=float), inverse)
    angle = 2.0 * math.atan2(float(relative[3]), float(relative[0]))
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# A body counts as not yet touched while it is within this distance of where it started.
UNTOUCHED_M = 0.002


def parse_disturbance(raw: Any) -> dict[str, Any] | None:
    """Validate the job's `disturbance`. Raises ValueError with a readable reason.

    `{"pos_xy_m": r, "latest_s": {body: seconds}}`: one of the named bodies is moved once, by between r/2 and r in
    the horizontal plane, at a control tick after the first and no later than its `latest_s`.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {"pos_xy_m", "latest_s"}:
        raise ValueError("disturbance must be null or {pos_xy_m, latest_s}")
    pos = _number(raw.get("pos_xy_m"))
    if pos is None or not 0.0 < pos <= MAX_POS_XY_M:
        raise ValueError(f"disturbance.pos_xy_m must be a number above 0 and at most {MAX_POS_XY_M}")
    latest = raw.get("latest_s")
    if not isinstance(latest, dict) or any(not isinstance(k, str) or _number(v) is None or _number(v) < 0 for k, v in latest.items()):
        raise ValueError("disturbance.latest_s must map body names to seconds")
    return {"pos_xy_m": pos, "latest_s": {k: float(v) for k, v in latest.items()}}


def _subtree_penetration(model, data, body_id: int) -> float:
    """Deepest contact penetration involving the body or anything attached below it."""
    deepest = 0.0
    for c in range(int(data.ncon)):
        contact = data.contact[c]
        for geom in (int(contact.geom[0]), int(contact.geom[1])):
            owner = int(model.geom_bodyid[geom])
            if owner == body_id or body_id in _ancestors(model, owner):
                deepest = max(deepest, -float(contact.dist))
                break
    return deepest


def plan_disturbance(disturbance, perturbable, seed: int, control_dt: float, n_ticks: int) -> dict[str, Any] | None:
    """Which body is moved, at which control tick and by how much. A function of the seed only, so every policy
    run on a start gets the same disturbance."""
    names = {name: (body_id, adr) for name, body_id, adr in perturbable}
    options = []
    for name in sorted(disturbance["latest_s"]):
        last = min(n_ticks - 1, int(disturbance["latest_s"][name] / control_dt))
        if name in names and last >= 1:
            options.append((name, last))
    if not options:
        return None
    rng = np.random.default_rng([seed, 3])
    name, last = options[int(rng.integers(0, len(options)))]
    tick = int(rng.integers(1, last + 1))
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    size = float(rng.uniform(0.5, 1.0)) * disturbance["pos_xy_m"]
    body_id, adr = names[name]
    return {"body": name, "body_id": body_id, "adr": adr, "tick": tick, "dx": size * math.cos(angle), "dy": size * math.sin(angle)}


def apply_disturbance(model, data, plan, initial_xpos, penetration_limit: float) -> dict[str, Any]:
    """Move the planned body now. It is left alone when it has already moved, or when neither the planned offset
    nor its opposite leaves it clear of other geometry."""
    report = {"applied": False, "body": plan["body"], "tick": plan["tick"], "t": round(float(data.time), 4), "dx": 0.0, "dy": 0.0}
    body_id, adr = plan["body_id"], plan["adr"]
    if float(np.linalg.norm(data.xpos[body_id] - initial_xpos[body_id])) > UNTOUCHED_M:
        return {**report, "reason": "the body had already moved"}
    dof = int(model.jnt_dofadr[int(model.body_jntadr[body_id])])
    before_q, before_v = data.qpos.copy(), data.qvel.copy()
    for sign in (1.0, -1.0):
        data.qpos[:] = before_q
        data.qvel[:] = before_v
        data.qpos[adr] += sign * plan["dx"]
        data.qpos[adr + 1] += sign * plan["dy"]
        data.qvel[dof:dof + 6] = 0.0
        mujoco.mj_forward(model, data)
        if _subtree_penetration(model, data, body_id) <= penetration_limit:
            return {**report, "applied": True, "dx": round(sign * plan["dx"], 5), "dy": round(sign * plan["dy"], 5)}
    data.qpos[:] = before_q
    data.qvel[:] = before_v
    mujoco.mj_forward(model, data)
    return {**report, "reason": "no clear place to move it to"}


def apply_perturbation(model, data, perturbable, randomization, rng) -> tuple[dict[str, dict[str, float]], float]:
    """Move the selected free bodies and scale sliding friction. Returns (drawn offsets, friction scale)."""
    selected = perturbable
    if randomization["bodies"] is not None:
        names = {name for name, _, _ in perturbable}
        for name in randomization["bodies"]:
            if name in names:
                continue
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) < 0:
                raise ValueError(f"randomization.bodies names '{name}', which is not a body in this scene")
            raise ValueError(
                f"randomization.bodies names '{name}', which cannot be moved by the harness: "
                "it has no free joint or it carries an actuated joint"
            )
        wanted = set(randomization["bodies"])
        selected = [item for item in perturbable if item[0] in wanted]
    pos, yaw = randomization["pos_xy_m"], randomization["yaw_rad"]
    drawn: dict[str, dict[str, float]] = {}
    for name, _body_id, adr in selected:
        dx, dy = (float(v) for v in rng.uniform(-pos, pos, 2))
        dyaw = float(rng.uniform(-yaw, yaw))
        data.qpos[adr] += dx
        data.qpos[adr + 1] += dy
        if dyaw != 0.0:
            turn = np.array([math.cos(dyaw / 2.0), 0.0, 0.0, math.sin(dyaw / 2.0)])
            turned = np.empty(4)
            mujoco.mju_mulQuat(turned, turn, data.qpos[adr + 3:adr + 7].copy())
            data.qpos[adr + 3:adr + 7] = turned
        drawn[name] = {"dx": dx, "dy": dy, "dyaw": dyaw}
    lo, hi = randomization["friction_scale"]
    scale = float(rng.uniform(lo, hi))
    if scale != 1.0:
        model.geom_friction[:, 0] *= scale
    return drawn, scale


def init_report(model, data, perturbable, drawn, friction_scale, reference) -> dict[str, Any]:
    """Describe the start state after `init_state` and decide whether it is a valid start."""
    free_pose = {name: [float(v) for v in data.qpos[adr:adr + 7]] for name, _, adr in perturbable}

    in_subtree = np.zeros(model.nbody, dtype=bool)
    roots = {body_id for _, body_id, _ in perturbable}
    for body_id in range(model.nbody):
        in_subtree[body_id] = bool(_ancestors(model, body_id) & roots)
    penetration = 0.0
    for c in range(int(data.ncon)):
        contact = data.contact[c]
        touched = (int(model.geom_bodyid[int(contact.geom[0])]), int(model.geom_bodyid[int(contact.geom[1])]))
        if in_subtree[touched[0]] or in_subtree[touched[1]]:
            penetration = max(penetration, -float(contact.dist))

    scratch = mujoco.MjData(model)
    mujoco.mj_copyData(scratch, model, data)
    settle_steps = min(base.MAX_SIM_STEPS, max(1, int(round(SETTLE_SECONDS / max(float(model.opt.timestep), 1e-4)))))
    for _ in range(settle_steps):
        mujoco.mj_step(model, scratch)
    settled_ok = bool(np.all(np.isfinite(scratch.qpos))) and not any(
        scratch.warning[int(w)].number for w in _BAD_STATE_WARNINGS
    )
    settle = {}
    for name, body_id, _ in perturbable:
        moved = float(np.linalg.norm(scratch.xpos[body_id] - data.xpos[body_id])) if settled_ok else UNSETTLED_M
        settle[name] = moved if math.isfinite(moved) else UNSETTLED_M

    realized = None
    ref_pen = ref_settle = None
    if isinstance(reference, dict):
        ref_pose = reference.get("free_pose") if isinstance(reference.get("free_pose"), dict) else {}
        realized = {}
        for name, pose in free_pose.items():
            ref = ref_pose.get(name)
            if isinstance(ref, (list, tuple)) and len(ref) == 7:
                realized[name] = {
                    "dx": pose[0] - float(ref[0]),
                    "dy": pose[1] - float(ref[1]),
                    "dyaw": _yaw_between(np.array(pose[3:7]), np.array(ref[3:7], dtype=float)),
                }
        ref_pen = _number(reference.get("max_penetration_m"))
        ref_settle = reference.get("settle_disp_m") if isinstance(reference.get("settle_disp_m"), dict) else {}

    if ref_pen is not None:
        valid = penetration <= ref_pen + INIT_LIMITS_OVER_REFERENCE[0]
    else:
        valid = penetration <= INIT_LIMITS_ABSOLUTE[0]
    for name, moved in settle.items():
        ref_moved = _number(ref_settle.get(name)) if ref_settle is not None else None
        limit = ref_moved + INIT_LIMITS_OVER_REFERENCE[1] if ref_moved is not None else INIT_LIMITS_ABSOLUTE[1]
        valid = valid and moved <= limit

    digest = hashlib.sha256()
    for array in (data.qpos, data.qvel, data.act):
        digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
    model_hash = model_sha256(model)
    digest.update(model_hash.encode("ascii"))
    return {
        "perturbable_bodies": [name for name, _, _ in perturbable],
        "perturbed": drawn,
        "realized": realized,
        "free_pose": free_pose,
        "friction_scale": friction_scale,
        "max_penetration_m": penetration,
        "settle_disp_m": settle,
        "state_sha256": digest.hexdigest(),
        "valid": bool(valid),
        "_model_sha256": model_hash,
    }


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------

def parse_outcomes(raw: Any) -> tuple[list[dict[str, str]], list[str]]:
    """Normalize `measure_outcome` items. Returns (outcomes, ids that collided)."""
    outcomes: list[dict[str, str]] = []
    collided: list[str] = []
    seen: set[str] = set()
    if not isinstance(raw, list):
        return outcomes, collided
    for item in raw[:MAX_OUTCOMES]:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        check_id = str(item["id"])[:64]
        status = item.get("status")
        explanation = str(item.get("explanation", ""))[:400]
        if status not in ("pass", "fail", "unknown"):
            explanation = f"measure_outcome returned an invalid status {status!r:.40}. {explanation}"[:400]
            status = "unknown"
        if check_id in RESERVED_CHECK_IDS and check_id not in collided:
            collided.append(check_id)
        if check_id in seen:
            if check_id not in collided:
                collided.append(check_id)
            n = 2
            while f"{check_id}#{n}" in seen:
                n += 1
            check_id = f"{check_id}#{n}"
        seen.add(check_id)
        outcomes.append({"id": check_id, "status": status, "explanation": explanation})
    return outcomes, collided


# ---------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------

def run_job(job_dir: Path, *, watchdog: bool = False) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    job, actions_blob, policy_blob, weights_blob = read_inputs(job_dir)
    if watchdog:
        start_watchdog(job_dir, job.get("timeout_s"), job.get("host_pid"))
    code = job["code"]
    menagerie_dir = Path(job["menagerie_dir"]).resolve()
    embodiment = job.get("embodiment") or "code-world-v1"
    mode = "null" if job.get("mode") is None else job.get("mode")
    seed = job.get("seed", 0)
    strict = bool(job.get("strict", True))
    shadow = bool(job.get("shadow_teacher", True))
    render = bool(job.get("render", False))
    head = {"mode": mode, "seed": seed}

    if mode not in MODES:
        return _fail("contract", f"mode must be one of {', '.join(MODES)}, got {mode!r}", **head), None
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        return _fail("contract", f"seed must be an integer >= 0, got {seed!r}", **head), None
    try:
        randomization = parse_randomization(job.get("randomization"))
    except ValueError as exc:
        return _fail("randomization", exc, **head), None
    try:
        disturbance = parse_disturbance(job.get("disturbance"))
    except ValueError as exc:
        return _fail("contract", exc, **head), None
    expected_ids = job.get("expected_outcome_ids")
    if expected_ids is not None and (not isinstance(expected_ids, list) or any(not isinstance(i, str) for i in expected_ids)):
        return _fail("contract", "expected_outcome_ids must be null or a list of strings", **head), None

    # -- 2. build ------------------------------------------------------------
    random.seed(0)
    np.random.seed(0)
    try:
        base.validate_ast(code)
    except ValueError as exc:
        return _fail("ast", exc, **head), None

    available_robots = [
        name for name in ("unitree_g1", "unitree_go2", "franka_emika_panda")
        if (menagerie_dir / name).is_dir()
    ]
    ns: dict[str, Any] = {
        "__builtins__": scene_builtins(),
        "__name__": "scene_world",
        "mujoco": mujoco,
        "np": np,
        "math": math,
        "ET": ET,
        "AVAILABLE_ROBOTS": available_robots,
        "load_robot_xml": base._make_robot_loader(menagerie_dir),
        "euler_xyz_to_quat": base.euler_xyz_to_quat,
        "solve_ik": base.solve_ik,
    }
    stdout_buf = io.StringIO()
    try:
        with redirect_stdout(stdout_buf):
            exec(compile(code, "scene_world.py", "exec"), ns, ns)
    except Exception as exc:
        return _fail("exec", _exc(exc), traceback=_tb(), **head), None

    build_xml = ns.get("build_xml")
    if not callable(build_xml):
        return _fail("contract", "Code must define a callable `build_xml() -> str` function.", **head), None
    try:
        duration = float(ns.get("DURATION", 6.0))
        frequency = int(ns.get("FREQUENCY", 25))
        if not math.isfinite(duration):
            raise ValueError("DURATION must be a finite number")
    except Exception as exc:
        return _fail("contract", f"DURATION and FREQUENCY must be numbers ({_exc(exc)})", **head), None
    duration = min(max(duration, 1.0), base.MAX_DURATION_S)
    frequency = min(max(frequency, 10), 30)

    try:
        with redirect_stdout(stdout_buf):
            xml_str = build_xml()
        if not isinstance(xml_str, str) or "<mujoco" not in xml_str:
            raise ValueError("build_xml() must return a valid MuJoCo <mujoco> XML string.")
        model = mujoco.MjModel.from_xml_string(xml_str)
    except Exception as exc:
        return _fail("xml", _exc(exc), traceback=_tb(), **head), None

    data = mujoco.MjData(model)
    init_state = ns.get("init_state")
    step_control = ns.get("step_control")
    measure_outcome = ns.get("measure_outcome")
    randomize = ns.get("randomize")
    hooks = {
        "init_state": callable(init_state),
        "step_control": callable(step_control),
        "measure_outcome": callable(measure_outcome),
        "randomize": callable(randomize),
    }
    head["hooks"] = hooks

    # Timing: frames and physics steps exactly as the preview computes them.
    physics_dt = float(model.opt.timestep)
    dt = max(physics_dt, 1e-4)
    frame_substeps = max(1, int(round((1.0 / frequency) / dt)))
    n_frames = min(base.MAX_FRAMES, max(10, int(round(duration * frequency))))
    truncated = False
    if n_frames * frame_substeps > base.MAX_SIM_STEPS:
        frame_substeps = max(1, base.MAX_SIM_STEPS // n_frames)
        truncated = True
    total_steps = n_frames * frame_substeps

    control_hz = job.get("control_hz")
    if control_hz is None:
        hz = float(frequency)
    else:
        hz = _number(control_hz)
        if hz is None or not 0.0 < hz <= MAX_CONTROL_HZ:
            return _fail("contract", f"control_hz must be null or a number in (0, {MAX_CONTROL_HZ:g}], got {control_hz!r}", **head), None
    control_substeps = max(1, int(round(1.0 / (hz * dt))))
    n_ticks = total_steps // control_substeps

    layout = describe_layout(model)
    nu, obs_dim = layout["nu"], layout["obs_dim"]
    control = {
        "hz": hz,
        "physics_dt": physics_dt,
        "substeps": control_substeps,
        "ticks": n_ticks,
        "duration_s": round(n_ticks * control_substeps * physics_dt, 6),
        "truncated": truncated,
        **layout,
    }
    head["control"] = control

    expected_layout = job.get("expected_layout_sha256")
    if expected_layout is not None and expected_layout != layout["layout_sha256"]:
        return _fail("layout", "The compiled scene's observation and action layout differs from the expected one.", **head), None
    # The size limit is the vector policy's. An audit episode (strict off: the scripted controller alone, nothing trained
    # or replayed) is not bound by it; the memory limit below still applies to it.
    if strict and (obs_dim > MAX_OBS_DIM or nu > MAX_NU):
        return _fail("limits", f"Scene is too large for a vector policy: obs_dim {obs_dim} (limit {MAX_OBS_DIM}), nu {nu} (limit {MAX_NU}).", **head), None
    if n_ticks < 1:
        return _fail("limits", f"control_hz {hz:g} leaves no control tick in {total_steps} physics steps.", **head), None
    episode_bytes = n_ticks * (obs_dim + 2 * nu) * 4
    if episode_bytes > MAX_EPISODE_BYTES:
        return _fail("limits", f"Episode arrays would take {episode_bytes} bytes (limit {MAX_EPISODE_BYTES}). Lower control_hz or DURATION.", **head), None

    # Driving inputs for replay and policy mode.
    replay_actions = None
    policy = None
    if mode == "replay":
        if actions_blob is None:
            return _fail("policy", "Replay mode needs actions.npy.", **head), None
        try:
            replay_actions = np.load(io.BytesIO(actions_blob), allow_pickle=False)
        except Exception as exc:
            return _fail("policy", f"actions.npy could not be read: {_exc(exc)}", **head), None
        if replay_actions.ndim != 2 or replay_actions.shape != (n_ticks, nu) or replay_actions.dtype.kind not in "fiu":
            return _fail("policy", f"Replay actions have shape {replay_actions.shape}, expected ({n_ticks}, {nu}) for this scene at {hz:g} Hz.", **head), None
        replay_actions = replay_actions.astype(np.float64)
        if not np.all(np.isfinite(replay_actions)):
            return _fail("policy", "Replay actions contain non-finite values.", **head), None
    elif mode == "policy":
        if policy_blob is None or weights_blob is None:
            return _fail("policy", "Policy mode needs policy/policy.json and policy/weights.npz.", **head), None
        try:
            policy = policy_runtime.load_policy_bytes(policy_blob, weights_blob)
        except ValueError as exc:
            return _fail("policy", exc, **head), None
        if policy.obs_dim != obs_dim or policy.act_dim != nu:
            return _fail(
                "policy",
                f"Policy expects obs_dim {policy.obs_dim} and act_dim {policy.act_dim}; this scene has obs_dim {obs_dim} and nu {nu}.",
                **head,
            ), None

    # -- 3. per-episode seeding ---------------------------------------------
    # The harness draws the perturbation from the seed. Scene code gets neither the seed nor that generator: its
    # streams come from a digest of the seed (see `scene_stream_seed` and the module docstring).
    stream_seed = scene_stream_seed(seed)
    random.seed(stream_seed)
    np.random.seed(stream_seed % 2**32)
    harness_rng = np.random.default_rng([seed, 0])
    ctx: dict[str, Any] = {"rng": np.random.default_rng([stream_seed, 1])}

    # -- 4, 5. perturbation and the scene's own randomize hook ---------------
    perturbable = perturbable_bodies(model)
    drawn: dict[str, dict[str, float]] = {}
    friction_scale = 1.0
    if randomization is not None:
        try:
            drawn, friction_scale = apply_perturbation(model, data, perturbable, randomization, harness_rng)
        except ValueError as exc:
            return _fail("randomization", exc, **head), None
        if callable(randomize):
            try:
                with redirect_stdout(stdout_buf):
                    randomize(model, data, np.random.default_rng([stream_seed, 2]), ctx)
            except Exception as exc:
                return _fail("randomization", f"randomize() raised {_exc(exc)}", traceback=_tb(), **head), None

    # -- 6. init_state --------------------------------------------------------
    try:
        with redirect_stdout(stdout_buf):
            if callable(init_state):
                init_state(model, data, ctx)
            mujoco.mj_forward(model, data)
    except Exception as exc:
        return _fail("init", _exc(exc), traceback=_tb(), **head), None
    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)) and np.all(np.isfinite(data.ctrl))):
        return _fail("init", "The start state or start command is not finite after init_state.", **head), None
    ctrl0 = data.ctrl.copy()
    ctrl_lo, ctrl_hi = _ctrl_bounds(model)

    # -- 7, 8. init report and model baseline --------------------------------
    init = init_report(model, data, perturbable, drawn, friction_scale, job.get("init_reference"))
    model_hash_start = init.pop("_model_sha256")
    fingerprint_start = model_fingerprint(model)
    model_mutated = False

    mesh_library: dict[str, Any] = {}
    visible_geoms: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    if render:
        mesh_library, visible_geoms = base._extract_mesh_library_and_geoms(model)

    initial_qpos = data.qpos.copy()
    initial_gpos = data.geom_xpos.copy()
    initial_xpos = data.xpos.copy()
    free_bodies = [
        (_body_name(model, int(model.jnt_bodyid[j])), int(model.jnt_bodyid[j]))
        for j in range(model.njnt) if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]

    def capture() -> None:
        geoms_out = []
        for g in visible_geoms:
            gid = g["geom_id"]
            item: dict[str, Any] = {
                "name": g["name"], "type": g["type"], "size": g["size"], "color": g["color"],
                "position": base._vec(data.geom_xpos[gid]), "matrix": base._vec(data.geom_xmat[gid]),
            }
            if "mesh_id" in g:
                item["mesh_id"] = g["mesh_id"]
            geoms_out.append(item)
        obj_map = {}
        cube_pos, cube_speed = [0.0, 0.0, 0.05], 0.0
        for idx, (bname, bid) in enumerate(free_bodies[:16]):
            pos = data.xpos[bid]
            spd = float(np.linalg.norm(data.cvel[bid, 3:6]))
            obj_map[bname] = {"position": base._vec(pos), "extent": [0.05, 0.05, 0.05], "speed": round(spd, 4), "attached": False}
            if idx == 0:
                cube_pos, cube_speed = base._vec(pos), round(spd, 4)
        ee_pos = base._vec(data.xpos[min(model.nbody - 1, 1)]) if model.nbody > 1 else [0.0, 0.0, 0.5]
        frames.append({
            "t": round(float(data.time), 4), "ee": ee_pos, "cube": cube_pos, "cube_speed": cube_speed,
            "attached": False, "closed": False, "qpos": base._vec(data.qpos), "geoms": geoms_out,
            "objects": obj_map, "embodiment": embodiment,
        })

    # -- 9. tick loop -----------------------------------------------------------
    guard = StateGuard(model)
    teacher_live = callable(step_control) and (mode == "teacher" or shadow)
    track_teacher = mode == "teacher" or teacher_live
    obs = np.zeros((n_ticks, obs_dim), dtype=np.float32)
    actions = np.zeros((n_ticks, nu), dtype=np.float32)
    teacher_actions = np.full((n_ticks, nu), np.nan, dtype=np.float32) if track_teacher else None
    teacher_ctrl = ctrl0.copy()
    teacher_clipped = np.clip(ctrl0, ctrl_lo, ctrl_hi)
    command = np.clip(ctrl0, ctrl_lo, ctrl_hi)
    queue: list[np.ndarray] = []
    shadow_error: str | None = None
    stop_reason: str | None = None
    ticks_done = 0
    steps_done = 0
    control_calls = 0
    total_contacts = 0
    max_joint_motion = 0.0
    max_body_motion = 0.0
    n_sensor = min(int(model.nsensordata), MAX_SENSOR_VALUES)
    robot_view = RobotView(model)
    control_dt = control_substeps * physics_dt
    # When each movable body first left its start position (seconds), for whoever plans a disturbance.
    first_motion_s: dict[str, float | None] = {name: None for name, _, _ in perturbable}
    disturbance_plan = plan_disturbance(disturbance, perturbable, seed, control_dt, n_ticks) if disturbance is not None else None
    disturbance_report: dict[str, Any] | None = None
    if disturbance is not None and disturbance_plan is None:
        disturbance_report = {"applied": False, "reason": "no body could be moved in the time given"}

    if render:
        capture()
    try:
        with redirect_stdout(stdout_buf):
            for k in range(n_ticks):
                if disturbance_plan is not None and k == disturbance_plan["tick"]:
                    disturbance_report = apply_disturbance(
                        model, data, disturbance_plan, initial_xpos, float(init["max_penetration_m"]) + INIT_LIMITS_OVER_REFERENCE[0])
                observation = np.concatenate(
                    ([k / n_ticks], data.qpos, data.qvel, data.act, data.sensordata[:n_sensor], robot_view.observe(model, data))
                ).astype(np.float32)
                obs[k] = observation
                if mode == "policy":
                    if not queue:
                        try:
                            chunk = policy.predict_chunk(observation)
                        except Exception as exc:
                            raise EpisodeStopped(f"The policy raised {_exc(exc)} at t={float(data.time):.3f}s.") from None
                        queue = [row for row in np.asarray(chunk, dtype=np.float64)[:policy.execute_steps]]
                    raw_command = queue.pop(0)
                    if not np.all(np.isfinite(raw_command)):
                        raise EpisodeStopped(f"The policy produced a non-finite command at t={float(data.time):.3f}s.")
                    command = np.clip(raw_command, ctrl_lo, ctrl_hi)
                elif mode == "replay":
                    command = np.clip(replay_actions[k], ctrl_lo, ctrl_hi)

                teacher_whole_tick = teacher_live
                applied_sum = applied_first = None
                teacher_sum = teacher_first = None
                applied_same = teacher_same = True
                for step in range(control_substeps):
                    if teacher_live:
                        data.ctrl[:] = teacher_ctrl
                        guard.snapshot(data)
                        now = float(data.time)
                        raised: BaseException | None = None
                        try:
                            step_control(model, data, now, ctx)
                        except Exception as exc:
                            raised = exc
                        control_calls += 1
                        if raised is None:
                            teacher_ctrl = data.ctrl.copy()
                        if guard.changed(data):
                            guard.record(now)
                            if strict:
                                guard.restore(data)
                        problem = None
                        if raised is not None:
                            problem = f"step_control raised {_exc(raised)} at t={now:.3f}s."
                        elif not np.all(np.isfinite(teacher_ctrl)):
                            problem = f"step_control set a non-finite command at t={now:.3f}s."
                        if problem is not None:
                            if mode == "teacher":
                                raise EpisodeStopped(problem)
                            shadow_error = problem
                            teacher_live = False
                            teacher_whole_tick = False
                        else:
                            teacher_clipped = np.clip(teacher_ctrl, ctrl_lo, ctrl_hi)
                            if step == 0:
                                teacher_first = teacher_clipped
                                teacher_sum = teacher_clipped.copy()
                            else:
                                teacher_sum += teacher_clipped
                                teacher_same = teacher_same and np.array_equal(teacher_clipped, teacher_first)
                    applied = teacher_clipped if mode == "teacher" else command
                    data.ctrl[:] = applied
                    if mode == "teacher":
                        if step == 0:
                            applied_first = applied
                            applied_sum = applied.copy()
                        else:
                            applied_sum += applied
                            applied_same = applied_same and np.array_equal(applied, applied_first)
                    mujoco.mj_step(model, data)
                    steps_done += 1
                    total_contacts += int(data.ncon)
                    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                        raise EpisodeStopped(f"Simulation diverged (NaN/Inf) at t={float(data.time):.3f}s.")
                    if render and steps_done % frame_substeps == 0:
                        capture()

                if any(data.warning[int(w)].number for w in _BAD_STATE_WARNINGS):
                    raise EpisodeStopped(f"Simulation became unstable and was reset by MuJoCo near t={k * control_substeps * physics_dt:.3f}s.")
                if mode == "teacher":
                    actions[k] = applied_first if applied_same else applied_sum / control_substeps
                    teacher_actions[k] = actions[k]
                else:
                    actions[k] = command
                    if teacher_whole_tick and teacher_sum is not None:
                        teacher_actions[k] = teacher_first if teacher_same else teacher_sum / control_substeps
                if model.nq > 0:
                    max_joint_motion = max(max_joint_motion, float(np.max(np.abs(data.qpos - initial_qpos))))
                if model.ngeom > 0:
                    max_body_motion = max(max_body_motion, float(np.max(np.linalg.norm(data.geom_xpos - initial_gpos, axis=1))))
                if not model_mutated and model_fingerprint(model) != fingerprint_start:
                    model_mutated = True
                for name, body_id, _ in perturbable:
                    if first_motion_s[name] is None and float(np.linalg.norm(data.xpos[body_id] - initial_xpos[body_id])) > UNTOUCHED_M:
                        first_motion_s[name] = round((k + 1) * control_dt, 4)
                ticks_done = k + 1
    except EpisodeStopped as exc:
        stop_reason = str(exc)

    # -- 10. task checks ---------------------------------------------------------
    custom_outcomes: list[dict[str, str]] = []
    duplicate_ids: list[str] = []
    judge_mutated_state = False
    if stop_reason is None and callable(measure_outcome):
        guard.snapshot(data)
        try:
            with redirect_stdout(stdout_buf):
                raw_outcomes = measure_outcome(model, data, ctx)
            custom_outcomes, duplicate_ids = parse_outcomes(raw_outcomes)
        except Exception as exc:
            custom_outcomes = [{
                "id": "custom_measure",
                "status": "unknown",
                "explanation": f"measure_outcome raised {_exc(exc)}"[:400],
            }]
        if guard.changed(data):
            judge_mutated_state = True
            guard.restore(data)
    if not model_mutated:
        model_mutated = model_fingerprint(model) != fingerprint_start or model_sha256(model) != model_hash_start

    sim_seconds = steps_done * physics_dt
    moved = max_body_motion > MOTION_BODY_M or max_joint_motion > MOTION_JOINT
    builtin_outcomes = [
        {
            "id": BUILTIN_STABLE,
            "status": "pass" if stop_reason is None else "fail",
            "explanation": (
                f"Simulated {ticks_done} control ticks ({sim_seconds:.2f}s) with {int(model.nbody)} bodies and {int(model.ngeom)} geoms cleanly."
                if stop_reason is None else stop_reason[:400]
            ),
        },
        {
            "id": BUILTIN_MOTION,
            "status": "pass" if moved else "fail",
            "explanation": (
                f"Peak body motion {max_body_motion:.3f} m, peak joint motion {max_joint_motion:.2f} rad, contacts: {total_contacts}."
                if moved else
                f"Simulation was static (body motion <= {MOTION_BODY_M} m and joint motion <= {MOTION_JOINT} rad)."
            ),
        },
    ]
    assist = guard.report(control_calls, strict)
    assist["model_mutated"] = bool(model_mutated)
    assist["judge_mutated_state"] = bool(judge_mutated_state)

    failed_checks = [o["id"] for o in builtin_outcomes + custom_outcomes if o["status"] != "pass"]
    custom_ids = [o["id"] for o in custom_outcomes]
    fail_reasons = []
    if any(o["status"] != "pass" for o in builtin_outcomes):
        fail_reasons.append("builtin_check_failed")
    if not custom_outcomes:
        fail_reasons.append("no_task_checks")
    elif expected_ids is not None and set(custom_ids) != set(expected_ids):
        fail_reasons.append("outcome_ids_mismatch")
    if any(o["status"] != "pass" for o in custom_outcomes):
        fail_reasons.append("task_check_failed")
    if assist["detected"]:
        fail_reasons.append("state_writes")
    if model_mutated:
        fail_reasons.append("model_mutated")
    if judge_mutated_state:
        fail_reasons.append("judge_mutated_state")
    if shadow_error is not None:
        # The controller stopped running part-way, so anything it records in ctx for the checks is stale.
        fail_reasons.append("shadow_error")

    telemetry: dict[str, Any] = {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "ngeom": int(model.ngeom),
        "nbody": int(model.nbody),
        "max_joint_motion": round(max_joint_motion, 4),
        "max_body_motion": round(max_body_motion, 4),
        "total_contacts": total_contacts,
        "first_motion_s": first_motion_s,
        "free_body_displacements": {
            bname: round(float(np.linalg.norm(data.xpos[bid] - initial_xpos[bid])), 4) for bname, bid in free_bodies[:16]
        },
    }
    if render:
        telemetry["frames"] = frames
        telemetry["mesh_library"] = mesh_library
        telemetry["frequency"] = frequency

    control["ticks_completed"] = ticks_done
    result = {
        "ok": True,
        "stage": None,
        "error": None,
        "mode": mode,
        "seed": seed,
        "passed": not fail_reasons,
        "fail_reasons": fail_reasons,
        "builtin_outcomes": builtin_outcomes,
        "custom_outcomes": custom_outcomes,
        "failed_checks": failed_checks,
        "duplicate_check_ids": duplicate_ids,
        "init": init,
        "assist": assist,
        "control": control,
        "hooks": hooks,
        "shadow_error": shadow_error,
        "disturbance": disturbance_report,
        "robot_view": robot_view.report(),
        "telemetry": telemetry,
        "stdout": stdout_buf.getvalue()[:base.MAX_STDOUT_BYTES],
    }
    arrays = {"obs": obs[:ticks_done], "actions": actions[:ticks_done]}
    if teacher_actions is not None:
        arrays["teacher_actions"] = teacher_actions[:ticks_done]
    return result, arrays


def main(folder: Path) -> None:
    result, arrays = run_job(folder, watchdog=True)
    render = "frames" in (result.get("telemetry") or {})
    try:
        text = json.dumps(result, separators=(",", ":"), allow_nan=False)
    except ValueError:
        text = json.dumps(_json_safe(result), separators=(",", ":"), allow_nan=False)
    limit = MAX_RENDER_RESULT_BYTES if render else MAX_RESULT_BYTES
    if len(text.encode("utf-8")) > limit:
        result = _fail("limits", f"Episode result exceeded {limit} bytes.", mode=result.get("mode"), seed=result.get("seed"))
        text, arrays = json.dumps(result, separators=(",", ":"), allow_nan=False), None
    if arrays is not None:
        with (folder / "episode.npz").open("wb") as handle:
            np.savez(handle, **arrays)
    (folder / "result.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
