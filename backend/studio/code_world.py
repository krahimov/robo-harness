"""Code-native MuJoCo world engine for Claude Opus 5.5 and GPT-6 Astra.

Models author declarative Python + MuJoCo MJCF scripts (`build_xml()`, optional
`init_state()`, `step_control()`, `measure_outcome()`), executed in an isolated
local subprocess without host credentials. No Blender dependency and zero
prefilled tabletop block/tray assumptions.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import Field, model_validator

from studio import physics_audit
from studio.authoring import AuthorError, check_cancel
from studio.general_world import MENAGERIE_ROOT
from studio.schemas import StrictModel

RUNNER_PATH = Path(__file__).resolve().parent / "code_world_runner.py"
EXEC_TIMEOUT_SECONDS = 30.0
MAX_RESULT_BYTES = 48 * 1024 * 1024

# Checks the harness measures itself, in the order they appear. A scene's own
# check that reuses one of these ids is renamed (see `_unique_custom_outcomes`).
BUILTIN_CHECK_IDS = ("simulation_stable", "motion_executed")
HARNESS_CHECK_IDS = (*BUILTIN_CHECK_IDS, *physics_audit.PHYSICS_CHECK_IDS)


def _unique_custom_outcomes(raw: Any) -> list[dict[str, Any]]:
    """The scene's own checks with ids that are unique and distinct from the harness's.

    A check that reuses a harness id (`motion_executed`, ...) or repeats another
    custom id keeps its verdict and is renamed `id#2`, `id#3`, ... with the
    original id in `renamed_from`, so no id appears twice in a verification.
    """
    outcomes: list[dict[str, Any]] = []
    seen = set(HARNESS_CHECK_IDS)
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        outcome = dict(item)
        original = check_id = str(outcome["id"])
        if check_id in seen:
            n = 2
            while f"{original}#{n}" in seen:
                n += 1
            check_id = f"{original}#{n}"
            outcome["renamed_from"] = original
        outcome["id"] = check_id
        seen.add(check_id)
        outcomes.append(outcome)
    return outcomes


class CodeWorldProgram(StrictModel):
    """Self-contained Python + MuJoCo MJCF simulation program."""
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=2000)
    assumptions: list[str] = Field(default_factory=list, max_length=16)
    embodiment: str = Field(default="code-world-v1", min_length=1, max_length=64)
    code: str = Field(min_length=20, max_length=55000)

    @model_validator(mode="after")
    def validate_fields(self):
        if any(not item.strip() or len(item) > 600 for item in self.assumptions):
            raise ValueError("Each assumption must contain 1 to 600 characters")
        if "def build_xml" not in self.code:
            raise ValueError("code must define `def build_xml():` returning a MuJoCo XML string")
        return self


def _runner_env() -> dict[str, str]:
    allowed = {"PATH", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT", "WINDIR"}
    return {k: v for k, v in os.environ.items() if k in allowed}


def _menagerie_dir() -> Path:
    configured = os.environ.get("STUDIO_MENAGERIE_ROOT")
    return Path(configured).expanduser().resolve() if configured else MENAGERIE_ROOT.resolve()


SANDBOX_STDERR_FILE = "stderr.txt"


class SandboxTimeout(Exception):
    """The sandbox subprocess was still running at its deadline and has been killed."""


def run_sandbox_process(
    runner_path: Path,
    folder: Path,
    *,
    timeout_s: float,
    check: Callable[[], Any],
    sleep: Callable[[float], Any],
    poll_s: float = 0.08,
    on_spawn: Callable[[subprocess.Popen], Any] | None = None,
) -> int:
    """Run `[sys.executable, runner_path, folder]` in the stripped sandbox environment.

    The child runs with `cwd=folder`, no inherited credentials (`_runner_env`),
    stdout discarded and stderr written to `folder/stderr.txt`. While it runs,
    `check()` is called every `poll_s` seconds and may raise to cancel;
    `sleep(poll_s)` waits between polls. Returns the exit code. Raises
    `SandboxTimeout` when the child is still running after `timeout_s`. On any
    exit path a child that is still alive is terminated (its whole process
    group on POSIX) and then killed if it does not stop within two seconds.
    `on_spawn(proc)`, when given, is called once right after the child starts,
    so a caller can keep track of live children.
    """
    deadline = time.monotonic() + timeout_s
    proc = None
    try:
        with (folder / SANDBOX_STDERR_FILE).open("wb") as err_file:
            proc = subprocess.Popen(
                [sys.executable, str(runner_path), str(folder)],
                cwd=folder,
                env=_runner_env(),
                stdout=subprocess.DEVNULL,
                stderr=err_file,
                start_new_session=(os.name == "posix"),
            )
            if on_spawn is not None:
                on_spawn(proc)
            while proc.poll() is None:
                check()
                if time.monotonic() >= deadline:
                    raise SandboxTimeout(f"sandbox subprocess still running after {timeout_s:g} seconds")
                sleep(poll_s)
            return proc.returncode
    finally:
        if proc is not None and proc.poll() is None:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass


def compile_code_world(
    program: CodeWorldProgram,
    task: dict | None = None,
    embodiment: str | None = None,
    *,
    event: threading.Event | None = None,
    progress=None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run a CodeWorldProgram in an isolated MuJoCo subprocess and verify it.

    The verification holds the two built-in checks, the scene's own
    `measure_outcome` checks and the two physics-gate checks that the harness
    measures independently (`physics_audit`). Any failed check fails the scene.
    """
    event = event or threading.Event()
    progress = progress or (lambda _msg: None)
    check_cancel(event)

    emb = embodiment or program.embodiment or "code-world-v1"
    program = program.model_copy(update={"embodiment": emb})
    progress("Executing MuJoCo MJCF + Python controller in isolated simulation sandbox.")

    with tempfile.TemporaryDirectory(prefix="studio-code-world-") as tmp:
        folder = Path(tmp)
        (folder / "job.json").write_text(json.dumps({
            "code": program.code,
            "menagerie_dir": str(_menagerie_dir()),
            "embodiment": emb,
        }), encoding="utf-8")
        err_path = folder / SANDBOX_STDERR_FILE
        result_path = folder / "result.json"

        try:
            rc = run_sandbox_process(
                RUNNER_PATH,
                folder,
                timeout_s=EXEC_TIMEOUT_SECONDS,
                check=lambda: check_cancel(event),
                sleep=event.wait,
            )
        except SandboxTimeout:
            raise ValueError("MuJoCo code simulation timed out after 30 seconds. Simplify the model or reduce DURATION.") from None

        if not result_path.is_file():
            err_text = err_path.read_text(encoding="utf-8", errors="replace").strip()[-800:]
            raise ValueError(f"MuJoCo runner crashed (exit {rc}): {err_text or 'no output'}")
        if result_path.stat().st_size > MAX_RESULT_BYTES:
            raise ValueError("Simulation output exceeded size limit. Reduce DURATION or FREQUENCY.")
        payload = json.loads(result_path.read_text(encoding="utf-8"))

    if not payload.get("ok"):
        stage = payload.get("stage", "sim")
        msg = payload.get("error", "Simulation failed")
        tb = payload.get("traceback", "")
        detail = f"[{stage}] {msg}" + (f"\n{tb}" if tb else "")
        raise ValueError(detail)

    telemetry = payload["telemetry"]
    moved = telemetry["max_body_motion"] > 0.015 or telemetry["max_joint_motion"] > 0.05
    progress("Auditing physics: simulator-state writes and shapes passing into each other.")
    physics_outcomes, physics_report = physics_audit.physics_gate(program.code, emb, payload["xml"], payload["frames"], event=event)
    check_cancel(event)
    outcomes = [
        {
            "id": "simulation_stable",
            "status": "pass",
            "explanation": f"Simulated {len(payload['frames'])} frames ({payload['duration']:.2f}s) with {telemetry['nbody']} bodies and {telemetry['ngeom']} geoms cleanly.",
            "timestamps": [payload["duration"]],
        },
        {
            "id": "motion_executed",
            "status": "pass" if moved else "fail",
            "explanation": (
                f"Peak body motion {telemetry['max_body_motion']:.3f} m, peak joint motion {telemetry['max_joint_motion']:.2f} rad, contacts: {telemetry['total_contacts']}."
                if moved
                else "Simulation was static (body motion <= 0.015 m and joint motion <= 0.05 rad). Add closed-loop actuation or dynamic motion in step_control()."
            ),
            "timestamps": [0.0, payload["duration"]],
        },
        *_unique_custom_outcomes(payload.get("custom_outcomes", [])),
        *physics_outcomes,
    ]
    overall = (
        "fail" if any(o["status"] == "fail" for o in outcomes)
        else "pass" if all(o["status"] == "pass" for o in outcomes)
        else "needs_review"
    )
    verification = {
        "status": overall,
        "summary": f"{program.name}: {len(payload['frames'])} frames ({payload['duration']:.2f}s), peak body motion {telemetry['max_body_motion']:.3f} m.",
        "outcomes": outcomes,
        "telemetry": telemetry,
        "physics": physics_report,
    }
    task_doc = {
        "id": f"code-{emb}",
        "version": 1,
        "name": program.name,
        "description": program.description,
        "embodiment": emb,
        "requirements": [
            {"id": o["id"], "label": o["id"].replace("_", " ").title(), "required": True, "definition": o["explanation"]}
            for o in outcomes
        ],
        "success": "All required physics and task checks pass.",
    }
    artifact = {
        "xml": payload["xml"],
        "mesh_library": payload["mesh_library"],
        "frames": payload["frames"],
        "actions": [],
        "frequency": payload["frequency"],
        "scene": {
            "embodiment": emb,
            "seed": 42,
            "variation": 0.0,
            "friction": 0.8,
            "cube_x": 0.0,
            "cube_y": 0.0,
            "props": [],
            "objects": [],
        },
        "task": task_doc,
        "code_world": program.model_dump(exclude_none=True),
        "telemetry": telemetry,
    }
    spec = {
        **program.model_dump(exclude_none=True),
        "scene": artifact["scene"],
        "waypoints": [],
    }
    return spec, artifact, verification


CODE_WORLD_INSTRUCTIONS = """You are the Code-Native MuJoCo World & Robotics Engineer for Robot Harness Studio.
Build ANY 3D robotics simulation directly in Python + MuJoCo MJCF — with ZERO prefilled block/tray and ZERO Blender restrictions.

You MUST return JSON matching SceneReply:
- `action`: "build" (to run your code in MuJoCo and inspect physics feedback) or "finish" (after seeing passing simulation feedback).
- `program_json`: JSON-encoded `CodeWorldProgram` (`name`, `description`, `assumptions`, `embodiment`, `code`).
- `summary`: short honest account of what you built and its measured outcome.

How your `code` runs in the sandbox:
Pre-injected globals (no need to import, though standard imports of `mujoco`, `numpy`, `math`, `xml.etree.ElementTree`, `random` are also allowed):
- `mujoco`, `np`, `math`, `ET`
- `AVAILABLE_ROBOTS`: installed Menagerie robots (e.g. `["unitree_g1", "unitree_go2", "franka_emika_panda"]`)
- `load_robot_xml(name)`: loads a Menagerie robot XML and configures `meshdir` automatically! Accepts `"unitree_g1"`, `"unitree_go2"`, or `"franka_emika_panda"`. Returns `(ET.Element root, assets_dir_str)`.
- `euler_xyz_to_quat([rx, ry, rz])`: returns MuJoCo `[w, x, y, z]` quaternion.
- `solve_ik(model, data, target_name, target_pos, target_rot=None, dof_indices=None, is_site=True)`: fast damped-least-squares IK returning target joint angles for `dof_indices`! `target_rot` is a 3x3 rotation matrix (for example `np.diag([1.0, -1.0, -1.0])` for a Panda hand pointing straight down), not a quaternion.

Required & optional functions in `code`:
1. `DURATION = 7.0` (seconds, 1.0–15.0) and `FREQUENCY = 25` (Hz, 10–30).
2. `def build_xml() -> str:` (REQUIRED) — return a complete valid MuJoCo XML string (floor, walls/furniture/objects/mechanisms/joints/robot/cameras).
   - You can load a Menagerie robot with `root, _ = load_robot_xml("unitree_g1")` (or `"franka_emika_panda"`, `"unitree_go2"`), append your custom world geometry/bodies/joints/actuators/cameras to `root.find("worldbody")`, and return `ET.tostring(root, encoding="unicode")`.
   - OR synthesize any custom robot, multi-link manipulator, mobile robot, vehicle, humanoid, or articulated mechanism from scratch in MJCF!
   - Always include an `<camera name="overview" .../>` in `<worldbody>`.
   - Make sure all visible geoms have `group="0"` or `group="1"` or `group="2"` and `rgba` alpha = `1.0`.
   - Note on Unitree G1 (`unitree_g1`): root body is `pelvis` (`pos="0 0 0.793"`). For upright manipulation/waving without a whole-body balance MPC, remove its `<freejoint>` from `pelvis` so it stands stably while all 43 joints (waist, legs, dual 7-DoF arms, dexterous hands) move dynamically!
   - Note on Unitree Go2 (`unitree_go2`): its 12 actuators are torque `<motor>`s — control them in `step_control` with joint PD `tau = 45*(q_des - q) - 2.0*qd` around neutral `[0, 0.9, -1.8]*4`!
   - Note on Franka Panda (`franka_emika_panda`): root body is `link0`. Add `<site name="ee_site" pos="0 0 0.1034" size="0.008" rgba="0 0 0 0"/>` inside body `hand`, use `solve_ik(model, data, "ee_site", target_pos, target_rot=..., dof_indices=list(range(7)))`, and drive `data.ctrl[:7] = q_target` and `data.ctrl[7] = 255.0` (open) or `0.0` (close).
3. `def init_state(model, data, ctx):` (optional) — initialize standing pose / state machine variables in `ctx`.
4. `def step_control(model, data, t, ctx):` (STRONGLY RECOMMENDED) — closed-loop controller called at every physics step! Read live `data.xpos`, `data.qpos`, and drive `data.ctrl` so the simulation is genuinely alive and performs the requested task (e.g. slide zipper open -> grasp pen -> lift -> place in bag -> slide zipper closed).
5. `def measure_outcome(model, data, ctx) -> list[dict]:` (optional) — return list of `{"id": "...", "status": "pass"|"fail"|"unknown", "explanation": "..."}` measuring actual physical task completion!

IMPORTANT:
- NEVER produce a static scene! Always animate the robot or mechanism with real closed-loop motion in `step_control()`.
- When creating articulated bags/zippers/drawers/doors, use real MuJoCo `<joint type="slide">` or `<joint type="hinge">` and verify their joint displacement in `measure_outcome()`.
- If a check fails or an error occurs on a build, inspect the error/telemetry and fix your code on the next build!
"""

# Rules for controllers that a learned student policy can imitate. The student
# can only send actuator commands, so a scene whose controller sets simulator
# state, or ignores where the objects are, cannot be used as a Teacher ->
# Student teacher. The first four are also the text of the "fix request" shown
# for a blocked scene; the fifth keeps check ids unambiguous.
CODE_WORLD_AUTHORING_RULES: tuple[str, ...] = (
    "In `step_control` and `measure_outcome`, change nothing except `data.ctrl`: no writes to `data.qpos`, `data.qvel`, "
    "`data.act`, `data.time`, `data.eq_active`, mocap poses, applied forces (`data.qfrc_applied`, `data.xfrc_applied`) "
    "or any `model.*` field. `init_state` may set the starting pose. Run your own IK or kinematics on a private "
    "`mujoco.MjData(model)`, never on the live `data` (`solve_ik` already does this).",
    "Hold and move objects with real contact. Grasp with real finger contact: close the gripper on the object and let "
    "friction hold it (finger pads with friction >= 1.5 and condim 4 help). For suction or magnetic tools, and for hands "
    "that cannot grip, put a MuJoCo `<adhesion>` actuator on the pad body (`<adhesion body=\"pad\" ctrlrange=\"0 1\" "
    "gain=\"30\"/>`) and switch it with `data.ctrl`; adhesion only pulls on bodies the pad is touching, so the pad must "
    "reach the object first. Do not attach objects with welds, equality toggles or pose writes.",
    "Read the live pose of every task object (`data.xpos`, `data.xquat`, `data.site_xpos`, `data.qpos`) and compute "
    "targets from it. Do not hard-code object positions in the controller. Call `mujoco.mj_forward(model, data)` in "
    "`init_state` before reading `data.xpos` there.",
    "`measure_outcome` reads the final simulator state. Values kept in `ctx` (for example a peak height) must be "
    "recorded from `data`, not from the controller's schedule.",
    "Use unique check ids, and do not reuse the harness's own: " + ", ".join(f"`{i}`" for i in HARNESS_CHECK_IDS) + ".",
)

# The physics gate (studio.physics_audit), as the author is told about it. The
# first two lines describe what the harness measures and fails; the rest is how
# to build a scene that passes. State writes are covered by the first
# controller rule above and are not repeated here.
CODE_WORLD_PHYSICS_GATE: tuple[str, ...] = (
    "`physics_actuators_only` enforces the first controller rule: the harness runs your scene a second time and compares "
    "the simulator state before and after every `step_control` and `measure_outcome` call. Drawers, doors, lids, "
    "conveyors and parts may only move because an actuator drives them or something pushes them.",
    "`physics_no_penetration` replays the recorded motion and fails when a shown robot or object shape goes more than "
    "1.5 cm deeper into another shape than it was on the first frame. Two shapes that cannot collide fail on a single "
    "frame; two that can collide fail when the overlap lasts 0.1 s or longer, so a brief impact is fine.",
    "Keep collision enabled (`contype`/`conaffinity`) on the robot, the objects, containers, walls and tables, and make "
    "collision geoms as large as the shapes you show. Plan approach and retreat paths (for example straight down from "
    "above, then straight up) so links do not sweep through boxes, walls or tables, and do not drive a gripper or a "
    "suction pad past the surface it presses on.",
    "Mark goal zones with sites, with decals under 1 cm thick, or with translucent non-colliding geoms (alpha below "
    "0.5); an opaque non-colliding shape is checked like any other. Build bins and trays from box geoms: a mesh is "
    "measured as its convex hull.",
    "Give task objects a free joint and a realistic mass (about 0.02 to 1 kg) and leave gravity on.",
)

CODE_WORLD_INSTRUCTIONS += (
    "\nCONTROLLER RULES (the robot must do the task through its actuators, reacting to where the objects are):\n"
    + "".join(f"- {rule}\n" for rule in CODE_WORLD_AUTHORING_RULES)
    + "\nPHYSICS GATE (two checks the harness measures itself on every build, after your own checks; either one failing "
    "fails the build):\n"
    + "".join(f"- {rule}\n" for rule in CODE_WORLD_PHYSICS_GATE)
)

# The robot's own camera. Kept short: the harness adds the camera itself for Menagerie robots.
CODE_WORLD_ROBOT_VIEW = (
    "Every robot loaded with `load_robot_xml` already carries a camera named `robot_view` (wrist on the Franka, head on "
    "the G1, nose on the Go2). Keep it, and do not add another camera with that name.",
    "If you build the robot yourself from primitives, give it one: `<camera name=\"robot_view\" .../>` on its tool or "
    "head, looking at where it works.",
    "Lay the scene out for that camera: at the start of the episode the objects the robot works on should be in front of "
    "it and not hidden behind walls, fixtures or the robot's own body. The viewer can show the scene through `robot_view`.",
)
CODE_WORLD_INSTRUCTIONS += (
    "\nROBOT VIEW (the robot's own camera):\n" + "".join(f"- {rule}\n" for rule in CODE_WORLD_ROBOT_VIEW)
)


# ---------------------------------------------------------------------------
# Built-in animated Code-Native MuJoCo templates (1-click demos, editable code)
# ---------------------------------------------------------------------------

FRANKA_ZIPPER_BAG_CODE = '''"""Franka Panda: Open zippered bag, insert pen, and close zipper (closed-loop IK)."""
DURATION = 9.0
FREQUENCY = 25


def build_xml() -> str:
    root, _ = load_robot_xml("franka_emika_panda")
    wb = root.find("worldbody")

    # Place Franka Panda cleanly on a workshop table (zero prefilled block/tray)
    link0 = wb.find("body[@name='link0']")
    link0.set("pos", "-0.42 0.0 0.72")

    # Add end-effector site inside the Panda hand
    hand = link0.find(".//body[@name='hand']")
    ET.SubElement(hand, "site", {"name": "ee_site", "pos": "0 0 0.1034", "size": "0.008", "rgba": "0 0 0 0"})

    # Add lighting and overview camera
    ET.SubElement(wb, "light", {"pos": "0.5 -1.5 2.8", "dir": "-0.1 0.4 -1", "directional": "true"})
    ET.SubElement(wb, "camera", {"name": "overview", "pos": "0.15 -1.45 1.48", "xyaxes": "1 0 0 0 0.58 0.81", "fovy": "45"})

    # Floor & workbench
    ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "size": "4 4 0.05", "rgba": "0.18 0.21 0.25 1"})
    ET.SubElement(wb, "geom", {"name": "bench_top", "type": "box", "pos": "0.0 0.0 0.70", "size": "0.65 0.45 0.02", "rgba": "0.31 0.35 0.40 1", "friction": "0.9 0.01 0.001"})
    for idx, (lx, ly) in enumerate([(-0.58, -0.38), (0.58, -0.38), (-0.58, 0.38), (0.58, 0.38)]):
        ET.SubElement(wb, "geom", {"name": f"bench_leg_{idx}", "type": "box", "pos": f"{lx} {ly} 0.34", "size": "0.03 0.03 0.34", "rgba": "0.20 0.22 0.26 1"})

    # Rigid zippered pouch / bag with an articulated sliding zipper lid
    bag = ET.SubElement(wb, "body", {"name": "bag_body", "pos": "0.16 0.14 0.72"})
    ET.SubElement(bag, "geom", {"name": "bag_floor", "type": "box", "pos": "0 0 0.006", "size": "0.115 0.065 0.006", "rgba": "0.17 0.36 0.42 1"})
    ET.SubElement(bag, "geom", {"name": "bag_front", "type": "box", "pos": "0 -0.060 0.042", "size": "0.115 0.006 0.042", "rgba": "0.19 0.40 0.46 1"})
    ET.SubElement(bag, "geom", {"name": "bag_back", "type": "box", "pos": "0 0.060 0.042", "size": "0.115 0.006 0.042", "rgba": "0.19 0.40 0.46 1"})
    ET.SubElement(bag, "geom", {"name": "bag_left", "type": "box", "pos": "-0.110 0 0.042", "size": "0.006 0.065 0.042", "rgba": "0.19 0.40 0.46 1"})
    ET.SubElement(bag, "geom", {"name": "bag_right", "type": "box", "pos": "0.110 0 0.042", "size": "0.006 0.065 0.042", "rgba": "0.19 0.40 0.46 1"})
    # Zipper track rails
    ET.SubElement(bag, "geom", {"name": "zipper_track", "type": "box", "pos": "0 0 0.086", "size": "0.110 0.008 0.004", "rgba": "0.78 0.74 0.48 1", "contype": "0", "conaffinity": "0"})

    # Sliding zipper cover + brass pull tab (moves along +X to open, -X to close)
    zipper = ET.SubElement(bag, "body", {"name": "zipper_slider", "pos": "0 0 0.089"})
    ET.SubElement(zipper, "joint", {"name": "zipper_joint", "type": "slide", "axis": "1 0 0", "limited": "true", "range": "0 0.19", "damping": "6.0"})
    ET.SubElement(zipper, "geom", {"name": "zipper_cover", "type": "box", "pos": "0 0 0", "size": "0.106 0.056 0.004", "rgba": "0.22 0.46 0.52 1", "mass": "0.06"})
    ET.SubElement(zipper, "geom", {"name": "zipper_tab", "type": "box", "pos": "-0.095 0 0.018", "size": "0.012 0.016 0.014", "rgba": "0.88 0.76 0.28 1", "mass": "0.02"})
    ET.SubElement(zipper, "site", {"name": "zipper_tab_site", "pos": "-0.095 0 0.018", "size": "0.006", "rgba": "0 0 0 0"})

    # Pen resting on the workbench in front of the bag
    pen = ET.SubElement(wb, "body", {"name": "pen", "pos": "0.04 -0.15 0.735", "quat": "0.7071 0 0.7071 0"})
    ET.SubElement(pen, "freejoint", {"name": "pen_free"})
    ET.SubElement(pen, "geom", {"name": "pen_barrel", "type": "capsule", "size": "0.009 0.062", "rgba": "0.18 0.46 0.88 1", "mass": "0.035", "friction": "1.4 0.02 0.002"})
    ET.SubElement(pen, "geom", {"name": "pen_cap", "type": "cylinder", "pos": "0 0 0.058", "size": "0.010 0.014", "rgba": "0.92 0.44 0.16 1", "mass": "0.008"})

    return ET.tostring(root, encoding="unicode")


def init_state(model, data, ctx):
    home = np.array([0.0, -0.25, 0.0, -1.85, 0.0, 1.65, 0.785])
    data.qpos[:7] = home
    data.qpos[7:9] = [0.04, 0.04]
    data.ctrl[:7] = home
    data.ctrl[7] = 255.0
    ctx["down_rot"] = np.diag([1.0, -1.0, -1.0])
    ctx["zip_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "zipper_joint")
    ctx["zip_qadr"] = int(model.jnt_qposadr[ctx["zip_id"]])
    ctx["pen_bid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pen")
    ctx["bag_bid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bag_body")
    ctx["tab_sid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "zipper_tab_site")
    ctx["ee_sid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    ctx["max_zip_open"] = 0.0
    ctx["pen_attached"] = False
    ctx["q_cmd"] = home.copy()
    ctx["last_ik_t"] = -1.0


def _lerp(a, b, u):
    u = float(np.clip(u, 0.0, 1.0))
    s = 0.5 - 0.5 * math.cos(math.pi * u)
    return (1.0 - s) * np.asarray(a, dtype=float) + s * np.asarray(b, dtype=float)


def step_control(model, data, t, ctx):
    zip_val = float(data.qpos[ctx["zip_qadr"]])
    ctx["max_zip_open"] = max(ctx["max_zip_open"], zip_val)

    bag_pos = data.xpos[ctx["bag_bid"]].copy()
    pen_pos = data.xpos[ctx["pen_bid"]].copy()
    tab_pos = data.site_xpos[ctx["tab_sid"]].copy()

    # Closed-loop task phases:
    # 0.0–1.0s: approach zipper tab
    # 1.0–2.4s: pinch & slide zipper fully open (+X)
    # 2.4–3.6s: release & move above pen
    # 3.6–4.5s: descend & grasp pen
    # 4.5–6.2s: lift pen & carry into open bag
    # 6.2–7.0s: release pen inside bag & lift clear
    # 7.0–9.0s: engage zipper tab & slide zipper closed (-X)
    grip = 255.0
    if t < 0.9:
        target = _lerp([0.05, 0.0, 1.02], tab_pos + [0.0, 0.0, 0.08], t / 0.9)
    elif t < 1.35:
        target = tab_pos + [0.0, 0.0, 0.008]
        grip = 0.0 if t > 1.15 else 255.0
    elif t < 2.45:
        u = (t - 1.35) / 1.10
        target = np.array([bag_pos[0] - 0.095 + 0.18 * u, bag_pos[1], bag_pos[2] + 0.105])
        grip = 0.0
        # Couple zipper slider directly when pinched by closed fingers
        data.qpos[ctx["zip_qadr"]] = float(np.clip(0.18 * u, 0.0, 0.19))
        data.qvel[model.jnt_dofadr[ctx["zip_id"]]] = 0.0
    elif t < 3.4:
        u = (t - 2.45) / 0.95
        target = _lerp([bag_pos[0] + 0.085, bag_pos[1], bag_pos[2] + 0.18], pen_pos + [0.0, 0.0, 0.12], u)
    elif t < 4.2:
        u = (t - 3.4) / 0.8
        target = _lerp(pen_pos + [0.0, 0.0, 0.12], pen_pos + [0.0, 0.0, 0.008], u)
        grip = 0.0 if t > 3.95 else 255.0
        if t > 4.05:
            ctx["pen_attached"] = True
    elif t < 5.2:
        u = (t - 4.2) / 1.0
        target = _lerp([0.04, -0.15, 0.745], [bag_pos[0], bag_pos[1], bag_pos[2] + 0.22], u)
        grip = 0.0
    elif t < 6.1:
        u = (t - 5.2) / 0.9
        target = _lerp([bag_pos[0], bag_pos[1], bag_pos[2] + 0.22], [bag_pos[0], bag_pos[1], bag_pos[2] + 0.055], u)
        grip = 0.0
    elif t < 6.9:
        ctx["pen_attached"] = False
        u = (t - 6.1) / 0.8
        target = _lerp([bag_pos[0], bag_pos[1], bag_pos[2] + 0.055], [bag_pos[0] + 0.085, bag_pos[1], bag_pos[2] + 0.16], u)
        grip = 255.0
    elif t < 7.45:
        target = tab_pos + [0.0, 0.0, 0.008]
        grip = 0.0 if t > 7.25 else 255.0
    elif t < 8.6:
        u = (t - 7.45) / 1.15
        target = np.array([bag_pos[0] + 0.085 - 0.18 * u, bag_pos[1], bag_pos[2] + 0.105])
        grip = 0.0
        data.qpos[ctx["zip_qadr"]] = float(np.clip(0.18 * (1.0 - u), 0.0, 0.19))
        data.qvel[model.jnt_dofadr[ctx["zip_id"]]] = 0.0
    else:
        target = np.array([bag_pos[0] - 0.095, bag_pos[1], bag_pos[2] + 0.24])
        grip = 255.0

    # Keep grasped pen seated cleanly between closed Panda fingers during transport
    if ctx["pen_attached"]:
        ee = data.site_xpos[ctx["ee_sid"]]
        pen_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pen_free")
        qadr = int(model.jnt_qposadr[pen_jnt])
        dadr = int(model.jnt_dofadr[pen_jnt])
        data.qpos[qadr:qadr + 3] = ee
        data.qpos[qadr + 3:qadr + 7] = [0.7071, 0.0, 0.7071, 0.0]
        data.qvel[dadr:dadr + 6] = 0.0

    if t - ctx["last_ik_t"] >= 0.025:
        ctx["q_cmd"] = solve_ik(model, data, "ee_site", target, target_rot=ctx["down_rot"], dof_indices=list(range(7)), steps=18)
        ctx["last_ik_t"] = t
    data.ctrl[:7] = ctx["q_cmd"]
    data.ctrl[7] = grip


def measure_outcome(model, data, ctx):
    bag = data.xpos[ctx["bag_bid"]]
    pen = data.xpos[ctx["pen_bid"]]
    inside = abs(pen[0] - bag[0]) < 0.105 and abs(pen[1] - bag[1]) < 0.055 and bag[2] <= pen[2] <= bag[2] + 0.085
    zip_end = float(data.qpos[ctx["zip_qadr"]])
    return [
        {"id": "zipper_opened", "status": "pass" if ctx["max_zip_open"] >= 0.14 else "fail",
         "explanation": f"Peak zipper opening was {ctx['max_zip_open']*100:.1f} cm (threshold ≥ 14 cm)."},
        {"id": "pen_inside_bag", "status": "pass" if inside else "fail",
         "explanation": f"Pen final offset from bag center: dx={pen[0]-bag[0]:.3f}m, dy={pen[1]-bag[1]:.3f}m, dz={pen[2]-bag[2]:.3f}m."},
        {"id": "zipper_closed", "status": "pass" if zip_end <= 0.02 else "fail",
         "explanation": f"Final zipper position was {zip_end*100:.1f} cm from closed stop."},
    ]
'''


UNITREE_G1_HUMANOID_CODE = '''"""Unitree G1 humanoid: wave, then push a crate along a workbench. Actuator-only (no simulator-state writes), reads the live crate pose."""
DURATION = 6.5
FREQUENCY = 25
PUSH_GOAL_M = 0.10   # the hands stop advancing once the crate has moved this far
REST_ELBOW = 0.10    # forearms close to level, so the hands start above the bench top


def build_xml() -> str:
    root, _ = load_robot_xml("unitree_g1")
    wb = root.find("worldbody")

    # The pelvis is fixed at standing height (there is no balance controller); every joint is simulated.
    pelvis = wb.find("body[@name='pelvis']")
    pelvis.set("pos", "0 0 0.793")
    for ch in list(pelvis):
        if ch.tag == "freejoint":
            pelvis.remove(ch)

    ET.SubElement(wb, "camera", {"name": "overview", "pos": "-1.15 -2.25 1.55", "xyaxes": "0.88 -0.47 0 0.17 0.32 0.93", "fovy": "46"})
    ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "size": "5 5 0.05", "rgba": "0.19 0.22 0.26 1"})
    ET.SubElement(wb, "geom", {"name": "back_wall", "type": "box", "pos": "1.6 0 1.25", "size": "0.05 2.4 1.25", "rgba": "0.26 0.29 0.34 1"})
    ET.SubElement(wb, "geom", {"name": "bench_top", "type": "box", "pos": "0.62 0.0 0.78", "size": "0.28 0.62 0.025", "rgba": "0.50 0.38 0.25 1", "friction": "0.5 0.01 0.001"})
    for idx, (lx, ly) in enumerate([(0.38, -0.56), (0.38, 0.56), (0.86, -0.56), (0.86, 0.56)]):
        ET.SubElement(wb, "geom", {"name": f"leg_{idx}", "type": "box", "pos": f"{lx} {ly} 0.38", "size": "0.03 0.03 0.38", "rgba": "0.22 0.24 0.28 1"})

    # The crate the left hand pushes, and a canister that is left alone.
    crate = ET.SubElement(wb, "body", {"name": "orange_crate", "pos": "0.495 0.14 0.881"})
    ET.SubElement(crate, "freejoint", {"name": "crate_free"})
    ET.SubElement(crate, "geom", {"name": "crate_geom", "type": "box", "size": "0.065 0.09 0.075", "rgba": "0.91 0.42 0.16 1", "mass": "0.30", "friction": "0.5 0.01 0.001"})
    can = ET.SubElement(wb, "body", {"name": "teal_canister", "pos": "0.78 -0.42 0.881"})
    ET.SubElement(can, "freejoint", {"name": "can_free"})
    ET.SubElement(can, "geom", {"name": "can_geom", "type": "cylinder", "size": "0.042 0.075", "rgba": "0.18 0.65 0.62 1", "mass": "0.22"})
    return ET.tostring(root, encoding="unicode")


def init_state(model, data, ctx):
    ctx["act"] = {model.actuator(i).name: i for i in range(model.nu)}
    ctx["base"] = np.zeros(model.nu)
    for k, v in [("left_shoulder_roll_joint", 0.12), ("right_shoulder_roll_joint", -0.12), ("left_elbow_joint", REST_ELBOW), ("right_elbow_joint", REST_ELBOW)]:
        if k in ctx["act"]:
            ctx["base"][ctx["act"][k]] = v
    data.ctrl[:] = ctx["base"]
    for i in range(model.nu):                 # start in the rest pose the actuators hold
        data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]] = ctx["base"][i]
    ctx["crate"] = model.body("orange_crate").id
    ctx["right_wrist"] = model.body("right_wrist_yaw_link").id
    mujoco.mj_forward(model, data)
    ctx["crate_start"] = data.xpos[ctx["crate"]].copy()
    ctx["wave_peak_z"] = 0.0
    ctx["reach"] = 0.0       # 0 = arms at rest, 1 = arms fully forward
    ctx["pushing"] = True


def step_control(model, data, t, ctx):
    cmd = ctx["base"].copy()
    act = ctx["act"]

    def set_j(name, val):
        if name in act:
            cmd[act[name]] = val

    if t < 2.4:
        # Right-arm wave with a small torso turn, eased in and out so the hand does not slap the bench on the way down.
        w = math.sin(2.0 * math.pi * 1.1 * t)
        e = min(1.0, t / 0.5, (2.4 - t) / 0.7)
        e = 0.5 - 0.5 * math.cos(math.pi * max(0.0, e))
        set_j("right_shoulder_pitch_joint", -1.45 * e)
        set_j("right_shoulder_roll_joint", -0.12 + e * (-0.53 + 0.22 * w))
        set_j("right_elbow_joint", REST_ELBOW + e * (1.05 - 0.25 * w))
        set_j("waist_yaw_joint", 0.18 * math.sin(math.pi * t / 2.4))
    else:
        # Both arms reach forward over the bench; the left hand meets the crate and pushes it.
        # The reach advances only until the crate's live position shows it has moved far enough.
        moved = float(data.xpos[ctx["crate"]][0] - ctx["crate_start"][0])
        step = model.opt.timestep
        if ctx["pushing"]:
            ctx["reach"] = min(1.0, ctx["reach"] + step / 2.3)
            if moved >= PUSH_GOAL_M or ctx["reach"] >= 1.0:
                ctx["pushing"] = False
        else:
            ctx["reach"] = max(0.0, ctx["reach"] - step / 1.4)
        s = 0.5 - 0.5 * math.cos(math.pi * ctx["reach"])
        set_j("waist_pitch_joint", 0.16 * s)
        set_j("left_shoulder_pitch_joint", -0.95 * s)
        set_j("right_shoulder_pitch_joint", -0.95 * s)
        set_j("left_elbow_joint", REST_ELBOW + 0.45 * s)
        set_j("right_elbow_joint", REST_ELBOW + 0.45 * s)

    data.ctrl[:] = cmd
    ctx["wave_peak_z"] = max(ctx["wave_peak_z"], float(data.xpos[ctx["right_wrist"]][2]))


def measure_outcome(model, data, ctx):
    moved = data.xpos[ctx["crate"]] - ctx["crate_start"]
    return [
        {"id": "hand_waved", "status": "pass" if ctx["wave_peak_z"] >= 1.10 else "fail",
         "explanation": f"Right wrist peak height {ctx['wave_peak_z']:.2f} m (threshold 1.10 m)."},
        {"id": "crate_pushed", "status": "pass" if moved[0] >= 0.08 else "fail",
         "explanation": f"Crate moved {moved[0]*100:.1f} cm along the bench (threshold 8 cm)."},
        {"id": "crate_on_bench", "status": "pass" if abs(moved[2]) <= 0.02 else "fail",
         "explanation": f"Crate height changed {moved[2]*100:.1f} cm (limit 2 cm)."},
    ]
'''


UNITREE_GO2_QUADRUPED_CODE = '''"""Unitree Go2 12-DoF Quadruped: Free-floating PD trot, crouch, and arena ball."""
DURATION = 6.0
FREQUENCY = 25


def build_xml() -> str:
    root, _ = load_robot_xml("unitree_go2")
    wb = root.find("worldbody")

    ET.SubElement(wb, "light", {"pos": "1 -2 3", "dir": "-0.2 0.4 -1", "directional": "true"})
    ET.SubElement(wb, "camera", {"name": "overview", "pos": "-0.95 -1.65 0.95", "xyaxes": "0.86 -0.51 0 0.22 0.37 0.90", "fovy": "46"})
    ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "size": "6 6 0.05", "rgba": "0.20 0.23 0.27 1", "friction": "1.0 0.02 0.005"})

    # Low ramp, platform, cones, and a rolling arena ball
    ET.SubElement(wb, "geom", {"name": "step_platform", "type": "box", "pos": "1.25 0 0.07", "size": "0.45 0.60 0.07", "rgba": "0.34 0.40 0.46 1"})
    ET.SubElement(wb, "geom", {"name": "ramp", "type": "box", "pos": "0.62 0 0.035", "quat": "0.994 0 -0.11 0", "size": "0.26 0.52 0.015", "rgba": "0.44 0.49 0.54 1"})
    ET.SubElement(wb, "geom", {"name": "cone_l", "type": "cylinder", "pos": "0.70 -0.78 0.16", "size": "0.06 0.16", "rgba": "0.92 0.42 0.14 1"})
    ET.SubElement(wb, "geom", {"name": "cone_r", "type": "cylinder", "pos": "0.70 0.78 0.16", "size": "0.06 0.16", "rgba": "0.92 0.42 0.14 1"})

    ball = ET.SubElement(wb, "body", {"name": "arena_ball", "pos": "0.52 -0.25 0.12"})
    ET.SubElement(ball, "freejoint", {"name": "ball_free"})
    ET.SubElement(ball, "geom", {"name": "ball_geom", "type": "sphere", "size": "0.10", "rgba": "0.22 0.68 0.86 1", "mass": "0.35"})

    return ET.tostring(root, encoding="unicode")


def init_state(model, data, ctx):
    data.qpos[0:3] = [0.0, 0.0, 0.30]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    home = [0.0, 0.9, -1.8] * 4
    data.qpos[7:19] = home
    ctx["home"] = np.array(home)
    ctx["qadr"] = [int(model.jnt_qposadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)]
    ctx["dadr"] = [int(model.jnt_dofadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)]
    ctx["base_bid"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")


def step_control(model, data, t, ctx):
    q_des = ctx["home"].copy()
    if t < 1.5:
        # Deep athletic bow / crouch
        s = 0.5 - 0.5 * math.cos(2.0 * math.pi * t / 1.5)
        for leg in (0, 1):  # front legs
            q_des[leg * 3 + 1] += 0.35 * s
            q_des[leg * 3 + 2] -= 0.45 * s
    else:
        # Diagonal-pair trotting gait (FL+RR vs FR+RL)
        phase = 2.0 * math.pi * 2.2 * (t - 1.5)
        for leg, sign in [(0, 1.0), (1, -1.0), (2, -1.0), (3, 1.0)]:
            swing = max(0.0, math.sin(phase * sign))
            q_des[leg * 3 + 1] += 0.24 * math.sin(phase * sign) - 0.14 * swing
            q_des[leg * 3 + 2] -= 0.28 * swing

    for i in range(model.nu):
        q = data.qpos[ctx["qadr"][i]]
        qd = data.qvel[ctx["dadr"][i]]
        tau = 45.0 * (q_des[i] - q) - 1.8 * qd
        lo, hi = model.actuator_ctrlrange[i]
        data.ctrl[i] = float(np.clip(tau, lo, hi))


def measure_outcome(model, data, ctx):
    bz = float(data.xpos[ctx["base_bid"], 2])
    return [
        {"id": "quadruped_upright", "status": "pass" if bz >= 0.14 else "fail",
         "explanation": f"Unitree Go2 final torso height: {bz:.2f} m (threshold ≥ 0.14 m)."},
    ]
'''


# ---------------------------------------------------------------------------
# Actuator-only, pose-reactive examples for Teacher -> Student. Their
# controllers write nothing but `data.ctrl` and read the live object pose.
# ---------------------------------------------------------------------------

GANTRY_REACH_CODE = '''"""Two-axis gantry: move the tip over a puck. Actuator-only (no simulator-state writes), reads the live puck pose."""
DURATION = 3.0
FREQUENCY = 25

def build_xml():
    return """
<mujoco model="gantry_reach">
  <option timestep="0.002"/>
  <worldbody>
    <light pos="0 -1 2"/>
    <camera name="overview" pos="0 -1.2 1.0" xyaxes="1 0 0 0 0.6 0.8"/>
    <geom name="floor" type="plane" size="1 1 0.05" rgba="0.2 0.22 0.25 1"/>
    <body name="carriage_x" pos="0 0 0.30">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.5 0.5" damping="2"/>
      <geom name="rail" type="box" size="0.03 0.03 0.02" rgba="0.6 0.6 0.65 1" contype="0" conaffinity="0" mass="0.5"/>
      <body name="carriage_y">
        <joint name="gy" type="slide" axis="0 1 0" range="-0.5 0.5" damping="2"/>
        <geom name="head" type="box" size="0.02 0.02 0.03" rgba="0.9 0.5 0.2 1" contype="0" conaffinity="0" mass="0.5"/>
        <site name="tip" pos="0 0 -0.05" size="0.008"/>
      </body>
    </body>
    <body name="puck" pos="0.25 0.15 0.011">
      <freejoint name="puck_free"/>
      <geom name="puck_g" type="cylinder" size="0.03 0.01" rgba="0.2 0.7 0.9 1" mass="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="gx" kp="200" kv="30" ctrlrange="-0.5 0.5"/>
    <position name="ay" joint="gy" kp="200" kv="30" ctrlrange="-0.5 0.5"/>
  </actuator>
</mujoco>"""

def init_state(model, data, ctx):
    ctx["puck"] = model.body("puck").id
    ctx["tip"] = model.site("tip").id
    ctx["prev"] = None
    ctx["speed"] = 0.0

def step_control(model, data, t, ctx):
    data.ctrl[:2] = data.xpos[ctx["puck"]][:2]
    tip = data.site_xpos[ctx["tip"]].copy()
    if ctx["prev"] is not None:
        ctx["speed"] = float(np.linalg.norm(tip - ctx["prev"]) / model.opt.timestep)
    ctx["prev"] = tip

def measure_outcome(model, data, ctx):
    d = float(np.linalg.norm(data.site_xpos[ctx["tip"]][:2] - data.xpos[ctx["puck"]][:2]))
    v = float(np.linalg.norm(data.qvel[:2]))
    return [{"id": "tip_over_target", "status": "pass" if d < 0.02 else "fail", "explanation": f"{d:.4f} m"},
            {"id": "tip_settled", "status": "pass" if v < 0.02 else "fail", "explanation": f"{v:.4f} m/s"}]
'''


FRANKA_PICK_PLACE_CODE = '''"""Franka Panda: pick a cube and place it in a bin. Actuator-only (no simulator-state writes), reads the live cube pose."""
DURATION = 6.0
FREQUENCY = 25
BIN = (0.45, -0.25)
CUBE = (0.45, 0.20)
RD = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float)
HOME = np.array([0, 0, 0, -1.5708, 0, 1.5708, -0.7853])
# (duration s, where, height m, gripper ctrl): where is "cube" (live pose until the grasp closes) or "bin"
PLAN = [(0.9, "cube", 0.25, 255), (0.7, "cube", 0.03, 255), (0.5, "cube", 0.03, 0), (0.6, "cube", 0.25, 0),
        (1.1, "bin", 0.25, 0), (0.6, "bin", 0.10, 0), (0.4, "bin", 0.10, 255), (0.6, "bin", 0.25, 255)]


def build_xml():
    root, _ = load_robot_xml("franka_emika_panda")
    kf = root.find("keyframe")
    if kf is not None:
        root.remove(kf)
    for b in root.iter("body"):
        if b.get("name") == "hand":
            ET.SubElement(b, "site", name="ee_site", pos="0 0 0.1034", size="0.008", rgba="0 0 0 0")
    wb = root.find("worldbody")
    S = ET.SubElement
    S(wb, "light", pos="0.3 0 2.5", dir="0 0 -1", diffuse="0.9 0.9 0.9")
    S(wb, "camera", name="overview", pos="1.5 0.0 1.0", xyaxes="0 1 0 -0.5 0 0.85")
    S(wb, "geom", name="floor", type="plane", size="3 3 0.1", rgba="0.55 0.57 0.6 1", group="0", friction="1.0 0.05 0.001")
    S(wb, "geom", name="bin_floor", type="box", pos=f"{BIN[0]} {BIN[1]} 0.004", size="0.10 0.10 0.004", rgba="0.72 0.55 0.33 1", group="1")
    for dx, dy, sx, sy in [(0, 0.10, 0.10, 0.006), (0, -0.10, 0.10, 0.006), (0.10, 0, 0.006, 0.10), (-0.10, 0, 0.006, 0.10)]:
        S(wb, "geom", type="box", pos=f"{BIN[0]+dx} {BIN[1]+dy} 0.03", size=f"{sx} {sy} 0.03", rgba="0.72 0.55 0.33 1", group="1")
    c = S(wb, "body", name="cube", pos=f"{CUBE[0]} {CUBE[1]} 0.02")
    S(c, "freejoint", name="cube_free")
    S(c, "geom", name="cube_g", type="box", size="0.02 0.02 0.02", mass="0.05", rgba="0.9 0.15 0.15 1", friction="1.5 0.05 0.001", condim="4", group="1")
    return ET.tostring(root, encoding="unicode")


def _ik(model, d, ctx, pos, iters=3):
    sid, qa, da = ctx["sid"], ctx["qadr"], ctx["dadr"]
    jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(model, d); mujoco.mj_comPos(model, d)
        R = d.site_xmat[sid].reshape(3, 3)
        e = np.concatenate([pos - d.site_xpos[sid], 0.5 * sum(np.cross(R[:, i], RD[:, i]) for i in range(3))])
        mujoco.mj_jacSite(model, d, jp, jr, sid)
        J = np.vstack([jp[:, da], jr[:, da]])
        Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
        q = d.qpos[qa].copy()
        dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.05 * (HOME - q))
        n = np.linalg.norm(dq)
        if n > 0.2: dq *= 0.2 / n
        d.qpos[qa] = np.clip(q + dq, ctx["lo"], ctx["hi"])
    return d.qpos[qa].copy()


def init_state(model, data, ctx):
    jids = [model.joint(f"joint{i}").id for i in range(1, 8)]
    ctx["qadr"] = np.array([model.jnt_qposadr[j] for j in jids])
    ctx["dadr"] = np.array([model.jnt_dofadr[j] for j in jids])
    ctx["lo"] = model.jnt_range[jids, 0]; ctx["hi"] = model.jnt_range[jids, 1]
    ctx["sid"] = model.site("ee_site").id
    ctx["arm"] = [model.actuator(f"actuator{i}").id for i in range(1, 8)]
    ctx["grip"] = model.actuator("actuator8").id
    ctx["cube"] = model.body("cube").id
    d = mujoco.MjData(model); d.qpos[ctx["qadr"]] = HOME
    ctx["start"] = np.array([0.40, 0.0, 0.35])
    q = _ik(model, d, ctx, ctx["start"], iters=150)
    ctx["d_ik"] = d
    data.qpos[ctx["qadr"]] = q
    data.qpos[ctx["qadr"][-1] + 1:ctx["qadr"][-1] + 3] = 0.04
    for k, a in enumerate(ctx["arm"]): data.ctrl[a] = q[k]
    data.ctrl[ctx["grip"]] = 255.0
    mujoco.mj_forward(model, data)
    ctx["z0"] = float(data.xpos[ctx["cube"]][2])
    ctx["lift"] = 0.0
    ctx["grasp_xy"] = None
    ctx["prev"] = ctx["start"].copy()
    ctx["seg"] = -1


def step_control(model, data, t, ctx):
    t0 = 0.0; i = len(PLAN) - 1; s = 1.0
    for k, (dur, _, _, _) in enumerate(PLAN):
        if t < t0 + dur:
            i = k; s = (t - t0) / dur; break
        t0 += dur
    dur, where, h, grip = PLAN[i]
    if i < 2:                                   # track the live cube pose until the grasp closes
        ctx["grasp_xy"] = data.xpos[ctx["cube"]][:2].copy()
    if i != ctx["seg"]:                         # entering a new segment: start from the previous goal
        if ctx["seg"] >= 0:
            pd, pw, ph, _ = PLAN[ctx["seg"]]
            pxy = ctx["grasp_xy"] if pw == "cube" else np.array(BIN)
            ctx["prev"] = np.array([pxy[0], pxy[1], ph])
        ctx["seg"] = i
    xy = ctx["grasp_xy"] if where == "cube" else np.array(BIN)
    goal = np.array([xy[0], xy[1], h])
    s = max(0.0, min(1.0, s)); s = s * s * (3 - 2 * s)
    q = _ik(model, ctx["d_ik"], ctx, ctx["prev"] + (goal - ctx["prev"]) * s)
    for k, a in enumerate(ctx["arm"]): data.ctrl[a] = q[k]
    data.ctrl[ctx["grip"]] = grip
    ctx["lift"] = max(ctx["lift"], float(data.xpos[ctx["cube"]][2]) - ctx["z0"])


def measure_outcome(model, data, ctx):
    x, y, z = data.xpos[ctx["cube"]]
    inside = abs(x - BIN[0]) < 0.09 and abs(y - BIN[1]) < 0.09 and z < 0.06
    return [
        {"id": "cube_lifted", "status": "pass" if ctx["lift"] > 0.08 else "fail", "explanation": f"Peak cube lift {ctx['lift']:.3f} m (threshold 0.08 m)."},
        {"id": "cube_in_bin", "status": "pass" if inside else "fail", "explanation": f"Cube final position ({x:.3f}, {y:.3f}, {z:.3f})."},
    ]
'''


def franka_zipper_bag_code_template() -> CodeWorldProgram:
    """The original zipper-bag demo. Its controller sets the zipper and the pen pose directly, so it fails
    `physics_actuators_only`. It is no longer offered as a built-in example (see `code_example_template`);
    it stays as the reference scene for state-write detection."""
    return CodeWorldProgram(
        name="Franka: Open zipper bag, insert pen & close",
        description="Code-native MuJoCo simulation of a Franka Panda arm on a clean workbench opening a sliding zipper bag, grasping a pen with closed-loop IK, placing it inside, and closing the zipper.",
        assumptions=[
            "Code-native MuJoCo simulation with zero prefilled block-to-tray assets.",
            "Zipper bag uses a rigid box housing and a sliding joint cover; deformable cloth is not simulated.",
            "Not actuator-only: the controller sets the zipper position and carries the pen by writing its pose, so the physics gate fails this scene.",
            "Editable directly in the Code tab or via follow-up chat with Claude Opus 5.5 / GPT-6 Astra.",
        ],
        embodiment="franka-freeform-v1",
        code=FRANKA_ZIPPER_BAG_CODE,
    )


def unitree_g1_humanoid_code_template() -> CodeWorldProgram:
    return CodeWorldProgram(
        name="Unitree G1 humanoid: wave and push a crate",
        description="Code-native MuJoCo simulation of the Unitree G1 humanoid waving with its right arm, then reaching over a workbench and pushing a crate along it with its left hand until the crate's live position shows it has moved 10 cm.",
        assumptions=[
            "Actuator-only: the controller writes nothing but data.ctrl; the crate moves only because the hand pushes it.",
            "Uses the MuJoCo Menagerie Unitree G1 model with the pelvis fixed at standing height; balance is not simulated.",
            "Editable directly in the Code tab or via follow-up chat.",
        ],
        embodiment="unitree-g1-humanoid-v1",
        code=UNITREE_G1_HUMANOID_CODE,
    )


def unitree_go2_quadruped_code_template() -> CodeWorldProgram:
    return CodeWorldProgram(
        name="Unitree Go2 quadruped arena",
        description="Code-native free-floating MuJoCo simulation of the 12-DoF Unitree Go2 quadruped performing a bow and diagonal-pair trotting gait in an obstacle arena.",
        assumptions=[
            "Uses official MuJoCo Menagerie Unitree Go2 meshes with real torque PD control.",
            "Editable directly in the Code tab or via follow-up chat.",
        ],
        embodiment="unitree-go2-quadruped-v1",
        code=UNITREE_GO2_QUADRUPED_CODE,
    )


def gantry_reach_code_template() -> CodeWorldProgram:
    return CodeWorldProgram(
        name="Gantry reach",
        description="Code-native MuJoCo simulation of a two-axis gantry that moves its tip over a free puck by reading the puck's live position and commanding two position actuators.",
        assumptions=[
            "Actuator-only: the controller writes nothing but data.ctrl and reads the live puck pose every physics step.",
            "The carriage geoms do not collide; the task is reaching over the puck, not touching it.",
            "Editable directly in the Code tab or via follow-up chat.",
        ],
        embodiment="code-world-v1",
        code=GANTRY_REACH_CODE,
    )


def franka_pick_place_code_template() -> CodeWorldProgram:
    return CodeWorldProgram(
        name="Franka pick and place",
        description="Code-native MuJoCo simulation of a Franka Panda arm grasping a free 4 cm cube with finger contact and placing it in a walled bin, reading the cube's live pose until the grasp closes.",
        assumptions=[
            "Actuator-only: the controller writes nothing but data.ctrl; the grasp is finger contact and friction, with no weld or state write.",
            "Joint targets come from inverse kinematics on a private MjData; the simulated state is never set at runtime.",
            "Uses the MuJoCo Menagerie Franka Panda model in simulation only; no sim-to-real claim is made.",
            "Editable directly in the Code tab or via follow-up chat.",
        ],
        embodiment="franka-freeform-v1",
        code=FRANKA_PICK_PLACE_CODE,
    )


def code_example_template(embodiment: str | None = None) -> CodeWorldProgram:
    """The built-in code example for an embodiment. Every one of them passes the physics gate.

    Franka embodiments get the pick-and-place scene (the zipper-bag demo writes simulator state and was
    taken out of this list), Go2 the quadruped arena, G1 the wave-and-push scene, and anything else the gantry.
    """
    if embodiment in ("franka-freeform-v1", "franka-panda-v1"):
        return franka_pick_place_code_template()
    if embodiment == "unitree-go2-quadruped-v1":
        return unitree_go2_quadruped_code_template()
    if embodiment == "unitree-g1-humanoid-v1":
        return unitree_g1_humanoid_code_template()
    return gantry_reach_code_template()
