"""Tests for the Code-Native MuJoCo World + Controller Engine."""
from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from studio import code_world, main, storage
from studio.authoring import AuthorCancelled
from studio.claude_provider import CLAUDE_MODEL, author_scene_claude
from studio.code_world import (
    CODE_WORLD_AUTHORING_RULES,
    CODE_WORLD_INSTRUCTIONS,
    CODE_WORLD_PHYSICS_GATE,
    HARNESS_CHECK_IDS,
    CodeWorldProgram,
    code_example_template,
    compile_code_world,
    franka_pick_place_code_template,
    franka_zipper_bag_code_template,
    gantry_reach_code_template,
    unitree_g1_humanoid_code_template,
    unitree_go2_quadruped_code_template,
)
from studio.general_world import general_embodiment_available


@pytest.fixture
def studio_client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    with TestClient(main.app) as client:
        yield client


def test_sandbox_blocks_disallowed_imports_and_builtins():
    bad_import = CodeWorldProgram(
        name="Bad import",
        description="Should fail AST check.",
        code="import os\ndef build_xml():\n    return '<mujoco/>'\n",
    )
    with pytest.raises(ValueError, match="not allowed"):
        compile_code_world(bad_import)

    bad_open = CodeWorldProgram(
        name="Bad builtin",
        description="Should fail AST check.",
        code="def build_xml():\n    open('/etc/passwd')\n    return '<mujoco/>'\n",
    )
    with pytest.raises(ValueError, match="not allowed"):
        compile_code_world(bad_open)


def test_custom_dynamic_pendulum_code_runs_and_detects_motion():
    code = '''
DURATION = 2.0
FREQUENCY = 20

def build_xml():
    return """
    <mujoco model="pendulum">
      <compiler angle="radian"/>
      <worldbody>
        <light pos="0 -2 3" dir="0 0.5 -1"/>
        <camera name="overview" pos="0 -2 1" xyaxes="1 0 0 0 0.3 0.95"/>
        <geom name="floor" type="plane" size="3 3 0.05" rgba="0.2 0.22 0.25 1"/>
        <body name="arm" pos="0 0 1.0">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom name="rod" type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" rgba="0.9 0.4 0.2 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
'''
    spec, artifact, verification = compile_code_world(CodeWorldProgram(
        name="Swinging pendulum",
        description="Free-swinging custom MJCF pendulum.",
        code=code,
    ))
    assert verification["status"] == "pass"
    assert len(artifact["frames"]) >= 30
    assert artifact["telemetry"]["max_body_motion"] > 0.1


def test_static_scene_fails_motion_check():
    code = '''
DURATION = 1.5
FREQUENCY = 20

def build_xml():
    return """
    <mujoco model="static_box">
      <worldbody>
        <camera name="overview" pos="0 -2 1" xyaxes="1 0 0 0 0.3 0.95"/>
        <geom name="floor" type="plane" size="3 3 0.05" rgba="0.2 0.2 0.2 1"/>
        <geom name="box" type="box" pos="0 0 0.1" size="0.1 0.1 0.1" rgba="0.8 0.3 0.2 1"/>
      </worldbody>
    </mujoco>
    """
'''
    _spec, _artifact, verification = compile_code_world(CodeWorldProgram(
        name="Static box",
        description="Should flag static motion.",
        code=code,
    ))
    outcomes = {o["id"]: o["status"] for o in verification["outcomes"]}
    assert outcomes["motion_executed"] == "fail"


@pytest.mark.skipif(not general_embodiment_available("franka-freeform-v1"), reason="Franka Panda assets not installed")
def test_franka_zipper_bag_template_passes_its_own_checks_and_fails_the_physics_gate():
    # The zipper demo sets the zipper position and carries the pen by writing its pose. Its own checks
    # cannot see that; the harness's check can, so the scene no longer verifies.
    prog = franka_zipper_bag_code_template()
    spec, artifact, verification = compile_code_world(prog)
    outcomes = {o["id"]: o for o in verification["outcomes"]}
    assert outcomes["zipper_opened"]["status"] == "pass"
    assert outcomes["pen_inside_bag"]["status"] == "pass"
    assert outcomes["zipper_closed"]["status"] == "pass"
    writes = outcomes["physics_actuators_only"]
    assert writes["status"] == "fail"
    assert "`data.qpos`" in writes["explanation"] and "`zipper_joint`" in writes["explanation"] and "`pen`" in writes["explanation"]
    assert outcomes["physics_no_penetration"]["status"] == "pass"
    assert verification["status"] == "fail"
    assert len(artifact["mesh_library"]) > 0
    assert "block" not in {g["name"] for g in artifact["frames"][0]["geoms"]}


@pytest.mark.skipif(not general_embodiment_available("unitree-g1-humanoid-v1"), reason="Unitree G1 assets not installed")
def test_unitree_g1_humanoid_code_template_waves_and_pushes_a_crate_by_contact():
    prog = unitree_g1_humanoid_code_template()
    spec, artifact, verification = compile_code_world(prog)
    assert verification["status"] == "pass", verification["outcomes"]
    outcomes = {o["id"]: o["status"] for o in verification["outcomes"]}
    assert outcomes == {
        "simulation_stable": "pass", "motion_executed": "pass", "hand_waved": "pass", "crate_pushed": "pass",
        "crate_on_bench": "pass", "physics_actuators_only": "pass", "physics_no_penetration": "pass",
    }
    assert len(artifact["mesh_library"]) >= 20
    # The crate moved because the hand pushed it; the canister nobody touches stayed put.
    moved = artifact["telemetry"]["free_body_displacements"]
    assert moved["orange_crate"] > 0.08 and moved["teal_canister"] < 0.01
    assert "data.qpos[" not in prog.code.split("def step_control")[1]


@pytest.mark.skipif(not general_embodiment_available("unitree-go2-quadruped-v1"), reason="Unitree Go2 assets not installed")
def test_unitree_go2_quadruped_code_template_trots_upright():
    prog = unitree_go2_quadruped_code_template()
    spec, artifact, verification = compile_code_world(prog)
    assert verification["status"] == "pass", verification
    outcomes = {o["id"]: o["status"] for o in verification["outcomes"]}
    assert outcomes["quadruped_upright"] == "pass"
    assert outcomes["physics_actuators_only"] == "pass" and outcomes["physics_no_penetration"] == "pass"


def test_built_in_code_examples_are_the_ones_that_pass_the_gate():
    assert code_example_template("franka-freeform-v1").name == "Franka pick and place"
    assert code_example_template("franka-panda-v1").name == "Franka pick and place"
    assert code_example_template("unitree-go2-quadruped-v1").name == "Unitree Go2 quadruped arena"
    assert code_example_template("unitree-g1-humanoid-v1").name == "Unitree G1 humanoid: wave and push a crate"
    assert code_example_template("code-world-v1").name == "Gantry reach"
    assert code_example_template(None).name == "Gantry reach"
    # The zipper demo is still importable, and says of itself that it does not pass.
    assert any("physics gate fails this scene" in line for line in franka_zipper_bag_code_template().assumptions)


def test_api_code_template_and_manual_run_code_revision(studio_client):
    res = studio_client.post("/api/scenes/template?embodiment=franka-freeform-v1&builder=code")
    assert res.status_code == 201
    scene = res.json()
    assert scene["builder"] == "code"
    assert scene["status"] == "ready"
    assert "def build_xml" in scene["spec"]["code"]
    # The Franka example is the actuator-only pick and place, and it passes the gate it is verified with.
    assert scene["name"] == "Franka pick and place" and scene["verification"]["status"] == "pass"
    ids = [o["id"] for o in scene["verification"]["outcomes"]]
    assert ids[-2:] == ["physics_actuators_only", "physics_no_penetration"]
    assert [r["id"] for r in scene["task"]["requirements"]] == ids

    # Edit code via /run-code endpoint
    custom_code = '''
DURATION = 1.5
FREQUENCY = 20

def build_xml():
    return """
    <mujoco model="edited">
      <worldbody>
        <camera name="overview" pos="0 -2 1" xyaxes="1 0 0 0 0.3 0.95"/>
        <geom name="floor" type="plane" size="3 3 0.05" rgba="0.2 0.2 0.2 1"/>
        <body name="ball" pos="0 0 0.8">
          <freejoint/>
          <geom name="ball_g" type="sphere" size="0.1" rgba="0.3 0.7 0.9 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
'''
    rev = studio_client.post(f"/api/scenes/{scene['id']}/run-code", json={"code": custom_code})
    assert rev.status_code == 201
    child = rev.json()
    assert child["parent_id"] == scene["id"]
    assert child["builder"] == "code"
    assert child["verification"]["status"] == "pass"

    # A manual edit that teleports the ball runs, is saved, and is marked failed by the gate.
    cheat = custom_code + """
def step_control(model, data, t, ctx):
    data.qpos[2] = 0.8
"""
    rev = studio_client.post(f"/api/scenes/{scene['id']}/run-code", json={"code": cheat})
    assert rev.status_code == 201
    verification = rev.json()["verification"]
    assert verification["status"] == "fail"
    assert {o["id"]: o["status"] for o in verification["outcomes"]}["physics_actuators_only"] == "fail"


def test_custom_check_ids_that_collide_are_renamed_not_shown_twice():
    code = '''
DURATION = 1.5
FREQUENCY = 20

def build_xml():
    return """<mujoco><worldbody>
      <geom name="floor" type="plane" size="2 2 0.05" rgba="0.2 0.2 0.2 1"/>
      <body name="ball" pos="0 0 0.5"><freejoint/><geom name="ball_g" type="sphere" size="0.1" rgba="0.3 0.7 0.9 1"/></body>
    </worldbody></mujoco>"""

def measure_outcome(model, data, ctx):
    return [
        {"id": "motion_executed", "status": "pass", "explanation": "author's own motion check"},
        {"id": "ball_landed", "status": "pass", "explanation": "first"},
        {"id": "ball_landed", "status": "fail", "explanation": "second"},
        {"id": "physics_no_penetration", "status": "pass", "explanation": "author's own claim"},
    ]
'''
    _spec, artifact, verification = compile_code_world(CodeWorldProgram(name="Duplicate ids", description="Colliding check ids.", code=code))
    outcomes = verification["outcomes"]
    ids = [o["id"] for o in outcomes]
    assert ids == [
        "simulation_stable", "motion_executed", "motion_executed#2", "ball_landed", "ball_landed#2",
        "physics_no_penetration#2", "physics_actuators_only", "physics_no_penetration",
    ]
    assert len(set(ids)) == len(ids)
    by_id = {o["id"]: o for o in outcomes}
    # The built-in checks keep their ids and their own measurements; the author's copies keep their verdicts under new ids.
    assert by_id["motion_executed"]["explanation"].startswith("Peak body motion")
    assert by_id["motion_executed#2"]["explanation"] == "author's own motion check" and by_id["motion_executed#2"]["renamed_from"] == "motion_executed"
    assert by_id["ball_landed#2"]["status"] == "fail" and by_id["ball_landed#2"]["renamed_from"] == "ball_landed"
    assert "renamed_from" not in by_id["ball_landed"]
    assert by_id["physics_no_penetration"]["explanation"] != "author's own claim"
    assert by_id["physics_no_penetration#2"]["renamed_from"] == "physics_no_penetration"
    assert verification["status"] == "fail"  # the author's failing duplicate still counts
    assert [r["id"] for r in artifact["task"]["requirements"]] == ids


def test_claude_direct_code_world_author_extracts_fenced_python_and_repairs():
    class FakeCodeClaudeSession:
        def __init__(self, folder, system_prompt, json_schema, *, model=CLAUDE_MODEL, effort="medium"):
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def run_text(self, prompt, event=None, progress=None):
            self.calls += 1
            if self.calls == 1:
                # First attempt is static so the loop must repair on attempt 2
                return (
                    "Built a box.\n```python\nDURATION=1.0\ndef build_xml():\n    return '<mujoco><worldbody><geom name=\"b\" type=\"box\" pos=\"0 0 0.1\" size=\"0.1 0.1 0.1\" rgba=\"1 0 0 1\"/></worldbody></mujoco>'\n```",
                    {"usage": {"input_tokens": 50, "output_tokens": 40}},
                )
            return (
                "Fixed with a falling sphere.\n```python\nDURATION=1.5\ndef build_xml():\n    return '<mujoco><worldbody><geom name=\"f\" type=\"plane\" size=\"2 2 0.05\" rgba=\"0.2 0.2 0.2 1\"/><body name=\"s\" pos=\"0 0 0.8\"><freejoint/><geom name=\"sg\" type=\"sphere\" size=\"0.1\" rgba=\"0.2 0.6 0.9 1\"/></body></worldbody></mujoco>'\n```",
                {"usage": {"input_tokens": 80, "output_tokens": 60}},
            )

    logs = []
    res = author_scene_claude(
        {"name": "Drop sphere", "prompt": "Drop a sphere", "image_ids": [], "embodiment": "code-world-v1"},
        None,
        logs.append,
        threading.Event(),
        session_factory=FakeCodeClaudeSession,
        program_model=CodeWorldProgram,
        compiler=compile_code_world,
        extra_instructions="Code-Native MuJoCo",
    )
    assert res["verification"]["status"] == "pass"
    assert res["builds"] == 2
    assert "Fixed with a falling sphere" in res["summary"]
    assert res["usage"] == {"input_tokens": 130, "output_tokens": 100}


def test_gantry_reach_template_previews_and_passes():
    prog = gantry_reach_code_template()
    assert prog.embodiment == "code-world-v1"
    spec, artifact, verification = compile_code_world(prog)
    assert verification["status"] == "pass", verification
    outcomes = {o["id"]: o["status"] for o in verification["outcomes"]}
    assert outcomes == {
        "simulation_stable": "pass", "motion_executed": "pass", "tip_over_target": "pass", "tip_settled": "pass",
        "physics_actuators_only": "pass", "physics_no_penetration": "pass",
    }
    assert verification["physics"]["writes"]["total_steps"] == 1500 and verification["physics"]["penetration"]["complete"]
    assert len(artifact["frames"]) == 76 and artifact["frequency"] == 25
    assert spec["code"] == prog.code


@pytest.mark.skipif(not general_embodiment_available("franka-freeform-v1"), reason="Franka Panda assets not installed")
def test_franka_pick_place_template_previews_and_passes():
    prog = franka_pick_place_code_template()
    assert prog.embodiment == "franka-freeform-v1"
    _spec, artifact, verification = compile_code_world(prog)
    assert verification["status"] == "pass", verification
    outcomes = {o["id"]: o["status"] for o in verification["outcomes"]}
    assert outcomes["cube_lifted"] == "pass" and outcomes["cube_in_bin"] == "pass"
    # The cube is held by finger contact alone, and the gate agrees: no state writes, no shapes forced together.
    assert outcomes["physics_actuators_only"] == "pass" and outcomes["physics_no_penetration"] == "pass"
    assert verification["physics"]["penetration"]["bodies"]["object"] == 1
    assert len(artifact["mesh_library"]) > 0


def test_instructions_ask_for_actuator_only_pose_reactive_controllers():
    assert len(CODE_WORLD_AUTHORING_RULES) == 5
    for rule in CODE_WORLD_AUTHORING_RULES:
        assert f"- {rule}\n" in CODE_WORLD_INSTRUCTIONS
    for phrase in (
        "change nothing except `data.ctrl`", "`data.qpos`", "`data.eq_active`", "`model.*`",
        "`init_state` may set the starting pose", "real finger contact", "Read the live pose of every task object",
        "Do not hard-code object positions", "`mujoco.mj_forward(model, data)` in `init_state`",
        "recorded from `data`, not from the controller's schedule",
        "do not reuse the harness's own: `simulation_stable`, `motion_executed`, `physics_actuators_only`, `physics_no_penetration`",
    ):
        assert phrase in CODE_WORLD_INSTRUCTIONS, phrase
    assert HARNESS_CHECK_IDS == ("simulation_stable", "motion_executed", "physics_actuators_only", "physics_no_penetration")
    # The original contract text is still there.
    assert CODE_WORLD_INSTRUCTIONS.startswith("You are the Code-Native MuJoCo World & Robotics Engineer")
    assert "NEVER produce a static scene!" in CODE_WORLD_INSTRUCTIONS


def test_instructions_describe_the_physics_gate_once_next_to_the_controller_rules():
    text = CODE_WORLD_INSTRUCTIONS
    for rule in CODE_WORLD_PHYSICS_GATE:
        assert text.count(f"- {rule}\n") == 1
    assert text.count("PHYSICS GATE") == 1 and text.index("CONTROLLER RULES") < text.index("PHYSICS GATE")
    for phrase in (
        "`physics_actuators_only` enforces the first controller rule", "`physics_no_penetration` replays the recorded motion",
        "more than 1.5 cm deeper", "0.1 s or longer", "Keep collision enabled", "straight down from above",
        "translucent non-colliding geoms (alpha below 0.5)", "`<adhesion>` actuator on the pad body",
        "the pad must reach the object first",
    ):
        assert phrase in text, phrase
    # Said once: the list of forbidden writes lives in the controller rule, the adhesion advice in the grasp rule.
    for once in ("`data.eq_active`", "mocap poses", "`<adhesion>`", "welds, equality toggles or pose writes"):
        assert text.count(once) == 1, once
    # What the author is told matches what the gate measures.
    from studio import physics_audit
    assert physics_audit.PENETRATION_LIMIT_M == 0.015 and physics_audit.SUSTAIN_SECONDS == 0.1 and physics_audit.MARKER_ALPHA == 0.5
    # A rotation target is a matrix; three of the gated benchmark's Opus runs lost their first build to passing a quaternion.
    assert "`target_rot` is a 3x3 rotation matrix" in text
    # No build count is promised here: each author transport states its own budget.
    assert "build 2 or 3" not in text


SLOW_PREVIEW_CODE = """
DURATION = 3.0
FREQUENCY = 25

def build_xml():
    return '<mujoco><worldbody><geom name="f" type="plane" size="2 2 0.05" rgba="0.2 0.2 0.2 1"/><body name="s" pos="0 0 0.8"><freejoint/><geom name="sg" type="sphere" size="0.1" rgba="0.2 0.6 0.9 1"/></body></worldbody></mujoco>'

def step_control(model, data, t, ctx):
    for _ in range(200000):
        pass
"""


def test_preview_timeout_and_cancel_still_stop_the_sandbox(monkeypatch):
    program = CodeWorldProgram(name="Slow", description="Busy controller.", code=SLOW_PREVIEW_CODE)

    monkeypatch.setattr(code_world, "EXEC_TIMEOUT_SECONDS", 0.5)
    with pytest.raises(ValueError, match="MuJoCo code simulation timed out after 30 seconds"):
        compile_code_world(program)
    monkeypatch.undo()

    event = threading.Event()
    timer = threading.Timer(0.5, event.set)
    timer.start()
    try:
        with pytest.raises(AuthorCancelled):
            compile_code_world(program, event=event)
    finally:
        timer.cancel()
    with pytest.raises(AuthorCancelled):
        compile_code_world(program, event=event)


# ---------------------------------------------------------------------------
# The robot's own camera
# ---------------------------------------------------------------------------

def test_robot_view_camera_is_added_once_to_a_known_robot_tree():
    import xml.etree.ElementTree as ET
    from studio import code_world_runner as runner
    root = ET.fromstring('<mujoco><worldbody><body name="link7"><body name="hand"/></body></worldbody></mujoco>')
    assert runner.add_robot_view_camera(root, "franka_emika_panda") is True
    cameras = [c for c in root.iter("camera")]
    assert [c.get("name") for c in cameras] == ["robot_view"] and cameras[0].get("fovy") == "75"
    assert next(b for b in root.iter("body") if b.get("name") == "hand").find("camera") is cameras[0]
    assert runner.add_robot_view_camera(root, "franka_emika_panda") is False          # already there
    assert runner.add_robot_view_camera(ET.fromstring("<mujoco><worldbody/></mujoco>"), "franka_emika_panda") is False
    assert runner.add_robot_view_camera(root, "a_robot_built_from_primitives") is False
    assert set(runner.ROBOT_VIEW_MOUNTS) == {"franka_emika_panda", "unitree_g1", "unitree_go2"}


@pytest.mark.skipif(not general_embodiment_available("franka-freeform-v1"), reason="Franka Panda assets not installed")
def test_franka_frames_carry_the_robot_view_pose_and_it_looks_at_the_cube():
    import numpy as np
    _spec, artifact, verification = compile_code_world(franka_pick_place_code_template())
    assert verification["status"] == "pass", verification
    frames = artifact["frames"]
    first, mid = frames[0]["cameras"]["robot_view"], frames[len(frames) // 4]["cameras"]["robot_view"]
    assert first["fovy"] == 75.0 and len(first["position"]) == 3 and len(first["matrix"]) == 9
    assert first["position"] != mid["position"]                       # it rides on the wrist
    # A quarter of the way in the hand is over the cube: the cube is in front of the camera, near the image centre.
    cube = np.array(frames[len(frames) // 4]["objects"]["cube"]["position"])
    to_cube = (cube - np.array(mid["position"])) @ np.array(mid["matrix"]).reshape(3, 3)      # in the camera frame
    assert to_cube[2] < -0.02                                          # a MuJoCo camera looks along its own -z
    assert abs(to_cube[0] / to_cube[2]) < 0.5 and abs(to_cube[1] / to_cube[2]) < 0.6


def test_instructions_tell_authors_about_the_robot_view_camera():
    from studio.code_world import CODE_WORLD_ROBOT_VIEW
    for rule in CODE_WORLD_ROBOT_VIEW:
        assert f"- {rule}\n" in CODE_WORLD_INSTRUCTIONS
    assert "camera named `robot_view`" in CODE_WORLD_INSTRUCTIONS and "ROBOT VIEW (the robot's own camera)" in CODE_WORLD_INSTRUCTIONS
