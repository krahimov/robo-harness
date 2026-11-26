"""Tests for the physics gate: simulator-state writes and shapes passing into each other.

The scenes are small synthetic MJCF models. Tests named `test_gate_*` go the
whole way through `compile_code_world` (preview, audit rollout and overlap
replay in their sandbox subprocesses); the others call the measurement
functions directly on motion recorded in-process.
"""
from __future__ import annotations

import threading

import mujoco
import numpy as np
import pytest

from studio import physics_audit
from studio.authoring import AuthorCancelled
from studio.code_world import CodeWorldProgram, compile_code_world
from studio.physics_audit import (
    CHECK_ACTUATORS,
    CHECK_PENETRATION,
    audited_geoms,
    can_collide,
    classify_bodies,
    measure_penetration,
    penetration_outcome,
    physics_gate,
    writes_outcome,
)

# ---------------------------------------------------------------------------
# Scene pieces
# ---------------------------------------------------------------------------

GHOST_WALL = '<geom name="wall" type="box" pos="0.45 0 0.1" size="0.02 0.3 0.1" rgba="0.5 0.5 0.55 1" contype="0" conaffinity="0"/>'
SOLID_WALL = '<geom name="wall" type="box" pos="0.45 0 0.1" size="0.02 0.3 0.1" rgba="0.5 0.5 0.55 1"/>'
CRATE = '<body name="crate" pos="0.15 0 0.03"><freejoint name="crate_free"/><geom name="crate_g" type="box" size="0.03 0.03 0.03" rgba="0.2 0.6 0.9 1" mass="0.1"/></body>'
RAM_HEAD = '<geom name="ram_head" type="box" size="0.04 0.04 0.04" rgba="0.9 0.5 0.2 1" mass="1"/>'
BLOCK_MESH = (
    '<asset><mesh name="block" vertex="-0.04 -0.04 -0.04  0.04 -0.04 -0.04  -0.04 0.04 -0.04  0.04 0.04 -0.04  '
    '-0.04 -0.04 0.04  0.04 -0.04 0.04  -0.04 0.04 0.04  0.04 0.04 0.04"/></asset>'
)


def ram_xml(world: str = "", ram_geoms: str = RAM_HEAD, extra: str = "", asset: str = "", contact: str = "") -> str:
    """A ram on an actuated slide joint that travels along +x, 2 cm above the floor."""
    return f"""<mujoco model="unit">
  <option timestep="0.002"/>
  {asset}
  <worldbody>
    <light pos="0 -1 2"/>
    <camera name="overview" pos="0 -1.5 0.8" xyaxes="1 0 0 0 0.5 0.85"/>
    <geom name="floor" type="plane" size="2 2 0.05" rgba="0.3 0.3 0.3 1"/>
    {world}
    <body name="ram" pos="0 0 0.06">
      <joint name="ram_x" type="slide" axis="1 0 0" range="-0.1 0.7" damping="20"/>
      {ram_geoms}
    </body>
    {extra}
  </worldbody>
  {contact}
  <actuator><position name="push" joint="ram_x" kp="100" kv="20" ctrlrange="-0.1 0.7"/></actuator>
</mujoco>"""


def scene_code(xml: str, control: str = "data.ctrl[0] = min(TRAVEL, 0.25 * t)", travel: float = 0.3, measure: str = "") -> str:
    """A code scene around `xml` whose controller sends the ram to `travel` metres."""
    return f'''DURATION = 2.5
FREQUENCY = 25
TRAVEL = {travel}

def build_xml():
    return """{xml}"""

def init_state(model, data, ctx):
    mujoco.mj_forward(model, data)

def step_control(model, data, t, ctx):
    {control}

def measure_outcome(model, data, ctx):
    x = float(data.qpos[model.joint("ram_x").qposadr[0]])
    return [{{"id": "ram_advanced", "status": "pass" if x > 0.05 else "fail", "explanation": f"{{x:.3f}} m"}}{measure}]
'''


def gate(code: str) -> tuple[dict, dict[str, dict]]:
    _spec, _artifact, verification = compile_code_world(CodeWorldProgram(name="Unit scene", description="Physics gate unit scene.", code=code))
    return verification, {o["id"]: o for o in verification["outcomes"]}


def record(xml: str, control=None, seconds: float = 2.5, hz: int = 25) -> tuple[list[float], list[list[float]]]:
    """Simulate `xml` in-process and return the frame times and joint positions a preview would record."""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    substeps = int(round(1.0 / hz / model.opt.timestep))
    times, frames = [0.0], [data.qpos.copy().tolist()]
    for _ in range(int(seconds * hz)):
        for _ in range(substeps):
            if control is not None:
                control(model, data)
            mujoco.mj_step(model, data)
        times.append(float(data.time))
        frames.append(data.qpos.copy().tolist())
    return times, frames


def drive(travel: float):
    def control(model, data):
        data.ctrl[0] = min(travel, 0.25 * data.time)
    return control


# ---------------------------------------------------------------------------
# The four cases the gate exists for, end to end
# ---------------------------------------------------------------------------

def test_gate_clean_actuator_scene_passes_both_checks():
    verification, outcomes = gate(scene_code(ram_xml(extra=CRATE)))
    assert verification["status"] == "pass", verification["outcomes"]
    assert list(outcomes) == ["simulation_stable", "motion_executed", "ram_advanced", CHECK_ACTUATORS, CHECK_PENETRATION]
    assert outcomes[CHECK_ACTUATORS]["status"] == "pass" and "nothing but `data.ctrl`" in outcomes[CHECK_ACTUATORS]["explanation"]
    assert outcomes[CHECK_PENETRATION]["status"] == "pass"
    report = verification["physics"]
    assert report["writes"]["total_steps"] == 1240 and report["writes"]["steps"] == 0  # 62 frames of 20 physics steps
    assert report["penetration"]["bodies"] == {"robot": 1, "object": 1, "mechanism": 0, "static": 1}
    assert report["penetration"]["complete"] and report["penetration"]["frames_checked"] == report["penetration"]["frames"]
    # The crate really was pushed by contact: it ends ahead of where it started.
    assert verification["telemetry"]["free_body_displacements"]["crate"] > 0.1


def test_gate_controller_that_writes_qpos_fails():
    teleport = 'data.ctrl[0] = min(TRAVEL, 0.25 * t); data.qpos[model.joint("crate_free").qposadr[0]] = 0.15 + 0.1 * t'
    verification, outcomes = gate(scene_code(ram_xml(extra=CRATE), control=teleport, travel=0.0))
    assert verification["status"] == "fail"
    check = outcomes[CHECK_ACTUATORS]
    assert check["status"] == "fail"
    assert "`data.qpos`" in check["explanation"] and "`crate_free`" in check["explanation"] and "`crate`" in check["explanation"]
    assert "1239 of 1240 physics steps" in check["explanation"] and "only through `data.ctrl`" in check["explanation"]  # the write at t=0 changes nothing
    # The scene's own check is satisfied all the same; only the harness's check catches it.
    assert outcomes["motion_executed"]["status"] == "pass"


def test_gate_link_sweeping_through_a_wall_that_cannot_collide_fails_and_says_so():
    verification, outcomes = gate(scene_code(ram_xml(world=GHOST_WALL), travel=0.6))
    assert verification["status"] == "fail"
    assert outcomes[CHECK_ACTUATORS]["status"] == "pass"  # nothing was teleported; the wall just is not solid
    check = outcomes[CHECK_PENETRATION]
    assert check["status"] == "fail"
    assert "`ram_head`" in check["explanation"] and "`wall`" in check["explanation"]
    assert "cannot collide" in check["explanation"] and "contype=0 and conaffinity=0" in check["explanation"]
    worst = verification["physics"]["penetration"]["violations"][0]
    assert worst["kind"] == "robot_vs_static" and worst["can_collide"] is False and worst["depth_m"] > 0.03


def test_gate_same_sweep_against_a_solid_wall_passes():
    verification, outcomes = gate(scene_code(ram_xml(world=SOLID_WALL), travel=0.6))
    assert outcomes[CHECK_PENETRATION]["status"] == "pass", outcomes[CHECK_PENETRATION]
    assert verification["status"] == "pass"
    # The wall stopped the ram: its head is 4 cm deep, so it cannot be past the wall's near face at 0.43.
    assert verification["telemetry"]["max_joint_motion"] < 0.41


SUCTION_XML = """<mujoco model="suction">
  <option timestep="0.002"/>
  <worldbody>
    <light pos="0 -1 2"/>
    <camera name="overview" pos="0 -1.2 0.6" xyaxes="1 0 0 0 0.5 0.85"/>
    <geom name="floor" type="plane" size="1 1 0.05" rgba="0.3 0.3 0.3 1"/>
    <body name="arm" pos="0 0 0.30">
      <joint name="arm_z" type="slide" axis="0 0 1" range="-0.3 0.1" damping="10"/>
      <geom name="pad" type="cylinder" size="0.03 0.01" rgba="0.2 0.2 0.2 1" mass="0.3"/>
    </body>
    <body name="part" pos="0 0 0.02">
      <freejoint name="part_free"/>
      <geom name="part_g" type="box" size="0.03 0.03 0.02" rgba="0.9 0.3 0.2 1" mass="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <position name="lift" joint="arm_z" kp="300" kv="40" ctrlrange="-0.3 0.1"/>
    <adhesion name="suction" body="arm" ctrlrange="0 1" gain="15"/>
  </actuator>
</mujoco>"""

SUCTION_CODE = f'''DURATION = 3.0
FREQUENCY = 25

def build_xml():
    return """{SUCTION_XML}"""

def init_state(model, data, ctx):
    mujoco.mj_forward(model, data)
    ctx["part"] = model.body("part").id
    ctx["z0"] = float(data.xpos[ctx["part"]][2])

def step_control(model, data, t, ctx):
    if t < 0.9:                                  # track the live part pose until suction switches on
        ctx["down"] = float(data.xpos[ctx["part"]][2]) + 0.02 - 0.292   # pad face 2 mm into the part's top
    down = ctx["down"]
    data.ctrl[0] = down * min(1.0, t / 0.8) if t < 1.4 else down * (1.0 - min(1.0, (t - 1.4) / 1.0))
    data.ctrl[1] = 1.0 if t > 0.9 else 0.0

def measure_outcome(model, data, ctx):
    lift = float(data.xpos[ctx["part"]][2]) - ctx["z0"]
    return [{{"id": "part_lifted", "status": "pass" if lift > 0.15 else "fail", "explanation": f"{{lift:.3f}} m"}}]
'''


def test_gate_object_held_by_adhesion_contact_passes():
    verification, outcomes = gate(SUCTION_CODE)
    assert outcomes["part_lifted"]["status"] == "pass", outcomes["part_lifted"]
    assert outcomes[CHECK_ACTUATORS]["status"] == "pass", outcomes[CHECK_ACTUATORS]
    assert outcomes[CHECK_PENETRATION]["status"] == "pass", outcomes[CHECK_PENETRATION]
    assert verification["status"] == "pass"
    # The pad and the part were compared (robot against object) and were never forced into each other.
    assert verification["physics"]["penetration"]["bodies"]["robot"] == 1
    assert verification["physics"]["penetration"]["violation_count"] == 0


@pytest.mark.parametrize("write, expected", [
    ("data.mocap_pos[0] = [0.2 * t, 0.3, 0.2]", "mocap poses"),
    ("data.eq_active[0] = 1 if t > 0.5 else 0", "`data.eq_active`"),
    ("data.xfrc_applied[model.body('crate').id, 0] = 2.0", "applied forces"),
])
def test_gate_other_state_writes_fail(write, expected):
    extra = CRATE + '<body name="handle" mocap="true" pos="0 0.3 0.2"><geom name="handle_g" type="sphere" size="0.02" rgba="1 1 0 1" contype="0" conaffinity="0"/></body>'
    xml = ram_xml(extra=extra).replace("<actuator>", '<equality><weld name="grab" body1="ram" body2="crate" active="false"/></equality>\n  <actuator>')
    _verification, outcomes = gate(scene_code(xml, control=f"data.ctrl[0] = min(TRAVEL, 0.25 * t); {write}", travel=0.05))
    assert outcomes[CHECK_ACTUATORS]["status"] == "fail"
    assert expected in outcomes[CHECK_ACTUATORS]["explanation"]


def test_gate_judge_that_edits_state_and_controller_that_edits_the_model_fail():
    judge = scene_code(ram_xml(extra=CRATE)).replace(
        'x = float(data.qpos[model.joint("ram_x").qposadr[0]])',
        'data.qpos[model.joint("ram_x").qposadr[0]] = 0.5\n    x = float(data.qpos[model.joint("ram_x").qposadr[0]])',
    )
    _verification, outcomes = gate(judge)
    assert outcomes[CHECK_ACTUATORS]["status"] == "fail" and "`measure_outcome` changed simulator state" in outcomes[CHECK_ACTUATORS]["explanation"]
    model_edit = scene_code(ram_xml(extra=CRATE), control="data.ctrl[0] = min(TRAVEL, 0.25 * t); model.opt.gravity[2] = 0.0 if t > 1.0 else -9.81")
    _verification, outcomes = gate(model_edit)
    assert outcomes[CHECK_ACTUATORS]["status"] == "fail" and "`model.*` field changed" in outcomes[CHECK_ACTUATORS]["explanation"]


# ---------------------------------------------------------------------------
# An audit that cannot run is unknown, never pass
# ---------------------------------------------------------------------------

def test_gate_audits_a_scene_with_more_actuators_than_a_vector_policy_can_drive():
    """Humanoids with hands have more than 64 actuators. The size limit belongs to the student, not to the audit."""
    joints = "".join(f'<body name="b{i}" pos="{0.1 * i} 1 0.1"><joint name="j{i}" type="slide" axis="0 0 1" damping="5"/><geom type="sphere" size="0.02" rgba="1 0 0 1" mass="0.1"/></body>' for i in range(66))
    motors = "".join(f'<motor name="m{i}" joint="j{i}"/>' for i in range(66))
    xml = ram_xml(extra=joints).replace("</actuator>", motors + "</actuator>")
    verification, outcomes = gate(scene_code(xml))
    assert outcomes[CHECK_ACTUATORS]["status"] == "pass", outcomes[CHECK_ACTUATORS]
    assert "changed nothing but `data.ctrl`" in outcomes[CHECK_ACTUATORS]["explanation"]
    assert outcomes[CHECK_PENETRATION]["status"] == "pass"
    # The same scene with a state write is caught, not waved through as too large to check.
    cheat = scene_code(xml, control="data.ctrl[0] = min(TRAVEL, 0.25 * t); data.qpos[3] = 0.05")
    _verification, cheat_outcomes = gate(cheat)
    assert cheat_outcomes[CHECK_ACTUATORS]["status"] == "fail"


def test_gate_reports_unknown_when_either_audit_times_out(monkeypatch):
    code = scene_code(ram_xml(extra=CRATE))
    monkeypatch.setattr(physics_audit, "GEOMETRY_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(physics_audit, "WRITES_TIMEOUT_SECONDS", 0.001)
    verification, outcomes = gate(code)
    assert outcomes[CHECK_PENETRATION]["status"] == "unknown" and "did not finish within 0 seconds" in outcomes[CHECK_PENETRATION]["explanation"]
    assert outcomes[CHECK_ACTUATORS]["status"] == "unknown" and "timeout" in outcomes[CHECK_ACTUATORS]["explanation"]
    assert verification["status"] == "needs_review"
    assert outcomes["ram_advanced"]["status"] == "pass"  # the scene itself was fine


def test_gate_stops_with_the_job_and_never_reports_pass_for_a_stopped_audit():
    program = CodeWorldProgram(name="Unit scene", description="Physics gate unit scene.", code=scene_code(ram_xml(extra=CRATE)))
    _spec, artifact, _verification = compile_code_world(program)
    cancelled = threading.Event()
    cancelled.set()
    outcomes, report = physics_gate(program.code, "code-world-v1", artifact["xml"], artifact["frames"], event=cancelled)
    assert [o["status"] for o in outcomes] == ["unknown", "unknown"]
    assert report["writes"]["ok"] is False and report["penetration"]["ok"] is False
    with pytest.raises(AuthorCancelled):
        compile_code_world(program, event=cancelled)


def test_deadline_turns_a_slow_audit_into_unknown_with_the_reason():
    program = CodeWorldProgram(name="Unit scene", description="Physics gate unit scene.", code=scene_code(ram_xml(extra=CRATE)))
    _spec, artifact, _verification = compile_code_world(program)
    outcomes, _report = physics_gate(program.code, "code-world-v1", artifact["xml"], artifact["frames"], deadline_s=0.0)
    assert [o["status"] for o in outcomes] == ["unknown", "unknown"]
    assert all("did not finish within 0 seconds" in o["explanation"] for o in outcomes)


def test_outcomes_for_failed_or_partial_reports_are_unknown():
    assert writes_outcome({"ok": False, "error": "crash: boom"})["status"] == "unknown"
    assert penetration_outcome({"ok": False, "error": "no frames"})["status"] == "unknown"
    stopped = {"ok": True, "detected": False, "steps": 0, "total_steps": 400, "first_t": None, "channels": [], "joints": [], "bodies": [],
               "model_mutated": False, "judge_mutated_state": False, "stopped_early": "Simulation diverged (NaN/Inf) at t=0.800s."}
    early = writes_outcome(stopped)
    assert early["status"] == "unknown" and "stopped early" in early["explanation"] and "diverged" in early["explanation"]
    times, frames = record(ram_xml(world=SOLID_WALL), drive(0.3))
    partial = measure_penetration(ram_xml(world=SOLID_WALL), times, frames, budget_s=0.0)
    assert partial["ok"] and not partial["complete"] and partial["frames_checked"] == 1
    out = penetration_outcome(partial)
    assert out["status"] == "unknown" and "ran out of time after 1 of" in out["explanation"]
    assert measure_penetration("<mujoco><worldbody/></mujoco>", [0.0], [[1.0, 2.0]])["ok"] is False
    assert measure_penetration("not xml", [0.0], [[]])["ok"] is False


# ---------------------------------------------------------------------------
# The overlap measurement
# ---------------------------------------------------------------------------

def test_a_brief_impact_is_allowed_and_resting_deep_in_a_surface_is_not():
    drop = """<mujoco><option timestep="0.002"/><worldbody>
      <geom name="floor" type="plane" size="2 2 0.05" rgba="0.3 0.3 0.3 1"/>
      <body name="box" pos="0 0 0.625"><freejoint/><geom name="box_g" type="box" size="0.025 0.025 0.025" rgba="1 0 0 1" mass="0.2"/></body>
    </worldbody></mujoco>"""
    times, frames = record(drop, seconds=1.5, hz=100)
    report = measure_penetration(drop, times, frames)
    assert report["violation_count"] == 0 and report["complete"]
    assert 0.015 < report["max_brief_m"] < 0.03  # measured: about 2.2 cm for under 0.04 s
    out = penetration_outcome(report)
    assert out["status"] == "pass" and "Brief impact overlap" in out["explanation"]
    # The same recording with no allowance for impacts is a violation, so the allowance is what passes it.
    strict = measure_penetration(drop, times, frames, sustain_s=0.0)
    assert strict["violation_count"] == 1 and strict["violations"][0]["can_collide"] is True

    # An extremely soft contact leaves the box resting deep inside the floor for good: that fails.
    soft = drop.replace('<geom name="floor" type="plane"', '<geom name="floor" type="plane" solref="0.5 1"').replace('pos="0 0 0.625"', 'pos="0 0 0.03"')
    times, frames = record(soft, seconds=2.0)
    resting = measure_penetration(soft, times, frames)
    assert resting["violation_count"] == 1
    worst = resting["violations"][0]
    assert worst["can_collide"] and worst["longest_s"] > 0.5 and worst["depth_m"] > 0.015
    assert "although the engine can collide these two" in penetration_outcome(resting)["explanation"]


def test_first_frame_overlap_is_the_reference_and_same_tree_pairs_are_skipped():
    # The ram starts 3 cm inside a ghost block and only moves away from it: nothing got deeper, so nothing fails.
    embedded = ram_xml(world='<geom name="block" type="box" pos="-0.05 0 0.06" size="0.04 0.04 0.04" rgba="0.4 0.4 0.4 1" contype="0" conaffinity="0"/>')
    times, frames = record(embedded, drive(0.3))
    assert measure_penetration(embedded, times, frames)["violation_count"] == 0
    # A robot is not compared with its own fixed base, however far a link folds into it.
    arm = """<mujoco><option timestep="0.002"/><worldbody>
      <body name="base" pos="0 0 0.1">
        <geom name="base_g" type="box" size="0.1 0.1 0.1" rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/>
        <body name="slider" pos="0.3 0 0">
          <joint name="ram_x" type="slide" axis="1 0 0" range="-0.4 0.4" damping="20"/>
          <geom name="slider_g" type="box" size="0.05 0.05 0.05" rgba="0.9 0.5 0.2 1" mass="1" contype="0" conaffinity="0"/>
        </body>
      </body>
    </worldbody><actuator><position name="push" joint="ram_x" kp="100" kv="20" ctrlrange="-0.4 0.4"/></actuator></mujoco>"""
    model = mujoco.MjModel.from_xml_string(arm)
    assert classify_bodies(model) == ["static", "robot", "robot"]
    times, frames = record(arm, lambda m, d: d.ctrl.__setitem__(0, -0.3))
    report = measure_penetration(arm, times, frames)
    assert report["pairs"] == 0 and report["violation_count"] == 0
    assert "No robot or object shapes" in penetration_outcome(report)["explanation"]


def test_translucent_marker_is_ignored_and_an_opaque_ghost_is_not():
    marker = ram_xml(world=GHOST_WALL.replace("0.5 0.5 0.55 1", "0.2 0.9 0.3 0.3"))
    times, frames = record(marker, drive(0.6))
    report = measure_penetration(marker, times, frames)
    assert report["skipped_geoms"]["markers"] == 1 and report["violation_count"] == 0
    opaque = ram_xml(world=GHOST_WALL)
    times, frames = record(opaque, drive(0.6))
    report = measure_penetration(opaque, times, frames)
    assert report["skipped_geoms"]["markers"] == 0 and report["violation_count"] == 1
    assert report["violations"][0]["longest_s"] > 0.2 and report["violations"][0]["frames_over"] >= 5  # until the ram is out the far side


def test_objects_are_checked_against_the_environment_and_each_other():
    # The ram pushes the crate through a ghost wall: the crate is an object passing into the environment.
    xml = ram_xml(world=GHOST_WALL, extra=CRATE)
    times, frames = record(xml, drive(0.45))
    report = measure_penetration(xml, times, frames)
    kinds = {v["kind"] for v in report["violations"]}
    assert "object_vs_static" in kinds
    pair = next(v for v in report["violations"] if v["kind"] == "object_vs_static")
    assert (pair["a"], pair["b"]) == ("crate_g", "wall") and pair["label"] == "object into the environment"
    # Two free boxes that cannot collide with each other fall into the same spot.
    stack = """<mujoco><option timestep="0.002"/><worldbody>
      <geom name="floor" type="plane" size="2 2 0.05" rgba="0.3 0.3 0.3 1"/>
      <body name="lower" pos="0 0 0.03"><freejoint/><geom name="lower_g" type="box" size="0.03 0.03 0.03" rgba="1 0 0 1" contype="1" conaffinity="1"/></body>
      <body name="upper" pos="0 0 0.12"><freejoint/><geom name="upper_g" type="box" size="0.03 0.03 0.03" rgba="0 0 1 1" contype="2" conaffinity="1"/></body>
    </worldbody></mujoco>"""
    times, frames = record(stack, seconds=1.5)
    report = measure_penetration(stack, times, frames)
    assert report["violation_count"] == 0  # masks 1/1 and 2/1 do collide: the upper box lands on the lower one
    ghosted = stack.replace('contype="2" conaffinity="1"', 'contype="2" conaffinity="2"').replace(
        '<geom name="floor" type="plane"', '<geom name="floor" type="plane" contype="3" conaffinity="3"')
    times, frames = record(ghosted, seconds=1.5)
    report = measure_penetration(ghosted, times, frames)
    worst = report["violations"][0]
    assert worst["kind"] == "object_vs_object" and worst["can_collide"] is False
    assert worst["why_not"] == "their contype/conaffinity masks do not match"


def test_can_collide_reads_masks_excludes_pairs_and_the_global_switch():
    def ids(xml):
        model = mujoco.MjModel.from_xml_string(xml)
        return model, model.geom("ram_head").id, model.geom("wall").id

    model, ram, wall = ids(ram_xml(world=SOLID_WALL))
    assert can_collide(model, ram, wall) == (True, True, None)
    model, ram, wall = ids(ram_xml(world=GHOST_WALL))
    assert can_collide(model, ram, wall) == (False, False, "`wall` has contype=0 and conaffinity=0")
    # An exclude only applies between two non-world bodies, so put the wall on a body of its own.
    wall_body = '<body name="wall_body"><geom name="wall" type="box" pos="0.45 0 0.1" size="0.02 0.3 0.1" rgba="0.5 0.5 0.55 1"/></body>'
    model, ram, wall = ids(ram_xml(world=wall_body, contact='<contact><exclude body1="wall_body" body2="ram"/></contact>'))
    assert can_collide(model, ram, wall) == (False, False, "a `<contact><exclude>` removes this body pair")
    # An explicit contact pair overrides masks that would not match.
    model, ram, wall = ids(ram_xml(world=GHOST_WALL, contact='<contact><pair geom1="ram_head" geom2="wall"/></contact>'))
    assert can_collide(model, ram, wall) == (True, True, None)
    model, ram, wall = ids(ram_xml(world=SOLID_WALL).replace('<option timestep="0.002"/>', '<option timestep="0.002"><flag contact="disable"/></option>'))
    collidable, _direct, why = can_collide(model, ram, wall)
    assert collidable is False and "contacts are switched off for the whole model" in why


def test_visual_mesh_is_measured_by_collision_geoms_only_when_they_are_as_large():
    visual = '<geom name="ram_visual" type="mesh" mesh="block" rgba="0.9 0.5 0.2 1" group="2" contype="0" conaffinity="0" mass="1"/>'
    faithful = ram_xml(world=SOLID_WALL, asset=BLOCK_MESH, ram_geoms=visual + '<geom name="ram_collision" type="box" size="0.04 0.04 0.04" group="3" mass="0"/>')
    model = mujoco.MjModel.from_xml_string(faithful)
    geoms, skipped = audited_geoms(model)
    assert model.geom("ram_collision").id in geoms and model.geom("ram_visual").id not in geoms
    assert skipped["meshes_measured_by_collision_geoms"] == 1 and skipped["meshes_measured_as_hull"] == 0
    times, frames = record(faithful, drive(0.6))
    assert measure_penetration(faithful, times, frames)["violation_count"] == 0  # the collision box stops at the wall

    # Collisions stripped down to one small sphere at the back of the ram: the shown mesh goes through the wall.
    decoy = ram_xml(world=SOLID_WALL, asset=BLOCK_MESH, ram_geoms=visual + '<geom name="ram_collision" type="sphere" pos="-0.03 0 0" size="0.005" group="3" mass="0"/>')
    model = mujoco.MjModel.from_xml_string(decoy)
    geoms, skipped = audited_geoms(model)
    assert model.geom("ram_visual").id in geoms and model.geom("ram_collision").id not in geoms
    assert skipped["meshes_measured_as_hull"] == 1
    times, frames = record(decoy, drive(0.6))
    report = measure_penetration(decoy, times, frames)
    worst = report["violations"][0]
    assert (worst["a"], worst["b"]) == ("ram_visual", "wall") and worst["depth_m"] > 0.03
    assert worst["can_collide"] is True and worst["collides_directly"] is False
    assert "smaller than what is shown" in penetration_outcome(report)["explanation"]

    # No collision geom at all on the ram: nothing can stop it, and the message says which shape is the ghost.
    bare = ram_xml(world=SOLID_WALL, asset=BLOCK_MESH, ram_geoms=visual)
    times, frames = record(bare, drive(0.6))
    worst = measure_penetration(bare, times, frames)["violations"][0]
    assert worst["can_collide"] is False and worst["why_not"] == "`ram_visual` has contype=0 and conaffinity=0"


def test_bodies_are_classified_by_actuation_free_joints_and_welds():
    xml = """<mujoco><worldbody>
      <geom name="floor" type="plane" size="1 1 0.05"/>
      <body name="pedestal"><geom type="box" size="0.1 0.1 0.1"/>
        <body name="link"><joint name="hinge" type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0.2 0.3 0 0.2" size="0.02"/>
          <body name="pad" pos="0.3 0 0.2"><geom type="sphere" size="0.02"/></body>
        </body>
      </body>
      <body name="cabinet" pos="1 0 0.2"><geom type="box" size="0.1 0.1 0.1"/>
        <body name="drawer"><joint type="slide" axis="1 0 0"/><geom type="box" size="0.05 0.05 0.05"/></body>
      </body>
      <body name="part" pos="0 1 0.1"><freejoint/><geom type="box" size="0.02 0.02 0.02"/>
        <body name="lid"><joint type="hinge" axis="0 1 0"/><geom type="box" size="0.02 0.02 0.002" pos="0 0 0.03"/></body>
      </body>
      <body name="walker" pos="0 -1 0.3"><freejoint/><geom type="box" size="0.1 0.05 0.05"/>
        <body name="leg"><joint name="knee" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/></body>
      </body>
      <body name="target" mocap="true" pos="0 0 1"><geom type="sphere" size="0.02" contype="0" conaffinity="0"/></body>
    </worldbody>
    <actuator><motor joint="hinge"/><adhesion body="pad" ctrlrange="0 1" gain="10"/><motor joint="knee"/></actuator></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    kinds = dict(zip([model.body(b).name for b in range(model.nbody)], classify_bodies(model)))
    assert kinds == {
        "world": "static", "pedestal": "robot", "link": "robot", "pad": "robot",
        "cabinet": "static", "drawer": "mechanism", "part": "object", "lid": "object",
        "walker": "robot", "leg": "robot", "target": "static",
    }
    # Without actuators nothing is a robot: the same arm is a passive mechanism.
    passive = mujoco.MjModel.from_xml_string(xml[:xml.index("<actuator>")] + "</mujoco>")
    kinds = dict(zip([passive.body(b).name for b in range(passive.nbody)], classify_bodies(passive)))
    assert kinds["link"] == "mechanism" and kinds["pedestal"] == "static" and kinds["walker"] == "object"


def test_replay_cost_is_bounded_by_the_broad_phase():
    # 40 static boxes far from the ram's path cost no exact distance queries at all.
    clutter = "".join(f'<geom name="c{i}" type="box" pos="{0.2 * (i % 8) - 0.7} {1.0 + 0.2 * (i // 8)} 0.1" size="0.05 0.05 0.1" rgba="0.6 0.6 0.6 1"/>' for i in range(40))
    xml = ram_xml(world=clutter, extra=CRATE)
    times, frames = record(xml, drive(0.3))
    report = measure_penetration(xml, times, frames)
    assert report["pairs"] >= 80 and report["complete"]
    assert report["narrowphase_calls"] < 200 and report["seconds"] < 2.0


def test_frames_with_the_wrong_joint_count_are_not_replayed():
    xml = ram_xml(world=SOLID_WALL)
    times, frames = record(xml, drive(0.3))
    report = measure_penetration(xml, times + [9.0], frames + [[0.0, 1.0, 2.0]])
    assert report["ok"] and report["frames"] == len(frames)
    assert np.isclose(report["checked_until_t"], times[-1])
