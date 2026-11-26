"""System 2 + System 1 hybrid supervisor and articulated MuJoCo fixtures."""
from __future__ import annotations

import json
import math
from collections import deque

import mujoco
import numpy as np
import pytest
from pydantic import ValidationError

from studio.adapters import hybrid_v2, policy_v2
from studio.adapters.hybrid_v2 import HybridV2Model
from studio.adapters.simulation import Simulator
from studio.articulated import (
    ArticulatedFixture,
    OrientedCollider,
    articulated_fixture_xml,
    euler_xyz_to_quat,
    inject_articulated_xml,
    measure_joint_state,
    oriented_collider_xml,
)
from studio.schemas import Scene, Waypoint, task_for_scene

BASE_XML = (
    '<mujoco><option timestep="0.002"/><worldbody>'
    '<geom name="table" type="box" size="1 1 0.05" pos="0 0 -0.05"/>'
    "</worldbody></mujoco>"
)


# ───────────────────────────── System 2 supervisor ─────────────────────────────

TASK = {"id": "block-to-tray", "parameters": {"tray_x": 0.28, "tray_y": 0.05}}
CUBE_AWAY = [-0.2, -0.1, 0.026]  # well outside the tray
CUBE_IN_TRAY = [0.28, 0.05, 0.03]


def frame(t, ee, cube=CUBE_AWAY, attached=False, embodiment="cartesian-gripper-v1"):
    return {
        "t": t, "ee": list(ee), "euler_xyz": [0.0, 0.0, 0.0], "closed": attached, "gripper": float(attached),
        "embodiment": embodiment, "cube": list(cube), "attached": attached,
        "objects": {"cube": {"position": list(cube), "attached": attached, "speed": 0.0}},
    }


class ScriptedInner:
    """Deterministic System 1 stand-in. ``script(step, obs) -> (action, clipped)``."""

    def __init__(self, script):
        self.script = script
        self.calls = 0
        self.done = False
        self._chunk_queue: deque = deque()
        self.predictions: list = []
        self.closed = False
        self.metadata = {"adapter": "scripted", "model": "scripted-s1", "paradigm": "zero-shot",
                         "fixed_weights": True, "clipped_predictions": 0, "limitations": ["scripted"]}

    def act(self, obs):
        action, clipped = self.script(self.calls, obs)
        self.calls += 1
        self.metadata["clipped_predictions"] += int(clipped)
        self.predictions.append({"t": obs["t"], "executed_action": action, "position_clipped": clipped})
        return action

    def close(self):
        self.closed = True


def hold(step, obs):
    x, y, z = obs["ee"]
    return {"x": x, "y": y, "z": z, "closed": False}, False


def make_hybrid(inner, **kwargs):
    return HybridV2Model([], frame(0, [0, 0, 0.2]), TASK, "", simulator=None, inner_model=inner, **kwargs)


def run(model, steps, start=(-0.2, -0.1, 0.12), cube=CUBE_AWAY, attached_fn=None):
    """Kinematic closed loop: the end effector tracks the commanded position exactly."""
    ee = np.array(start, dtype=float)
    cube_pos = list(cube)
    actions = []
    for i in range(steps):
        attached = attached_fn(i) if attached_fn else False
        obs = frame(i * 0.05, ee, cube_pos, attached)
        action = model.act(obs)
        actions.append((obs, action))
        ee = np.array([action["x"], action["y"], action["z"]])
    return actions


def test_stall_triggers_bounded_recovery_and_clean_handback():
    inner = ScriptedInner(hold)
    inner._chunk_queue.append({"stale": True})
    model = make_hybrid(inner, max_interventions=1)
    steps = run(model, 15 + 12 + 6)
    trace = model.metadata["supervisor_trace"]
    assert len(trace) == 1 and model.metadata["interventions"] == 1
    entry = trace[0]
    assert set(entry) >= {"step", "t", "reason", "recovery_steps", "object_pos", "ee_pos"}
    assert entry["reason"] == "stall" and entry["step"] == 15 and entry["recovery_steps"] == 12
    assert entry["object_pos"] == CUBE_AWAY and entry["t"] == pytest.approx(15 * 0.05)
    # System 1 was paused for exactly the macro and not consulted while it ran.
    assert inner.calls == 15 + 6
    assert not inner._chunk_queue  # flushed on intervention and on handback
    macro = [a for _, a in steps[15:27]]
    assert all(a["closed"] is False for a in macro)
    assert macro[3]["z"] > 0.12  # lifted clear first
    assert (macro[-1]["x"], macro[-1]["y"]) == pytest.approx(tuple(CUBE_AWAY[:2]), abs=1e-6)
    assert macro[-1]["z"] >= 0.2
    # Control is back with System 1 afterwards.
    assert [p["source"] for p in model.predictions[-6:]] == ["system1"] * 6
    assert sum(p["source"] == "system2" for p in model.predictions) == 12


def test_persistent_stall_is_capped_at_three_interventions():
    model = make_hybrid(ScriptedInner(hold))
    run(model, 400)
    assert model.metadata["interventions"] == 3
    assert [t["reason"] for t in model.metadata["supervisor_trace"]] == ["stall"] * 3
    assert "supervisor_budget_exhausted_at_step" in model.metadata


def test_no_stall_when_object_at_goal_or_when_moving():
    in_goal = make_hybrid(ScriptedInner(hold))
    run(in_goal, 80, cube=CUBE_IN_TRAY)
    assert in_goal.metadata["interventions"] == 0

    def drift(step, obs):
        x, y, z = obs["ee"]
        return {"x": x + 0.004, "y": y, "z": z, "closed": False}, False

    moving = make_hybrid(ScriptedInner(drift))
    run(moving, 80)
    assert moving.metadata["interventions"] == 0


def test_short_grasp_dwell_is_not_a_stall():
    inner = ScriptedInner(hold)
    model = make_hybrid(inner)
    run(model, 14)  # 10-step gripper closes are well under stall_window=15
    assert model.metadata["interventions"] == 0


def test_grasp_slip_mid_flight_triggers_but_release_in_goal_does_not():
    def drift(step, obs):
        x, y, z = obs["ee"]
        return {"x": x + 0.01, "y": y, "z": z, "closed": True}, False

    model = make_hybrid(ScriptedInner(drift))
    run(model, 12, attached_fn=lambda i: i < 5)  # attached 0-4, dropped at step 5
    entry = model.metadata["supervisor_trace"][0]
    assert entry["reason"] == "grasp_slip" and entry["step"] == 5

    released_in_goal = make_hybrid(ScriptedInner(drift))
    run(released_in_goal, 12, cube=CUBE_IN_TRAY, attached_fn=lambda i: i < 5)
    assert released_in_goal.metadata["interventions"] == 0


def test_clip_spike_triggers_only_on_consecutive_clips():
    def drift_clipping(every):
        def script(step, obs):
            x, y, z = obs["ee"]
            return {"x": x + 0.004, "y": y, "z": z, "closed": False}, step % every != 0 if every else True
        return script

    broken = make_hybrid(ScriptedInner(drift_clipping(0)))  # clips every step
    run(broken, 12)
    entry = broken.metadata["supervisor_trace"][0]
    assert entry["reason"] == "clip_spike" and entry["step"] == 4  # 5th consecutive clip
    assert any(p.get("overridden_by_system2") for p in broken.predictions)

    interleaved = make_hybrid(ScriptedInner(drift_clipping(4)))  # clip streak never exceeds 3
    run(interleaved, 60)
    assert interleaved.metadata["interventions"] == 0


def test_recovery_macro_obeys_workspace_and_step_bounds_for_both_embodiments():
    for embodiment, extra in [("cartesian-gripper-v1", {}), ("franka-panda-v1", {"euler_xyz": [3.1, 0.0, 0.0], "gripper": 0.0})]:
        def script(step, obs, extra=extra):
            x, y, z = obs["ee"]
            return {"x": x, "y": y, "z": z, "closed": False, **extra}, False

        model = HybridV2Model([], frame(0, [0.45, 0.3, 0.05], embodiment=embodiment), TASK, "", None,
                              inner_model=ScriptedInner(script), recovery_steps=9)
        ee = np.array([0.45, 0.3, 0.05])
        previous = ee
        macro = []
        for i in range(15 + 9):
            obs = frame(i * 0.05, previous, [0.49, 0.34, 0.026], embodiment=embodiment)
            action = model.act(obs)
            if i >= 15:
                macro.append((previous, action))
            previous = np.array([action["x"], action["y"], action["z"]])
        assert len(macro) == 9 and model.metadata["supervisor_trace"][0]["recovery_steps"] == 9
        for start, action in macro:
            Waypoint(**{**action, "seconds": 1})  # passes the same validation as every other adapter
            point = np.array([action["x"], action["y"], action["z"]])
            assert np.linalg.norm(point - start) <= 0.04 + 1e-6
            assert -0.5 <= point[0] <= 0.5 and -0.35 <= point[1] <= 0.35 and 0.025 <= point[2] <= 0.45
            assert action["closed"] is False
            assert ("euler_xyz" in action) == (embodiment == "franka-panda-v1")


def test_metadata_provenance_and_json_serializable():
    inner = ScriptedInner(hold)
    model = make_hybrid(inner)
    run(model, 20)
    meta = model.metadata
    assert meta["adapter"] == "hybrid_v2" and meta["paradigm"] == "hybrid"
    assert meta["system1"] is inner.metadata and meta["system1"]["adapter"] == "scripted"
    assert meta["interventions"] == 1 and meta["supervisor_trace"] is model.supervisor_trace
    assert meta["fixed_weights"] is True and meta["gradient_updates"] == 0
    assert meta["supervisor"]["stall_window"] == 15 and meta["supervisor"]["max_interventions"] == 3
    json.dumps(meta)
    json.dumps(model.predictions)
    model.close()
    assert inner.closed


def test_inner_done_is_propagated_and_stops_supervision():
    def script(step, obs):
        x, y, z = obs["ee"]
        return {"x": x, "y": y, "z": z, "closed": False}, False

    inner = ScriptedInner(script)
    model = make_hybrid(inner)
    run(model, 3)
    inner.done = True
    run(model, 1)
    assert model.done is True
    run(model, 50)  # stalled, but a model-terminated episode is not supervised
    assert model.metadata["interventions"] == 0


def test_invalid_configuration_rejected():
    with pytest.raises(ValueError):
        make_hybrid(ScriptedInner(hold), max_interventions=4)
    with pytest.raises(ValueError):
        make_hybrid(ScriptedInner(hold), stall_window=1)


def test_status_mirrors_policy_v2_readiness(monkeypatch):
    for ready in (True, False):
        monkeypatch.setattr(policy_v2, "status", lambda ready=ready: {"ready": ready, "supports_zero_demo": True, "details": {"model": "m"}})
        result = hybrid_v2.status()
        assert result["id"] == "hybrid_v2" and result["ready"] is ready and result["type"] == "model"
        assert result["details"]["system1"] == {"model": "m"}


def test_default_inner_is_policy_v2(monkeypatch):
    built = {}

    class StubPolicy:
        def __init__(self, **kwargs):
            built.update(kwargs)
            self.metadata = {"model": "stub", "protocol": "robot-harness-v2", "clipped_predictions": 0}
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(policy_v2, "PolicyV2Model", StubPolicy)
    model = HybridV2Model(demonstrations=[{"id": "d"}], observation=frame(0, [0, 0, 0.2]), task=TASK,
                          instructions="go", simulator="sim", context_strategy="phase", horizon_steps=10)
    assert built["demonstrations"] == [{"id": "d"}] and built["context_strategy"] == "phase" and built["simulator"] == "sim"
    assert model.metadata["system1"]["model"] == "stub"
    model.close()
    assert model.inner.closed


def test_default_inner_requires_endpoint(monkeypatch):
    monkeypatch.delenv("STUDIO_POLICY_V2_ENDPOINT", raising=False)
    with pytest.raises(ValueError, match="STUDIO_POLICY_V2_ENDPOINT"):
        HybridV2Model([], frame(0, [0, 0, 0.2]), TASK, "", simulator=None)


def test_recovers_failing_system1_in_real_mujoco():
    """System 1 freezes above nothing useful; System 2 lifts and re-centers over the block in the real simulator."""
    scene = Scene(cube_x=-0.35, cube_y=0.15)
    sim = Simulator(scene)
    task = task_for_scene(scene)
    frames = [sim.snapshot()]
    cube = np.array(frames[0]["cube"])
    assert not np.allclose(frames[0]["ee"][:2], cube[:2], atol=0.05)
    target = {"x": -0.22, "y": -0.08, "z": 0.28, "closed": False}  # frozen policy: commands one fixed pose forever
    model = HybridV2Model([], frames[0], task, "", sim, inner_model=ScriptedInner(lambda step, obs: (dict(target), False)))
    for _ in range(15 + 12 + 3):
        frames.append(sim.step(model.act(frames[-1])))
    trace = model.metadata["supervisor_trace"]
    assert [t["reason"] for t in trace] == ["stall"]
    final = frames[15 + 12]  # state right after the 12-step macro, before System 1 resumes its frozen command
    assert np.allclose(final["ee"][:2], final["cube"][:2], atol=0.03)  # re-centered above the block
    assert final["ee"][2] >= 0.2 and final["closed"] is False
    assert model.inner.calls == 15 + 3


# ───────────────────────────── Oriented colliders ─────────────────────────────

@pytest.mark.parametrize("euler", [[0, 0, 0], [0.3, -0.5, 1.1], [math.pi, 0.2, -2.0], [1.5, 1.5, 1.5], [-0.7, 0.0, 3.0], [0.0, math.pi / 2, 0.4]])
def test_oriented_collider_quaternion_matches_mujoco(euler):
    reference = np.empty(4)
    mujoco.mju_euler2Quat(reference, np.asarray(euler, dtype=float), "xyz")
    ours = euler_xyz_to_quat(euler)
    assert np.linalg.norm(ours) == pytest.approx(1.0)
    assert min(np.abs(ours - reference).max(), np.abs(ours + reference).max()) < 1e-12

    collider = OrientedCollider(name="chute", position=[0.1, 0.2, 0.3], size=[0.2, 0.03, 0.05], euler_xyz=euler)
    model = mujoco.MjModel.from_xml_string(inject_articulated_xml(BASE_XML, fixtures=[], colliders=[collider]))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = model.geom("chute")
    assert geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX
    assert np.allclose(geom.size, [0.2, 0.03, 0.05]) and np.allclose(geom.pos, [0.1, 0.2, 0.3])
    expected_matrix = np.empty(9)
    mujoco.mju_quat2Mat(expected_matrix, reference)
    assert np.allclose(data.geom("chute").xmat, expected_matrix, atol=1e-8)


def test_oriented_collider_is_tighter_than_axis_aligned_box():
    """A 45° yawed thin wall occupies far less than its AABB: a sphere passes through the AABB corner."""
    wall = OrientedCollider(name="wall", position=[0, 0, 0.1], size=[0.3, 0.01, 0.1], euler_xyz=[0, 0, math.pi / 4])
    xml = BASE_XML.replace("</worldbody>", '<body name="ball" pos="0.25 -0.25 0.5"><freejoint/><geom name="ballg" type="sphere" size="0.02" mass="0.05" friction="0"/></body></worldbody>')
    model = mujoco.MjModel.from_xml_string(inject_articulated_xml(xml, fixtures=[], colliders=[wall]))
    data = mujoco.MjData(model)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    # Falls straight to the table: the corner of the wall's AABB (0.21, -0.21) is empty space.
    assert data.body("ball").xpos[2] == pytest.approx(0.02, abs=2e-3)
    extent = np.abs(data.geom("wall").xmat.reshape(3, 3)) @ model.geom("wall").size
    assert extent[0] > 0.2 and model.geom("wall").size[1] == 0.01


def test_tilted_oriented_collider_acts_as_a_ramp():
    ramp = OrientedCollider(name="ramp", position=[0, 0, 0.15], size=[0.3, 0.2, 0.01], euler_xyz=[0, math.radians(25), 0], friction=0.0)
    xml = BASE_XML.replace("</worldbody>", '<body name="ball" pos="0 0 0.3"><freejoint/><geom type="sphere" size="0.02" mass="0.05" friction="0 0 0"/></body></worldbody>')
    model = mujoco.MjModel.from_xml_string(inject_articulated_xml(xml, fixtures=[], colliders=[ramp]))
    data = mujoco.MjData(model)
    for _ in range(700):
        mujoco.mj_step(model, data)
    assert data.body("ball").xpos[0] > 0.1  # rotation about +y lowers +x: ball slides downhill along +x
    assert abs(data.body("ball").xpos[1]) < 0.01


def test_non_collidable_collider_has_no_contact():
    ghost = OrientedCollider(name="ghost", position=[0, 0, 0.1], size=[0.2, 0.2, 0.01], collidable=False)
    xml = BASE_XML.replace("</worldbody>", '<body name="ball" pos="0 0 0.3"><freejoint/><geom type="sphere" size="0.02" mass="0.05"/></body></worldbody>')
    model = mujoco.MjModel.from_xml_string(inject_articulated_xml(xml, fixtures=[], colliders=[ghost]))
    data = mujoco.MjData(model)
    for _ in range(600):
        mujoco.mj_step(model, data)
    assert data.body("ball").xpos[2] < 0.05


# ─────────────────────────────── Schemas / XML ────────────────────────────────

def drawer(**kw):
    return ArticulatedFixture(**{"kind": "drawer", "name": "drw", "position": [0, 0, 0.05], "size": [0.1, 0.08, 0.04], "axis": [0, -1, 0], **kw})


def lid(**kw):
    return ArticulatedFixture(**{"kind": "hinge_lid", "name": "lid", "position": [0.4, 0, 0.1], "size": [0.1, 0.07, 0.008], "axis": [1, 0, 0], "damping": 0.2, **kw})


def test_schemas_are_strict():
    with pytest.raises(ValidationError):
        drawer(kind="door")
    with pytest.raises(ValidationError):
        drawer(unknown_field=1)
    with pytest.raises(ValidationError):
        drawer(axis=[0, 0, 0])
    with pytest.raises(ValidationError):
        drawer(joint_range=[0.2, 0.1])
    with pytest.raises(ValidationError):
        lid(joint_range=[0, 4.0])
    with pytest.raises(ValidationError):
        drawer(size=[0.1, 0.0, 0.04])
    with pytest.raises(ValidationError):
        drawer(name='x" evil="1')
    with pytest.raises(ValidationError):
        drawer(damping=-1)
    with pytest.raises(ValidationError):
        OrientedCollider(name="a b", position=[0, 0, 0], size=[0.1, 0.1, 0.1])
    with pytest.raises(ValidationError):
        OrientedCollider(name="a", position=[0, 0, 0], size=[0.1, 0.1, -0.1])
    with pytest.raises(ValidationError):
        OrientedCollider(name="a", position=[0, 0, 0], size=[0.1, 0.1, 0.1], euler_xyz=[0, 0])


def test_fixture_xml_structure():
    import xml.etree.ElementTree as ET

    d = ET.fromstring(articulated_fixture_xml(drawer(damping=3.5)))
    assert d.tag == "body" and d.get("name") == "drw"
    joint = d.find("joint")
    assert (joint.get("type"), joint.get("name"), joint.get("damping")) == ("slide", "drw_joint", "3.5")
    assert [float(v) for v in joint.get("axis").split()] == pytest.approx([0, -1, 0])
    assert d.find("geom[@name='drw_handle']") is not None
    assert len(d.findall("geom")) == 6  # floor, four walls, handle

    h = ET.fromstring(articulated_fixture_xml(lid()))
    assert h.tag == "body" and h.get("name") == "lid_base"
    hinge = h.find("body[@name='lid']/joint")
    assert hinge.get("type") == "hinge" and hinge.get("name") == "lid_joint"
    assert h.find("body[@name='lid']/geom[@name='lid_handle']") is not None
    assert h.find("body[@name='lid']/geom[@name='lid_panel']") is not None


def test_inject_validates_and_preserves_base():
    result = inject_articulated_xml(BASE_XML, fixtures=[drawer(), lid()], colliders=[OrientedCollider(name="g", position=[0, 0, 0.1], size=[0.1, 0.1, 0.1])])
    model = mujoco.MjModel.from_xml_string(result)
    assert model.geom("table") is not None and model.joint("drw_joint") is not None and model.joint("lid_joint") is not None
    assert model.opt.timestep == 0.002
    with pytest.raises(ValueError, match="collides"):
        inject_articulated_xml(BASE_XML, fixtures=[drawer(name="table")], colliders=[])
    with pytest.raises(ValueError, match="collides"):
        inject_articulated_xml(BASE_XML, fixtures=[drawer(), drawer()], colliders=[])
    with pytest.raises(ValueError, match="worldbody"):
        inject_articulated_xml("<mujoco/>", fixtures=[], colliders=[])
    with pytest.raises(ValueError, match="well-formed"):
        inject_articulated_xml("<mujoco>", fixtures=[], colliders=[])


def test_fixture_name_collision_with_existing_joint_is_rejected():
    base = BASE_XML.replace("</worldbody>", '<body name="b"><joint name="drw_joint" type="slide"/><geom size="0.01"/></body></worldbody>')
    with pytest.raises(ValueError, match="drw_joint|collides"):
        inject_articulated_xml(base, fixtures=[drawer()], colliders=[])


def test_radian_compiler_keeps_hinge_range_in_radians():
    for compiler, expected in [("", math.pi / 2), ('<compiler angle="radian"/>', math.pi / 2), ('<compiler angle="degree"/>', math.pi / 2)]:
        base = BASE_XML.replace("<option", f'{compiler}<option', 1)
        model = mujoco.MjModel.from_xml_string(inject_articulated_xml(base, fixtures=[lid()], colliders=[]))
        assert model.jnt_range[model.joint("lid_joint").id][1] == pytest.approx(expected)


def test_measure_unknown_fixture_raises():
    model = mujoco.MjModel.from_xml_string(BASE_XML)
    with pytest.raises(KeyError):
        measure_joint_state(model, mujoco.MjData(model), "nope")


# ──────────────────────────── Real MuJoCo physics ─────────────────────────────

def build(fixtures, extra_world=""):
    xml = inject_articulated_xml(BASE_XML.replace("</worldbody>", extra_world + "</worldbody>"), fixtures=fixtures, colliders=[])
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model)


def settle(model, data, steps=300):
    for _ in range(steps):
        mujoco.mj_step(model, data)


@pytest.mark.parametrize("axis", [[0, -1, 0], [1, 0, 0], [1, 1, 0]])
def test_drawer_slides_open_along_axis_and_respects_limit(axis):
    fixture = drawer(axis=axis, joint_range=[0, 0.15])
    model, data = build([fixture])
    settle(model, data)
    closed = measure_joint_state(model, data, "drw")
    assert closed["open_fraction"] == pytest.approx(0.0, abs=1e-3) and closed["kind"] == "drawer"
    direction = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    handle_before = np.array(closed["handle_position"])
    body = model.body("drw").id
    half = None
    for step in range(1500):
        data.xfrc_applied[body, :3] = 5.0 * direction
        mujoco.mj_step(model, data)
        if half is None and measure_joint_state(model, data, "drw")["open_fraction"] >= 0.5:
            half = step
    opened = measure_joint_state(model, data, "drw")
    assert half is not None and opened["open_fraction"] == pytest.approx(1.0, abs=1e-3)
    assert opened["position"] <= 0.15 + 2e-3  # joint limit holds under a constant push
    moved = np.array(opened["handle_position"]) - handle_before
    assert np.allclose(moved, direction * opened["position"], atol=1e-4)
    assert moved @ direction == pytest.approx(0.15, abs=2e-3)


def test_drawer_handle_push_closes_drawer_through_contact():
    fixture = drawer(axis=[1, 0, 0], joint_range=[0, 0.15], damping=5.0)
    pusher = '<body name="pusher" mocap="true" pos="0.5 0 0.05"><geom name="pusher_g" type="box" size="0.01 0.05 0.03"/></body>'
    model, data = build([fixture], pusher)
    data.qpos[model.joint("drw_joint").qposadr[0]] = 0.15
    mujoco.mj_forward(model, data)
    open_state = measure_joint_state(model, data, "drw")
    assert open_state["open_fraction"] == pytest.approx(1.0)
    x = open_state["handle_position"][0] + 0.03
    data.mocap_pos[0] = [x, 0, 0.05]
    start = x
    for step in range(1600):
        data.mocap_pos[0][0] = max(start - 0.0003 * step, -0.2)
        mujoco.mj_step(model, data)
    closed = measure_joint_state(model, data, "drw")
    assert closed["open_fraction"] < 0.05  # the handle was pushed shut by contact, not by a joint command


def test_hinge_lid_opens_under_torque_then_falls_closed_onto_its_base():
    model, data = build([lid()])
    settle(model, data, 500)
    assert measure_joint_state(model, data, "lid")["open_fraction"] == pytest.approx(0.0, abs=0.02)  # rests on the bin
    body = model.body("lid").id
    for _ in range(3000):
        if measure_joint_state(model, data, "lid")["position"] > 0.9:
            break
        data.xfrc_applied[body, 3:] = [1.0, 0, 0]  # torque about +x (hinge axis) lifts the lid
        mujoco.mj_step(model, data)
    opened = measure_joint_state(model, data, "lid")
    assert opened["kind"] == "hinge_lid" and opened["unit"] == "rad"
    assert 0.5 < opened["open_fraction"] < 0.8 and opened["position"] > 0.9
    assert opened["handle_position"][2] > 0.1 + 0.05  # handle rose with the lid
    data.xfrc_applied[:] = 0
    settle(model, data, 5000)
    closed = measure_joint_state(model, data, "lid")
    assert closed["open_fraction"] < 0.05 and closed["position"] > -0.05  # gravity closes it; the base blocks over-rotation


def test_hinge_lid_limit_holds_under_constant_torque():
    model, data = build([lid()])
    body = model.body("lid").id
    for _ in range(3000):
        data.xfrc_applied[body, 3:] = [1.0, 0, 0]
        mujoco.mj_step(model, data)
    state = measure_joint_state(model, data, "lid")
    assert state["open_fraction"] == pytest.approx(1.0, abs=1e-3) and state["position"] <= math.pi / 2 + 0.03


def test_hinge_lid_with_rotated_axis_lifts_upward():
    model, data = build([lid(axis=[0, 1, 0], position=[0.4, 0, 0.1])])
    settle(model, data, 300)
    body = model.body("lid").id
    z0 = measure_joint_state(model, data, "lid")["handle_position"][2]
    for _ in range(1200):
        data.xfrc_applied[body, 3:] = [0, 1.0, 0]
        mujoco.mj_step(model, data)
    state = measure_joint_state(model, data, "lid")
    assert state["open_fraction"] > 0.5 and state["handle_position"][2] > z0 + 0.04


def test_open_fraction_is_clamped_and_normalized():
    model, data = build([drawer(joint_range=[0.05, 0.25])])
    data.qpos[model.joint("drw_joint").qposadr[0]] = 0.15
    mujoco.mj_forward(model, data)
    assert measure_joint_state(model, data, "drw")["open_fraction"] == pytest.approx(0.5)
    data.qpos[model.joint("drw_joint").qposadr[0]] = 0.0  # outside the range (e.g. teleported)
    mujoco.mj_forward(model, data)
    assert measure_joint_state(model, data, "drw")["open_fraction"] == 0.0
