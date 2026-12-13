"""The text-only layout must agree with what MuJoCo itself compiles."""
import mujoco
import pytest

from studio.adapters.simulation import Simulator, xml as cartesian_xml
from studio.model_layout import LayoutUnavailable, artifact_layout, read_layout
from studio.schemas import Scene

NESTED = """<mujoco>
  <compiler angle="degree"/>
  <default><joint damping="1"/><default class="arm"><joint range="-90 45"/><default class="finger"><joint type="slide" range="0 0.04"/></default></default></default>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 .1"/>
    <body name="base" childclass="arm">
      <geom type="box" size=".1 .1 .1"/>
      <body name="upper" pos="0 0 .2"><joint name="shoulder"/><geom name="upper_g" type="capsule" size=".02 .1"/>
        <body name="hand" pos="0 0 .2"><joint name="left" class="finger"/><geom type="box" size=".01 .01 .01"/></body>
        <body name="other" pos="0 .1 .2"><joint name="wrist" limited="false"/><geom type="box" size=".01 .01 .01"/></body>
      </body>
    </body>
    <frame pos="0 0 1"><body name="cup"><freejoint name="cup_free"/><geom name="cup_g" type="sphere" size=".02"/></body></frame>
    <body name="pendulum"><joint name="swing" type="ball"/><geom type="sphere" size=".02" pos="0 0 -.1"/></body>
    <body name="shelf" pos="1 0 0"><geom name="shelf_g" type="box" size=".1 .1 .1"/></body>
  </worldbody>
</mujoco>"""


def compiled(xml):
    model = mujoco.MjModel.from_xml_string(xml)
    kinds = {int(mujoco.mjtJoint.mjJNT_FREE): "free", int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide", int(mujoco.mjtJoint.mjJNT_HINGE): "hinge"}
    joints = [(model.joint(i).name or f"joint_{i}", kinds[int(model.jnt_type[i])], int(model.jnt_qposadr[i]),
        [round(float(v), 4) for v in model.jnt_range[i]] if model.jnt_limited[i] else None) for i in range(model.njnt)]
    geoms = [(model.geom(i).name or None, model.body(int(model.geom_bodyid[i])).name) for i in range(model.ngeom)]
    return model, joints, geoms


@pytest.mark.parametrize("xml", [NESTED, cartesian_xml(Scene(objects=[{"id": "blue", "position": [.1, .1, .03]}]))])
def test_layout_matches_the_compiled_model(xml):
    model, joints, geoms = compiled(xml)
    layout = read_layout(xml)
    assert layout["nq"] == model.nq and layout["bodies"] == model.nbody
    assert [(j["name"], j["type"], j["qpos"], [round(v, 4) for v in j["range"]] if j["range"] else None) for j in layout["joints"]] == joints
    assert [(g["name"], g["body"]) for g in layout["geoms"]] == geoms


def test_roles_separate_mechanisms_movable_objects_and_scenery():
    roles = {g["body"]: g["role"] for g in read_layout(NESTED)["geoms"]}
    assert roles == {"world": "static", "base": "mechanism", "upper": "mechanism", "hand": "mechanism", "other": "mechanism",
        "cup": "object", "pendulum": "mechanism", "shelf": "static"}


def test_a_recording_gets_names_for_every_coordinate_and_geom():
    sim = Simulator(Scene())
    frame = sim.snapshot()
    result = artifact_layout({"xml": sim.source, "frames": [frame]})
    assert result["available"] and result["nq"] == len(frame["qpos"])
    assert set(result["geoms"]) == {g["name"] for g in frame["geoms"]}


def test_unresolvable_models_say_why_instead_of_guessing():
    with pytest.raises(LayoutUnavailable):
        read_layout("<mujoco><include file='robot.xml'/><worldbody/></mujoco>")
    with pytest.raises(LayoutUnavailable):
        read_layout("not xml")
    mismatch = artifact_layout({"xml": NESTED, "frames": [{"qpos": [0.0], "geoms": []}]})
    assert mismatch["available"] is False and "1" in mismatch["reason"]
    assert artifact_layout({"frames": []})["available"] is False
