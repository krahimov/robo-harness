"""General multi-embodiment MuJoCo + Blender world compiler and simulator.

Supports arbitrary 3D environments (rooms, workbenches, shelves, stairs,
obstacles, articulated drawers/lids, dynamic objects) paired with:
  - ``unitree-g1-humanoid-v1`` (Unitree G1 29-DoF humanoid with dexterous hands)
  - ``unitree-go2-quadruped-v1`` (Unitree Go2 12-DoF quadruped)
  - ``general-world-v1`` (freeform multi-object / custom physics world)

No tabletop-only workspace limits are imposed here. Model outputs are validated
by strict Pydantic schemas and compiled to declarative MJCF; no code from a
model is ever executed.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import threading
import uuid
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Annotated, Any, Literal

import mujoco
import numpy as np
from pydantic import Field, model_validator

from studio import storage as db
from studio.adapters.franka import ASSET_COMMIT, asset_folder as franka_asset_folder, rotation_matrix as franka_rot
from studio.articulated import (
    ArticulatedFixture,
    euler_xyz_to_quat,
    inject_articulated_xml,
    measure_joint_state,
)
from studio.schemas import Color, StrictModel


def _vec(values, digits: int = 5) -> list[float]:
    return [round(float(v), digits) for v in values]


GeneralEmbodiment = Literal[
    "unitree-g1-humanoid-v1",
    "unitree-go2-quadruped-v1",
    "franka-freeform-v1",
    "general-world-v1",
]
GENERAL_EMBODIMENTS: frozenset[str] = frozenset({
    "unitree-g1-humanoid-v1",
    "unitree-go2-quadruped-v1",
    "franka-freeform-v1",
    "general-world-v1",
})

NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_-]{0,47}$"
DEFAULT_FREQUENCY = 20
MAX_DURATION_S = 20.0
MENAGERIE_ROOT = Path(__file__).resolve().parents[2] / ".data/models/menagerie"


def menagerie_folder(robot_dir: str) -> Path:
    configured = os.environ.get("STUDIO_MENAGERIE_ROOT")
    base = Path(configured).expanduser() if configured else MENAGERIE_ROOT
    return base / robot_dir


def general_embodiment_available(embodiment: str) -> bool:
    if embodiment == "general-world-v1":
        return True
    if embodiment == "franka-freeform-v1":
        return (franka_asset_folder() / "panda.xml").is_file()
    if embodiment == "unitree-g1-humanoid-v1":
        return (menagerie_folder("unitree_g1") / "g1_with_hands.xml").is_file()
    if embodiment == "unitree-go2-quadruped-v1":
        return (menagerie_folder("unitree_go2") / "go2.xml").is_file()
    return False


class WorldStructure(StrictModel):
    """Static world geometry (walls, tables, shelves, stairs, ramps, obstacles)."""
    name: str = Field(min_length=1, max_length=48, pattern=NAME_PATTERN)
    shape: Literal["box", "cylinder", "sphere", "capsule"] = "box"
    position: list[Annotated[float, Field(ge=-8.0, le=8.0)]] = Field(min_length=3, max_length=3)
    size: list[Annotated[float, Field(ge=0.005, le=4.0)]] = Field(min_length=3, max_length=3)
    euler_xyz: list[Annotated[float, Field(ge=-2 * math.pi, le=2 * math.pi)]] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3
    )
    color: Color = Field(default_factory=lambda: [0.42, 0.46, 0.50, 1.0])
    collidable: bool = True

    @model_validator(mode="after")
    def bounded_z(self):
        if not (-0.5 <= self.position[2] <= 5.0):
            raise ValueError("Structure z position must be between -0.5 and 5.0 m")
        return self


class WorldDynamicObject(StrictModel):
    """Movable rigid body anywhere in the 3D world."""
    id: str = Field(min_length=1, max_length=40, pattern=NAME_PATTERN)
    shape: Literal["box", "cylinder", "sphere", "capsule"] = "box"
    position: list[Annotated[float, Field(ge=-6.0, le=6.0)]] = Field(min_length=3, max_length=3)
    size: list[Annotated[float, Field(ge=0.01, le=0.6)]] = Field(
        default_factory=lambda: [0.05, 0.05, 0.05], min_length=3, max_length=3
    )
    euler_xyz: list[Annotated[float, Field(ge=-2 * math.pi, le=2 * math.pi)]] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3
    )
    mass: float = Field(default=0.25, ge=0.01, le=20.0)
    color: Color = Field(default_factory=lambda: [0.88, 0.42, 0.18, 1.0])

    @model_validator(mode="after")
    def bounded_z(self):
        if not (0.01 <= self.position[2] <= 4.0):
            raise ValueError("Dynamic object z position must be between 0.01 and 4.0 m")
        return self


class JointKeyframe(StrictModel):
    """Smoothly interpolated actuator target pose at a segment duration."""
    seconds: float = Field(default=1.0, ge=0.2, le=5.0)
    targets: dict[str, Annotated[float, Field(ge=-6.5, le=6.5)]] = Field(default_factory=dict)


class EndEffectorWaypoint(StrictModel):
    """End-effector target pose (world meters) for franka-freeform-v1."""
    position: list[Annotated[float, Field(ge=-3.0, le=3.0)]] = Field(min_length=3, max_length=3)
    euler_xyz: list[Annotated[float, Field(ge=-2 * math.pi, le=2 * math.pi)]] = Field(
        default_factory=lambda: [math.pi, 0.0, 0.0], min_length=3, max_length=3
    )
    gripper: float = Field(default=1.0, ge=0.0, le=1.0, description="1.0 = open, 0.0 = closed")
    seconds: float = Field(default=1.0, ge=0.2, le=5.0)


class GeneralWorldProgram(StrictModel):
    """Declarative multi-embodiment 3D scene and motion program."""
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=2000)
    assumptions: list[str] = Field(default_factory=list, max_length=16)
    embodiment: GeneralEmbodiment = "unitree-g1-humanoid-v1"
    robot_position: list[Annotated[float, Field(ge=-5.0, le=5.0)]] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3
    )
    robot_yaw: float = Field(default=0.0, ge=-2 * math.pi, le=2 * math.pi)
    stabilize_base: bool = True
    floor_size: list[Annotated[float, Field(ge=1.0, le=12.0)]] = Field(
        default_factory=lambda: [5.0, 5.0], min_length=2, max_length=2
    )
    floor_color: Color = Field(default_factory=lambda: [0.22, 0.25, 0.29, 1.0])
    structures: list[WorldStructure] = Field(default_factory=list, max_length=48)
    dynamic_objects: list[WorldDynamicObject] = Field(default_factory=list, max_length=16)
    articulated_fixtures: list[ArticulatedFixture] = Field(default_factory=list, max_length=6)
    joint_keyframes: list[JointKeyframe] = Field(default_factory=list, max_length=24)
    ee_waypoints: list[EndEffectorWaypoint] = Field(default_factory=list, max_length=24)

    @model_validator(mode="after")
    def validate_world(self):
        if any(not item.strip() or len(item) > 600 for item in self.assumptions):
            raise ValueError("Each assumption must contain 1 to 600 characters")
        if len({s.name for s in self.structures}) != len(self.structures):
            raise ValueError("Structure names must be unique")
        if len({o.id for o in self.dynamic_objects}) != len(self.dynamic_objects):
            raise ValueError("Dynamic object IDs must be unique")
        if len({f.name for f in self.articulated_fixtures}) != len(self.articulated_fixtures):
            raise ValueError("Articulated fixture names must be unique")
        if self.joint_keyframes and sum(k.seconds for k in self.joint_keyframes) > MAX_DURATION_S:
            raise ValueError(f"Total keyframe duration must be at most {MAX_DURATION_S:.0f} seconds")
        if self.ee_waypoints and sum(w.seconds for w in self.ee_waypoints) > MAX_DURATION_S:
            raise ValueError(f"Total waypoint duration must be at most {MAX_DURATION_S:.0f} seconds")
        if not (0.0 <= self.robot_position[2] <= 2.5):
            raise ValueError("Robot z height must be between 0.0 and 2.5 m")
        return self


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.6g}" for v in vals)


def _geom_size_attr(shape: str, size: list[float]) -> str:
    if shape == "sphere":
        return f"{float(size[0]):.6g}"
    if shape in ("cylinder", "capsule"):
        return f"{float(size[0]):.6g} {float(size[2]):.6g}"
    return _fmt(size)


def _look_at_xyaxes(eye: np.ndarray, target: np.ndarray) -> str:
    forward = target - eye
    norm = float(np.linalg.norm(forward))
    if norm < 1e-6:
        forward = np.array([0.0, 1.0, 0.0])
    else:
        forward = forward / norm
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(forward @ up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    return _fmt([*right.tolist(), *cam_up.tolist()])


def _compute_world_bounds(program: GeneralWorldProgram) -> tuple[np.ndarray, float]:
    pts = [np.array([program.robot_position[0], program.robot_position[1], 0.0])]
    if program.embodiment == "unitree-g1-humanoid-v1":
        pts.append(np.array([program.robot_position[0], program.robot_position[1], 1.35]))
    elif program.embodiment == "unitree-go2-quadruped-v1":
        pts.append(np.array([program.robot_position[0], program.robot_position[1], 0.55]))
    elif program.embodiment == "franka-freeform-v1":
        pts.append(np.array([program.robot_position[0], program.robot_position[1], program.robot_position[2] + 0.95]))
    for s in program.structures:
        p = np.asarray(s.position, dtype=float)
        sz = np.asarray(s.size, dtype=float)
        pts.append(p - sz)
        pts.append(p + sz)
    for o in program.dynamic_objects:
        p = np.asarray(o.position, dtype=float)
        sz = np.asarray(o.size, dtype=float)
        pts.append(p - sz)
        pts.append(p + sz)
    for f in program.articulated_fixtures:
        p = np.asarray(f.position, dtype=float)
        sz = np.asarray(f.size, dtype=float)
        pts.append(p - sz)
        pts.append(p + sz)
    arr = np.vstack(pts)
    low, high = arr.min(axis=0), arr.max(axis=0)
    center = (low + high) / 2.0
    center[2] = max(0.35, min(float(center[2]), 1.6))
    radius = float(np.linalg.norm(high - low)) * 0.5
    return center, max(radius, 0.9)


def _strip_root_freejoint(body: ET.Element) -> None:
    for child in list(body):
        if child.tag == "freejoint" or (child.tag == "joint" and child.get("type") == "free"):
            body.remove(child)


def _ensure_ego_camera(root_body: ET.Element, embodiment: str) -> None:
    """Attach an egocentric 'wrist' camera so shared render/trajectory tools work."""
    target = root_body
    if embodiment == "unitree-g1-humanoid-v1":
        torso = root_body.find(".//body[@name='torso_link']")
        if torso is not None:
            target = torso
        cam = ET.Element("camera", {
            "name": "wrist",
            "pos": "0.14 0 0.44",
            "xyaxes": "0 -1 0 0.25 0 0.968",
            "fovy": "62",
        })
        target.append(cam)
    elif embodiment == "unitree-go2-quadruped-v1":
        cam = ET.Element("camera", {
            "name": "wrist",
            "pos": "0.31 0 0.06",
            "xyaxes": "0 -1 0 0.18 0 0.984",
            "fovy": "65",
        })
        target.append(cam)
    elif embodiment == "franka-freeform-v1":
        hand = root_body.find(".//body[@name='hand']")
        if hand is not None:
            ET.SubElement(hand, "site", {"name": "franka_ee_site", "pos": "0 0 0.1034", "size": "0.008", "rgba": "0 0 0 0"})
            ET.SubElement(hand, "camera", {"name": "wrist", "pos": "0.06 0 0.04", "xyaxes": "0 1 0 -1 0 0", "fovy": "62"})


def build_general_xml(program: GeneralWorldProgram) -> str:
    """Compile a GeneralWorldProgram into self-contained MuJoCo XML."""
    emb = program.embodiment
    if emb in ("unitree-g1-humanoid-v1", "unitree-go2-quadruped-v1", "franka-freeform-v1"):
        if emb == "franka-freeform-v1":
            folder = franka_asset_folder().resolve()
            source = folder / "panda.xml"
            root_name = "link0"
            default_z = 0.0
        else:
            robot_dir = "unitree_g1" if emb == "unitree-g1-humanoid-v1" else "unitree_go2"
            xml_name = "g1_with_hands.xml" if emb == "unitree-g1-humanoid-v1" else "go2.xml"
            folder = menagerie_folder(robot_dir).resolve()
            source = folder / xml_name
            root_name = "pelvis" if emb == "unitree-g1-humanoid-v1" else "base"
            default_z = 0.793 if emb == "unitree-g1-humanoid-v1" else 0.42
        if not source.is_file():
            raise ValueError(f"Robot assets for {emb} are not installed in {folder}.")
        root = ET.parse(source).getroot()
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        compiler.set("meshdir", str((folder / "assets").resolve()))
        compiler.set("angle", "radian")
        worldbody = root.find("worldbody")
        assert worldbody is not None

        robot_body = worldbody.find(f"body[@name='{root_name}']")
        if robot_body is not None:
            rx, ry, rz = program.robot_position
            actual_z = rz if (rz > 0.05 or emb == "franka-freeform-v1") else default_z
            robot_body.set("pos", _fmt([rx, ry, actual_z]))
            quat = euler_xyz_to_quat([0.0, 0.0, program.robot_yaw])
            robot_body.set("quat", _fmt(quat))
            if program.stabilize_base and emb == "unitree-g1-humanoid-v1":
                _strip_root_freejoint(robot_body)
            _ensure_ego_camera(robot_body, emb)
    else:
        root = ET.Element("mujoco", {"model": "general_world"})
        ET.SubElement(root, "compiler", {"angle": "radian"})
        ET.SubElement(root, "option", {"timestep": "0.004", "gravity": "0 0 -9.81"})
        ET.SubElement(root, "visual")
        ET.SubElement(root, "asset")
        worldbody = ET.SubElement(root, "worldbody")
        ET.SubElement(worldbody, "light", {"pos": "2 -2 4.5", "dir": "-0.3 0.3 -1", "directional": "true"})

    # Visual / headlight polish
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    if visual.find("headlight") is None:
        ET.SubElement(visual, "headlight", {"diffuse": "0.65 0.65 0.65", "ambient": "0.22 0.22 0.22", "specular": "0.25 0.25 0.25"})

    # Ground plane
    fx, fy = program.floor_size
    ET.SubElement(worldbody, "geom", {
        "name": "world_floor",
        "type": "plane",
        "size": f"{fx:.4g} {fy:.4g} 0.05",
        "pos": "0 0 0",
        "rgba": _fmt(program.floor_color),
        "friction": "0.9 0.02 0.005",
    })

    # Overview camera framed to world bounds (from open -X/-Y 3/4 view so +X back walls frame the background)
    center, radius = _compute_world_bounds(program)
    dist = max(2.2, radius * 1.95)
    cam_pos = center + np.array([-dist * 0.48, -dist * 0.88, max(1.15, dist * 0.50)])
    ET.SubElement(worldbody, "camera", {
        "name": "overview",
        "pos": _fmt(cam_pos),
        "xyaxes": _look_at_xyaxes(cam_pos, center),
        "fovy": "46",
    })
    if emb == "general-world-v1":
        # Add close-up secondary camera named 'wrist' for shared camera endpoints
        close_pos = center + np.array([0.0, -max(1.2, radius * 1.15), max(0.8, radius * 0.55)])
        ET.SubElement(worldbody, "camera", {
            "name": "wrist",
            "pos": _fmt(close_pos),
            "xyaxes": _look_at_xyaxes(close_pos, center),
            "fovy": "52",
        })

    # Static world structures
    for st in program.structures:
        contact = "1" if st.collidable else "0"
        quat = euler_xyz_to_quat(st.euler_xyz)
        ET.SubElement(worldbody, "geom", {
            "name": f"struct_{st.name}",
            "type": st.shape,
            "pos": _fmt(st.position),
            "quat": _fmt(quat),
            "size": _geom_size_attr(st.shape, st.size),
            "rgba": _fmt(st.color),
            "contype": contact,
            "conaffinity": contact,
            "friction": "0.8 0.01 0.001",
        })

    # Dynamic rigid-body objects
    for obj in program.dynamic_objects:
        quat = euler_xyz_to_quat(obj.euler_xyz)
        body = ET.SubElement(worldbody, "body", {
            "name": f"dyn_{obj.id}",
            "pos": _fmt(obj.position),
            "quat": _fmt(quat),
        })
        ET.SubElement(body, "freejoint", {"name": f"dyn_{obj.id}_joint"})
        ET.SubElement(body, "geom", {
            "name": f"object_{obj.id}_geom",
            "type": obj.shape,
            "size": _geom_size_attr(obj.shape, obj.size),
            "rgba": _fmt(obj.color),
            "mass": f"{obj.mass:.6g}",
            "friction": "0.85 0.01 0.001",
        })

    base_xml = ET.tostring(root, encoding="unicode")
    if program.articulated_fixtures:
        base_xml = inject_articulated_xml(base_xml, fixtures=program.articulated_fixtures, colliders=[])
    return base_xml


def _build_viewport_proxies(model: mujoco.MjModel) -> list[dict[str, Any]]:
    """Precompute lightweight primitive proxies for WebGL viewport rendering.

    Non-mesh geoms render directly. High-polygon robot STL/OBJ visual meshes
    (group 2) are summarized per-body as exact local-frame oriented bounding
    boxes so the browser renders 60 FPS with compact artifact JSON, while
    Blender receives the full original Menagerie CAD meshes.
    """
    proxies: list[dict[str, Any]] = []
    mesh_groups_by_body: dict[int, list[int]] = {}
    for i in range(model.ngeom):
        gtype = int(model.geom_type[i])
        name = model.geom(i).name or f"geom_{i}"
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        if model.geom_group[i] == 3:
            # Skip hidden MuJoCo collision meshes; visual meshes cover the robot cleanly
            continue
        color = (model.mat_rgba[model.geom_matid[i]] if model.geom_matid[i] >= 0 else model.geom_rgba[i]).tolist()
        if color[3] <= 0.01:
            continue
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_groups_by_body.setdefault(int(model.geom_bodyid[i]), []).append(i)
            continue
        kind = {
            int(mujoco.mjtGeom.mjGEOM_BOX): "box",
            int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
            int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
            int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
        }.get(gtype, "box")
        proxies.append({
            "mode": "geom",
            "geom_id": i,
            "name": name,
            "type": kind,
            "size": _vec(model.geom_size[i]),
            "color": _vec(color),
        })

    # Convert each robot body's high-poly visual meshes into one crisp OBB proxy
    for body_id, geom_ids in mesh_groups_by_body.items():
        all_pts = []
        primary_color = [0.68, 0.72, 0.78, 1.0]
        for gid in geom_ids:
            mid = int(model.geom_dataid[gid])
            vstart, vcount = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            verts = model.mesh_vert[vstart:vstart + vcount]
            if len(verts) == 0:
                continue
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
            local_pts = verts @ rot.reshape(3, 3).T + model.geom_pos[gid]
            all_pts.append(local_pts)
            mat_id = int(model.geom_matid[gid])
            c = (model.mat_rgba[mat_id] if mat_id >= 0 else model.geom_rgba[gid]).tolist()
            if c[3] > 0.1:
                primary_color = c
        if not all_pts:
            continue
        pts = np.vstack(all_pts)
        low, high = pts.min(axis=0), pts.max(axis=0)
        center = (low + high) * 0.5
        half = np.maximum((high - low) * 0.5, 0.008)
        body_name = model.body(body_id).name or f"body_{body_id}"
        proxies.append({
            "mode": "body_box",
            "body_id": body_id,
            "name": f"robot_{body_name}",
            "type": "box",
            "local_offset": center,
            "size": _vec(half),
            "color": _vec(primary_color),
        })
    return proxies


def _capture_viewport_geoms(data: mujoco.MjData, proxies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    geoms = []
    for p in proxies:
        if p["mode"] == "geom":
            gid = p["geom_id"]
            geoms.append({
                "name": p["name"],
                "type": p["type"],
                "size": p["size"],
                "color": p["color"],
                "position": _vec(data.geom_xpos[gid]),
                "matrix": _vec(data.geom_xmat[gid]),
            })
        else:
            bid = p["body_id"]
            rot = data.xmat[bid].reshape(3, 3)
            pos = data.xpos[bid] + rot @ p["local_offset"]
            geoms.append({
                "name": p["name"],
                "type": "box",
                "size": p["size"],
                "color": p["color"],
                "position": _vec(pos),
                "matrix": _vec(data.xmat[bid]),
            })
    return geoms


def _initial_actuator_targets(model: mujoco.MjModel, embodiment: str) -> np.ndarray:
    """Standing neutral actuator targets for the selected robot."""
    targets = np.zeros(model.nu, dtype=float)
    if embodiment == "unitree-go2-quadruped-v1":
        # Go2 'home' standing leg posture: hip=0, thigh=0.9, calf=-1.8
        home = [0.0, 0.9, -1.8] * 4
        for i in range(min(model.nu, len(home))):
            targets[i] = home[i]
    elif embodiment == "unitree-g1-humanoid-v1":
        # Relaxed upright stance with slightly bent elbows
        for i in range(model.nu):
            name = model.actuator(i).name
            if name == "left_shoulder_roll_joint":
                targets[i] = 0.22
            elif name == "right_shoulder_roll_joint":
                targets[i] = -0.22
            elif name in ("left_elbow_joint", "right_elbow_joint"):
                targets[i] = 0.45
    elif embodiment == "franka-freeform-v1":
        home = [0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, -0.7854, 255.0]
        for i in range(min(model.nu, len(home))):
            targets[i] = home[i]
    return targets


def _solve_franka_ik(model: mujoco.MjModel, seed_q: np.ndarray, target_pos: np.ndarray, target_rot: np.ndarray) -> np.ndarray:
    """Damped least-squares IK for the 7-DoF Franka arm toward a world EE pose."""
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "franka_ee_site")
    if site_id < 0:
        return seed_q[:7].copy()
    d = mujoco.MjData(model)
    d.qpos[:7] = seed_q[:7]
    lo = model.jnt_range[:7, 0]
    hi = model.jnt_range[:7, 1]
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    q = seed_q[:7].copy()
    for _ in range(45):
        d.qpos[:7] = q
        mujoco.mj_forward(model, d)
        pos_err = target_pos - d.site_xpos[site_id]
        cur_rot = d.site_xmat[site_id].reshape(3, 3)
        rot_err = 0.5 * (
            np.cross(cur_rot[:, 0], target_rot[:, 0])
            + np.cross(cur_rot[:, 1], target_rot[:, 1])
            + np.cross(cur_rot[:, 2], target_rot[:, 2])
        )
        err = np.concatenate([pos_err, 0.35 * rot_err])
        if float(np.linalg.norm(pos_err)) < 0.002 and float(np.linalg.norm(rot_err)) < 0.04:
            break
        mujoco.mj_jacSite(model, d, jacp, jacr, site_id)
        J = np.vstack([jacp[:, :7], 0.35 * jacr[:, :7]])
        dq = J.T @ np.linalg.solve(J @ J.T + 0.02 * np.eye(6), err)
        q = np.clip(q + np.clip(dq, -0.25, 0.25), lo, hi)
    return q


def _default_keyframes(embodiment: str) -> list[JointKeyframe]:
    if embodiment == "unitree-g1-humanoid-v1":
        return [
            JointKeyframe(seconds=0.8, targets={
                "right_shoulder_pitch_joint": -0.6,
                "right_shoulder_roll_joint": -0.45,
                "right_elbow_joint": 0.85,
                "left_shoulder_pitch_joint": -0.25,
                "left_elbow_joint": 0.6,
            }),
            JointKeyframe(seconds=1.1, targets={
                "right_shoulder_pitch_joint": -1.35,
                "right_shoulder_roll_joint": -0.75,
                "right_shoulder_yaw_joint": 0.25,
                "right_elbow_joint": 1.15,
                "waist_yaw_joint": 0.22,
                "left_shoulder_pitch_joint": -0.45,
                "left_elbow_joint": 0.75,
            }),
            JointKeyframe(seconds=1.0, targets={
                "right_shoulder_pitch_joint": -1.25,
                "right_shoulder_roll_joint": -0.35,
                "right_shoulder_yaw_joint": -0.25,
                "right_elbow_joint": 0.95,
                "waist_yaw_joint": -0.18,
            }),
            JointKeyframe(seconds=1.1, targets={
                "right_shoulder_pitch_joint": -0.35,
                "right_shoulder_roll_joint": -0.25,
                "right_shoulder_yaw_joint": 0.0,
                "right_elbow_joint": 0.55,
                "waist_yaw_joint": 0.0,
                "left_shoulder_pitch_joint": 0.0,
                "left_elbow_joint": 0.45,
            }),
        ]
    if embodiment == "unitree-go2-quadruped-v1":
        return [
            JointKeyframe(seconds=0.8, targets={
                "FL_thigh": 0.9, "FL_calf": -1.8,
                "FR_thigh": 0.9, "FR_calf": -1.8,
                "RL_thigh": 0.9, "RL_calf": -1.8,
                "RR_thigh": 0.9, "RR_calf": -1.8,
            }),
            JointKeyframe(seconds=1.0, targets={
                "FL_thigh": 1.25, "FL_calf": -2.2,
                "FR_thigh": 1.25, "FR_calf": -2.2,
                "RL_thigh": 0.75, "RL_calf": -1.55,
                "RR_thigh": 0.75, "RR_calf": -1.55,
            }),
            JointKeyframe(seconds=1.0, targets={
                "FL_thigh": 0.85, "FL_calf": -1.75,
                "FR_thigh": 0.85, "FR_calf": -1.75,
                "RL_thigh": 0.85, "RL_calf": -1.75,
                "RR_thigh": 0.85, "RR_calf": -1.75,
            }),
        ]
    return [JointKeyframe(seconds=2.5, targets={})]


def simulate_general_world(program: GeneralWorldProgram, *, frequency: int = DEFAULT_FREQUENCY) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run MuJoCo physics simulation for a GeneralWorldProgram and return (artifact, verification)."""
    xml_str = build_general_xml(program)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)

    emb = program.embodiment
    # Initialize robot standing posture
    if emb == "unitree-go2-quadruped-v1":
        # Set freejoint pos/quat & standing leg qpos
        rx, ry, rz = program.robot_position
        actual_z = rz if rz > 0.05 else 0.30
        quat = euler_xyz_to_quat([0.0, 0.0, program.robot_yaw])
        data.qpos[0:3] = [rx, ry, actual_z]
        data.qpos[3:7] = quat
        home_legs = [0.0, 0.9, -1.8] * 4
        for idx, val in enumerate(home_legs):
            if 7 + idx < model.nq:
                data.qpos[7 + idx] = val
    elif emb == "unitree-g1-humanoid-v1":
        neutral = _initial_actuator_targets(model, emb)
        for i in range(model.nu):
            jnt_id = int(model.actuator_trnid[i, 0])
            if 0 <= jnt_id < model.njnt:
                qadr = int(model.jnt_qposadr[jnt_id])
                if qadr < model.nq:
                    data.qpos[qadr] = neutral[i]
            data.ctrl[i] = neutral[i]
    elif emb == "franka-freeform-v1":
        neutral = _initial_actuator_targets(model, emb)
        for i in range(min(7, model.nq)):
            data.qpos[i] = neutral[i]
        if model.nq >= 9:
            data.qpos[7] = 0.04
            data.qpos[8] = 0.04
        data.ctrl[:min(model.nu, len(neutral))] = neutral[:model.nu]
    mujoco.mj_forward(model, data)

    # Map actuator names -> indices
    act_index = {model.actuator(i).name: i for i in range(model.nu)}
    act_joint_qpos = [int(model.jnt_qposadr[model.actuator_trnid[i, 0]]) if 0 <= model.actuator_trnid[i, 0] < model.njnt else -1 for i in range(model.nu)]
    act_joint_dof = [int(model.jnt_dofadr[model.actuator_trnid[i, 0]]) if 0 <= model.actuator_trnid[i, 0] < model.njnt else -1 for i in range(model.nu)]

    keyframes = program.joint_keyframes or _default_keyframes(emb)
    base_targets = _initial_actuator_targets(model, emb)
    proxies = _build_viewport_proxies(model)

    # Identify tracked reference body for 'ee' & primary dynamic object for 'cube'
    track_body = -1
    for candidate in ("hand", "right_wrist_yaw_link", "torso_link", "pelvis", "base"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, candidate)
        if bid >= 0:
            track_body = bid
            break
    dyn_bodies = [
        (obj.id, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"dyn_{obj.id}"))
        for obj in program.dynamic_objects
    ]
    dyn_bodies = [(oid, bid) for oid, bid in dyn_bodies if bid >= 0]

    dt = float(model.opt.timestep)
    substeps = max(1, int(round((1.0 / frequency) / dt)))
    frames: list[dict[str, Any]] = []
    actions_log: list[dict[str, Any]] = []
    sim_time = 0.0
    prev_target = base_targets.copy()
    max_joint_motion = 0.0
    initial_qpos = data.qpos.copy()

    def record_frame() -> None:
        ee_pos = _vec(data.xpos[track_body]) if track_body >= 0 else [0.0, 0.0, 0.5]
        obj_map: dict[str, Any] = {}
        cube_pos = [0.0, 0.0, 0.05]
        cube_speed = 0.0
        for idx, (oid, bid) in enumerate(dyn_bodies):
            pos = data.xpos[bid]
            vel = data.cvel[bid, 3:6]
            spd = float(np.linalg.norm(vel))
            obj_map[oid] = {
                "position": _vec(pos),
                "extent": [0.05, 0.05, 0.05],
                "speed": round(spd, 4),
                "attached": False,
            }
            if idx == 0:
                cube_pos = _vec(pos)
                cube_speed = round(spd, 4)
        frames.append({
            "t": round(sim_time, 4),
            "ee": ee_pos,
            "cube": cube_pos,
            "cube_speed": cube_speed,
            "attached": False,
            "closed": False,
            "qpos": _vec(data.qpos),
            "geoms": _capture_viewport_geoms(data, proxies),
            "objects": obj_map,
            "embodiment": emb,
        })

    record_frame()

    if emb == "franka-freeform-v1" and program.ee_waypoints:
        cur_q = data.qpos[:7].copy()
        cur_grip = 1.0
        for wp in program.ee_waypoints:
            target_q = _solve_franka_ik(model, cur_q, np.asarray(wp.position, dtype=float), franka_rot(wp.euler_xyz))
            steps = max(1, int(round(wp.seconds * frequency)))
            actions_log.append(wp.model_dump())
            for s in range(1, steps + 1):
                alpha = 0.5 - 0.5 * math.cos(math.pi * s / steps)
                q_cmd = (1.0 - alpha) * cur_q + alpha * target_q
                g_cmd = ((1.0 - alpha) * cur_grip + alpha * wp.gripper) * 255.0
                for _ in range(substeps):
                    data.ctrl[:7] = q_cmd
                    if model.nu >= 8:
                        data.ctrl[7] = g_cmd
                    mujoco.mj_step(model, data)
                    sim_time += dt
                max_joint_motion = max(max_joint_motion, float(np.max(np.abs(data.qpos - initial_qpos))))
                record_frame()
            cur_q = target_q
            cur_grip = wp.gripper
    else:
        for kf in keyframes:
            next_target = base_targets.copy()
            for act_name, val in kf.targets.items():
                idx = act_index.get(act_name)
                if idx is not None:
                    lo, hi = model.actuator_ctrlrange[idx]
                    if emb == "unitree-go2-quadruped-v1":
                        jnt_id = int(model.actuator_trnid[idx, 0])
                        if 0 <= jnt_id < model.njnt and model.jnt_limited[jnt_id]:
                            jlo, jhi = model.jnt_range[jnt_id]
                            val = float(np.clip(val, jlo, jhi))
                    elif hi > lo:
                        val = float(np.clip(val, lo, hi))
                    next_target[idx] = val
            steps = max(1, int(round(kf.seconds * frequency)))
            actions_log.append({"seconds": kf.seconds, "targets": dict(kf.targets)})
            for s in range(1, steps + 1):
                alpha = 0.5 - 0.5 * math.cos(math.pi * s / steps)
                cmd = (1.0 - alpha) * prev_target + alpha * next_target
                for _ in range(substeps):
                    if emb == "unitree-go2-quadruped-v1":
                        for i in range(model.nu):
                            qadr, dadr = act_joint_qpos[i], act_joint_dof[i]
                            if qadr >= 0 and dadr >= 0:
                                tau = 40.0 * (cmd[i] - data.qpos[qadr]) - 1.8 * data.qvel[dadr]
                                lo, hi = model.actuator_ctrlrange[i]
                                data.ctrl[i] = float(np.clip(tau, lo, hi))
                    elif model.nu > 0:
                        data.ctrl[:] = cmd
                    mujoco.mj_step(model, data)
                    sim_time += dt
                if len(data.qpos) == len(initial_qpos):
                    max_joint_motion = max(max_joint_motion, float(np.max(np.abs(data.qpos - initial_qpos))))
                record_frame()
            prev_target = next_target

    # Physics stability & outcome checks (explicit, measurable, no fake pass)
    finite_ok = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
    upright_ok = True
    upright_detail = "World physics remained finite and bounded."
    if emb == "unitree-g1-humanoid-v1":
        pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        if pelvis_id >= 0:
            pz = float(data.xpos[pelvis_id, 2])
            upright_ok = pz >= 0.45
            upright_detail = f"Unitree G1 pelvis height at end of rollout: {pz:.2f} m (standing threshold ≥ 0.45 m)."
    elif emb == "unitree-go2-quadruped-v1":
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if base_id >= 0:
            bz = float(data.xpos[base_id, 2])
            upright_ok = bz >= 0.14
            upright_detail = f"Unitree Go2 body height at end of rollout: {bz:.2f} m (standing threshold ≥ 0.14 m)."

    fixture_states = [measure_joint_state(model, data, fx.name) for fx in program.articulated_fixtures]
    outcomes = [
        {
            "id": "simulation_stable",
            "status": "pass" if finite_ok else "fail",
            "explanation": "All MuJoCo joint positions and velocities stayed finite throughout simulation."
            if finite_ok else "Simulation diverged with non-finite physics state.",
            "timestamps": [frames[-1]["t"]],
        },
        {
            "id": "robot_posture",
            "status": "pass" if upright_ok else "fail",
            "explanation": upright_detail,
            "timestamps": [frames[-1]["t"]],
        },
        {
            "id": "motion_executed",
            "status": "pass" if (max_joint_motion > 0.02 or emb == "general-world-v1" or model.nu == 0) else "unknown",
            "explanation": f"Peak joint excursion was {max_joint_motion:.2f} rad across {len(frames)} frames ({frames[-1]['t']:.2f} s).",
            "timestamps": [0.0, frames[-1]["t"]],
        },
    ]
    overall = "fail" if any(o["status"] == "fail" for o in outcomes) else ("pass" if all(o["status"] == "pass" for o in outcomes) else "needs_review")
    verification = {
        "status": overall,
        "summary": f"{program.name} simulated in MuJoCo ({emb}, {len(frames)} frames, {frames[-1]['t']:.2f}s).",
        "outcomes": outcomes,
        "fixtures": fixture_states,
    }
    task_doc = {
        "id": f"general-{emb}",
        "version": 1,
        "name": program.name,
        "description": program.description,
        "embodiment": emb,
        "requirements": [
            {"id": "simulation_stable", "label": "Physics stability", "required": True, "definition": "All joint states remain finite."},
            {"id": "robot_posture", "label": "Robot posture", "required": True, "definition": "Robot remains upright above standing threshold."},
            {"id": "motion_executed", "label": "Motion executed", "required": True, "definition": "Joints execute commanded keyframes smoothly."},
        ],
        "success": "All required simulation checks pass.",
    }
    artifact = {
        "xml": xml_str,
        "frames": frames,
        "actions": actions_log,
        "frequency": frequency,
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
        "general_world": program.model_dump(exclude_none=True),
    }
    return artifact, verification


def _extract_blender_geoms(artifact: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract ALL visible MuJoCo geoms (including full Menagerie CAD meshes) for Blender Cycles."""
    model = mujoco.MjModel.from_xml_string(artifact["xml"])
    data = mujoco.MjData(model)
    data.qpos[:] = artifact["frames"][0]["qpos"]
    mujoco.mj_forward(model, data)
    result = []
    for i in range(model.ngeom):
        if model.geom_group[i] >= 3:
            continue
        color = (model.mat_rgba[model.geom_matid[i]] if model.geom_matid[i] >= 0 else model.geom_rgba[i]).tolist()
        if color[3] <= 0.01:
            continue
        gtype = int(model.geom_type[i])
        kind = {
            int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
            int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
            int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
            int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
            int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
            int(mujoco.mjtGeom.mjGEOM_BOX): "box",
        }.get(gtype, "box")
        name = model.geom(i).name or f"geom_{i}"
        geom: dict[str, Any] = {
            "name": name,
            "type": kind,
            "position": data.geom_xpos[i].tolist(),
            "matrix": data.geom_xmat[i].tolist(),
            "size": model.geom_size[i].tolist(),
            "color": color,
        }
        if kind == "mesh":
            mid = int(model.geom_dataid[i])
            start, count = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            fstart, fcount = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
            geom["vertices"] = model.mesh_vert[start:start + count].tolist()
            geom["faces"] = model.mesh_face[fstart:fstart + fcount].tolist()
        result.append(geom)
    return result


def render_general_world_blender(
    program: GeneralWorldProgram,
    artifact: dict[str, Any],
    spec: dict[str, Any],
    verification: dict[str, Any],
    *,
    event: threading.Event | None = None,
    progress=None,
) -> dict[str, Any]:
    """Render a photoreal Cycles preview & downloadable .blend for ANY general world."""
    from studio import blender_adapter as ba
    from studio.authoring import AuthorError, check_cancel

    event = event or threading.Event()
    progress = progress or (lambda _msg: None)
    state = ba.status()
    if not state["configured"]:
        raise AuthorError(state["message"])

    build_id = uuid.uuid4().hex
    folder = ba.build_folder(build_id)
    folder.mkdir(parents=True)
    try:
        design = program.model_dump(exclude_none=True)
        (folder / "design.json").write_text(json.dumps(design, indent=2))
        geoms = _extract_blender_geoms(artifact)
        (folder / "fixture.json").write_text(json.dumps(geoms))
        # Empty base build so preview opens a fresh Blender scene cleanly
        (folder / "manifest.json").write_text(json.dumps({
            "format": "studio-blender-general-v1",
            "blender_version": state.get("version") or "5.x",
            "units": "metres",
            "up_axis": "Z",
            "collision_method": "MuJoCo native geometry",
            "meshes": [],
        }, indent=2))
        if program.embodiment in ("unitree-g1-humanoid-v1", "unitree-go2-quadruped-v1"):
            robot_dir = "unitree_g1" if program.embodiment == "unitree-g1-humanoid-v1" else "unitree_go2"
            license_path = menagerie_folder(robot_dir) / "LICENSE"
            if license_path.is_file():
                (folder / "ROBOT_ASSETS_LICENSE.txt").write_text(
                    f"MuJoCo Menagerie {robot_dir} assets\n"
                    f"Source: https://github.com/google-deepmind/mujoco_menagerie\n"
                    f"Commit: {ASSET_COMMIT}\n\n" + license_path.read_text()
                )
        progress("Rendering photoreal Blender Cycles preview of the 3D world and robot.")
        check_cancel(event)
        ba.run_worker("preview", folder, event)
        if not (folder / "preview.png").is_file():
            raise ValueError("Blender returned no preview image")
        mesh_count = sum(1 for g in geoms if g["type"] == "mesh")
        prim_count = len(geoms) - mesh_count
        metadata = {
            "build_id": build_id,
            "version": state.get("version") or "5.x",
            "program": design,
            "asset_ids": [],
            "visual_meshes": mesh_count,
            "collision_shapes": prim_count,
            "preview_url": f"/api/blender/builds/{build_id}/preview.png",
            "blend_url": f"/api/blender/builds/{build_id}/scene.blend",
            "bundle_url": f"/api/blender/builds/{build_id}/bundle.zip",
            "collision_method": "MuJoCo native geometry",
        }
        (folder / "scene.xml").write_text(artifact["xml"])
        (folder / "simulation.json").write_text(json.dumps({
            "spec": spec,
            "task": artifact["task"],
            "verification": verification,
            "frequency": artifact["frequency"],
            "actions": artifact["actions"],
            "qpos": [f["qpos"] for f in artifact["frames"]],
            "blender": metadata,
        }, indent=2))
        with zipfile.ZipFile(folder / "bundle.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
            for fname in ("scene.blend", "preview.png", "manifest.json", "design.json", "simulation.json", "scene.xml"):
                if (folder / fname).is_file():
                    bundle.write(folder / fname, fname)
            if (folder / "ROBOT_ASSETS_LICENSE.txt").is_file():
                bundle.write(folder / "ROBOT_ASSETS_LICENSE.txt", "ROBOT_ASSETS_LICENSE.txt")
        (folder / "complete").write_text("ready")
        return metadata
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def compile_general_world(
    program: GeneralWorldProgram,
    task: dict | None = None,
    embodiment: str | None = None,
    *,
    render_blender: bool = False,
    event: threading.Event | None = None,
    progress=None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compile, simulate in MuJoCo, and optionally render in Blender Cycles."""
    if embodiment and embodiment in GENERAL_EMBODIMENTS:
        program = program.model_copy(update={"embodiment": embodiment})
    if progress:
        progress(f"Simulating {program.embodiment} world in MuJoCo.")
    artifact, verification = simulate_general_world(program)
    spec = {
        **program.model_dump(exclude_none=True),
        "scene": artifact["scene"],
        "waypoints": [],
    }
    if render_blender:
        artifact["blender"] = render_general_world_blender(
            program, artifact, spec, verification, event=event, progress=progress
        )
    return spec, artifact, verification


def humanoid_workshop_template() -> GeneralWorldProgram:
    """Built-in working Unitree G1 humanoid in a workshop environment."""
    return GeneralWorldProgram(
        name="Unitree G1 humanoid workshop",
        description="Unitree G1 humanoid standing beside a workshop bench with crates, shelving, and an articulated storage drawer while performing a greeting and reach motion.",
        assumptions=[
            "Built-in Unitree G1 humanoid template using official MuJoCo Menagerie meshes.",
            "Standing base stabilization is enabled so open-loop upper-body motion remains upright; disable stabilize_base for unconstrained free-floating balance tests.",
            "Geometry uses metric world coordinates (Z up).",
        ],
        embodiment="unitree-g1-humanoid-v1",
        robot_position=[0.0, 0.0, 0.0],
        robot_yaw=0.0,
        stabilize_base=True,
        floor_size=[4.5, 4.5],
        floor_color=[0.20, 0.23, 0.27, 1.0],
        structures=[
            WorldStructure(name="back_wall", shape="box", position=[1.6, 0.0, 1.2], size=[0.06, 2.6, 1.2], color=[0.28, 0.31, 0.36, 1.0]),
            WorldStructure(name="workbench_top", shape="box", position=[0.68, 0.0, 0.78], size=[0.32, 0.65, 0.03], color=[0.52, 0.39, 0.26, 1.0]),
            WorldStructure(name="bench_leg_fl", shape="box", position=[0.42, -0.58, 0.38], size=[0.03, 0.03, 0.38], color=[0.22, 0.24, 0.28, 1.0]),
            WorldStructure(name="bench_leg_fr", shape="box", position=[0.42, 0.58, 0.38], size=[0.03, 0.03, 0.38], color=[0.22, 0.24, 0.28, 1.0]),
            WorldStructure(name="bench_leg_bl", shape="box", position=[0.94, -0.58, 0.38], size=[0.03, 0.03, 0.38], color=[0.22, 0.24, 0.28, 1.0]),
            WorldStructure(name="bench_leg_br", shape="box", position=[0.94, 0.58, 0.38], size=[0.03, 0.03, 0.38], color=[0.22, 0.24, 0.28, 1.0]),
            WorldStructure(name="shelf_pillar_l", shape="cylinder", position=[1.25, -0.9, 0.85], size=[0.03, 0.03, 0.85], color=[0.32, 0.36, 0.42, 1.0]),
            WorldStructure(name="shelf_pillar_r", shape="cylinder", position=[1.25, 0.9, 0.85], size=[0.03, 0.03, 0.85], color=[0.32, 0.36, 0.42, 1.0]),
            WorldStructure(name="shelf_board_1", shape="box", position=[1.25, 0.0, 1.2], size=[0.22, 0.95, 0.02], color=[0.38, 0.42, 0.48, 1.0]),
        ],
        dynamic_objects=[
            WorldDynamicObject(id="orange_crate", shape="box", position=[0.62, -0.22, 0.88], size=[0.07, 0.07, 0.07], mass=0.4, color=[0.91, 0.42, 0.16, 1.0]),
            WorldDynamicObject(id="teal_canister", shape="cylinder", position=[0.64, 0.18, 0.89], size=[0.045, 0.045, 0.08], mass=0.25, color=[0.18, 0.65, 0.62, 1.0]),
            WorldDynamicObject(id="steel_sphere", shape="sphere", position=[0.58, 0.0, 0.86], size=[0.045, 0.045, 0.045], mass=0.3, color=[0.74, 0.78, 0.85, 1.0]),
        ],
        articulated_fixtures=[
            ArticulatedFixture(
                kind="drawer",
                name="bench_drawer",
                position=[0.68, 0.0, 0.64],
                size=[0.22, 0.24, 0.06],
                axis=[-1.0, 0.0, 0.0],
                color=[0.46, 0.34, 0.24, 1.0],
            )
        ],
        joint_keyframes=_default_keyframes("unitree-g1-humanoid-v1"),
    )


def quadruped_course_template() -> GeneralWorldProgram:
    """Built-in working Unitree Go2 quadruped in an obstacle course."""
    return GeneralWorldProgram(
        name="Unitree Go2 quadruped arena",
        description="Unitree Go2 quadruped standing in an indoor test arena with a ramp, low step platform, safety cones, and a ball.",
        assumptions=[
            "Built-in Unitree Go2 quadruped template using official MuJoCo Menagerie meshes.",
            "Joint PD control tracks standing and crouching leg keyframes in full free-floating dynamics.",
        ],
        embodiment="unitree-go2-quadruped-v1",
        robot_position=[0.0, 0.0, 0.0],
        robot_yaw=0.0,
        stabilize_base=False,
        floor_size=[5.0, 5.0],
        floor_color=[0.21, 0.24, 0.27, 1.0],
        structures=[
            WorldStructure(name="step_platform", shape="box", position=[1.15, 0.0, 0.08], size=[0.45, 0.65, 0.08], color=[0.36, 0.42, 0.48, 1.0]),
            WorldStructure(name="ramp", shape="box", position=[0.55, 0.0, 0.04], size=[0.28, 0.55, 0.02], euler_xyz=[0.0, -0.22, 0.0], color=[0.45, 0.50, 0.55, 1.0]),
            WorldStructure(name="cone_left", shape="cylinder", position=[0.75, -0.85, 0.18], size=[0.07, 0.07, 0.18], color=[0.92, 0.42, 0.14, 1.0]),
            WorldStructure(name="cone_right", shape="cylinder", position=[0.75, 0.85, 0.18], size=[0.07, 0.07, 0.18], color=[0.92, 0.42, 0.14, 1.0]),
        ],
        dynamic_objects=[
            WorldDynamicObject(id="arena_ball", shape="sphere", position=[0.55, -0.35, 0.11], size=[0.10, 0.10, 0.10], mass=0.35, color=[0.22, 0.68, 0.86, 1.0]),
        ],
        joint_keyframes=_default_keyframes("unitree-go2-quadruped-v1"),
    )


def general_world_template() -> GeneralWorldProgram:
    """Built-in freeform 3D room/physics scene without arm restrictions."""
    return GeneralWorldProgram(
        name="General 3D lab room",
        description="Freeform 3D laboratory room with walls, workbench, shelving, hinged storage box, and dynamic objects.",
        assumptions=[
            "Built-in general 3D world template (no fixed robot arm or tabletop boundary).",
            "Simulated directly in MuJoCo with metric world coordinates (Z up).",
        ],
        embodiment="general-world-v1",
        floor_size=[4.0, 4.0],
        floor_color=[0.22, 0.25, 0.28, 1.0],
        structures=[
            WorldStructure(name="rear_wall", shape="box", position=[0.0, 2.0, 1.25], size=[2.5, 0.06, 1.25], color=[0.30, 0.33, 0.38, 1.0]),
            WorldStructure(name="lab_table", shape="box", position=[0.0, 0.2, 0.38], size=[0.85, 0.45, 0.38], color=[0.35, 0.40, 0.44, 1.0]),
        ],
        dynamic_objects=[
            WorldDynamicObject(id="parcel_a", shape="box", position=[-0.25, 0.2, 0.86], size=[0.09, 0.09, 0.09], mass=0.5, color=[0.90, 0.45, 0.18, 1.0]),
            WorldDynamicObject(id="parcel_b", shape="cylinder", position=[0.28, 0.2, 0.86], size=[0.06, 0.06, 0.09], mass=0.3, color=[0.24, 0.62, 0.82, 1.0]),
        ],
        articulated_fixtures=[
            ArticulatedFixture(
                kind="hinge_lid",
                name="storage_chest",
                position=[0.0, 0.2, 0.85],
                size=[0.14, 0.10, 0.015],
                axis=[1.0, 0.0, 0.0],
                color=[0.48, 0.38, 0.26, 1.0],
            )
        ],
        joint_keyframes=[JointKeyframe(seconds=2.0, targets={})],
    )


def franka_pen_bag_template() -> GeneralWorldProgram:
    """Clean Franka Panda freeform workspace: pen + articulated pouch/bag (NO orange cube or tray)."""
    return GeneralWorldProgram(
        name="Franka pen into articulated bag",
        description="Clean Franka Panda arm on a custom bench (zero prefilled block or tray): opens a hinged/zippered pouch lid, picks up a pen, places it inside the bag, and closes the lid.",
        assumptions=[
            "Clean freeform Franka Panda scene with zero prefilled block-to-tray assets.",
            "Bag opening is modeled with a rigid hinged lid/zipper slider; deformable fabric is not simulated.",
        ],
        embodiment="franka-freeform-v1",
        robot_position=[-0.42, 0.0, 0.72],
        robot_yaw=0.0,
        floor_size=[4.0, 4.0],
        floor_color=[0.20, 0.23, 0.27, 1.0],
        structures=[
            WorldStructure(name="bench_top", shape="box", position=[0.0, 0.0, 0.70], size=[0.65, 0.45, 0.02], color=[0.30, 0.34, 0.38, 1.0]),
            WorldStructure(name="bench_leg_1", shape="box", position=[-0.58, -0.38, 0.34], size=[0.03, 0.03, 0.34], color=[0.20, 0.22, 0.26, 1.0]),
            WorldStructure(name="bench_leg_2", shape="box", position=[0.58, -0.38, 0.34], size=[0.03, 0.03, 0.34], color=[0.20, 0.22, 0.26, 1.0]),
            WorldStructure(name="bench_leg_3", shape="box", position=[-0.58, 0.38, 0.34], size=[0.03, 0.03, 0.34], color=[0.20, 0.22, 0.26, 1.0]),
            WorldStructure(name="bench_leg_4", shape="box", position=[0.58, 0.38, 0.34], size=[0.03, 0.03, 0.34], color=[0.20, 0.22, 0.26, 1.0]),
        ],
        dynamic_objects=[
            WorldDynamicObject(id="pen", shape="cylinder", position=[0.02, -0.18, 0.735], size=[0.01, 0.01, 0.075], euler_xyz=[0.0, math.pi / 2, 0.0], mass=0.03, color=[0.20, 0.45, 0.85, 1.0]),
        ],
        articulated_fixtures=[
            ArticulatedFixture(
                kind="hinge_lid",
                name="zipper_bag",
                position=[0.18, 0.14, 0.80],
                size=[0.11, 0.07, 0.01],
                axis=[1.0, 0.0, 0.0],
                base_height=0.07,
                color=[0.22, 0.42, 0.46, 1.0],
            )
        ],
        ee_waypoints=[
            EndEffectorWaypoint(position=[0.18, 0.18, 0.96], gripper=1.0, seconds=0.8),
            EndEffectorWaypoint(position=[0.18, 0.19, 0.84], gripper=0.0, seconds=0.8),
            EndEffectorWaypoint(position=[0.18, 0.08, 0.98], gripper=0.0, seconds=0.9),
            EndEffectorWaypoint(position=[0.02, -0.18, 0.90], gripper=1.0, seconds=0.8),
            EndEffectorWaypoint(position=[0.02, -0.18, 0.755], gripper=0.0, seconds=0.8),
            EndEffectorWaypoint(position=[0.02, -0.18, 0.94], gripper=0.0, seconds=0.7),
            EndEffectorWaypoint(position=[0.18, 0.14, 0.94], gripper=0.0, seconds=0.8),
            EndEffectorWaypoint(position=[0.18, 0.14, 0.82], gripper=1.0, seconds=0.8),
            EndEffectorWaypoint(position=[0.18, 0.14, 0.96], gripper=1.0, seconds=0.7),
        ],
    )


GENERAL_WORLD_RULES = """
You are authoring a GENERAL 3D MuJoCo + Blender world (NO prefilled orange cube, NO prefilled tray, NO locked block-to-tray task).
Build EXACTLY what the user asks for from scratch in metric 3D space (Z up, floor at z=0): rooms, workshops, bags/pouches with articulated lids or sliders, pens, tools, stairs, shelves, walls, ramps, and custom robot motions.

Use the GeneralWorldProgram schema:
- embodiment must match the selected robot_embodiment:
  * "unitree-g1-humanoid-v1": Unitree G1 29-DoF humanoid (1.3 m tall, pelvis at z=0.793 m, facing +X when robot_yaw=0).
    Animate with `joint_keyframes`: waist_yaw_joint, waist_pitch_joint, left/right_shoulder_pitch_joint, left/right_shoulder_roll_joint, left/right_shoulder_yaw_joint, left/right_elbow_joint, left/right_wrist_roll/pitch/yaw_joint, hand finger joints. Keep stabilize_base=true for upright upper-body tasks.
  * "unitree-go2-quadruped-v1": Unitree Go2 12-DoF quadruped (~0.35 m standing height, facing +X).
    Animate with `joint_keyframes`: FL/FR/RL/RR_hip, _thigh, _calf (standing neutral: hip=0.0, thigh=0.9, calf=-1.8).
  * "franka-freeform-v1": Clean Franka Panda 7-DoF arm + 2-finger gripper with ZERO prefilled block or tray! Place it on any table/bench or floor via `robot_position` (e.g. `[-0.42, 0.0, 0.72]` on a 0.72 m workbench) and animate the arm with `ee_waypoints` (`position` [x,y,z] in world meters, `euler_xyz` default `[3.14159, 0, 0]` pointing straight down, `gripper` 1.0=open / 0.0=closed, `seconds`).
  * "general-world-v1": Freeform 3D world with arbitrary static structures, dynamic objects, and articulated drawers/lids.
- Place static structures (tables, benches, walls, racks, stairs, pouch walls) in `structures` (up to 48).
- Place movable rigid bodies (pens, tools, balls, crates, cups) in `dynamic_objects` (up to 16), resting cleanly on surfaces (`z = surface_top + half_height`).
- Place working articulated drawers, sliders (e.g., zipper slider), or hinged lids (e.g., bag flap) in `articulated_fixtures` (up to 6).
"""
