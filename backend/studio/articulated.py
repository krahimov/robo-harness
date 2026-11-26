"""Declarative articulated MuJoCo fixtures and exact oriented box colliders.

Two building blocks for manipulation worlds that need more than axis-aligned
boxes:

* ``OrientedCollider`` compiles to a MuJoCo box ``<geom>`` whose quaternion is
  computed exactly from ``euler_xyz``. Rotated machinery, chutes, and guides no
  longer need a conservative axis-aligned approximation.
* ``ArticulatedFixture`` compiles to one top-level ``<body>`` containing a
  physical joint: a sliding ``drawer`` (open-top bin plus handle) or a
  ``hinge_lid`` (panel on a hinge above a static bin, plus handle).

Both are injected into any valid MuJoCo XML string with
``inject_articulated_xml``; ``measure_joint_state`` reads the live joint state.

Frame convention (documented because it fixes what ``size`` and
``handle_offset`` mean): each fixture has a local frame whose x axis is the
fixture ``axis`` (slide direction for drawers, hinge line for lids) and whose z
axis is as close to world +Z as possible. Quaternions use MuJoCo's
``w x y z`` order. ``euler_xyz`` uses MuJoCo's intrinsic ``xyz`` sequence,
matching ``mujoco.mju_euler2Quat(q, euler, "xyz")`` used elsewhere in the
studio.

Everything emitted here is rigid-body geometry with joint damping. It does not
model latches, springs, detents, or deformable parts.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from studio.schemas import StrictModel

NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_]{0,63}$"
_BOARD_DENSITY = 600.0  # kg/m^3, thin wooden boards
_WALL = 0.006  # m, drawer wall / base wall thickness upper bound
_HANDLE_HALF = 0.008  # m, handle bar half cross-section

def _vec3() -> Any:
    return Field(min_length=3, max_length=3)


def _color_default() -> list[float]:
    return [0.55, 0.4, 0.25, 1.0]


class OrientedCollider(StrictModel):
    """A solid box with an arbitrary orientation (half-extent ``size``)."""
    name: str = Field(pattern=NAME_PATTERN)
    position: list[float] = _vec3()
    size: list[float] = Field(min_length=3, max_length=3)
    euler_xyz: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    color: list[float] = Field(default_factory=lambda: [0.45, 0.5, 0.52, 1.0], min_length=4, max_length=4)
    friction: float = Field(default=1.0, ge=0.0, le=5.0)
    collidable: bool = True

    @model_validator(mode="after")
    def _check(self):
        if any(not 0.001 <= v <= 2.0 for v in self.size):
            raise ValueError("Collider half-extents must be within 0.001–2.0 m")
        if any(abs(v) > 5.0 for v in self.position):
            raise ValueError("Collider position must be within ±5 m")
        if any(abs(v) > 4 * math.pi for v in self.euler_xyz):
            raise ValueError("euler_xyz angles must be within ±4π rad")
        if any(not 0.0 <= v <= 1.0 for v in self.color):
            raise ValueError("Color components must be within 0–1")
        return self


class ArticulatedFixture(StrictModel):
    """Declarative drawer or hinged lid.

    ``position``: world position of the closed, centred moving panel (drawer bin
    centre, or lid centre when closed).
    ``size``: half-extents of that panel in the fixture-local frame (x along
    ``axis``). For a drawer x is its depth along the slide; for a lid x is its
    width along the hinge and y is its depth away from the hinge.
    ``axis``: slide direction (drawer; positive opens) or hinge line (lid;
    positive rotation lifts the lid).
    ``joint_range``: ``[lo, hi]`` metres (drawer) or radians (lid); defaults to
    ``[0, 1.6·size_x]`` and ``[0, π/2]``.
    ``handle_offset``: handle centre relative to the moving panel centre, in the
    fixture-local frame; defaults to a handle on the leading face / edge.
    """
    kind: Literal["drawer", "hinge_lid"]
    name: str = Field(pattern=NAME_PATTERN)
    position: list[float] = _vec3()
    size: list[float] = Field(min_length=3, max_length=3)
    axis: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0], min_length=3, max_length=3)
    joint_range: list[float] | None = Field(default=None, min_length=2, max_length=2)
    damping: float = Field(default=2.0, ge=0.0, le=1000.0)
    color: list[float] = Field(default_factory=_color_default, min_length=4, max_length=4)
    handle_offset: list[float] | None = Field(default=None, min_length=3, max_length=3)
    base_height: float = Field(default=0.06, ge=0.0, le=0.5, description="hinge_lid only: static bin height under the lid")

    @model_validator(mode="after")
    def _check(self):
        if any(not 0.005 <= v <= 1.0 for v in self.size):
            raise ValueError("Fixture half-extents must be within 0.005–1.0 m")
        if any(abs(v) > 5.0 for v in self.position):
            raise ValueError("Fixture position must be within ±5 m")
        if np.linalg.norm(self.axis) < 1e-6 or any(abs(v) > 1e6 for v in self.axis):
            raise ValueError("Fixture axis must be a non-zero vector")
        if any(not 0.0 <= v <= 1.0 for v in self.color):
            raise ValueError("Color components must be within 0–1")
        if self.joint_range is not None:
            lo, hi = self.joint_range
            if not lo < hi:
                raise ValueError("joint_range must satisfy lo < hi")
            limit = math.pi if self.kind == "hinge_lid" else 2.0
            if lo < -limit or hi > limit:
                raise ValueError(f"joint_range must stay within ±{limit:.4g} for a {self.kind}")
        if self.handle_offset is not None and any(abs(v) > 2.0 for v in self.handle_offset):
            raise ValueError("handle_offset must be within ±2 m")
        return self

    def resolved_range(self) -> tuple[float, float]:
        if self.joint_range is not None:
            return float(self.joint_range[0]), float(self.joint_range[1])
        if self.kind == "hinge_lid":
            return 0.0, math.pi / 2
        return 0.0, round(1.6 * self.size[0], 6)

    def resolved_handle_offset(self) -> list[float]:
        if self.handle_offset is not None:
            return [float(v) for v in self.handle_offset]
        sx, sy, sz = self.size
        if self.kind == "drawer":
            return [sx + _HANDLE_HALF, 0.0, 0.0]
        return [0.0, sy - 2 * _HANDLE_HALF, sz + _HANDLE_HALF]


# ---------------------------------------------------------------- math helpers

def _fmt(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def euler_xyz_to_quat(euler_xyz) -> np.ndarray:
    """MuJoCo intrinsic-xyz Euler angles -> unit quaternion ``(w, x, y, z)``, w >= 0."""
    def axis_quat(angle: float, index: int) -> np.ndarray:
        q = np.zeros(4)
        q[0] = math.cos(angle / 2)
        q[1 + index] = math.sin(angle / 2)
        return q

    def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        aw, ax, ay, az = a
        bw, bx, by, bz = b
        return np.array([
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ])

    rx, ry, rz = (float(v) for v in euler_xyz)
    q = mul(mul(axis_quat(rx, 0), axis_quat(ry, 1)), axis_quat(rz, 2))
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def _quat_from_matrix(m: np.ndarray) -> np.ndarray:
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=float)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def _local_frame(axis) -> np.ndarray:
    """Rotation (columns = local x, y, z in world) with local x along ``axis``."""
    x = np.asarray(axis, dtype=float)
    x = x / np.linalg.norm(x)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(x @ up)) > 0.999:
        up = np.array([1.0, 0.0, 0.0])
    y = np.cross(up, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def _box(name: str, local_pos, half, rot: np.ndarray, quat: np.ndarray, rgba, extra: str = "") -> str:
    pos = rot @ np.asarray(local_pos, dtype=float)
    return (f'<geom name="{name}" type="box" size="{_fmt(half)}" pos="{_fmt(pos)}" '
            f'quat="{_fmt(quat)}" rgba="{_fmt(rgba)}" density="{_BOARD_DENSITY:g}"{extra}/>')


# ------------------------------------------------------------------- compilers

def oriented_collider_xml(collider: OrientedCollider) -> str:
    """Exact oriented box ``<geom>`` (quaternion from ``euler_xyz``)."""
    collider = OrientedCollider.model_validate(collider)
    quat = euler_xyz_to_quat(collider.euler_xyz)
    contact = int(collider.collidable)
    return (f'<geom name="{collider.name}" type="box" size="{_fmt(collider.size)}" pos="{_fmt(collider.position)}" '
            f'quat="{_fmt(quat)}" rgba="{_fmt(collider.color)}" friction="{collider.friction:.6g} 0.005 0.0001" '
            f'contype="{contact}" conaffinity="{contact}"/>')


def articulated_fixture_xml(fixture: ArticulatedFixture, *, angle_unit: Literal["degree", "radian"] = "degree") -> str:
    """One top-level ``<body>`` holding a slide (drawer) or hinge (lid) joint.

    ``angle_unit`` must match the target model's ``<compiler angle=...>``
    (MuJoCo's default is ``degree``): hinge ranges are written in that unit.
    ``joint_range`` on the fixture is always radians for lids.

    Joint name is ``<name>_joint``; the moving body is ``<name>``; the handle
    geom is ``<name>_handle``. For ``hinge_lid`` the top-level body is the
    static base ``<name>_base`` and the moving lid body is its child.
    """
    fx = ArticulatedFixture.model_validate(fixture)
    sx, sy, sz = fx.size
    rot = _local_frame(fx.axis)
    quat = _quat_from_matrix(rot)
    axis = np.asarray(fx.axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    lo, hi = fx.resolved_range()
    handle_off = np.asarray(fx.resolved_handle_offset(), dtype=float)
    handle_color = [min(1.0, c * 0.55) for c in fx.color[:3]] + [fx.color[3]]
    joint_type = "slide" if fx.kind == "drawer" else "hinge"
    emit_range = [math.degrees(lo), math.degrees(hi)] if fx.kind == "hinge_lid" and angle_unit == "degree" else [lo, hi]
    joint = (f'<joint name="{fx.name}_joint" type="{joint_type}" axis="{_fmt(axis)}" limited="true" '
             f'range="{_fmt(emit_range)}" damping="{fx.damping:.6g}"/>')

    if fx.kind == "drawer":
        t = min(_WALL, sx / 2, sy / 2, sz / 2)
        geoms = [
            _box(f"{fx.name}_floor", [0, 0, -sz + t], [sx, sy, t], rot, quat, fx.color),
            _box(f"{fx.name}_wall_front", [sx - t, 0, 0], [t, sy, sz], rot, quat, fx.color),
            _box(f"{fx.name}_wall_back", [-sx + t, 0, 0], [t, sy, sz], rot, quat, fx.color),
            _box(f"{fx.name}_wall_left", [0, sy - t, 0], [sx, t, sz], rot, quat, fx.color),
            _box(f"{fx.name}_wall_right", [0, -sy + t, 0], [sx, t, sz], rot, quat, fx.color),
        ]
        handle_half = [_HANDLE_HALF, min(0.5 * sy, 0.06), _HANDLE_HALF]
        geoms.append(_box(f"{fx.name}_handle", handle_off, handle_half, rot, quat, handle_color))
        pos = np.asarray(fx.position, dtype=float)
        return f'<body name="{fx.name}" pos="{_fmt(pos)}">{joint}{"".join(geoms)}</body>'

    # hinge_lid: static base under the lid; hinge line on the lid's back (-y) edge.
    t = min(_WALL, sx / 2, sy / 2)
    base: list[str] = []
    if fx.base_height > 0:
        h = fx.base_height / 2
        zc = -sz - h
        base = [
            _box(f"{fx.name}_base_floor", [0, 0, zc - h + t], [sx, sy, t], rot, quat, fx.color),
            _box(f"{fx.name}_base_front", [0, sy - t, zc], [sx, t, h], rot, quat, fx.color),
            _box(f"{fx.name}_base_back", [0, -sy + t, zc], [sx, t, h], rot, quat, fx.color),
            _box(f"{fx.name}_base_left", [sx - t, 0, zc], [t, sy, h], rot, quat, fx.color),
            _box(f"{fx.name}_base_right", [-sx + t, 0, zc], [t, sy, h], rot, quat, fx.color),
        ]
    hinge_origin = rot @ np.array([0.0, -sy, 0.0])
    # Child-frame (hinge origin) coordinates: lid centre sits at +sy along local y.
    lid_centre = np.array([0.0, sy, 0.0])
    lid = _box(f"{fx.name}_panel", lid_centre, [sx, sy, sz], rot, quat, fx.color)
    handle_half = [min(0.5 * sx, 0.06), _HANDLE_HALF, _HANDLE_HALF]
    handle = _box(f"{fx.name}_handle", lid_centre + handle_off, handle_half, rot, quat, handle_color)
    pos = np.asarray(fx.position, dtype=float)
    child = f'<body name="{fx.name}" pos="{_fmt(hinge_origin)}">{joint}{lid}{handle}</body>'
    return f'<body name="{fx.name}_base" pos="{_fmt(pos)}">{"".join(base)}{child}</body>'


def inject_articulated_xml(base_xml: str, *, fixtures: list[ArticulatedFixture], colliders: list[OrientedCollider]) -> str:
    """Return ``base_xml`` with fixtures and colliders appended to ``<worldbody>``.

    Raises ``ValueError`` for malformed XML, a missing ``<worldbody>``, or any
    name that would collide with an existing or injected body/geom/joint.
    """
    try:
        root = ET.fromstring(base_xml)
    except ET.ParseError as exc:
        raise ValueError(f"Base MuJoCo XML is not well-formed: {exc}") from exc
    world = root.find("worldbody")
    if root.tag != "mujoco" or world is None:
        raise ValueError("Base XML must be a <mujoco> document with a <worldbody>")

    compiler = root.find("compiler")
    angle_unit = compiler.get("angle", "degree") if compiler is not None else "degree"
    if angle_unit not in {"degree", "radian"}:
        raise ValueError("Unsupported <compiler angle> value")

    taken = {el.get("name") for el in root.iter() if el.tag in {"body", "geom", "joint"} and el.get("name")}
    new_elements: list[ET.Element] = []
    for collider in colliders:
        element = ET.fromstring(oriented_collider_xml(collider))
        new_elements.append(element)
    for fixture in fixtures:
        new_elements.append(ET.fromstring(articulated_fixture_xml(fixture, angle_unit=angle_unit)))

    for element in new_elements:
        for el in element.iter():
            name = el.get("name")
            if el.tag in {"body", "geom", "joint"} and name:
                if name in taken:
                    raise ValueError(f"Name '{name}' collides with an existing or injected element")
                taken.add(name)
        world.append(element)
    return ET.tostring(root, encoding="unicode")


def measure_joint_state(model, data, fixture_name: str) -> dict[str, Any]:
    """Live joint position and normalized open fraction in ``[0, 1]``."""
    import mujoco

    joint_name = f"{fixture_name}_joint"
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise KeyError(f"No articulated fixture named '{fixture_name}'")
    jtype = int(model.jnt_type[joint_id])
    if jtype not in (int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE)):
        raise ValueError(f"Joint '{joint_name}' is not a slide or hinge joint")
    lo, hi = (float(v) for v in model.jnt_range[joint_id])
    position = float(data.qpos[model.jnt_qposadr[joint_id]])
    velocity = float(data.qvel[model.jnt_dofadr[joint_id]])
    span = hi - lo
    fraction = float(np.clip((position - lo) / span, 0.0, 1.0)) if span > 1e-12 else 0.0
    state: dict[str, Any] = {
        "name": fixture_name,
        "joint": joint_name,
        "kind": "drawer" if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE) else "hinge_lid",
        "position": position,
        "unit": "m" if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE) else "rad",
        "velocity": velocity,
        "range": [lo, hi],
        "open_fraction": fraction,
    }
    handle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{fixture_name}_handle")
    if handle_id >= 0:
        state["handle_position"] = [float(v) for v in data.geom_xpos[handle_id]]
    return state
