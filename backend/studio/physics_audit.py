"""Physics gate for code-native scenes, measured by the harness and not by the scene's author.

A code scene supplies its own task checks (`measure_outcome`), so a scene can
pass them while bypassing physics: the controller sets an object's pose, a
weld is switched on, or a wall's collision is switched off and the arm sweeps
through it. `physics_gate` measures two things the author cannot edit and
returns them as two extra verification checks:

- `physics_actuators_only`: the scene is run once more through the rollout
  runner (`code_rollout.run_episode(mode="teacher", strict=False)`), which
  compares the simulator state before and after every controller call. The
  check fails when `step_control` or `measure_outcome` changed anything but
  `data.ctrl` (positions, velocities, actuator state, time, mocap poses,
  equality toggles, applied forces) or when a `model.*` field changed.
- `physics_no_penetration`: the recorded motion (the `qpos` of every preview
  frame) is replayed kinematically and the depth to which shapes pass into each
  other is measured with `mj_geomDistance`, which does not depend on the
  model's collision settings. A pair fails when it goes more than 1.5 cm deeper
  than it was on the first frame and either nothing in the engine can stop the
  two shapes (one frame is enough) or the overlap lasts 0.1 s or longer.

What is compared. Every body is one of: `robot` (any body of a kinematic tree
that an actuator acts on, its fixed base included), `object` (a tree whose root
has a free joint and no actuator), `mechanism` (a passive jointed body such as
a drawer or a door) or `static`. Two shapes are compared when they are in
different kinematic trees, at least one can move, and at least one belongs to
a robot or an object. "The engine can stop them" means the two geoms collide,
or, for a geom that does not collide itself, that collision geoms on its body
collide with the other shape (`can_collide`).

Decisions that differ from the first prototype, with the measurement behind each
(61 authored scenes on the live backend, 2026-11-23):

- A robot is not compared with its own fixed base. The prototype classed a
  Panda's `link0` as environment and reported `link6` 5.2 cm inside it on a
  scene whose real fault was a link pressed into the table.
- A brief overlap of two shapes that can collide is allowed. MuJoCo contacts
  are soft: a box dropped 0.5 m sinks 2.2 cm into the floor and is over the
  limit for 0.034 s; from 1.5 m, 4.0 cm for 0.056 s. Without the 0.1 s rule a
  walking Go2 scene with no fault failed on one foot impact of 1.55 cm.
- A robot link's visual mesh is measured through its collision geoms only when
  they are about as large as the mesh. Measuring every visual mesh as its
  convex hull failed the built-in Go2 example (the hull of a bent calf sits
  1.6 cm in the floor while the foot stands on it); always using the collision
  geoms let a scene pass whose author had switched off every collision geom on
  the hand and added one 1.2 cm sphere, while the hand went 3.2 cm into a lid.

Limits, stated plainly:

- Only what the scene shows is checked: geoms in groups 0-2 with alpha above
  0.01, the same set the viewer draws, plus planes. Height fields and SDF geoms
  are skipped and counted in `skipped_geoms`.
- Meshes are measured as their convex hulls, as MuJoCo collides them. An
  object resting inside a concave mesh (a bowl or a bin modelled as one mesh)
  reads as deep inside it, and so does a part cradled in the hollow of a robot
  link whose collision geoms are much smaller than its visual mesh.
- A collision geom that covers half of a visual mesh's bounding box on every
  axis is accepted as its stand-in (`MESH_COVERAGE`). A link whose collision
  shape was shrunk to just above that is measured by the smaller shape.
- Shapes that are in each other on the first frame are forgiven up to that
  depth for the whole run (a base bolted into a table, a peg that starts in
  its hole). A scene that starts with two shapes fully merged is not caught
  for that pair.
- A translucent shape (alpha below 0.5) that cannot collide is treated as a
  marker, for example a goal zone, and ignored. Opaque non-colliding shapes
  are checked.
- Not checked: a robot against itself or anything else in its own kinematic
  tree (so scenery parented under the robot's root body is skipped too),
  mechanisms against static shapes or other mechanisms, and anything that
  happens between two recorded frames (the preview records 10 to 30 frames a
  second, so a thin wall crossed in under one frame is missed).
- Extremely soft contact settings (a `solref` time constant of several tenths
  of a second) that leave a part resting more than 1.5 cm inside a surface
  fail, although no rule was broken in the engine's terms. So does a gripper
  or suction pad driven hard enough to stay that deep in what it presses on.
- Mocap bodies are checked at their model pose: the recording holds joint
  positions only. Moving a mocap body is a state write and fails the other
  check.
- The state-write audit is a second run of the scene. A controller that draws
  unseeded random numbers can behave differently in it than in the preview.
- The gate checks that motion comes from actuators and contact. It does not
  judge whether the actuators are plausible: a part mounted on its own
  actuated joints, an adhesion actuator with an enormous gain or margin,
  gravity compensation, zero gravity and always-on welds all pass.
- The vector policy's size limits (512 observation values, 64 actuators) do
  not apply to the audit; only the episode memory limit does. Any audit that
  could not run or did not finish reports `unknown` with the reason, never
  `pass`.

Cost: one extra simulation of the scene and one kinematic replay, run side by
side in sandbox subprocesses with wall-clock limits (`WRITES_TIMEOUT_SECONDS`,
`GEOMETRY_TIMEOUT_SECONDS`, `GATE_DEADLINE_SECONDS`). The extra simulation
shares the rollout subprocess slots with Teacher -> Student runs and waits for
one when they are all in use.

This file is also the sandbox entry point for the replay:
`python physics_audit.py <job_dir>` reads `job.json` and writes `result.json`.
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

CHECK_ACTUATORS = "physics_actuators_only"
CHECK_PENETRATION = "physics_no_penetration"
PHYSICS_CHECK_IDS = (CHECK_ACTUATORS, CHECK_PENETRATION)

PENETRATION_LIMIT_M = 0.015
SUSTAIN_SECONDS = 0.1
VISIBLE_ALPHA = 0.01
MARKER_ALPHA = 0.5
MESH_COVERAGE = 0.5
MAX_REPORTED_VIOLATIONS = 5

GEOMETRY_BUDGET_SECONDS = 10.0   # CPU budget for the replay inside its subprocess
GEOMETRY_TIMEOUT_SECONDS = 25.0  # wall clock for that subprocess, model load included
WRITES_TIMEOUT_SECONDS = 30.0    # wall clock for the audit rollout, same as the preview's own limit
GATE_DEADLINE_SECONDS = 60.0     # everything, including the wait for a free rollout slot

_GEOM = mujoco.mjtGeom
_SUPPORTED_TYPES = frozenset(int(t) for t in (
    _GEOM.mjGEOM_PLANE, _GEOM.mjGEOM_SPHERE, _GEOM.mjGEOM_CAPSULE, _GEOM.mjGEOM_ELLIPSOID,
    _GEOM.mjGEOM_CYLINDER, _GEOM.mjGEOM_BOX, _GEOM.mjGEOM_MESH,
))
_PLANE = int(_GEOM.mjGEOM_PLANE)
_MESH = int(_GEOM.mjGEOM_MESH)
_FREE = int(mujoco.mjtJoint.mjJNT_FREE)

_KIND_RANK = {"robot": 0, "object": 1, "mechanism": 2, "static": 3}
_PAIR_LABELS = {
    ("robot", "robot"): "one robot into another",
    ("robot", "object"): "robot into an object",
    ("robot", "mechanism"): "robot into a mechanism",
    ("robot", "static"): "robot into the environment",
    ("object", "object"): "object into another object",
    ("object", "mechanism"): "object into a mechanism",
    ("object", "static"): "object into the environment",
}
_CHANNEL_TEXT = {
    "qpos": "`data.qpos`",
    "qvel": "`data.qvel`",
    "act": "`data.act`",
    "time": "`data.time`",
    "mocap": "mocap poses",
    "eq_active": "`data.eq_active` (weld or equality toggles)",
    "applied_force": "applied forces (`data.qfrc_applied` / `data.xfrc_applied`)",
}


# ---------------------------------------------------------------------------
# Model classification
# ---------------------------------------------------------------------------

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


def _can_move(model: mujoco.MjModel, body: int) -> bool:
    """False for a body welded to the world or to a mocap body (which only a state write can move)."""
    weld = int(model.body_weldid[body])
    return weld != 0 and int(model.body_mocapid[weld]) < 0


def classify_bodies(model: mujoco.MjModel) -> list[str]:
    """`robot`, `object`, `mechanism` or `static` for every body (see the module docstring)."""
    root = model.body_rootid
    robot_roots = {int(root[b]) for b in actuated_bodies(model) if b > 0}
    free_roots = {int(root[model.jnt_bodyid[j]]) for j in range(model.njnt) if int(model.jnt_type[j]) == _FREE}
    kinds = []
    for b in range(model.nbody):
        tree = int(root[b])
        if b == 0:
            kinds.append("static")
        elif tree in robot_roots:
            kinds.append("robot")
        elif not _can_move(model, b):
            kinds.append("static")
        elif tree in free_roots:
            kinds.append("object")
        else:
            kinds.append("mechanism")
    return kinds


def _alpha(model: mujoco.MjModel, geom: int) -> float:
    material = int(model.geom_matid[geom])
    return float(model.mat_rgba[material][3] if material >= 0 else model.geom_rgba[geom][3])


def _collides(model: mujoco.MjModel, geom: int) -> bool:
    return bool(model.geom_contype[geom] or model.geom_conaffinity[geom])


def _box_in_body(model: mujoco.MjModel, geom: int) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box of a geom in its body's frame, as (low corner, high corner)."""
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    rotation = rotation.reshape(3, 3)
    centre = model.geom_pos[geom] + rotation @ model.geom_aabb[geom, :3]
    half = np.abs(rotation) @ model.geom_aabb[geom, 3:]
    return centre - half, centre + half


def collision_coverage(model: mujoco.MjModel, geom: int, collision_geoms: list[int]) -> float:
    """How much of a geom's bounding box its body's collision geoms span, as the smallest fraction over the three axes."""
    low, high = _box_in_body(model, geom)
    boxes = [_box_in_body(model, g) for g in collision_geoms]
    span_low = np.min([box[0] for box in boxes], axis=0)
    span_high = np.max([box[1] for box in boxes], axis=0)
    shared = np.clip(np.minimum(high, span_high) - np.maximum(low, span_low), 0.0, None)
    return float(np.min(shared / np.maximum(high - low, 1e-9)))


def audited_geoms(model: mujoco.MjModel) -> tuple[list[int], dict[str, int]]:
    """The geoms whose overlaps are measured, and counts of what was left out or swapped.

    Every shown geom is measured as itself, with one exception. A shown mesh
    that cannot collide (the visual mesh of a robot link) is measured through
    its body's collision geoms when those span at least `MESH_COVERAGE` of the
    mesh's bounding box on every axis: a mesh is only available as its convex
    hull, which overstates a bent link, and the collision geoms are the shape
    the engine uses. When the collision geoms are much smaller than the mesh,
    or absent, the mesh's hull is measured, so a link whose collisions were
    stripped is still caught.
    """
    collision: dict[int, list[int]] = {}
    for g in range(model.ngeom):
        if _collides(model, g) and int(model.geom_type[g]) in _SUPPORTED_TYPES and int(model.geom_type[g]) != _PLANE:
            collision.setdefault(int(model.geom_bodyid[g]), []).append(g)
    chosen: dict[int, None] = {}
    skipped = {"markers": 0, "unsupported": 0, "meshes_measured_by_collision_geoms": 0, "meshes_measured_as_hull": 0}
    for g in range(model.ngeom):
        if int(model.geom_group[g]) >= 3:
            continue
        alpha = _alpha(model, g)
        if alpha <= VISIBLE_ALPHA:
            continue
        gtype = int(model.geom_type[g])
        if gtype not in _SUPPORTED_TYPES:
            skipped["unsupported"] += 1
            continue
        collides = _collides(model, g)
        if not collides and alpha < MARKER_ALPHA:
            skipped["markers"] += 1
            continue
        body = int(model.geom_bodyid[g])
        guards = collision.get(body) if (gtype == _MESH and not collides and body != 0) else None
        if guards and collision_coverage(model, g, guards) >= MESH_COVERAGE:
            skipped["meshes_measured_by_collision_geoms"] += 1
            for guard in guards:
                chosen.setdefault(guard, None)
        else:
            if gtype == _MESH:
                skipped["meshes_measured_as_hull"] += 1
            chosen.setdefault(g, None)
    return sorted(chosen), skipped


def _stand_ins(model: mujoco.MjModel, geom: int) -> list[int]:
    """The geoms through which the engine can stop the body that carries `geom`.

    A shown geom that collides stands for itself. One that does not (the visual
    mesh of a robot link, a decorative cap on a part) is guarded by the
    collision geoms of its own body, if the body is not the world and has any.
    """
    if _collides(model, geom):
        return [geom]
    body = int(model.geom_bodyid[geom])
    if body == 0:
        return [geom]
    others = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body and _collides(model, g)]
    return others or [geom]


def _filter_reason(model: mujoco.MjModel, g1: int, g2: int) -> str | None:
    """Why MuJoCo's contact filters keep these two geoms from colliding, or None when they can."""
    for p in range(model.npair):
        if {int(model.pair_geom1[p]), int(model.pair_geom2[p])} == {g1, g2}:
            return None
    b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
    low, high = min(b1, b2), max(b1, b2)
    if ((low << 16) + high) in {int(s) for s in model.exclude_signature}:
        return "a `<contact><exclude>` removes this body pair"
    c1, a1 = int(model.geom_contype[g1]), int(model.geom_conaffinity[g1])
    c2, a2 = int(model.geom_contype[g2]), int(model.geom_conaffinity[g2])
    if not ((c1 & a2) or (c2 & a1)):
        dead = [name for name, c, a in ((_geom_label(model, g1), c1, a1), (_geom_label(model, g2), c2, a2)) if not (c or a)]
        if dead:
            return " and ".join(f"`{name}`" for name in dead) + " " + ("has" if len(dead) == 1 else "have") + " contype=0 and conaffinity=0"
        return "their contype/conaffinity masks do not match"
    return None


def can_collide(model: mujoco.MjModel, g1: int, g2: int) -> tuple[bool, bool, str | None]:
    """Whether the engine can stop these two shapes from passing into each other.

    Returns `(collidable, direct, why_not)`. `direct` is True when the two
    geoms themselves collide; when only the collision geoms of their bodies do
    (see `_stand_ins`), the pair is collidable but not direct. `why_not`
    explains a pair that nothing can stop.
    """
    if int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
        return False, False, "contacts are switched off for the whole model (`<flag contact=\"disable\"/>`)"
    reason = _filter_reason(model, g1, g2)
    if reason is None:
        return True, True, None
    for x in _stand_ins(model, g1):
        for y in _stand_ins(model, g2):
            if (x, y) != (g1, g2) and _filter_reason(model, x, y) is None:
                return True, False, None
    return False, False, reason


def _geom_label(model: mujoco.MjModel, geom: int) -> str:
    name = model.geom(geom).name
    shown = int(model.geom_group[geom]) < 3 and _alpha(model, geom) > VISIBLE_ALPHA
    if name and shown:
        return name
    body = int(model.geom_bodyid[geom])
    return model.body(body).name or name or f"geom_{geom}"


# ---------------------------------------------------------------------------
# Penetration over the recorded motion
# ---------------------------------------------------------------------------

def measure_penetration(
    xml: str,
    times: list[float],
    qpos_frames: list[list[float]],
    *,
    limit_m: float = PENETRATION_LIMIT_M,
    sustain_s: float = SUSTAIN_SECONDS,
    budget_s: float | None = None,
) -> dict[str, Any]:
    """Replay recorded joint positions and measure how far shapes pass into each other.

    Returns `{"ok": False, "error": str}` when the replay cannot run, otherwise
    a report with `violations` (worst first, one per pair of names),
    `max_excess_m` (deepest overlap beyond the first frame among pairs that
    went over the limit, violation or not; 0 when none did), `max_brief_m`
    (deepest overlap over the limit that was too short to count), `complete`
    (False when `budget_s` ran out before the last frame) and bookkeeping counts.
    """
    started = time.perf_counter()
    try:
        model = mujoco.MjModel.from_xml_string(xml)
    except Exception as exc:  # the same XML compiled in the preview, so this is unexpected
        return {"ok": False, "error": f"the scene XML did not load for the replay ({type(exc).__name__}: {str(exc)[:200]})"}
    nq = int(model.nq)
    frames = [(float(t), np.asarray(q, dtype=float)) for t, q in zip(times, qpos_frames) if len(q) == nq]
    if not frames or not all(np.all(np.isfinite(q)) for _, q in frames):
        return {"ok": False, "error": "the recording has no usable joint-position frames"}

    kinds = classify_bodies(model)
    geoms, skipped = audited_geoms(model)
    body_of = model.geom_bodyid
    report: dict[str, Any] = {
        "ok": True,
        "limit_m": limit_m,
        "sustain_s": sustain_s,
        "bodies": {kind: sum(1 for k in kinds if k == kind) for kind in _KIND_RANK},
        "mocap_bodies": int(model.nmocap),
        "audited_geoms": len(geoms),
        "skipped_geoms": skipped,
        "frames": len(frames),
    }

    # Candidate pairs: different kinematic trees, at least one side can move, at least one robot or object.
    ids = np.asarray(geoms, dtype=int)
    if ids.size:
        bodies = body_of[ids]
        tree = model.body_rootid[bodies]
        mobile = np.asarray([_can_move(model, int(body)) for body in bodies])
        rank = np.asarray([_KIND_RANK[kinds[int(b)]] for b in bodies])
        plane = model.geom_type[ids] == _PLANE
        upper = np.triu(np.ones((ids.size, ids.size), dtype=bool), k=1)
        keep = (
            upper
            & (tree[:, None] != tree[None, :])
            & (mobile[:, None] | mobile[None, :])
            & ((rank[:, None] <= 1) | (rank[None, :] <= 1))
            & ~(plane[:, None] & plane[None, :])
        )
        first, second = np.nonzero(keep)
        # Put the robot (then the object) first, so a pair reads "mover into the other shape".
        swap = (rank[second] < rank[first]) | ((rank[second] == rank[first]) & mobile[second] & ~mobile[first])
        a = np.where(swap, ids[second], ids[first])
        b = np.where(swap, ids[first], ids[second])
    else:
        a = b = np.zeros(0, dtype=int)
    report["pairs"] = int(a.size)
    a_plane = model.geom_type[a] == _PLANE if a.size else np.zeros(0, dtype=bool)
    b_plane = model.geom_type[b] == _PLANE if b.size else np.zeros(0, dtype=bool)
    # A plane is always the second shape of its pair after this swap.
    a, b = np.where(a_plane, b, a), np.where(a_plane, a, b)
    with_plane = a_plane | b_plane
    box_centre, box_half = model.geom_aabb[:, :3], model.geom_aabb[:, 3:]

    data = mujoco.MjData(model)
    first_frame = mujoco.MjData(model)
    first_frame.qpos[:] = frames[0][1]
    mujoco.mj_kinematics(model, first_frame)
    baseline: dict[tuple[int, int], float] = {}
    failed_pairs: set[tuple[int, int]] = set()
    calls = 0

    def depth(state: mujoco.MjData, g1: int, g2: int) -> float | None:
        nonlocal calls
        calls += 1
        try:
            return max(0.0, -float(mujoco.mj_geomDistance(model, state, g1, g2, 0.0, None)))
        except Exception:
            return None

    over: dict[tuple[int, int], list[tuple[int, float]]] = {}
    max_excess = 0.0
    checked = 0
    for index, (_, qpos) in enumerate(frames):
        if budget_s is not None and index and time.perf_counter() - started > budget_s:
            break
        checked = index + 1
        if index == 0 or not a.size:
            continue  # the first frame is the reference
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        # Broad phase on world-aligned bounding boxes: two convex shapes cannot be deeper in each other
        # than their boxes overlap on the tightest axis, so pairs under the limit there are skipped.
        rotation = data.geom_xmat.reshape(-1, 3, 3)
        centre = data.geom_xpos + np.einsum("gij,gj->gi", rotation, box_centre)
        half = np.einsum("gij,gj->gi", np.abs(rotation), box_half)
        overlap = (half[a] + half[b] - np.abs(centre[a] - centre[b])).min(axis=1)
        if with_plane.any():
            movers, planes = a[with_plane], b[with_plane]
            normal = rotation[planes][:, :, 2]
            reach = np.einsum("ij,ij->i", half[movers], np.abs(normal))
            height = np.einsum("ij,ij->i", centre[movers] - data.geom_xpos[planes], normal)
            overlap[with_plane] = reach - height
        for k in np.nonzero(overlap > limit_m)[0]:
            pair = (int(a[k]), int(b[k]))
            if pair in failed_pairs:
                continue
            now = depth(data, *pair)
            if now is None:
                failed_pairs.add(pair)
                continue
            if now <= limit_m:
                continue
            if pair not in baseline:
                start = depth(first_frame, *pair)
                baseline[pair] = 0.0 if start is None else start
            excess = now - baseline[pair]
            if excess > max_excess:
                max_excess = excess
            if excess > limit_m:
                over.setdefault(pair, []).append((index, excess))

    violations = []
    max_brief = 0.0
    for pair, hits in over.items():
        collidable, direct, why = can_collide(model, *pair)
        # Longest stretch of consecutive recorded frames over the limit.
        longest = (hits[0][0], hits[0][0])
        run_start = previous = hits[0][0]
        for index, _ in hits[1:]:
            if index != previous + 1:
                run_start = index
            previous = index
            if frames[index][0] - frames[run_start][0] > frames[longest[1]][0] - frames[longest[0]][0]:
                longest = (run_start, index)
        seconds = frames[longest[1]][0] - frames[longest[0]][0]
        worst_index, worst = max(hits, key=lambda hit: hit[1])
        if collidable and seconds < sustain_s - 1e-9:
            max_brief = max(max_brief, worst)
            continue
        kind_a, kind_b = kinds[int(body_of[pair[0]])], kinds[int(body_of[pair[1]])]
        violations.append({
            "a": _geom_label(model, pair[0]),
            "b": _geom_label(model, pair[1]),
            "kind": f"{kind_a}_vs_{kind_b}",
            "label": _PAIR_LABELS.get((kind_a, kind_b), f"{kind_a} into {kind_b}"),
            "depth_m": round(worst, 4),
            "t": round(frames[worst_index][0], 3),
            "frames_over": len(hits),
            "longest_s": round(seconds, 3),
            "can_collide": collidable,
            "collides_directly": direct,
            "why_not": why,
        })
    # One entry per pair of names (a link shown as several geoms would otherwise repeat), worst first.
    violations.sort(key=lambda v: -v["depth_m"])
    seen: set[tuple[str, str]] = set()
    violations = [v for v in violations if (v["a"], v["b"]) not in seen and not seen.add((v["a"], v["b"]))]
    report.update({
        "frames_checked": checked,
        "checked_until_t": round(frames[checked - 1][0], 3),
        "complete": checked == len(frames),
        "narrowphase_calls": calls,
        "unmeasurable_pairs": len(failed_pairs),
        "max_excess_m": round(max_excess, 4),
        "max_brief_m": round(max_brief, 4),
        "violation_count": len(violations),
        "violations": violations[:MAX_REPORTED_VIOLATIONS],
        "seconds": round(time.perf_counter() - started, 3),
    })
    return report


def penetration_outcome(report: dict[str, Any]) -> dict[str, Any]:
    """The `physics_no_penetration` check for a `measure_penetration` report."""
    if not report.get("ok"):
        return _outcome(CHECK_PENETRATION, "unknown", f"The harness could not measure shape overlap: {str(report.get('error') or 'no result').rstrip('. ')}.")
    limit_cm = 100 * float(report["limit_m"])
    violations = report["violations"]
    if violations:
        worst = violations[0]
        if worst["can_collide"] and worst["collides_directly"]:
            cause = (
                f" It stayed deeper than {limit_cm:.1f} cm for {worst['longest_s']:.2f} s although the engine can collide these two, so "
                "something forced them together: a path that drives far past the surface, an adhesion or actuator force that crushes "
                "one into the other, an object held by a weld or pose write, or very soft contact settings. Re-plan so the shapes only touch."
            )
        elif worst["can_collide"]:
            cause = (
                f" It stayed deeper than {limit_cm:.1f} cm for {worst['longest_s']:.2f} s. These two shapes do not collide themselves; only "
                "other collision geoms on their bodies do, and those are smaller than what is shown. Make the collision geoms match the "
                "shown shapes and re-plan the path so the shapes only touch."
            )
        else:
            cause = (
                f" These two cannot collide in your model ({worst['why_not']}), so nothing stops them. Enable collision between them "
                "and re-plan the path so the shapes only touch."
            )
        more = report["violation_count"] - 1
        others = ""
        if more > 0:
            names = "; ".join(f"`{v['a']}` into `{v['b']}` {100 * v['depth_m']:.1f} cm" for v in violations[1:4])
            others = f" {more} more pair{'s' if more != 1 else ''} did the same ({names})."
        return _outcome(
            CHECK_PENETRATION, "fail",
            f"At t={worst['t']:.2f}s `{worst['a']}` was {100 * worst['depth_m']:.1f} cm inside `{worst['b']}` ({worst['label']}; "
            f"limit {limit_cm:.1f} cm beyond the starting pose).{cause}{others}",
            [worst["t"]],
        )
    if not report["complete"]:
        return _outcome(
            CHECK_PENETRATION, "unknown",
            f"The overlap check ran out of time after {report['frames_checked']} of {report['frames']} frames "
            f"(to t={report['checked_until_t']:.2f}s) without finding a violation. Use fewer or simpler shapes.",
        )
    brief = ""
    if report["max_brief_m"] > 0:
        brief = f" Brief impact overlap up to {100 * report['max_brief_m']:.1f} cm (under {report['sustain_s']:g} s) is allowed."
    if report["pairs"] == 0:
        return _outcome(CHECK_PENETRATION, "pass", "No robot or object shapes that could pass into another shape." + brief)
    return _outcome(
        CHECK_PENETRATION, "pass",
        f"No shape went more than {limit_cm:.1f} cm deeper into another than at the starting pose "
        f"({report['pairs']} shape pairs over {report['frames_checked']} frames).{brief}",
    )


def _outcome(check_id: str, status: str, explanation: str, timestamps: list[float] | None = None) -> dict[str, Any]:
    return {"id": check_id, "status": status, "explanation": explanation[:900], "timestamps": timestamps or []}


# ---------------------------------------------------------------------------
# Simulator-state writes
# ---------------------------------------------------------------------------

def audit_state_writes(
    code: str,
    embodiment: str,
    *,
    event: threading.Event | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run the scene once as its own teacher, without reverting writes, and report what the controller changed."""
    from studio.code_rollout import RolloutCancelled, run_episode

    timeout_s = WRITES_TIMEOUT_SECONDS if timeout_s is None else timeout_s
    started = time.perf_counter()
    try:
        episode = run_episode(code, embodiment=embodiment or "code-world-v1", mode="teacher", strict=False,
                              timeout_s=timeout_s, event=event)
    except RolloutCancelled:
        return {"ok": False, "error": "the audit run was stopped before it finished", "stopped": True}
    except Exception as exc:
        return {"ok": False, "error": f"the audit run could not start ({type(exc).__name__}: {str(exc)[:200]})"}
    seconds = round(time.perf_counter() - started, 3)
    if not episode.get("ok"):
        return {"ok": False, "error": f"{episode.get('stage') or 'run'}: {str(episode.get('error') or 'no detail')[:300]}", "seconds": seconds}
    assist = episode.get("assist") or {}
    control = episode.get("control") or {}
    stopped_early = None
    for outcome in episode.get("builtin_outcomes") or []:
        if str(outcome.get("id", "")).endswith("simulation_stable") and outcome.get("status") != "pass":
            stopped_early = str(outcome.get("explanation") or "the run stopped early")[:300]
    return {
        "ok": True,
        "detected": bool(assist.get("detected")),
        "steps": int(assist.get("steps") or 0),
        "total_steps": int(assist.get("total_steps") or 0),
        "first_t": assist.get("first_t"),
        "channels": list(assist.get("channels") or []),
        "joints": list(assist.get("joints") or [])[:8],
        "bodies": list(assist.get("bodies") or [])[:8],
        "model_mutated": bool(assist.get("model_mutated")),
        "judge_mutated_state": bool(assist.get("judge_mutated_state")),
        "stopped_early": stopped_early,
        "ticks": control.get("ticks"),
        "ticks_completed": control.get("ticks_completed"),
        "seconds": seconds,
    }


def writes_outcome(report: dict[str, Any]) -> dict[str, Any]:
    """The `physics_actuators_only` check for an `audit_state_writes` report."""
    if not report.get("ok"):
        return _outcome(CHECK_ACTUATORS, "unknown", f"The harness could not check for simulator-state writes: {str(report.get('error') or 'no result').rstrip('. ')}.")
    problems = []
    if report["detected"]:
        what = ", ".join(_CHANNEL_TEXT.get(c, c) for c in report["channels"]) or "simulator state"
        where = []
        if report["joints"]:
            where.append("joints " + ", ".join(f"`{name}`" for name in report["joints"]))
        if report["bodies"]:
            where.append("bodies " + ", ".join(f"`{name}`" for name in report["bodies"]))
        first = f", first at t={float(report['first_t']):.2f}s" if report.get("first_t") is not None else ""
        problems.append(
            f"The controller changed simulator state directly on {report['steps']} of {report['total_steps']} physics steps{first}: "
            f"{what}{' (' + '; '.join(where) + ')' if where else ''}."
        )
    if report["model_mutated"]:
        problems.append("A `model.*` field changed during the run.")
    if report["judge_mutated_state"]:
        problems.append("`measure_outcome` changed simulator state.")
    if problems:
        return _outcome(
            CHECK_ACTUATORS, "fail",
            " ".join(problems) + " Move the robot and the objects only through `data.ctrl` and contact: hold objects with finger "
            "friction or an `<adhesion>` actuator, and open drawers, doors and lids by pushing or pulling them.",
            [float(report["first_t"])] if report.get("first_t") is not None else None,
        )
    if report["stopped_early"]:
        return _outcome(CHECK_ACTUATORS, "unknown",
                        f"No simulator-state writes were seen, but the audit run stopped early: {report['stopped_early']}")
    if report["total_steps"] == 0:
        return _outcome(CHECK_ACTUATORS, "pass", "The scene has no `step_control` controller, so nothing wrote simulator state.")
    return _outcome(CHECK_ACTUATORS, "pass", f"The controller changed nothing but `data.ctrl` in {report['total_steps']} physics steps.")


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

class _Stopped(Exception):
    pass


def replay_in_sandbox(
    xml: str,
    frames: list[dict[str, Any]],
    *,
    stopped: Callable[[], bool] = lambda: False,
    timeout_s: float | None = None,
    budget_s: float | None = None,
) -> dict[str, Any]:
    """`measure_penetration` on recorded frames, in a sandbox subprocess with a wall-clock limit."""
    from studio import code_world

    timeout_s = GEOMETRY_TIMEOUT_SECONDS if timeout_s is None else timeout_s
    budget_s = GEOMETRY_BUDGET_SECONDS if budget_s is None else budget_s

    def check() -> None:
        if stopped():
            raise _Stopped()

    usable = [f for f in frames if isinstance(f, dict) and isinstance(f.get("qpos"), list)]
    with tempfile.TemporaryDirectory(prefix="studio-physics-audit-") as tmp:
        folder = Path(tmp)
        (folder / "job.json").write_text(json.dumps({
            "xml": xml,
            "t": [float(f.get("t", 0.0)) for f in usable],
            "qpos": [f["qpos"] for f in usable],
            "limit_m": PENETRATION_LIMIT_M,
            "sustain_s": SUSTAIN_SECONDS,
            "budget_s": budget_s,
        }), encoding="utf-8")
        try:
            rc = code_world.run_sandbox_process(Path(__file__).resolve(), folder, timeout_s=timeout_s, check=check,
                                                sleep=time.sleep, poll_s=0.02)
        except code_world.SandboxTimeout:
            return {"ok": False, "error": f"the overlap check did not finish within {timeout_s:g} seconds"}
        except _Stopped:
            return {"ok": False, "error": "the overlap check was stopped before it finished", "stopped": True}
        result_path = folder / "result.json"
        if not result_path.is_file():
            try:
                tail = (folder / code_world.SANDBOX_STDERR_FILE).read_text(encoding="utf-8", errors="replace").strip()[-300:]
            except OSError:
                tail = ""
            return {"ok": False, "error": f"the overlap check crashed (exit {rc}): {tail or 'no output'}"}
        try:
            report = json.loads(result_path.read_text(encoding="utf-8"))
        except ValueError:
            return {"ok": False, "error": "the overlap check wrote an unreadable result"}
    return report if isinstance(report, dict) and "ok" in report else {"ok": False, "error": "the overlap check wrote an unreadable result"}


def physics_gate(
    code: str,
    embodiment: str,
    xml: str,
    frames: list[dict[str, Any]],
    *,
    event: threading.Event | None = None,
    deadline_s: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit one compiled scene. Returns the two checks and the report behind them.

    Never raises for a scene's sake: whatever goes wrong becomes an `unknown`
    check with the reason. The state-write run and the overlap replay run side
    by side; both stop when `event` is set or `deadline_s` has passed.
    """
    deadline_s = GATE_DEADLINE_SECONDS if deadline_s is None else deadline_s
    started = time.monotonic()
    stop = threading.Event()

    def stopped() -> bool:
        if not stop.is_set() and ((event is not None and event.is_set()) or time.monotonic() - started > deadline_s):
            stop.set()
        return stop.is_set()

    stopped()
    box: dict[str, Any] = {}

    def run_writes() -> None:
        try:
            box["writes"] = audit_state_writes(code, embodiment, event=stop)
        except BaseException as exc:  # a thread must not lose its failure
            box["writes"] = {"ok": False, "error": f"the audit run failed ({type(exc).__name__}: {str(exc)[:200]})"}

    worker = threading.Thread(target=run_writes, name="physics-audit-writes", daemon=True)
    worker.start()
    try:
        geometry = replay_in_sandbox(xml, frames, stopped=stopped)
    except Exception as exc:
        geometry = {"ok": False, "error": f"the overlap check failed ({type(exc).__name__}: {str(exc)[:200]})"}
    while worker.is_alive():
        stopped()
        worker.join(0.05)
    writes = box.get("writes") or {"ok": False, "error": "the audit run returned nothing"}
    timed_out = time.monotonic() - started > deadline_s
    for part in (writes, geometry):
        if part.get("stopped") and timed_out:
            part["error"] = f"the physics audit did not finish within {deadline_s:g} seconds"
    report = {
        "writes": writes,
        "penetration": geometry,
        "seconds": round(time.monotonic() - started, 3),
    }
    return [writes_outcome(writes), penetration_outcome(geometry)], report


def main(folder: Path) -> None:
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    report = measure_penetration(
        job["xml"], job["t"], job["qpos"],
        limit_m=float(job.get("limit_m", PENETRATION_LIMIT_M)),
        sustain_s=float(job.get("sustain_s", SUSTAIN_SECONDS)),
        budget_s=job.get("budget_s"),
    )
    (folder / "result.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
