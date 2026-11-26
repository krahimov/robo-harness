"""Isolated subprocess runner for model-authored MuJoCo Python/MJCF scripts.

Runs in a stripped environment (no API keys or credentials) with AST static
validation, allowlisted imports, and bounded wall-clock/frame budgets.
"""
from __future__ import annotations

import ast
import io
import json
import math
import sys
import traceback
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ALLOWED_IMPORTS = frozenset({
    "mujoco",
    "numpy",
    "math",
    "xml",
    "xml.etree",
    "xml.etree.ElementTree",
    "dataclasses",
    "typing",
    "collections",
    "itertools",
    "functools",
    "json",
    "re",
    "random",
})

BLOCKED_NAMES = frozenset({
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "dir",
    "memoryview",
})

BLOCKED_ATTR_PREFIXES = ("__",)

MAX_DURATION_S = 15.0
MAX_FRAMES = 400
MAX_SIM_STEPS = 25000
MAX_STDOUT_BYTES = 32768


def validate_ast(code: str) -> None:
    """Reject disallowed imports, builtins, or dunder escapes before exec."""
    try:
        tree = ast.parse(code, filename="scene_world.py", mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Python syntax error at line {exc.lineno}: {exc.msg}") from None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if alias.name not in ALLOWED_IMPORTS and root not in ALLOWED_IMPORTS:
                    raise ValueError(f"Import '{alias.name}' is not allowed in the MuJoCo code sandbox.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if mod not in ALLOWED_IMPORTS and root not in ALLOWED_IMPORTS:
                raise ValueError(f"Import from '{mod}' is not allowed in the MuJoCo code sandbox.")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise ValueError(f"Use of '{node.id}' is not allowed in the MuJoCo code sandbox.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith(BLOCKED_ATTR_PREFIXES):
            raise ValueError(f"Access to dunder attribute '{node.attr}' is not allowed.")


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are not allowed.")
    root = name.split(".")[0]
    if name not in ALLOWED_IMPORTS and root not in ALLOWED_IMPORTS:
        raise ImportError(f"Import '{name}' is not allowed in the MuJoCo code sandbox.")
    return __import__(name, globals, locals, fromlist, 0)


def _safe_builtins() -> dict[str, Any]:
    allowed = (
        "abs", "all", "any", "bool", "bytearray", "bytes", "callable", "chr",
        "complex", "dict", "divmod", "enumerate", "filter", "float", "format",
        "frozenset", "hash", "hex", "int", "isinstance", "issubclass", "iter",
        "len", "list", "map", "max", "min", "next", "object", "ord", "pow",
        "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
        "str", "sum", "tuple", "type", "zip",
        "Exception", "ValueError", "TypeError", "RuntimeError", "KeyError", "IndexError",
    )
    import builtins as _bi
    result = {k: getattr(_bi, k) for k in allowed}
    result["__import__"] = _safe_import
    result["__build_class__"] = _bi.__build_class__
    return result


def euler_xyz_to_quat(euler_xyz) -> list[float]:
    """Intrinsic xyz Euler angles (radians) -> MuJoCo unit quaternion [w, x, y, z]."""
    q = np.empty(4)
    mujoco.mju_euler2Quat(q, np.asarray(euler_xyz, dtype=float), "xyz")
    if q[0] < 0:
        q = -q
    return [float(v) for v in q]


# The robot's own camera. Every Menagerie robot gets one named `robot_view`, so a scene can be looked at (and later
# observed) from where the robot is, not only from a free viewpoint. (body, position and x/y axes in that body's frame,
# vertical field of view in degrees.) A MuJoCo camera looks along its own -z with +y up.
ROBOT_VIEW_CAMERA = "robot_view"
ROBOT_VIEW_MOUNTS = {
    # Wrist camera beside the gripper, looking along the approach direction, tilted towards the fingertips.
    "franka_emika_panda": ("hand", "0.07 0 0.0", "0 1 0 0.94 0 0.342", 75),
    # Head camera, looking forward and about 35 degrees down at the workspace in front of the robot.
    "unitree_g1": ("torso_link", "0.09 0 0.40", "0 -1 0 0.565 0 0.825", 80),
    # Nose camera, looking forward and slightly down.
    "unitree_go2": ("base", "0.345 0 0.03", "0 -1 0 0.199 0 0.980", 80),
}


def add_robot_view_camera(root: ET.Element, robot: str) -> bool:
    """Add the `robot_view` camera to a robot's XML tree. False when the robot has no mount or already has one."""
    mount = ROBOT_VIEW_MOUNTS.get(robot)
    if mount is None or any(c.get("name") == ROBOT_VIEW_CAMERA for c in root.iter("camera")):
        return False
    body_name, pos, xyaxes, fovy = mount
    for body in root.iter("body"):
        if body.get("name") == body_name:
            ET.SubElement(body, "camera", name=ROBOT_VIEW_CAMERA, pos=pos, xyaxes=xyaxes, fovy=str(fovy))
            return True
    return False


def camera_poses(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, dict[str, Any]]:
    """World pose and field of view of every named camera, in the same layout the viewer uses for geoms."""
    out: dict[str, dict[str, Any]] = {}
    for i in range(model.ncam):
        name = model.camera(i).name
        if name:
            out[name] = {"position": _vec(data.cam_xpos[i]), "matrix": _vec(data.cam_xmat[i]), "fovy": round(float(model.cam_fovy[i]), 3)}
    return out


def _make_robot_loader(menagerie_dir: Path):
    robot_files = {
        "unitree_g1": ("unitree_g1", "g1_with_hands.xml"),
        "g1": ("unitree_g1", "g1_with_hands.xml"),
        "unitree_go2": ("unitree_go2", "go2.xml"),
        "go2": ("unitree_go2", "go2.xml"),
        "franka_emika_panda": ("franka_emika_panda", "panda.xml"),
        "franka": ("franka_emika_panda", "panda.xml"),
        "panda": ("franka_emika_panda", "panda.xml"),
    }

    def load_robot_xml(name: str) -> tuple[ET.Element, str]:
        key = name.strip().lower()
        if key not in robot_files:
            raise ValueError(f"Unknown robot '{name}'. Available: unitree_g1, unitree_go2, franka_emika_panda")
        folder_name, xml_name = robot_files[key]
        folder = (menagerie_dir / folder_name).resolve()
        source = folder / xml_name
        if not source.is_file():
            raise ValueError(f"Robot assets for '{name}' are not installed.")
        root = ET.parse(source).getroot()
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        assets_dir = str((folder / "assets").resolve())
        compiler.set("meshdir", assets_dir)
        compiler.set("angle", "radian")
        add_robot_view_camera(root, folder_name)
        return root, assets_dir

    return load_robot_xml


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_name: str,
    target_pos,
    *,
    target_rot=None,
    dof_indices=None,
    is_site: bool = True,
    steps: int = 35,
    damping: float = 0.025,
) -> np.ndarray:
    """Fast damped-least-squares IK returning desired joint positions for dof_indices."""
    obj_type = mujoco.mjtObj.mjOBJ_SITE if is_site else mujoco.mjtObj.mjOBJ_BODY
    obj_id = mujoco.mj_name2id(model, obj_type, target_name)
    if obj_id < 0 and is_site:
        obj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_name)
        is_site = False
    if obj_id < 0:
        raise ValueError(f"IK target '{target_name}' not found as site or body")

    if dof_indices is None:
        dof_indices = list(range(min(7, model.nv)))
    dof_indices = [int(i) for i in dof_indices]
    # Map dof -> qpos index (for 1-DoF hinge/slide joints)
    qpos_indices = []
    lo_vals, hi_vals = [], []
    for d_idx in dof_indices:
        jnt_id = int(model.dof_jntid[d_idx])
        qpos_indices.append(int(model.jnt_qposadr[jnt_id]))
        if model.jnt_limited[jnt_id]:
            lo_vals.append(float(model.jnt_range[jnt_id, 0]))
            hi_vals.append(float(model.jnt_range[jnt_id, 1]))
        else:
            lo_vals.append(-2 * math.pi)
            hi_vals.append(2 * math.pi)
    lo = np.asarray(lo_vals, dtype=float)
    hi = np.asarray(hi_vals, dtype=float)

    sim = mujoco.MjData(model)
    sim.qpos[:] = data.qpos[:]
    tpos = np.asarray(target_pos, dtype=float)
    trot = np.asarray(target_rot, dtype=float).reshape(3, 3) if target_rot is not None else None
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for _ in range(steps):
        mujoco.mj_forward(model, sim)
        cur_pos = sim.site_xpos[obj_id] if is_site else sim.xpos[obj_id]
        pos_err = tpos - cur_pos
        if is_site:
            mujoco.mj_jacSite(model, sim, jacp, jacr, obj_id)
        else:
            mujoco.mj_jacBody(model, sim, jacp, jacr, obj_id)
        if trot is not None:
            cur_rot = (sim.site_xmat[obj_id] if is_site else sim.xmat[obj_id]).reshape(3, 3)
            rot_err = 0.5 * (
                np.cross(cur_rot[:, 0], trot[:, 0])
                + np.cross(cur_rot[:, 1], trot[:, 1])
                + np.cross(cur_rot[:, 2], trot[:, 2])
            )
            err = np.concatenate([pos_err, 0.35 * rot_err])
            J = np.vstack([jacp[:, dof_indices], 0.35 * jacr[:, dof_indices]])
            if float(np.linalg.norm(pos_err)) < 0.002 and float(np.linalg.norm(rot_err)) < 0.04:
                break
        else:
            err = pos_err
            J = jacp[:, dof_indices]
            if float(np.linalg.norm(pos_err)) < 0.002:
                break
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(len(err)), err)
        q_cur = sim.qpos[qpos_indices]
        sim.qpos[qpos_indices] = np.clip(q_cur + np.clip(dq, -0.25, 0.25), lo, hi)
    return sim.qpos[qpos_indices].copy()


def _vec(values, digits: int = 5) -> list[float]:
    return [round(float(v), digits) for v in values]


def _simplify_mesh(verts: np.ndarray, faces: np.ndarray, target_cells: int = 8) -> tuple[list[list[float]], list[list[int]]]:
    """Pure-NumPy voxel vertex welding: fast (<0.2s) crisp silhouette for WebGL."""
    if len(faces) <= 220:
        return np.round(verts, 4).tolist(), faces.tolist()
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    span = np.maximum(hi - lo, 1e-5)
    grid = np.floor((verts - lo) / span * target_cells).astype(np.int32)
    keys = grid[:, 0] * 1_000_000 + grid[:, 1] * 1_000 + grid[:, 2]
    uniq, inv = np.unique(keys, return_inverse=True)
    new_v = np.zeros((len(uniq), 3), dtype=np.float64)
    counts = np.bincount(inv)
    for d in range(3):
        new_v[:, d] = np.bincount(inv, weights=verts[:, d]) / counts
    nf = inv[faces]
    valid = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[valid]
    if len(nf) == 0:
        return np.round(verts, 4).tolist(), faces[:220].tolist()
    s = np.sort(nf, axis=1)
    _, keep = np.unique(s[:, 0] * 100_000_000 + s[:, 1] * 10_000 + s[:, 2], return_index=True)
    nf = nf[keep]
    return np.round(new_v, 4).tolist(), nf.tolist()


def _extract_mesh_library_and_geoms(model: mujoco.MjModel) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Build a deduplicated mesh_library and list of visible geom descriptors."""
    mesh_library: dict[str, dict[str, Any]] = {}
    visible_geoms: list[dict[str, Any]] = []
    geom_type_map = {
        int(mujoco.mjtGeom.mjGEOM_BOX): "box",
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
        int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "sphere",
        int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
    }
    used_names: set[str] = set()
    for i in range(model.ngeom):
        gtype = int(model.geom_type[i])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        if model.geom_group[i] >= 3:
            continue
        color = (model.mat_rgba[model.geom_matid[i]] if model.geom_matid[i] >= 0 else model.geom_rgba[i]).tolist()
        if color[3] <= 0.01:
            continue
        kind = geom_type_map.get(gtype)
        if kind is None:
            continue
        name = model.geom(i).name or f"geom_{i}"
        while name in used_names:
            name = f"{name}_{i}"
        used_names.add(name)
        entry: dict[str, Any] = {
            "geom_id": i,
            "name": name,
            "type": kind,
            "size": _vec(model.geom_size[i]),
            "color": _vec(color, 4),
        }
        if kind == "mesh":
            mid = int(model.geom_dataid[i])
            mesh_key = f"m_{mid}"
            if mesh_key not in mesh_library:
                vstart, vcount = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                fstart, fcount = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
                verts = model.mesh_vert[vstart:vstart + vcount]
                faces = model.mesh_face[fstart:fstart + fcount]
                sv, sf = _simplify_mesh(verts, faces, target_cells=8)
                mesh_library[mesh_key] = {"vertices": sv, "faces": sf}
            entry["mesh_id"] = mesh_key
        visible_geoms.append(entry)
    return mesh_library, visible_geoms


def run_job(job_dir: Path) -> dict[str, Any]:
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    code = job["code"]
    menagerie_dir = Path(job["menagerie_dir"]).resolve()
    embodiment = job.get("embodiment") or "code-world-v1"

    try:
        validate_ast(code)
    except ValueError as exc:
        return {"ok": False, "stage": "ast", "error": str(exc)}

    available_robots = [
        name for name in ("unitree_g1", "unitree_go2", "franka_emika_panda")
        if (menagerie_dir / name).is_dir()
    ]
    ns: dict[str, Any] = {
        "__builtins__": _safe_builtins(),
        "__name__": "scene_world",
        "mujoco": mujoco,
        "np": np,
        "math": math,
        "ET": ET,
        "AVAILABLE_ROBOTS": available_robots,
        "load_robot_xml": _make_robot_loader(menagerie_dir),
        "euler_xyz_to_quat": euler_xyz_to_quat,
        "solve_ik": solve_ik,
    }
    stdout_buf = io.StringIO()
    try:
        with redirect_stdout(stdout_buf):
            exec(compile(code, "scene_world.py", "exec"), ns, ns)
    except Exception as exc:
        return {"ok": False, "stage": "exec", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}

    build_xml = ns.get("build_xml")
    if not callable(build_xml):
        return {"ok": False, "stage": "contract", "error": "Code must define a callable `build_xml() -> str` function."}

    try:
        with redirect_stdout(stdout_buf):
            xml_str = build_xml()
        if not isinstance(xml_str, str) or "<mujoco" not in xml_str:
            raise ValueError("build_xml() must return a valid MuJoCo <mujoco> XML string.")
        model = mujoco.MjModel.from_xml_string(xml_str)
    except Exception as exc:
        return {"ok": False, "stage": "xml", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}

    data = mujoco.MjData(model)
    ctx: dict[str, Any] = {}
    init_state = ns.get("init_state")
    step_control = ns.get("step_control")
    measure_outcome = ns.get("measure_outcome")

    duration = float(ns.get("DURATION", 6.0))
    duration = min(max(duration, 1.0), MAX_DURATION_S)
    frequency = int(ns.get("FREQUENCY", 25))
    frequency = min(max(frequency, 10), 30)

    try:
        with redirect_stdout(stdout_buf):
            if callable(init_state):
                init_state(model, data, ctx)
            mujoco.mj_forward(model, data)
    except Exception as exc:
        return {"ok": False, "stage": "init", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}

    mesh_library, visible_geoms = _extract_mesh_library_and_geoms(model)
    if not visible_geoms:
        return {"ok": False, "stage": "xml", "error": "The compiled MuJoCo model has no visible geometry (geom group 0–2 with alpha > 0)."}

    # Track moving geoms & dynamic objects for telemetry
    initial_qpos = data.qpos.copy()
    initial_gpos = data.geom_xpos.copy()
    initial_xpos = data.xpos.copy()
    free_bodies = []
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            bid = int(model.jnt_bodyid[j])
            bname = model.body(bid).name or f"body_{bid}"
            free_bodies.append((bname, bid))

    dt = max(float(model.opt.timestep), 1e-4)
    substeps = max(1, int(round((1.0 / frequency) / dt)))
    n_frames = min(MAX_FRAMES, max(10, int(round(duration * frequency))))
    if n_frames * substeps > MAX_SIM_STEPS:
        substeps = max(1, MAX_SIM_STEPS // n_frames)

    frames: list[dict[str, Any]] = []
    max_joint_motion = 0.0
    max_body_motion = 0.0
    total_contacts = 0
    sim_time = 0.0

    def capture() -> None:
        geoms_out = []
        for g in visible_geoms:
            gid = g["geom_id"]
            item: dict[str, Any] = {
                "name": g["name"],
                "type": g["type"],
                "size": g["size"],
                "color": g["color"],
                "position": _vec(data.geom_xpos[gid]),
                "matrix": _vec(data.geom_xmat[gid]),
            }
            if "mesh_id" in g:
                item["mesh_id"] = g["mesh_id"]
            geoms_out.append(item)
        obj_map = {}
        cube_pos = [0.0, 0.0, 0.05]
        cube_speed = 0.0
        for idx, (bname, bid) in enumerate(free_bodies[:16]):
            pos = data.xpos[bid]
            spd = float(np.linalg.norm(data.cvel[bid, 3:6]))
            obj_map[bname] = {
                "position": _vec(pos),
                "extent": [0.05, 0.05, 0.05],
                "speed": round(spd, 4),
                "attached": False,
            }
            if idx == 0:
                cube_pos = _vec(pos)
                cube_speed = round(spd, 4)
        ee_pos = _vec(data.xpos[min(model.nbody - 1, 1)]) if model.nbody > 1 else [0.0, 0.0, 0.5]
        frames.append({
            "t": round(sim_time, 4),
            "ee": ee_pos,
            "cube": cube_pos,
            "cube_speed": cube_speed,
            "attached": False,
            "closed": False,
            "qpos": _vec(data.qpos),
            "geoms": geoms_out,
            "objects": obj_map,
            "cameras": camera_poses(model, data),
            "embodiment": embodiment,
        })

    capture()
    try:
        with redirect_stdout(stdout_buf):
            for _ in range(n_frames):
                for _ in range(substeps):
                    if callable(step_control):
                        step_control(model, data, sim_time, ctx)
                    mujoco.mj_step(model, data)
                    sim_time += dt
                    total_contacts += int(data.ncon)
                    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                        raise RuntimeError(f"Simulation diverged (NaN/Inf) at t={sim_time:.3f}s")
                if model.nq > 0:
                    max_joint_motion = max(max_joint_motion, float(np.max(np.abs(data.qpos - initial_qpos))))
                if model.ngeom > 0:
                    disp = np.linalg.norm(data.geom_xpos - initial_gpos, axis=1)
                    max_body_motion = max(max_body_motion, float(np.max(disp)))
                capture()
    except Exception as exc:
        return {"ok": False, "stage": "sim", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}

    custom_outcomes: list[dict[str, Any]] = []
    if callable(measure_outcome):
        try:
            with redirect_stdout(stdout_buf):
                raw_outcomes = measure_outcome(model, data, ctx)
            if isinstance(raw_outcomes, list):
                for item in raw_outcomes[:12]:
                    if isinstance(item, dict) and item.get("id") and item.get("status") in {"pass", "fail", "unknown"}:
                        custom_outcomes.append({
                            "id": str(item["id"])[:64],
                            "status": item["status"],
                            "explanation": str(item.get("explanation", ""))[:400],
                            "timestamps": [round(sim_time, 3)],
                        })
        except Exception as exc:
            custom_outcomes.append({
                "id": "custom_measure",
                "status": "unknown",
                "explanation": f"measure_outcome raised {type(exc).__name__}: {exc}",
                "timestamps": [round(sim_time, 3)],
            })

    displacements = {}
    for bname, bid in free_bodies[:16]:
        displacements[bname] = round(float(np.linalg.norm(data.xpos[bid] - initial_xpos[bid])), 4)

    return {
        "ok": True,
        "xml": xml_str,
        "mesh_library": mesh_library,
        "frames": frames,
        "frequency": frequency,
        "duration": round(sim_time, 4),
        "telemetry": {
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "ngeom": int(model.ngeom),
            "nbody": int(model.nbody),
            "max_joint_motion": round(max_joint_motion, 4),
            "max_body_motion": round(max_body_motion, 4),
            "total_contacts": total_contacts,
            "free_body_displacements": displacements,
        },
        "custom_outcomes": custom_outcomes,
        "stdout": stdout_buf.getvalue()[:MAX_STDOUT_BYTES],
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    result = run_job(folder)
    (folder / "result.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False), encoding="utf-8")
