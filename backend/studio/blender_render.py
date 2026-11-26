"""Photoreal Blender re-rendering of recorded MuJoCo trajectories.

The studio samples recorded states, computes every geom and camera transform in
MuJoCo, and hands the Blender worker plain numbers. Blender never sees scene XML
or code; it rebuilds the declared geometry once, moves rigid transforms per
sample, and renders JPEG frames under domain-randomized lighting and materials.
"""
import json
import re
import shutil
import threading
import uuid
import zipfile
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import Field, model_validator

from studio import blender_adapter as adapter
from studio import storage as db
from studio.authoring import AuthorError
from studio.schemas import StrictModel

router = APIRouter(prefix="/api/blender")

TRAJECTORY_FORMAT = "studio-blender-trajectory-v1"
CAMERAS = ("overview", "wrist")
SAMPLE_BUDGET = 160_000_000  # frames x cameras x pixels x samples for one 180 s worker job
MAX_GEOMS = 512
MAX_VERTICES = 650_000
MAX_FACES = 1_200_000
MAX_FRAME_BYTES = 8 * 1024 * 1024
HEX_ID = r"^[0-9a-f]{32}$"
FRAME_NAME = re.compile(r"^frame_\d{4}\.jpg$")
RENDER_ID = re.compile(HEX_ID)
SETUP_MESSAGE = ("Blender trajectory rendering needs the local Blender worker. "
                 "Install it with uv sync --project integrations/blender from the repository root.")
_render_lock = threading.Lock()

Id = Annotated[str, Field(pattern=HEX_ID)]
Camera = Literal["overview", "wrist"]
Preset = Literal["studio", "warm_factory", "cool_lab", "randomized"]


class TrajectoryRenderRequest(StrictModel):
    artifact_id: Id | None = None
    demo_id: Id | None = None
    episode_id: Id | None = None
    cameras: list[Camera] = Field(default_factory=lambda: ["overview", "wrist"], min_length=1, max_length=2)
    max_frames: int = Field(8, ge=1, le=32, strict=True)
    width: int = Field(320, ge=160, le=640, strict=True)
    height: int = Field(240, ge=120, le=480, strict=True)
    samples: int = Field(8, ge=4, le=32, strict=True)
    randomization: Preset = "studio"
    seed: int = Field(0, ge=0, le=2**31 - 1, strict=True)
    engine: Literal["CYCLES", "BLENDER_EEVEE_NEXT"] = "CYCLES"

    @model_validator(mode="after")
    def check(self):
        sources = [s for s in (self.artifact_id, self.demo_id, self.episode_id) if s is not None]
        if len(sources) != 1:
            raise ValueError("Provide exactly one of artifact_id, demo_id, or episode_id")
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError("Cameras must not repeat")
        cost = self.max_frames * len(self.cameras) * self.width * self.height * self.samples
        if cost > SAMPLE_BUDGET:
            raise ValueError("This render exceeds one Blender job's sample budget. "
                             "Reduce frames, cameras, resolution, or samples.")
        return self

    def source(self):
        for kind in ("artifact", "demo", "episode"):
            value = getattr(self, kind + "_id")
            if value is not None:
                return kind, value


def sample_indexes(count, limit):
    """Up to ``limit`` uniformly spaced indexes that keep the first and last state."""
    if count <= 0:
        return []
    if count <= limit:
        return list(range(count))
    if limit == 1:
        return [0]
    return sorted({round(i * (count - 1) / (limit - 1)) for i in range(limit)})


def _numbers(values, digits=6):
    return [round(float(v), digits) for v in values]


def _geom_kind(mujoco, code):
    return {int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder", int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid", int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
        int(mujoco.mjtGeom.mjGEOM_MESH): "mesh"}.get(int(code))


def _apply_state(mujoco, model, data, frame, fingers):
    qpos = frame.get("qpos")
    if not isinstance(qpos, list) or len(qpos) != model.nq:
        raise ValueError("A recorded state does not match this scene's joints")
    data.qpos[:] = qpos
    # Same finger convention as the MuJoCo camera renderer (studio.render).
    if "closed" in frame and fingers:
        gap = 0.028 if frame["closed"] else 0.042
        for id, sign in fingers:
            model.geom_pos[id, 0] = sign * gap
    mujoco.mj_forward(model, data)


def extract_trajectory_payload(artifact, spec: TrajectoryRenderRequest):
    """Sample a recorded rollout into the worker's numbers-only trajectory format."""
    import mujoco
    import numpy as np

    frames = artifact.get("frames") if isinstance(artifact, dict) else None
    if not isinstance(frames, list) or not frames or not isinstance(artifact.get("xml"), str):
        raise ValueError("This recording has no MuJoCo trajectory to render")
    try:
        model = mujoco.MjModel.from_xml_string(artifact["xml"])
    except Exception:
        raise ValueError("The recorded MuJoCo scene could not be loaded") from None
    data = mujoco.MjData(model)
    cameras = {}
    for name in spec.cameras:
        id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if id < 0:
            raise ValueError(f"The recorded scene has no {name} camera")
        cameras[name] = id
    fingers = [(id, sign) for name, sign in (("finger_left", -1), ("finger_right", 1))
        if (id := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0]
    indexes = sample_indexes(len(frames), spec.max_frames)
    _apply_state(mujoco, model, data, frames[indexes[0]], fingers)

    visible, definitions, names = [], [], set()
    vertex_total = face_total = 0
    for i in range(model.ngeom):
        kind = _geom_kind(mujoco, model.geom_type[i])
        # MuJoCo's default cameras show geom groups 0-2; hidden and invisible
        # geoms (collision proxies, sites drawn as geoms) stay out of Blender.
        if kind is None or model.geom_group[i] >= 3 or model.geom_rgba[i, 3] == 0:
            continue
        color = model.mat_rgba[model.geom_matid[i]] if model.geom_matid[i] >= 0 else model.geom_rgba[i]
        if color[3] == 0:
            continue
        name = (model.geom(i).name or f"geom_{i}")[:63]
        while name in names:
            name = f"geom_{i}_{len(names)}"[:63]
        names.add(name)
        geom = {"name": name, "type": kind, "size": _numbers(model.geom_size[i]),
            "color": _numbers(np.clip(color, 0, 1), 4), "position": _numbers(data.geom_xpos[i]),
            "matrix": _numbers(data.geom_xmat[i])}
        if "table" in name.lower():
            geom["role"] = "table"
        elif kind == "plane":
            geom["role"] = "floor"
        if kind == "mesh":
            mesh = model.geom_dataid[i]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            fstart, fcount = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
            vertex_total += int(count)
            face_total += int(fcount)
            if vertex_total > MAX_VERTICES or face_total > MAX_FACES:
                raise ValueError("The recorded scene's meshes exceed the Blender geometry budget")
            geom["mesh_vertices"] = np.round(model.mesh_vert[start:start + count], 6).tolist()
            geom["mesh_faces"] = model.mesh_face[fstart:fstart + fcount].tolist()
        visible.append(i)
        definitions.append(geom)
    if not definitions:
        raise ValueError("The recorded scene has no visible geometry")
    if len(definitions) > MAX_GEOMS:
        raise ValueError("The recorded scene has too many geoms for one Blender render")

    def lowest(i):
        rotation, size = data.geom_xmat[i].reshape(3, 3), model.geom_size[i]
        kind = _geom_kind(mujoco, model.geom_type[i])
        if kind == "box":
            return data.geom_xpos[i, 2] - float(np.abs(rotation[2]) @ size)
        if kind == "mesh":
            mesh = model.geom_dataid[i]
            vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            return data.geom_xpos[i, 2] + float((vertices @ rotation[2]).min())
        return data.geom_xpos[i, 2] - float(model.geom_rbound[i])

    planes = [data.geom_xpos[i, 2] for i in visible if _geom_kind(mujoco, model.geom_type[i]) == "plane"]
    # With no ground plane, put a studio floor a table height below the scene.
    floor_z = min(planes) - .002 if planes else min(lowest(i) for i in visible) - .72
    moving = [(i, d["name"]) for i, d in zip(visible, definitions) if model.geom_bodyid[i] != 0]

    samples = []
    for number, index in enumerate(indexes):
        frame = frames[index]
        if number:
            _apply_state(mujoco, model, data, frame, fingers)
        placed = zip(visible, (d["name"] for d in definitions)) if number == 0 else moving
        samples.append({"index": number, "source_index": index, "t": round(float(frame.get("t", 0.0)), 6),
            "geoms": [{"name": name, "position": _numbers(data.geom_xpos[i]), "matrix": _numbers(data.geom_xmat[i])}
                for i, name in placed],
            "camera_poses": {name: {"position": _numbers(data.cam_xpos[id]), "matrix": _numbers(data.cam_xmat[id]),
                "fovy": round(float(model.cam_fovy[id]), 4)} for name, id in cameras.items()}})
    return {"format": TRAJECTORY_FORMAT, "cameras": list(spec.cameras),
        "resolution": {"width": spec.width, "height": spec.height}, "samples": spec.samples, "engine": spec.engine,
        "domain_randomization": {"preset": spec.randomization, "seed": spec.seed},
        "floor_z": round(float(max(floor_z, -5.0)), 6), "geoms": definitions, "frames": samples}


def render_folder(render_id):
    if not isinstance(render_id, str) or not RENDER_ID.fullmatch(render_id):
        raise ValueError("Invalid render ID")
    return db.ROOT / "blender_renders" / render_id


def frame_url(render_id, camera, index):
    return f"/api/blender/renders/{render_id}/frames/{camera}/frame_{index:04d}.jpg"


def load_source(spec: TrajectoryRenderRequest):
    kind, id = spec.source()
    if kind == "artifact":
        return {"kind": kind, "id": id}, db.read_artifact(id)
    record = db.get(kind, id)
    return {"kind": kind, "id": id, "artifact_id": record.get("artifact_id")}, db.read_artifact(record.get("artifact_id") or "")


def check_manifest(folder, manifest, payload):
    """Only publish exactly the frames this request asked for."""
    if not isinstance(manifest, dict) or manifest.get("format") != TRAJECTORY_FORMAT:
        raise ValueError("Blender returned an unexpected manifest")
    if manifest.get("cameras") != payload["cameras"] or manifest.get("resolution") != payload["resolution"]:
        raise ValueError("Blender rendered different cameras or resolution than requested")
    records = manifest.get("frames")
    if not isinstance(records, list) or len(records) != len(payload["frames"]) or manifest.get("frame_count") != len(records):
        raise ValueError("Blender returned the wrong number of frames")
    for number, (record, sample) in enumerate(zip(records, payload["frames"])):
        if not isinstance(record, dict) or record.get("index") != number or record.get("source_index") != sample["source_index"]:
            raise ValueError("Blender frame metadata does not match the sampled trajectory")
        expected = {camera: f"frames/{camera}/frame_{number:04d}.jpg" for camera in payload["cameras"]}
        if record.get("images") != expected:
            raise ValueError("Blender wrote unexpected frame files")
        for relative in expected.values():
            path = folder / relative
            if not path.is_file() or not 0 < path.stat().st_size <= MAX_FRAME_BYTES:
                raise ValueError("Blender did not write every trajectory frame")
            with path.open("rb") as image:
                if image.read(3) != b"\xff\xd8\xff":
                    raise ValueError("Blender wrote a frame that is not a JPEG image")
    return manifest


def publish_render(spec, source, payload):
    render_id = uuid.uuid4().hex
    folder = render_folder(render_id)
    folder.mkdir(parents=True)
    try:
        request = spec.model_dump()
        (folder / "request.json").write_text(json.dumps({"request": request, "source": source}, indent=2))
        (folder / "trajectory.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
        adapter.run_worker("render_trajectory", folder, threading.Event())
        manifest = check_manifest(folder, json.loads((folder / "manifest.json").read_text()), payload)
        with zipfile.ZipFile(folder / "bundle.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
            for name in ("manifest.json", "request.json", "trajectory.json"):
                bundle.write(folder / name, name)
            for record in manifest["frames"]:
                for relative in record["images"].values():
                    bundle.write(folder / relative, relative)
        metadata = {"render_id": render_id, "created_at": db.now(), "source": source,
            "cameras": payload["cameras"], "frame_count": manifest["frame_count"],
            "width": spec.width, "height": spec.height, "samples": spec.samples, "engine": manifest.get("engine"),
            "requested_engine": spec.engine, "randomization": spec.randomization, "seed": spec.seed,
            "domain_randomization": manifest.get("domain_randomization"),
            "blender_version": manifest.get("blender_version"), "timing": manifest.get("timing"),
            "frames": [{"index": r["index"], "source_index": r["source_index"], "t": r["t"],
                "render_seconds": r.get("render_seconds"),
                "images": {camera: frame_url(render_id, camera, r["index"]) for camera in payload["cameras"]}}
                for r in manifest["frames"]],
            "manifest_url": f"/api/blender/renders/{render_id}/manifest.json",
            "bundle_url": f"/api/blender/renders/{render_id}/bundle.zip"}
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))
        # Publication is atomic: readers ignore a folder until this marker exists.
        marker = folder / "complete.tmp"
        marker.write_text("ready")
        marker.replace(folder / "complete")
        return metadata
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


@router.post("/render-trajectory")
def render_trajectory(spec: TrajectoryRenderRequest):
    state = adapter.status()
    if not state.get("configured"):
        raise HTTPException(409, SETUP_MESSAGE)
    try:
        source, artifact = load_source(spec)
    except KeyError:
        raise HTTPException(404, "Recording not found") from None
    try:
        payload = extract_trajectory_payload(artifact, spec)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    if not _render_lock.acquire(blocking=False):
        raise HTTPException(429, "Another Blender trajectory render is running. Retry when it finishes.")
    try:
        return publish_render(spec, source, payload)
    except AuthorError as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    finally:
        _render_lock.release()


def published_folder(render_id):
    try:
        folder = render_folder(render_id)
    except ValueError:
        raise HTTPException(404, "Render not found") from None
    if not (folder / "complete").is_file():
        raise HTTPException(404, "Render not found")
    return folder


def _send(folder, path, media_type, filename=None):
    try:
        path.resolve().relative_to(folder.resolve())
    except ValueError:
        raise HTTPException(404, "Render file not found") from None
    if not path.is_file():
        raise HTTPException(404, "Render file not found")
    return FileResponse(path, media_type=media_type, filename=filename, headers={"X-Content-Type-Options": "nosniff"})


@router.get("/renders/{render_id}")
def render_metadata(render_id: str):
    return json.loads((published_folder(render_id) / "metadata.json").read_text())


@router.get("/renders/{render_id}/manifest.json")
def render_manifest(render_id: str):
    folder = published_folder(render_id)
    return _send(folder, folder / "manifest.json", "application/json")


@router.get("/renders/{render_id}/frames/{camera}/{filename}")
def render_frame(render_id: str, camera: str, filename: str):
    if camera not in CAMERAS or not FRAME_NAME.fullmatch(filename):
        raise HTTPException(404, "Render file not found")
    folder = published_folder(render_id)
    return _send(folder, folder / "frames" / camera / filename, "image/jpeg")


@router.get("/renders/{render_id}/bundle.zip")
def render_bundle(render_id: str):
    folder = published_folder(render_id)
    return _send(folder, folder / "bundle.zip", "application/zip", filename=f"trajectory-{render_id}.zip")
