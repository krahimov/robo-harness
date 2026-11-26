"""External recordings and declarative, portable skill packs.

Real recordings are evidence, not simulation or claims of sim-to-real validity.
Skill-pack demonstrations are always replayed using the installed simulator.
"""
import base64
import binascii
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import PurePosixPath
import stat
from typing import Annotated, Literal
import uuid
import zipfile

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from PIL import Image
from pydantic import Field, model_validator
from starlette.concurrency import run_in_threadpool

from studio import storage as db
from studio.adapters.simulation import make_simulator
from studio.dataset_export import build_dataset_zip
from studio.judges import evaluate, judge_connection
from studio.scene_packages import _read_json, _task_snapshot
from studio.schemas import StrictModel, Scene, Waypoint, JudgeSpec
from studio.task_api import bind_task, get_task, resolve_task

router = APIRouter(prefix="/api")
FORMAT = "robot-harness-skill-pack-v1"
MAX_ZIP_BYTES = 32 * 1024 * 1024
MAX_EXPANDED_BYTES = 96 * 1024 * 1024
MAX_FILE_BYTES = 40 * 1024 * 1024
MAX_BASE64 = 4 * ((MAX_ZIP_BYTES + 2) // 3)
MAX_IMAGE_BYTES = 512 * 1024
Vector = Annotated[list[float], Field(min_length=3, max_length=3)]
Identifier = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")]


class RealObject(StrictModel):
    position: Vector
    extent: Annotated[list[Annotated[float, Field(ge=0)]], Field(min_length=3, max_length=3)] | None = None
    speed: float | None = Field(default=None, ge=0)
    attached: bool | None = None


class RealFrame(StrictModel):
    t: float = Field(ge=0)
    ee: Vector
    euler_xyz: Vector | None = None
    gripper: float = Field(ge=0, le=1)
    closed: bool
    cube: Vector | None = None
    objects: dict[Identifier, RealObject] | None = Field(default=None, max_length=32)
    camera_images: dict[Identifier, Annotated[str, Field(max_length=4*((MAX_IMAGE_BYTES+2)//3))]] | None = Field(default=None, max_length=16)


class RealAction(StrictModel):
    x: float
    y: float
    z: float
    euler_xyz: Vector | None = None
    gripper: float = Field(ge=0, le=1)
    closed: bool


class RealEpisodeImport(StrictModel):
    name: str = Field(min_length=1, max_length=100)
    robot_type: Identifier
    source: Literal["real_robot", "external_eval", "teleop"]
    frequency: int = Field(ge=1, le=100)
    task_id: Identifier | None = None
    task_description: str | None = Field(default=None, min_length=1, max_length=3000)
    judge_id: Identifier | None = None
    frames: list[RealFrame] = Field(min_length=2, max_length=1200)
    actions: list[RealAction] = Field(min_length=1, max_length=1200)

    @model_validator(mode="after")
    def aligned(self):
        if not self.name.strip() or bool(self.task_id) == bool(self.task_description and self.task_description.strip()):
            raise ValueError("Provide a name and exactly one task ID or description")
        if len(self.actions) not in {len(self.frames), len(self.frames)-1}:
            raise ValueError("Actions must align with frames or frame transitions")
        if any(a.t >= b.t for a, b in zip(self.frames, self.frames[1:])):
            raise ValueError("Frame times must increase strictly")
        if sum(len(f.camera_images or {}) for f in self.frames) > 16:
            raise ValueError("At most 16 camera images are allowed")
        return self


def _jpeg(encoded):
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Image exceeds size limit")
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "JPEG" or image.width * image.height > 4096 * 4096:
                raise ValueError("Expected a bounded JPEG")
            image.verify()
        # Decode fully and strip metadata and trailing payloads before persistence.
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            output = io.BytesIO()
            image.convert("RGB").save(output, format="JPEG", quality=85)
        if len(output.getvalue()) > MAX_IMAGE_BYTES:
            raise ValueError("Normalized image exceeds size limit")
        return base64.b64encode(output.getvalue()).decode("ascii")
    except (ValueError, OSError, binascii.Error, Image.DecompressionBombError):
        raise ValueError("Invalid camera JPEG") from None


def _lookup(kind, id):
    try:
        return get_task(id) if kind == "task" else db.get(kind, id)
    except KeyError:
        raise HTTPException(404, f"{kind.capitalize()} not found") from None


def _judge_snapshot(raw):
    spec = JudgeSpec.model_validate({k: raw[k] for k in JudgeSpec.model_fields if k in raw})
    if spec.kind == "state" and "inspect_state" not in spec.tools:
        raise ValueError("State checks require inspect_state")
    if spec.kind == "vlm" and not spec.model.strip():
        raise ValueError("VLM judges require a model")
    version = raw.get("version", 1)
    if type(version) is not int or not 1 <= version <= 1000000:
        raise ValueError("Invalid judge version")
    return {**spec.model_dump(), "version": version}


def _has_state_evidence(artifact):
    """Simulator predicates require measured extents, attachment and task bounds."""
    task = artifact["task"]
    if task.get("schema_version") != 2:
        return False
    for requirement in task["requirements"]:
        if requirement["check"] in {"inside_region", "inside_while_held"} and not requirement.get("bounds"):
            return False
        for frame in artifact["frames"]:
            obj = frame.get("objects", {}).get(requirement["object_id"])
            if not obj or any(obj.get(key) is None for key in ("position", "extent", "speed", "attached")):
                return False
    return True


def _publish(items, artifacts):
    """Publish linked records atomically, cleaning artifacts on failed publication."""
    written = []
    try:
        for body, artifact in artifacts:
            body["artifact_id"] = db.write_artifact(artifact)
            written.append(body["artifact_id"])
        return db.save_many(items)
    except BaseException:
        for id in written:
            (db.ROOT / "artifacts" / f"{id}.json").unlink(missing_ok=True)
        raise


@router.post("/real-episodes/import", status_code=201)
def import_real_episode(spec: RealEpisodeImport):
    task = deepcopy(_lookup("task", spec.task_id)) if spec.task_id else {
        "id": "external-task", "version": 1, "name": spec.name, "description": spec.task_description,
        "embodiment": spec.robot_type, "requirements": [{"id": "task_completed", "label": "Task completed",
        "definition": spec.task_description, "required": True}], "success": "Human or evidence-based judge review required."}
    judge = None
    if spec.judge_id:
        raw = _lookup("judge", spec.judge_id)
        judge = {**_judge_snapshot(raw), "id": raw["id"]}
    frames, cameras = [], []
    try:
        for index, frame in enumerate(spec.frames):
            frames.append({**frame.model_dump(exclude_none=True, exclude={"camera_images"}), "embodiment": spec.robot_type})
            for camera, encoded in (frame.camera_images or {}).items():
                cameras.append({"frame": index, "t": frame.t, "camera": camera, "image": _jpeg(encoded)})
    except ValueError:
        raise HTTPException(422, "Invalid camera JPEG") from None
    provenance = {"synthetic_simulation": False, "source": spec.source, "robot_type": spec.robot_type}
    artifact = {"xml": "", "real_episode": True, "frames": frames,
        "actions": [a.model_dump(exclude_none=True) for a in spec.actions], "frequency": spec.frequency,
        "task": task, "camera_frames": cameras, "scene": {}, "provenance": provenance}
    experiment_id, episode_id = uuid.uuid4().hex, uuid.uuid4().hex
    experiment = {"id": experiment_id, "name": spec.name.strip(), "adapter": "real_import", "provenance": provenance,
        "status": "completed", "completed": 1, "episodes": 1, "scene": {}, "task_id": spec.task_id, "task": task,
        "instructions": task["description"], "judge_id": spec.judge_id, "judge": judge, "demo_ids": [], "context": [],
        "stress_suite": "none", "embodiment": spec.robot_type}
    episode = {"id": episode_id, "experiment_id": experiment_id, "index": 1, "scene": {},
        "duration": frames[-1]["t"], "selected_demo_id": None, "provenance": provenance,
        "evaluation_id": None, "initial_evaluation_id": None}
    items = [("experiment", experiment), ("episode", episode)]
    if judge:
        # Existing judges may require unavailable simulator-only evidence. Preserve
        # the recording for review without inventing geometry or grasp attachment.
        try:
            if (judge["kind"] != "state" or _has_state_evidence(artifact)) and judge_connection(judge)["configured"]:
                result = evaluate(artifact, judge)
                evaluation_id = uuid.uuid4().hex
                items.append(("evaluation", {"id": evaluation_id, "episode_id": episode_id, "judge": judge, **result}))
                episode.update(evaluation_id=evaluation_id, initial_evaluation_id=evaluation_id)
        except Exception:
            pass  # No endpoint errors, credentials or provider responses are persisted.
    records = _publish(items, [(episode, artifact)])
    return {**records[0], "experiment_id": experiment_id, "episode_id": episode_id, "artifact_id": episode["artifact_id"],
            "evaluation_id": episode["evaluation_id"]}


@router.get("/real-episodes")
def list_real_episodes():
    return [e for e in db.all_records("experiment") if e.get("adapter") == "real_import"]


class SkillPackExportRequest(StrictModel):
    name: str = Field(min_length=1, max_length=100)
    scene: Scene = Field(default_factory=Scene)
    task_id: Identifier | None = None
    demo_ids: list[Identifier] = Field(default_factory=list, max_length=64)
    judge_id: Identifier
    stress_suite: Literal["none", "pen-v1", "general-v1"] = "none"


class PortableDemo(StrictModel):
    name: str = Field(min_length=1, max_length=100)
    scene: Scene
    task: dict
    actions: list[Waypoint] = Field(min_length=1, max_length=1200)


class SkillPackManifest(StrictModel):
    format: Literal[FORMAT]
    version: Literal[1]
    name: str = Field(min_length=1, max_length=100)
    embodiment: Literal["cartesian-gripper-v1", "franka-panda-v1"]
    paradigm_targets: list[Literal["in-context", "fine-tuned", "agent-program"]]
    sha256: dict[str, Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]] = Field(max_length=70)

    @model_validator(mode="after")
    def targets(self):
        if self.paradigm_targets != ["in-context", "fine-tuned", "agent-program"]:
            raise ValueError("Unsupported paradigm targets")
        return self


class SkillPackImportRequest(StrictModel):
    data_base64: str = Field(min_length=4, max_length=MAX_BASE64)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _portable_scene(scene):
    if any(p.asset_id for p in scene.props):
        raise ValueError("Mesh assets require a scene package; skill packs support self-contained scenes")
    return scene


def _portable_task(task, scene):
    clean, _ = _task_snapshot(task, scene)
    # Keep source identity and version in portable snapshots; import creates new IDs.
    if task.get("schema_version") == 2:
        clean.update(id=task.get("id", "external-task"), version=task.get("version", 1))
        clean.pop("imported_from", None)
        clean.pop("root_id", None)
    return bind_task(scene, clean)


@router.post("/skill-packs/export")
def export_skill_pack(spec: SkillPackExportRequest):
    try:
        scene = _portable_scene(spec.scene)
        if len(set(spec.demo_ids)) != len(spec.demo_ids):
            raise ValueError("Duplicate demos")
        task = _portable_task(resolve_task(scene, spec.task_id), scene)
        judge = _judge_snapshot(_lookup("judge", spec.judge_id))
        files = {"scene.json": _json(scene.model_dump()), "task.json": _json(task),
                 "judge.json": _json(judge), "stress.json": _json({"stress_suite": spec.stress_suite})}
        records = []
        for index, id in enumerate(spec.demo_ids):
            demo = _lookup("demo", id)
            artifact = db.read_artifact(demo["artifact_id"])
            demo_scene = _portable_scene(Scene.model_validate(demo["scene"]))
            if artifact.get("real_episode") or demo_scene.embodiment != scene.embodiment:
                raise ValueError("Skill-pack replay demos must share the simulation embodiment")
            bounds = {"x": (-.5, .5), "y": (-.35, .35), "z": (.025, .45)}
            actions = [{**a, **{k: round(min(hi, max(lo, a[k])), 7) for k, (lo, hi) in bounds.items()}} for a in artifact["actions"]]
            portable = PortableDemo(name=demo["name"], scene=demo_scene, actions=actions,
                task=_portable_task(artifact.get("task") or resolve_task(demo_scene), demo_scene))
            files[f"demos/demo_{index:02d}.json"] = _json(portable.model_dump(exclude_none=True))
            records.append({"id": id, "source": demo.get("source", "demo"), "artifact": artifact,
                            "task_description": portable.task["description"]})
        if records:
            files["dataset/lerobot_bundle.zip"] = build_dataset_zip(spec.name, records)
        manifest = SkillPackManifest(format=FORMAT, version=1, name=spec.name, embodiment=scene.embodiment,
            paradigm_targets=["in-context", "fine-tuned", "agent-program"],
            sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()})
        files["manifest.json"] = _json(manifest.model_dump())
        if sum(map(len, files.values())) > MAX_EXPANDED_BYTES or any(len(v) > MAX_FILE_BYTES for v in files.values()):
            raise ValueError("Pack exceeds limits")
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, raw in files.items():
                archive.writestr(name, raw)
        if len(output.getvalue()) > MAX_ZIP_BYTES:
            raise ValueError("Pack exceeds limits")
        return Response(output.getvalue(), media_type="application/zip", headers={
            "Content-Disposition": 'attachment; filename="skill-pack.zip"', "X-Content-Type-Options": "nosniff"})
    except KeyError:
        raise HTTPException(404, "Skill-pack resource not found") from None
    except (ValueError, OSError):
        raise HTTPException(422, "Invalid skill-pack resources or size") from None


def _unpack(raw):
    if not raw or len(raw) > MAX_ZIP_BYTES:
        raise ValueError("Archive exceeds size limit")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        if len(entries) > 128 or sum(i.file_size for i in entries) > MAX_EXPANDED_BYTES:
            raise ValueError("Archive exceeds expanded size or count limit")
        names = set()
        for item in entries:
            name, mode = item.filename, item.external_attr >> 16
            if (not name or len(name) > 160 or "\\" in name or "\x00" in name or PurePosixPath(name).is_absolute()
                or any(p in {"", ".", ".."} for p in name.split("/")) or name != item.orig_filename
                or name in names or stat.S_IFMT(mode) not in {0, stat.S_IFREG} or item.flag_bits & 1
                or item.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED} or item.file_size > MAX_FILE_BYTES):
                raise ValueError("Unsupported archive entry")
            names.add(name)
        manifest = SkillPackManifest.model_validate(_read_json(archive.read("manifest.json")))
        demos = sorted(n for n in names if n.startswith("demos/"))
        if demos != [f"demos/demo_{i:02d}.json" for i in range(len(demos))] or len(demos) > 64:
            raise ValueError("Invalid demonstration files")
        expected = {"scene.json", "task.json", "judge.json", "stress.json", *demos}
        if demos:
            expected.add("dataset/lerobot_bundle.zip")
        if names != expected | {"manifest.json"} or set(manifest.sha256) != expected:
            raise ValueError("Manifest contents mismatch")
        files = {name: archive.read(name) for name in expected}
        if any(hashlib.sha256(data).hexdigest() != manifest.sha256[name] for name, data in files.items()):
            raise ValueError("Digest mismatch")
        return manifest, files, demos


def import_skill_pack(raw):
    manifest, files, demo_names = _unpack(raw)
    scene = _portable_scene(Scene.model_validate(_read_json(files["scene.json"])))
    if scene.embodiment != manifest.embodiment:
        raise ValueError("Embodiment mismatch")
    stress = _read_json(files["stress.json"])
    if not isinstance(stress, dict) or set(stress) != {"stress_suite"} or stress["stress_suite"] not in {"none", "pen-v1", "general-v1"}:
        raise ValueError("Unsupported stress suite")
    task, task_id = _task_snapshot(_read_json(files["task.json"]), scene)
    task = bind_task(scene, task)
    judge_raw = _read_json(files["judge.json"])
    if not isinstance(judge_raw, dict) or set(judge_raw) - (set(JudgeSpec.model_fields) | {"version"}):
        raise ValueError("Unsupported judge fields")
    judge = {**_judge_snapshot(judge_raw), "id": uuid.uuid4().hex, "version": 1, "source": "imported"}
    judge["root_id"] = judge["id"]
    prepared = []
    # Validate every demo before allocating a simulator or writing artifacts.
    for name in demo_names:
        demo = PortableDemo.model_validate(_read_json(files[name]))
        _portable_scene(demo.scene)
        if demo.scene.embodiment != manifest.embodiment:
            raise ValueError("Demo embodiment mismatch")
        demo_task, demo_task_id = _task_snapshot(demo.task, demo.scene)
        prepared.append((demo, bind_task(demo.scene, demo_task), demo_task_id))
    items = [("judge", judge)]
    if task_id:
        items.append(("task", task))
    artifacts, demo_ids = [], []
    for demo, demo_task, demo_task_id in prepared:
        sim = make_simulator(demo.scene)
        frames, actions = [sim.snapshot()], []
        for action in demo.actions:
            item = action.model_dump(exclude={"seconds"}, exclude_none=True)
            actions.append(item)
            frames.append(sim.step(item))
        artifact = {"xml": sim.source, "scene": demo.scene.model_dump(), "frames": frames, "actions": actions,
                    "frequency": sim.frequency, "task": demo_task, "provenance": {"synthetic_simulation": True, "source": "skill_pack_replay"}}
        distances = [math.dist(a["ee"], b["ee"]) for a, b in zip(frames, frames[1:])]
        peaks = [max(distances[i*len(distances)//35:max(i*len(distances)//35+1, (i+1)*len(distances)//35)], default=0) for i in range(35)]
        body = {"id": uuid.uuid4().hex, "name": demo.name, "version": 1, "scene": demo.scene.model_dump(),
                "duration": frames[-1]["t"], "frames": len(frames), "source": "imported", "status": "candidate",
                "embodiment": demo.scene.embodiment, "task": demo_task, "task_id": demo_task_id,
                "motion_profile": [round(v/(max(peaks) or 1), 3) for v in peaks]}
        demo_ids.append(body["id"])
        items.append(("demo", body))
        if demo_task_id:
            items.append(("task", demo_task))
        artifacts.append((body, artifact))
    _publish(items, artifacts)
    return {"task_id": task_id, "judge_id": judge["id"], "demo_ids": demo_ids, "manifest": manifest.model_dump()}


@router.post("/skill-packs/import", status_code=201)
async def upload_skill_pack(request: Request):
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BASE64 + 2048:
            raise HTTPException(413, "Skill packs must be at most 32 MiB")
    try:
        spec = SkillPackImportRequest.model_validate_json(bytes(body))
        raw = base64.b64decode(spec.data_base64, validate=True)
        return await run_in_threadpool(import_skill_pack, raw)
    except HTTPException:
        raise
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, OverflowError, RecursionError, zipfile.BadZipFile, EOFError, NotImplementedError):
        raise HTTPException(422, "Invalid skill pack. Provide a bounded version 1 ZIP with matching digests and declarative demonstrations.") from None
