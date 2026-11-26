"""Blender trajectory re-rendering. Runs without bpy: the real worker module is
loaded against a recording fake of bpy/mathutils, so the studio <-> worker
contract is exercised end to end without a Blender install."""
import importlib.util
import io
import json
import math
import sys
import threading
import types
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import mujoco
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from studio import blender_adapter as adapter, blender_render as render, storage
from studio.adapters.simulation import default_waypoints, record
from studio.authoring import AuthorError
from studio.schemas import Scene

WORKER = Path(__file__).resolve().parents[2] / "integrations/blender/worker.py"
JPEG = b"\xff\xd8\xff\xe0" + b"fake-jpeg-frame" + b"\xff\xd9"


# ---------------------------------------------------------------- fakes ----

class FakeMatrix:
    def __init__(self, rows):
        self.rows = [list(r) for r in rows]


class FakeVector:
    def __init__(self, values):
        self.values = list(values)

    def __sub__(self, other):
        return FakeVector(a - b for a, b in zip(self.values, other.values))

    def to_track_quat(self, *args):
        return MagicMock()


def fake_bpy():
    bpy = MagicMock(name="bpy")
    bpy.app.version_string = "5.2.1-test"
    bpy.renders = []
    scene = bpy.context.scene
    bpy.data.objects.new.side_effect = lambda name, data: MagicMock(name="object:" + name, data=data)

    def render_still(write_still):
        assert write_still is True
        camera = scene.camera
        bpy.renders.append({"path": scene.render.filepath, "matrix": camera.matrix_world.rows,
            "angle_y": camera.data.angle_y, "engine": scene.render.engine})
        Path(scene.render.filepath).write_bytes(JPEG)

    bpy.ops.render.render.side_effect = render_still
    return bpy


def load_worker(monkeypatch, bpy=None):
    bpy = bpy or fake_bpy()
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setitem(sys.modules, "mathutils", types.SimpleNamespace(Matrix=FakeMatrix, Vector=FakeVector))
    spec = importlib.util.spec_from_file_location("studio_blender_worker_under_test", WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, bpy


@pytest.fixture(scope="module")
def artifact():
    scene = Scene()
    return record(scene, default_waypoints(scene))


@pytest.fixture
def worker(monkeypatch):
    return load_worker(monkeypatch)


@pytest.fixture
def studio(tmp_path, monkeypatch, worker, artifact):
    """Configured studio whose Blender subprocess is the real worker on fake bpy."""
    module, bpy = worker
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    monkeypatch.setattr(adapter, "status", lambda: {"configured": True, "version": "test"})
    calls = []

    def run_worker(mode, folder, event):
        calls.append((mode, folder))
        assert mode == "render_trajectory" and not event.is_set()
        module.render_trajectory(folder, json.loads((folder / "trajectory.json").read_text()))

    monkeypatch.setattr(adapter, "run_worker", run_worker)
    app = FastAPI()
    app.include_router(render.router)
    artifact_id = storage.write_artifact(artifact)
    return types.SimpleNamespace(client=TestClient(app), artifact_id=artifact_id, calls=calls, bpy=bpy, worker=module)


def request(**changes):
    return render.TrajectoryRenderRequest(**{"artifact_id": "a" * 32, **changes})


# ------------------------------------------------------- request model ----

def test_request_defaults_match_contract():
    spec = request()
    assert (spec.max_frames, spec.width, spec.height, spec.samples) == (8, 320, 240, 8)
    assert spec.cameras == ["overview", "wrist"] and spec.randomization == "studio" and spec.seed == 0
    assert spec.engine == "CYCLES" and spec.source() == ("artifact", "a" * 32)


@pytest.mark.parametrize("changes", [
    {"max_frames": 0}, {"max_frames": 33}, {"width": 159}, {"width": 641}, {"height": 119}, {"height": 481},
    {"samples": 3}, {"samples": 33}, {"seed": -1}, {"seed": 2**31}, {"randomization": "neon"},
    {"cameras": []}, {"cameras": ["overhead"]}, {"cameras": ["wrist", "wrist"]}, {"engine": "WORKBENCH"},
    {"script": "import os"}, {"max_frames": True}, {"samples": 8.5}, {"artifact_id": "../../etc/passwd"},
    {"artifact_id": "A" * 32},
])
def test_request_rejects_out_of_bounds_and_unknown_fields(changes):
    with pytest.raises(ValidationError):
        request(**changes)


@pytest.mark.parametrize("sources", [{}, {"artifact_id": "a" * 32, "demo_id": "b" * 32},
    {"demo_id": "b" * 32, "episode_id": "c" * 32}])
def test_request_needs_exactly_one_source(sources):
    with pytest.raises(ValidationError, match="exactly one"):
        render.TrajectoryRenderRequest(**sources)
    assert render.TrajectoryRenderRequest(episode_id="c" * 32).source() == ("episode", "c" * 32)


def test_request_enforces_combined_sample_budget():
    assert request(max_frames=32, width=320, height=240, samples=32)
    with pytest.raises(ValidationError, match="sample budget"):
        request(max_frames=32, width=640, height=480, samples=32)


@pytest.mark.parametrize("count,limit,expected", [(1, 8, [0]), (5, 8, [0, 1, 2, 3, 4]), (10, 1, [0]),
    (10, 2, [0, 9]), (181, 8, [0, 26, 51, 77, 103, 129, 154, 180]), (0, 4, [])])
def test_sample_indexes_are_uniform_and_keep_endpoints(count, limit, expected):
    assert render.sample_indexes(count, limit) == expected


def test_sample_indexes_never_exceed_budget():
    for count in range(1, 80):
        for limit in range(1, 33):
            indexes = render.sample_indexes(count, limit)
            assert len(indexes) <= limit and indexes == sorted(set(indexes))
            assert indexes[0] == 0 and (limit == 1 or indexes[-1] == count - 1)


# ------------------------------------------------- trajectory extraction ----

def test_extracted_cameras_match_mujoco_exactly(artifact):
    payload = render.extract_trajectory_payload(artifact, request(max_frames=6))
    model = mujoco.MjModel.from_xml_string(artifact["xml"])
    data = mujoco.MjData(model)
    assert [f["source_index"] for f in payload["frames"]] == render.sample_indexes(len(artifact["frames"]), 6)
    for sample in payload["frames"]:
        frame = artifact["frames"][sample["source_index"]]
        data.qpos[:] = frame["qpos"]
        mujoco.mj_forward(model, data)
        assert sample["t"] == pytest.approx(frame["t"])
        for name in ("overview", "wrist"):
            id = model.camera(name).id
            pose = sample["camera_poses"][name]
            assert pose["position"] == pytest.approx(data.cam_xpos[id].tolist(), abs=1e-6)
            assert pose["matrix"] == pytest.approx(data.cam_xmat[id].tolist(), abs=1e-6)
            assert pose["fovy"] == pytest.approx(model.cam_fovy[id])
            rotation = np.array(pose["matrix"]).reshape(3, 3)
            assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
    # MuJoCo and Blender cameras both look down local -Z: the overview faces the table.
    first = payload["frames"][0]["camera_poses"]["overview"]
    forward = -np.array(first["matrix"]).reshape(3, 3)[:, 2]
    assert forward @ (-np.array(first["position"])) > 0
    # The wrist camera rides the gripper; it moves when the gripper moves.
    wrist = [tuple(f["camera_poses"]["wrist"]["position"]) for f in payload["frames"]]
    assert len(set(wrist)) > 1


def test_extracted_geometry_is_numbers_only_and_moves_dynamic_bodies(artifact):
    payload = render.extract_trajectory_payload(artifact, request(max_frames=8, randomization="randomized", seed=7))
    assert payload["format"] == "studio-blender-trajectory-v1" and "xml" not in json.dumps(payload)
    assert payload["domain_randomization"] == {"preset": "randomized", "seed": 7}
    assert payload["resolution"] == {"width": 320, "height": 240} and payload["engine"] == "CYCLES"
    names = [g["name"] for g in payload["geoms"]]
    assert len(names) == len(set(names)) and "table" in names and "block" in names
    assert next(g for g in payload["geoms"] if g["name"] == "table")["role"] == "table"
    assert payload["floor_z"] < -0.07
    assert {g["name"] for g in payload["frames"][0]["geoms"]} == set(names)
    later = {g["name"] for g in payload["frames"][-1]["geoms"]}
    assert "block" in later and "table" not in later  # static world geoms are placed once
    start = next(g for g in payload["frames"][0]["geoms"] if g["name"] == "block")["position"]
    end = next(g for g in payload["frames"][-1]["geoms"] if g["name"] == "block")["position"]
    assert np.linalg.norm(np.array(start) - end) > 0.05  # the cube travels to the tray
    json.dumps(payload, allow_nan=False)


def test_extraction_reports_missing_cameras_and_bad_states(artifact):
    without_wrist = {**artifact, "xml": artifact["xml"].replace('<camera name="wrist"', '<camera name="side"')}
    with pytest.raises(ValueError, match="no wrist camera"):
        render.extract_trajectory_payload(without_wrist, request())
    assert render.extract_trajectory_payload(without_wrist, request(cameras=["overview"]))["cameras"] == ["overview"]
    broken = {**artifact, "frames": [{**artifact["frames"][0], "qpos": [0.0]}]}
    with pytest.raises(ValueError, match="joints"):
        render.extract_trajectory_payload(broken, request())
    with pytest.raises(ValueError, match="no MuJoCo trajectory"):
        render.extract_trajectory_payload({"frames": []}, request())
    with pytest.raises(ValueError, match="could not be loaded"):
        render.extract_trajectory_payload({**artifact, "xml": "<mujoco><bad"}, request())


# ------------------------------------------------------------- worker ----

def test_worker_keeps_existing_modes_and_dispatches_new_one(worker):
    module, _ = worker
    assert callable(module.build) and callable(module.preview) and callable(module.render_trajectory)
    source = WORKER.read_text()
    assert "if mode=='build':" in source and "elif mode=='preview':" in source
    assert "elif mode=='render_trajectory':" in source and "Unsupported Blender worker operation" in source
    for forbidden in ("exec(", "eval(", "subprocess", "__import__", "os.system"):
        assert forbidden not in source


@pytest.mark.parametrize("preset", ["studio", "warm_factory", "cool_lab", "randomized"])
def test_randomization_is_seeded_deterministic_and_bounded(worker, preset):
    module, _ = worker
    looks = [module.resolve_randomization(preset, seed) for seed in range(12)]
    assert looks[3] == module.resolve_randomization(preset, 3)
    assert len({json.dumps(look, sort_keys=True) for look in looks}) == 12
    for look in looks:
        assert look["preset"] == preset
        for light in ("key_light", "fill_light"):
            assert 30 <= look[light]["energy"] <= 400 and 2500 <= look[light]["kelvin"] <= 8300
            assert all(0 <= c <= 1 for c in look[light]["color"]) and len(look[light]["position"]) == 3
        assert 0.05 <= look["table"]["roughness"] <= 0.95 and all(0.7 <= t <= 1.3 for t in look["table"]["tint"])
        assert all(0 <= c <= 1 for c in look["world"]["color"] + look["floor"]["color"])
        assert 0.2 <= look["world"]["strength"] <= 1.0


def test_presets_differ_in_colour_temperature_and_reject_bad_input(worker):
    module, _ = worker
    warm, cool = module.resolve_randomization("warm_factory", 1), module.resolve_randomization("cool_lab", 1)
    assert warm["key_light"]["kelvin"] < 4000 < 7000 < cool["key_light"]["kelvin"]
    assert warm["key_light"]["color"][0] > warm["key_light"]["color"][2]
    assert cool["key_light"]["color"][2] > cool["key_light"]["color"][0] * 0.9
    assert warm["table"]["roughness"] > cool["table"]["roughness"]
    for preset, seed in [("neon", 0), ("studio", -1), ("studio", 2**31), ("studio", True), ("studio", 1.5)]:
        with pytest.raises(ValueError):
            module.resolve_randomization(preset, seed)


@pytest.mark.parametrize("kind,size,extent", [("box", [.1, .2, .3], [.1, .2, .3]), ("cylinder", [.05, .2, 0], [.05, .05, .2]),
    ("sphere", [.07, 0, 0], [.07, .07, .07]), ("ellipsoid", [.1, .2, .3], [.1, .2, .3]),
    ("capsule", [.03, .1, 0], [.03, .03, .13]), ("plane", [0, 0, .1], [5, 5, 0])])
def test_primitive_meshes_follow_mujoco_half_extents(worker, kind, size, extent):
    module, _ = worker
    vertices, faces = module.primitive_mesh(kind, size)
    points = np.array(vertices)
    assert np.allclose(points.max(axis=0), extent, atol=1e-6) and np.allclose(points.min(axis=0), -np.array(extent), atol=1e-6)
    assert all(0 <= i < len(vertices) for face in faces for i in face) and all(len(set(f)) == len(f) for f in faces)


@pytest.mark.parametrize("mutate,message", [
    (lambda p: p.update(format="other"), "format"),
    (lambda p: p.update(resolution={"width": 641, "height": 240}), "640x480"),
    (lambda p: p.update(resolution={"width": 320, "height": 481}), "640x480"),
    (lambda p: p.update(samples=3), "Samples"), (lambda p: p.update(samples=33), "Samples"),
    (lambda p: p.update(engine="WORKBENCH"), "Engine"),
    (lambda p: p.update(cameras=["overview", "overhead"]), "subset"),
    (lambda p: p.update(domain_randomization={"preset": "neon", "seed": 0}), "preset"),
    (lambda p: p.update(frames=p["frames"] * 5), "between 1 and 32"),
    (lambda p: p["frames"][1]["camera_poses"].pop("wrist"), "camera pose"),
    (lambda p: p["frames"][1]["camera_poses"]["wrist"].update(fovy=0), "fovy"),
    (lambda p: p["frames"][2]["geoms"][0].update(position=[float("nan"), 0, 0]), "finite"),
    (lambda p: p["frames"][2]["geoms"].append({"name": "ghost", "position": [0, 0, 0], "matrix": [1, 0, 0, 0, 1, 0, 0, 0, 1]}), "undeclared"),
    (lambda p: p["geoms"].append(dict(p["geoms"][0])), "unique"),
    (lambda p: p["geoms"][0].update(type="hfield"), "Unsupported geom type"),
    (lambda p: p["geoms"][0].update(type="mesh", mesh_vertices=[[0, 0, 0]], mesh_faces=[[0, 0, 5]]), "face indexes"),
    (lambda p: p["geoms"][0].update(color=[2, 0, 0, 1]), "between 0 and 1"),
])
def test_worker_revalidates_every_bound(worker, artifact, mutate, message):
    module, _ = worker
    payload = render.extract_trajectory_payload(artifact, request(max_frames=8))
    mutate(payload)
    with pytest.raises(ValueError, match=message):
        module.validate_trajectory(payload)


def test_worker_builds_scene_once_and_renders_every_camera_and_frame(worker, artifact, tmp_path):
    module, bpy = worker
    payload = render.extract_trajectory_payload(artifact, request(max_frames=5, randomization="cool_lab", seed=11,
        width=400, height=300, samples=16))
    module.render_trajectory(tmp_path, payload)
    bpy.ops.wm.read_factory_settings.assert_called_once_with(use_empty=True)
    created = [call.args[0] for call in bpy.data.meshes.new.call_args_list]
    assert created.count("table") == 1 and len(created) == len(payload["geoms"]) + 1  # + studio floor
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["format"] == "studio-blender-trajectory-v1" and manifest["frame_count"] == 5
    assert manifest["blender_version"] == "5.2.1-test" and manifest["engine"] == "CYCLES" and manifest["samples"] == 16
    assert manifest["resolution"] == {"width": 400, "height": 300}
    assert manifest["domain_randomization"] == module.resolve_randomization("cool_lab", 11)
    assert set(manifest["timing"]) == {"scene_setup_seconds", "render_seconds", "total_seconds"}
    assert len(bpy.renders) == 10
    for number, (record_, sample) in enumerate(zip(manifest["frames"], payload["frames"])):
        assert record_["index"] == number and record_["source_index"] == sample["source_index"] and record_["t"] == sample["t"]
        for camera in ("overview", "wrist"):
            relative = f"frames/{camera}/frame_{number:04d}.jpg"
            assert record_["images"][camera] == relative and (tmp_path / relative).read_bytes() == JPEG
            shot = next(r for r in bpy.renders if r["path"] == str(tmp_path / relative))
            pose = sample["camera_poses"][camera]
            m, p = pose["matrix"], pose["position"]
            assert shot["matrix"] == [[m[0], m[1], m[2], p[0]], [m[3], m[4], m[5], p[1]], [m[6], m[7], m[8], p[2]], [0, 0, 0, 1]]
            assert shot["angle_y"] == pytest.approx(math.radians(pose["fovy"]))
    scene = bpy.context.scene
    assert scene.render.resolution_x == 400 and scene.render.resolution_y == 300
    assert scene.render.image_settings.file_format == "JPEG" and scene.cycles.samples == 16 and scene.cycles.device == "CPU"


def test_worker_eevee_engine_uses_eevee_samples(worker, artifact, tmp_path):
    module, bpy = worker
    payload = render.extract_trajectory_payload(artifact, request(max_frames=1, cameras=["overview"], engine="BLENDER_EEVEE_NEXT"))
    module.render_trajectory(tmp_path, payload)
    assert bpy.context.scene.eevee.taa_render_samples == 8
    assert json.loads((tmp_path / "manifest.json").read_text())["engine"] == "BLENDER_EEVEE_NEXT"


# ---------------------------------------------------------------- API ----

def test_render_endpoint_publishes_frames_manifest_and_bundle(studio):
    response = studio.client.post("/api/blender/render-trajectory", json={"artifact_id": studio.artifact_id,
        "max_frames": 4, "randomization": "warm_factory", "seed": 42})
    assert response.status_code == 200, response.text
    body = response.json()
    render_id = body["render_id"]
    folder = storage.ROOT / "blender_renders" / render_id
    assert (folder / "complete").read_text() == "ready" and not (folder / "complete.tmp").exists()
    assert body["source"] == {"kind": "artifact", "id": studio.artifact_id}
    assert body["frame_count"] == 4 and body["cameras"] == ["overview", "wrist"] and body["seed"] == 42
    assert body["domain_randomization"]["preset"] == "warm_factory" and body["blender_version"] == "5.2.1-test"
    assert body["bundle_url"] == f"/api/blender/renders/{render_id}/bundle.zip"
    assert [f["source_index"] for f in body["frames"]] == render.sample_indexes(181, 4)
    for frame in body["frames"]:
        for camera, url in frame["images"].items():
            assert url == f"/api/blender/renders/{render_id}/frames/{camera}/frame_{frame['index']:04d}.jpg"
            image = studio.client.get(url)
            assert image.status_code == 200 and image.content == JPEG
            assert image.headers["content-type"] == "image/jpeg" and image.headers["x-content-type-options"] == "nosniff"
    bundle = studio.client.get(body["bundle_url"])
    assert bundle.status_code == 200 and bundle.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        names = set(archive.namelist())
        assert {"manifest.json", "trajectory.json", "request.json"} <= names
        assert {f"frames/{c}/frame_{i:04d}.jpg" for c in ("overview", "wrist") for i in range(4)} <= names
        assert not any(n.endswith(".log") or n.startswith("/") or ".." in n for n in names)
        assert json.loads(archive.read("manifest.json"))["frame_count"] == 4
    assert studio.client.get(f"/api/blender/renders/{render_id}").json() == body
    assert studio.client.get(f"/api/blender/renders/{render_id}/manifest.json").json()["frame_count"] == 4
    assert [mode for mode, _ in studio.calls] == ["render_trajectory"]


def test_render_endpoint_resolves_demo_and_episode_sources(studio):
    demo = storage.save("demo", {"name": "Demo", "artifact_id": studio.artifact_id})
    episode = storage.save("episode", {"index": 1, "artifact_id": studio.artifact_id})
    for key, record_ in (("demo_id", demo), ("episode_id", episode)):
        response = studio.client.post("/api/blender/render-trajectory",
            json={key: record_["id"], "max_frames": 2, "cameras": ["wrist"]})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["source"] == {"kind": key[:-3], "id": record_["id"], "artifact_id": studio.artifact_id}
        assert list(body["frames"][0]["images"]) == ["wrist"]


def test_render_endpoint_requires_installed_blender(studio, monkeypatch):
    monkeypatch.setattr(adapter, "status", lambda: {"configured": False, "message": "Install Blender"})
    response = studio.client.post("/api/blender/render-trajectory", json={"artifact_id": studio.artifact_id})
    assert response.status_code == 409
    assert "uv sync --project integrations/blender" in response.json()["detail"]
    assert not studio.calls and not (storage.ROOT / "blender_renders").exists()


def test_render_endpoint_validation_and_missing_sources(studio):
    client = studio.client
    assert client.post("/api/blender/render-trajectory", json={"artifact_id": studio.artifact_id, "width": 2000}).status_code == 422
    assert client.post("/api/blender/render-trajectory", json={"artifact_id": studio.artifact_id, "python": "x"}).status_code == 422
    assert client.post("/api/blender/render-trajectory", json={}).status_code == 422
    for body in ({"artifact_id": "f" * 32}, {"demo_id": "f" * 32}, {"episode_id": "f" * 32}):
        assert client.post("/api/blender/render-trajectory", json=body).status_code == 404
    orphan = storage.save("demo", {"name": "No artifact"})
    assert client.post("/api/blender/render-trajectory", json={"demo_id": orphan["id"]}).status_code == 404
    assert not studio.calls


def test_failed_or_timed_out_worker_leaves_no_render(studio, monkeypatch):
    def fail(mode, folder, event):
        raise ValueError("Blender could not build or render this geometry. Simplify its parts.")
    monkeypatch.setattr(adapter, "run_worker", fail)
    response = studio.client.post("/api/blender/render-trajectory", json={"artifact_id": studio.artifact_id})
    assert response.status_code == 422 and "Blender could not" in response.json()["detail"]
    def timeout(mode, folder, event):
        raise AuthorError("Blender timed out. Simplify the scene and retry.")
    monkeypatch.setattr(adapter, "run_worker", timeout)
    response = studio.client.post("/api/blender/render-trajectory", json={"artifact_id": studio.artifact_id})
    assert response.status_code == 409 and "timed out" in response.json()["detail"]
    assert list((storage.ROOT / "blender_renders").iterdir()) == []


@pytest.mark.parametrize("tamper", ["extra_path", "not_jpeg", "missing_frame", "wrong_count"])
def test_tampered_worker_output_is_never_published(studio, monkeypatch, tamper):
    honest = adapter.run_worker
    def tampered(mode, folder, event):
        honest(mode, folder, event)
        manifest = json.loads((folder / "manifest.json").read_text())
        if tamper == "extra_path":
            manifest["frames"][0]["images"]["overview"] = "../../studio.sqlite"
        elif tamper == "not_jpeg":
            (folder / "frames/overview/frame_0001.jpg").write_bytes(b"<html>")
        elif tamper == "missing_frame":
            (folder / "frames/wrist/frame_0000.jpg").unlink()
        else:
            manifest["frames"].pop(); manifest["frame_count"] -= 1
        (folder / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(adapter, "run_worker", tampered)
    response = studio.client.post("/api/blender/render-trajectory", json={"artifact_id": studio.artifact_id, "max_frames": 3})
    assert response.status_code == 422
    assert list((storage.ROOT / "blender_renders").iterdir()) == []


def test_concurrent_render_is_refused(studio):
    assert render._render_lock.acquire(blocking=False)
    try:
        response = studio.client.post("/api/blender/render-trajectory", json={"artifact_id": studio.artifact_id})
        assert response.status_code == 429
    finally:
        render._render_lock.release()
    assert not studio.calls


def test_file_routes_reject_traversal_and_unpublished_renders(studio):
    client = studio.client
    render_id = client.post("/api/blender/render-trajectory", json={"artifact_id": studio.artifact_id, "max_frames": 2}).json()["render_id"]
    base = f"/api/blender/renders/{render_id}"
    assert client.get(f"{base}/frames/overview/frame_0001.jpg").status_code == 200
    for path in [f"{base}/frames/overview/frame_0002.jpg", f"{base}/frames/overhead/frame_0000.jpg",
            f"{base}/frames/overview/frame_1.jpg", f"{base}/frames/overview/frame_0000.png",
            f"{base}/frames/overview/..%2Fmanifest.json", f"{base}/frames/..%2F..%2Fstudio.sqlite/frame_0000.jpg",
            f"{base}/frames/overview/frame_0000.jpg%0A", f"{base}/frames/%2E%2E/frame_0000.jpg",
            "/api/blender/renders/invalid/bundle.zip", "/api/blender/renders/" + "A" * 32 + "/bundle.zip",
            "/api/blender/renders/..%2F..%2Fartifacts/bundle.zip", "/api/blender/renders/" + "0" * 32 + "/bundle.zip",
            "/api/blender/renders/" + "0" * 32]:
        assert client.get(path).status_code == 404, path
    # A folder without the atomic completion marker is invisible.
    (storage.ROOT / "blender_renders" / render_id / "complete").unlink()
    assert client.get(f"{base}/bundle.zip").status_code == 404
    assert client.get(f"{base}/frames/overview/frame_0000.jpg").status_code == 404


def test_render_folder_rejects_non_ids():
    for value in ["", "a" * 31, "a" * 33, "../" + "a" * 29, "a" * 32 + "\n", None]:
        with pytest.raises(ValueError):
            render.render_folder(value)
    assert render.render_folder("a" * 32) == storage.ROOT / "blender_renders" / ("a" * 32)
