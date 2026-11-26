"""Router-only integration tests; application wiring belongs to main.py."""
import base64
from copy import deepcopy
import hashlib
import io
import json
import stat
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from studio import real_ingest as api, storage as db
from studio.adapters.simulation import make_simulator
from studio.judges import DEFAULT_RUBRIC
from studio.schemas import JudgeSpec, Scene
from studio.task_api import resolve_task


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "ROOT", tmp_path)
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def judge(client):
    return db.save("judge", {**JudgeSpec(name="State", rubric=DEFAULT_RUBRIC).model_dump(), "version": 3})


def real_payload():
    return {"name": "Lab recording", "robot_type": "franka-panda-real", "source": "real_robot", "frequency": 20,
        "task_description": "Place the block in the bin.",
        "frames": [{"t": t, "ee": [0, 0, .2], "gripper": 0, "closed": False} for t in [0, .05, .1]],
        "actions": [{"x": 0, "y": 0, "z": .2, "gripper": 0, "closed": False} for _ in range(2)]}


def jpeg(format="JPEG"):
    output = io.BytesIO()
    Image.new("RGB", (12, 12), "red").save(output, format=format)
    return base64.b64encode(output.getvalue()).decode()


def test_real_record_links_and_provenance(client):
    response = client.post("/api/real-episodes/import", json=real_payload())
    assert response.status_code == 201, response.text
    result = response.json()
    experiment = db.get("experiment", result["experiment_id"])
    episode = db.get("episode", result["episode_id"])
    artifact = db.read_artifact(episode["artifact_id"])
    assert experiment["adapter"] == "real_import"
    assert experiment["status"] == "completed"
    assert experiment["provenance"] == {"synthetic_simulation": False, "source": "real_robot", "robot_type": "franka-panda-real"}
    assert episode["experiment_id"] == experiment["id"]
    assert episode["evaluation_id"] is None
    assert artifact["xml"] == "" and artifact["real_episode"]
    assert artifact["frames"][0]["embodiment"] == "franka-panda-real"
    assert "cube" not in artifact["frames"][0]
    assert artifact["task"]["description"] == real_payload()["task_description"]
    assert artifact["frequency"] == 20
    db.save("experiment", {"adapter": "replay"})
    assert [e["id"] for e in client.get("/api/real-episodes").json()] == [experiment["id"]]


@pytest.mark.parametrize("source", ["external_eval", "teleop"])
def test_real_sources_and_frame_aligned_actions(client, source):
    payload = real_payload()
    payload["source"] = source
    payload["actions"].append(payload["actions"][0])
    assert client.post("/api/real-episodes/import", json=payload).status_code == 201


def test_real_jpeg_and_optional_objects(client):
    payload = real_payload()
    payload["frames"][0].update(camera_images={"wrist": jpeg()}, cube=[0, 0, .04],
        objects={"block": {"position": [0, 0, .04]}}, euler_xyz=[0, 0, 0])
    response = client.post("/api/real-episodes/import", json=payload)
    assert response.status_code == 201, response.text
    artifact = db.read_artifact(response.json()["artifact_id"])
    assert "camera_images" not in artifact["frames"][0]
    photo = artifact["camera_frames"][0]
    assert photo["camera"] == "wrist" and photo["t"] == 0
    with Image.open(io.BytesIO(base64.b64decode(photo["image"]))) as image:
        assert image.format == "JPEG"


@pytest.mark.parametrize("change", [
    {"frequency": 0}, {"frequency": 101}, {"frames": []}, {"actions": []},
    {"source": "simulation"}, {"robot_type": "../../robot"}, {"endpoint_token": "secret"},
    {"task_description": None}, {"task_id": "block-to-tray"}, {"name": " "},
])
def test_real_invalid_payload(client, change):
    payload = {**real_payload(), **change}
    assert client.post("/api/real-episodes/import", json=payload).status_code == 422
    assert not db.all_records("experiment")


@pytest.mark.parametrize("mutation", ["time", "vector", "extra", "actions", "nonfinite", "too_many"])
def test_real_frame_validation(client, mutation):
    payload = real_payload()
    if mutation == "time":
        payload["frames"][1]["t"] = 0
    elif mutation == "vector":
        payload["frames"][0]["ee"] = [1, 2]
    elif mutation == "extra":
        payload["frames"][0]["html"] = "<script>secret</script>"
    elif mutation == "actions":
        payload["actions"] *= 3
    elif mutation == "nonfinite":
        payload["frames"][0]["ee"][0] = "NaN"
    else:
        payload["frames"] *= 401
    assert client.post("/api/real-episodes/import", json=payload).status_code == 422


@pytest.mark.parametrize("image", ["not base64", base64.b64encode(b"not a jpeg").decode(), jpeg("PNG"), "A" * (4*((api.MAX_IMAGE_BYTES+2)//3)+4)])
def test_bad_cameras_do_not_persist(client, image):
    payload = real_payload()
    payload["frames"][0]["camera_images"] = {"overview": image}
    assert client.post("/api/real-episodes/import", json=payload).status_code == 422
    assert not db.all_records("experiment")
    assert not list(db.ROOT.glob("artifacts/*"))


def test_total_image_limit(client):
    payload = real_payload()
    payload["frames"][0]["camera_images"] = {f"cam{i}": jpeg() for i in range(16)}
    payload["frames"][1]["camera_images"] = {"one_more": jpeg()}
    assert client.post("/api/real-episodes/import", json=payload).status_code == 422


@pytest.mark.parametrize("field", ["judge_id", "task_id"])
def test_missing_references(client, field):
    payload = real_payload()
    payload[field] = "missing"
    if field == "task_id":
        payload.pop("task_description")
    assert client.post("/api/real-episodes/import", json=payload).status_code == 404


def test_real_task_snapshot_and_judge_failure(client, judge, monkeypatch):
    payload = real_payload()
    payload.pop("task_description")
    payload.update(task_id="block-to-tray", judge_id=judge["id"])
    monkeypatch.setattr(api, "judge_connection", lambda _: {"configured": True})
    def fail(*args):
        raise RuntimeError("Bearer secret-endpoint-token")
    monkeypatch.setattr(api, "evaluate", fail)
    result = client.post("/api/real-episodes/import", json=payload).json()
    assert result["evaluation_id"] is None
    assert result["task"]["schema_version"] == 2
    before = db.get("experiment", result["id"])
    db.update("judge", judge["id"], rubric="Changed rubric text")
    assert db.get("experiment", result["id"])["judge"] == before["judge"]
    assert "secret-endpoint-token" not in json.dumps(db.all_records("experiment"))


@pytest.mark.parametrize("configured", [False, True])
def test_real_immediate_evaluation(client, judge, monkeypatch, configured):
    monkeypatch.setattr(api, "judge_connection", lambda _: {"configured": configured})
    monkeypatch.setattr(api, "evaluate", lambda artifact, judge: {"status": "unknown", "outcomes": [], "needs_review": True, "kind": "state"})
    judge = db.save("judge", {**JudgeSpec(name="VLM", kind="vlm", model="test-vlm", rubric=DEFAULT_RUBRIC).model_dump(), "version": 1})
    payload = {**real_payload(), "judge_id": judge["id"]}
    result = client.post("/api/real-episodes/import", json=payload).json()
    evaluations = db.all_records("evaluation")
    assert len(evaluations) == int(configured)
    if configured:
        assert evaluations[0]["episode_id"] == result["episode_id"]
        assert db.get("episode", result["episode_id"])["initial_evaluation_id"] == evaluations[0]["id"]


@pytest.fixture
def demo(client):
    scene = Scene()
    sim = make_simulator(scene)
    action = {"x": -.2, "y": -.08, "z": .2, "closed": False}
    artifact = {"scene": scene.model_dump(), "xml": sim.source, "frames": [sim.snapshot(), sim.step(action)],
        "actions": [action], "frequency": sim.frequency, "task": resolve_task(scene, "block-to-tray")}
    return db.save("demo", {"name": "Recorded demo", "scene": scene.model_dump(), "embodiment": scene.embodiment,
        "artifact_id": db.write_artifact(artifact), "source": "scripted"})


def export(client, judge, demo=None):
    response = client.post("/api/skill-packs/export", json={"name": "Portable pick", "scene": {},
        "task_id": "block-to-tray", "judge_id": judge["id"], "demo_ids": [demo["id"]] if demo else [], "stress_suite": "general-v1"})
    assert response.status_code == 200, response.text
    return response.content


def unpack(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def pack(files, rehash=False):
    files = deepcopy(files)
    if rehash:
        manifest = json.loads(files["manifest.json"])
        manifest["sha256"] = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items() if name != "manifest.json"}
        files["manifest.json"] = json.dumps(manifest).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in files.items():
            archive.writestr(name, raw)
    return output.getvalue()


def upload(client, raw):
    return client.post("/api/skill-packs/import", json={"data_base64": base64.b64encode(raw).decode()})


def test_pack_round_trip_with_real_simulation(client, judge, demo):
    original_judge = deepcopy(judge)
    raw = export(client, judge, demo)
    files = unpack(raw)
    manifest = json.loads(files["manifest.json"])
    assert manifest["format"] == api.FORMAT
    assert manifest["paradigm_targets"] == ["in-context", "fine-tuned", "agent-program"]
    assert all(hashlib.sha256(files[name]).hexdigest() == digest for name, digest in manifest["sha256"].items())
    dataset = unpack(files["dataset/lerobot_bundle.zip"])
    assert json.loads(dataset["meta/info.json"])["total_episodes"] == 1
    # Source frame tampering cannot influence the freshly replayed demo.
    original = db.read_artifact(demo["artifact_id"])
    original["frames"][-1]["cube"] = [99, 99, 99]
    db.update("demo", demo["id"], artifact_id=db.write_artifact(original))
    response = upload(client, raw)
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["judge_id"] != judge["id"] and result["task_id"] != "block-to-tray"
    assert db.get("judge", judge["id"]) == original_judge
    assert db.get("judge", result["judge_id"])["version"] == 1
    imported = db.get("demo", result["demo_ids"][0])
    artifact = db.read_artifact(imported["artifact_id"])
    assert artifact["xml"] and len(artifact["frames"]) == 2
    assert artifact["frames"][-1]["cube"] != [99, 99, 99]
    assert artifact["provenance"]["synthetic_simulation"]
    assert imported["status"] == "candidate" and len(imported["motion_profile"]) == 35
    assert db.get("task", imported["task_id"])["id"] == artifact["task"]["id"]
    again = upload(client, raw).json()
    assert again["judge_id"] != result["judge_id"]
    assert again["demo_ids"] != result["demo_ids"]


def test_pack_without_demos_and_legacy_task(client, judge):
    response = client.post("/api/skill-packs/export", json={"name": "Legacy", "judge_id": judge["id"]})
    assert response.status_code == 200
    assert "dataset/lerobot_bundle.zip" not in unpack(response.content)
    result = upload(client, response.content)
    assert result.status_code == 201, result.text
    assert result.json()["task_id"] is None and result.json()["demo_ids"] == []


@pytest.mark.parametrize("attack", ["digest", "extra", "missing", "manifest_version", "embodiment", "judge_secret", "scene_path", "stress", "duplicate_json", "nonfinite"])
def test_pack_semantic_security(client, judge, attack):
    files = unpack(export(client, judge))
    if attack == "digest":
        files["task.json"] += b" "
    elif attack == "extra":
        files["evil.py"] = b"raise Exception()"
    elif attack == "missing":
        del files["task.json"]
    elif attack in {"manifest_version", "embodiment"}:
        manifest = json.loads(files["manifest.json"])
        manifest["version" if attack == "manifest_version" else "embodiment"] = 2 if attack == "manifest_version" else "franka-panda-v1"
        files["manifest.json"] = json.dumps(manifest).encode()
    elif attack == "judge_secret":
        value = json.loads(files["judge.json"])
        value["endpoint_token"] = "secret"
        files["judge.json"] = json.dumps(value).encode()
    elif attack == "scene_path":
        files["scene.json"] = b'{"xml":"/etc/passwd"}'
    elif attack == "stress":
        files["stress.json"] = b'{"stress_suite":"execute-python"}'
    elif attack == "duplicate_json":
        files["scene.json"] = b'{"seed":42,"seed":12}'
    else:
        files["scene.json"] = b'{"friction":NaN}'
    response = upload(client, pack(files, rehash=attack not in {"digest", "missing"}))
    assert response.status_code == 422, response.text
    assert len(db.all_records("judge")) == 1
    assert not db.all_records("task")


@pytest.mark.parametrize("path", ["../evil", "/absolute", "demos/../../evil", "demos\\evil", "./evil", "a//evil"])
def test_zip_slip(client, judge, path):
    files = unpack(export(client, judge))
    files[path] = b"payload"
    assert upload(client, pack(files, rehash=True)).status_code == 422


@pytest.mark.parametrize("attack", ["symlink", "duplicate", "count", "expanded", "file_size", "compression", "truncated", "invalid_base64"])
def test_zip_container_guards(client, judge, monkeypatch, attack):
    raw = export(client, judge)
    if attack == "invalid_base64":
        assert client.post("/api/skill-packs/import", json={"data_base64": "!!!!"}).status_code == 422
        return
    if attack == "truncated":
        raw = raw[:20]
    elif attack == "expanded":
        monkeypatch.setattr(api, "MAX_EXPANDED_BYTES", 10)
    elif attack == "file_size":
        monkeypatch.setattr(api, "MAX_FILE_BYTES", 10)
    elif attack == "count":
        raw = pack({f"file{i}": b"" for i in range(129)})
    elif attack == "compression":
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_BZIP2) as archive:
            archive.writestr("manifest.json", b"{}")
        raw = output.getvalue()
    else:
        output = io.BytesIO(raw)
        with zipfile.ZipFile(output, "a") as archive:
            if attack == "symlink":
                info = zipfile.ZipInfo("link")
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(info, "../../outside")
            else:
                with pytest.warns(UserWarning):
                    archive.writestr("manifest.json", b"{}")
        raw = output.getvalue()
    assert upload(client, raw).status_code == 422
    assert len(db.all_records("judge")) == 1


def test_request_size_bound(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_BASE64", 8)
    assert client.post("/api/skill-packs/import", content=b"x" * 2057).status_code == 413


def test_demo_validation_before_simulation_or_persistence(client, judge, demo, monkeypatch):
    files = unpack(export(client, judge, demo))
    value = json.loads(files["demos/demo_00.json"])
    value["frames"] = [{"success": True}]
    files["demos/demo_00.json"] = json.dumps(value).encode()
    def forbidden(*args):
        pytest.fail("Invalid demos must be rejected before simulation")
    monkeypatch.setattr(api, "make_simulator", forbidden)
    assert upload(client, pack(files, rehash=True)).status_code == 422
    assert len(db.all_records("demo")) == 1


def test_publication_failure_cleans_artifacts(client, judge, demo, monkeypatch):
    raw = export(client, judge, demo)
    before = set(db.ROOT.glob("artifacts/*"))
    def fail(*args):
        raise RuntimeError("database unavailable")
    monkeypatch.setattr(db, "save_many", fail)
    assert upload(client, raw).status_code == 422
    assert set(db.ROOT.glob("artifacts/*")) == before
    assert len(db.all_records("judge")) == 1


def test_export_rejects_real_promoted_demo(client, judge, demo):
    artifact = db.read_artifact(demo["artifact_id"])
    artifact["real_episode"] = True
    db.update("demo", demo["id"], artifact_id=db.write_artifact(artifact))
    response = client.post("/api/skill-packs/export", json={"name": "Unsafe", "judge_id": judge["id"], "demo_ids": [demo["id"]]})
    assert response.status_code == 422


def test_real_state_judge_requires_measured_geometry(client, judge):
    task = resolve_task(Scene(), "block-to-tray")
    task.pop("id")
    saved = db.save("task", task)
    payload = real_payload()
    payload.pop("task_description")
    payload.update(task_id=saved["id"], judge_id=judge["id"])
    for frame in payload["frames"]:
        frame["objects"] = {"cube": {"position": [.28, .05, .045], "extent": [.02, .02, .02], "speed": 0, "attached": False}}
    response = client.post("/api/real-episodes/import", json=payload)
    assert response.status_code == 201, response.text
    evaluation = db.get("evaluation", response.json()["evaluation_id"])
    assert evaluation["status"] == "pass"
    assert evaluation["judge"]["version"] == judge["version"]
    for frame in payload["frames"]:
        del frame["objects"]["cube"]["extent"]
    result = client.post("/api/real-episodes/import", json=payload).json()
    assert result["evaluation_id"] is None
    assert len(db.all_records("evaluation")) == 1


def test_real_preset_without_measured_bounds_stays_unjudged(client, judge):
    payload = real_payload()
    payload.pop("task_description")
    payload.update(task_id="block-to-tray", judge_id=judge["id"])
    for frame in payload["frames"]:
        frame["objects"] = {"cube": {"position": [.28, .05, .045], "extent": [.02, .02, .02], "speed": 0, "attached": False}}
    result = client.post("/api/real-episodes/import", json=payload).json()
    assert result["evaluation_id"] is None
