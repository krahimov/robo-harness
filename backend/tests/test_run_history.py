"""Run history, the trail behind each number, and the job lanes."""
import hashlib
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio import author_providers, provenance, storage
from studio.comparisons import interval
from studio.provenance import without_host_paths
from studio.run_history import _lane
from studio.teacher_student import checkpoint_folder
from studio.vector_policy import dataset_zip


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    monkeypatch.setattr(author_providers, "codex_status", lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"})
    from studio.main import app
    with TestClient(app) as client:
        yield client


def replay(client):
    bootstrap = client.get("/api/bootstrap").json()
    demo, judge = bootstrap["demos"][0], bootstrap["judges"][0]
    run = client.post("/api/experiments", json={"name": "Replay", "adapter": "replay", "demo_ids": [demo["id"]], "judge_id": judge["id"],
        "scene": demo["scene"], "episodes": 1})
    assert run.status_code == 202, run.text
    until = time.monotonic() + 20
    while time.monotonic() < until:
        detail = client.get(f"/api/experiments/{run.json()['id']}").json()
        if detail["status"] not in {"queued", "running"}:
            assert detail["status"] == "completed", detail
            return detail
        time.sleep(.02)
    pytest.fail("Experiment did not complete")


def test_runs_name_their_revision_and_keep_the_first_verdict(client):
    run = replay(client)
    assert run["runtime"] == provenance.runtime_stamp()
    assert run["created_at"] <= run["started_at"] <= run["finished_at"]
    episode = run["results"][0]
    before = client.get("/api/runs").json()
    row = next(r for r in before if r["id"] == run["id"])
    first = row["cells"][0]["status"]
    # A later verdict is stored next to the first one and must not change what the run reports.
    changed = storage.save("evaluation", {"episode_id": episode["id"], "status": "fail" if first == "pass" else "pass", "outcomes": []})
    storage.update("episode", episode["id"], evaluation_id=changed["id"])
    again = next(r for r in client.get("/api/runs").json() if r["id"] == run["id"])
    assert again["cells"] == row["cells"] and again["passes"] == row["passes"]
    assert row["ci95"] == interval(row["passes"], row["resolved"])


def test_trace_points_at_real_files_and_hashes(client, tmp_path):
    run = replay(client)
    trace = client.get(f"/api/runs/experiment/{run['id']}").json()
    assert trace["files"], trace
    for file in trace["files"]:
        assert not file["path"].startswith("/") and file["exists"]
        data = (tmp_path / file["path"]).read_bytes()
        assert file["bytes"] == len(data) and file["sha256"] == hashlib.sha256(data).hexdigest()
    kinds = {record["kind"] for record in trace["records"]}
    assert {"experiment", "judge", "demo", "episode", "evaluation"} <= kinds
    passed = next(n for n in trace["numbers"] if n["label"] == "Passed")
    assert passed["value"] == sum(i["value"] == "pass" for i in passed["inputs"])
    assert str(tmp_path) not in json.dumps(trace)


def test_failed_and_interrupted_work_is_listed_without_host_paths(client):
    storage.save("scene", {"name": "Broken", "status": "failed", "error": "No file at /Users/someone/models/arm.xml, stopped", "source": "claude"})
    storage.save("scene", {"name": "Idea", "status": "draft", "source": "claude"})
    storage.save("teacher_student_run", {"name": "Old failure", "status": "failed", "error": "stopped", "iterations": []})
    rows = {r["name"]: r for r in client.get("/api/runs").json()}
    assert rows["Broken"]["status"] == "failed" and rows["Broken"]["error"] == "No file at <path>, stopped"
    assert rows["Old failure"]["passes"] is None and rows["Old failure"]["ci95"] is None
    assert "Idea" not in rows


def test_a_developed_program_is_measured_by_its_final_evaluations_only(client):
    judge = client.get("/api/bootstrap").json()["judges"][0]
    run = storage.save("experiment", {"name": "Program", "status": "completed", "adapter": "astra", "episodes": 3, "judge": judge, "context": []})
    # Two development attempts, then three final ones. The judge passed the last, but the fixed state checks did not.
    for index, (phase, verdict, eligible) in enumerate([("development", "fail", False), ("development", "pass", True), ("holdout", "pass", True), ("holdout", "pass", True), ("holdout", "pass", False)]):
        episode = storage.save("episode", {"experiment_id": run["id"], "index": index + 1, "phase": phase, "scene": {"seed": 40 + index}, "eligible": eligible})
        evaluation = storage.save("evaluation", {"episode_id": episode["id"], "judge": judge, "status": verdict})
        storage.update("episode", episode["id"], evaluation_id=evaluation["id"], initial_evaluation_id=evaluation["id"])
    row = next(item for item in client.get("/api/runs").json() if item["id"] == run["id"])
    assert (row["passes"], row["resolved"], row["ci95"]) == (2, 3, interval(2, 3))
    assert [(cell["phase"], cell["status"]) for cell in row["cells"]] == [("development", "fail"), ("development", "pass"), ("holdout", "pass"), ("holdout", "pass"), ("holdout", "fail")]
    numbers = {number["label"]: number for number in client.get(f"/api/runs/experiment/{run['id']}").json()["numbers"]}
    assert numbers["Passed"]["value"] == 2 == sum(item["value"] for item in numbers["Passed"]["inputs"]) and numbers["Resolved"]["value"] == 3
    assert "development attempts are not counted" in numbers["Passed"]["formula"]


def test_teacher_student_counts_are_recounted_from_the_seeds(client):
    split = {"episodes": 3, "passes": 2, "ci95": interval(2, 3), "per_seed": [{"seed": 5, "passed": True}, {"seed": 6, "passed": False}, {"seed": 7, "passed": True}]}
    run = storage.save("teacher_student_run", {"name": "Run", "status": "completed", "best_policy_id": "p1", "holdout_episodes": 3,
        "baselines": {"replay": {"holdout": {**split, "passes": 1}}}, "iterations": [{"iteration": 1, "policy_id": "p1", "holdout": split}]})
    trace = client.get(f"/api/runs/teacher-student/{run['id']}").json()
    assert [c["status"] for c in trace["run"]["cells"]] == ["pass", "fail", "pass"]
    numbers = {n["label"]: n for n in trace["numbers"]}
    assert numbers["Iteration 1, held-out passes"]["matches"] is True
    assert numbers["Open-loop replay, held-out passes"]["matches"] is False


def test_checkpoint_files_are_found_and_their_training_set_is_checked(client):
    episode = {"obs": np.ones((4, 3)), "actions": np.zeros((4, 2)), "seed": 7}
    archive, content = dataset_zip([episode], {"name": "Set"})
    changed, _ = dataset_zip([{**episode, "actions": np.ones((4, 2))}], {"name": "Set"})
    run = storage.save("teacher_student_run", {"name": "Run", "status": "completed"})
    cases = [("code_scene", archive, content, True), ("code_scene", changed, content, False), ("code_scene", b"not a zip", content, False),
        ("fixture", b"data", hashlib.sha256(b"data").hexdigest(), True), ("fixture", b"other", hashlib.sha256(b"data").hexdigest(), False)]
    for index, (kind, data, digest, _) in enumerate(cases):
        policy = storage.save("student_policy", {"name": f"Policy {index}", "run_id": run["id"], "iteration": index, "kind": kind, "dataset_sha256": digest})
        folder = checkpoint_folder(policy)
        folder.mkdir(parents=True)
        (folder / ("policy.json" if kind == "code_scene" else "manifest.json")).write_text("{}")
        (folder / "dataset.zip").write_bytes(data)
    trace = client.get(f"/api/runs/teacher-student/{run['id']}").json()
    assert {file["path"].rsplit("/", 1)[1] for file in trace["files"] if file["exists"]} == {"policy.json", "manifest.json", "dataset.zip"}
    assert [check["ok"] for check in trace["checks"]] == [case[3] for case in cases]
    assert trace["checks"][2]["recomputed"] is None


def test_a_study_is_listed_with_its_phases_and_digests(client):
    bootstrap = client.get("/api/bootstrap").json()
    first = bootstrap["demos"][0]["id"]
    second = client.post("/api/demos", json={"name": "Second start", "scene": {"seed": 17, "cube_x": -.29}}).json()["id"]
    study = client.post("/api/studies", json={"name": "Study", "question": "Does it help?", "judge_id": bootstrap["judges"][0]["id"],
        "arms": [{"name": "One", "demo_ids": [first]}, {"name": "Two", "demo_ids": [first, second]}], "scene": {"variation": .02}, "horizon_steps": 190,
        "phases": {"qualify": {"episodes": 1, "first_seed": 1000}, "pilot": {"episodes": 1, "first_seed": 2000}, "confirm": {"episodes": 1, "first_seed": 3000}}}).json()
    row = next(r for r in client.get("/api/runs").json() if r["kind"] == "study")
    assert row["status"] == "open" and row["note"] == "Qualify can start" and row["verdict"] is None and row["runtime"] == provenance.runtime_stamp()
    for phase in ("qualify", "pilot", "confirm"):
        assert client.post(f"/api/studies/{study['id']}/phases/{phase}/start").status_code == 202
        until = time.monotonic() + 20
        while client.get(f"/api/studies/{study['id']}").json()["status"] == "running" and time.monotonic() < until:
            time.sleep(.02)
    client.post(f"/api/studies/{study['id']}/lock")
    rows = client.get("/api/runs").json()
    row = next(r for r in rows if r["kind"] == "study")
    assert row["status"] == "locked" and row["verdict"] == "Two: no difference shown" and [len(arm["cells"]) for arm in row["arms"]] == [1, 1]
    assert [r["parent"] for r in rows if r["kind"] == "comparison"] == [{"kind": "study", "id": study["id"]}] * 3
    trace = client.get(f"/api/runs/study/{study['id']}").json()
    assert [check["ok"] for check in trace["checks"]] == [True, True]
    assert [r["role"] for r in trace["records"] if r["kind"] == "comparison"] == ["Qualify, attempt 1", "Pilot, attempt 1", "Confirm, attempt 1"]
    assert all(n["matches"] for n in trace["numbers"] if n["reported"] is not None) and all(file["exists"] for file in trace["files"])


def test_unknown_runs_are_404(client):
    assert client.get("/api/runs/experiment/" + "0" * 32).status_code == 404
    assert client.get("/api/runs/secrets/" + "0" * 32).status_code == 404


def test_system_reports_lanes_and_no_identity(client, tmp_path):
    body = client.get("/api/system").json()
    lanes = {lane["id"]: lane for lane in body["lanes"]}
    assert lanes["experiments"]["limit"] == 8 and lanes["teacher-student"]["limit"] == 4
    assert all(lane["accepting"] and not lane["running"] for lane in body["lanes"])
    assert str(tmp_path) not in json.dumps(body)


def test_a_waiting_job_says_what_it_waits_for():
    jobs = [{"name": "A", "status": "running", "created_at": "1"}, {"name": "C", "status": "queued", "created_at": "3"}, {"name": "B", "status": "queued", "created_at": "2"}]
    lane = _lane("x", "X", 1, 3, jobs, "full")
    assert [(j["name"], j["position"]) for j in lane["waiting"]] == [("B", 1), ("C", 2)]
    assert "“A”" in lane["waiting"][0]["reason"] and "“B”" in lane["waiting"][1]["reason"]
    assert lane["accepting"] is False


@pytest.mark.parametrize("text", ["see https://example.com/tmp/file", "12/usr ratio", "pass/fail"])
def test_ordinary_text_is_left_alone(text):
    assert without_host_paths(text) == text


def test_a_recording_is_sent_as_it_was_stored(client, tmp_path):
    demo = client.get("/api/bootstrap").json()["demos"][0]
    response = client.get(f"/api/artifacts/{demo['artifact_id']}")
    assert response.headers["content-type"] == "application/json"
    assert response.content == (tmp_path / "artifacts" / f"{demo['artifact_id']}.json").read_bytes() and response.json() == storage.read_artifact(demo["artifact_id"])
    assert client.get("/api/artifacts/" + "0" * 32).status_code == 404 == client.get("/api/artifacts/..%2Fstudio").status_code
