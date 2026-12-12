from fastapi.testclient import TestClient

from studio import storage
from studio.main import app


def test_history_keeps_original_outcomes_and_unfinished_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    run = storage.save("experiment", {"context": [{"id": "demo"}], "judge": {"version": 3},
                                      "status": "completed", "name": "Original"})
    failed = storage.save("experiment", {"context": [], "judge": {"version": 4}, "status": "failed"})
    original = storage.save("evaluation", {"status": "fail"})
    rejudge = storage.save("evaluation", {"status": "pass"})
    for index, fields in enumerate([
        {"evaluation_id": rejudge["id"], "initial_evaluation_id": original["id"]},
        {"evaluation_id": rejudge["id"]},
        {"initial_evaluation_id": "missing", "evaluation_id": rejudge["id"]},
        {},
    ], 1):
        storage.save("episode", {"experiment_id": run["id"], "index": index,
                                 "scene": {"seed": index}, "artifact_id": str(index), **fields})

    response = TestClient(app).get("/api/experiments")
    assert response.status_code == 200
    empty, summary = response.json()
    assert empty["id"] == failed["id"] and not empty["attempts"]
    assert summary["context_count"] == 1 and summary["judge_version"] == 3
    assert [a["status"] for a in summary["attempts"]] == ["fail", "pass", "unknown", "pending"]
    assert summary["attempts"][0]["evaluation_id"] == original["id"]
    assert summary["attempts"][0]["artifact_id"] == "1"
    assert storage.get("experiment", run["id"]) == run


def test_history_accepts_real_imports_without_simulation_or_judge(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    run = storage.save("experiment", {"adapter": "real_import", "context": [], "judge": None})
    storage.save("episode", {"experiment_id": run["id"], "index": 1, "scene": {}, "artifact_id": "raw"})
    summary, = TestClient(app).get("/api/experiments").json()
    assert summary["judge_version"] is None
    assert summary["attempts"][0]["seed"] is None
