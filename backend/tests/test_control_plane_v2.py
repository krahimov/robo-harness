"""Tests for WorldBackend perturbations, robot-harness-v2, context compiler,
pre-flight sensorimotor audit, cross-adapter comparisons, and LeRobot dataset export.
"""
from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio import author_providers, storage
from studio.adapters import policy_v2
from studio.adapters.context_compiler import analyze_trajectory, compile_context, select_indices
from studio.adapters.simulation import default_waypoints, record
from studio.adapters.world import PerturbedWorld, WorldBackend, WorldPerturbation, make_world
from studio.schemas import Scene


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    monkeypatch.setattr(
        author_providers,
        "codex_status",
        lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"},
    )
    policy_v2.clear_status_cache()
    from studio.main import app
    with TestClient(app) as c:
        yield c
    policy_v2.clear_status_cache()


class _FakeV2Server:
    """In-process HTTP server implementing robot-harness-v2 for end-to-end tests."""

    def __init__(self, *, action_space="eef_abs", chunk_size=4, execute_steps=4, terminate_after=None, paradigm="in-context", cameras=None):
        self.action_space = action_space
        self.chunk_size = chunk_size
        self.execute_steps = execute_steps
        self.terminate_after = terminate_after
        self.paradigm = paradigm
        self.cameras = cameras or []
        self.sessions = {}
        self.act_calls = 0
        self.seen_tokens = []
        self.last_session_payload = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send(self, code, payload):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                outer.seen_tokens.append(self.headers.get("Authorization"))
                if self.path == "/capabilities":
                    self._send(200, {
                        "protocol": "robot-harness-v2",
                        "model": "fake-v2-chunked",
                        "paradigm": outer.paradigm,
                        "fixed_weights": outer.paradigm != "fine-tuned",
                        "action_space": outer.action_space,
                        "action_chunk_size": outer.chunk_size,
                        "execute_steps": outer.execute_steps,
                        "modalities": ["proprio", "state", *(["cameras"] if outer.cameras else [])],
                        "cameras": outer.cameras,
                        "supports_zero_demo": True,
                        "supports_language": True,
                        "supports_termination": outer.terminate_after is not None,
                        "max_demos": 4,
                        "max_context_frames": 32,
                    })
                else:
                    self._send(404, {"detail": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length)) if length else {}
                if self.path == "/sessions":
                    outer.last_session_payload = body
                    sid = f"sess{len(outer.sessions) + 1}"
                    outer.sessions[sid] = {"calls": 0}
                    self._send(200, {"session_id": sid})
                elif self.path.endswith("/act"):
                    sid = self.path.split("/")[2]
                    outer.act_calls += 1
                    outer.sessions[sid]["calls"] += 1
                    ee = body["observation"]["proprio"]["ee"]
                    if outer.action_space == "eef_delta":
                        chunk = [{"dx": 0.005, "dy": 0.0, "dz": 0.0, "closed": False} for _ in range(outer.chunk_size)]
                    else:
                        chunk = [{"x": ee[0], "y": ee[1], "z": ee[2], "closed": False} for _ in range(outer.chunk_size)]
                    done = outer.terminate_after is not None and outer.sessions[sid]["calls"] >= outer.terminate_after
                    self._send(200, {"actions": chunk, "done": done})
                else:
                    self._send(404, {"detail": "not found"})

            def do_DELETE(self):
                sid = self.path.split("/")[2]
                outer.sessions.pop(sid, None)
                self._send(200, {"closed": True})

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()


def test_world_backend_perturbation_latency_and_noise():
    base_scene = Scene(seed=7, friction=0.8)
    pert = WorldPerturbation(friction_scale=0.5, action_latency_steps=2, proprio_noise_std_m=0.004, cube_dx=0.02)
    world = make_world(base_scene, perturbation=pert)
    assert isinstance(world, WorldBackend)
    assert isinstance(world, PerturbedWorld)
    snap0 = world.snapshot()
    # Friction scaled and cube shifted reproducibly.
    assert world.scene.friction == pytest.approx(0.4)
    assert snap0["cube"][0] == pytest.approx(-0.20, abs=0.003)

    # First two steps should hold initial action due to 2-tick latency.
    target = {"x": -0.10, "y": -0.08, "z": 0.28, "closed": False}
    f1 = world.step(target)
    f2 = world.step(target)
    f3 = world.step(target)
    assert abs(f1["ee"][0] - snap0["ee"][0]) < 0.005
    assert abs(f2["ee"][0] - snap0["ee"][0]) < 0.005
    assert f3["ee"][0] > f2["ee"][0] + 0.02

    # Actor-facing observation adds bounded proprioception noise without mutating ground truth.
    noisy_obs = world.observe(f3)
    assert noisy_obs.get("proprio_noise_applied") is True
    assert noisy_obs["ee"] != f3["ee"]


def test_context_compiler_contact_aware_concentrates_on_transitions():
    scene = Scene()
    artifact = record(scene, default_waypoints(scene))
    stats = analyze_trajectory(artifact)
    assert stats["frames"] == len(artifact["frames"])
    assert stats["gripper_transitions"] >= 2
    assert stats["grasp_transitions"] >= 2
    assert stats["mean_step_cm"] > 0

    uniform = select_indices(artifact, 20, strategy="uniform")
    contact = select_indices(artifact, 20, strategy="contact_aware")
    assert len(uniform) == 20 and len(contact) == 20
    assert contact[0] == 0 and contact[-1] == len(artifact["actions"]) - 1
    # Contact-aware must anchor the detected transition indices.
    for ev in stats["transition_indices"]:
        if ev < len(artifact["actions"]):
            assert ev in contact

    compiled, report = compile_context([{"id": "d1", "name": "Demo 1", "artifact": artifact}], strategy="contact_aware", max_frames_per_demo=16)
    assert len(compiled) == 1 and len(compiled[0]["indices"]) == 16
    assert report["strategy"] == "contact_aware"
    assert report["total_selected_frames"] == 16


def test_policy_v2_chunking_termination_provenance_and_no_token_leak(client, monkeypatch):
    with _FakeV2Server(action_space="eef_delta", chunk_size=4, execute_steps=4, terminate_after=2, paradigm="in-context") as srv:
        monkeypatch.setenv("STUDIO_POLICY_V2_ENDPOINT", srv.url)
        monkeypatch.setenv("STUDIO_POLICY_V2_TOKEN", "super-secret-token-xyz")
        policy_v2.clear_status_cache()

        boot = client.get("/api/bootstrap").json()
        v2_adapter = next(a for a in boot["adapters"] if a["id"] == "policy_v2")
        assert v2_adapter["ready"] is True
        assert v2_adapter["details"]["paradigm"] == "in-context"
        assert "super-secret-token-xyz" not in json.dumps(boot)

        payload = {
            "name": "Policy V2 chunk test",
            "demo_ids": [boot["demos"][0]["id"]],
            "judge_id": boot["judges"][0]["id"],
            "episodes": 1,
            "horizon_steps": 40,
            "adapter": "policy_v2",
            "context_strategy": "contact_aware",
            "scene": Scene().model_dump(),
        }
        res = client.post("/api/experiments", json=payload)
        assert res.status_code == 202, res.text
        exp_id = res.json()["id"]

        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            run = client.get(f"/api/experiments/{exp_id}").json()
            if run["status"] not in ("queued", "running"):
                break
            time.sleep(0.02)
        assert run["status"] == "completed", run
        ep = run["results"][0]
        artifact = client.get(f"/api/artifacts/{ep['artifact_id']}").json()

        # Model returned 4-step chunks and set done=True on call 2 -> 5 steps executed before termination check!
        # Wait: call 1 returns 4 actions (done=False, 4 steps), call 2 returns 4 actions with done=True -> stops on step 5.
        assert len(artifact["actions"]) == 5
        assert artifact["model"]["inference_calls"] == 2
        assert artifact["model"]["terminated_by_model"] is True
        assert artifact["model"]["paradigm"] == "in-context"
        assert artifact["model"]["context_compilation"]["strategy"] == "contact_aware"
        assert "super-secret-token-xyz" not in json.dumps(artifact)
        assert "super-secret-token-xyz" not in json.dumps(run)
        assert srv.last_session_payload["context_strategy"] == "contact_aware"
        assert "Bearer super-secret-token-xyz" in srv.seen_tokens


def test_preflight_audit_returns_camera_crops_stats_and_warnings(client):
    boot = client.get("/api/bootstrap").json()
    demo_id = boot["demos"][0]["id"]
    resp = client.post("/api/audit/preflight", json={
        "scene": Scene().model_dump(),
        "demo_ids": [demo_id],
        "adapter": "policy_v2",
        "context_strategy": "contact_aware",
        "include_cameras": True,
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["ok"] is True
    assert data["embodiment"] == "cartesian-gripper-v1"
    assert len(data["demos"]) == 1
    assert data["demos"][0]["mean_step_cm"] > 0
    assert data["context_compilation"]["strategy"] == "contact_aware"
    assert "overview" in data["cameras"] and "model_eye_224" in data["cameras"]["overview"]
    assert "wrist" in data["cameras"] and "model_eye_224" in data["cameras"]["wrist"]
    assert any(w["code"] == "idealized_grasp" for w in data["warnings"])


def test_general_stress_suite_and_dataset_export(client):
    boot = client.get("/api/bootstrap").json()
    demo_id = boot["demos"][0]["id"]
    judge_id = boot["judges"][0]["id"]

    # Run general-v1 declarative stress suite (6 cases) with replay baseline.
    res = client.post("/api/experiments", json={
        "name": "General stress check",
        "demo_ids": [demo_id],
        "judge_id": judge_id,
        "adapter": "replay",
        "stress_suite": "general-v1",
        "scene": Scene(seed=500).model_dump(),
    })
    assert res.status_code == 202, res.text
    exp_id = res.json()["id"]
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        run = client.get(f"/api/experiments/{exp_id}").json()
        if run["status"] not in ("queued", "running"):
            break
        time.sleep(0.02)
    assert run["status"] == "completed", run
    assert len(run["results"]) == 6
    assert [ep["stress_case"]["id"] for ep in run["results"]] == [
        "baseline", "friction_low", "friction_high", "pose_shift", "action_latency_2", "proprio_noise"
    ]

    # Export passing episodes + demo as a LeRobot-compatible ZIP dataset.
    export_resp = client.post("/api/datasets/export", json={
        "name": "block-to-tray-pack",
        "demo_ids": [demo_id],
        "experiment_id": exp_id,
        "only_passing": True,
        "include_images": False,
    })
    assert export_resp.status_code == 200, export_resp.text
    assert export_resp.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(export_resp.content)) as zf:
        names = set(zf.namelist())
        assert "meta/info.json" in names
        assert "meta/episodes.jsonl" in names
        assert "meta/tasks.jsonl" in names
        info = json.loads(zf.read("meta/info.json"))
        assert info["format"] == "robot-harness-lerobot-v1"
        assert info["total_episodes"] >= 1
        assert info["total_frames"] > 0
        ep0_lines = zf.read("data/episode_000000.jsonl").decode().strip().splitlines()
        first_row = json.loads(ep0_lines[0])
        assert len(first_row["observation.state"]) == 7
        assert len(first_row["action"]) == 7


def test_cross_adapter_and_context_strategy_comparison(client, monkeypatch):
    with _FakeV2Server(action_space="eef_abs", chunk_size=2, execute_steps=2, paradigm="in-context") as srv:
        monkeypatch.setenv("STUDIO_POLICY_V2_ENDPOINT", srv.url)
        policy_v2.clear_status_cache()

        boot = client.get("/api/bootstrap").json()
        demo_id = boot["demos"][0]["id"]
        judge_id = boot["judges"][0]["id"]
        spec = {
            "name": "Cross-adapter & strategy comparison",
            "adapter": "policy_v2",
            "judge_id": judge_id,
            "scene": {"seed": 2000, "variation": 0.02},
            "episodes": 2,
            "horizon_steps": 16,
            "conditions": [
                {"name": "Replay baseline", "demo_ids": [demo_id], "adapter": "replay"},
                {"name": "Policy v2 uniform", "demo_ids": [demo_id], "adapter": "policy_v2", "context_strategy": "uniform"},
                {"name": "Policy v2 contact-aware", "demo_ids": [demo_id], "adapter": "policy_v2", "context_strategy": "contact_aware"},
            ],
        }
        resp = client.post("/api/comparisons", json=spec)
        assert resp.status_code == 202, resp.text
        comp_id = resp.json()["id"]
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            comp = client.get(f"/api/comparisons/{comp_id}").json()
            if comp["status"] != "running":
                break
            time.sleep(0.02)
        assert comp["status"] == "completed", comp
        assert [c["adapter"] for c in comp["conditions"]] == ["replay", "policy_v2", "policy_v2"]
        assert [c["context_strategy"] for c in comp["conditions"]] == ["uniform", "uniform", "contact_aware"]
