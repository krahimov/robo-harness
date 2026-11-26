"""Tests for general multi-embodiment worlds (humanoid, quadruped, freeform) and Claude Opus 5.5 Scene Author."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from studio import author_providers as providers
from studio import authoring_api, main, storage
from studio.articulated import ArticulatedFixture
from studio.claude_provider import CLAUDE_MODEL, author_scene_claude
from studio.general_world import (
    GeneralWorldProgram,
    JointKeyframe,
    WorldDynamicObject,
    WorldStructure,
    compile_general_world,
    franka_pen_bag_template,
    general_embodiment_available,
    general_world_template,
    humanoid_workshop_template,
    quadruped_course_template,
)
from studio.scene_editing import SceneEdit, edited_program, scene_objects


@pytest.fixture
def studio_client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    with TestClient(main.app) as client:
        yield client


def test_general_world_freeform_simulation_with_articulated_fixture():
    prog = general_world_template()
    spec, artifact, verification = compile_general_world(prog)
    assert spec["embodiment"] == "general-world-v1"
    assert artifact["scene"]["embodiment"] == "general-world-v1"
    assert len(artifact["frames"]) >= 20
    assert verification["status"] == "pass"
    assert any(g["name"] == "struct_lab_table" for g in artifact["frames"][0]["geoms"])
    assert any(g["name"] == "object_parcel_a_geom" for g in artifact["frames"][0]["geoms"])
    assert len(verification["fixtures"]) == 1
    assert verification["fixtures"][0]["name"] == "storage_chest"


@pytest.mark.skipif(not general_embodiment_available("unitree-g1-humanoid-v1"), reason="Unitree G1 Menagerie assets not installed")
def test_unitree_g1_humanoid_workshop_simulates_upright_with_motion():
    prog = humanoid_workshop_template()
    spec, artifact, verification = compile_general_world(prog)
    assert spec["embodiment"] == "unitree-g1-humanoid-v1"
    assert verification["status"] == "pass"
    outcomes = {o["id"]: o["status"] for o in verification["outcomes"]}
    assert outcomes["simulation_stable"] == "pass"
    assert outcomes["robot_posture"] == "pass"
    assert outcomes["motion_executed"] == "pass"
    # Verify robot links and workshop structures are present in compact viewport geoms
    geom_names = {g["name"] for g in artifact["frames"][0]["geoms"]}
    assert "struct_workbench_top" in geom_names
    assert "object_orange_crate_geom" in geom_names
    assert any(name.startswith("robot_") for name in geom_names)
    # Right hand moved smoothly across keyframes
    ee_start = artifact["frames"][0]["ee"]
    ee_mid = artifact["frames"][len(artifact["frames"]) // 2]["ee"]
    assert sum((a - b) ** 2 for a, b in zip(ee_start, ee_mid)) > 0.01


@pytest.mark.skipif(not general_embodiment_available("unitree-go2-quadruped-v1"), reason="Unitree Go2 Menagerie assets not installed")
def test_unitree_go2_quadruped_simulates_standing_in_free_floating_physics():
    prog = quadruped_course_template()
    spec, artifact, verification = compile_general_world(prog)
    assert spec["embodiment"] == "unitree-go2-quadruped-v1"
    assert verification["status"] == "pass"
    outcomes = {o["id"]: o["status"] for o in verification["outcomes"]}
    assert outcomes["simulation_stable"] == "pass"
    assert outcomes["robot_posture"] == "pass"
    assert outcomes["motion_executed"] == "pass"


@pytest.mark.skipif(not general_embodiment_available("franka-freeform-v1"), reason="Franka Panda Menagerie assets not installed")
def test_franka_freeform_pen_bag_has_no_prefilled_cube_or_tray():
    prog = franka_pen_bag_template()
    spec, artifact, verification = compile_general_world(prog)
    assert spec["embodiment"] == "franka-freeform-v1"
    assert verification["status"] == "pass"
    geom_names = {g["name"] for g in artifact["frames"][0]["geoms"]}
    assert "block" not in geom_names
    assert "tray_base" not in geom_names
    assert "object_pen_geom" in geom_names
    assert any(name.startswith("zipper_bag") for name in geom_names)
    ee_start = artifact["frames"][0]["ee"]
    ee_mid = artifact["frames"][len(artifact["frames"]) // 2]["ee"]
    assert sum((a - b) ** 2 for a, b in zip(ee_start, ee_mid)) > 0.01


def test_claude_provider_discovery_and_default_fallback(monkeypatch):
    monkeypatch.setattr(providers, "_cached_probe", None)
    monkeypatch.delenv("STUDIO_AUTHOR_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(providers, "codex_status", lambda: {"id": "codex", "name": "Codex", "configured": False, "message": "off"})
    monkeypatch.setattr(providers, "claude_status", lambda: {
        "id": "claude",
        "name": "Claude Code (Opus 5.5 · high)",
        "model": CLAUDE_MODEL,
        "effort": "high",
        "configured": True,
        "message": "Connected via Claude Code.",
    })
    status = providers.connection_status()
    assert status["provider"] == "claude"
    assert status["configured"] is True
    assert any(p["id"] == "claude" and p["configured"] for p in status["providers"])
    assert providers.provider_model_and_source("claude") == (CLAUDE_MODEL, "claude")


def test_author_scene_claude_builds_and_finishes_general_world():
    prog = GeneralWorldProgram(
        name="Claude custom hallway",
        description="A corridor with two pillars and a rolling sphere.",
        assumptions=["Simulated in MuJoCo."],
        embodiment="general-world-v1",
        structures=[
            WorldStructure(name="pillar_a", shape="cylinder", position=[0.8, -0.5, 0.6], size=[0.1, 0.1, 0.6]),
            WorldStructure(name="pillar_b", shape="cylinder", position=[0.8, 0.5, 0.6], size=[0.1, 0.1, 0.6]),
        ],
        dynamic_objects=[
            WorldDynamicObject(id="sphere_1", shape="sphere", position=[0.2, 0.0, 0.12], size=[0.1, 0.1, 0.1]),
        ],
        joint_keyframes=[JointKeyframe(seconds=1.5, targets={})],
    )

    class FakeClaudeSession:
        def __init__(self, folder, system_prompt, json_schema, *, model=CLAUDE_MODEL, effort="high"):
            self.model = model
            self.effort = effort
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def run(self, prompt, event=None):
            self.calls += 1
            if self.calls == 1:
                return (
                    {"action": "build", "program_json": prog.model_dump_json(), "summary": "Built hallway."},
                    {"usage": {"input_tokens": 120, "output_tokens": 80}},
                )
            return (
                {"action": "finish", "program_json": "", "summary": "Hallway verified in MuJoCo."},
                {"usage": {"input_tokens": 140, "output_tokens": 40}},
            )

    messages = []
    result = author_scene_claude(
        {"name": "Hallway", "prompt": "Build a hallway with pillars and a sphere.", "image_ids": [], "embodiment": "general-world-v1"},
        None,
        messages.append,
        threading.Event(),
        session_factory=FakeClaudeSession,
        program_model=GeneralWorldProgram,
        compiler=lambda p, task=None, embodiment=None: compile_general_world(p, task, embodiment),
    )
    assert result["spec"]["embodiment"] == "general-world-v1"
    assert result["verification"]["status"] == "pass"
    assert result["usage"] == {"input_tokens": 260, "output_tokens": 120}
    assert "Hallway verified" in result["summary"]


def test_api_template_and_scene_editing_for_general_world(studio_client):
    res = studio_client.post("/api/scenes/template?embodiment=general-world-v1&builder=mujoco")
    assert res.status_code == 201
    scene = res.json()
    assert scene["embodiment"] == "general-world-v1"
    assert scene["status"] == "ready"
    assert scene["verification"]["status"] == "pass"

    objs = studio_client.get(f"/api/scenes/{scene['id']}/objects")
    assert objs.status_code == 200
    ids = {o["id"] for o in objs.json()["objects"]}
    assert "struct:lab_table" in ids
    assert "dyn:parcel_a" in ids
    assert "fixture:storage_chest" in ids

    edited, summary = edited_program(scene, SceneEdit(object_id="struct:lab_table", position=[0.1, 0.3, 0.38]))
    assert isinstance(edited, GeneralWorldProgram)
    assert "Moved lab table" in summary

    # Verify /api/author/status includes claude provider
    st = studio_client.get("/api/author/status")
    assert st.status_code == 200
    assert any(p["id"] == "claude" for p in st.json()["providers"])

    # Verify creating a Claude Opus 5.5 draft for Unitree G1 humanoid
    draft = studio_client.post("/api/scenes", json={
        "name": "G1 kitchen",
        "prompt": "Build a Unitree G1 humanoid standing in a kitchen next to a counter.",
        "provider": "claude",
        "builder": "mujoco",
        "embodiment": "unitree-g1-humanoid-v1",
    })
    assert draft.status_code == 201
    body = draft.json()
    assert body["provider"] == "claude"
    assert body["model"] == CLAUDE_MODEL
    assert body["source"] == "claude"
    assert body["embodiment"] == "unitree-g1-humanoid-v1"
