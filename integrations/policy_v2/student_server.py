"""robot-harness-v2 HTTP inference server for trained StudentPolicy checkpoints.

Serves any trained Agent-as-Teacher student checkpoint from `.data/policies/<id>`
with honest provenance (`paradigm: "fine-tuned"`, `fixed_weights: false`,
`policy_sha256`, `dataset_sha256`, `teacher_model`) and supports live checkpoint
switching via `.data/policies/active.json` or `POST /load`.

Run locally:
    cd backend && uv run python ../integrations/policy_v2/student_server.py --port 8792
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
import uvicorn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from studio.student_policy import StudentPolicy, goal_for_task, load_checkpoint  # noqa: E402

app = FastAPI(title="Robot Harness Student Policy Server (v2)", version="1.0.0")
SESSIONS: dict[str, dict[str, Any]] = {}
STATE: dict[str, Any] = {
    "policy_dir": None,
    "policy": None,
    "manifest": None,
    "active_file": ROOT / ".data" / "policies" / "active.json",
}


def _check_auth(authorization: str | None) -> None:
    expected = os.environ.get("BRIDGE_AUTH_TOKEN", "")
    if expected and authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _load_dir(folder: Path) -> None:
    policy, manifest = load_checkpoint(folder)
    STATE["policy_dir"] = folder
    STATE["policy"] = policy
    STATE["manifest"] = manifest


def _ensure_loaded() -> tuple[StudentPolicy, dict[str, Any]]:
    active_file: Path = STATE["active_file"]
    if active_file.is_file():
        try:
            ref = json.loads(active_file.read_text(encoding="utf-8"))
            target = Path(ref["checkpoint_dir"]).resolve()
            if target != STATE["policy_dir"] and (target / "manifest.json").is_file():
                _load_dir(target)
        except (OSError, ValueError, KeyError):
            pass
    if STATE["policy"] is None or STATE["manifest"] is None:
        raise HTTPException(status_code=503, detail="No trained student policy checkpoint is loaded yet")
    return STATE["policy"], STATE["manifest"]


@app.post("/load")
def load_endpoint(payload: dict[str, Any], authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    folder = Path(payload["checkpoint_dir"]).resolve()
    if not (folder / "manifest.json").is_file():
        raise HTTPException(status_code=404, detail="Checkpoint manifest not found")
    _load_dir(folder)
    return {"loaded": True, "policy_id": STATE["manifest"].get("policy_id"), "policy_sha256": STATE["manifest"].get("policy_sha256")}


@app.get("/capabilities")
def capabilities(authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    policy, manifest = _ensure_loaded()
    cfg = policy.config
    return {
        "protocol": "robot-harness-v2",
        "model": manifest.get("name") or f"student-{manifest.get('policy_id', 'v1')[:8]}",
        "paradigm": "fine-tuned",
        "fixed_weights": False,
        "gradient_updates": manifest.get("metrics", {}).get("gradient_updates", 0),
        "policy_sha256": manifest.get("policy_sha256"),
        "dataset_sha256": manifest.get("dataset_sha256"),
        "teacher_model": manifest.get("teacher_model", "claude-opus-5-5"),
        "action_space": "eef_abs",
        "action_chunk_size": cfg.chunk_size,
        "execute_steps": cfg.execute_steps,
        "modalities": ["proprio", "state"],
        "cameras": [],
        "supports_zero_demo": True,
        "supports_language": False,
        "supports_termination": False,
        "max_demos": 8,
        "max_context_frames": 64,
        "max_delta_m": 0.12,
    }


@app.post("/sessions")
def create_session(payload: dict[str, Any], authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    _ensure_loaded()
    sid = secrets.token_hex(12)
    task = payload.get("task") or {}
    scene_params = task.get("parameters") or {}
    goal = goal_for_task(scene_params, task)
    SESSIONS[sid] = {
        "prev_frame": None,
        "goal": goal,
        "closed_dur": 0.0,
        "attached_dur": 0.0,
        "prev_closed": None,
        "prev_attached": None,
    }
    return {"session_id": sid}


@app.post("/sessions/{session_id}/act")
def act(session_id: str, payload: dict[str, Any], authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    policy, _ = _ensure_loaded()
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Unknown session")

    obs = payload["observation"]
    proprio = obs["proprio"]
    state = obs.get("state") or {}
    frame = {
        "t": float(proprio.get("t", 0.0)),
        "ee": proprio["ee"],
        "euler_xyz": proprio.get("euler_xyz", [0.0, 0.0, 0.0]),
        "gripper": proprio.get("gripper", float(proprio.get("closed", False))),
        "closed": bool(proprio.get("closed", False)),
        "cube": state.get("cube") or proprio["ee"],
        "objects": state.get("objects") or {},
        "attached": bool(state.get("attached", False)),
    }
    obj_info = (frame["objects"] or {}).get(policy.object_id)
    cur_attached = bool(obj_info.get("attached", False)) if isinstance(obj_info, dict) else frame["attached"]
    prev = session["prev_frame"]
    if prev is not None:
        dt = max(0.0, frame["t"] - float(prev.get("t", 0.0)))
        session["closed_dur"] = session["closed_dur"] + dt if frame["closed"] == session["prev_closed"] else 0.0
        session["attached_dur"] = session["attached_dur"] + dt if cur_attached == session["prev_attached"] else 0.0
    session["prev_closed"] = frame["closed"]
    session["prev_attached"] = cur_attached
    chunk = policy.predict_chunk(
        frame, prev, session["goal"],
        closed_duration_s=session["closed_dur"],
        attached_duration_s=session["attached_dur"],
    )
    session["prev_frame"] = frame
    return {"actions": chunk, "done": False}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str, authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    SESSIONS.pop(session_id, None)
    return {"closed": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8792)
    parser.add_argument("--checkpoint", default=None, help="Optional initial checkpoint directory")
    parser.add_argument("--active-file", default=str(ROOT / ".data" / "policies" / "active.json"))
    args = parser.parse_args()
    STATE["active_file"] = Path(args.active_file)
    if args.checkpoint:
        _load_dir(Path(args.checkpoint).resolve())
    uvicorn.run(app, host=args.host, port=args.port)
