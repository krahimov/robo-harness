"""Reference robot-harness-v2 policy / ICL bridge server.

Drop-in template for connecting external policy-driven VLAs (LeRobot ACT /
Diffusion / SmolVLA, OpenPI / pi0, GR00T) or fixed-weight in-context learning
(ICL) models to Robot Harness Studio via `STUDIO_POLICY_V2_ENDPOINT`.

Run locally with the backend venv:
    cd backend && uv run python ../integrations/policy_v2/bridge_example.py --port 8792

Then start the studio with:
    STUDIO_POLICY_V2_ENDPOINT=http://127.0.0.1:8792 python3 scripts/dev.py
"""
from __future__ import annotations

import argparse
import os
import secrets
from typing import Any

from fastapi import FastAPI, Header, HTTPException
import uvicorn

app = FastAPI(title="robot-harness-v2 Reference Bridge", version="1.0.0")
SESSIONS: dict[str, dict[str, Any]] = {}


def _check_auth(authorization: str | None) -> None:
    expected = os.environ.get("BRIDGE_AUTH_TOKEN", "")
    if expected and authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/capabilities")
def capabilities(authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    return {
        "protocol": "robot-harness-v2",
        "model": os.environ.get("BRIDGE_MODEL_NAME", "reference-chunked-echo"),
        # Declare honest provenance: "zero-shot" | "in-context" | "fine-tuned" | "hybrid"
        "paradigm": os.environ.get("BRIDGE_PARADIGM", "in-context"),
        "fixed_weights": os.environ.get("BRIDGE_PARADIGM", "in-context") != "fine-tuned",
        "action_space": "eef_abs",
        "action_chunk_size": 4,
        "execute_steps": 4,
        "modalities": ["proprio", "state"],
        "cameras": [],
        "supports_zero_demo": True,
        "supports_language": True,
        "supports_termination": True,
        "max_demos": 8,
        "max_context_frames": 128,
        "max_delta_m": 0.08,
    }


@app.post("/sessions")
def create_session(payload: dict[str, Any], authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    session_id = secrets.token_hex(12)
    # Replace this state store with your model's prompt/KV cache or policy state.
    SESSIONS[session_id] = {
        "step": 0,
        "instructions": payload.get("instructions", ""),
        "demonstrations": payload.get("demonstrations", []),
    }
    return {"session_id": session_id}


@app.post("/sessions/{session_id}/act")
def act(session_id: str, payload: dict[str, Any], authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Unknown session")

    obs = payload["observation"]
    ee = obs["proprio"]["ee"]
    closed = bool(obs["proprio"].get("closed", False))

    # Replace this placeholder with your VLA / LeRobot / OpenPI / ICL inference call.
    # Returning a 4-step chunk exercises receding-horizon chunk execution.
    chunk = [
        {"x": ee[0], "y": ee[1], "z": ee[2], "closed": closed}
        for _ in range(4)
    ]
    session["step"] += len(chunk)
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
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
