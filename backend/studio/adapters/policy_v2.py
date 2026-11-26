"""Universal robot-harness-v2 adapter with capability negotiation and action chunking.

Supports policy-driven VLAs (LeRobot, OpenPI, GR00T, ACT, Diffusion Policy) and
in-context learning (ICL) models through one explicit, server-configured HTTP
contract. Preserves provenance (paradigm, fixed_weights, chunking, context
compilation) and enforces safety bounds at the simulator boundary.
"""
from __future__ import annotations

from collections import deque
import math
import os
import time
from typing import Any

import httpx
import numpy as np

from studio.adapters.context_compiler import ContextStrategy, compile_context
from studio.schemas import Waypoint

PROTOCOL_VERSION = "robot-harness-v2"
ADAPTER_VERSION = "policy-v2-studio-v1"
VALID_PARADIGMS = {"zero-shot", "in-context", "fine-tuned", "hybrid", "agent-program"}
VALID_ACTION_SPACES = {"eef_abs", "eef_delta"}
_BOUNDS = np.array([[-0.5, 0.5], [-0.35, 0.35], [0.025, 0.45]], dtype=float)
_status_cache: tuple[float, str, dict[str, Any]] | None = None


def endpoint() -> str:
    return os.environ.get("STUDIO_POLICY_V2_ENDPOINT", "").rstrip("/")


def _headers() -> dict[str, str]:
    token = os.environ.get("STUDIO_POLICY_V2_TOKEN", "")
    return {"Authorization": f"Bearer {token}"} if token else {}


def clear_status_cache() -> None:
    global _status_cache
    _status_cache = None


def status() -> dict[str, Any]:
    global _status_cache
    url = endpoint()
    if not url:
        return {
            "id": "policy_v2",
            "name": "Universal Policy / ICL (v2)",
            "type": "model",
            "ready": False,
            "supports_zero_demo": True,
            "supports_comparisons": True,
            "setup": "Set STUDIO_POLICY_V2_ENDPOINT (optional STUDIO_POLICY_V2_TOKEN) to connect a robot-harness-v2 policy or ICL server.",
            "description": "Capability-negotiating robot-harness-v2 bridge supporting multi-camera RGB, proprioception, action chunking, contact-aware context, and model termination.",
            "details": None,
        }
    if _status_cache and _status_cache[0] > time.monotonic() and _status_cache[1] == url:
        return dict(_status_cache[2])

    ready = False
    details = None
    supports_zero_demo = True
    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.get(url + "/capabilities", headers=_headers())
            data = resp.json()
            if resp.status_code == 200 and isinstance(data, dict) and data.get("protocol") == PROTOCOL_VERSION:
                ready = True
                supports_zero_demo = bool(data.get("supports_zero_demo", True))
                details = {
                    key: data.get(key)
                    for key in [
                        "protocol", "model", "paradigm", "fixed_weights", "action_space",
                        "action_chunk_size", "execute_steps", "modalities", "cameras",
                        "supports_zero_demo", "supports_language", "supports_termination",
                        "max_demos", "max_context_frames", "frequency",
                    ]
                    if key in data
                }
    except (httpx.HTTPError, ValueError):
        pass

    result = {
        "id": "policy_v2",
        "name": f"Policy / ICL v2 · {details['model']}" if ready and details and details.get("model") else "Universal Policy / ICL (v2)",
        "type": "model",
        "ready": ready,
        "supports_zero_demo": supports_zero_demo,
        "supports_comparisons": True,
        "setup": "Start a robot-harness-v2 bridge at STUDIO_POLICY_V2_ENDPOINT and expose GET /capabilities.",
        "description": "Capability-negotiating robot-harness-v2 bridge supporting multi-camera RGB, proprioception, action chunking, contact-aware context, and model termination.",
        "details": details,
    }
    _status_cache = (time.monotonic() + 5.0, url, result)
    return dict(result)


def _proprio_from_frame(frame: dict[str, Any]) -> dict[str, Any]:
    return {
        "t": float(frame.get("t", 0.0)),
        "ee": [float(v) for v in frame["ee"]],
        "euler_xyz": [float(v) for v in frame.get("euler_xyz", [0.0, 0.0, 0.0])],
        "gripper": float(frame.get("gripper", float(frame.get("closed", False)))),
        "closed": bool(frame.get("closed", False)),
        "embodiment": frame.get("embodiment", "cartesian-gripper-v1"),
    }


def _render_frame_cameras(simulator: Any, camera_names: list[str], frame: dict[str, Any] | None = None, xml: str | None = None) -> dict[str, str]:
    """Render requested camera names as base64 JPEGs."""
    if not camera_names:
        return {}
    images: dict[str, str] = {}
    if frame is None and xml is None:
        for cam in camera_names:
            images[cam] = simulator.image(cam)
        return images
    # Render a historical frame from an artifact using MuJoCo offscreen renderer.
    import base64
    import io
    import mujoco
    from PIL import Image

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:] = frame["qpos"]
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        for cam in camera_names:
            renderer.update_scene(data, camera=cam)
            buf = io.BytesIO()
            Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=82)
            images[cam] = base64.b64encode(buf.getvalue()).decode()
    return images


class PolicyV2Model:
    """Capability-negotiating robot-harness-v2 inference actor."""

    supports_zero_demo = True

    def __init__(
        self,
        demonstrations: list[dict[str, Any]],
        observation: dict[str, Any],
        task: dict[str, Any],
        instructions: str,
        simulator: Any,
        context_strategy: ContextStrategy = "uniform",
        **kwargs,
    ):
        url = endpoint()
        if not url:
            raise ValueError("Set STUDIO_POLICY_V2_ENDPOINT to use the robot-harness-v2 adapter")
        self.simulator = simulator
        self.embodiment = observation.get("embodiment", "cartesian-gripper-v1")
        self.is_cartesian = self.embodiment != "franka-panda-v1"
        self.client = httpx.Client(base_url=url, headers=_headers(), timeout=60.0)
        self.session_id: str | None = None
        self.done = False
        self._chunk_queue: deque[dict[str, Any]] = deque()
        self.predictions: list[dict[str, Any]] = []

        try:
            cap_resp = self.client.get("/capabilities")
            cap_resp.raise_for_status()
            caps = cap_resp.json()
            if not isinstance(caps, dict) or caps.get("protocol") != PROTOCOL_VERSION:
                raise ValueError(f"Endpoint must advertise protocol {PROTOCOL_VERSION}")

            self.capabilities = caps
            self.paradigm = str(caps.get("paradigm", "in-context"))
            if self.paradigm not in VALID_PARADIGMS:
                raise ValueError(f"Unsupported model paradigm: {self.paradigm}")
            self.action_space = str(caps.get("action_space", "eef_abs"))
            if self.action_space not in VALID_ACTION_SPACES:
                raise ValueError(f"Unsupported action_space: {self.action_space}")

            self.chunk_size = max(1, min(64, int(caps.get("action_chunk_size", 1))))
            self.execute_steps = max(1, min(self.chunk_size, int(caps.get("execute_steps", self.chunk_size))))
            self.max_demos = max(0, min(16, int(caps.get("max_demos", 8))))
            self.max_context_frames = max(1, min(512, int(caps.get("max_context_frames", 128))))
            self.max_delta_m = float(caps.get("max_delta_m", 0.08))
            self.cameras = [str(c) for c in caps.get("cameras", []) if str(c) in {"overview", "wrist", "overhead"}]
            self.wants_state = "state" in set(caps.get("modalities", ["proprio", "state"]))
            self.supports_termination = bool(caps.get("supports_termination", False))

            if not caps.get("supports_zero_demo", True) and not demonstrations:
                raise ValueError("Connected policy_v2 endpoint requires at least one demonstration")
            if len(demonstrations) > self.max_demos:
                raise ValueError(f"Connected policy_v2 endpoint accepts at most {self.max_demos} demonstrations")

            compiled, compilation_report = compile_context(
                demonstrations,
                strategy=context_strategy,
                max_frames_per_demo=self.max_context_frames,
                total_budget=self.max_context_frames,
            )

            demo_payloads = []
            for item in compiled:
                demo = item["demo"]
                artifact = demo["artifact"]
                indices = item["indices"]
                frames_out = []
                actions_out = []
                for idx in indices:
                    frame = artifact["frames"][idx]
                    obs_entry: dict[str, Any] = {"proprio": _proprio_from_frame(frame)}
                    if self.wants_state:
                        obs_entry["state"] = {
                            "cube": frame.get("cube"),
                            "objects": frame.get("objects"),
                            "attached": frame.get("attached"),
                        }
                    if self.cameras:
                        obs_entry["cameras"] = _render_frame_cameras(simulator, self.cameras, frame=frame, xml=artifact["xml"])
                    frames_out.append(obs_entry)
                    actions_out.append(artifact["actions"][min(idx, len(artifact["actions"]) - 1)])
                demo_payloads.append({
                    "id": demo["id"],
                    "name": demo.get("name", ""),
                    "frequency": artifact["frequency"],
                    "indices": indices,
                    "observations": frames_out,
                    "actions": actions_out,
                })

            init_obs = self._build_observation(observation)
            session_req = {
                "protocol": PROTOCOL_VERSION,
                "task": task,
                "instructions": instructions if caps.get("supports_language", True) else "",
                "embodiment": self.embodiment,
                "frequency": simulator.frequency,
                "context_strategy": context_strategy,
                "demonstrations": demo_payloads,
                "observation": init_obs,
            }
            resp = self.client.post("/sessions", json=session_req)
            resp.raise_for_status()
            payload = resp.json()
            sid = payload.get("session_id")
            if not isinstance(sid, str) or not sid.isalnum() or len(sid) > 128:
                raise ValueError("Invalid policy_v2 session_id")
            self.session_id = sid

            limitations = []
            if self.is_cartesian:
                limitations.append("Cartesian fixture uses an idealized grasp and projects away 3D orientation.")
            if not self.cameras:
                limitations.append("Model requested no camera images; running on proprioception/state only.")

            self.metadata: dict[str, Any] = {
                "adapter": "policy_v2",
                "adapter_version": ADAPTER_VERSION,
                "protocol": PROTOCOL_VERSION,
                "model": caps.get("model", "external-v2"),
                "paradigm": self.paradigm,
                "fixed_weights": bool(caps.get("fixed_weights", self.paradigm != "fine-tuned")),
                "gradient_updates": 0,
                "action_space": self.action_space,
                "action_chunk_size": self.chunk_size,
                "execute_steps": self.execute_steps,
                "cameras": self.cameras,
                "supports_language": bool(caps.get("supports_language", True)),
                "supports_termination": self.supports_termination,
                "context_compilation": compilation_report,
                "clipped_predictions": 0,
                "inference_calls": 0,
                "terminated_by_model": False,
                "limitations": limitations,
            }
        except Exception:
            self.close()
            raise

    def _build_observation(self, frame: dict[str, Any]) -> dict[str, Any]:
        # If wrapped in PerturbedWorld, request actor-facing observation (e.g. proprio noise).
        obs_frame = self.simulator.observe(frame) if hasattr(self.simulator, "observe") else frame
        obs: dict[str, Any] = {"proprio": _proprio_from_frame(obs_frame)}
        if self.wants_state:
            obs["state"] = {
                "cube": obs_frame.get("cube"),
                "objects": obs_frame.get("objects"),
                "attached": obs_frame.get("attached"),
            }
        if self.cameras:
            obs["cameras"] = _render_frame_cameras(self.simulator, self.cameras)
        return obs

    def _convert_action(self, raw: dict[str, Any], observation: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, dict):
            raise ValueError("policy_v2 action must be an object")
        current_ee = np.asarray(observation["ee"], dtype=float)
        if self.action_space == "eef_delta":
            dx = float(raw.get("dx", raw.get("x", 0.0)))
            dy = float(raw.get("dy", raw.get("y", 0.0)))
            dz = float(raw.get("dz", raw.get("z", 0.0)))
            delta = np.array([dx, dy, dz], dtype=float)
            if not np.isfinite(delta).all():
                raise ValueError("Non-finite eef_delta action")
            target = current_ee + delta
        else:
            target = np.array([float(raw["x"]), float(raw["y"]), float(raw["z"])], dtype=float)
            if not np.isfinite(target).all():
                raise ValueError("Non-finite eef_abs action")

        bounded = np.clip(
            np.clip(target, _BOUNDS[:, 0], _BOUNDS[:, 1]),
            current_ee - self.max_delta_m,
            current_ee + self.max_delta_m,
        )
        clipped = not np.allclose(target, bounded)
        self.metadata["clipped_predictions"] += int(clipped)

        grip = raw.get("gripper")
        if grip is not None:
            grip_val = float(grip)
            if not math.isfinite(grip_val):
                raise ValueError("Non-finite gripper target")
            grip_val = float(np.clip(grip_val, 0.0, 1.0))
            closed = grip_val > 0.5
        else:
            closed = bool(raw.get("closed", False))
            grip_val = float(closed)

        candidate: dict[str, Any] = {
            "x": round(float(bounded[0]), 7),
            "y": round(float(bounded[1]), 7),
            "z": round(float(bounded[2]), 7),
            "closed": closed,
        }
        euler = raw.get("euler_xyz")
        if not self.is_cartesian:
            if euler is not None:
                vec = [float(v) for v in euler]
                if len(vec) != 3 or not all(math.isfinite(v) for v in vec):
                    raise ValueError("Invalid euler_xyz orientation")
                if self.action_space == "eef_delta":
                    base_euler = observation.get("euler_xyz", [math.pi, 0.0, 0.0])
                    vec = [float(np.clip(b + d, -2 * math.pi, 2 * math.pi)) for b, d in zip(base_euler, vec)]
                candidate["euler_xyz"] = vec
            candidate["gripper"] = grip_val

        validated = Waypoint(**candidate).model_dump(exclude={"seconds"}, exclude_none=True)
        self.predictions.append({
            "t": observation.get("t", 0.0),
            "raw_action": raw,
            "executed_action": validated,
            "position_clipped": clipped,
            "rotation_discarded": bool(self.is_cartesian and euler is not None),
        })
        return validated

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        if not self._chunk_queue:
            obs = self._build_observation(observation)
            resp = self.client.post(f"/sessions/{self.session_id}/act", json={"observation": obs})
            resp.raise_for_status()
            payload = resp.json()
            self.metadata["inference_calls"] += 1

            if self.supports_termination and payload.get("done") is True:
                self.done = True
                self.metadata["terminated_by_model"] = True

            if "actions" in payload and isinstance(payload["actions"], list) and payload["actions"]:
                chunk = payload["actions"][: self.execute_steps]
            elif "action" in payload and isinstance(payload["action"], dict):
                chunk = [payload["action"]]
            else:
                raise ValueError("policy_v2 /act response must include 'action' or non-empty 'actions'")
            for item in chunk:
                self._chunk_queue.append(item)

        next_raw = self._chunk_queue.popleft()
        return self._convert_action(next_raw, observation)

    def close(self) -> None:
        try:
            if self.session_id:
                self.client.delete(f"/sessions/{self.session_id}")
        except httpx.HTTPError:
            pass
        finally:
            self.client.close()
