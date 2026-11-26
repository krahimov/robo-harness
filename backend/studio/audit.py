"""Pre-flight sensorimotor audit before running rollouts.

Surfaces camera framing (including exact center-cropped model-eye tensors),
embodiment/camera-mount alignment, and demonstration step-displacement
distributions before spending inference calls or GPU time.
"""
from __future__ import annotations

import base64
import io
from typing import Literal

from fastapi import APIRouter
from PIL import Image
from pydantic import Field

from studio import storage as db
from studio.adapters.context_compiler import ContextStrategy, analyze_trajectory, compile_context
from studio.adapters.simulation import make_simulator
from studio.schemas import Scene, StrictModel

router = APIRouter(prefix="/api/audit")


class PreflightRequest(StrictModel):
    scene: Scene = Field(default_factory=Scene)
    demo_ids: list[str] = Field(default_factory=list, max_length=8)
    adapter: Literal["replay", "http", "icrt", "astra", "policy_v2", "hybrid_v2"] = "replay"
    horizon_steps: int | None = Field(default=None, ge=1, le=1200)
    context_strategy: ContextStrategy = "uniform"
    include_cameras: bool = True


def _square_center_crop_b64(jpeg_b64: str, size: int = 224) -> str:
    raw = base64.b64decode(jpeg_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def run_preflight(spec: PreflightRequest) -> dict:
    sim = make_simulator(spec.scene)
    initial = sim.snapshot()
    warnings: list[dict[str, str]] = []
    demos = [db.get("demo", demo_id) for demo_id in spec.demo_ids]
    demo_entries = [{**d, "artifact": db.read_artifact(d["artifact_id"])} for d in demos]

    scene_camera_version = initial.get("wrist_camera_version", "legacy-unversioned")
    scene_embodiment = initial.get("embodiment", spec.scene.embodiment)

    if scene_embodiment == "cartesian-gripper-v1":
        warnings.append({
            "severity": "info",
            "code": "idealized_grasp",
            "message": "Cartesian gripper uses an idealized proximity grasp, not finger-contact physics.",
        })

    if spec.adapter == "replay" and not demos:
        warnings.append({
            "severity": "error",
            "code": "replay_requires_demo",
            "message": "Nearest-demonstration replay requires at least one demonstration; it does not perform ICL.",
        })

    if spec.adapter == "icrt" and spec.horizon_steps is not None:
        from studio.adapters.icrt import context_budget
        try:
            budget = context_budget(spec.horizon_steps, len(demos))
        except ValueError as exc:
            warnings.append({"severity": "error", "code": "icrt_budget", "message": str(exc)})
            budget = 0
    else:
        budget = 128

    demo_reports = []
    for entry in demo_entries:
        stats = analyze_trajectory(entry["artifact"])
        demo_reports.append({"id": entry["id"], "name": entry["name"], **stats})
        if stats["embodiment"] != scene_embodiment:
            warnings.append({
                "severity": "error",
                "code": "embodiment_mismatch",
                "message": f"Demo '{entry['name']}' uses {stats['embodiment']}, but scene uses {scene_embodiment}.",
            })
        if scene_embodiment == "franka-panda-v1" and stats["wrist_camera_version"] != scene_camera_version:
            warnings.append({
                "severity": "warning",
                "code": "camera_version_mismatch",
                "message": f"Demo '{entry['name']}' wrist camera ({stats['wrist_camera_version']}) differs from current simulator ({scene_camera_version}). Re-record for matched optics.",
            })
        if spec.adapter in {"icrt", "policy_v2"} and stats["mean_step_cm"] < 1.0:
            warnings.append({
                "severity": "warning",
                "code": "small_step_distribution",
                "message": f"Demo '{entry['name']}' averages {stats['mean_step_cm']:.2f} cm/step. Real teleop policies (e.g. DROID/ICRT) often expect larger per-step deltas (~2–4 cm).",
            })
        if stats["grasp_transitions"] == 0 and stats["gripper_transitions"] > 0:
            warnings.append({
                "severity": "warning",
                "code": "no_recorded_grasp",
                "message": f"Demo '{entry['name']}' toggled the gripper without recording an attached grasp.",
            })

    _, compilation = compile_context(
        demo_entries,
        strategy=spec.context_strategy,
        max_frames_per_demo=max(1, budget // max(1, len(demo_entries))) if budget else 1,
        total_budget=budget or None,
    )

    cameras: dict[str, dict[str, str]] = {}
    if spec.include_cameras:
        for cam in ("overview", "wrist"):
            try:
                raw_b64 = sim.image(cam)
                cameras[cam] = {
                    "raw": raw_b64,
                    "model_eye_224": _square_center_crop_b64(raw_b64, 224),
                }
            except Exception as exc:
                warnings.append({
                    "severity": "warning",
                    "code": f"camera_render_{cam}",
                    "message": f"Could not render {cam} camera: {exc}",
                })

    has_error = any(w["severity"] == "error" for w in warnings)
    return {
        "ok": not has_error,
        "adapter": spec.adapter,
        "embodiment": scene_embodiment,
        "frequency": sim.frequency,
        "wrist_camera_version": scene_camera_version,
        "initial_ee": initial["ee"],
        "initial_cube": initial["cube"],
        "demos": demo_reports,
        "context_compilation": compilation,
        "cameras": cameras,
        "warnings": warnings,
    }


@router.post("/preflight")
def preflight_audit(spec: PreflightRequest):
    return run_preflight(spec)
