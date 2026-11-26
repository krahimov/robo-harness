"""LeRobot-compatible dataset export for policy training and offline benchmarking.

Packages verified demonstrations or passing experiment episodes into a portable
ZIP archive with `meta/info.json`, `meta/episodes.jsonl`, `meta/tasks.jsonl`,
per-episode JSONL state/action traces, and optional multi-view MuJoCo camera
frames. Preserves provenance so synthetic datasets stay cleanly separated from
fixed-weight ICL evaluations.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import Field

from studio import storage as db
from studio.schemas import StrictModel

router = APIRouter(prefix="/api/datasets")


class DatasetExportRequest(StrictModel):
    name: str = Field(default="robo-harness-dataset", min_length=1, max_length=100)
    demo_ids: list[str] = Field(default_factory=list, max_length=64)
    experiment_id: str | None = None
    only_passing: bool = True
    include_images: bool = False
    cameras: list[str] = Field(default_factory=lambda: ["overview", "wrist"], max_length=3)
    image_stride: int = Field(default=1, ge=1, le=20)


def _state_vector(frame: dict[str, Any]) -> list[float]:
    ee = [float(v) for v in frame.get("ee", [0.0, 0.0, 0.0])]
    euler = [float(v) for v in frame.get("euler_xyz", [0.0, 0.0, 0.0])]
    grip = float(frame.get("gripper", float(frame.get("closed", False))))
    return [*ee, *euler, grip]


def _action_vector(action: dict[str, Any], frame: dict[str, Any]) -> list[float]:
    xyz = [float(action.get(k, frame["ee"][i])) for i, k in enumerate(("x", "y", "z"))]
    euler = [float(v) for v in action.get("euler_xyz", frame.get("euler_xyz", [0.0, 0.0, 0.0]))]
    grip = float(action.get("gripper", float(action.get("closed", False))))
    return [*xyz, *euler, grip]


def _render_episode_frames(artifact: dict[str, Any], cameras: list[str], stride: int) -> dict[tuple[str, int], bytes]:
    import mujoco
    from PIL import Image

    valid_cameras = [c for c in cameras if c in {"overview", "wrist", "overhead"}]
    if not valid_cameras:
        return {}
    model = mujoco.MjModel.from_xml_string(artifact["xml"])
    data = mujoco.MjData(model)
    output: dict[tuple[str, int], bytes] = {}
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        for idx in range(0, len(artifact.get("actions", [])), stride):
            frame = artifact["frames"][idx]
            data.qpos[:] = frame["qpos"]
            mujoco.mj_forward(model, data)
            for cam in valid_cameras:
                try:
                    renderer.update_scene(data, camera=cam)
                except KeyError:
                    continue
                buf = io.BytesIO()
                Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=82)
                output[(cam, idx)] = buf.getvalue()
    return output


def build_dataset_zip(
    name: str,
    records: list[dict[str, Any]],
    *,
    include_images: bool = False,
    cameras: list[str] = ("overview", "wrist"),
    image_stride: int = 1,
) -> bytes:
    """Serialize a list of `{id, source, artifact, task_description}` into a LeRobot-style ZIP."""
    if not records:
        raise ValueError("Select at least one demonstration or passing episode to export")

    embodiments = {r["artifact"]["frames"][0].get("embodiment", "cartesian-gripper-v1") for r in records}
    if len(embodiments) > 1:
        raise ValueError("All exported episodes in a dataset bundle must share the same embodiment")
    embodiment = next(iter(embodiments))
    fps = int(round(float(records[0]["artifact"].get("frequency", 20))))

    tasks_map: dict[str, int] = {}
    episodes_meta: list[dict[str, Any]] = []
    total_frames = 0
    buf = io.BytesIO()

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for ep_idx, rec in enumerate(records):
            artifact = rec["artifact"]
            frames = artifact.get("frames") or []
            actions = artifact.get("actions") or []
            if not actions or len(frames) < len(actions):
                continue
            task_desc = (rec.get("task_description") or (artifact.get("task") or {}).get("description") or "Manipulation task").strip()
            task_idx = tasks_map.setdefault(task_desc, len(tasks_map))

            rows = []
            for frame_idx, action in enumerate(actions):
                frame = frames[frame_idx]
                rows.append({
                    "episode_index": ep_idx,
                    "frame_index": frame_idx,
                    "timestamp": round(float(frame.get("t", frame_idx / max(fps, 1))), 5),
                    "task_index": task_idx,
                    "observation.state": _state_vector(frame),
                    "action": _action_vector(action, frame),
                    "next.done": frame_idx == len(actions) - 1,
                })
            jsonl_bytes = ("\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n").encode("utf-8")
            archive.writestr(f"data/episode_{ep_idx:06d}.jsonl", jsonl_bytes)
            total_frames += len(rows)

            if include_images:
                rendered = _render_episode_frames(artifact, list(cameras), image_stride)
                for (cam, f_idx), jpg_bytes in rendered.items():
                    archive.writestr(f"frames/episode_{ep_idx:06d}/{cam}/frame_{f_idx:06d}.jpg", jpg_bytes)

            episodes_meta.append({
                "episode_index": ep_idx,
                "source_id": rec["id"],
                "source_kind": rec.get("source", "demo"),
                "seed": (artifact.get("scene") or {}).get("seed"),
                "length": len(rows),
                "tasks": [task_desc],
                "sha256": hashlib.sha256(jsonl_bytes).hexdigest(),
            })

        if not episodes_meta:
            raise ValueError("No non-empty episodes were available to export")

        tasks_jsonl = "\n".join(
            json.dumps({"task_index": idx, "task": desc}) for desc, idx in tasks_map.items()
        ) + "\n"
        episodes_jsonl = "\n".join(json.dumps(ep) for ep in episodes_meta) + "\n"
        info = {
            "format": "robot-harness-lerobot-v1",
            "name": name,
            "robot_type": embodiment,
            "fps": fps,
            "total_episodes": len(episodes_meta),
            "total_frames": total_frames,
            "total_tasks": len(tasks_map),
            "include_images": include_images,
            "cameras": list(cameras) if include_images else [],
            "image_stride": image_stride if include_images else None,
            "features": {
                "observation.state": {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]},
                "action": {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]},
                "timestamp": {"dtype": "float32", "shape": [1]},
                "next.done": {"dtype": "bool", "shape": [1]},
            },
            "provenance": {
                "generated_by": "Robot Harness Studio",
                "synthetic_simulation": True,
                "note": "Exported for external policy training/evaluation. Keep trained checkpoints explicitly distinct from fixed-weight ICL runs.",
            },
        }
        archive.writestr("meta/info.json", json.dumps(info, indent=2).encode("utf-8"))
        archive.writestr("meta/tasks.jsonl", tasks_jsonl.encode("utf-8"))
        archive.writestr("meta/episodes.jsonl", episodes_jsonl.encode("utf-8"))

    return buf.getvalue()


@router.post("/export")
def export_dataset(spec: DatasetExportRequest):
    records: list[dict[str, Any]] = []
    for demo_id in spec.demo_ids:
        demo = db.get("demo", demo_id)
        artifact = db.read_artifact(demo["artifact_id"])
        records.append({
            "id": demo["id"],
            "source": demo.get("source", "demo"),
            "artifact": artifact,
            "task_description": (demo.get("task") or {}).get("description"),
        })

    if spec.experiment_id:
        exp = db.get("experiment", spec.experiment_id)
        evals = {e["id"]: e for e in db.all_records("evaluation")}
        episodes = sorted(
            [e for e in db.all_records("episode") if e["experiment_id"] == exp["id"]],
            key=lambda e: e["index"],
        )
        for ep in episodes:
            ev = evals.get(ep.get("evaluation_id") or ep.get("initial_evaluation_id") or "")
            if spec.only_passing and (not ev or ev.get("status") != "pass"):
                continue
            artifact = db.read_artifact(ep["artifact_id"])
            records.append({
                "id": ep["id"],
                "source": f"experiment:{exp['adapter']}",
                "artifact": artifact,
                "task_description": exp.get("instructions") or (exp.get("task") or {}).get("description"),
            })

    if not records:
        raise HTTPException(422, "No matching demonstrations or passing episodes found to export")

    try:
        payload = build_dataset_zip(
            spec.name,
            records,
            include_images=spec.include_images,
            cameras=tuple(spec.cameras),
            image_stride=spec.image_stride,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None

    safe_name = "".join(c if c.isalnum() or c in "-_" else "-" for c in spec.name).strip("-") or "dataset"
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.zip"'},
    )
