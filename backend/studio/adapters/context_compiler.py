"""Demonstration context compiler and kinematic distribution analyzer.

Turns raw recorded demonstrations into budgeted, auditable context sequences
for in-context learning (ICL) and demonstration-conditioned robotics models.
"""
from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

ContextStrategy = Literal["uniform", "contact_aware"]


def _ee_position(frame: dict[str, Any]) -> np.ndarray:
    return np.asarray(frame.get("ee", [0.0, 0.0, 0.0]), dtype=float)


def _gripper_value(frame: dict[str, Any]) -> float:
    if "gripper" in frame and frame["gripper"] is not None:
        return float(frame["gripper"])
    return float(bool(frame.get("closed", False)))


def _any_attached(frame: dict[str, Any]) -> bool:
    if frame.get("attached"):
        return True
    objects = frame.get("objects") or {}
    return any(bool(item.get("attached")) for item in objects.values())


def analyze_trajectory(artifact: dict[str, Any]) -> dict[str, Any]:
    """Compute kinematic, step-displacement, and contact-transition statistics."""
    frames = artifact.get("frames") or []
    actions = artifact.get("actions") or []
    frequency = float(artifact.get("frequency") or 20.0)
    if not frames:
        return {
            "frames": 0,
            "actions": 0,
            "frequency": frequency,
            "duration_s": 0.0,
            "mean_step_cm": 0.0,
            "median_step_cm": 0.0,
            "p95_step_cm": 0.0,
            "max_step_cm": 0.0,
            "gripper_transitions": 0,
            "grasp_transitions": 0,
            "transition_indices": [],
            "workspace_min": None,
            "workspace_max": None,
            "wrist_camera_version": "unknown",
        }

    ee_points = np.array([_ee_position(f) for f in frames], dtype=float)
    deltas = np.linalg.norm(np.diff(ee_points, axis=0), axis=1) * 100.0 if len(ee_points) > 1 else np.array([0.0])
    action_deltas = []
    for idx, act in enumerate(actions):
        if all(k in act for k in ("x", "y", "z")) and idx < len(ee_points):
            target = np.array([float(act["x"]), float(act["y"]), float(act["z"])])
            action_deltas.append(float(np.linalg.norm(target - ee_points[idx]) * 100.0))
    cmd_deltas = np.asarray(action_deltas, dtype=float) if action_deltas else deltas

    gripper_transitions = []
    grasp_transitions = []
    for i in range(1, len(frames)):
        prev_g = _gripper_value(frames[i - 1]) > 0.5
        curr_g = _gripper_value(frames[i]) > 0.5
        if prev_g != curr_g:
            gripper_transitions.append(i)
        if _any_attached(frames[i - 1]) != _any_attached(frames[i]):
            grasp_transitions.append(i)

    transition_indices = sorted(set(gripper_transitions + grasp_transitions))
    return {
        "frames": len(frames),
        "actions": len(actions),
        "frequency": frequency,
        "duration_s": round(float(frames[-1].get("t", 0.0)), 4),
        "mean_step_cm": round(float(np.mean(deltas)), 4),
        "median_step_cm": round(float(np.median(deltas)), 4),
        "p95_step_cm": round(float(np.percentile(deltas, 95)), 4),
        "max_step_cm": round(float(np.max(deltas)), 4),
        "mean_command_delta_cm": round(float(np.mean(cmd_deltas)), 4),
        "gripper_transitions": len(gripper_transitions),
        "grasp_transitions": len(grasp_transitions),
        "transition_indices": transition_indices,
        "workspace_min": np.round(ee_points.min(axis=0), 4).tolist(),
        "workspace_max": np.round(ee_points.max(axis=0), 4).tolist(),
        "embodiment": frames[0].get("embodiment", "cartesian-gripper-v1"),
        "wrist_camera_version": frames[0].get("wrist_camera_version", "legacy-unversioned"),
    }


def select_indices(
    artifact: dict[str, Any],
    budget: int,
    strategy: ContextStrategy = "uniform",
) -> list[int]:
    """Select sorted, deduplicated action/frame indices within `budget`.

    - `uniform`: evenly spaced across the full episode, preserving start & end.
    - `contact_aware`: prioritizes frames around gripper/grasp contact
      transitions and motion-direction inflections, then fills remaining budget
      evenly so long transit segments don't crowd out grasp & insertion phases.
    """
    actions = artifact.get("actions") or []
    frames = artifact.get("frames") or []
    count = len(actions) if actions else len(frames)
    if count <= 0 or budget <= 0:
        return []
    if count <= budget:
        return list(range(count))
    if budget == 1:
        return [count - 1]
    if strategy == "uniform":
        return sorted({int(round(i * (count - 1) / (budget - 1))) for i in range(budget)})

    # Contact-aware importance weighting over [0, count - 1].
    weights = np.ones(count, dtype=float)
    ee = np.array([_ee_position(frames[min(i, len(frames) - 1)]) for i in range(count)], dtype=float)
    # 1. Strong boost around gripper commands and physical grasp/release events.
    event_indices: list[int] = []
    for i in range(1, count):
        f_prev = frames[min(i - 1, len(frames) - 1)]
        f_curr = frames[min(i, len(frames) - 1)]
        if (_gripper_value(f_prev) > 0.5) != (_gripper_value(f_curr) > 0.5):
            event_indices.append(i)
        if _any_attached(f_prev) != _any_attached(f_curr):
            event_indices.append(i)
        if i < len(actions) and bool(actions[i].get("closed")) != bool(actions[i - 1].get("closed")):
            event_indices.append(i)

    window = max(2, min(8, count // 20))
    for ev in set(event_indices):
        lo, hi = max(0, ev - window), min(count, ev + window + 1)
        for j in range(lo, hi):
            dist = abs(j - ev)
            weights[j] += 6.0 * math.exp(-0.5 * (dist / max(1.0, window / 2.0)) ** 2)

    # 2. Moderate boost around sharp velocity/direction changes (approach/lift corners).
    if count >= 3:
        vel = np.diff(ee, axis=0)
        acc = np.linalg.norm(np.diff(vel, axis=0), axis=1)
        scale = float(np.percentile(acc, 90)) if len(acc) else 0.0
        if scale > 1e-6:
            weights[1:-1] += np.clip(acc / scale, 0.0, 3.0)

    # 3. Always anchor start, end, and exact event centers, then sample remaining
    # slots via cumulative-weight quantiles for smooth temporal coverage.
    anchors = {0, count - 1}
    for ev in sorted(set(event_indices)):
        if len(anchors) < budget:
            anchors.add(ev)

    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    chosen = set(anchors)
    target_grid = np.linspace(0.0, 1.0, budget)
    for q in target_grid:
        if len(chosen) >= budget:
            break
        idx = int(np.searchsorted(cdf, q))
        idx = min(count - 1, max(0, idx))
        if idx not in chosen:
            chosen.add(idx)

    # Deterministic backfill if rounding collapsed any slots.
    if len(chosen) < budget:
        for idx in np.argsort(-weights):
            chosen.add(int(idx))
            if len(chosen) >= budget:
                break

    return sorted(chosen)[:budget]


def compile_context(
    demonstrations: list[dict[str, Any]],
    *,
    strategy: ContextStrategy = "uniform",
    max_frames_per_demo: int = 64,
    total_budget: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile demonstrations into per-demo selected indices plus an audit report."""
    if not demonstrations:
        return [], {"strategy": strategy, "demonstrations": [], "total_selected_frames": 0}
    per_demo = max_frames_per_demo
    if total_budget is not None:
        per_demo = min(per_demo, max(1, total_budget // len(demonstrations)))

    compiled: list[dict[str, Any]] = []
    report_items: list[dict[str, Any]] = []
    for demo in demonstrations:
        artifact = demo["artifact"]
        indices = select_indices(artifact, per_demo, strategy=strategy)
        stats = analyze_trajectory(artifact)
        compiled.append({"demo": demo, "indices": indices, "stats": stats})
        report_items.append({
            "demo_id": demo["id"],
            "name": demo.get("name", ""),
            "source_frames": stats["frames"],
            "selected_frames": len(indices),
            "indices": indices,
            "transition_indices": stats["transition_indices"],
            "mean_step_cm": stats["mean_step_cm"],
        })

    report = {
        "strategy": strategy,
        "max_frames_per_demo": per_demo,
        "total_selected_frames": sum(len(item["indices"]) for item in compiled),
        "demonstrations": report_items,
    }
    return compiled, report
