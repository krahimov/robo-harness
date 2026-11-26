"""System 2 + System 1 hybrid orchestrator (``hybrid_v2``).

A fast System 1 actor (``PolicyV2Model`` by default, or any injected object with
``act(observation) -> action``) runs every control step. A deterministic,
bounded System 2 checkpoint supervisor watches live observation telemetry and,
when it sees a fault, pauses System 1, executes a short recovery macro, and
hands control back with System 1's chunk queue flushed.

Supervisor faults (all computed from observations / System 1 metadata only):

* ``stall``: end effector moved < ``stall_distance_m`` over ``stall_window``
  consecutive steps while the task object is not at the goal.
* ``grasp_slip``: the task object's ``attached`` flag went ``True -> False``
  while the object is outside the goal region (mid-flight drop).
* ``clip_spike``: System 1 emitted ``clip_threshold`` consecutive workspace or
  delta-clipped actions.

Recovery macro (``recovery_steps`` interpolated steps, each within the System 1
delta bound and the workspace bounds): lift clear, re-center above the task
object with an open gripper, then return control. At most ``max_interventions``
per episode; afterwards System 1 runs unsupervised and that is recorded.

This is a rule-based safety/recovery layer, not a learned planner. It changes no
model weights. Provenance (``paradigm="hybrid"``, System 1 metadata, every
intervention) is preserved in ``metadata``.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Callable

import numpy as np

from studio.adapters import policy_v2
from studio.schemas import Waypoint

ADAPTER_VERSION = "hybrid-v2-studio-v1"
_BOUNDS = policy_v2._BOUNDS
_TRAY_HALF = (0.115, 0.085)
_TRAY_MAX_Z = 0.09
_TARGET_RADIUS = 0.03
_LIFT_Z = 0.28
_MAX_STEP_M = 0.04  # conservative per-step travel bound for recovery macros


def status() -> dict[str, Any]:
    """Ready exactly when the underlying System 1 (policy_v2) endpoint is ready."""
    inner = policy_v2.status()
    return {
        "id": "hybrid_v2",
        "name": "System 2 + System 1 Hybrid (v2)",
        "type": "model",
        "ready": bool(inner.get("ready")),
        "supports_zero_demo": bool(inner.get("supports_zero_demo", True)),
        "supports_comparisons": True,
        "setup": "Configure the policy_v2 endpoint (STUDIO_POLICY_V2_ENDPOINT); hybrid_v2 wraps it with a bounded recovery supervisor.",
        "description": "Fast System 1 policy with a deterministic System 2 checkpoint supervisor that detects stalls, grasp slips, and clipping spikes and runs bounded recovery macros.",
        "details": {
            "system1": inner.get("details"),
            "supervisor": {"detectors": ["stall", "grasp_slip", "clip_spike"], "max_interventions": 3},
        },
    }


def _task_goal(task: dict[str, Any]) -> tuple[str, Callable[[np.ndarray], bool]]:
    """Task object id plus an ``at_goal(position)`` predicate derived from the task spec."""
    operations = (task or {}).get("operations") or []
    params = (task or {}).get("parameters") or {}
    object_id = "cube"
    destination, target = "tray", None
    if operations:
        object_id = str(operations[0].get("object_id", "cube"))
        destination = operations[0].get("destination", "tray")
        target = operations[0].get("target")
    if destination == "tray" and "tray_x" in params and "tray_y" in params:
        cx, cy = float(params["tray_x"]), float(params["tray_y"])
        return object_id, lambda p: abs(p[0] - cx) <= _TRAY_HALF[0] and abs(p[1] - cy) <= _TRAY_HALF[1] and p[2] <= _TRAY_MAX_Z
    if target is not None and destination != "tray":
        goal = np.asarray(target, dtype=float)
        return object_id, lambda p: bool(np.linalg.norm(p - goal) <= _TARGET_RADIUS)
    # No declared goal region: the supervisor can never conclude the task is done
    # from telemetry, so it treats the object as always outside the goal.
    return object_id, lambda p: False


class HybridV2Model:
    """System 1 actor wrapped by a bounded System 2 checkpoint supervisor."""

    supports_zero_demo = True

    def __init__(
        self,
        demonstrations: list[dict[str, Any]],
        observation: dict[str, Any],
        task: dict[str, Any],
        instructions: str,
        simulator: Any,
        context_strategy: str = "uniform",
        inner_model: Any | None = None,
        stall_window: int = 15,
        stall_distance_m: float = 0.002,
        clip_threshold: int = 5,
        max_interventions: int = 3,
        recovery_steps: int = 12,
        goal_fn: Callable[[np.ndarray], bool] | None = None,
        object_id: str | None = None,
        **kwargs,
    ):
        if stall_window < 2 or clip_threshold < 1 or recovery_steps < 3:
            raise ValueError("stall_window>=2, clip_threshold>=1 and recovery_steps>=3 are required")
        if not 0 <= max_interventions <= 3:
            raise ValueError("max_interventions must be within 0–3")
        self.simulator = simulator
        self.stall_window = int(stall_window)
        self.stall_distance_m = float(stall_distance_m)
        self.clip_threshold = int(clip_threshold)
        self.max_interventions = int(max_interventions)
        self.recovery_steps = int(recovery_steps)
        derived_id, derived_goal = _task_goal(task)
        self.object_id = object_id or derived_id
        self._at_goal = goal_fn or derived_goal
        self.is_cartesian = observation.get("embodiment", "cartesian-gripper-v1") != "franka-panda-v1"

        if inner_model is None:
            inner_model = policy_v2.PolicyV2Model(
                demonstrations=demonstrations, observation=observation, task=task,
                instructions=instructions, simulator=simulator, context_strategy=context_strategy,
            )
        self.inner = inner_model

        self.done = False
        self.interventions = 0
        self.supervisor_trace: list[dict[str, Any]] = []
        self.predictions: list[dict[str, Any]] = []
        self._step = 0
        self._ee_history: deque[np.ndarray] = deque(maxlen=self.stall_window + 1)  # N steps span N+1 samples
        self._prev_attached: bool | None = None
        self._clip_streak = 0
        self._last_clip_count = self._inner_clip_count()
        self._seen_inner_predictions = len(getattr(self.inner, "predictions", []) or [])
        self._macro: deque[dict[str, Any]] = deque()
        self._budget_exhausted_logged = False

        inner_meta = getattr(self.inner, "metadata", {})
        self.metadata: dict[str, Any] = {
            "adapter": "hybrid_v2",
            "adapter_version": ADAPTER_VERSION,
            "paradigm": "hybrid",
            "protocol": inner_meta.get("protocol", policy_v2.PROTOCOL_VERSION),
            "model": f"hybrid({inner_meta.get('model', type(self.inner).__name__)})",
            "fixed_weights": bool(inner_meta.get("fixed_weights", True)),
            "gradient_updates": 0,
            "system1": inner_meta,
            "supervisor": {
                "stall_window": self.stall_window,
                "stall_distance_m": self.stall_distance_m,
                "clip_threshold": self.clip_threshold,
                "max_interventions": self.max_interventions,
                "recovery_steps": self.recovery_steps,
                "task_object": self.object_id,
            },
            "interventions": 0,
            "supervisor_trace": self.supervisor_trace,
            "limitations": [
                "System 2 is a deterministic rule-based supervisor; it is not a learned planner.",
                *inner_meta.get("limitations", []),
            ],
        }

    # ------------------------------------------------------------ telemetry
    def _inner_clip_count(self) -> int:
        return int(getattr(self.inner, "metadata", {}).get("clipped_predictions", 0))

    def _object_state(self, obs: dict[str, Any]) -> tuple[np.ndarray | None, bool | None]:
        objects = obs.get("objects") or {}
        entry = objects.get(self.object_id)
        if entry is not None and entry.get("position") is not None:
            return np.asarray(entry["position"], dtype=float), bool(entry.get("attached", False))
        if self.object_id == "cube" and obs.get("cube") is not None:
            return np.asarray(obs["cube"], dtype=float), bool(obs["attached"]) if "attached" in obs else None
        return None, None

    def _reset_detectors(self) -> None:
        self._ee_history.clear()
        self._clip_streak = 0
        self._prev_attached = None
        self._last_clip_count = self._inner_clip_count()

    def _detect(self, obs: dict[str, Any], obj_pos: np.ndarray | None, attached: bool | None) -> str | None:
        """Update stall and slip detectors from the current observation."""
        ee = np.asarray(obs["ee"], dtype=float)
        self._ee_history.append(ee)
        previous_attached, self._prev_attached = self._prev_attached, attached
        if obj_pos is None or self._at_goal(obj_pos):
            return None
        if previous_attached is True and attached is False:
            return "grasp_slip"
        if len(self._ee_history) == self._ee_history.maxlen:
            anchor = self._ee_history[0]
            if max(float(np.linalg.norm(p - anchor)) for p in self._ee_history) < self.stall_distance_m:
                return "stall"
        return None

    # --------------------------------------------------------- recovery macro
    def _build_macro(self, obs: dict[str, Any], obj_pos: np.ndarray | None) -> list[dict[str, Any]]:
        ee = np.asarray(obs["ee"], dtype=float)
        lift_z = float(np.clip(max(ee[2] + 0.08, _LIFT_Z), _BOUNDS[2, 0], _BOUNDS[2, 1]))
        over = ee.copy() if obj_pos is None else np.array([obj_pos[0], obj_pos[1], lift_z])
        over[0] = float(np.clip(over[0], *_BOUNDS[0]))
        over[1] = float(np.clip(over[1], *_BOUNDS[1]))
        over[2] = lift_z
        lift_target = np.array([ee[0], ee[1], lift_z])
        lift_steps = max(1, self.recovery_steps // 3)
        travel_steps = self.recovery_steps - lift_steps
        euler = obs.get("euler_xyz", [0.0, 0.0, 0.0])
        actions: list[dict[str, Any]] = []
        for k in range(1, lift_steps + 1):
            actions.append(self._macro_action(ee + (lift_target - ee) * k / lift_steps, euler))
        for k in range(1, travel_steps + 1):
            actions.append(self._macro_action(lift_target + (over - lift_target) * k / travel_steps, euler))
        # Hard guarantee: no recovery step may move further than the safe bound.
        previous = ee
        for action in actions:
            point = np.array([action["x"], action["y"], action["z"]])
            step = point - previous
            norm = float(np.linalg.norm(step))
            if norm > _MAX_STEP_M:
                point = previous + step * (_MAX_STEP_M / norm)
                action.update(x=round(float(point[0]), 7), y=round(float(point[1]), 7), z=round(float(point[2]), 7))
            previous = np.array([action["x"], action["y"], action["z"]])
        return actions

    def _macro_action(self, point: np.ndarray, euler) -> dict[str, Any]:
        point = np.clip(point, _BOUNDS[:, 0], _BOUNDS[:, 1])
        candidate: dict[str, Any] = {"x": round(float(point[0]), 7), "y": round(float(point[1]), 7), "z": round(float(point[2]), 7), "closed": False}
        if not self.is_cartesian:
            candidate["euler_xyz"] = [float(v) for v in euler]
            candidate["gripper"] = 0.0
        return Waypoint(**candidate).model_dump(exclude={"seconds"}, exclude_none=True)

    def _flush_inner(self) -> None:
        queue = getattr(self.inner, "_chunk_queue", None)
        if queue is not None:
            queue.clear()
        flush = getattr(self.inner, "flush", None)
        if callable(flush):
            flush()

    def _intervene(self, reason: str, obs: dict[str, Any], obj_pos: np.ndarray | None) -> dict[str, Any]:
        self.interventions += 1
        self.metadata["interventions"] = self.interventions
        self._flush_inner()
        self._macro = deque(self._build_macro(obs, obj_pos))
        self.supervisor_trace.append({
            "step": self._step,
            "t": float(obs.get("t", 0.0)),
            "reason": reason,
            "recovery_steps": len(self._macro),
            "object_pos": None if obj_pos is None else [round(float(v), 5) for v in obj_pos],
            "ee_pos": [round(float(v), 5) for v in obs["ee"]],
        })
        return self._pop_macro(obs)

    def _pop_macro(self, obs: dict[str, Any]) -> dict[str, Any]:
        action = self._macro.popleft()
        self.predictions.append({
            "t": obs.get("t", 0.0), "source": "system2", "executed_action": action,
            "position_clipped": False, "rotation_discarded": False,
        })
        if not self._macro:
            # Hand control back clean: System 1 must re-observe and re-plan.
            self._flush_inner()
            self._reset_detectors()
        return action

    # --------------------------------------------------------------- control
    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        try:
            if self._macro:
                return self._pop_macro(observation)

            obj_pos, attached = self._object_state(observation)
            reason = self._detect(observation, obj_pos, attached) if not self.done else None
            if reason is not None:
                if self.interventions < self.max_interventions:
                    return self._intervene(reason, observation, obj_pos)
                if not self._budget_exhausted_logged:
                    self._budget_exhausted_logged = True
                    self.metadata["supervisor_budget_exhausted_at_step"] = self._step

            action = self.inner.act(observation)
            self.done = bool(getattr(self.inner, "done", False))
            self._record_inner_predictions()

            clip_count = self._inner_clip_count()
            self._clip_streak = self._clip_streak + 1 if clip_count > self._last_clip_count else 0
            self._last_clip_count = clip_count
            if (self._clip_streak >= self.clip_threshold and not self.done
                    and self.interventions < self.max_interventions
                    and (obj_pos is None or not self._at_goal(obj_pos))):
                for entry in reversed(self.predictions):
                    if entry.get("source") == "system1":
                        entry["overridden_by_system2"] = True  # computed but never executed
                        break
                return self._intervene("clip_spike", observation, obj_pos)
            return action
        finally:
            self._step += 1

    def _record_inner_predictions(self) -> None:
        inner_predictions = getattr(self.inner, "predictions", None)
        if not inner_predictions:
            return
        for entry in inner_predictions[self._seen_inner_predictions:]:
            self.predictions.append({**entry, "source": "system1"})
        self._seen_inner_predictions = len(inner_predictions)

    def close(self) -> None:
        close_fn = getattr(self.inner, "close", None)
        if callable(close_fn):
            close_fn()
