"""Engine-agnostic world boundary and reproducible dynamics perturbations.

Keeps simulation backends pluggable (MuJoCo today; GPU/deformable engines or
real-robot safety bridges later) without leaking engine internals into actors,
stress suites, or judges.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Any, Protocol, runtime_checkable

import numpy as np
from pydantic import Field

from studio.schemas import Scene, StrictModel


class WorldPerturbation(StrictModel):
    """Declarative physics and sensorimotor perturbations applied per episode."""
    friction_scale: float = Field(default=1.0, ge=0.2, le=3.0)
    action_latency_steps: int = Field(default=0, ge=0, le=5)
    proprio_noise_std_m: float = Field(default=0.0, ge=0.0, le=0.02)
    cube_dx: float = Field(default=0.0, ge=-0.12, le=0.12)
    cube_dy: float = Field(default=0.0, ge=-0.12, le=0.12)


@runtime_checkable
class WorldBackend(Protocol):
    id: str
    frequency: int
    source: str

    def snapshot(self) -> dict[str, Any]: ...
    def step(self, action: dict[str, Any]) -> dict[str, Any]: ...
    def image(self, camera: str = "overview") -> str: ...


def apply_scene_perturbation(scene: Scene, perturbation: WorldPerturbation) -> Scene:
    """Return a new Scene with bounded physical parameter perturbations."""
    data = scene.model_dump()
    data["friction"] = round(float(np.clip(scene.friction * perturbation.friction_scale, 0.1, 2.0)), 4)
    if perturbation.cube_dx:
        data["cube_x"] = round(float(np.clip(scene.cube_x + perturbation.cube_dx, -0.4, 0.0)), 5)
    if perturbation.cube_dy:
        data["cube_y"] = round(float(np.clip(scene.cube_y + perturbation.cube_dy, -0.25, 0.25)), 5)
    return Scene.model_validate(data)


class PerturbedWorld:
    """Wraps any WorldBackend to inject reproducible latency and proprioception noise.

    Ground-truth simulator state remains recorded on each snapshot for accurate
    task judging, while optional noisy observations are exposed cleanly via
    `observe()` when actors request realistic sensorimotor readings.
    """

    def __init__(self, backend: WorldBackend, perturbation: WorldPerturbation, seed: int = 0):
        self._backend = backend
        self.perturbation = perturbation
        self.id = f"{backend.id}:perturbed"
        self.frequency = backend.frequency
        self.source = backend.source
        self.scene = getattr(backend, "scene", None)
        self._rng = np.random.default_rng(seed + 104729)
        self._queue: deque[dict[str, Any]] = deque()
        initial = backend.snapshot()
        self._hold_action: dict[str, Any] = {
            "x": float(initial["ee"][0]),
            "y": float(initial["ee"][1]),
            "z": float(initial["ee"][2]),
            "closed": bool(initial.get("closed", False)),
        }
        if "euler_xyz" in initial and initial.get("embodiment") == "franka-panda-v1":
            self._hold_action["euler_xyz"] = list(initial["euler_xyz"])
        if "gripper" in initial:
            self._hold_action["gripper"] = float(initial["gripper"])

    def snapshot(self) -> dict[str, Any]:
        return self._backend.snapshot()

    def observe(self, frame: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return an actor-facing observation with configured proprioception noise."""
        base = deepcopy(frame if frame is not None else self._backend.snapshot())
        std = self.perturbation.proprio_noise_std_m
        if std > 0 and "ee" in base:
            noisy = np.asarray(base["ee"], dtype=float) + self._rng.normal(0.0, std, size=3)
            base["ee"] = np.round(noisy, 5).tolist()
            base["proprio_noise_applied"] = True
        return base

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        delay = self.perturbation.action_latency_steps
        if delay <= 0:
            return self._backend.step(action)
        self._queue.append(deepcopy(action))
        if len(self._queue) <= delay:
            executed = deepcopy(self._hold_action)
        else:
            executed = self._queue.popleft()
            self._hold_action = deepcopy(executed)
        return self._backend.step(executed)

    def image(self, camera: str = "overview") -> str:
        return self._backend.image(camera)

    def close(self) -> None:
        close_fn = getattr(self._backend, "close", None)
        if callable(close_fn):
            close_fn()


def make_world(scene: Scene, perturbation: WorldPerturbation | None = None) -> WorldBackend:
    """Construct a simulator behind the engine-agnostic WorldBackend contract."""
    from studio.adapters.simulation import make_simulator

    if perturbation is None:
        return make_simulator(scene)
    adjusted = apply_scene_perturbation(scene, perturbation)
    backend = make_simulator(adjusted)
    if perturbation.action_latency_steps > 0 or perturbation.proprio_noise_std_m > 0:
        return PerturbedWorld(backend, perturbation, seed=adjusted.seed)
    return backend
