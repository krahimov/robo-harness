"""Student policy for code-scene Teacher -> Student runs.

A code scene exposes one flat observation vector per control tick (a time
phase followed by simulator state: `qpos`, `qvel`, `act`, `sensordata`) and
takes one actuator command vector (`data.ctrl`). The student is a residual
GELU MLP that maps the observation to the next `chunk_size` absolute commands.
It is trained here by supervised learning with a self-contained NumPy AdamW
loop, and executed inside the rollout sandbox by `vector_policy_runtime`.

What this is not:
- It reads privileged simulator state, not cameras. No sim-to-real claim.
- It is not the fixed-weight ICL path and not trajectory replay: weights are
  initialized at random and updated by gradient descent.
- The dataset archive it writes (`robot-harness-vector-v1`) is this project's
  own layout, not a LeRobot dataset.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Literal
import zipfile

import numpy as np
from pydantic import Field, model_validator

from studio import vector_policy_runtime as runtime
from studio.schemas import StrictModel

POLICY_FORMAT = runtime.POLICY_FORMAT
DATASET_FORMAT = "robot-harness-vector-v1"
X_CLIP = 8.0
# Segments of the rollout observation the student reads. `qvel` is added only
# when `use_qvel` is set.
DEFAULT_SEGMENTS = ("phase", "qpos", "act", "sensordata")
# With `observe: "robot_view"` the student reads its own joints and what the robot's camera reports about the movable
# objects. The objects' simulator poses (the free joints inside `qpos`) are masked out, and so is `sensordata`,
# because a scene's sensors can report object state.
ROBOT_VIEW_SEGMENT = "robot_view"
ROBOT_VIEW_SEGMENTS = ("phase", "qpos", "act", ROBOT_VIEW_SEGMENT)
MEMORY_CAP_VALUES = 8_000_000
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


class VectorTrainConfig(StrictModel):
    """Hyperparameters of the code-scene student. Defaults are the measured configuration."""
    hidden_dim: int = Field(default=128, ge=32, le=256)
    num_blocks: int = Field(default=2, ge=1, le=3)
    chunk_size: int = Field(default=8, ge=1, le=16)
    execute_steps: int = Field(default=4, ge=1, le=16, description="Ticks executed before predicting again; clamped to chunk_size.")
    epochs: int = Field(default=120, ge=10, le=400)
    batch_size: int = Field(default=128, ge=16, le=512)
    learning_rate: float = Field(default=3e-3, ge=1e-4, le=2e-2)
    weight_decay: float = Field(default=1e-4, ge=0.0, le=1e-2)
    obs_noise_std: float = Field(default=0.02, ge=0.0, le=0.2, description="Training noise on the scaled state features. Never added to the time phase.")
    use_qvel: bool = Field(default=False, description="Also read joint velocities. Off by default.")
    observe: Literal["state", "robot_view"] = Field(
        default="state",
        description="`state`: the simulator's positions, including every object's exact pose. `robot_view`: the robot's own "
                    "joints plus what its `robot_view` camera reports about the movable objects (seen or not, and where in "
                    "the camera's frame while seen). No object pose is read from the simulator.")
    state_input: Literal["current", "start"] = Field(
        default="current",
        description="`current`: the state at every tick, so the student reacts to what happens. `start`: the state at the "
                    "episode's first tick, held for the whole episode, plus the clock. That student plans from where things "
                    "start and does not react to anything afterwards.")
    command_table: bool = Field(
        default=False,
        description="Keep the mean command of the training episodes at each tick as a table and train the network on what "
                    "is left. The student's command is the table row for the tick plus the network output.")
    x_std_floor: float = Field(default=0.05, ge=0.001, le=1.0, description="Smallest feature scale, in raw observation units.")
    max_train_samples: int = Field(default=60000, ge=2000, le=120000)
    seed: int = Field(default=7, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def clamp_execute_steps(self):
        if self.execute_steps > self.chunk_size:
            self.execute_steps = self.chunk_size
        return self


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    th = np.tanh(c * (x + 0.044715 * (x ** 3)))
    return 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * c * (1.0 + 3.0 * 0.044715 * (x * x))


def normalize_layout(obs_layout: list[dict[str, Any]], obs_dim: int) -> list[dict[str, Any]]:
    """Validate a rollout `obs_layout` (`[{name, start, size}]`) against `obs_dim`."""
    layout: list[dict[str, Any]] = []
    for item in obs_layout or []:
        name, start, size = str(item["name"]), int(item["start"]), int(item["size"])
        if start < 0 or size < 0 or start + size > obs_dim:
            raise ValueError(f"Observation segment `{name}` [{start}, {start + size}) does not fit obs_dim {obs_dim}")
        entry: dict[str, Any] = {"name": name, "start": start, "size": size}
        if isinstance(item.get("objects"), list):
            entry["objects"] = list(item["objects"])
        layout.append(entry)
    if not layout:
        raise ValueError("obs_layout must list the observation segments")
    return layout


def phase_index(obs_layout: list[dict[str, Any]]) -> int:
    """Position of the time phase in the observation (0 when the layout names no phase)."""
    for item in obs_layout or []:
        if str(item["name"]) == "phase" and int(item["size"]) > 0:
            return int(item["start"])
    return 0


def hold_start(obs: np.ndarray, phase_at: int) -> np.ndarray:
    """The observations a `state_input: "start"` student reads: the first row at every tick, with each tick's own phase."""
    held = np.repeat(obs[:1], len(obs), axis=0)
    held[:, phase_at] = obs[:, phase_at]
    return held


def command_table(episodes: list[tuple[np.ndarray, np.ndarray]], members: list[int]) -> np.ndarray:
    """Mean command of the given episodes at each tick: `(ticks, act_dim)`, over the episodes that reach the tick.

    Rows with a non-finite command are left out. A tick no episode covers
    repeats the last covered row.
    """
    ticks = max(len(episodes[e][1]) for e in members)
    act_dim = episodes[members[0]][1].shape[1]
    total = np.zeros((ticks, act_dim), dtype=np.float64)
    count = np.zeros((ticks, 1), dtype=np.float64)
    for e in members:
        actions = episodes[e][1]
        good = np.isfinite(actions).all(axis=1)
        total[: len(actions)][good] += actions[good]
        count[: len(actions)][good] += 1.0
    table = total / np.maximum(count, 1.0)
    covered = count[:, 0] > 0
    if not covered.all() and covered.any():
        last = np.maximum.accumulate(np.where(covered, np.arange(ticks), -1))
        table = table[np.where(last >= 0, last, int(np.argmax(covered)))]
    return table.astype(np.float32)


def segment_mask(obs_layout: list[dict[str, Any]], obs_dim: int, use_qvel: bool, observe: str = "state") -> tuple[np.ndarray, list[str]]:
    """Feature mask (1 = read) and the names of the non-empty segments the policy reads.

    With `observe="robot_view"` the movable objects' poses inside `qpos` are masked out and the camera segment is read
    instead. It needs a scene with a `robot_view` camera and at least one movable object.
    """
    layout = normalize_layout(obs_layout, obs_dim)
    through_camera = observe == "robot_view"
    wanted = set(ROBOT_VIEW_SEGMENTS if through_camera else DEFAULT_SEGMENTS) | ({"qvel"} if use_qvel else set())
    if through_camera and not any(item["name"] == ROBOT_VIEW_SEGMENT and item["size"] > 0 for item in layout):
        raise ValueError("This scene has nothing to observe through the robot's camera: it needs a camera named "
                         "`robot_view` and at least one movable object.")
    mask = np.zeros(obs_dim, dtype=np.float32)
    used: list[str] = []
    for item in layout:
        if item["name"] in wanted and item["size"] > 0:
            mask[item["start"] : item["start"] + item["size"]] = 1.0
            used.append(item["name"])
    if through_camera:
        for item in layout:
            if item["name"] == "qpos":
                for start, size in item.get("objects") or []:
                    mask[int(start) : int(start) + int(size)] = 0.0
                if use_qvel:
                    raise ValueError("`use_qvel` cannot be combined with `observe: robot_view`: velocities include the objects'.")
    return mask, used


def state_noise_mask(obs_layout: list[dict[str, Any]], obs_dim: int, x_mask: np.ndarray) -> np.ndarray:
    """Features that get training noise: every feature the policy reads except the time phase.

    The phase is the student's only exact clock. Noise on it (0.02 scaled
    units is about two control ticks of a 300-tick episode) led the
    pick-and-place student to time its commands from the arm's own position
    instead: in closed loop it fell behind the teacher's schedule and part
    opened the gripper while lifting. Measured on the pick-and-place example
    with 24 demonstrations, 32 starts per student: with noise on the phase,
    18 students (six sets of starts, three training seeds) passed 348 of 576
    starts; without it, 36 students (six sets, six seeds) passed 1145 of 1152.
    The state features still need their noise: with none at all, 18 students
    passed 220 of 576. See docs/teacher-student.md, "What was tried".
    """
    mask = np.asarray(x_mask, dtype=np.float32).copy()
    for item in normalize_layout(obs_layout, obs_dim):
        if item["name"] == "phase":
            mask[item["start"] : item["start"] + item["size"]] = 0.0
    return mask


def sample_cap(config: VectorTrainConfig, obs_dim: int, act_dim: int) -> int:
    """Largest number of samples the trainer keeps in memory for these dimensions."""
    return max(1, min(
        config.max_train_samples,
        MEMORY_CAP_VALUES // max(1, config.chunk_size * act_dim),
        MEMORY_CAP_VALUES // max(1, obs_dim),
    ))


class VectorPolicy:
    """Residual GELU MLP: observation -> `chunk_size` absolute actuator commands."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        config: VectorTrainConfig,
        obs_layout: list[dict[str, Any]],
        rng: np.random.Generator | None = None,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.config = config
        self.obs_layout = normalize_layout(obs_layout, self.obs_dim)
        self.out_dim = config.chunk_size * self.act_dim
        rng = rng or np.random.default_rng(config.seed)
        h = config.hidden_dim

        def init_w(d_in: int, d_out: int) -> np.ndarray:
            return (rng.standard_normal((d_in, d_out)) * math.sqrt(2.0 / d_in)).astype(np.float32)

        self.params: dict[str, np.ndarray] = {
            "W_in": init_w(self.obs_dim, h),
            "b_in": np.zeros(h, dtype=np.float32),
            "W_out": init_w(h, self.out_dim) * np.float32(0.1),
            "b_out": np.zeros(self.out_dim, dtype=np.float32),
        }
        for i in range(config.num_blocks):
            self.params[f"W{i}_1"] = init_w(h, h)
            self.params[f"b{i}_1"] = np.zeros(h, dtype=np.float32)
            self.params[f"W{i}_2"] = init_w(h, h) * np.float32(0.5)
            self.params[f"b{i}_2"] = np.zeros(h, dtype=np.float32)

        self.x_mean = np.zeros(self.obs_dim, dtype=np.float32)
        self.x_std = np.ones(self.obs_dim, dtype=np.float32)
        self.x_mask, self.segments_used = segment_mask(self.obs_layout, self.obs_dim, config.use_qvel, config.observe)
        self.y_mean = np.zeros(self.out_dim, dtype=np.float32)
        self.y_std = np.ones(self.out_dim, dtype=np.float32)
        self.phase_index = phase_index(self.obs_layout)
        # Per-tick command table `(ticks, act_dim)` when `config.command_table` is set; the trainer fills it.
        self.y_table: np.ndarray | None = None
        self.memory = runtime.StartMemory(self.phase_index) if config.state_input == "start" else None

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """Scaled, clipped and masked network input for `obs` of shape `(..., obs_dim)`."""
        x = (np.asarray(obs, dtype=np.float32) - self.x_mean) / self.x_std
        return (np.clip(x, -X_CLIP, X_CLIP) * self.x_mask).astype(np.float32)

    def forward(self, x_norm: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Network output in z-scored action units, plus the cache backpropagation needs.

        The operation order matches `student_policy.py` and
        `vector_policy_runtime.RuntimePolicy.forward`, so float32 results agree.
        """
        p = self.params
        cache: dict[str, Any] = {"x": x_norm, "blocks": []}
        z0 = x_norm @ p["W_in"] + p["b_in"]
        h = _gelu(z0)
        cache["z0"] = z0
        for i in range(self.config.num_blocks):
            h_in = h
            z1 = h_in @ p[f"W{i}_1"] + p[f"b{i}_1"]
            a1 = _gelu(z1)
            z2 = a1 @ p[f"W{i}_2"] + p[f"b{i}_2"]
            h = _gelu(h_in + z2)
            cache["blocks"].append((h_in, z1, a1, h_in + z2))
        cache["h"] = h
        return h @ p["W_out"] + p["b_out"], cache

    def predict_chunk(self, obs: np.ndarray) -> np.ndarray:
        """Next `chunk_size` absolute commands for one observation: float32 `(chunk_size, act_dim)`.

        Same result as `vector_policy_runtime.RuntimePolicy.predict_chunk`. With `state_input: "start"` the calls
        must follow the order of the episode's ticks.
        """
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (self.obs_dim,):
            raise ValueError(f"observation has shape {obs.shape}, expected ({self.obs_dim},)")
        phase = float(obs[self.phase_index])
        if self.memory is not None:
            obs = self.memory.apply(obs)
        out, _ = self.forward(self.normalize(obs[None]))
        out = (out[0] * self.y_std + self.y_mean).astype(np.float32).reshape(self.config.chunk_size, self.act_dim)
        if self.y_table is not None:
            out = out + runtime.table_rows(self.y_table, phase, self.config.chunk_size)
        return out

    def arrays(self) -> dict[str, np.ndarray]:
        """Everything `weights.npz` holds, under the runtime's key names."""
        arrays = {
            **self.params,
            "_x_mean": self.x_mean, "_x_std": self.x_std, "_x_mask": self.x_mask,
            "_y_mean": self.y_mean, "_y_std": self.y_std,
        }
        if self.y_table is not None:
            arrays[runtime.TABLE_KEY] = self.y_table
        return arrays

    def weight_sha256(self) -> str:
        hasher = hashlib.sha256()
        arrays = self.arrays()
        for key in sorted(arrays):
            hasher.update(key.encode("utf-8"))
            hasher.update(np.ascontiguousarray(arrays[key], dtype=np.float32).tobytes())
        return hasher.hexdigest()

    def manifest(self) -> dict[str, Any]:
        """The fields `vector_policy_runtime` requires in `policy.json`."""
        manifest = {
            "format": POLICY_FORMAT,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "chunk_size": self.config.chunk_size,
            "execute_steps": self.config.execute_steps,
            "hidden_dim": self.config.hidden_dim,
            "num_blocks": self.config.num_blocks,
            "action_space": runtime.ACTION_SPACE,
            "x_clip": X_CLIP,
        }
        manifest["state_input"] = self.config.state_input
        manifest["phase_index"] = self.phase_index
        if self.y_table is not None:
            manifest["command_table_ticks"] = int(len(self.y_table))
        return manifest


def _episode_arrays(episode: dict[str, Any], obs_dim: int | None, act_dim: int | None) -> tuple[np.ndarray, np.ndarray]:
    obs = np.asarray(episode["obs"], dtype=np.float32)
    actions = np.asarray(episode["actions"], dtype=np.float32)
    if obs.ndim != 2 or actions.ndim != 2 or len(obs) != len(actions) or len(obs) == 0:
        raise ValueError(f"Episode arrays must be (T, obs_dim) and (T, act_dim) with T >= 1, got {obs.shape} and {actions.shape}")
    if obs_dim is not None and (obs.shape[1] != obs_dim or actions.shape[1] != act_dim):
        raise ValueError("All episodes must share one observation and action size")
    return obs, actions


def _chunk_targets(actions: np.ndarray, ticks: np.ndarray, chunk_size: int) -> np.ndarray:
    """Targets for the given ticks: `actions[min(t + k, T - 1)]` for `k < chunk_size`, step-major."""
    last = len(actions) - 1
    index = np.minimum(ticks[:, None] + np.arange(chunk_size)[None, :], last)
    return actions[index].reshape(len(ticks), -1)


def _gather(
    episodes: list[tuple[np.ndarray, np.ndarray]],
    members: list[int],
    chunk_size: int,
    cap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Stack `(obs, chunk target)` rows of the given episodes, subsampled to at most `cap` rows."""
    pairs = np.array([(e, t) for e in members for t in range(len(episodes[e][0]))], dtype=np.int64).reshape(-1, 2)
    available = len(pairs)
    if available > cap:
        pairs = pairs[np.sort(rng.choice(available, size=cap, replace=False))]
    xs, ys = [], []
    for e in members:
        ticks = pairs[pairs[:, 0] == e, 1]
        if len(ticks):
            obs, actions = episodes[e]
            xs.append(obs[ticks])
            ys.append(_chunk_targets(actions, ticks, chunk_size))
    obs_dim = episodes[0][0].shape[1]
    out_dim = chunk_size * episodes[0][1].shape[1]
    x = np.concatenate(xs).astype(np.float32) if xs else np.zeros((0, obs_dim), np.float32)
    y = np.concatenate(ys).astype(np.float32) if ys else np.zeros((0, out_dim), np.float32)
    finite = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    return x[finite], y[finite], available


def train_vector_policy(
    episodes: list[dict[str, Any]],
    obs_layout: list[dict[str, Any]],
    config: VectorTrainConfig,
) -> tuple[VectorPolicy, dict[str, Any]]:
    """Train a `VectorPolicy` on episodes `{obs: (T, obs_dim), actions: (T, act_dim)}`.

    - Target for tick t is `actions[min(t + k, T - 1)]` for `k < chunk_size`;
      the loss is mean squared error in z-scored action units.
    - Whole episodes are held out for validation (10%, at least one) when there
      are at least five; otherwise the validation metrics are `None`.
    - Rows with a non-finite value are dropped.
    - `config.state_input == "start"`: every row of an episode reads that
      episode's first observation, with the row's own phase.
    - `config.command_table`: the mean command of the training episodes at each
      tick is subtracted from every target (validation targets too) and kept on
      the policy, which adds it back when it predicts.
    """
    if not episodes:
        raise ValueError("At least one training episode is required")
    arrays: list[tuple[np.ndarray, np.ndarray]] = []
    obs_dim = act_dim = None
    for episode in episodes:
        obs, actions = _episode_arrays(episode, obs_dim, act_dim)
        obs_dim, act_dim = obs.shape[1], actions.shape[1]
        arrays.append((obs, actions))
    assert obs_dim is not None and act_dim is not None
    if act_dim < 1:
        raise ValueError("The scene has no actuators to command")
    phase_at = phase_index(normalize_layout(obs_layout, obs_dim))
    if config.state_input == "start":
        arrays = [(hold_start(obs, phase_at), actions) for obs, actions in arrays]

    split_rng = np.random.default_rng([config.seed, 2])
    order = split_rng.permutation(len(arrays))
    val_count = max(1, int(round(0.1 * len(arrays)))) if len(arrays) >= 5 else 0
    val_members = sorted(int(i) for i in order[:val_count])
    train_members = sorted(int(i) for i in order[val_count:])

    y_table = None
    if config.command_table:
        y_table = command_table(arrays, train_members)
        last = len(y_table) - 1
        arrays = [(obs, actions - y_table[np.minimum(np.arange(len(actions)), last)]) for obs, actions in arrays]

    cap = sample_cap(config, obs_dim, act_dim)
    val_cap = max(1, cap // 10) if val_members else 0
    x_val, y_val, val_available = (
        _gather(arrays, val_members, config.chunk_size, val_cap, split_rng) if val_members
        else (np.zeros((0, obs_dim), np.float32), np.zeros((0, config.chunk_size * act_dim), np.float32), 0)
    )
    x_train, y_train, train_available = _gather(arrays, train_members, config.chunk_size, max(1, cap - len(x_val)), split_rng)
    n = len(x_train)
    if n == 0:
        raise ValueError("No finite training samples were found in the episodes")

    policy = VectorPolicy(obs_dim, act_dim, config, obs_layout, rng=np.random.default_rng(config.seed))
    policy.y_table = y_table
    x_sd = x_train.std(axis=0)
    policy.x_mean = x_train.mean(axis=0).astype(np.float32)
    policy.x_std = np.maximum(x_sd, config.x_std_floor).astype(np.float32)
    dead_features = int(np.sum((x_sd < config.x_std_floor) & (policy.x_mask > 0)))
    y_sd = y_train.std(axis=0)
    policy.y_mean = y_train.mean(axis=0).astype(np.float32)
    policy.y_std = np.where(y_sd >= 1e-6, y_sd, 1.0).astype(np.float32)

    xn = policy.normalize(x_train)
    yn = ((y_train - policy.y_mean) / policy.y_std).astype(np.float32)
    noise_mask = state_noise_mask(policy.obs_layout, obs_dim, policy.x_mask)

    rng = np.random.default_rng(config.seed)
    batch = min(config.batch_size, n)
    total_steps = max(1, config.epochs * math.ceil(n / batch))
    m = {k: np.zeros_like(v) for k, v in policy.params.items()}
    v = {k: np.zeros_like(v) for k, v in policy.params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    final_train_loss = 0.0
    p = policy.params
    for _ in range(config.epochs):
        order = rng.permutation(n)
        epoch_loss, batches = 0.0, 0
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            xb = xn[idx]
            if config.obs_noise_std > 0:
                xb = xb + rng.normal(0.0, config.obs_noise_std, xb.shape).astype(np.float32) * noise_mask
            out, cache = policy.forward(xb)
            diff = out - yn[idx]
            epoch_loss += float(np.mean(diff * diff))
            batches += 1

            d_out = (2.0 / diff.size) * diff
            grads: dict[str, np.ndarray] = {"W_out": cache["h"].T @ d_out, "b_out": d_out.sum(axis=0)}
            dh = d_out @ p["W_out"].T
            for i in range(config.num_blocks - 1, -1, -1):
                h_in, z1, a1, z_sum = cache["blocks"][i]
                dz_sum = dh * _gelu_grad(z_sum)
                grads[f"W{i}_2"] = a1.T @ dz_sum
                grads[f"b{i}_2"] = dz_sum.sum(axis=0)
                dz1 = (dz_sum @ p[f"W{i}_2"].T) * _gelu_grad(z1)
                grads[f"W{i}_1"] = h_in.T @ dz1
                grads[f"b{i}_1"] = dz1.sum(axis=0)
                dh = dz_sum + dz1 @ p[f"W{i}_1"].T
            dz0 = dh * _gelu_grad(cache["z0"])
            grads["W_in"] = cache["x"].T @ dz0
            grads["b_in"] = dz0.sum(axis=0)

            step += 1
            lr = config.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
            bc1, bc2 = 1.0 - beta1 ** step, 1.0 - beta2 ** step
            for name, g in grads.items():
                gnorm = float(np.linalg.norm(g))
                if gnorm > 5.0:
                    g = g * (5.0 / gnorm)
                m[name] = beta1 * m[name] + (1.0 - beta1) * g
                v[name] = beta2 * v[name] + (1.0 - beta2) * (g * g)
                if name.startswith("W") and config.weight_decay > 0:
                    p[name] *= np.float32(1.0 - lr * config.weight_decay)
                p[name] -= (lr * (m[name] / bc1) / (np.sqrt(v[name] / bc2) + eps)).astype(np.float32)
        final_train_loss = epoch_loss / max(1, batches)

    val_rmse = None
    if len(x_val):
        out, _ = policy.forward(policy.normalize(x_val))
        val_rmse = float(np.sqrt(np.mean((out - (y_val - policy.y_mean) / policy.y_std) ** 2)))
    if not all(np.isfinite(arr).all() for arr in policy.params.values()) or not math.isfinite(final_train_loss):
        raise ValueError("Student training diverged (non-finite weights). Lower the learning rate.")

    metrics = {
        "samples": int(n + len(x_val)),
        "train_samples": int(n),
        "val_samples": int(len(x_val)),
        "samples_available": int(train_available + val_available),
        "val_split": "episode" if val_members else None,
        "val_episodes": len(val_members),
        "gradient_updates": int(step),
        "parameters": int(sum(arr.size for arr in policy.params.values())),
        "final_train_loss": round(final_train_loss, 6),
        "val_action_rmse_norm": None if val_rmse is None else round(val_rmse, 5),
        "dead_features": dead_features,
        "obs_segments_used": list(policy.segments_used),
        "policy_sha256": policy.weight_sha256(),
    }
    return policy, metrics


def save_vector_checkpoint(folder: Path, policy: VectorPolicy, metadata: dict[str, Any]) -> Path:
    """Write `policy.json` and `weights.npz` in the layout `vector_policy_runtime` reads."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / runtime.WEIGHTS_FILE, **{k: np.ascontiguousarray(a, dtype=np.float32) for k, a in policy.arrays().items()})
    manifest = {
        **metadata,
        **policy.manifest(),
        "config": policy.config.model_dump(),
        "obs_layout": policy.obs_layout,
        "obs_segments_used": list(policy.segments_used),
        "policy_sha256": policy.weight_sha256(),
    }
    temporary = folder / (runtime.POLICY_FILE + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(folder / runtime.POLICY_FILE)
    return folder


def load_vector_checkpoint(folder: Path) -> tuple[VectorPolicy, dict[str, Any]]:
    """Load a checkpoint, checking its format, array shapes and `policy_sha256`."""
    folder = Path(folder)
    try:
        loaded = runtime.load_policy(folder)
    except runtime.PolicyFormatError as exc:
        raise ValueError(f"Not a valid vector policy checkpoint: {exc}") from None
    manifest = loaded.meta
    config = VectorTrainConfig.model_validate(manifest.get("config") or {
        key: manifest[key] for key in ("hidden_dim", "num_blocks", "chunk_size", "execute_steps")
    })
    if (config.hidden_dim, config.num_blocks, config.chunk_size, config.execute_steps) != (
        loaded.hidden_dim, loaded.num_blocks, loaded.chunk_size, loaded.execute_steps,
    ):
        raise ValueError("Checkpoint config does not match its declared network shape")
    layout = manifest.get("obs_layout") or [{"name": "phase", "start": 0, "size": loaded.obs_dim}]
    policy = VectorPolicy(loaded.obs_dim, loaded.act_dim, config, layout)
    for key in list(policy.params):
        policy.params[key] = loaded.weights[key].copy()
    policy.x_mean = loaded.weights["_x_mean"].copy()
    policy.x_std = loaded.weights["_x_std"].copy()
    policy.x_mask = loaded.weights["_x_mask"].copy()
    policy.y_mean = loaded.weights["_y_mean"].copy()
    policy.y_std = loaded.weights["_y_std"].copy()
    policy.y_table = None if loaded.table is None else loaded.table.copy()
    if (loaded.state_input, loaded.table is not None) != (config.state_input, config.command_table):
        raise ValueError("Checkpoint config does not match its declared state input and command table")
    if manifest.get("obs_segments_used") is not None:
        policy.segments_used = [str(name) for name in manifest["obs_segments_used"]]
    expected = manifest.get("policy_sha256")
    actual = policy.weight_sha256()
    if expected != actual:
        raise ValueError("Checkpoint weights do not match the recorded policy_sha256")
    return policy, dict(manifest)


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array, dtype=np.float32), allow_pickle=False)
    return buffer.getvalue()


def dataset_zip(episodes: list[dict[str, Any]], meta: dict[str, Any]) -> tuple[bytes, str]:
    """Archive training episodes as `robot-harness-vector-v1` and return `(zip bytes, sha256)`.

    The hash covers the canonical content (the index JSON and the raw float32
    arrays with their shapes), not the zip container, so it does not depend on
    compression. Zip members carry a fixed timestamp, so two builds of the same
    content also produce the same bytes.

    Each episode needs `obs` and `actions`; `source` (`demo` or `relabel`) and
    `seed` are recorded when present.
    """
    index: list[dict[str, Any]] = []
    members: list[tuple[str, bytes]] = []
    hasher = hashlib.sha256()
    for i, episode in enumerate(episodes):
        obs, actions = _episode_arrays(episode, None, None)
        entry = {
            "index": i,
            "source": str(episode.get("source", "demo")),
            "seed": None if episode.get("seed") is None else int(episode["seed"]),
            "ticks": int(len(obs)),
            "obs": f"episodes/{i:05d}/obs.npy",
            "actions": f"episodes/{i:05d}/actions.npy",
        }
        index.append(entry)
        members.append((entry["obs"], _npy_bytes(obs)))
        members.append((entry["actions"], _npy_bytes(actions)))
    document = {
        "format": DATASET_FORMAT,
        "observation": "privileged simulator state per control tick (no cameras)",
        "action": "absolute actuator commands (data.ctrl) per control tick",
        "meta": meta,
        "episodes": index,
    }
    document_bytes = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    hasher.update(document_bytes)
    for episode in episodes:
        for key in ("obs", "actions"):
            array = np.ascontiguousarray(episode[key], dtype=np.float32)
            hasher.update(json.dumps(list(array.shape)).encode("utf-8"))
            hasher.update(array.tobytes())

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, payload in [("dataset.json", document_bytes), *members]:
            info = zipfile.ZipInfo(name, date_time=_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, payload)
    return buffer.getvalue(), hasher.hexdigest()


def dataset_digest(path: Path) -> str:
    """Take the content hash of `dataset_zip` again from a saved archive."""
    hasher = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        document = archive.read("dataset.json")
        hasher.update(document)
        for entry in json.loads(document)["episodes"]:
            for key in ("obs", "actions"):
                array = np.load(io.BytesIO(archive.read(entry[key])), allow_pickle=False)
                hasher.update(json.dumps(list(array.shape)).encode("utf-8"))
                hasher.update(np.ascontiguousarray(array, dtype=np.float32).tobytes())
    return hasher.hexdigest()
