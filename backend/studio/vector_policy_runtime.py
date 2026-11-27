"""Inference-only runtime for code-scene student policies (NumPy only).

The rollout sandbox loads a checkpoint with this module and asks it for
action chunks. It deliberately imports nothing from `studio`, so it works both
as `studio.vector_policy_runtime` on the host and as a plain top-level module
inside the sandbox subprocess.

Checkpoint folder:

- `policy.json`: `{format: "robot-harness-vector-policy-v1", obs_dim, act_dim,
  chunk_size, execute_steps, hidden_dim, num_blocks, action_space: "ctrl_abs",
  x_clip: 8.0}`. Extra keys are kept in `RuntimePolicy.meta` and ignored.
- `weights.npz` keys: `W_in, b_in, W{i}_1, b{i}_1, W{i}_2, b{i}_2, W_out,
  b_out, _x_mean, _x_std, _x_mask, _y_mean, _y_std` for `i < num_blocks`.
  Other arrays are ignored, except `_y_table` (below).

Two optional parts, both off when their `policy.json` key is absent:

- `state_input: "start"`. The policy reads the state of the episode's first
  tick for the whole episode, with the current time phase. The first
  observation it is given, an observation at phase 0 and any observation whose
  phase is lower than the one before start a new episode. `phase_index` (default 0) is the phase's
  position in the observation.
- `command_table_ticks: T`, with a `_y_table` array of shape `(T, act_dim)`:
  one command per control tick, to which the network output is added. The
  tick is `round(phase * T)`, and ticks past the end use the last row.

Math (float32 throughout):

    x   = clip((obs - _x_mean) / _x_std, -x_clip, +x_clip) * _x_mask
    h   = gelu(x @ W_in + b_in)
    h   = gelu(h + (gelu(h @ W{i}_1 + b{i}_1) @ W{i}_2 + b{i}_2))   for each block
    out = (h @ W_out + b_out) * _y_std + _y_mean
    out[k] += _y_table[min(tick + k, T - 1)]                       with a command table

`out` is reshaped step-major to `(chunk_size, act_dim)`: row k is the absolute
`data.ctrl` command for k ticks ahead. `gelu` is the tanh approximation used by
`student_policy.py`.

Loading checks the format and every array shape and raises
`PolicyFormatError` on a mismatch. It does not reject non-finite weights: a
checkpoint that outputs NaN loads, and the rollout that uses it fails its
stability check.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

POLICY_FORMAT = "robot-harness-vector-policy-v1"
ACTION_SPACE = "ctrl_abs"
POLICY_FILE = "policy.json"
WEIGHTS_FILE = "weights.npz"
STATE_INPUTS = ("current", "start")
TABLE_KEY = "_y_table"
MAX_TABLE_TICKS = 100_000

# Sanity bounds on what a checkpoint may declare. They are far above anything
# the trainer produces and only stop a malformed file from allocating a huge
# network; the rollout runner applies its own, tighter obs and action limits.
MAX_OBS_DIM = 4096
MAX_ACT_DIM = 256
MAX_CHUNK_SIZE = 64
MAX_HIDDEN_DIM = 4096
MAX_BLOCKS = 16

_GELU_C = math.sqrt(2.0 / math.pi)
_INT_FIELDS = (
    ("obs_dim", MAX_OBS_DIM),
    ("act_dim", MAX_ACT_DIM),
    ("chunk_size", MAX_CHUNK_SIZE),
    ("hidden_dim", MAX_HIDDEN_DIM),
    ("num_blocks", MAX_BLOCKS),
)


class PolicyFormatError(ValueError):
    """The checkpoint is missing, malformed, or does not match its declared shapes."""


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(_GELU_C * (x + 0.044715 * (x ** 3))))


def weight_keys(num_blocks: int) -> list[str]:
    """The `weights.npz` array names a checkpoint with `num_blocks` blocks must contain."""
    keys = ["W_in", "b_in"]
    for i in range(num_blocks):
        keys += [f"W{i}_1", f"b{i}_1", f"W{i}_2", f"b{i}_2"]
    return keys + ["W_out", "b_out", "_x_mean", "_x_std", "_x_mask", "_y_mean", "_y_std"]


def _positive_int(meta: Mapping[str, Any], key: str, upper: int) -> int:
    value = meta.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= upper:
        raise PolicyFormatError(f"policy.json `{key}` must be an integer from 1 to {upper}, got {value!r}")
    return value


class StartMemory:
    """Holds the first observation of an episode for a policy with `state_input: "start"`.

    `apply(obs)` returns that first observation with the current phase put in.
    A new episode starts at the first call, at phase 0 and whenever the phase
    goes down.
    """

    def __init__(self, phase_index: int = 0):
        self.phase_index = int(phase_index)
        self.start: np.ndarray | None = None
        self.last_phase = math.inf

    def apply(self, obs: np.ndarray) -> np.ndarray:
        phase = float(obs[self.phase_index])
        if self.start is None or phase <= 0.0 or not phase >= self.last_phase:
            self.start = np.array(obs, dtype=np.float32, copy=True)
        self.last_phase = phase
        held = self.start.copy()
        held[self.phase_index] = obs[self.phase_index]
        return held


def table_rows(table: np.ndarray, phase: float, chunk_size: int) -> np.ndarray:
    """Rows of a per-tick command table for the `chunk_size` ticks starting at `phase`: `(chunk_size, act_dim)`."""
    ticks = len(table)
    tick = int(round(phase * ticks)) if math.isfinite(phase) else 0
    return table[np.clip(tick + np.arange(chunk_size), 0, ticks - 1)]


class RuntimePolicy:
    """A loaded checkpoint. `predict_chunk(obs)` returns `(chunk_size, act_dim)` float32."""

    def __init__(self, meta: Mapping[str, Any], weights: Mapping[str, Any]):
        if not isinstance(meta, Mapping):
            raise PolicyFormatError("policy.json must contain a JSON object")
        if meta.get("format") != POLICY_FORMAT:
            raise PolicyFormatError(f"policy.json `format` must be {POLICY_FORMAT!r}, got {meta.get('format')!r}")
        if meta.get("action_space") != ACTION_SPACE:
            raise PolicyFormatError(f"policy.json `action_space` must be {ACTION_SPACE!r}, got {meta.get('action_space')!r}")
        dims = {key: _positive_int(meta, key, upper) for key, upper in _INT_FIELDS}
        self.obs_dim: int = dims["obs_dim"]
        self.act_dim: int = dims["act_dim"]
        self.chunk_size: int = dims["chunk_size"]
        self.hidden_dim: int = dims["hidden_dim"]
        self.num_blocks: int = dims["num_blocks"]
        self.execute_steps: int = _positive_int(meta, "execute_steps", self.chunk_size)
        x_clip = meta.get("x_clip")
        if isinstance(x_clip, bool) or not isinstance(x_clip, (int, float)) or not math.isfinite(x_clip) or x_clip <= 0:
            raise PolicyFormatError(f"policy.json `x_clip` must be a positive finite number, got {x_clip!r}")
        self.x_clip: float = float(x_clip)
        self.action_space: str = ACTION_SPACE
        self.meta: dict[str, Any] = dict(meta)
        self.state_input: str = meta.get("state_input", "current")
        if self.state_input not in STATE_INPUTS:
            raise PolicyFormatError(f"policy.json `state_input` must be one of {STATE_INPUTS}, got {self.state_input!r}")
        phase_index = meta.get("phase_index", 0)
        if isinstance(phase_index, bool) or not isinstance(phase_index, int) or not 0 <= phase_index < self.obs_dim:
            raise PolicyFormatError(f"policy.json `phase_index` must be an observation index, got {phase_index!r}")
        self.phase_index: int = phase_index
        self.memory = StartMemory(phase_index) if self.state_input == "start" else None
        self.table: np.ndarray | None = None
        if meta.get("command_table_ticks") is not None:
            ticks = _positive_int(meta, "command_table_ticks", MAX_TABLE_TICKS)
            try:
                table = np.asarray(weights[TABLE_KEY]) if TABLE_KEY in weights else None
            except Exception as exc:
                raise PolicyFormatError(f"weights.npz `{TABLE_KEY}` could not be read: {exc}") from exc
            if table is None:
                raise PolicyFormatError(f"weights.npz is missing `{TABLE_KEY}`, which `command_table_ticks` asks for")
            if table.dtype.kind not in "fiu" or table.shape != (ticks, self.act_dim):
                raise PolicyFormatError(f"weights.npz `{TABLE_KEY}` must be numeric with shape {(ticks, self.act_dim)}, got {table.shape}")
            self.table = np.ascontiguousarray(table, dtype=np.float32)

        h, out_dim = self.hidden_dim, self.chunk_size * self.act_dim
        shapes: dict[str, tuple[int, ...]] = {
            "W_in": (self.obs_dim, h), "b_in": (h,),
            "W_out": (h, out_dim), "b_out": (out_dim,),
            "_x_mean": (self.obs_dim,), "_x_std": (self.obs_dim,), "_x_mask": (self.obs_dim,),
            "_y_mean": (out_dim,), "_y_std": (out_dim,),
        }
        for i in range(self.num_blocks):
            shapes.update({f"W{i}_1": (h, h), f"b{i}_1": (h,), f"W{i}_2": (h, h), f"b{i}_2": (h,)})

        self.weights: dict[str, np.ndarray] = {}
        for key in weight_keys(self.num_blocks):
            if key not in weights:
                raise PolicyFormatError(f"weights.npz is missing `{key}`")
            try:
                array = np.asarray(weights[key])
            except Exception as exc:  # a pickled or corrupt member
                raise PolicyFormatError(f"weights.npz `{key}` could not be read: {exc}") from exc
            if array.dtype.kind not in "fiu":
                raise PolicyFormatError(f"weights.npz `{key}` must be numeric, got dtype {array.dtype}")
            if array.shape != shapes[key]:
                raise PolicyFormatError(f"weights.npz `{key}` has shape {array.shape}, expected {shapes[key]}")
            self.weights[key] = np.ascontiguousarray(array, dtype=np.float32)

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """Scaled, clipped and masked network input for `obs` of shape `(..., obs_dim)`."""
        w = self.weights
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            x = (np.asarray(obs, dtype=np.float32) - w["_x_mean"]) / w["_x_std"]
            return (np.clip(x, -self.x_clip, self.x_clip) * w["_x_mask"]).astype(np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Network output in normalized units for inputs `x` of shape `(n, obs_dim)`."""
        w = self.weights
        with np.errstate(invalid="ignore", over="ignore"):
            h = _gelu(x @ w["W_in"] + w["b_in"])
            for i in range(self.num_blocks):
                # Same operation order as student_policy.py, so float32 results match the trainer's.
                a1 = _gelu(h @ w[f"W{i}_1"] + w[f"b{i}_1"])
                z2 = a1 @ w[f"W{i}_2"] + w[f"b{i}_2"]
                h = _gelu(h + z2)
            return h @ w["W_out"] + w["b_out"]

    def predict_chunk(self, obs: np.ndarray) -> np.ndarray:
        """Predict the next `chunk_size` absolute commands from one observation.

        `obs` has shape `(obs_dim,)`. Returns float32 of shape
        `(chunk_size, act_dim)`, step-major. The result is not clipped to the
        actuator range and may be non-finite; the caller handles both.

        With `state_input: "start"` the calls must follow the order of the
        episode's ticks, because the first one fixes the state the policy reads.
        """
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (self.obs_dim,):
            raise ValueError(f"observation has shape {obs.shape}, expected ({self.obs_dim},)")
        phase = float(obs[self.phase_index])
        if self.memory is not None:
            obs = self.memory.apply(obs)
        out = self.forward(self.normalize(obs[None]))[0]
        with np.errstate(invalid="ignore", over="ignore"):
            out = out * self.weights["_y_std"] + self.weights["_y_mean"]
            out = out.astype(np.float32).reshape(self.chunk_size, self.act_dim)
            if self.table is not None:
                out = out + table_rows(self.table, phase, self.chunk_size)
        return out


def load_policy_bytes(policy_json: bytes | str, weights_npz: bytes) -> RuntimePolicy:
    """Build a `RuntimePolicy` from the contents of `policy.json` and `weights.npz`."""
    try:
        meta = json.loads(policy_json)
    except (ValueError, TypeError) as exc:
        raise PolicyFormatError(f"policy.json is not valid JSON: {exc}") from exc
    try:
        with np.load(io.BytesIO(weights_npz), allow_pickle=False) as archive:
            weights = {key: archive[key] for key in archive.files}
    except PolicyFormatError:
        raise
    except Exception as exc:
        raise PolicyFormatError(f"weights.npz could not be read: {exc}") from exc
    return RuntimePolicy(meta, weights)


def load_policy(folder: Path) -> RuntimePolicy:
    """Load the checkpoint in `folder` (`policy.json` and `weights.npz`)."""
    folder = Path(folder)
    try:
        policy_json = (folder / POLICY_FILE).read_bytes()
        weights_npz = (folder / WEIGHTS_FILE).read_bytes()
    except OSError as exc:
        raise PolicyFormatError(f"checkpoint in {folder} could not be read: {exc}") from exc
    return load_policy_bytes(policy_json, weights_npz)
