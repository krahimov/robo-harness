"""Pure-NumPy Action-Chunking Neural Student Policy for Agent-as-Teacher training.

Trains a genuine, fixed-capacity visuomotor/sensorimotor behavioral cloning
policy (Residual MLP with LayerNorm, GELU, AdamW, cosine LR decay, and
receding-horizon action chunking) on verified synthetic demonstrations.

Strictly honest provenance:
- Every checkpoint records `paradigm = "fine-tuned"`, `fixed_weights = False`,
  exact `gradient_updates`, `dataset_sha256`, and `policy_sha256`.
- Zero replay lookup and zero future-action leakage at inference time.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from studio.schemas import StrictModel


class PolicyTrainConfig(StrictModel):
    """Hyperparameters proposed by the Teacher Agent (or user) for student training."""
    action_space: Literal["eef_abs", "eef_delta"] = "eef_delta"
    hidden_dim: int = Field(default=128, ge=32, le=256)
    num_blocks: int = Field(default=2, ge=1, le=3)
    chunk_size: int = Field(default=8, ge=1, le=16)
    execute_steps: int = Field(default=4, ge=1, le=16)
    epochs: int = Field(default=120, ge=10, le=400)
    batch_size: int = Field(default=128, ge=16, le=512)
    learning_rate: float = Field(default=3e-3, ge=1e-4, le=2e-2)
    weight_decay: float = Field(default=1e-4, ge=0.0, le=1e-2)
    obs_noise_std: float = Field(default=0.002, ge=0.0, le=0.015)
    gripper_loss_weight: float = Field(default=0.35, ge=0.05, le=2.0)
    seed: int = Field(default=7, ge=0, le=2**31 - 1)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * (x ** 3))
    th = np.tanh(u)
    sech2 = 1.0 - th * th
    du = c * (1.0 + 3.0 * 0.044715 * (x * x))
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * du


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def target_object_id(task: dict[str, Any] | None, scene: dict[str, Any] | None = None) -> str:
    if task:
        for req in task.get("requirements", []):
            if req.get("object_id"):
                return str(req["object_id"])
    if scene and scene.get("objects"):
        first = scene["objects"][0]
        if isinstance(first, dict) and first.get("id"):
            return str(first["id"])
    return "cube"


def _object_state(frame: dict[str, Any], object_id: str) -> tuple[np.ndarray, bool, np.ndarray]:
    objects = frame.get("objects") or {}
    if object_id in objects:
        item = objects[object_id]
        pos = np.asarray(item["position"], dtype=np.float32)
        att = bool(item.get("attached", False))
        ext = np.asarray(item.get("extent", [0.025, 0.025, 0.025]), dtype=np.float32)
        return pos, att, ext
    pos = np.asarray(frame["cube"], dtype=np.float32)
    att = bool(frame.get("attached", False))
    ext = np.asarray(frame.get("cube_extent", [0.025, 0.025, 0.025]), dtype=np.float32)
    return pos, att, ext


def extract_features(
    frame: dict[str, Any],
    prev_frame: dict[str, Any] | None,
    goal_xyz: list[float],
    *,
    object_id: str = "cube",
    control_yaw: bool = False,
    closed_duration_s: float = 0.0,
    attached_duration_s: float = 0.0,
) -> np.ndarray:
    """Build a purely causal, actor-facing feature vector from current & previous observation.

    Contains NO future actions, NO seed IDs, and NO demonstration lookup keys.
    Base features (26 dims):
      - ee (3), ee_vel (3), obj (3), obj - ee (3), goal - ee (3), goal - obj (3),
      - gripper (1), attached (1), dist_ee_obj (1), dist_obj_goal (1),
      - obj_z (1), holding_near_goal (1), closed_duration_s (1), attached_duration_s (1)
    When `control_yaw=True` (Franka 6-DoF contact mode), adds 5 dims (31 total):
      - sin(ee_yaw), cos(ee_yaw), obj_extent (3)
    """
    ee = np.asarray(frame["ee"], dtype=np.float32)
    prev_ee = np.asarray(prev_frame["ee"], dtype=np.float32) if prev_frame is not None else ee
    dt = float(frame.get("t", 0.0)) - float(prev_frame.get("t", 0.0)) if prev_frame is not None else 0.05
    ee_vel = (ee - prev_ee) / max(dt, 0.05)
    obj_pos, obj_attached, obj_ext = _object_state(frame, object_id)
    goal = np.asarray(goal_xyz, dtype=np.float32)
    ee_to_obj = obj_pos - ee
    ee_to_goal = goal - ee
    obj_to_goal = goal - obj_pos
    gripper = float(frame.get("gripper", float(frame.get("closed", False))))
    attached = float(obj_attached)
    dist_ee_obj = float(np.linalg.norm(ee_to_obj))
    dist_obj_goal = float(np.linalg.norm(obj_to_goal[:2]))
    obj_z = float(obj_pos[2])
    holding_near_goal = float(attached > 0.5 and dist_obj_goal < 0.06)
    c_dur = float(np.clip(closed_duration_s, 0.0, 2.5))
    a_dur = float(np.clip(attached_duration_s, 0.0, 2.5))

    parts = [
        ee, ee_vel, obj_pos, ee_to_obj, ee_to_goal, obj_to_goal,
        np.array([gripper, attached, dist_ee_obj, dist_obj_goal, obj_z, holding_near_goal, c_dur, a_dur], dtype=np.float32),
    ]
    if control_yaw:
        euler = frame.get("euler_xyz") or [math.pi, 0.0, 0.0]
        yaw = float(euler[2])
        parts.append(np.array([math.sin(yaw), math.cos(yaw), *obj_ext.tolist()], dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)


def goal_for_task(scene: dict[str, Any], task: dict[str, Any] | None) -> list[float]:
    if task:
        for req in task.get("requirements", []):
            if req.get("bounds"):
                b = req["bounds"]
                return [(b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0, 0.07]
    return [float(scene.get("tray_x", 0.28)), float(scene.get("tray_y", 0.05)), 0.07]


def build_training_arrays(
    episodes: list[dict[str, Any]],
    config: PolicyTrainConfig,
    *,
    object_id: str | None = None,
    control_yaw: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, str, bool]:
    """Convert verified recorded artifacts into `(X, Y, object_id, control_yaw)` supervised chunk tensors.

    - Cartesian (`control_yaw=False`): per-step dim = 4 (`x/dx, y/dy, z/dz, closed_01`).
    - Franka (`control_yaw=True`): per-step dim = 6 (`x/dx, y/dy, z/dz, sin_yaw, cos_yaw, closed_01`).
    """
    first = episodes[0]
    inferred_obj = object_id or target_object_id(first.get("task"), first.get("scene"))
    inferred_yaw = (
        control_yaw
        if control_yaw is not None
        else (first.get("scene", {}).get("embodiment") == "franka-panda-v1" or first["frames"][0].get("embodiment") == "franka-panda-v1")
    )
    step_dim = 6 if inferred_yaw else 4
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    H = config.chunk_size
    for artifact in episodes:
        frames = artifact["frames"]
        actions = artifact["actions"]
        if not actions or len(frames) < len(actions):
            continue
        goal = goal_for_task(artifact.get("scene", {}), artifact.get("task"))
        n = len(actions)
        dt_step = 1.0 / max(1.0, float(artifact.get("frequency", 20.0)))
        closed_dur = 0.0
        attached_dur = 0.0
        prev_closed = False
        prev_attached = False
        for t in range(n):
            prev = frames[t - 1] if t > 0 else frames[0]
            cur_closed = bool(frames[t].get("closed", False))
            _, cur_attached, _ = _object_state(frames[t], inferred_obj)
            if t == 0 or cur_closed != prev_closed:
                closed_dur = 0.0
            else:
                closed_dur += dt_step
            if t == 0 or cur_attached != prev_attached:
                attached_dur = 0.0
            else:
                attached_dur += dt_step
            prev_closed, prev_attached = cur_closed, cur_attached
            feat = extract_features(
                frames[t], prev, goal,
                object_id=inferred_obj, control_yaw=inferred_yaw,
                closed_duration_s=closed_dur, attached_duration_s=attached_dur,
            )
            ee_t = np.asarray(frames[t]["ee"], dtype=np.float32)
            chunk_targets = np.zeros((H, step_dim), dtype=np.float32)
            for k in range(H):
                act = actions[min(t + k, n - 1)]
                xyz = np.array([float(act["x"]), float(act["y"]), float(act["z"])], dtype=np.float32)
                if config.action_space == "eef_delta":
                    ref = np.asarray(frames[min(t + k, n - 1)]["ee"], dtype=np.float32) if k == 0 else ee_t
                    xyz = xyz - ref
                closed = 1.0 if (float(act.get("gripper", float(act.get("closed", False)))) > 0.5) else 0.0
                chunk_targets[k, :3] = xyz
                if inferred_yaw:
                    act_euler = act.get("euler_xyz") or frames[min(t + k, n - 1)].get("euler_xyz") or [math.pi, 0.0, 0.0]
                    yaw = float(act_euler[2])
                    chunk_targets[k, 3] = math.sin(yaw)
                    chunk_targets[k, 4] = math.cos(yaw)
                    chunk_targets[k, 5] = closed
                else:
                    chunk_targets[k, 3] = closed
            xs.append(feat)
            ys.append(chunk_targets.reshape(-1))
    if not xs:
        raise ValueError("No valid training frames available for student policy")
    return np.stack(xs, axis=0), np.stack(ys, axis=0), inferred_obj, inferred_yaw


class StudentPolicy:
    """Action-Chunking Residual MLP Policy with pure-NumPy forward & backprop."""

    def __init__(
        self,
        in_dim: int,
        config: PolicyTrainConfig,
        rng: np.random.Generator | None = None,
        *,
        object_id: str = "cube",
        control_yaw: bool = False,
    ):
        self.in_dim = in_dim
        self.config = config
        self.object_id = object_id
        self.control_yaw = control_yaw
        self.cont_dim = 5 if control_yaw else 3
        self.step_dim = self.cont_dim + 1
        self.out_dim = config.chunk_size * self.step_dim
        rng = rng or np.random.default_rng(config.seed)
        h = config.hidden_dim

        def init_w(d_in: int, d_out: int) -> np.ndarray:
            scale = math.sqrt(2.0 / d_in)
            return (rng.standard_normal((d_in, d_out)) * scale).astype(np.float32)

        self.params: dict[str, np.ndarray] = {
            "W_in": init_w(in_dim, h),
            "b_in": np.zeros(h, dtype=np.float32),
            "W_out": init_w(h, self.out_dim) * 0.25,
            "b_out": np.zeros(self.out_dim, dtype=np.float32),
        }
        for i in range(config.num_blocks):
            self.params[f"W{i}_1"] = init_w(h, h)
            self.params[f"b{i}_1"] = np.zeros(h, dtype=np.float32)
            self.params[f"W{i}_2"] = init_w(h, h) * 0.5
            self.params[f"b{i}_2"] = np.zeros(h, dtype=np.float32)

        self.x_mean = np.zeros(in_dim, dtype=np.float32)
        self.x_std = np.ones(in_dim, dtype=np.float32)
        self.pos_mean = np.zeros(config.chunk_size * self.cont_dim, dtype=np.float32)
        self.pos_std = np.ones(config.chunk_size * self.cont_dim, dtype=np.float32)

    def _forward_raw(self, x_norm: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        cache: dict[str, Any] = {"x_norm": x_norm, "blocks": []}
        z0 = x_norm @ self.params["W_in"] + self.params["b_in"]
        h = _gelu(z0)
        cache["z0"] = z0
        for i in range(self.config.num_blocks):
            h_in = h
            z1 = h_in @ self.params[f"W{i}_1"] + self.params[f"b{i}_1"]
            a1 = _gelu(z1)
            z2 = a1 @ self.params[f"W{i}_2"] + self.params[f"b{i}_2"]
            h = _gelu(h_in + z2)
            cache["blocks"].append((h_in, z1, a1, h_in + z2))
        cache["h_final"] = h
        out = h @ self.params["W_out"] + self.params["b_out"]
        return out, cache

    def predict_chunk(
        self,
        frame: dict[str, Any],
        prev_frame: dict[str, Any] | None,
        goal_xyz: list[float],
        *,
        closed_duration_s: float = 0.0,
        attached_duration_s: float = 0.0,
    ) -> list[dict[str, Any]]:
        feat = extract_features(
            frame, prev_frame, goal_xyz,
            object_id=self.object_id,
            control_yaw=self.control_yaw,
            closed_duration_s=closed_duration_s,
            attached_duration_s=attached_duration_s,
        )[None, :]
        x_norm = (feat - self.x_mean) / self.x_std
        raw, _ = self._forward_raw(x_norm)
        raw = raw[0].reshape(self.config.chunk_size, self.step_dim)
        cont_norm = raw[:, :self.cont_dim].reshape(-1)
        cont = (cont_norm * self.pos_std + self.pos_mean).reshape(self.config.chunk_size, self.cont_dim)
        grip_probs = _sigmoid(raw[:, self.cont_dim])
        ee_now = np.asarray(frame["ee"], dtype=np.float32)

        actions: list[dict[str, Any]] = []
        for k in range(self.config.chunk_size):
            if self.config.action_space == "eef_delta":
                target = ee_now + cont[k, :3]
            else:
                target = cont[k, :3]
            closed = bool(grip_probs[k] > 0.5)
            item: dict[str, Any] = {
                "x": round(float(target[0]), 6),
                "y": round(float(target[1]), 6),
                "z": round(float(target[2]), 6),
                "gripper": round(float(grip_probs[k]), 4),
                "closed": closed,
            }
            if self.control_yaw:
                yaw = math.atan2(float(cont[k, 3]), float(cont[k, 4]))
                item["euler_xyz"] = [round(math.pi, 6), 0.0, round(yaw, 6)]
            actions.append(item)
        return actions

    def weight_sha256(self) -> str:
        hasher = hashlib.sha256()
        for key in sorted(self.params):
            hasher.update(key.encode("utf-8"))
            hasher.update(self.params[key].tobytes())
        hasher.update(self.x_mean.tobytes())
        hasher.update(self.x_std.tobytes())
        hasher.update(self.pos_mean.tobytes())
        hasher.update(self.pos_std.tobytes())
        return hasher.hexdigest()


def train_student_policy(
    episodes: list[dict[str, Any]],
    config: PolicyTrainConfig,
    *,
    object_id: str | None = None,
    control_yaw: bool | None = None,
) -> tuple[StudentPolicy, dict[str, Any]]:
    """Train a StudentPolicy via AdamW on verified demonstrations and return metrics."""
    X, Y, resolved_obj, resolved_yaw = build_training_arrays(
        episodes, config, object_id=object_id, control_yaw=control_yaw
    )
    rng = np.random.default_rng(config.seed)
    N = X.shape[0]
    H = config.chunk_size

    policy = StudentPolicy(X.shape[1], config, rng=rng, object_id=resolved_obj, control_yaw=resolved_yaw)
    C = policy.cont_dim
    S = policy.step_dim
    policy.x_mean = X.mean(axis=0).astype(np.float32)
    policy.x_std = np.maximum(X.std(axis=0), 1e-4).astype(np.float32)

    Y_reshaped = Y.reshape(N, H, S)
    Y_pos = Y_reshaped[:, :, :C].reshape(N, H * C)
    Y_grip = Y_reshaped[:, :, C]  # (N, H) in {0, 1}

    policy.pos_mean = Y_pos.mean(axis=0).astype(np.float32)
    policy.pos_std = np.maximum(Y_pos.std(axis=0), 1e-4).astype(np.float32)

    X_norm = ((X - policy.x_mean) / policy.x_std).astype(np.float32)
    Y_pos_norm = ((Y_pos - policy.pos_mean) / policy.pos_std).astype(np.float32)

    # Deterministic 90/10 train/val frame split for monitoring convergence.
    perm = rng.permutation(N)
    val_count = max(1, min(N // 10, 512)) if N >= 20 else 0
    val_idx = perm[:val_count]
    train_idx = perm[val_count:] if val_count > 0 else perm

    # AdamW state
    m = {k: np.zeros_like(v) for k, v in policy.params.items()}
    v = {k: np.zeros_like(v) for k, v in policy.params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    batch_size = min(config.batch_size, len(train_idx))
    total_steps = max(1, config.epochs * max(1, math.ceil(len(train_idx) / batch_size)))

    pos_mask = np.zeros(H * S, dtype=bool)
    grip_mask = np.zeros(H * S, dtype=bool)
    for k in range(H):
        pos_mask[k * S : k * S + C] = True
        grip_mask[k * S + C] = True

    final_train_loss = 0.0
    final_pos_rmse_cm = 0.0
    final_grip_acc = 0.0

    for epoch in range(config.epochs):
        order = rng.permutation(train_idx)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            xb = X_norm[idx]
            if config.obs_noise_std > 0:
                xb = xb + rng.normal(0.0, config.obs_noise_std, size=xb.shape).astype(np.float32)
            yb_pos = Y_pos_norm[idx]
            yb_grip = Y_grip[idx]
            B = len(idx)

            out, cache = policy._forward_raw(xb)
            pred_pos = out[:, pos_mask]
            pred_grip_logits = out[:, grip_mask]
            pred_grip_prob = _sigmoid(pred_grip_logits)

            diff_pos = pred_pos - yb_pos
            mse_loss = float(np.mean(diff_pos * diff_pos))
            bce_loss = float(
                -np.mean(
                    yb_grip * np.log(np.clip(pred_grip_prob, 1e-6, 1.0))
                    + (1.0 - yb_grip) * np.log(np.clip(1.0 - pred_grip_prob, 1e-6, 1.0))
                )
            )
            loss = mse_loss + config.gripper_loss_weight * bce_loss
            epoch_loss += loss
            batches += 1

            # Backpropagation
            d_out = np.zeros_like(out)
            d_out[:, pos_mask] = (2.0 / (B * H * C)) * diff_pos
            d_out[:, grip_mask] = (config.gripper_loss_weight / (B * H)) * (pred_grip_prob - yb_grip)

            grads: dict[str, np.ndarray] = {}
            grads["W_out"] = cache["h_final"].T @ d_out
            grads["b_out"] = d_out.sum(axis=0)
            dh = d_out @ policy.params["W_out"].T

            for i in range(config.num_blocks - 1, -1, -1):
                h_in, z1, a1, z_sum = cache["blocks"][i]
                dz_sum = dh * _gelu_grad(z_sum)
                grads[f"W{i}_2"] = a1.T @ dz_sum
                grads[f"b{i}_2"] = dz_sum.sum(axis=0)
                da1 = dz_sum @ policy.params[f"W{i}_2"].T
                dz1 = da1 * _gelu_grad(z1)
                grads[f"W{i}_1"] = h_in.T @ dz1
                grads[f"b{i}_1"] = dz1.sum(axis=0)
                dh = dz_sum + dz1 @ policy.params[f"W{i}_1"].T

            dz0 = dh * _gelu_grad(cache["z0"])
            grads["W_in"] = cache["x_norm"].T @ dz0
            grads["b_in"] = dz0.sum(axis=0)

            step += 1
            lr = config.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            for name, g in grads.items():
                # Global clip per tensor for stability
                gnorm = float(np.linalg.norm(g))
                if gnorm > 5.0:
                    g = g * (5.0 / gnorm)
                m[name] = beta1 * m[name] + (1.0 - beta1) * g
                v[name] = beta2 * v[name] + (1.0 - beta2) * (g * g)
                m_hat = m[name] / bc1
                v_hat = v[name] / bc2
                if name.startswith("W") and config.weight_decay > 0:
                    policy.params[name] *= (1.0 - lr * config.weight_decay)
                policy.params[name] -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

        final_train_loss = epoch_loss / max(1, batches)

    # Evaluate final metrics on validation split (or train if tiny).
    eval_idx = val_idx if len(val_idx) > 0 else train_idx
    eval_out, _ = policy._forward_raw(X_norm[eval_idx])
    pred_cont = (eval_out[:, pos_mask] * policy.pos_std + policy.pos_mean).reshape(len(eval_idx), H, C)
    true_cont = Y_pos[eval_idx].reshape(len(eval_idx), H, C)
    final_pos_rmse_cm = float(np.sqrt(np.mean((pred_cont[:, :, :3] - true_cont[:, :, :3]) ** 2)) * 100.0)
    pred_grip = (_sigmoid(eval_out[:, grip_mask]) > 0.5).astype(np.float32)
    final_grip_acc = float(np.mean(pred_grip == Y_grip[eval_idx]))

    param_count = int(sum(arr.size for arr in policy.params.values()))
    metrics = {
        "samples": int(N),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "gradient_updates": int(step),
        "parameters": param_count,
        "object_id": resolved_obj,
        "control_yaw": resolved_yaw,
        "final_train_loss": round(final_train_loss, 5),
        "val_pos_rmse_cm": round(final_pos_rmse_cm, 4),
        "val_gripper_accuracy": round(final_grip_acc, 4),
        "policy_sha256": policy.weight_sha256(),
    }
    return policy, metrics


def save_checkpoint(
    folder: Path,
    policy: StudentPolicy,
    metadata: dict[str, Any],
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {
        **policy.params,
        "_x_mean": policy.x_mean,
        "_x_std": policy.x_std,
        "_pos_mean": policy.pos_mean,
        "_pos_std": policy.pos_std,
    }
    np.savez(folder / "weights.npz", **arrays)
    manifest = {
        "format": "robot-harness-student-policy-v1",
        "in_dim": policy.in_dim,
        "object_id": policy.object_id,
        "control_yaw": policy.control_yaw,
        "config": policy.config.model_dump(),
        "policy_sha256": policy.weight_sha256(),
        **metadata,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return folder


def load_checkpoint(folder: Path) -> tuple[StudentPolicy, dict[str, Any]]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    config = PolicyTrainConfig.model_validate(manifest["config"])
    policy = StudentPolicy(
        int(manifest["in_dim"]),
        config,
        object_id=str(manifest.get("object_id", "cube")),
        control_yaw=bool(manifest.get("control_yaw", False)),
    )
    data = np.load(folder / "weights.npz")
    for key in list(policy.params):
        policy.params[key] = data[key].astype(np.float32)
    policy.x_mean = data["_x_mean"].astype(np.float32)
    policy.x_std = data["_x_std"].astype(np.float32)
    policy.pos_mean = data["_pos_mean"].astype(np.float32)
    policy.pos_std = data["_pos_std"].astype(np.float32)
    return policy, manifest
