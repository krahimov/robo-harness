"""Tests for the code-scene student: training, checkpoints, runtime parity and the dataset archive."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest
from pydantic import ValidationError

from studio import vector_policy_runtime
from studio.vector_policy import (
    DATASET_FORMAT,
    MEMORY_CAP_VALUES,
    VectorPolicy,
    VectorTrainConfig,
    dataset_zip,
    load_vector_checkpoint,
    sample_cap,
    save_vector_checkpoint,
    state_noise_mask,
    train_vector_policy,
)

# phase (1) + qpos (3) + qvel (2) + act (0) + sensordata (1)
LAYOUT = [
    {"name": "phase", "start": 0, "size": 1},
    {"name": "qpos", "start": 1, "size": 3},
    {"name": "qvel", "start": 4, "size": 2},
    {"name": "act", "start": 6, "size": 0},
    {"name": "sensordata", "start": 6, "size": 1},
]
OBS_DIM = 7
ACT_DIM = 2
MIX = np.array([[0.8, -0.3], [0.2, 0.5], [-0.4, 0.6]], dtype=np.float32)


def linear_episode(seed: int, ticks: int = 40, action_scale: float = 1.0) -> dict:
    """The command is a fixed linear function of `qpos`; `qvel` is large noise that says nothing."""
    rng = np.random.default_rng(seed)
    obs = np.zeros((ticks, OBS_DIM), dtype=np.float32)
    obs[:, 0] = np.arange(ticks) / ticks
    obs[:, 1:4] = rng.uniform(-1.0, 1.0, (ticks, 3))
    obs[:, 4:6] = rng.normal(0.0, 50.0, (ticks, 2))
    obs[:, 6] = rng.uniform(-0.5, 0.5, ticks)
    actions = (obs[:, 1:4] @ MIX * action_scale).astype(np.float32)
    return {"obs": obs, "actions": actions, "source": "demo", "seed": seed}


def small_config(**overrides) -> VectorTrainConfig:
    return VectorTrainConfig(**{"hidden_dim": 64, "num_blocks": 1, "chunk_size": 1, "execute_steps": 1, "epochs": 60, "batch_size": 64, **overrides})


def test_config_defaults_ranges_and_execute_steps_clamp():
    cfg = VectorTrainConfig()
    assert (cfg.hidden_dim, cfg.num_blocks, cfg.chunk_size, cfg.execute_steps) == (128, 2, 8, 4)
    assert (cfg.use_qvel, cfg.x_std_floor, cfg.obs_noise_std, cfg.max_train_samples, cfg.seed) == (False, 0.05, 0.02, 60000, 7)
    assert VectorTrainConfig(chunk_size=2, execute_steps=9).execute_steps == 2
    for bad in ({"hidden_dim": 16}, {"num_blocks": 4}, {"x_std_floor": 0.0}, {"max_train_samples": 100}, {"gripper_loss_weight": 0.4}):
        with pytest.raises(ValidationError):
            VectorTrainConfig(**bad)


def test_trains_on_a_synthetic_linear_mapping():
    episodes = [linear_episode(seed) for seed in range(12)]
    policy, metrics = train_vector_policy(episodes, LAYOUT, small_config())
    assert metrics["gradient_updates"] > 0
    assert metrics["val_split"] == "episode"
    assert metrics["val_action_rmse_norm"] is not None and metrics["val_action_rmse_norm"] < 0.2
    assert metrics["final_train_loss"] < 0.05

    fresh = linear_episode(999)
    predicted = np.stack([policy.predict_chunk(o)[0] for o in fresh["obs"]])
    rmse = float(np.sqrt(np.mean((predicted - fresh["actions"]) ** 2)))
    assert rmse < 0.12, rmse
    assert predicted.dtype == np.float32
    assert policy.predict_chunk(fresh["obs"][0]).shape == (1, ACT_DIM)


def clock_episode(seed: int, ticks: int = 100) -> dict:
    """The command switches at phase 0.5 and depends on nothing else; the state features say nothing."""
    rng = np.random.default_rng(seed)
    obs = np.zeros((ticks, OBS_DIM), dtype=np.float32)
    obs[:, 0] = np.arange(ticks) / ticks
    obs[:, 1:4] = rng.uniform(-1.0, 1.0, (ticks, 3))
    obs[:, 6] = rng.uniform(-0.5, 0.5, ticks)
    late = (obs[:, 0] >= 0.5).astype(np.float32)
    return {"obs": obs, "actions": np.stack([late, -late], axis=1), "source": "demo", "seed": seed}


def test_training_noise_is_added_to_state_features_but_never_to_the_time_phase():
    for use_qvel in (False, True):
        policy = VectorPolicy(OBS_DIM, ACT_DIM, small_config(use_qvel=use_qvel), LAYOUT)
        mask = state_noise_mask(LAYOUT, OBS_DIM, policy.x_mask)
        assert mask[0] == 0.0 and policy.x_mask[0] == 1.0          # the phase is read, and gets no noise
        assert np.array_equal(mask[1:], policy.x_mask[1:])         # every other feature the policy reads gets noise
    # A layout without a phase segment loses nothing.
    no_phase = [{"name": "qpos", "start": 0, "size": 3}]
    assert np.array_equal(state_noise_mask(no_phase, 3, np.ones(3, np.float32)), np.ones(3, np.float32))

    # Behaviour: with the largest allowed noise, a student still times a clock-only switch to within a few ticks.
    # With the same noise on the phase (0.2 scaled units is about 6 ticks here) the mean error below was 0.073.
    policy, _ = train_vector_policy([clock_episode(seed) for seed in range(8)], LAYOUT, small_config(obs_noise_std=0.2))
    probe = clock_episode(99)
    predicted = np.array([policy.predict_chunk(o)[0, 0] for o in probe["obs"]])
    error = float(np.abs(predicted - probe["actions"][:, 0]).mean())
    assert error < 0.055, error                                    # measured 0.038


def test_chunk_targets_repeat_the_last_action_at_the_end_of_an_episode():
    ticks = 6
    obs = np.zeros((ticks, OBS_DIM), dtype=np.float32)
    obs[:, 0] = np.arange(ticks) / ticks
    obs[:, 1] = np.arange(ticks)
    actions = np.stack([np.arange(ticks), -np.arange(ticks)], axis=1).astype(np.float32)
    cfg = small_config(chunk_size=4, execute_steps=2, epochs=300, hidden_dim=64, obs_noise_std=0.0, x_std_floor=0.001)
    policy, _ = train_vector_policy([{"obs": obs, "actions": actions}], LAYOUT, cfg)
    chunk = policy.predict_chunk(obs[4])
    assert chunk.shape == (4, ACT_DIM)
    # Tick 4 of 6: targets are actions[4], actions[5], then actions[5] repeated.
    assert np.allclose(chunk[:, 0], [4, 5, 5, 5], atol=0.25), chunk


def test_checkpoint_round_trip_keeps_the_hash_and_rejects_tampering(tmp_path):
    policy, metrics = train_vector_policy([linear_episode(s) for s in range(3)], LAYOUT, small_config(epochs=10))
    folder = save_vector_checkpoint(tmp_path / "ckpt", policy, {"policy_id": "abc", "kind": "code_scene", "servable": False})
    assert (folder / "policy.json").is_file() and (folder / "weights.npz").is_file()

    reloaded, manifest = load_vector_checkpoint(folder)
    assert reloaded.weight_sha256() == policy.weight_sha256() == metrics["policy_sha256"] == manifest["policy_sha256"]
    assert manifest["format"] == "robot-harness-vector-policy-v1"
    assert manifest["action_space"] == "ctrl_abs" and manifest["x_clip"] == 8.0
    assert manifest["servable"] is False and manifest["policy_id"] == "abc"
    assert reloaded.segments_used == policy.segments_used
    obs = linear_episode(5)["obs"][3]
    assert np.array_equal(reloaded.predict_chunk(obs), policy.predict_chunk(obs))

    # weights.npz holds plain arrays (no pickle) under the runtime's key names.
    with np.load(folder / "weights.npz", allow_pickle=False) as archive:
        assert set(vector_policy_runtime.weight_keys(policy.config.num_blocks)) <= set(archive.files)

    document = json.loads((folder / "policy.json").read_text())
    document["format"] = "something-else"
    (folder / "policy.json").write_text(json.dumps(document))
    with pytest.raises(ValueError):
        load_vector_checkpoint(folder)

    document["format"] = "robot-harness-vector-policy-v1"
    document["policy_sha256"] = "0" * 64
    (folder / "policy.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="policy_sha256"):
        load_vector_checkpoint(folder)


@pytest.mark.parametrize("action_scale", [1.0, 400.0])
def test_runtime_predict_chunk_matches_the_training_time_forward(tmp_path, action_scale):
    cfg = VectorTrainConfig(hidden_dim=64, num_blocks=2, chunk_size=4, execute_steps=2, epochs=10, batch_size=64, use_qvel=True)
    episodes = [linear_episode(s, action_scale=action_scale) for s in range(4)]
    policy, _ = train_vector_policy(episodes, LAYOUT, cfg)
    folder = save_vector_checkpoint(tmp_path / "ckpt", policy, {})
    served = vector_policy_runtime.load_policy(folder)
    assert (served.chunk_size, served.act_dim, served.execute_steps) == (4, ACT_DIM, 2)

    rng = np.random.default_rng(3)
    observations = [*episodes[0]["obs"][:20], *rng.normal(0.0, 30.0, (30, OBS_DIM)).astype(np.float32)]
    worst = 0.0
    for obs in observations:
        # Training-time forward, written out: normalize, network, un-normalize.
        out, _ = policy.forward(policy.normalize(obs[None]))
        trained = (out[0] * policy.y_std + policy.y_mean).astype(np.float32).reshape(cfg.chunk_size, ACT_DIM)
        got = served.predict_chunk(obs)
        assert got.shape == trained.shape
        worst = max(worst, float(np.max(np.abs(got - trained))))
        assert np.array_equal(policy.predict_chunk(obs), trained)
    # 1e-5 absolute is below one float32 step at command magnitudes of a few hundred,
    # so this only holds because the two forwards use the same float32 operation order.
    assert worst <= 1e-5, worst


def test_use_qvel_off_masks_exactly_the_qvel_segment(tmp_path):
    episodes = [linear_episode(s) for s in range(3)]
    off, metrics_off = train_vector_policy(episodes, LAYOUT, small_config(epochs=10))
    on, metrics_on = train_vector_policy(episodes, LAYOUT, small_config(epochs=10, use_qvel=True))
    assert off.x_mask.tolist() == [1, 1, 1, 1, 0, 0, 1]
    assert on.x_mask.tolist() == [1, 1, 1, 1, 1, 1, 1]
    # `act` is empty in this layout, so it is not listed as read.
    assert metrics_off["obs_segments_used"] == ["phase", "qpos", "sensordata"]
    assert metrics_on["obs_segments_used"] == ["phase", "qpos", "qvel", "sensordata"]

    base = episodes[0]["obs"][7].copy()
    changed_qvel = base.copy()
    changed_qvel[4:6] += 1000.0
    assert np.array_equal(off.predict_chunk(base), off.predict_chunk(changed_qvel))
    assert not np.array_equal(on.predict_chunk(base), on.predict_chunk(changed_qvel))
    changed_qpos = base.copy()
    changed_qpos[1] += 0.5
    assert not np.array_equal(off.predict_chunk(base), off.predict_chunk(changed_qpos))

    # The runtime applies the same mask from the saved checkpoint.
    served = vector_policy_runtime.load_policy(save_vector_checkpoint(tmp_path / "off", off, {}))
    assert np.array_equal(served.predict_chunk(base), served.predict_chunk(changed_qvel))


def test_feature_scale_floor_applies_and_counts_dead_features():
    episodes = []
    for seed in range(3):
        episode = linear_episode(seed)
        episode["obs"][:, 3] = 0.25                                   # constant: std 0
        episode["obs"][:, 6] = 0.25 + 0.001 * episode["obs"][:, 6]    # nearly constant: std << floor
        episodes.append(episode)
    policy, metrics = train_vector_policy(episodes, LAYOUT, small_config(epochs=10, x_std_floor=0.05))
    assert policy.x_std[3] == pytest.approx(0.05)
    assert policy.x_std[6] == pytest.approx(0.05)
    assert policy.x_std[1] > 0.3
    assert float(policy.x_std.min()) >= 0.05 - 1e-7
    # Two floored features that the policy reads; the masked qvel segment is not counted.
    assert metrics["dead_features"] == 2
    # A floored feature still moves the input by (delta / floor), instead of being blown up or dropped.
    base = episodes[0]["obs"][0]
    shifted = base.copy()
    shifted[3] += 0.05
    assert policy.normalize(shifted)[3] - policy.normalize(base)[3] == pytest.approx(1.0, abs=1e-4)

    wide, wide_metrics = train_vector_policy(episodes, LAYOUT, small_config(epochs=10, x_std_floor=1.0))
    assert float(wide.x_std[:4].min()) >= 1.0 - 1e-6
    assert wide_metrics["dead_features"] == 5


def test_validation_holds_out_whole_episodes():
    lengths = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    episodes = [linear_episode(seed, ticks=ticks) for seed, ticks in enumerate(lengths)]
    _, metrics = train_vector_policy(episodes, LAYOUT, small_config(epochs=10))
    assert metrics["val_split"] == "episode"
    assert metrics["val_episodes"] == 1
    assert metrics["val_samples"] in lengths                      # exactly one whole episode
    assert metrics["train_samples"] == sum(lengths) - metrics["val_samples"]
    assert metrics["samples"] == sum(lengths)
    assert isinstance(metrics["val_action_rmse_norm"], float)

    _, twenty = train_vector_policy([linear_episode(s, ticks=10) for s in range(20)], LAYOUT, small_config(epochs=10))
    assert twenty["val_episodes"] == 2 and twenty["val_samples"] == 20

    _, few = train_vector_policy(episodes[:4], LAYOUT, small_config(epochs=10))
    assert few["val_split"] is None
    assert few["val_samples"] == 0
    assert few["val_action_rmse_norm"] is None
    assert few["train_samples"] == sum(lengths[:4])


def test_memory_cap_subsamples_training_rows():
    cfg = VectorTrainConfig(hidden_dim=32, num_blocks=1, chunk_size=16, execute_steps=4, epochs=10, batch_size=512, max_train_samples=120000)
    assert sample_cap(cfg, obs_dim=512, act_dim=64) == MEMORY_CAP_VALUES // (16 * 64) == 7812
    assert sample_cap(cfg, obs_dim=512, act_dim=2) == 8_000_000 // 512
    assert sample_cap(VectorTrainConfig(max_train_samples=2000), obs_dim=20, act_dim=2) == 2000

    obs_dim, act_dim = 512, 64
    layout = [{"name": "phase", "start": 0, "size": 1}, {"name": "qpos", "start": 1, "size": obs_dim - 1}]
    rng = np.random.default_rng(0)
    episodes = []
    for _ in range(6):
        obs = rng.normal(0.0, 1.0, (1500, obs_dim)).astype(np.float32)
        episodes.append({"obs": obs, "actions": obs[:, :act_dim].copy()})
    _, metrics = train_vector_policy(episodes, layout, cfg)
    assert metrics["samples_available"] == 9000
    assert metrics["samples"] <= 7812
    assert metrics["samples"] * cfg.chunk_size * act_dim <= MEMORY_CAP_VALUES
    assert metrics["samples"] * obs_dim <= MEMORY_CAP_VALUES
    assert metrics["train_samples"] >= 6000


def test_non_finite_rows_are_dropped_and_bad_shapes_are_rejected():
    episode = linear_episode(1)
    episode["actions"][5] = np.nan
    _, metrics = train_vector_policy([episode], LAYOUT, small_config(epochs=10))
    assert metrics["train_samples"] == len(episode["obs"]) - 1
    with pytest.raises(ValueError):
        train_vector_policy([], LAYOUT, small_config())
    with pytest.raises(ValueError):
        train_vector_policy([{"obs": np.zeros((4, OBS_DIM)), "actions": np.zeros((5, ACT_DIM))}], LAYOUT, small_config())
    with pytest.raises(ValueError):
        VectorPolicy(OBS_DIM, ACT_DIM, small_config(), [{"name": "qpos", "start": 3, "size": 10}])


def test_dataset_archive_hash_is_stable_across_builds_and_tracks_content():
    episodes = [linear_episode(s) for s in range(3)]
    episodes[2]["source"] = "relabel"
    meta = {"name": "unit", "program_sha256": "ab" * 32, "obs_layout": LAYOUT}
    first_bytes, first_hash = dataset_zip(episodes, meta)
    second_bytes, second_hash = dataset_zip([dict(e) for e in episodes], dict(meta))
    assert first_hash == second_hash
    assert first_bytes == second_bytes

    with zipfile.ZipFile(io.BytesIO(first_bytes)) as archive:
        assert {info.date_time for info in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
        document = json.loads(archive.read("dataset.json"))
        assert document["format"] == DATASET_FORMAT == "robot-harness-vector-v1"
        assert "lerobot" not in archive.read("dataset.json").decode().lower()
        assert [e["source"] for e in document["episodes"]] == ["demo", "demo", "relabel"]
        assert [e["seed"] for e in document["episodes"]] == [0, 1, 2]
        stored = np.load(io.BytesIO(archive.read(document["episodes"][1]["actions"])), allow_pickle=False)
        assert np.array_equal(stored, episodes[1]["actions"])

    changed = [dict(e) for e in episodes]
    changed[0] = {**changed[0], "actions": changed[0]["actions"] + np.float32(1e-3)}
    assert dataset_zip(changed, meta)[1] != first_hash
    assert dataset_zip(episodes, {**meta, "name": "other"})[1] != first_hash


# ---------------------------------------------------------------------------
# Observing through the robot's camera
# ---------------------------------------------------------------------------

def test_robot_view_students_read_their_joints_and_the_camera_but_no_object_pose():
    from studio.vector_policy import segment_mask
    # phase, 9 robot joints + one free object (7) in qpos, 15 velocities, no act, 2 sensor values, one object seen through the camera
    layout = [
        {"name": "phase", "start": 0, "size": 1}, {"name": "qpos", "start": 1, "size": 16, "objects": [[10, 7]]},
        {"name": "qvel", "start": 17, "size": 15}, {"name": "act", "start": 32, "size": 0},
        {"name": "sensordata", "start": 32, "size": 2}, {"name": "robot_view", "start": 34, "size": 4, "objects": ["cube"]},
    ]
    state, used = segment_mask(layout, 38, False)
    assert used == ["phase", "qpos", "sensordata"]
    assert state[:17].all() and not state[17:32].any() and state[32:34].all() and not state[34:].any()

    camera, used = segment_mask(layout, 38, False, "robot_view")
    assert used == ["phase", "qpos", "robot_view"]
    assert camera[:10].all()                       # the phase and the robot's own joints
    assert not camera[10:17].any()                 # the object's pose in the simulator
    assert not camera[17:34].any()                 # velocities and sensors
    assert camera[34:38].all()                     # seen, and x, y, z in the camera's frame

    with pytest.raises(ValueError, match="nothing to observe through the robot's camera"):
        segment_mask([item for item in layout if item["name"] != "robot_view"], 34, False, "robot_view")
    with pytest.raises(ValueError, match="use_qvel"):
        segment_mask(layout, 38, True, "robot_view")


def test_a_robot_view_checkpoint_keeps_its_mask_through_save_and_load(tmp_path):
    from studio.vector_policy import VectorTrainConfig, load_vector_checkpoint, save_vector_checkpoint, train_vector_policy
    layout = [
        {"name": "phase", "start": 0, "size": 1}, {"name": "qpos", "start": 1, "size": 9, "objects": [[3, 7]]},
        {"name": "robot_view", "start": 10, "size": 4, "objects": ["puck"]},
    ]
    rng = np.random.default_rng(0)
    episodes = []
    for _ in range(6):
        obs = rng.normal(size=(30, 14)).astype(np.float32)
        # The command depends on what the camera reports; the object's simulator pose (columns 3..9) is unrelated noise.
        episodes.append({"obs": obs, "actions": obs[:, 11:13].copy()})
    policy, metrics = train_vector_policy(episodes, layout, VectorTrainConfig(observe="robot_view", epochs=40, chunk_size=1, execute_steps=1))
    assert metrics["obs_segments_used"] == ["phase", "qpos", "robot_view"]
    assert not policy.x_mask[3:10].any() and policy.x_mask[10:14].all()
    folder = save_vector_checkpoint(tmp_path / "p", policy, {"name": "camera"})
    loaded, _meta = load_vector_checkpoint(folder)
    assert np.array_equal(loaded.x_mask, policy.x_mask) and loaded.config.observe == "robot_view"
    probe = episodes[0]["obs"][0].copy()
    before = loaded.predict_chunk(probe)
    probe[3:10] += 5.0                                               # move the object's simulator pose: nothing may change
    assert np.array_equal(loaded.predict_chunk(probe), before)
