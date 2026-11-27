"""Host side of code-scene rollouts for Teacher -> Student.

One episode of a code-native scene runs in a fresh sandbox subprocess
(`code_rollout_runner.py`) as the scripted teacher, an open-loop replay of
logged commands, a learned vector policy, or the do-nothing (null) policy.
This module launches those subprocesses and returns their episode dicts.

Episode dict returned for every episode:

| Key | Shape |
|---|---|
| `ok`, `stage`, `error` | bool, str or None, str or None |
| `mode`, `seed`, `passed` | str, int, bool |
| `builtin_outcomes` | `[{id, status, explanation}]` with ids `harness.simulation_stable`, `harness.motion_executed` |
| `custom_outcomes` | `[{id, status, explanation}]` |
| `failed_checks` | `[str]`, built-in and custom |
| `init` | `{perturbable_bodies: [str], perturbed: {body: {dx, dy, dyaw}}, realized: {body: {dx, dy, dyaw}} | None, free_pose: {body: [7 floats]}, friction_scale, max_penetration_m, settle_disp_m: {body: float}, state_sha256, valid: bool}` |
| `assist` | `{detected, steps, total_steps, first_t, max_abs_delta, channels: [str], joints: [str], bodies: [str], reverted: bool, model_mutated, judge_mutated_state}` |
| `control` | `{hz, physics_dt, substeps, ticks, duration_s, truncated, nu, obs_dim, obs_layout, layout_sha256, actuators: [str], ctrl_range: [[lo, hi]]}` |
| `obs` | `np.ndarray (T, obs_dim)` float32 |
| `actions` | `np.ndarray (T, nu)` float32, as applied |
| `teacher_actions` | `np.ndarray (T, nu)` or None; NaN rows after a shadow error |
| `shadow_error` | str or None |
| `disturbance` | None, or `{applied, body, tick, t, dx, dy, reason?}` when the job asked for a disturbance |
| `telemetry` | As preview, plus `frames` and `mesh_library` when `render` |

- `assist.channels` values: `qpos | qvel | act | time | mocap | eq_active | applied_force`.
  `assist.steps` counts physics steps on which the controller changed
  simulator state other than `data.ctrl`; `assist.total_steps` counts the
  steps on which the controller ran.
- `init.settle_disp_m` and `init.max_penetration_m` cover every perturbable
  body, so the nominal episode gives a usable reference. Penetration is the
  deepest contact that involves a perturbable body at t=0.
- `init.valid`: with an `init_reference`, penetration <= reference + 0.003 m
  and each body's settle displacement <= reference + 0.02 m; without one,
  0.004 m and 0.03 m.
- `control.ctrl_range` holds `[None, None]` for an actuator without a control
  range. `T` equals `control.ticks` unless the episode stopped early (see
  `control.ticks_completed`).
- Failures before the tick loop have `ok: false` and `stage` in
  `ast | exec | contract | xml | layout | randomization | init | policy | limits`.
  Infrastructure failures use `stage` `timeout` or `crash`. A failed episode
  still has every key above; the ones the runner could not fill are None or
  empty, and `passed` is false.
- A divergence, a scene exception or a non-finite policy command during the
  loop is not a failure of this kind: the episode has `ok: true`,
  `passed: false`, `harness.simulation_stable` failed, and arrays up to the
  last complete tick.

- Scene code is never given the episode's `seed`: see `code_rollout_runner`.
- An episode with a `shadow_error` was not judged. `passed` is false, but
  that is not a measurement of the policy that was driving, and a caller that
  compares policies must not count it as that policy's failure.

Extra keys beyond the table: `fail_reasons` (why `passed` is false:
`builtin_check_failed`, `no_task_checks`, `outcome_ids_mismatch`,
`task_check_failed`, `state_writes`, `model_mutated`, `judge_mutated_state`,
and `shadow_error` when the shadow teacher raised during the episode),
`duplicate_check_ids`, `hooks` (which of `init_state`, `step_control`,
`measure_outcome`, `randomize` the scene defines), `control.ticks_completed`,
`stdout`, and `retried` on an episode that `run_episodes` ran twice.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable

import numpy as np

from studio import code_world

RUNNER_PATH = Path(__file__).resolve().parent / "code_rollout_runner.py"
MODES = ("teacher", "replay", "policy", "null")
INFRA_STAGES = ("timeout", "crash")
POLICY_FILES = ("policy.json", "weights.npz")
MAX_RESULT_BYTES = 4 * 1024 * 1024
MAX_RENDER_RESULT_BYTES = 48 * 1024 * 1024
MAX_EPISODE_BYTES = 16 * 1024 * 1024
MAX_POLICY_FILE_BYTES = 64 * 1024 * 1024
WORKERS_ENV = "STUDIO_ROLLOUT_WORKERS"
_POLL_SECONDS = 0.02

_SPEC_DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "randomization": None,
    "disturbance": None,
    "control_hz": None,
    "actions": None,
    "policy_dir": None,
    "strict": True,
    "shadow_teacher": True,
    "init_reference": None,
    "expected_outcome_ids": None,
    "expected_layout_sha256": None,
    "render": False,
    "timeout_s": 30.0,
}

_slots_lock = threading.Lock()
_slots: threading.BoundedSemaphore | None = None

# Rollout subprocesses that are running right now, with their job folders, so a
# server shutdown can stop them without waiting for the threads that own them.
_live_lock = threading.Lock()
_live: dict[int, tuple[subprocess.Popen, Path]] = {}


class RolloutCancelled(Exception):
    """Raised by `run_episode` and `run_episodes` when the cancel event is set."""


def program_sha256(code: str) -> str:
    """SHA-256 hex digest of the program source, encoded as UTF-8.

    The text is hashed exactly as given, with no whitespace or newline
    normalization, so two programs share a digest only when they are the same
    string.
    """
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def worker_limit() -> int:
    """`STUDIO_ROLLOUT_WORKERS` clamped to 1-8 (default 2)."""
    try:
        value = int(os.environ.get(WORKERS_ENV, "2"))
    except ValueError:
        value = 2
    return min(8, max(1, value))


def _subprocess_slots() -> threading.BoundedSemaphore:
    """The process-wide limit on rollout subprocesses, sized on first use."""
    global _slots
    with _slots_lock:
        if _slots is None:
            _slots = threading.BoundedSemaphore(worker_limit())
        return _slots


def live_subprocess_count() -> int:
    """How many rollout subprocesses this process is running right now."""
    with _live_lock:
        return sum(1 for proc, _ in _live.values() if proc.poll() is None)


def stop_all_subprocesses() -> int:
    """Kill every running rollout subprocess and remove its job folder. Returns how many were running.

    For server shutdown, after the callers were asked to stop: it does not wait
    for the threads that started the subprocesses. A caller that is still
    waiting on one sees a `crash` episode or its own cancel.
    """
    with _live_lock:
        entries = list(_live.values())
    running = 0
    for proc, _ in entries:
        if proc.poll() is None:
            running += 1
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                pass
    for proc, folder in entries:
        try:
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass
        shutil.rmtree(folder, ignore_errors=True)
    return running


def _failure(stage: str, error: str, mode: str, seed: int, **extra: Any) -> dict:
    return _complete({"ok": False, "stage": stage, "error": error, "mode": mode, "seed": seed, **extra})


def _complete(payload: dict) -> dict:
    """Give every episode dict the full key set, whatever the runner could fill."""
    episode = {
        "ok": False, "stage": None, "error": None, "mode": None, "seed": None, "passed": False,
        "builtin_outcomes": [], "custom_outcomes": [], "failed_checks": [], "fail_reasons": [],
        "duplicate_check_ids": [], "init": None, "assist": None, "control": None, "hooks": None,
        "obs": None, "actions": None, "teacher_actions": None, "shadow_error": None, "disturbance": None, "telemetry": None,
    }
    episode.update(payload)
    episode["ok"] = bool(episode["ok"])
    episode["passed"] = bool(episode["ok"] and episode["passed"])
    return episode


def _normalize_spec(spec: dict) -> dict:
    """Validate one episode's arguments. Argument errors are the caller's bugs and are raised."""
    if not isinstance(spec, dict):
        raise TypeError("each episode spec must be a dict of run_episode keyword arguments")
    unknown = sorted(set(spec) - set(_SPEC_DEFAULTS) - {"mode"})
    if unknown:
        raise TypeError(f"unknown episode spec keys: {', '.join(map(str, unknown))}")
    if "mode" not in spec:
        raise TypeError("episode spec needs a `mode`")
    out = {**_SPEC_DEFAULTS, **spec}
    out["mode"] = "null" if out["mode"] is None else out["mode"]
    if out["mode"] not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, got {out['mode']!r}")
    seed = out["seed"]
    if isinstance(seed, (bool, float)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be an integer >= 0, got {seed!r}")
    out["seed"] = int(seed)
    if out["mode"] == "replay" and out["actions"] is None:
        raise ValueError("replay mode needs `actions`")
    if out["mode"] == "policy" and out["policy_dir"] is None:
        raise ValueError("policy mode needs `policy_dir`")
    timeout_s = out["timeout_s"]
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not timeout_s > 0:
        raise ValueError(f"timeout_s must be a positive number, got {timeout_s!r}")
    return out


def _run_one(code: str, embodiment: str, spec: dict, cancelled: Callable[[], bool]) -> dict:
    """Run one normalized spec in a sandbox subprocess, holding one process-wide slot."""
    mode, seed = spec["mode"], spec["seed"]

    def check() -> None:
        if cancelled():
            raise RolloutCancelled("Rollout cancelled.")

    check()
    with tempfile.TemporaryDirectory(prefix="studio-code-rollout-") as tmp:
        folder = Path(tmp)
        if mode == "replay":
            try:
                actions = np.asarray(spec["actions"], dtype=np.float32)
            except (TypeError, ValueError) as exc:
                return _failure("policy", f"Replay actions are not a numeric array: {exc}", mode, seed)
            if actions.ndim != 2:
                return _failure("policy", f"Replay actions must have shape (T, nu), got {actions.shape}.", mode, seed)
            with (folder / "actions.npy").open("wb") as handle:
                np.save(handle, actions, allow_pickle=False)
        if mode == "policy":
            source = Path(spec["policy_dir"])
            (folder / "policy").mkdir()
            for name in POLICY_FILES:
                try:
                    if (source / name).stat().st_size > MAX_POLICY_FILE_BYTES:
                        return _failure("policy", f"Policy file {name} is larger than {MAX_POLICY_FILE_BYTES} bytes.", mode, seed)
                    (folder / "policy" / name).write_bytes((source / name).read_bytes())
                except OSError as exc:
                    # The OSError text holds the host path of the checkpoint, so only its kind is reported.
                    return _failure("policy", f"Policy file {name} could not be read ({type(exc).__name__}).", mode, seed)
        try:
            job_text = json.dumps({
                "code": code,
                "menagerie_dir": str(code_world._menagerie_dir()),
                "embodiment": embodiment,
                "mode": mode,
                "seed": seed,
                "randomization": spec["randomization"],
                "disturbance": spec["disturbance"],
                "control_hz": spec["control_hz"],
                "strict": bool(spec["strict"]),
                "shadow_teacher": bool(spec["shadow_teacher"]),
                "render": bool(spec["render"]),
                "init_reference": spec["init_reference"],
                "expected_outcome_ids": spec["expected_outcome_ids"],
                "expected_layout_sha256": spec["expected_layout_sha256"],
                # The runner stops itself when this process is gone or the limit has passed.
                "timeout_s": float(spec["timeout_s"]),
                "host_pid": os.getpid(),
            }, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"episode spec is not JSON-serializable: {exc}") from exc
        (folder / "job.json").write_text(job_text, encoding="utf-8")

        slots = _subprocess_slots()
        while not slots.acquire(timeout=_POLL_SECONDS):
            check()
        started: list[int] = []

        def on_spawn(proc: subprocess.Popen) -> None:
            with _live_lock:
                _live[proc.pid] = (proc, folder)
            started.append(proc.pid)

        try:
            check()
            rc = code_world.run_sandbox_process(
                RUNNER_PATH,
                folder,
                timeout_s=float(spec["timeout_s"]),
                check=check,
                sleep=time.sleep,
                poll_s=_POLL_SECONDS,
                on_spawn=on_spawn,
            )
        except code_world.SandboxTimeout:
            return _failure("timeout", f"Episode did not finish within {float(spec['timeout_s']):g} seconds and was stopped.", mode, seed)
        finally:
            with _live_lock:
                for pid in started:
                    _live.pop(pid, None)
            slots.release()

        result_path = folder / "result.json"
        if not result_path.is_file():
            try:
                err_text = (folder / code_world.SANDBOX_STDERR_FILE).read_text(encoding="utf-8", errors="replace").strip()[-800:]
            except OSError:  # the job folder is gone (the runner or a shutdown removed it)
                err_text = ""
            return _failure("crash", f"Rollout runner crashed (exit {rc}): {err_text or 'no output'}", mode, seed)
        limit = MAX_RENDER_RESULT_BYTES if spec["render"] else MAX_RESULT_BYTES
        if result_path.stat().st_size > limit:
            return _failure("limits", f"Episode result exceeded {limit} bytes.", mode, seed)
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or "ok" not in payload:
                raise ValueError("result.json is not an episode object")
        except ValueError as exc:
            return _failure("crash", f"Rollout runner wrote an unreadable result: {exc}", mode, seed)
        payload["mode"], payload["seed"] = mode, seed
        if not payload["ok"]:
            payload.setdefault("stage", "crash")
            payload.setdefault("error", "Rollout failed.")
            return _complete(payload)

        arrays_path = folder / "episode.npz"
        if not arrays_path.is_file():
            return _failure("crash", "Rollout runner wrote no episode arrays.", mode, seed)
        if arrays_path.stat().st_size > MAX_EPISODE_BYTES + 65536:
            return _failure("limits", f"Episode arrays exceeded {MAX_EPISODE_BYTES} bytes.", mode, seed)
        try:
            with np.load(io.BytesIO(arrays_path.read_bytes()), allow_pickle=False) as archive:
                payload["obs"] = archive["obs"]
                payload["actions"] = archive["actions"]
                payload["teacher_actions"] = archive["teacher_actions"] if "teacher_actions" in archive.files else None
        except Exception as exc:
            return _failure("crash", f"Rollout runner wrote unreadable episode arrays: {exc}", mode, seed)
        return _complete(payload)


def run_episode(
    code: str,
    *,
    embodiment: str = "code-world-v1",
    mode: str,
    seed: int = 0,
    randomization: dict | None = None,
    disturbance: dict | None = None,
    control_hz: float | None = None,
    actions: np.ndarray | None = None,
    policy_dir: Path | None = None,
    strict: bool = True,
    shadow_teacher: bool = True,
    init_reference: dict | None = None,
    expected_outcome_ids: list[str] | None = None,
    expected_layout_sha256: str | None = None,
    render: bool = False,
    event: threading.Event | None = None,
    timeout_s: float = 30.0,
) -> dict:
    """Run one episode of a code scene in a fresh sandbox subprocess.

    - `mode`: `"teacher"` (the scene's own `step_control`), `"replay"`
      (`actions`, shape `(T, nu)` float32, applied open loop), `"policy"` (the
      checkpoint in `policy_dir`, see `vector_policy_runtime`), or `"null"`
      (the null policy: the post-init command held for the whole episode).
    - `seed`: integer >= 0. Seed 0 with `randomization=None` is the nominal
      episode.
    - `randomization`: `None`, or `{pos_xy_m: 0-0.30, yaw_rad: 0-pi,
      friction_scale: [lo, hi] within [0.25, 2.0], bodies: None | [names]}`.
    - `disturbance`: `None`, or `{pos_xy_m, latest_s: {body: seconds}}`. One
      of the named bodies is moved once during the episode, by between half
      of `pos_xy_m` and all of it, at a control tick after the first and no
      later than its `latest_s`. Which body, when and where depend on the
      seed only. It is left alone when it has already moved or has no clear
      place to go; the episode's `disturbance` says what happened.
    - `control_hz`: `None` uses the scene's `FREQUENCY`.
    - `actions`: replay only. `T` must equal the episode's tick count at
      `control_hz`, so commands logged at one rate cannot be replayed at another.
    - `strict`: revert every simulator-state write other than `data.ctrl`.
    - `shadow_teacher`: also run the scripted teacher with its own command
      buffer during replay, policy and null episodes; ignored in teacher mode.
    - `init_reference`: `None`, or the `init` object of the nominal episode.
    - `expected_outcome_ids`: `None`, or the nominal teacher's custom check ids.
    - `expected_layout_sha256`: `None`, or the nominal `control.layout_sha256`.
    - `timeout_s`: wall-clock limit for the subprocess, not counting the wait
      for a free subprocess slot.

    Returns the episode dict described in the module docstring. Failures are
    returned, not raised: `ok` is false and `stage` names where it failed
    (`timeout` and `crash` for infrastructure failures). Raises
    `RolloutCancelled` when `event` is set, and `ValueError` or `TypeError`
    for arguments that can never be valid (an unknown mode, a negative seed,
    replay without `actions`, policy without `policy_dir`).
    """
    spec = _normalize_spec({
        "mode": mode, "seed": seed, "randomization": randomization, "disturbance": disturbance, "control_hz": control_hz,
        "actions": actions, "policy_dir": policy_dir, "strict": strict, "shadow_teacher": shadow_teacher,
        "init_reference": init_reference, "expected_outcome_ids": expected_outcome_ids,
        "expected_layout_sha256": expected_layout_sha256, "render": render, "timeout_s": timeout_s,
    })
    return _run_one(code, embodiment, spec, lambda: event is not None and event.is_set())


def run_episodes(
    code: str,
    specs: list[dict],
    *,
    embodiment: str = "code-world-v1",
    event: threading.Event | None = None,
    on_done: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """Run several episodes of one program and return their episode dicts.

    Each spec is a dict of `run_episode` keyword arguments (`mode`, `seed`,
    `randomization`, `control_hz`, `actions`, `policy_dir`, ...); `event` and
    `embodiment` are given once for the whole call.

    - Results come back in spec order.
    - Failures are returned, not raised; `stage` may also be `timeout` or
      `crash`, each retried once (the second result is returned, with
      `retried: True`).
    - It raises `RolloutCancelled` when the event is set; every subprocess it
      started has been stopped by the time it raises.
    - `on_done(done, total)` is called from the calling thread as episodes
      finish.
    - All callers share one process-wide limit of `STUDIO_ROLLOUT_WORKERS`
      subprocesses (default 2, clamped 1-8), so a preflight and a run do not
      oversubscribe the CPU.
    """
    normalized = [_normalize_spec(spec) for spec in specs]
    total = len(normalized)
    if event is not None and event.is_set():
        raise RolloutCancelled("Rollout cancelled.")
    if total == 0:
        return []
    stop = threading.Event()

    def cancelled() -> bool:
        return stop.is_set() or (event is not None and event.is_set())

    def work(spec: dict) -> dict:
        episode = _run_one(code, embodiment, spec, cancelled)
        if not episode["ok"] and episode["stage"] in INFRA_STAGES:
            episode = _run_one(code, embodiment, spec, cancelled)
            episode["retried"] = True
        return episode

    results: list[dict | None] = [None] * total
    with ThreadPoolExecutor(max_workers=min(worker_limit(), total), thread_name_prefix="code-rollout") as pool:
        index_of = {pool.submit(work, spec): index for index, spec in enumerate(normalized)}
        pending = set(index_of)
        finished = 0
        try:
            while pending:
                done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                for future in done:
                    results[index_of[future]] = future.result()
                    finished += 1
                    if on_done is not None:
                        on_done(finished, total)
                if cancelled():
                    raise RolloutCancelled("Rollout cancelled.")
        except BaseException:
            # Stop the workers; leaving the pool block waits until their subprocesses are gone.
            stop.set()
            for future in pending:
                future.cancel()
            raise
    return results  # type: ignore[return-value]
