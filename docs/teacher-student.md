# Teacher → Student

Teacher → Student trains a student policy from a scripted teacher and measures it on starts it never trained on. A run has one of two sources:

- **Built-in fixture task** (`kind: "fixture"`): the block-to-tray and Franka pen-into-pouch tasks, with the waypoint teacher described in the README. Nothing below changes how these run.
- **Authored code scene** (`kind: "code_scene"`): a ready code-native Scene Builder scene. The scene's own `step_control` is the teacher. This page describes that path.

## What a code-scene run claims, and what it does not

- The student is a small MLP that maps a time phase and the simulator's full position state (`qpos`: joint positions and the exact pose of every free object) to actuator commands (`data.ctrl`). By default it reads **privileged simulator state**, not cameras; a run can instead have it observe the objects through the robot's own camera as an ideal detector (see "Observing through the robot's camera"). No sim-to-real claim is made.
- Student weights start at random and are updated by supervised learning. This is not demonstration-conditioned inference with fixed weights, and its checkpoints declare `paradigm: "fine-tuned"` and `fixed_weights: false`.
- **Open-loop replay** of the nominal commands is a reference, not ICL and not a learned policy.
- Code-scene students are **not servable** over `robot-harness-v2` (`servable: false`) and are never activated. `POST /api/teacher-student/policies/{id}/activate` returns 422 for them.
- The dataset archive stored with each checkpoint has format `robot-harness-vector-v1`. It is this project's own layout, not a LeRobot dataset.
- Relabelled states (the DAgger-style step) are counted separately and are never called verified demonstrations.
- **A kept student may be one that does not react.** A run trains two kinds of student and keeps the one that passes more development starts. One kind reads the state at every tick. The other reads the state at the first tick and the clock only: it plans its commands from where things start, and nothing that happens afterwards changes them. The simulator is deterministic, so such a plan can pass every start in a range. It cannot cope with a disturbance during the episode, and the disturbance check at the end of every run shows how the kept student does when one object is moved. The result says which kind was kept (see "Students that plan from the start" and "Disturbance check").

## Requirements on the scene

A scene is checked before any training (the preflight). It stops at the first blocker.

| Blocker | Meaning |
|---|---|
| `no_controller` | No `step_control`, or no actuators. |
| `no_task_checks` | `measure_outcome` returned no checks. |
| `too_large` | More than 512 observation values or 64 actuators. |
| `state_writes` | The controller changed simulator state other than `data.ctrl`: at the nominal start, on a test start, or in any episode of a run, whichever policy was driving. |
| `teacher_fails_nominal` | No writes were detected and the controller fails its own checks, or does not finish the nominal episode (it raised an error, or the simulation became unstable). The message quotes the cause. |
| `model_mutated` | The MuJoCo model changed during the episode. |
| `judge_mutates_state` | `measure_outcome` changed simulator state. |
| `trivial_task` | Every task check passes when the robot does nothing: at the nominal start, on more than half of the test starts, or on so many of a run's candidate starts that too few are left. |
| `control_rate_insufficient` | Replaying the controller's logged commands fails at the scene rate, 50 Hz and 100 Hz. |
| `truncated` | The episode was cut short by the physics step limit. |
| `nothing_randomized` | Nothing differs between episodes. |
| `invalid_starts` | Fewer than 4 of 6 test starts were physically valid (a moved object started in contact with something or did not stay at rest), or a run could not find enough distinct starts. The message offers the author's fix (space the objects apart) before narrowing the range. |
| `open_loop_teacher` | The controller sent the same commands on every varied test start, or on every evaluation start of a run. Commands count as the same when they differ by less than 0.01% of the actuator's control range, so float noise does not pass for reacting. |
| `weak_teacher` | The controller passed fewer than half of the valid test starts, or fewer than half of a run's development or held-out starts. |
| `invalid_randomization` | The randomization named a body that the harness cannot move. |
| `runner_error` | The sandbox could not run an episode (an infrastructure failure, not a property of the scene). The preflight reports it as a blocker; a run that meets it ends `failed` with `error_type: "runner_error"`, not `blocked`. |

Warnings do not block a run:

| Warning | Meaning |
|---|---|
| `idle_passing_checks` | Some checks pass when the robot does nothing. |
| `idle_passing_starts` | On some test starts every check passes when the robot does nothing. A run replaces such starts. |
| `replay_suffices` | Replay passed every test start the controller passed, so expect a tie. |
| `control_rate_limits_starts` | On some test starts the controller's own commands, held one per control tick at the highest candidate rate, did not pass. No student can pass such a start, so expect the student to stay below the controller. It carries a fix request. |
| `replay_beats_teacher` | Replay passed more test starts than the controller did, so expect replay to tie or beat the student. It carries a fix request. Shown instead of `replay_suffices` when both hold. |
| `checks_changed` | The scene is a revision of another scene and its task checks are not the same code as the parent's (see "Revisions"). |
| `duplicate_check_ids` | A check id collides with a built-in check or with another check. |
| `shadow_teacher_error` | The scripted controller raised an error while another policy was driving. |

The blockers are checked in this order at the nominal start: state writes, model edits and a judge that writes state first, then an episode that did not finish, then missing task checks. The runner does not call `measure_outcome` for an episode that stopped early, so the order keeps a controller that raised from being reported as "no task checks".

**Why any state write blocks.** The rollout runner reverts every write other than `data.ctrl`, so physics is never assisted. That is not enough to accept the scene: task checks can read controller memory (`ctx`), which cannot be reverted, so a reverted write can still decide a check. An episode in which a write was detected never counts as passed, for any policy.

**When the shadowing controller raises.** During replay, student and do-nothing episodes the scene's controller keeps running as a shadow, so the values it records in `ctx` stay current. If it raises, it is switched off for the rest of the episode and its records stop. A check that reads them would then read stale values, so such an episode was **not judged**.

- It never counts as a pass (`fail_reasons` contains `shadow_error`).
- It is not evidence that the driving policy failed either. The scene's code decides when it raises, and what replay does differs from what a student does, so a controller can raise under replay only. Counting those episodes as replay failures gave the student wins it had not earned.
- So the verdict must hold with every unjudged episode counted against it. For `student_better`, an unjudged replay episode counts as a replay pass and an unjudged student episode as a student failure; for `replay_better` it is the other way round. Leaving the unjudged starts out would not be enough: a controller that raised exactly where replay was winning would hide replay's wins.
- Each split stores the number of these episodes as `shadow_errors`, held-out rows carry `not_judged`, `paired_vs_replay.not_judged` counts the starts left out of the four paired counts, and the result sentence says how many there were.

**What the scene's code is told.** Nothing about which episode it is in.

- `ctx` holds a per-episode random generator (`ctx["rng"]`) and nothing else from the harness. It used to hold the rollout seed, which says whether an episode is a test start, a training start or a held-out start.
- That generator, the generator passed to a scene's `randomize` hook, and the global `random` and `np.random` streams are seeded from a SHA-256 digest of the seed, not from the seed. They repeat for the same seed in every mode, so the teacher, replay and a student see the same start.
- The harness still draws the object offsets from the seed itself, so a seed gives the same start as before.

**The scene check's gates also run on the starts a run is scored on.** The scene check looks at the nominal start and six test starts. A run then repeats its gates on its own development and held-out starts:

- the do-nothing policy is run on every candidate start, and a start where it passes every task check is not used (`dropped_starts.idle_pass`); another candidate is drawn instead;
- the scripted teacher must pass at least half of the development starts and half of the held-out starts (`weak_teacher`), and its commands must differ from the nominal ones on at least one of them (`open_loop_teacher`);
- a state write, a model edit or a judge that writes state, in any episode of the run and under any policy, ends the run as `blocked`.

These read the scripted teacher's and the do-nothing policy's episodes only, before any student exists, so they cannot favour a student.

**Fix request.** A notice can carry a `fix_prompt`: a request to paste into Scene Builder as a follow-up.

- `state_writes`, `open_loop_teacher` and `nothing_randomized` carry the general one: the first four controller rules from the Scene Builder authoring prompt, phrased as a request to rewrite the controller while keeping the same checks.
- `teacher_fails_nominal`, `control_rate_insufficient`, `invalid_starts` and `weak_teacher` (from the scene check and from a run's own starts), and the warning `replay_beats_teacher`, each carry a request of their own. It states what the check found (the failed checks and what they reported, the rates tried, how many starts were valid or passed, at which range), what to change, and the same four rules.
- Every request says to keep the same `measure_outcome` check ids and thresholds, and not to loosen, move or remove a check to make it pass.
- These four blockers had no request before. They were the only blockers met on 40 authored scenes (20 blockers, see "Authored scenes, end to end"), where the follow-up was typed by hand. The requests themselves have not been tried on an author yet.
- `trivial_task`, `no_task_checks`, `too_large`, `truncated`, `model_mutated` and `judge_mutates_state` carry none.

**Revisions.** A Scene Builder follow-up or edit saves a new scene that keeps its parent's name.

- `GET /api/teacher-student/scenes` gives each option `parent_id`, `revision` (`{index, of}`: 0 is the first scene, revisions are numbered in the order they were made; `null` for a scene with no revisions) and `checks_changed`.
- `checks_changed` is `true` when the revision's task checks are not the same code as its parent's, `false` when they are, `null` when there is no parent program to compare with. The comparison ignores formatting, comments and docstrings. It covers `measure_outcome`, the module-level constants it reads and the module-level functions it calls, one level deep.
- When it is `true` the scene check adds the warning `checks_changed`, and a run stores it with its preflight. This exists because a rebuild can clear a blocker by changing a threshold: in 2 of 18 measured rebuild chains the thresholds changed and nothing said so.
- It does not see a change in what `step_control` records in `ctx` for the checks to read, and it compares with the direct parent only.
- The picker also marks a scene that did not pass its own checks in Scene Builder. Such a scene stays selectable; the scene check decides.

Two example scenes meet the requirements: **Gantry reach** (`gantry-reach`, no robot assets needed) and **Franka pick and place** (`franka-pick-place`, needs the Menagerie Panda assets).

## What a run does

1. **Snapshot and preflight.** The program is frozen as an artifact with its SHA-256. A blocker ends the run with `status: "blocked"` and no checkpoint.
2. **Control rate.** The lowest of the scene's `FREQUENCY`, 50 Hz and 100 Hz at which zero-order-hold replay of the logged commands passes at the nominal start, and at which every test start the controller passed is also passed by playing that start's own commands back, one command held per control tick. The second condition is what catches a rate that is fine at the nominal start and too slow elsewhere in the range (see "Control rate across the range").
3. **Starts.** The harness moves every free object the robot does not carry, within the requested ranges. A start is kept only when it is physically valid, its realized initial state differs from the nominal start and from every start already kept, in any split, and (for development and held-out starts) the do-nothing policy fails at least one task check on it. Seeds:

   | Split | Seed |
   |---|---|
   | Train | `1_000_000 + salt·10_000_000 + iteration·10_000 + i` (relabel rollouts use `i ≥ 1000`) |
   | Development | `2_000_000 + salt·10_000_000 + i` |
   | Held-out | `3_000_000 + salt·10_000_000 + i` |
   | Preflight test starts | `9_000_000 + p·10_000_000 + i`, with `p` drawn at random once per data folder |

   `salt` is `int(run_id[:6], 16) % 900_000`. The test starts used to be the six fixed seeds `9_000_000` to `9_000_005`, which a scene could be written to recognise. `p` is kept in the data folder (`teacher-student-probe-salt.json`), so the scene check a user sees and the one a run repeats use the same six starts, also after a restart. It used to be drawn again by every server process: two authored scenes were shown as eligible (4 of 6 valid starts; controller 4 of 6) and then blocked at run start by another server process (2 of 6 valid; controller 1 of 6). Two runs with different salts share no seed in any split. (Before this, the salt was added without the factor, so salts `s` and `s + 1` shared all but one start of every split.) Up to three times the requested number of candidates are tried; a shortfall ends the run as `invalid_starts`.
4. **References on the same starts.** The scripted teacher, open-loop replay of the nominal commands, and a 1-demo student trained on the nominal episode with default settings. The nominal start is never an evaluation start.
5. **Iterations.** Brief → plan → demonstrations on train starts (kept only when the teacher passed and the start was valid) → optional relabels → training → development evaluation → held-out evaluation.
   - A plan can ask for several students: `train_seeds` (1 to 5) of each kind in `state_inputs` (`current`, `start` or both). They are trained on the same data. Each is run on the development starts, and the one with the most passes is kept (then the fewest failed checks, then a `current` student before a `start` one, then the first seed).
   - Only the kept student is run on the held-out starts, after it has been chosen. The others leave no checkpoint and no policy record. The iteration's `candidates` list shows every student with its development result.
6. **Selection between iterations.** The highest development pass rate wins. When two iterations pass the same number of development starts, the one that failed fewer checks on them wins (a student that lifts the cube and drops it fails one check, one that never grasps it fails two); a full tie keeps the earlier iteration. The loop stops when the development rate reaches the target. The held-out split is never read for a decision, and the planner brief is built from development-side values only.
7. **Result.** Computed from the held-out split. `student_better` requires more starts won by the student than by replay and a one-sided exact sign test p below 0.05; `replay_better` is the mirror; anything else is `no_difference`, which means a difference was not established, not that the two are equal. When the scripted teacher passed on no start that replay failed, the result says that the range does not test reacting to the scene.
   - `student_better` compares the student with replay only. It was returned for students at 6 and 7 of 16 held-out starts against a teacher at 16 and 11. When the student passed fewer held-out starts than the scripted teacher, the sentence now says so with both counts, and the tab shows "Below the scripted teacher" next to the verdict.
   - An episode that was not judged (see "When the shadowing controller raises") is counted against the verdict it would support. With none, this is the plain paired test.
   - `paired_vs_replay.p_value` is the unrounded one-sided p for the side that won more starts, and `p_value_direction` says which side that is (`student_over_replay` or `replay_over_student`). The sentence names the direction and prints `p < 0.000001` instead of rounding a small p to zero. `p_value_two_sided` is stored next to it.
   - Because either one-sided test can give a verdict, a run with no real difference ends `student_better` or `replay_better` up to 10% of the time, not 5%.
   - **Disturbance check.** After the verdict, the scripted teacher and the kept student are run once more on the held-out starts with one object moved during the episode. `result.disturbance` holds `{pos_xy_m, starts, moved_in_both, teacher: {episodes, passes}, student: {episodes, passes}, student_state_input, sentence}`; it is `null` when the nominal episode gave no time to move anything. It is never used for a decision.
   - A code-scene run needs at least 5 held-out starts (422 otherwise): with 4, a 4–0 sweep is p = 0.0625, so no verdict other than `no_difference` could be reached.

An episode the sandbox could not run (after one retry) is never counted as a pass or a fail. In an evaluation split it fails the run as `runner_error`. Among training episodes it is dropped and counted, and the run fails if more than a quarter of an iteration's attempts are lost.

### Planner

- `planner: "claude"` asks Claude Code for a `CodeTeacherPlan` each iteration. It needs a saved Claude Code login on the backend machine.
  - The brief it gets holds development-side values only: `scene` (with `nominal_command_steps`: when the controller's commands jump in the nominal demonstration), `references`, `limits`, `dev_starts` (every development start with its offsets, named by position, never by seed) and `history`.
  - Each `history` entry has the plan, the dataset and synthesis counts, a few training metrics, `train_range` (the realized range of everything collected), `candidates` (the training seeds already used), `dev` (counts), every failed development start with what its failed checks reported (`notes`), and `gap_to_controller` (how far the student's commands were from the controller's in six parts of the episode, failed against passed starts).
  - If the planner fails after iteration 1 (a time-out, an unusable reply), the run ends `completed` with the best student so far. `result.planner_stopped` is `{iteration, reason}` and the result sentence says so. A failure before iteration 1 fails the run.
  - On the wide ranges measured below it did not do better than the default plan.
- `planner: "default"` uses a fixed plan and no LLM.
  - Iteration 1: 24 demonstrations over the evaluation range, and two students trained on them: one that reads the current state and one that reads the start state only.
  - A later iteration runs only while the best student is under the development target: 32 more demonstrations over a 10% wider range, and two students of each kind with different training seeds.
  - Relabel rollouts are off in every iteration. They made the pick-and-place student worse (see "What was tried").

The plan may set the number of new demonstrations (0–64; 0 trains on the data already collected, for an iteration that only adds relabels or only tries other training seeds or settings), the demonstration range relative to the evaluation range (0.5–1.5), a friction range, the number of relabel rollouts (0–16, default 0), the number of training seeds (1–5, default 1), the kinds of student to train (`state_inputs`, default `["current"]`; the default plan asks for both) and the student's training settings. It cannot change the evaluation ranges, the evaluation starts or the checks.

### Student

| Setting | Default |
|---|---|
| Observation | Time phase, `qpos`, `act`, `sensordata`. Velocities are off (`use_qvel: false`). |
| State input (`state_input`) | `current`: the observation of each tick. `start`: the observation of the episode's first tick, held for the whole episode, with the current time phase. |
| Command table (`command_table`) | Off for a `current` student. Always on for a `start` student: the mean command of the training episodes at each tick is stored with the checkpoint, the network is trained on what is left, and the student's command is the table row plus the network output. |
| Feature scale | Standard deviation with a floor of 0.05 raw units. |
| Network | Residual GELU MLP, hidden 128, 2 blocks. |
| Output | 8 absolute commands per prediction, 4 executed before predicting again. These are ticks at 50 Hz or below; above 50 Hz both are scaled to keep the same time horizon (16 and 8 at 100 Hz, 16 at most). |
| Training | AdamW, 120 epochs, batch 128, learning rate 3e-3, seed 7. Noise of 0.02 scaled units is added to the state features and never to the time phase. |
| Validation | Whole episodes held out (10%, at least one) when there are at least five; otherwise the validation metric is `null`. |

## API

| Request | Purpose |
|---|---|
| `GET /api/teacher-student/scenes` | Code scenes, with `selectable` and a `reason` when not, `verification_status` (the scene's own Scene Builder checks), and `parent_id`, `revision` and `checks_changed` (see "Revisions"). |
| `POST /api/teacher-student/scenes/{scene_id}/preflight` | Body `{randomization?}`. Returns the preflight report. It runs about 21 sandboxed episodes before it answers (the nominal ones, then the scripted teacher, open-loop replay and the do-nothing policy on each of six test starts). If the caller closes the request, the check stops and frees its rollout slots (the abandoned request is answered 499). |
| `POST /api/teacher-student/examples/{key}` | Creates an example scene (`gantry-reach` or `franka-pick-place`). |
| `POST /api/teacher-student/runs` | Starts a run. With `source_scene_id`, `scene` and `task_id` must be absent (422 otherwise) and `eval_horizon_steps` is ignored. Without it, `randomization` is ignored. |

- `randomization`: `{pos_xy_m: 0–0.30 (default 0.05), yaw_deg: 0–180 (0), friction_scale: [lo, hi] within [0.25, 2.0] ([1, 1]), bodies: null | [names]}`.
- `POST /runs` returns 409 when `planner` is `"claude"` and Claude Code is not signed in, and when four runs are already queued or running.
- Run `status` is one of `queued`, `running`, `completed`, `cancelled`, `failed`, `blocked`, `interrupted`. A failed run stores `error` and `error_type`.
- `POST /runs/{id}/cancel`: a run that has not started is marked `cancelled` at once and stops counting towards the four-run limit. A running run stops at its next check.
- **Server stop.** On shutdown the server asks its runs to stop and waits up to 5 seconds for the worker to stop its rollout subprocess, remove its job folder and any half-written checkpoint, and record the run. Runs stopped this way, and runs still queued, become `interrupted`; `cancelled` is kept for a cancel the user asked for. A rollout subprocess also stops itself, and removes its job folder, when its server process is gone, and has its own wall-clock limit (the episode timeout plus 5 seconds).
- **Several servers on one data folder.** Each run records the server process that queued it, and each server holds a lock file under `locks/` in the data folder while it lives. At startup a server marks a run `interrupted` only when no live server owns it. Runs queued by a server that predates this (no `owner_token`) are still marked at any startup.
- A fixture run activates its best checkpoint only when it ends `completed` and its record still says `running` at that point (another server has not changed it).
- `GET /policies` and `GET /status` do not return the checkpoint folder's host path. Code-scene policy records store the folder name only.

### Start a run without an LLM

```sh
curl -s -X POST http://127.0.0.1:8788/api/teacher-student/examples/gantry-reach
curl -s -X POST http://127.0.0.1:8788/api/teacher-student/runs -H 'content-type: application/json' -d '{
  "name": "Gantry", "source_scene_id": "<scene id>", "planner": "default",
  "randomization": {"pos_xy_m": 0.08}, "max_iterations": 3, "dev_episodes": 8, "holdout_episodes": 8
}'
```

## Measured results

Everything here was measured through the product code and the sandbox runner on one 14-core laptop that was also running other jobs. The samples are small.

### Default plan, on starts no setting was chosen on

- Settings: `planner: "default"`, up to 3 iterations, 8 development starts (the API default), 2 rollout workers (the default).
- Every setting was chosen on seed salts 1 to 6. The salts below were run once each, after the code was frozen.

**Franka pick and place**, ±5 cm, 50 Hz, 16 held-out starts:

| Seed salt | Scripted teacher | Replay | 1-demo student | Best student | Student-only / replay-only starts | Verdict | Wall time |
|---|---|---|---|---|---|---|---|
| 101 | 16/16 | 7/16 | 1/16 | 16/16 | 9 / 0 (p = 0.0020) | `student_better` | 77 s |
| 102 | 16/16 | 4/16 | 1/16 | 15/16 | 11 / 0 (p = 0.00049) | `student_better` | 67 s |
| 103 | 16/16 | 4/16 | 0/16 | 16/16 | 12 / 0 (p = 0.00024) | `student_better` | 67 s |
| 104 | 16/16 | 3/16 | 0/16 | 16/16 | 13 / 0 (p = 0.00012) | `student_better` | 67 s |
| 105 | 16/16 | 3/16 | 0/16 | 16/16 | 13 / 0 (p = 0.00012) | `student_better` | 68 s |
| 106 | 16/16 | 4/16 | 0/16 | 16/16 | 12 / 0 (p = 0.00024) | `student_better` | 70 s |
| 107 | 16/16 | 3/16 | 0/16 | 16/16 | 13 / 0 (p = 0.00012) | `student_better` | 170 s |
| 108 | 16/16 | 4/16 | 1/16 | 16/16 | 12 / 0 (p = 0.00024) | `student_better` | 67 s |

- All eight runs ended `student_better`. The median best student passed 16 of 16 held-out starts and the worst 15 of 16.
- Seven runs stopped after iteration 1 with 8 of 8 development starts.
- In run 107 the iteration-1 student passed 7 of 8 development starts (15 of 16 held-out), so iteration 2 ran: each of its three students passed 8 of 8 development starts, and the kept one passed 16 of 16 held-out. That is why the run took 170 seconds.
- The opt-in test (`STUDIO_SLOW_TESTS=1`, salt 2024, also never tuned on) gave teacher 16/16, replay 5/16, 1-demo 0/16, best student 16/16, `student_better` (11 / 0, p = 0.00049).

**Gantry reach**, ±8 cm, 25 Hz, 8 held-out starts:

| Seed salt | Scripted teacher | Replay | 1-demo student | Best student | Student-only / replay-only starts | Verdict | Wall time |
|---|---|---|---|---|---|---|---|
| 101 | 8/8 | 0/8 | 0/8 | 8/8 | 8 / 0 (p = 0.0039) | `student_better` | 9 s |
| 102 | 8/8 | 0/8 | 0/8 | 8/8 | 8 / 0 (p = 0.0039) | `student_better` | 8 s |
| 103 | 8/8 | 0/8 | 0/8 | 8/8 | 8 / 0 (p = 0.0039) | `student_better` | 8 s |
| 104 | 8/8 | 1/8 | 1/8 | 8/8 | 7 / 0 (p = 0.0078) | `student_better` | 8 s |

Each of these four gantry runs stopped after iteration 1. In an independent re-run of 12 more gantry runs on fresh salts, 1 needed a second iteration; all 12 ended `student_better` at 8/8, with replay and the 1-demo student at 0 to 2 of 8. The same re-run gave 16/16 on all 12 pick-and-place runs (replay 1 to 7 of 16), in 83 to 117 seconds each.

Two more runs were started through the HTTP API with the default plan, so their salts came from the run ids:

| Scene | Seed salt | Scripted teacher | Replay | 1-demo student | Best student | Verdict | Wall time |
|---|---|---|---|---|---|---|---|
| Franka pick and place | 524780 | 16/16 | 2/16 | 0/16 | 16/16 | `student_better` (14 / 0) | 68 s |
| Gantry reach | 338578 | 8/8 | 1/8 | 1/8 | 8/8 | `student_better` (7 / 0) | 9 s |

### Re-measured with the hardening in place

The twelve runs in the two tables above (pick-and-place salts 101 to 108, gantry salts 101 to 104) were run again after the changes described under "What the scene's code is told" and "The scene check's gates also run on the starts a run is scored on".

- Every count and every verdict came out the same as in the tables. The starts are the same starts: the harness still draws them from the seed.
- No start was dropped for passing with the robot idle, and no episode was unjudged, in any of the twelve runs.
- Wall time went up, because the do-nothing policy now runs on every evaluation start and on the six test starts: pick-and-place 78 to 92 seconds (salt 107, two iterations: 173 seconds), gantry 9.5 to 11.3 seconds. The machine was under other load both times, so the difference is approximate.

### Before this change

- The earlier build's integration report counted eight default-plan pick-and-place runs with different salts (4 development starts, one iteration): 1 ended `student_better`, 6 `no_difference` and 1 `replay_better`. The six whose counts were reported had selected students at 13, 4, 7, 0, 5 and 6 of 16 held-out.
- In a ninth run the iteration-1 student passed 8 of 16 held-out but 0 of 4 development starts, tied the 1-demo student and was not kept.
- Reproduced here on salts 1 to 6 with three training seeds each, the old default student passed 348 of 576 starts (32 per student). Individual students ranged from 8 to 32 of 32.

### What made the pick-and-place student unreliable

1. **Every failure was the same.** In all 228 failing episodes of those 18 students the cube was grasped and lifted, and then the student's gripper command rose from 0 (closed) towards open between 2.2 and 2.6 s, in the middle of the lift, and the cube fell. No episode failed to reach or to grasp.
2. **It only happened in closed loop.** Fed the scripted teacher's own trajectories on unseen starts, the same students kept the gripper command during the lift at 11 of 255 or lower, and their arm commands were typically within 0.007 rad of the teacher's. Driving the arm themselves, the typical episode's largest mid-lift gripper command was 49 to 197 of 255, depending on the student. Their own states had drifted from the teacher's: by 2.4 s the arm was on average 1.7 to 1.8 control ticks behind the teacher's schedule (measured on six of the students).
3. **The cause was training noise on the time phase.** The trainer added noise of 0.02 scaled units to every input, including the phase (about two ticks of a 300-tick episode). Removing it from the phase and keeping it on the state features is the fix: 1145 of 1152 starts passed (36 students: salts 1 to 6, six training seeds). The likely mechanism, which fits the lag above: with a blurred clock the student times its commands from the arm's own position, and that lags in closed loop.
4. **The state noise is still needed.** With no noise at all, 18 students passed 220 of 576.
5. **Selection made it worse but was not the cause.** With 4 development starts, a student that passes half its starts scores 0 of 4 one time in sixteen, and a tie kept the earlier student.

### What was tried

All on salts 1 to 6, pick-and-place, 16 development plus 16 held-out starts per student (32). "Old noise" means 0.02 on every input including the phase. Unless noted: 24 demonstrations plus the nominal episode, 120 epochs, 8 commands predicted and 4 executed. One change at a time.

| Configuration | Students (salts × seeds) | Starts passed | Worst student |
|---|---|---|---|
| Old default (old noise 0.02) | 18 (6 × 3) | 348 of 576 | 8 of 32 |
| Old default, the nine students on salts 1 to 3 only | 9 (3 × 3) | 175 of 288 | 11 |
| Old noise 0.05 | 9 (3 × 3) | 97 of 288 | 0 |
| Old noise 0.1 | 9 (3 × 3) | 158 of 288 | 8 |
| Old noise, 48 demonstrations | 9 (3 × 3) | 206 of 288 | 3 |
| Old noise, 240 epochs | 9 (3 × 3) | 187 of 288 | 4 |
| Old noise, 8 of 8 commands executed | 9 (3 × 3) | 186 of 288 | 12 |
| Old noise, 2 of 8 commands executed | 9 (3 × 3) | 205 of 288 | 6 |
| Old noise, 8 of 16 commands executed | 9 (3 × 3) | 269 of 288 | 25 |
| Old noise, then 8 relabelled rollouts | 9 (3 × 3) | 219 of 288 | 15 |
| Old noise, then 8 + 8 relabelled rollouts (two rounds) | 9 (3 × 3) | 246 of 288 | 16 |
| No noise at all | 18 (6 × 3) | 220 of 576 | 0 |
| **State noise 0.02, none on the phase (the new default)** | 36 (6 × 6) | 1145 of 1152 | 29 |
| State noise 0.01, none on the phase | 9 (3 × 3) | 283 of 288 | 27 |
| State noise 0.05, none on the phase | 18 (6 × 3) | 553 of 576 | 25 |
| State noise 0.1, none on the phase | 9 (3 × 3) | 229 of 288 | 20 |
| State noise 0.2, none on the phase | 9 (3 × 3) | 186 of 288 | 17 |
| State noise 0.1, none on the phase, 48 demonstrations | 9 (3 × 3) | 259 of 288 | 27 |
| State noise 0.1, none on the phase, then 8 relabelled rollouts | 9 (3 × 3) | 225 of 288 | 13 |
| State noise 0.1, none on the phase, then 8 + 8 (two rounds) | 9 (3 × 3) | 256 of 288 | 26 |
| State noise 0.1, none on the phase, then 16 relabelled rollouts | 9 (3 × 3) | 220 of 288 | 17 |
| New default, 60 epochs | 9 (3 × 3) | 286 of 288 | 31 |
| New default, 12 demonstrations | 9 (3 × 3) | 274 of 288 | 28 |
| New default, 6 demonstrations | 9 (3 × 3) | 75 of 288 | 0 |
| New default, then 8 relabelled rollouts | 9 (3 × 3) | 253 of 288 | 21 |
| New default, then 8 + 8 relabelled rollouts (two rounds) | 9 (3 × 3) | 285 of 288 | 30 |

The nine students behind the three "new default, then relabelled" rows passed 288 of 288 before any relabel.

A later iteration, starting from a deliberately weak first student (6 demonstrations, 21 of 192 starts over six students). Each row trains seeds 17, 18 and 19 on the six salts:

| Later-iteration data | Students | Starts passed | Worst student |
|---|---|---|---|
| 32 more demonstrations over a 10% wider range (the default plan) | 18 | 576 of 576 | 32 of 32 |
| The same plus 8 relabelled rollouts of the weak student | 18 | 542 of 576 | 24 |
| Only the 8 relabelled rollouts | 18 | 329 of 576 | 11 |

- **Relabels.** With the fixed trainer, 8 relabelled rollouts lowered the pass rate of working students and of the later iteration, so the default plan does not use them. With the old noise they helped (175, then 219, then 246 of 288 over two rounds). The labels were checked: on the same start they equal the scripted teacher's own commands exactly. A likely reason they hurt, not tested separately: this teacher remembers where it grasped the cube, so its command during the carry depends on memory the student cannot observe once it is off the teacher's path.
- **Several training seeds.** Using the old, unreliable students, choosing among three seeds on 8 development starts raised the chosen student's mean from 10.2 to 13.2 of 16 held-out, and on 16 development starts to 13.8 (a simulation over the cached results). With the fixed trainer every seed already passes, so the default plan uses three seeds only in later iterations.
- **Development-set size.** In the same simulation, going from 4 to 16 development starts added 0.5 to 1.1 held-out passes when choosing among two or three seeds. The API default stays 8.
- **The loop recovers from a weak first plan.** Through the product loop on salts 1 to 6, with a first iteration of 6 demonstrations (0 to 3 of 8 development starts) followed by the default plan's later iteration: all six runs ended `student_better` with 16 of 16 held-out, and all 18 later-iteration students passed 8 of 8 development starts. With 8 relabelled rollouts added to that later iteration, the six runs gave 16, 16, 15, 16, 16 and 11 of 16, and one ended `no_difference`.
- **Tuning-salt loops.** The default plan through the product loop on salts 1 to 6: pick-and-place 16 of 16 held-out in all six runs (replay 2 to 6), gantry 8 of 8 in all six (replay 0 or 1). All twelve ended `student_better`.

### Wider ranges, and the Claude planner against the default plan

Measured later, through the product loop on snapshots of this code, on the Franka pick-and-place example. Two harder variants of the same scene were used: **±25 cm**, and **±20 cm with ±45° yaw and friction ×0.5–1.5**. Runs used 16 development and 24 held-out starts and 3 iterations. The scripted teacher passed 21 to 24 of 24 held-out starts and replay 0 to 2.

**At the shipped range (±5 cm) there was nothing left to improve.** All 12 runs reached 8 of 8 development and 16 of 16 held-out starts at iteration 1, so iterations 2 and 3 never ran. Replay passed 0 to 7 of 16.

| Planner | Seed salts | Iteration-1 plan | Held-out |
|---|---|---|---|
| Default | 201–204 (before the brief changes) | 24 demonstrations, 1 training seed | 64/64 |
| Claude, earlier brief | 201–204 | 32 demonstrations, range ×1.1, 2 seeds | 64/64 |
| Claude, current brief | 501–504 | 24 demonstrations, 3 seeds | 64/64 |

**On the wide ranges, later iterations beat the first.** Default plan, salts 501 to 504 (used for nothing else), held-out passes of 24 at iterations 1, 2, 3:

| Seed salt | ±25 cm | ±20 cm + yaw + friction |
|---|---|---|
| 501 | 9, 16, 17 | 5, 17, 17 |
| 502 | 13, 18, 16 | 11, 16, 17 |
| 503 | 15, 18, 21 | 11, 18, 21 |
| 504 | 12, 17, 17 | 4, 14, 16 |
| Sum of 96 | 49 → 69 → 71 | 31 → 65 → 71 |
| Kept student (chosen on development starts) | 70/96 | 70/96 |

- **Most of the rise is the amount of data.** Iteration 1 has 24 demonstrations and one training seed; iterations 2 and 3 have about 56 and 88 and the best of three seeds. An offline grid on other seeds agrees: at ±20 cm with yaw and friction, 24 demonstrations gave 31% of starts, 56 gave 62%, 88 gave 66% and 152 gave 73%.
- **What changed in the failures** (one default run classified, ±20 cm with yaw and friction): at iteration 1, six of seven failed development starts never grasped the cube; at iteration 2 three starts failed.
- **It plateaus.** Iteration 3 added little (69 → 71 and 65 → 71 of 96). Summed over salts the kept students passed about 73% of starts, and single runs ranged from 16 to 21 of 24 (67 to 88%), against a teacher at 92 to 100%. So `student_better` on these ranges means better than replay (0 to 2 of 24), not as good as the controller.
- **No plan lever broke the plateau** in the offline grid (32 scoring starts, two training seeds per cell, so a cell is within a few starts of seed noise):
  - More demonstrations at ±25 cm: 24 gave 52%, 56 gave 77%, 88 gave 69%, 152 gave 56%.
  - Relabel rollouts (before, after 16, after 16 more): ±25 cm with 152 demonstrations 56% → 73% → 66%; with 88: 69% → 69% → 72%; with 56: 77% → 66% → 70%. At ±20 cm with yaw and friction, with 88: 66% → 64% → 61%; with 152: 73% → 69% → 69%.
  - Training settings at ±20 cm with yaw and friction and 56 demonstrations (defaults 62%): 240 epochs 69%, hidden 256 70%, batch 64 72%, noise 0.05 56%, learning rate 0.001 62%.
  - A demonstration range of ×1.1 against ×1.0: 64% against 62%, 69% against 66%, 78% against 77%, 66% against 69%.
  - Two students that differ only in training seed differed by up to 8 of 32 starts.
- The remaining failures are mostly "grasped, then the gripper opens during the carry". That is a property of the trainer, which was not changed here.

**The Claude planner did not beat the default plan.** Kept-student held-out passes:

| Setting | Seed salts | Claude planner | Default plan |
|---|---|---|---|
| Earlier brief, ±25 cm | 401–404 | 71/96 | 73/96 |
| Earlier brief, ±20 cm + yaw + friction | 401–404 | 71/96 | 72/96 |
| Current brief, ±25 cm (salts that were visible while the brief was edited) | 401–404 | 78/96 | 73/96 |
| Current brief, ±20 cm + yaw + friction (same caveat) | 401–404 | 70/96 | 72/96 |
| Current brief, ±25 cm, fresh salts | 501–502 | 35/48 | 32/48 |
| Current brief, ±20 cm + yaw + friction, fresh salt | 501 | 15/24 | 17/24 |
| Current brief, ±15 cm, fresh salt | 501 | 19/24 | not run |

- Every difference is inside seed noise.
- A three-iteration run took 525 to 606 seconds with the default plan and 1009 to 1706 seconds with the Claude planner (three rollout workers, a loaded machine).
- Fresh Claude runs per iteration, held-out of 24: ±25 cm salt 501: 10, 11, 17; salt 502: 18, 18, 15; ±20 cm with yaw and friction, salt 501: 12, 15, 15.
- **Its written diagnosis was mostly right, and did not lead to a remedy that works.** The development failures of three fresh Claude runs were re-run and classified from the cube's trajectory. Five of six written diagnoses matched start by start. One called three slipped grasps reach failures. Relabel rollouts chosen for "lifted, then dropped" gave 10 → 11 and 18 → 15 held-out.
- **What the planner contributes as measured:** a larger first iteration (56 to 64 demonstrations, so its iteration 1 starts higher) and an accurate description of the failures. Not a higher final pass rate.
- All 60 completed loop runs across both planners and all variants ended `student_better`.
- Gantry with the Claude planner, salts 201, 211, 212: 8 of 8 held-out at iteration 1 each.

Not measured: the Claude planner on four fresh salts of a wide range (two at ±25 cm and one at ±20 cm with yaw and friction were finished; two more were stopped mid-run and three never started); the default plan at ±5 cm on fresh salts under the current code; whether the numbers quoted in the planner's prompt, which were measured on this same scene, help or mislead on another scene; a Claude-planner run started through the HTTP API.

### Control rate across the range

The wide-range shortfall above turned out to be mostly a control-rate limit, not a learning limit.

- **What was wrong.** The control rate was chosen at the nominal start only (50 Hz for the pick-and-place example). At ±25 cm, on starts with the cube within about 30 cm of the robot base, playing the controller's *own* commands for that start back at 50 Hz failed on 5 of 5 starts, and passed on 26 of 26 other starts. No student can pass a start that the controller's own commands cannot pass. At 100 Hz the same playback passed 31 of 31.
- **What it was not.** Each of these left the same near-base starts failing at 50 Hz: driving the gripper from the teacher's time table, snapping the gripper command to the teacher's levels, more epochs or a larger network (both made it worse: 10 and 13 to 18 of 32 against 23 to 27), less input noise, and giving the student the starting state as an extra input, with or without the current state. Starts close to a demonstration (0.1 to 0.4 cm away) failed as often as others.
- **What changed.** The scene check now plays each test start's own controller commands back at the chosen rate. If a start the controller passed does not pass that way, the check is repeated at the next rate up. When no candidate rate works, the warning `control_rate_limits_starts` says how many test starts are affected. Above 50 Hz a plan's `chunk_size` and `execute_steps` are scaled to keep the same horizon in seconds (at 100 Hz, 8 and 4 ticks passed 25 and 22 of 32; 16 and 8 passed 28, 28 and 28).

Through the product loop on the final code, default plan, seed salts 701 to 704 (used by nothing else), 16 development and 24 held-out starts, up to 3 iterations:

| Range | Salt | Control rate | Teacher | Replay | Held-out by iteration | Kept student |
|---|---|---|---|---|---|---|
| ±25 cm | 701 | 100 Hz | 22/24 | 1/24 | 15, 20, 22 | 22/24 |
| ±25 cm | 702 | 100 Hz | 22/24 | 0/24 | 18, 20 | 20/24 |
| ±25 cm | 703 | 50 Hz | 23/24 | 0/24 | 14, 20, 21 | 21/24 |
| ±25 cm | 704 | 100 Hz | 23/24 | 0/24 | 12, 19, 18 | 19/24 |
| ±20 cm + yaw + friction | 701 | 100 Hz | 21/24 | 0/24 | 12, 19, 21 | 19/24 |
| ±20 cm + yaw + friction | 702 | 100 Hz | 24/24 | 0/24 | 8, 21 | 21/24 |
| ±20 cm + yaw + friction | 703 | 100 Hz | 23/24 | 0/24 | 11, 21, 20 | 20/24 |
| ±20 cm + yaw + friction | 704 | 100 Hz | 24/24 | 0/24 | 8, 17, 21 | 21/24 |

- **Kept students:** 82 of 96 at ±25 cm and 81 of 96 with yaw and friction, against 70 of 96 for both before the change (salts 501 to 504). The teacher passed 90 and 92 of 96, so the student went from about three quarters of the teacher's passes to about nine tenths. All eight runs ended `student_better`.
- **The comparison is not paired.** The before and after runs use different seed salts, so the starts differ. The offline measurement on one fixed set of 32 starts is the paired one: 22 to 27 at 50 Hz, 28 on each of three training seeds at 100 Hz.
- **The check can miss.** In these runs it used the six test starts only: salt 703 at ±25 cm drew none close to the base and stayed at 50 Hz. It now uses 18 starts (the six plus twelve more that serve only this check), which takes the chance of missing a region that covers a fifth of the range from about one in four to about one in fifty. With yaw and friction, one of six test starts did not reproduce even at 100 Hz in two of the four runs, and the warning was shown.
- **Cost.** A 100 Hz run has twice the ticks per episode. These runs took 255 to 489 seconds on a loaded laptop running two at a time.

### Observing through the robot's camera

Every Menagerie robot loaded with `load_robot_xml` carries a camera named `robot_view` (wrist on the Franka, head on the G1, nose on the Go2), and the Scene Builder viewer can look through it. A run can ask the student to observe through that camera instead of reading simulator state: `"student_observation": "robot_view"` in the run request, or "Student observes: Robot camera" in the tab.

- **What the student then reads:** the time phase, the robot's own joint positions, and for each movable object four values from the camera: seen or not, and the object's position in the camera's frame. An object counts as seen while its centre is inside the field of view and nothing stands between it and the camera. While it is not seen the last seen position is kept (zeros before a first sighting). The objects' poses in the simulator and the scene's sensor values are masked out.
- **What this is not:** it is an ideal detector computed from the simulator, not pixels. It removes the exact world-frame object pose from the student's input and replaces it with what a perfect vision system on the robot could report. Detection noise, missed detections and the detector itself are not modelled.
- **Blocker and warning:** a run that asks for it on a scene without a `robot_view` camera, or without a movable object, ends blocked with `no_robot_view`. When an object is not in view at the nominal start the run carries the warning `objects_not_in_view`. The scene check lists, per object, whether it is in view at the start and for how much of the nominal episode.

Franka pick and place, ±5 cm, default plan, 16 held-out starts, the same starts for both students (seed salts 801 to 804):

| Seed salt | Teacher | Replay | Student reading simulator state | Student observing through `robot_view` |
|---|---|---|---|---|
| 801 | 16/16 | 6/16 | 16/16 | 15/16 |
| 802 | 16/16 | 5/16 | 16/16 | 16/16 |
| 803 | 16/16 | 3/16 | 16/16 | 16/16 |
| 804 | 16/16 | 0/16 | 16/16 | 16/16 |

The wrist camera sees the cube for the whole nominal episode in this scene. Every run ended `student_better` after one iteration.

At ±15 cm (two seed salts, 16 development and 24 held-out starts, control rate raised to 100 Hz by the scene check, the same starts for both students):

| Seed salt | Teacher | Replay | Reading simulator state, held-out by iteration | Through `robot_view`, held-out by iteration |
|---|---|---|---|---|
| 811 | 24/24 | 1/24 | 24, 24 | 19, 21, 24 |
| 812 | 24/24 | 1/24 | 24 | 23, 23 |

The camera student ended at 24 and 23 of 24, against 24 and 24. It needed more iterations to get there. No scene where an object starts out of the camera's view has been measured, and nothing wider than ±15 cm.

### Authored scenes, end to end

40 ready "Physics ..." scenes written by four authoring models were copied from the live backend to a private one, and one more was authored from scratch there ("A Franka Panda picks up a small cube from the table and places it in a bin.", Claude, ready in 55 seconds with one build). Everything below ran at ±5 cm, default plan, 16 held-out starts, on a machine with a load average of 25 to 96.

**Reaching eligible: 34 of 41.**

- 21 were eligible at the first scene check (20 of the 40, and the scratch scene).
- 20 were blocked: `teacher_fails_nominal` 8, `invalid_starts` 6, `control_rate_insufficient` 4, `weak_teacher` 2. None of these blockers carried a fix request then, so the follow-up sent to the author was the blocker message plus "Please fix the scene so it passes that check. Keep the same task."
- 13 of the 20 became eligible after follow-ups: 8 after one rebuild, 3 after two, 2 after three.
- 7 did not: 3 were still blocked after three rebuilds, 2 ended with the author timing out twice, and 2 chains were left unfinished.
- Of 36 follow-up builds, 32 returned a scene and 4 hit the 300-second limit of one Claude turn. A returned rebuild took 55 to 792 seconds.
- Narrowing the range instead of asking the author was a poor substitute for `invalid_starts`: two scenes became eligible only at ±0.5 cm and ±1 cm, both with `replay_suffices`. Asking the author made three scenes eligible at ±5 cm.

**Runs: the student beat replay on 11 of the 17 that completed.** Held-out passes of 16:

| Scene (author label) | Rebuilds | Verdict | Best student | Replay | Scripted teacher |
|---|---|---|---|---|---|
| Scratch Franka cube to bin | 0 | `student_better` | 16 | 2 | 16 |
| gear-assembly (fable) | 1 | `student_better` | 14 | 0 | 16 |
| pack-box (astra62) | 2 | `student_better` | 12 | 0 | 15 |
| tool-case (astra) | 1 | `student_better` | 15 | 6 | 16 |
| tool-case (astra62) | 1 | `student_better` | 14 | 0 | 16 |
| palletize (opus) | 1 | `student_better` | 16 | 1 | 16 |
| g1-shelf (astra) | 2 | `student_better` | 16 | 8 | 16 |
| g1-factory (astra62) | 1 | `student_better` | 7 | 1 | 11 |
| pack-box (astra) | 0 | `student_better` | 14 | 6 | 16 |
| palletize (astra) | 0 | `student_better` | 16 | 0 | 16 |
| tool-case (fable) | 0 | `student_better` | 6 | 0 | 16 |
| g1-factory (astra) | 1 | `no_difference` (p = 0.0625) | 6 | 1 | 16 |
| dual-handover (astra) | 2 | `no_difference` | 0 | 3 | 16 |
| pack-box (opus) | 0 | `no_difference` | 1 | 0 | 16 |
| conveyor-pack (opus) | 0 | `no_difference` | 2 | 0 | 16 |
| conveyor-pack (astra) | 0 | `no_difference` | 16 | 16 | 16 |
| go2-soccer (astra) | 0 | `replay_better` | 0 | 14 | 12 |
| pack-box (fable) | 0 | blocked at run start, `invalid_starts` | – | – | – |
| tool-case (opus) | 0 | blocked at run start, `weak_teacher` | – | – | – |

- 15 of the 34 eligible scenes were never run, so this is not a result for every eligible scene.
- The 1-demo student passed 0 of 16 on every completed run except the scratch scene (1 of 16).
- Run wall time was 124 to 875 seconds (median 438 seconds over 17 runs) under that load.
- The student kept on the development starts was not the best on the held-out starts in 3 runs (12 kept with a 15 available, 6 with a 9, 6 with a 7). That is the cost of never choosing on held-out starts with 8 development starts; it is left as it is.
- `replay_suffices` behaved correctly: conveyor-pack (astra) carried it and ended in a 16 against 16 tie.
- The Claude planner on the scratch scene (earlier brief, two runs): both `student_better` at 16 of 16 against replay at 1 of 16. The default plan also reached 16 of 16 at iteration 1, so this shows no gain from the planner.

**What these runs changed in the product:**

| Found | Change |
|---|---|
| All 20 blockers came without a fix request. | The four codes met now carry one that names the cause and keeps the check ids and thresholds. |
| "Narrow the range" was the only advice for `invalid_starts`. | The message says an object started in contact or did not rest, and offers the author's fix first. |
| Two scenes were eligible, then blocked at run start by another server process. | The six test starts are kept per data folder. |
| A rebuild changed check thresholds in 2 of 18 chains and nothing flagged it. The g1-shelf (astra) 16 of 16 is on changed checks, and dual-handover (astra) loosened a tolerance from 0.022 to 0.025 m. | Warning `checks_changed`, and `checks_changed` on the scene list. |
| "Try a shorter prompt or switch to GPT-6 Astra" was the time-out message for a three-sentence follow-up. | The message says the turn ran out of time and to retry. A code-scene authoring turn may now take 600 seconds instead of 300. |
| `student_better` was shown for students at 6 and 7 of 16. | The result sentence and the tab say when the student is below the scripted teacher. |
| go2-soccer (astra) was eligible with the controller at 3 of 6 test starts and replay at 5, no warning, and ended `replay_better` after 791 seconds. | Warning `replay_beats_teacher`. |
| All 61 ready scenes were selectable, 8 of them had failed their own checks, and 16 names were shared by up to 3 scenes. | The picker marks scenes that did not pass their own checks and numbers revisions. |

None of these changes was re-measured on the authored scenes: they are covered by unit tests only. Whether the new fix requests do better than the hand-typed follow-up, and whether 600 seconds is enough for the rebuilds that timed out, is not known.

### Authored scenes, re-run on the later code

All 45 ready "Physics ..." scenes written by the four models, plus one Franka cube-to-bin scene authored from a plain prompt, were taken through the same path again on the code as of the control-rate change (state-reading student, default plan, ±5 cm, 8 development and 16 held-out starts, up to 3 iterations). Blocked scenes were sent the product's own fix request, up to three times, with Claude Opus 5.5 as the author.

**Reaching eligible**

| | Scenes |
|---|---|
| Eligible at the first scene check | 20 of 45 |
| Eligible after one rebuild | 14 |
| Eligible after two rebuilds | 5 |
| Still blocked after three rebuilds | 5 (four `teacher_fails_nominal`, one `weak_teacher`) |
| Author did not finish | 1 |

- First blockers: `invalid_starts` 9, `teacher_fails_nominal` 8, `control_rate_insufficient` 7, `weak_teacher` 1.
- 41 fix requests were sent, all the product's own text. 39 came back with a scene and 26 of those passed their own verification. By blocker: `control_rate_insufficient` 8 of 8 rebuilt scenes verified, `weak_teacher` 3 of 3, `invalid_starts` 10 of 12, `teacher_fails_nominal` 5 of 17.

**Runs on the 39 eligible scenes**

| Verdict | Scenes |
|---|---|
| `student_better` | 19 |
| `no_difference` | 17 |
| `replay_better` | 3 |

- **The student passed at least 13 of 16 held-out starts on 20 of the 39 scenes.** On 6 of those 20, replay passed nearly as many, so the verdict was `no_difference`.
- **On 16 scenes the student passed 7 or fewer** while the controller passed 10 to 16. Eleven of them passed 0. These include packing, conveyor and handover scenes from every model. Why the student does not learn them has not been diagnosed.
- On the remaining 3 it passed 10 or 11 of 16.
- The control rate was raised by the range check on 8 scenes, and 8 runs carried `control_rate_limits_starts`.
- Run times were 24 to 723 seconds, median about 250, on a laptop doing other work.

This is not comparable start for start with the earlier 17 runs: it covers every eligible scene, including 15 that had no run before, and the scenes rebuilt here are new revisions.

### Students that plan from the start

**Why the student learned nothing on 16 authored scenes.** The saved students of those runs were run again next to the scripted teacher, on held-out starts and on the starts they were trained on.

- They failed on their own training starts as well (0 of 6 on most scenes). So this was not a failure to generalise to new starts.
- The first departure from the teacher's path was usually a gripper or suction command going wrong, right after the arm had fallen a few hundredths of a radian behind. In the Opus pack-box scene the student closed the gripper on time, lagged slightly during a fast lift, and then sent gripper commands between open and closed.
- On undisturbed starts the teacher's commands are almost a function of where things started: at each tick they are close to a linear function of the start state (unexplained share under 3% of the command range on demonstrations left out of the fit, pack-box scenes), and its gripper steps fall on the same tick in every demonstration. That does not mean the teacher ignores the scene afterwards: most of these teachers still cope when an object is moved before they reach it (see "Disturbance check").
- A student that reads the current state has to recover that plan from a state that keeps changing, and it also reads things that do not matter, such as how an already placed item landed. Once the state differs a little from the demonstrations, its commands do.

**The change.** Two additions to the student, both stored in the checkpoint:

- **`state_input: "start"`.** The student reads the observation of the first tick for the whole episode, with the current time phase.
- **`command_table`.** The mean command of the training episodes at each tick is kept as a table. The network is trained on what is left and its output is added to the table row. A command that is the same in every demonstration at a tick, such as a gripper step, is then reproduced exactly.

A run trains both kinds on the same demonstrations (the default plan) and keeps the one that passes more development starts; on a tie it keeps the student that reads the current state. `result.student_state_input`, the result sentence and the tab say which kind was kept.

**Offline comparison** on the demonstrations the earlier runs had saved (one student per cell, training seed 7, 8 starts used for nothing else, 6 on one scene; 34 scenes):

| Student | Scenes at 8 of 8 | Starts passed, 16 weak scenes | Starts passed, 18 other scenes |
|---|---|---|---|
| Current state (the student before this change) | 10 | 15 of 126 | 97 of 144 |
| Current state, with the table | 6 (of 31 run) | 31 of 104 (13 scenes) | 99 of 144 |
| Start state, no table | 20 | 71 of 126 | 114 of 144 |
| Start state, with the table | 20 | 88 of 126 | 125 of 144 |

- The table matters for the start-state student on some scenes: three went from 0 to 8 of 8 with it (a gear assembly, a G1 factory and a quadruped scene) and one from 2 to 8.
- The table did not clearly help the current-state student (it stayed far below the start-state one), so it is used for the start-state student only.
- The start-state student was worse than the current-state one on two scenes (0 against 6 of 8 on a palletizing scene, 2 against 5 on the microwave scene). That is why a run trains both and chooses on development starts.
- A student reading both the start and the current state was between the two on the 16 weak scenes: 25 of 126 without the table and 67 of 126 with it.

**Through the product**, default plan, ±5 cm, 16 held-out starts, on fresh seed salts. "Before" is the earlier re-run of the same scene (other starts).

| Scene | Before | Student | Teacher | Replay | Kept kind | Verdict |
|---|---|---|---|---|---|---|
| conveyor-pack (GPT-6.2 Astra) | 0/16 | 0/16 | 16/16 | 0/16 | `start` | `no_difference` |
| conveyor-pack (Fable) | 0/16 | 14/16 | 16/16 | 6/16 | `start` | `student_better` |
| dual-handover (Opus) | 0/16 | 16/16 | 16/16 | 0/16 | `start` | `student_better` |
| g1-factory (Opus) | 0/16 | 14/16 | 14/16 | 12/16 | `start` | `no_difference` |
| gear-assembly (GPT-6 Astra) | 0/16 | 16/16 | 16/16 | 0/16 | `start` | `student_better` |
| go2-soccer (GPT-6 Astra) | 0/16 | 13/16 | 11/16 | 12/16 | `start` | `no_difference` |
| pack-box (Fable) | 0/16 | 13/16 | 16/16 | 0/16 | `start` | `student_better` |
| pack-box (Opus) | 0/16 | 14/16 | 16/16 | 0/16 | `start` | `student_better` |
| palletize (GPT-6.2 Astra) | 0/16 | 2/16 | 16/16 | 0/16 | `start` | `no_difference` |
| rube-goldberg (GPT-6 Astra) | 0/16 | 2/16 | 15/16 | 1/16 | `start` | `no_difference` |
| conveyor-pack (Opus) | 4/16 | 13/16 | 16/16 | 2/16 | `start` | `student_better` |
| g1-factory (GPT-6.2 Astra) | 4/16 | 9/16 | 14/16 | 1/16 | `start` | `student_better` |
| gear-assembly (GPT-6.2 Astra) | 6/16 | 12/16 | 16/16 | 0/16 | `start` | `student_better` |
| rube-goldberg (Opus) | 6/16 | 15/16 | 16/16 | 5/16 | `start` | `student_better` |
| pack-box (GPT-6.2 Astra) | 7/16 | 16/16 | 16/16 | 0/16 | `start` | `student_better` |
| tool-case (Fable) | 7/16 | 16/16 | 16/16 | 0/16 | `start` | `student_better` |
| microwave (GPT-6.2 Astra) | 10/16 | 12/16 | 11/16 | 4/16 | `start` | `student_better` |
| tool-case (GPT-6.2 Astra) | 10/16 | 10/16 | 16/16 | 0/16 | `start` | `student_better` |
| gear-assembly (Opus) | 11/16 | 11/16 | 16/16 | 0/16 | `current` | `student_better` |
| dual-handover (GPT-6.2 Astra) | 13/16 | 14/16 | 16/16 | 0/16 | `start` | `student_better` |
| gear-assembly (Fable) | 13/16 | 13/16 | 16/16 | 0/16 | `current` | `student_better` |
| mars-rover (GPT-6 Astra) | 13/16 | 16/16 | 16/16 | 13/16 | `current` | `no_difference` |
| palletize (GPT-6 Astra) | 13/16 | 16/16 | 16/16 | 0/16 | `start` | `student_better` |
| palletize (Fable) | 13/16 | 8/16 | 16/16 | 0/16 | `start` | `student_better` |
| tool-case (GPT-6 Astra) | 14/16 | 16/16 | 16/16 | 7/16 | `start` | `student_better` |
| conveyor-pack (GPT-6 Astra) | 15/16 | 16/16 | 16/16 | 14/16 | `start` | `no_difference` |
| g1-factory (Fable) | 15/16 | 16/16 | 16/16 | 16/16 | `current` | `no_difference` |
| dual-handover (GPT-6 Astra) | 16/16 | 16/16 | 16/16 | 2/16 | `start` | `student_better` |
| g1-factory (GPT-6 Astra) | 16/16 | 13/16 | 16/16 | 16/16 | `current` | `no_difference` |
| go2-soccer (GPT-6.2 Astra) | 16/16 | 13/16 | 16/16 | 13/16 | `current` | `no_difference` |
| go2-soccer (Fable) | 16/16 | 16/16 | 16/16 | 11/16 | `current` | `student_better` |
| mars-rover (GPT-6.2 Astra) | 16/16 | 16/16 | 16/16 | 10/16 | `current` | `student_better` |
| mars-rover (Fable) | 16/16 | 16/16 | 16/16 | 15/16 | `current` | `no_difference` |
| mars-rover (Opus) | 16/16 | 16/16 | 16/16 | 7/16 | `current` | `student_better` |
| pack-box (GPT-6 Astra) | 16/16 | 15/16 | 16/16 | 6/16 | `start` | `student_better` |
| palletize (Opus) | 16/16 | 16/16 | 16/16 | 0/16 | `current` | `student_better` |
| rube-goldberg (GPT-6.2 Astra) | 16/16 | 14/16 | 16/16 | 2/16 | `start` | `student_better` |
| scratch-franka-cube-bin | 16/16 | 16/16 | 16/16 | 3/16 | `current` | `student_better` |
| tool-case (Opus) | 16/16 | 14/16 | 16/16 | 4/16 | `current` | `student_better` |

| | Before | After |
|---|---|---|
| Held-out starts passed by the kept student, 39 scenes | 366 of 624 | 514 of 624 |
| Scenes at 13 of 16 or more | 20 | 30 |
| Scenes at 7 of 16 or fewer | 16 | 3 |
| `student_better` / `no_difference` / `replay_better` | 19 / 17 / 3 | 28 / 11 / 0 |

- The scripted teacher passed 609 of 624 and replay 182 of 624 on the same starts.
- The start-state student was kept on 26 scenes and the current-state one on 13. At iteration 1 the start-state students passed 182 of 312 development starts and the current-state ones 103.
- Six scenes scored lower than before, on other starts: 13 → 8, 16 → 13 twice, 16 → 14 twice and 16 → 15. The 13 → 8 scene is the palletizing scene named above; its run kept a start-state student that passed 6 of 8 development starts, against 5 for the best current-state one.
- Three scenes stayed at 0 to 2 of 16 (a conveyor scene with 62 actuators, a palletizing scene, a chain-reaction scene) while their teachers passed 15 or 16. On two of them the scene check had warned that the teacher's own commands, played back, fail on some starts (`control_rate_limits_starts`), so a student that cannot react cannot pass those. They were not diagnosed further.
- The two built-in examples, two runs each: 16 of 16 held-out in all four, `student_better`, current-state student kept (both kinds tied on development starts).
- 15 runs stopped after one iteration, 10 after two and 14 used all three. A run now trains two students in iteration 1 and four in a later one, where it trained one and three before.

**What a start-state student is not.** It does not react, and that was then measured: with one object moved during the episode, start-state students passed 113 of 342 held-out starts where their teachers passed 294 (see "Disturbance check"). It does not react by construction. Its commands depend on the first observation and the clock, so a push, a slip or a late object after the first tick changes nothing it does. It passes here because the simulator is deterministic and every start differs only in where things begin. Friction is not in the observation, so a friction range is something it cannot see at all. A run whose kept student is of this kind shows a plan that adapts to the start, not a controller that copes with disturbances.

### Disturbance check

Every run now ends with a second pass over its held-out starts in which the harness moves one object once during the episode. It is reported next to the verdict (`result.disturbance`) and never changes it.

- **What is moved.** One movable body, chosen by the start's seed, by between half of the evaluation position range and all of it (at least 1.5 to 3 cm), in a random horizontal direction.
- **When.** At a control tick after the first observation and no later than three quarters of the time at which the controller first moved that body in the nominal episode. A body the controller never moves (a target, a bin) is moved before anything else has been moved. So the move always comes before the robot reaches the object, and a controller that looks at the scene can still respond.
- **Same for everyone.** The body, the tick and the offset depend on the seed only, so the scripted teacher and the student get the same move on a start. A body that has already moved, or that has no clear place to go, is left alone, and only starts where it was moved in both episodes are counted.
- **Not a scene write.** The move is made by the harness between control ticks, like the start offsets; the actuator-only guard still applies to the scene's own code.

**Measured** on the kept students of the 39 confirmation runs above (their own held-out starts, 16 each):

| Kept student | Scenes measured | Undisturbed: teacher / student | Object moved: teacher / student |
|---|---|---|---|
| Start state | 23 | 353 / 285 of 368 | 294 / 113 of 342 |
| Current state | 13 | 208 / 192 of 208 | 172 / 141 of 207 |

- **Most teachers react.** With the object moved they still passed 86% and 83% of the starts. Two teachers did not cope (0 and 1 of 16).
- **Start-state students mostly do not survive it**: 33% of the disturbed starts, against 77% of the undisturbed ones. On 13 of the 23 scenes they passed a quarter of the disturbed starts or fewer. On 6 scenes they still passed three quarters or more; there the moved body was not one the task depended on, or the task tolerates the offset.
- **Current-state students keep most of it**: 68% of the disturbed starts, against 92% undisturbed, although no demonstration contained a disturbance. Scene by scene it ran from 1 of 16 to 16 of 16.
- **The two built-in examples** (current-state student kept, four runs): gantry 16 of 16 in both, pick-and-place 11 and 9 of 16, teachers 16 of 16.
- **Three scenes could not be measured**: their objects ride a conveyor or are moved from the first instant, so there is no time before the controller reaches them.
- So the two kinds trade against each other. On these scenes the start-state student is the one that passes undisturbed starts, and the current-state student is the one that reacts. No student here does both on the scenes where the first kind was needed.

**Tried, not adopted: demonstrations that contain the move.** Offline on 15 scenes (the saved demonstrations of the confirmation runs plus 32 teacher demonstrations with one object moved; one student per cell, training seed 7; 12 starts used for nothing else, scored undisturbed and with the move):

| Student | Undisturbed | Object moved |
|---|---|---|
| Scripted teacher | 178 of 180 | 155 of 174 |
| Start state, with the table | 164 of 180 | 48 of 173 |
| Current state | 67 of 180 | 37 of 171 |
| Current state, with the moved demonstrations | 63 of 180 | 53 of 174 |
| Start and current state, with the table | 126 of 180 | 36 of 173 |
| Start and current state, with the table and the moved demonstrations | 121 of 180 | 57 of 174 |

- The moved demonstrations raised the disturbed score a little (37 to 53, and 36 to 57) and did nothing for the undisturbed one. No student passed both: the best on disturbed starts passed a third of them, against 89% for the teachers.
- It worked on single scenes. The pick-and-place example went from 12 and 7 of 12 to 12 and 12 with the moved demonstrations, and one tool-case scene reached 12 of 12 and 7 of 10 with the start-and-current student. It also lost one scene that had worked (12 and 11 of 12 to 1 and 0).
- The limit is the current-state student itself: on these scenes it passes 37% of undisturbed starts, so there is little for the extra demonstrations to build on. Neither the moved demonstrations nor the start-and-current input is in the product.

## Limits

- **Wide ranges stay below the teacher.** On the pick-and-place example at ±25 cm, and at ±20 cm with yaw and friction, the kept students passed 82 and 81 of 96 held-out starts against 90 and 92 for the teacher, after the control-rate change (about 73% before it). The rate check uses 18 test starts, so it can still miss a small hard region, and it stops at 100 Hz.
- **The Claude planner has not been shown to beat the default plan** on any range measured. Its runs took 1.5 to 3 times as long; the time follows the number of students its plan trains, not the LLM calls (about 30 seconds in one measured run).
- **The built-in G1 and Go2 templates are not good sources yet.** In one run the G1 template ended `no_difference` (student 13/16, replay 9/16, teacher 16/16), and the Go2 template is blocked at ±5 cm with `invalid_starts`.
- **A kept start-state student does not react to anything after the first tick.** With one object moved mid-episode, kept start-state students passed 113 of 342 held-out starts against 294 for their teachers; kept current-state students passed 141 of 207 against 172 (see "Disturbance check"). The check moves one object once, before the robot reaches it. It does not push the robot, move an object in the gripper, or change friction.
- **Three authored scenes are still not learned** (0 to 2 of 16 held-out with either kind of student), and the student stayed 4 or more starts below its teacher on 5 more of the 39.
- **Authored scenes do not all work.** With both kinds of student the kept one passed 514 of 624 held-out starts over 39 scenes and beat replay on 28. In the re-run before that 39 of 45 reached an eligible state (19 of them after one or two rebuilds); the student beat replay on 19 of the 39 and passed at least 13 of 16 held-out starts on 20, but passed 7 or fewer on 16. In the first pass 34 of 41 reached an eligible state (13 of them only after one to three rebuilds), and the student beat replay on 11 of 17 completed runs. On three it passed 0 to 2 of 16 while the teacher passed 16, and on one it passed 0 of 16 while replay passed 14.
- **A rebuild can change the task checks.** The `checks_changed` warning compares `measure_outcome`, its constants and its helpers with the direct parent only. It does not see a change in what the controller records for the checks.
- Scenes authored before this feature mostly set simulator state at runtime and need a rewrite with the fix request.
- The tuning and the "what was tried" tables above are for two example scenes at one range each (±5 cm and ±8 cm, position only). Rotation and friction were measured on the pick-and-place example only.
- The student is sensitive to its training noise on the state features: none, or 0.1 scaled units and above, gave far fewer passes on pick-and-place than 0.02. The scale is relative to each feature's spread over whole episodes, so a good value may differ on another scene.
- Pick-and-place needed about a dozen demonstrations or more: 6 gave 75 of 288 starts, 12 gave 274 of 288.
- Relabel rollouts (the DAgger-style step) are available to a plan but lowered the pass rate where they were measured.
- With 8 development starts, a student that passes 15 of 16 starts misses the 95% development target about four times in ten, and the run then spends a second iteration (about 100 seconds more on pick-and-place).
- Velocities are off by default. Torque-controlled robots may need `use_qvel`, which was not validated.
- A check that reads a time-scheduled `ctx` flag passes whatever the student does, because the shadow teacher keeps running. The do-nothing check and the authoring rules reduce this but do not close it.
- `open_loop_teacher` only catches controllers whose commands are the same across starts (to within 0.01% of the control range). A feedback controller that ignores the objects shows up as the tie warning. The check also cannot tell a moved task object from a moved decoy: a controller that follows a body the task does not depend on passes it, and the realized offsets reported are the largest over all moved bodies.
- An episode in which the shadowing controller raised is not judged. It cannot produce a verdict, but it cannot be recovered either: a scene whose controller raises under most students or under replay ends `no_difference` however good the student is.
- The control-rate check is one nominal trial.
- The six test starts are the same for one data folder and differ between data folders, so the scene check's counts, and warnings that depend on them such as `replay_suffices`, can differ on another installation. Six starts are still six starts: a scene near a threshold can be eligible here and blocked there, and a run's own gates on its development and held-out starts can still block a scene the check passed. The salt is kept in the data folder (and logged at INFO level, which the default server configuration does not print), never in an API response. On the gantry, replay passes a test start by chance about one time in twenty (the puck lands within 2 cm of its nominal place); one private server drew three such starts in six, which the arithmetic puts at about 1 in 400, and eight further servers drew none or one (measured when every server process drew its own starts).
- **Results assume a scene that was not written to mislead the harness.** What the harness checks: the controller only sends actuator commands; doing nothing fails the task checks on every start that is scored; the scripted teacher copes with and reacts to those starts; the scene is not told which starts are held-out. What it cannot check:
  - **The task checks are the scene's own code.** The harness cannot tell whether `measure_outcome` measures what its check ids say. A check can be written to pass any policy that moves and does not look like replay, and the gates above would not notice: nothing here tests that a wrong policy fails, beyond the do-nothing policy and replay.
  - **Scene code shares a process with the simulator and the checks.** The sandbox filters the program's syntax; it is not a security boundary. NumPy and MuJoCo are in scope and both can read and write files, so a scene written to attack the harness can keep notes between episodes or read the host's data, and then recognise its held-out starts after all.
  - **The object offsets are a public function of the seed.** A scene cannot read the seed, but it sees where its objects are. Finding the seed from that means trying candidate seeds: a run's salt is one of 900,000 values, and building NumPy's generator for one candidate took 6 microseconds on the test machine, so a search over every salt and 72 held-out candidates is about 6.5 minutes of one core against a 30 second limit per episode. A hand-vectorised search could be faster. This is a cost, not a guarantee.
  - What would close these: task checks declared as data that the harness evaluates itself on the final simulator state (distances between named bodies, joint values, contact), with no scene code in the judging path; the scene's controller run in a process of its own that receives observations and returns commands; and an OS-level sandbox with no file or network access. None of that is in this increment.
- Held-out splits are small: 5 to 24 starts for a code scene (4 to 24 for a fixture task).
