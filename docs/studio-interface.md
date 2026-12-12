# The studio's screens

The sidebar follows the work: author a scene, demonstrate, teach, evaluate, compare. Every screen and record has its own address (`#/teach/<run id>`, `#/runs/experiment/<id>`), so a reload, the back button and a copied link return to the same place. **⌘K** or **Ctrl+K** finds a screen or a record by name.

| Area | Screen | What it is for |
| --- | --- | --- |
| Author | Scene builder | Conversation with the scene author, the recording, object editing, source, checks |
| | Scene library | Every scene request with its outcome, including the ones that failed and why |
| Demonstrate | Demonstrations | The recordings a model can receive as context, import, LeRobot export |
| Teach | Teacher → Student | Runs, their held-out comparison, and the form for a new run with its scene check |
| | Checkpoints | Every trained student with its results, files, digest and serving state |
| Evaluate | Workspace | Set up a run, watch it, read the verdict, review and promote |
| | Experiments | All experiments with first-verdict pass counts |
| | Judges | Versions, calibration, review queue, frozen samples, rubric proposals |
| Compare | Compare context | Matched-seed comparisons, seed by seed |
| | Studies | A question answered with a protocol that is fixed before anything runs |
| | Run history | Every run of every kind, and the evidence trail behind each number |
| Platform | Adapters | Models, simulators and judges, what each accepts, how to connect it |
| | Compute | Job lanes, waiting jobs with the reason, limits, machine and versions |

## The viewer

The picture has a view switcher (three-quarter, top, front, side, and any camera stored in the recording, including the robot's own), a layers menu, labels on objects, and click to name a part. Next to it are live read-outs at the playhead: camera, task checks, gripper, objects, joints and timing. A check's timestamps jump to that moment; they also sit on the timeline.

A read-out appears only when the recording measured it. Code-native scenes store placeholders for the gripper pose, grasp state and object size, so those cards are left out there. Joint names, types and limits come from the MuJoCo model saved with the recording (`GET /api/artifacts/{id}/layout`). When a model cannot be matched to the recorded state, the card says so instead of guessing.

## Run history and the evidence trail

`GET /api/runs` lists experiments, comparisons, Teacher → Student runs, studies and scene builds, newest first. Failed, cancelled and interrupted runs stay in the same list as the successful ones. A pass count always uses the verdict an attempt got when it ran; judging it again never changes the count.

`GET /api/runs/{kind}/{id}` returns where a run's numbers come from:

- the stored records, from source to verdict;
- the files under the data folder with their size and SHA-256, and whether they exist;
- each reported number, how it is counted, and the count taken again from the stored rows;
- digests taken again from the saved weights and training sets.

New experiments, comparisons, scenes, Teacher → Student runs and studies store the code revision, whether the checkout had local edits, and the MuJoCo, NumPy and Python versions. Records from before this was added show "not recorded". File hashes of recordings are taken when the trail is opened. They identify the file; only checkpoints and studies have an earlier digest to compare with.

## Studies

A study has four phases.

1. **Qualify** shows that the task can be done and that the judge gives a verdict every time.
2. **Pilot** gives a first look at the effect, for planning. Its numbers are never pooled into the result.
3. **Confirm** runs once on seeds nobody has looked at. The study, Run history, Experiments and Compare context show no verdict until every attempt has finished.
4. **Lock** freezes the result with the evidence under it.

The protocol is written down and hashed before anything runs: the question, the arms with the hashes of their recordings, the task, the judge version with its rubric, the scene, the horizon, every seed of every phase (including seeds reserved for a repeated qualify or pilot) and the decision rule. It cannot be edited. A phase is refused when its gate is not met, when an input changed since the protocol was written, or when the queue has no room.

Each arm is compared with the reference arm by an exact two-sided sign test on the seeds where the two disagree. With several arms the threshold is alpha divided by the number of comparisons. The outcome is *better*, *worse*, *no difference shown* or *inconclusive*. "No difference shown" does not mean equal, and a confirm attempt without a pass or fail verdict makes the arm inconclusive.

Limits: a confirm phase has at most 24 seeds per arm, so only large differences can be shown. While it runs, the API leaves the verdicts out of every answer about its experiments and comparison, and refuses to judge its recordings again. Stopping a confirm phase early ends the study as inconclusive, so an early look cannot improve the result.

| Request | Effect |
| --- | --- |
| `POST /api/studies/preview` | The protocol and its hash. Nothing is stored |
| `POST /api/studies` | Store the protocol. With `expected_sha256`, refuse if it differs from what was reviewed |
| `POST /api/studies/{id}/phases/{qualify,pilot,confirm}/start` | Run a phase as one matched comparison |
| `POST /api/studies/{id}/cancel` | Stop the running phase and keep what it recorded |
| `POST /api/studies/{id}/lock` | Freeze the confirm result |
| `GET /api/studies/{id}/export` | The study with the exact texts that were hashed |

## Job lanes

`GET /api/system` describes the process that serves the studio. Experiments, Teacher → Student runs and scene authoring each have one lane that runs one job at a time. Eight experiments, four Teacher → Student runs and four scene jobs fit in their lanes; the next one is refused with an explanation. A waiting job names the job it waits for. All code-scene rollouts share `STUDIO_ROLLOUT_WORKERS` simulator processes.

## Design system

`web/src/ui/tokens.css` holds the colours, type, spacing, radii and shadows. Components in `web/src/ui` use only these tokens, and a screen adds its own CSS for layout. Pass is green, fail is red and outlined, unresolved is amber, so a verdict is never told by colour alone. The scripted teacher, replay, one-demo student and student keep one colour each on every screen. Numbers use tabular figures with their unit.

The interface font is [Geist](https://github.com/vercel/geist-font) with Geist Mono, under the SIL Open Font License 1.1. The files are installed from npm and served by the studio; the page requests nothing from a font service.
