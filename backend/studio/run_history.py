"""One list of every run the studio has made, and the evidence under each reported number.

Read-only. Failed, cancelled and interrupted runs are listed next to the successful ones, and a pass rate always
uses the verdict an episode got when it ran: a later re-evaluation never changes it.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException

from studio import storage as db
from studio.comparisons import WITHHELD, confirm_in_progress, interval
from studio import studies
from studio.provenance import file_entry, machine, runtime_stamp, without_host_paths

router = APIRouter(prefix="/api")

KINDS = {"experiment": "experiment", "comparison": "comparison", "teacher-student": "teacher_student_run", "scene": "scene", "study": "study"}
CELL = {"pass", "fail", "unknown", "error", "pending"}


def _seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return round(max(0.0, (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()), 3)
    except ValueError:
        return None


def _row(kind: str, record: dict[str, Any], **extra: Any) -> dict[str, Any]:
    started = record.get("started_at")
    return {
        "kind": kind,
        "id": record["id"],
        "name": record.get("name") or "Untitled",
        "status": record.get("status", "unknown"),
        "created_at": record["created_at"],
        "started_at": started,
        "finished_at": record.get("finished_at"),
        # Runs stored before `started_at` existed only know when they were queued, so their time includes the wait.
        "seconds": _seconds(started or record["created_at"], record.get("finished_at")),
        "seconds_include_queue": started is None,
        "runtime": record.get("runtime"),
        "error": without_host_paths(record.get("error")),
        "method": None,
        "passes": None,
        "resolved": None,
        "planned": None,
        "ci95": None,
        "cells": [],
        "verdict": None,
        "parent": None,
        "note": None,
        "withheld": False,
        **extra,
    }


def _tally(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """A run that first develops a program is measured by its final evaluations only, as the run itself reports it."""
    if any(cell.get("phase") for cell in cells):
        final = [cell for cell in cells if cell.get("phase") == "holdout" and cell["eligible"] is not None]
        passes = sum(cell["eligible"] for cell in final)
        return {"passes": passes, "resolved": len(final), "ci95": interval(passes, len(final))}
    passes = sum(cell["status"] == "pass" for cell in cells)
    resolved = passes + sum(cell["status"] == "fail" for cell in cells)
    return {"passes": passes, "resolved": resolved, "ci95": interval(passes, resolved)}


def _episode_cells(episodes: list[dict[str, Any]], evaluations: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    cells = []
    for episode in sorted(episodes, key=lambda item: item["index"]):
        evaluation_id = episode.get("initial_evaluation_id") or episode.get("evaluation_id")
        status = evaluations.get(evaluation_id, {}).get("status", "pending")
        cell = {"key": str(episode["index"]), "seed": episode["scene"].get("seed"),
            "status": status if status in CELL else "unknown", "episode_id": episode["id"], "evaluation_id": evaluation_id}
        if episode.get("phase"):
            eligible = episode.get("eligible")
            # The judge can pass an attempt that the fixed state checks fail. Such an attempt does not count as passed.
            cell.update(phase=episode["phase"], eligible=eligible, status="fail" if status == "pass" and eligible is False else cell["status"])
        cells.append(cell)
    return cells


def _split_cells(split: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Cells of a Teacher -> Student split. Only held-out splits record a result per seed."""
    return [{"key": str(index + 1), "seed": row["seed"],
        "status": "error" if row.get("not_judged") else "pass" if row["passed"] else "fail"}
        for index, row in enumerate((split or {}).get("per_seed") or [])]


def _best_holdout(run: dict[str, Any]) -> dict[str, Any] | None:
    for iteration in run.get("iterations") or []:
        if iteration.get("policy_id") and iteration["policy_id"] == run.get("best_policy_id"):
            return iteration.get("holdout")
    return None


def _experiment_row(record, episodes, evaluations, withheld=False):
    cells = _episode_cells(episodes, evaluations)
    if withheld:
        cells = [{**cell, "status": "pending", "evaluation_id": None, **({"eligible": None} if cell.get("phase") else {})} for cell in cells]
        return _row("experiment", record, method=record.get("adapter"), planned=record.get("episodes"), cells=cells, withheld=True,
            parent={"kind": "comparison", "id": record["comparison_id"]}, note=WITHHELD)
    return _row("experiment", record, method=record.get("adapter"), planned=record.get("episodes"), cells=cells, **_tally(cells),
        parent={"kind": "comparison", "id": record["comparison_id"]} if record.get("comparison_id") else None,
        note=(record.get("task") or {}).get("name"))


def _comparison_row(record, experiments):
    conditions = [experiments[c["experiment_id"]] for c in record.get("conditions") or [] if c.get("experiment_id") in experiments]
    states = {c["status"] for c in conditions}
    status = next((s for s in ("running", "queued", "failed", "interrupted", "cancelled") if s in states), "completed" if conditions else "interrupted")
    finished = [c.get("finished_at") for c in conditions]
    return _row("comparison", {**record, "status": status, "finished_at": max(finished) if finished and all(finished) else None},
        parent={"kind": "study", "id": record["study_id"]} if record.get("study_id") else None,
        withheld=any(c["withheld"] for c in conditions),
        planned=record.get("episodes"), note=WITHHELD if any(c["withheld"] for c in conditions) else f"{len(conditions)} conditions on the same {record.get('episodes')} seeds",
        arms=[{"name": c["name"], "experiment_id": c["experiment_id"], **{k: experiments[c["experiment_id"]][k] for k in ("method", "passes", "resolved", "ci95", "cells")}}
            for c in record.get("conditions") or [] if c.get("experiment_id") in experiments])


def _teacher_row(record):
    holdout = _best_holdout(record) or {}
    cells = _split_cells(holdout)
    judged = holdout.get("episodes")
    return _row("teacher-student", record, method="fine-tuned student", planned=record.get("holdout_episodes"), cells=cells,
        passes=holdout.get("passes"), resolved=judged, ci95=holdout.get("ci95") or (interval(holdout["passes"], judged) if judged and holdout.get("passes") is not None else None),
        verdict=(record.get("result") or {}).get("verdict"), note=without_host_paths(record.get("message")),
        parent={"kind": "scene", "id": record["source_scene_id"]} if record.get("source_scene_id") else None)


def _scene_row(record):
    verification = record.get("verification") or {}
    outcomes = verification.get("outcomes") or []
    return _row("scene", record, method=record.get("model") or record.get("source"), verdict=verification.get("status"),
        note=without_host_paths(verification.get("summary")) if verification else None,
        checks=[{"label": outcome["id"], "status": outcome["status"]} for outcome in outcomes],
        parent={"kind": "scene", "id": record["parent_id"]} if record.get("parent_id") else None)


def _study_row(view):
    """A study from `studies.study_view`. Its verdicts are listed only once the confirm phase has finished."""
    confirm = view["phases"][-1]
    last = confirm["attempts"][-1] if confirm["attempts"] else None
    result = view["result"]
    running = next((p for p in view["phases"] if p["state"] == "running"), None)
    note = f"{running['title']} is running" if running else view["ended_because"] or (f"{view['next_phase'].capitalize()} can start" if view["next_phase"] else None)
    # No duration: the time between two phases is a person thinking, not work.
    return _row("study", {**view, "finished_at": view["lock"]["locked_at"] or (last or {}).get("finished_at")}, seconds=None, seconds_include_queue=False,
        planned=confirm["episodes_per_arm"], note=note, verdict=", ".join(f"{arm['name']}: {arm['decision'].replace('_', ' ')}" for arm in result["arms"] if arm["decision"]) if result else None,
        arms=[{"name": arm["name"], "experiment_id": arm["experiment_id"], "method": arm["adapter"], **{key: arm[key] for key in ("passes", "resolved", "ci95")},
            "cells": [{"key": str(index + 1), **{key: cell[key] for key in ("seed", "status", "episode_id", "evaluation_id")}} for index, cell in enumerate(arm["cells"])]}
            for arm in (last or {}).get("arms") or []] if result else [])


def _by_experiment(episodes):
    grouped: dict[str, list[dict[str, Any]]] = {}
    for episode in episodes:
        grouped.setdefault(episode["experiment_id"], []).append(episode)
    return grouped


@router.get("/runs")
def list_runs():
    """Newest first. Scene builds are included because most failures in this studio happen there."""
    evaluations = {e["id"]: e for e in db.all_records("evaluation")}
    grouped = _by_experiment(db.all_records("episode"))
    stored = {e["id"]: e for e in db.all_records("experiment")}
    comparisons = db.all_records("comparison")
    hidden = {id for c in comparisons for id in confirm_in_progress(c, stored)}
    experiments = {id: _experiment_row(e, grouped.get(id, []), evaluations, id in hidden) for id, e in stored.items()}
    rows = [*experiments.values(),
        *(_comparison_row(c, experiments) for c in comparisons),
        *(_teacher_row(r) for r in db.all_records("teacher_student_run")),
        *(_study_row(s) for s in studies.list_studies_view()),
        *(_scene_row(s) for s in db.all_records("scene") if s["status"] != "draft")]
    return sorted(rows, key=lambda row: row["created_at"], reverse=True)


# --- The trail from a number back to records and files -----------------------------------------------------------

def _record(role: str, kind: str, record: dict[str, Any], label: str | None = None) -> dict[str, Any]:
    return {"role": role, "kind": kind, "id": record["id"], "label": label or record.get("name"), "created_at": record.get("created_at")}


def _artifact(id: str | None, role: str, kind: str, record_id: str) -> list[dict[str, Any]]:
    return [file_entry(db.ROOT, f"artifacts/{id}.json", role, {"kind": kind, "id": record_id})] if id else []


def _number(label: str, value: Any, formula: str, inputs: list[dict[str, Any]], reported: Any = None) -> dict[str, Any]:
    """A reported figure with the stored fields it comes from, recomputed here from those fields."""
    return {"label": label, "value": value, "formula": formula, "inputs": inputs, "reported": reported,
        "matches": None if reported is None else reported == value}


def _trace_experiment(record):
    evaluations = {e["id"]: e for e in db.all_records("evaluation")}
    episodes = sorted((e for e in db.all_records("episode") if e["experiment_id"] == record["id"]), key=lambda e: e["index"])
    cells = _episode_cells(episodes, evaluations)
    tally = _tally(cells)
    records = [_record("Run", "experiment", record), _record("Judge version", "judge", record["judge"], f"{record['judge']['name']} v{record['judge']['version']}")]
    records += [_record("Demonstration in context", "demo", demo) for demo in record.get("context") or []]
    if (record.get("task") or {}).get("id"):
        records.append({"role": "Task", "kind": "task", "id": record["task"]["id"], "label": f"{record['task'].get('name')} v{record['task'].get('version')}", "created_at": None})
    files = [file for demo in record.get("context") or [] for file in _artifact(demo.get("artifact_id"), "Demonstration recording", "demo", demo["id"])]
    for episode in episodes:
        files += _artifact(episode.get("artifact_id"), f"Episode {episode['index']} recording", "episode", episode["id"])
        records.append(_record(f"Episode {episode['index']}", "episode", episode, f"seed {episode['scene'].get('seed')}"))
        evaluation = evaluations.get(episode.get("initial_evaluation_id") or episode.get("evaluation_id"))
        if evaluation:
            records.append(_record(f"Episode {episode['index']} verdict", "evaluation", evaluation, evaluation.get("status")))
    inputs = [{"kind": "evaluation", "id": cell["evaluation_id"], "field": "status", "value": cell["status"], "seed": cell["seed"]} for cell in cells]
    passed, resolved = "episodes whose first verdict is `pass`", "episodes whose first verdict is `pass` or `fail`"
    if any(cell.get("phase") for cell in cells):
        inputs = [{"kind": "episode", "id": cell["episode_id"], "field": "eligible", "value": cell["eligible"], "seed": cell["seed"]} for cell in cells if cell.get("phase") == "holdout"]
        passed = "final evaluations that passed both the judge and the fixed state checks; development attempts are not counted"
        resolved = "final evaluations that finished; development attempts are not counted"
    numbers = [
        _number("Passed", tally["passes"], passed, inputs),
        _number("Resolved", tally["resolved"], resolved, inputs),
        _number("95% interval", tally["ci95"], "Wilson score interval of passed / resolved", []),
    ]
    return records, files, numbers


def _checks(policy: dict[str, Any], folder_name: str, root) -> list[dict[str, Any]]:
    """Recompute the stored weight digest from the saved arrays. It covers the arrays, not the file's bytes."""
    if not (root / "weights.npz").is_file() or not policy.get("policy_sha256"):
        return []
    try:
        if policy.get("kind") == "code_scene":
            from studio.vector_policy import load_vector_checkpoint as load
        else:
            from studio.student_policy import load_checkpoint as load
        actual = load(root)[0].weight_sha256()
    except Exception as exc:  # an unreadable checkpoint is a finding to show, not a reason to hide the rest
        return [{"label": f"Weights of {folder_name}", "ok": False, "recorded": policy["policy_sha256"], "recomputed": None, "note": type(exc).__name__}]
    return [{"label": f"Weights of {policy['name']}", "ok": actual == policy["policy_sha256"], "recorded": policy["policy_sha256"], "recomputed": actual,
        "note": "Digest of the weight arrays, recomputed from weights.npz."}]


def _dataset_check(policy: dict[str, Any], path, file_sha256: str) -> dict[str, Any]:
    """Take the stored training set digest again. A code scene records a hash of the episodes, a fixture one of the whole ZIP."""
    check = {"label": f"Training set of {policy['name']}", "recorded": policy["dataset_sha256"]}
    if policy.get("kind") != "code_scene":
        return {**check, "ok": file_sha256 == policy["dataset_sha256"], "recomputed": file_sha256, "note": "Digest of dataset.zip, taken again from the file."}
    from studio.vector_policy import dataset_digest

    try:
        actual = dataset_digest(path)
    except Exception as exc:  # an unreadable archive is a finding to show, not a reason to hide the rest
        return {**check, "ok": False, "recomputed": None, "note": type(exc).__name__}
    return {**check, "ok": actual == policy["dataset_sha256"], "recomputed": actual,
        "note": "Digest of the episodes in dataset.zip. It covers their content, so it differs from the hash of the ZIP file."}


def _trace_teacher(record):
    from studio.teacher_student import checkpoint_folder

    records = [_record("Run", "teacher_student_run", record)]
    files: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    source = record.get("source") or {}
    if source.get("scene_id"):
        records.append({"role": "Source scene", "kind": "scene", "id": source["scene_id"], "label": source.get("scene_name"), "created_at": None})
        files += _artifact(source.get("program_artifact_id"), "Scene program that was run", "scene", source["scene_id"])
    for policy in sorted((p for p in db.all_records("student_policy") if p.get("run_id") == record["id"]), key=lambda p: p.get("iteration", 0)):
        records.append(_record(f"Checkpoint, iteration {policy.get('iteration')}", "student_policy", policy))
        folder = checkpoint_folder(policy)
        manifest = "policy.json" if policy.get("kind") == "code_scene" else "manifest.json"
        for name, role in (("dataset.zip", "Training set"), ("weights.npz", "Weights"), (manifest, "Checkpoint manifest")):
            entry = file_entry(folder.parent, f"{folder.name}/{name}", f"{role}, iteration {policy.get('iteration')}", {"kind": "student_policy", "id": policy["id"]})
            files.append({**entry, "path": f"policies/{folder.name}/{name}"})
            if name == "dataset.zip" and entry["exists"] and policy.get("dataset_sha256"):
                checks.append(_dataset_check(policy, folder / name, entry["sha256"]))
        checks += _checks(policy, f"iteration {policy.get('iteration')}", folder)
    baselines = record.get("baselines") or {}
    numbers = []

    def add(label: str, split: dict[str, Any] | None, field: str) -> None:
        if not split or split.get("passes") is None:
            return
        rows = split.get("per_seed")
        source_field = [{"kind": "teacher_student_run", "id": record["id"], "field": field, "value": f"{split['passes']} of {split['episodes']}"}]
        if rows:
            numbers.append(_number(label, sum(bool(row["passed"]) for row in rows), "held-out starts recorded as passed, counted again from the per-seed rows", source_field, split["passes"]))
        else:
            numbers.append(_number(label, split["passes"], "stored count; this run did not keep a result per seed", source_field))

    add("Teacher, held-out passes", (baselines.get("teacher_reference") or {}).get("holdout"), "baselines.teacher_reference.holdout")
    add("Open-loop replay, held-out passes", (baselines.get("replay") or {}).get("holdout"), "baselines.replay.holdout")
    for index, iteration in enumerate(record.get("iterations") or []):
        add(f"Iteration {iteration.get('iteration', index)}, held-out passes", iteration.get("holdout"), f"iterations[{index}].holdout")
    return records, files, numbers, checks


def _trace_scene(record):
    records = [_record("Scene", "scene", record)]
    if record.get("parent_id"):
        records.append({"role": "Revised from", "kind": "scene", "id": record["parent_id"], "label": None, "created_at": None})
    files = _artifact(record.get("artifact_id"), "Verified recording", "scene", record["id"])
    outcomes = (record.get("verification") or {}).get("outcomes") or []
    inputs = [{"kind": "scene", "id": record["id"], "field": f"verification.outcomes[{index}].status", "value": outcome["status"], "label": outcome["id"]} for index, outcome in enumerate(outcomes)]
    numbers = [_number("Checks passed", sum(outcome["status"] == "pass" for outcome in outcomes), f"of {len(outcomes)} task and physics checks on the recorded episode", inputs)] if outcomes else []
    return records, files, numbers


def _trace_study(view):
    """The phases as comparisons, the recordings under the confirm phase, and both digests taken again."""
    protocol, lock = view["protocol"], view["lock"]
    records = [_record("Study", "study", view), {"role": "Judge version", "kind": "judge", "id": protocol["judge"]["id"], "label": f"{protocol['judge']['name']} v{protocol['judge']['version']}", "created_at": None}]
    demos = {demo["id"]: demo for arm in protocol["arms"] for demo in arm["demonstrations"]}
    records += [{"role": "Demonstration in context", "kind": "demo", "id": demo["id"], "label": demo["name"], "created_at": None} for demo in demos.values()]
    files = [file for id in demos for file in _artifact(db.get("demo", id)["artifact_id"], "Demonstration recording", "demo", id)]
    checks = [{"label": "Study protocol", "ok": view["protocol_matches"], "recorded": view["protocol_sha256"], "recomputed": studies.digest(protocol), "note": "Digest of the protocol, taken when the study was created."}]
    numbers = []
    for phase in view["phases"]:
        records += [{"role": f"{phase['title']}, attempt {attempt['attempt']}", "kind": "comparison", "id": attempt["comparison_id"], "label": attempt["status"], "created_at": attempt["started_at"]}
            for attempt in phase["attempts"] if attempt["comparison_id"]]
    if view["result"]:
        reported = {arm["name"]: arm for arm in view["result"]["arms"]}
        for arm in view["phases"][-1]["attempts"][-1]["arms"] or []:
            part_records, part_files, part_numbers = _trace_experiment(db.get("experiment", arm["experiment_id"]))
            records += [{**record, "role": f"{arm['name']}: {record['role'].lower()}"} for record in part_records if record["kind"] in {"experiment", "episode", "evaluation"}]
            files += [file for file in part_files if file["path"] not in {known["path"] for known in files}]
            for number, key in zip(part_numbers, ("passes", "resolved", None)):
                value = reported[arm["name"]][key] if key else None
                numbers.append({**number, "label": f"Confirm, {arm['name']}: {number['label'].lower()}", "reported": value, "matches": value == number["value"] if key else None})
    if lock["sha256"]:
        checks.append({"label": "Locked result", "ok": lock["matches"], "recorded": lock["sha256"], "recomputed": studies.digest(lock["snapshot"]), "note": "Digest of the snapshot, taken when the study was locked."})
    return records, files, numbers, checks


@router.get("/runs/{kind}/{id}")
def run_trace(kind: str, id: str):
    """Where one run's numbers come from: stored records, evidence files with their hashes, and recomputed counts."""
    if kind not in KINDS:
        raise HTTPException(404, "Unknown kind of run")
    record = db.get(KINDS[kind], id)
    checks: list[dict[str, Any]] = []
    if kind == "experiment":
        evaluations = {e["id"]: e for e in db.all_records("evaluation")}
        parent = db.get("comparison", record["comparison_id"]) if record.get("comparison_id") else {}
        hidden = confirm_in_progress(parent, {c["experiment_id"]: db.get("experiment", c["experiment_id"]) for c in parent.get("conditions") or []})
        row = _experiment_row(record, [e for e in db.all_records("episode") if e["experiment_id"] == id], evaluations, id in hidden)
        records, files, numbers = _trace_experiment(record)
        if id in hidden:
            records, numbers = [r for r in records if r["kind"] != "evaluation"], []
    elif kind == "comparison":
        evaluations = {e["id"]: e for e in db.all_records("evaluation")}
        grouped = _by_experiment(db.all_records("episode"))
        members = [db.get("experiment", c["experiment_id"]) for c in record.get("conditions") or []]
        hidden = confirm_in_progress(record, {m["id"]: m for m in members})
        row = _comparison_row(record, {m["id"]: _experiment_row(m, grouped.get(m["id"], []), evaluations, m["id"] in hidden) for m in members})
        records, files, numbers = [_record("Comparison", "comparison", record)], [], []
        for condition, member in zip(record.get("conditions") or [], members):
            part_records, part_files, part_numbers = _trace_experiment(member)
            records += part_records
            files += [file for file in part_files if file["path"] not in {known["path"] for known in files}]
            numbers += [{**number, "label": f"{condition['name']}: {number['label'].lower()}"} for number in part_numbers]
        if hidden:
            records, numbers = [r for r in records if r["kind"] != "evaluation"], []
    elif kind == "teacher-student":
        row = _teacher_row(record)
        records, files, numbers, checks = _trace_teacher(record)
    elif kind == "study":
        view = studies.study_view(record, studies.Evidence())
        row = _study_row(view)
        records, files, numbers, checks = _trace_study(view)
    else:
        row = _scene_row(record)
        records, files, numbers = _trace_scene(record)
    return {"run": row, "records": records, "files": files, "numbers": numbers, "checks": checks}


# --- What is running, what waits, and why -----------------------------------------------------------------------

def _lane(id: str, name: str, slots: int, limit: int, jobs: list[dict[str, Any]], full: str, configurable: str | None = None) -> dict[str, Any]:
    running = [job for job in jobs if job["status"] == "running"]
    waiting = sorted((job for job in jobs if job["status"] != "running"), key=lambda job: job["created_at"])
    for position, job in enumerate(waiting):
        ahead = running[:1] if position == 0 and len(running) >= slots else waiting[position - 1:position]
        job["position"] = position + 1
        job["reason"] = (f"Waiting for “{ahead[0]['name']}” to finish. This lane runs {slots} at a time." if ahead
            else "The slot is free. It starts as soon as the worker picks it up.")
    return {"id": id, "name": name, "slots": slots, "limit": limit, "running": running, "waiting": waiting,
        "accepting": len(jobs) < limit, "when_full": full, "configurable": configurable}


def _active(kind: str, route: str, ids=None) -> list[dict[str, Any]]:
    return [{"kind": route, "id": r["id"], "name": r.get("name") or "Untitled", "status": r["status"], "created_at": r.get("started_at") or r["created_at"],
        "progress": without_host_paths(_progress(kind, r))}
        for r in db.all_records(kind) if r.get("status") in {"queued", "running"} and (ids is None or r["id"] in ids)]


def _progress(kind: str, record: dict[str, Any]) -> str | None:
    if kind == "experiment":
        return f"{record.get('completed', 0)} of {record.get('episodes')} episodes"
    if kind == "scene":
        steps = record.get("progress") or []
        return steps[-1].get("message") if steps and isinstance(steps[-1], dict) else None
    return record.get("message")


@router.get("/system")
def system():
    """This server process, the machine under it, and its job lanes with their real limits."""
    from studio import authoring_api, main, teacher_student
    from studio.code_rollout import WORKERS_ENV, worker_limit

    return {
        "version": main.app.version,
        "runtime": runtime_stamp(),
        "machine": machine(),
        "lanes": [
            _lane("experiments", "Experiments", 1, main.MAX_PENDING_EXPERIMENTS, _active("experiment", "experiment", set(main.cancelled)),
                "A ninth experiment is refused with an explanation instead of being queued. A comparison counts once per condition."),
            _lane("teacher-student", "Teacher → Student", 1, teacher_student.MAX_ACTIVE_RUNS, _active("teacher_student_run", "teacher-student"),
                "A fifth run is refused until one finishes or is cancelled."),
            _lane("scene-author", "Scene authoring", 1, authoring_api.MAX_PENDING_JOBS, _active("scene", "scene", set(authoring_api.jobs)),
                "A fifth scene job is refused until one finishes or is cancelled."),
        ],
        "rollout_workers": {"limit": worker_limit(), "setting": WORKERS_ENV,
            "note": "Sandboxed MuJoCo processes that all code-scene rollouts share."},
    }
