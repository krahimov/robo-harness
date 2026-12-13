"""A study answers one question with a protocol that is fixed before anything runs.

The protocol names the arms, the task, the judge version, the scene, the horizon, every seed of every phase and the
decision rule. It is hashed when the study is created and never edited. Each phase then runs as one ordinary matched
comparison: qualify shows that the task is doable and the judge works, pilot is for planning, confirm runs once and is
the only source of the result, and lock freezes that result with the evidence under it.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import Field

from studio import storage as db
from studio.comparisons import ComparisonCreate, Condition, create_comparison, export_comparison, interval
from studio.provenance import file_sha256, without_host_paths
from studio.schemas import ExperimentCreate, Scene, StrictModel

PhaseId = Literal["qualify", "pilot", "confirm"]
PHASES: tuple[PhaseId, ...] = ("qualify", "pilot", "confirm")
TITLES = {"qualify": "Qualify", "pilot": "Pilot", "confirm": "Confirm", "lock": "Lock"}
# Seeds for a further attempt are part of the protocol, so a repeated phase cannot pick its starts after the fact.
ATTEMPTS = {"qualify": 3, "pilot": 3, "confirm": 1}
MAX_SEED = 2**31 - 100  # the limit of `Scene.seed`
RESOLVED = {"pass", "fail"}

GATES = {
    "qualify": "Every arm ran every attempt, the judge passed or failed each one, and at least one attempt passed.",
    "pilot": "Every arm ran every attempt and the judge passed or failed each one. Pilot numbers are for planning and are never pooled into the result.",
    "confirm": "Runs once. The result is computed when every attempt has finished. If the phase fails, is cancelled or is interrupted, the study ends as inconclusive.",
}


class SentenceRoute(APIRoute):
    """Say what is wrong with a request in words instead of returning a list of error objects."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def readable(request):
            try:
                return await handle(request)
            except RequestValidationError as exc:
                raise HTTPException(422, " ".join(_sentence(error) for error in exc.errors()[:4])) from exc
        return readable


router = APIRouter(prefix="/api/studies", route_class=SentenceRoute)


def _sentence(error: dict[str, Any]) -> str:
    # "arms, 2, demo_ids" reads better with people counting from one.
    place = ", ".join(str(part + 1) if isinstance(part, int) else str(part).replace("_", " ") for part in error["loc"] if part != "body")
    message = error["msg"].removeprefix("Value error, ").rstrip(".")
    return f"{place[:1].upper() + place[1:]}: {message[:1].lower() + message[1:]}." if place else f"{message}."


class PhasePlan(StrictModel):
    episodes: int = Field(ge=1, le=24)
    first_seed: int = Field(ge=0, le=MAX_SEED)


class StudyPhases(StrictModel):
    qualify: PhasePlan
    pilot: PhasePlan
    confirm: PhasePlan


class StudyCreate(StrictModel):
    name: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=500)
    arms: list[Condition] = Field(min_length=2, max_length=4)
    reference_arm: str | None = Field(default=None, max_length=60)
    adapter: Literal["replay", "http", "icrt", "policy_v2", "hybrid_v2"] = "replay"
    judge_id: str
    task_id: str | None = Field(default=None, max_length=100)
    scene: Scene = Field(default_factory=lambda: Scene(variation=.04))
    horizon_steps: int = Field(default=180, ge=1, le=1200)
    instructions: str = Field(default="Place the target box inside its destination and release it.", max_length=4000)
    phases: StudyPhases
    alpha: float = Field(default=.05, gt=0, le=.2)


class StudyCommit(StudyCreate):
    # The digest the person was shown. If the records changed since then, nothing is saved.
    expected_sha256: str | None = Field(default=None, max_length=64)


# --- Protocol ---------------------------------------------------------------------------------------------------

def canonical(value: Any) -> str:
    """The exact text that is hashed: sorted keys, no spaces, UTF-8."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _recording(artifact_id: str) -> str:
    try:
        return file_sha256(db.ROOT / "artifacts" / f"{artifact_id}.json")
    except OSError as exc:
        raise HTTPException(409, "A recording this study rests on is missing from the data folder.") from exc


def exact_two_sided(gained: int, lost: int) -> float:
    """Exact two-sided sign test on discordant pairs, which is the exact form of McNemar's test."""
    count = gained + lost
    tail = sum(math.comb(count, k) for k in range(min(gained, lost) + 1)) / 2**count
    return min(1.0, 2 * tail)


def pairs_needed(alpha: float) -> int:
    """The fewest discordant pairs that can reach `alpha`, when all of them point the same way."""
    count = 1
    while exact_two_sided(count, 0) > alpha:
        count += 1
    return count


def _blocks(phase: str, plan: PhasePlan) -> list[list[int]]:
    return [list(range(plan.first_seed + turn * plan.episodes, plan.first_seed + (turn + 1) * plan.episodes)) for turn in range(ATTEMPTS[phase])]


def _span(seeds: list[int]) -> str:
    return f"{seeds[0]} to {seeds[-1]}" if len(seeds) > 1 else str(seeds[0])


def _check_seeds(blocks: dict[str, list[list[int]]], demos: dict[str, dict[str, Any]]) -> None:
    owned = {phase: [seed for block in turns for seed in block] for phase, turns in blocks.items()}
    for phase, seeds in owned.items():
        if seeds[-1] > MAX_SEED:
            raise HTTPException(422, f"{TITLES[phase]} seeds end at {seeds[-1]}, above the highest seed the simulator takes ({MAX_SEED}). Choose a lower first seed.")
        for other in PHASES[PHASES.index(phase) + 1:]:
            if set(seeds) & set(owned[other]):
                raise HTTPException(422, f"{TITLES[phase]} uses seeds {_span(seeds)} and {other} uses seeds {_span(owned[other])}. "
                    "They overlap. Give every phase its own seeds, including the ones reserved for further attempts.")
        for demo in demos.values():
            if demo["scene"]["seed"] in seeds:
                raise HTTPException(422, f"{TITLES[phase]} uses seed {demo['scene']['seed']}, which the demonstration “{demo['name']}” was recorded with. Choose a different first seed.")


def _inputs(arms: list[Condition], judge_id: str, task_id: str | None, scene: Scene, horizon: int, instructions: str) -> dict[str, Any]:
    """The stored records the arms rest on, checked by the same rules that start an experiment."""
    from studio import main
    frozen, prepared = [], {}
    for arm in arms:
        try:
            prepared = main.prepare_experiment(ExperimentCreate(name=arm.name, demo_ids=arm.demo_ids, judge_id=judge_id, adapter=arm.adapter,
                context_strategy=arm.context_strategy, scene=scene, episodes=1, horizon_steps=horizon, instructions=instructions, task_id=task_id))
        except HTTPException as exc:
            raise HTTPException(exc.status_code, f"Arm “{arm.name}”: {exc.detail}") from exc
        except KeyError as exc:
            raise HTTPException(422, f"Arm “{arm.name}” cannot be set up: {str(exc.args[0])}.") from exc
        except ValueError as exc:
            raise HTTPException(422, f"Arm “{arm.name}” cannot be set up: {exc}.") from exc
        frozen.append({**arm.model_dump(exclude={"demo_ids"}), "baseline": arm.adapter == "replay", "demonstrations": [
            {"id": demo["id"], "name": demo["name"], "seed": demo["scene"]["seed"], "recording_sha256": _recording(demo["artifact_id"])}
            for demo in prepared["context"]]})
    judge = {key: prepared["judge"].get(key) for key in ("id", "name", "version", "kind", "provider", "model", "tools", "require_review", "rubric")}
    return json.loads(canonical({"arms": frozen, "judge": judge, "task": prepared["task"]}))  # as it will be read back from storage


def build_protocol(spec: StudyCreate) -> dict[str, Any]:
    arms = [Condition(**{**arm.model_dump(), "name": arm.name.strip(), "adapter": arm.adapter or spec.adapter}) for arm in spec.arms]
    names = [arm.name for arm in arms]
    if not spec.name.strip() or not spec.question.strip():
        raise HTTPException(422, "Give the study a name and write down the question it answers.")
    if any(not name for name in names) or len(set(names)) != len(names):
        raise HTTPException(422, "Give every arm its own name.")
    if len({(arm.adapter, arm.context_strategy, tuple(arm.demo_ids)) for arm in arms}) != len(arms):
        raise HTTPException(422, "Two arms are the same. Change the demonstrations, the adapter or the context compiler of one of them.")
    reference = (spec.reference_arm or names[0]).strip()
    if reference not in names:
        raise HTTPException(422, f"The reference arm “{reference}” is not one of the arms.")
    if not spec.scene.variation and not any(item.variation for item in spec.scene.objects):
        raise HTTPException(422, "Nothing in this scene varies, so every seed would give the same start and repeated attempts would not be evidence. Set a position variation above 0.")
    inputs = _inputs(arms, spec.judge_id, spec.task_id, spec.scene, spec.horizon_steps, spec.instructions)
    blocks = {phase: _blocks(phase, getattr(spec.phases, phase)) for phase in PHASES}
    _check_seeds(blocks, {demo["id"]: demo for demo in (db.get("demo", id) for arm in arms for id in arm.demo_ids)})
    tests = len(arms) - 1
    return {
        "format": "robot-harness-study-protocol-v1",
        "name": spec.name.strip(),
        "question": spec.question.strip(),
        **inputs,
        "reference_arm": reference,
        "task_id": spec.task_id,
        "scene": spec.scene.model_dump(exclude={"seed"}),
        "horizon_steps": spec.horizon_steps,
        "instructions": spec.instructions,
        "phases": {phase: {"episodes_per_arm": getattr(spec.phases, phase).episodes, "seeds_by_attempt": blocks[phase], "gate": GATES[phase]} for phase in PHASES},
        "decision": {
            "source": "The confirm phase only, using the first verdict of every attempt.",
            "test": "Exact two-sided sign test (McNemar) on the seeds where an arm and the reference arm disagree.",
            "alpha": spec.alpha,
            "comparisons": tests,
            "threshold": spec.alpha / tests,
            "correction": "Bonferroni: alpha divided by the number of arms compared with the reference." if tests > 1 else "None needed for a single comparison.",
            "better": "p is at or below the threshold and the arm passed on more of the seeds where the two disagree.",
            "worse": "p is at or below the threshold and the arm passed on fewer of the seeds where the two disagree.",
            "no_difference_shown": "p is above the threshold. This does not show that the arms are equal.",
            "inconclusive": "An attempt of the arm or of the reference arm has no pass or fail verdict.",
        },
    }


def _notes(protocol: dict[str, Any]) -> list[dict[str, str]]:
    """Limits of a protocol that a reader should know. They follow from it, so they are not part of the hash."""
    notes = []
    size, rule = protocol["phases"]["confirm"]["episodes_per_arm"], protocol["decision"]
    needed = pairs_needed(rule["threshold"])
    if size < needed:
        notes.append({"tone": "warn", "text": f"This confirm size cannot show a difference. With {size} seed{'' if size == 1 else 's'} the smallest possible p is {exact_two_sided(size, 0):.3g}, "
            f"and the threshold is {rule['threshold']:.3g}. At least {needed} seeds are needed, all won by the same arm."})
    else:
        notes.append({"tone": "neutral", "text": f"The confirm phase can show a difference only if the arms disagree on at least {needed} of {size} seeds. A small true difference will usually read as no difference shown."})
    replays = [f"“{arm['name']}”" for arm in protocol["arms"] if arm["baseline"]]
    if replays:
        notes.append({"tone": "neutral", "text": f"{' and '.join([', '.join(replays[:-1]), replays[-1]] if len(replays) > 1 else replays)} {'replay' if len(replays) > 1 else 'replays'} a recorded trajectory. "
            "Replay is a baseline: it does not learn, and it is not in-context learning."})
    if protocol["scene"]["embodiment"] == "cartesian-gripper-v1":
        notes.append({"tone": "neutral", "text": "The Cartesian gripper uses an idealised grasp, so results describe this simulation and not a real arm."})
    return notes


def _used_confirm_seeds(protocol: dict[str, Any]) -> int:
    return len(set(protocol["phases"]["confirm"]["seeds_by_attempt"][0]) & {episode["scene"].get("seed") for episode in db.all_records("episode")})


def _seen_seeds(protocol: dict[str, Any], own_id: str | None = None) -> list[dict[str, str]]:
    """Said until confirm starts: before saving, the seeds can still be chosen differently; afterwards, a new study can be registered."""
    confirm = set(protocol["phases"]["confirm"]["seeds_by_attempt"][0])
    notes = []
    if used := _used_confirm_seeds(protocol):
        notes.append({"tone": "warn", "text": f"{used} of the {len(confirm)} confirm seeds already appear in runs on this machine. "
            + ("Choose seeds that nobody has looked at." if own_id is None else "A confirm phase started now would not be a first look at them.")})
    for other in db.all_records("study"):
        shared = confirm & {seed for phase in other["protocol"]["phases"].values() for block in phase["seeds_by_attempt"] for seed in block}
        if other["id"] != own_id and shared:
            notes.append({"tone": "warn", "text": f"{len(shared)} of the {len(confirm)} confirm seeds are also in the protocol of the study “{other['name']}”. "
                "Whichever study runs second does not test on seeds that nobody has looked at."})
    return notes


def _first_look(confirm: dict[str, Any]) -> list[dict[str, str]]:
    """Kept with the result: whether the seeds of the confirm phase had been run before it started."""
    used = confirm.get("seeds_already_run")
    return [{"tone": "warn", "text": f"{used} of the {len(confirm['seeds'])} confirm seeds had already been run on this machine when the confirm phase started. Its result is not a first look at them."}] if used else []


# --- Evidence of a phase ----------------------------------------------------------------------------------------

class Evidence:
    """Stored runs, episodes and first verdicts, read once for all the studies in an answer."""

    def __init__(self) -> None:
        self.comparisons = {item["id"]: item for item in db.all_records("comparison")}
        self.experiments = {item["id"]: item for item in db.all_records("experiment")}
        self.verdicts = {item["id"]: item.get("status") for item in db.all_records("evaluation")}
        self.episodes: dict[str, list[dict[str, Any]]] = {}
        for episode in db.all_records("episode"):
            self.episodes.setdefault(episode["experiment_id"], []).append(episode)


def _cells(experiment: dict[str, Any], seeds: list[int], evidence: Evidence) -> list[dict[str, Any]]:
    """One cell per planned seed. A seed without a recording stays visible as pending."""
    by_seed = {episode["scene"]["seed"]: episode for episode in evidence.episodes.get(experiment["id"], [])}
    cells = []
    for seed in seeds:
        episode = by_seed.get(seed, {})
        # The first verdict is the evidence. Judging an attempt again later must not change a study.
        evaluation_id = episode.get("initial_evaluation_id") or episode.get("evaluation_id")
        status = evidence.verdicts.get(evaluation_id, "pending")
        cells.append({"seed": seed, "status": status if status in {"pass", "fail", "unknown", "error", "pending"} else "unknown",
            "episode_id": episode.get("id"), "evaluation_id": evaluation_id, "artifact_id": episode.get("artifact_id")})
    return cells


def _deviation(protocol: dict[str, Any], attempt: dict[str, Any], comparison: dict[str, Any], experiments: list[dict[str, Any]]) -> str | None:
    """What a stored run does differently from the protocol. Nothing in the studio does this; an edited record would."""
    if comparison["seeds"] != attempt["seeds"] or attempt["seeds"] not in protocol["phases"][attempt["phase"]]["seeds_by_attempt"]:
        return "The seeds of this run are not the seeds in the protocol."
    if len(experiments) != len(protocol["arms"]):
        return "This run does not have the arms of the protocol."
    for arm, experiment in zip(protocol["arms"], experiments):
        if experiment["adapter"] != arm["adapter"] or [demo["id"] for demo in experiment["context"]] != [demo["id"] for demo in arm["demonstrations"]]:
            return f"The run of arm “{arm['name']}” used a different adapter or context."
        if any(experiment["judge"].get(key) != value for key, value in protocol["judge"].items()):
            return f"The run of arm “{arm['name']}” used a different judge."
        if experiment["task"] != protocol["task"] or experiment["horizon_steps"] != protocol["horizon_steps"] or {**experiment["scene"], "seed": None} != {**protocol["scene"], "seed": None}:
            return f"The run of arm “{arm['name']}” used a different task, scene or horizon."
    return None


def _attempt_view(protocol: dict[str, Any], attempt: dict[str, Any], evidence: Evidence) -> dict[str, Any]:
    """What happened in one attempt of a phase, and whether it met the gate."""
    phase, seeds = attempt["phase"], attempt["seeds"]
    comparison = evidence.comparisons.get(attempt["comparison_id"] or "")
    experiments = [evidence.experiments[c["experiment_id"]] for c in (comparison or {}).get("conditions", []) if c["experiment_id"] in evidence.experiments]
    states = {item["status"] for item in experiments}
    status = "running" if states & {"queued", "running"} else next((s for s in ("failed", "interrupted", "cancelled") if s in states), "completed" if experiments else "interrupted")
    view = {**attempt, "status": status, "planned": len(protocol["arms"]) * len(seeds), "recorded": sum(len(evidence.episodes.get(item["id"], [])) for item in experiments),
        "finished_at": max((item.get("finished_at") or "" for item in experiments), default="") or None if status != "running" else None,
        "runtime": (comparison or {}).get("runtime"), "errors": [without_host_paths(item["error"]) for item in experiments if item.get("error")], "withheld": False, "arms": None}
    arms = [{"name": arm["name"], "adapter": arm["adapter"], "baseline": arm["baseline"], "experiment_id": item["id"], "status": item["status"], "cells": _cells(item, seeds, evidence)}
        for arm, item in zip(protocol["arms"], experiments)]
    # No peeking: the verdicts of a confirm phase are shown only when all of its attempts have finished.
    if phase == "confirm" and status != "completed":
        view["withheld"] = True
    else:
        view["arms"] = [{**arm, **_tally(arm["cells"])} for arm in arms]
    view["gate"] = _gate(phase, status, arms, _deviation(protocol, attempt, comparison, experiments) if comparison and status == "completed" else None)
    return view


def _tally(cells: list[dict[str, Any]]) -> dict[str, Any]:
    passes, resolved = sum(c["status"] == "pass" for c in cells), sum(c["status"] in RESOLVED for c in cells)
    return {"passes": passes, "resolved": resolved, "unresolved": len(cells) - resolved, "rate": passes / resolved if resolved else None, "ci95": interval(passes, resolved)}


def _gate(phase: str, status: str, arms: list[dict[str, Any]], deviation: str | None) -> dict[str, Any]:
    if status == "running":
        return {"met": False, "reason": "The phase is still running."}
    if status != "completed":
        return {"met": False, "reason": {"failed": "A run failed before all attempts were recorded.", "cancelled": "The phase was cancelled.",
            "interrupted": "The server stopped while the phase was running."}[status]}
    if deviation:
        return {"met": False, "reason": deviation}
    cells = [cell for arm in arms for cell in arm["cells"]]
    open_cells = sum(cell["status"] not in RESOLVED for cell in cells)
    passes = sum(cell["status"] == "pass" for cell in cells)
    if phase == "confirm":
        missing = sum(cell["status"] == "pending" for cell in cells)
        if missing:
            return {"met": False, "reason": f"{missing} of {len(cells)} attempts have no stored recording or verdict."}
        return {"met": True, "reason": f"All {len(cells)} attempts finished." + (f" {open_cells} have no pass or fail verdict." if open_cells else "")}
    if open_cells:
        return {"met": False, "reason": f"{open_cells} of {len(cells)} attempts have no pass or fail verdict, because the judge failed or could not tell."}
    if phase == "qualify" and not passes:
        return {"met": False, "reason": "No arm passed a single attempt, so this does not show that the task can be done."}
    return {"met": True, "reason": f"All {len(cells)} attempts have a verdict" + (f" and {passes} passed." if phase == "qualify" else ".")}


def confirm_result(protocol: dict[str, Any], arms: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the decision rule of the protocol to a finished confirm phase."""
    reference = next(arm for arm in arms if arm["name"] == protocol["reference_arm"])
    base = {cell["seed"]: cell["status"] for cell in reference["cells"]}
    rule, rows = protocol["decision"], []
    for arm in arms:
        row = {key: arm[key] for key in ("name", "adapter", "baseline", "passes", "resolved", "unresolved", "rate", "ci95")}
        row["attempts"] = len(arm["cells"])
        if arm is reference:
            rows.append({**row, "reference": True, "paired": None, "decision": None})
            continue
        pairs = [(base[cell["seed"]], cell["status"]) for cell in arm["cells"]]
        known = [pair for pair in pairs if set(pair) <= RESOLVED]
        gained, lost = known.count(("fail", "pass")), known.count(("pass", "fail"))
        p = exact_two_sided(gained, lost)
        paired = {"pairs": len(known), "arm_only": gained, "reference_only": lost, "both": known.count(("pass", "pass")), "neither": known.count(("fail", "fail")),
            "unresolved": len(pairs) - len(known), "p_two_sided": p}
        decision = "inconclusive" if paired["unresolved"] else "no_difference_shown" if p > rule["threshold"] else "better" if gained > lost else "worse"
        rows.append({**row, "reference": False, "paired": paired, "decision": decision, "sentence": _verdict(row["name"], reference["name"], decision, paired, rule["threshold"])})
    return {"reference_arm": reference["name"], "alpha": rule["alpha"], "threshold": rule["threshold"], "arms": rows}


def _verdict(arm: str, reference: str, decision: str, paired: dict[str, Any], threshold: float) -> str:
    counts = (f"They disagreed on {paired['arm_only'] + paired['reference_only']} of {paired['pairs']} seeds: “{arm}” alone passed {paired['arm_only']}, “{reference}” alone passed {paired['reference_only']} "
        f"(p = {paired['p_two_sided']:.3g}, threshold {threshold:.3g}).")
    lead = {"better": f"“{arm}” passed more often than “{reference}” on these seeds.", "worse": f"“{arm}” passed less often than “{reference}” on these seeds.",
        "no_difference_shown": f"No difference shown between “{arm}” and “{reference}”. This does not show that they are equal.",
        "inconclusive": f"Inconclusive for “{arm}” against “{reference}”: {paired['unresolved']} seed{'' if paired['unresolved'] == 1 else 's'} without a verdict on both sides."}[decision]
    return f"{lead} {counts}"


# --- A study as it is served ------------------------------------------------------------------------------------

def study_view(study: dict[str, Any], evidence: Evidence) -> dict[str, Any]:
    protocol, lock = study["protocol"], study["lock"]
    protocol_ok = digest(protocol) == study["protocol_sha256"]
    views = [_attempt_view(protocol, attempt, evidence) for attempt in study["attempts"]]
    phases, before = [], None
    for phase in PHASES:
        mine = [view for view in views if view["phase"] == phase]
        last = mine[-1] if mine else None
        state = "waiting" if not last else "running" if last["status"] == "running" else "passed" if last["gate"]["met"] else "failed" if last["status"] == "completed" else last["status"]
        left = ATTEMPTS[phase] - len(mine)
        reason, can_start = "", False
        if state in {"running", "passed"} or (lock and last):
            reason = last["gate"]["reason"]
        elif not protocol_ok:
            reason = "The stored protocol no longer matches its hash."
        elif before and before["state"] != "passed":
            reason = f"{TITLES[before['id']]} has not met its gate yet."
        elif phase == "confirm" and mine:
            reason = f"{last['gate']['reason']} A confirm phase runs once, so the study ends as inconclusive."
        elif not left:
            reason = f"{last['gate']['reason']} All {ATTEMPTS[phase]} attempts in the protocol are used."
        else:
            can_start = True
            reason = f"{last['gate']['reason']} A further attempt uses the next reserved seeds." if last else f"{TITLES[before['id']]} met its gate." if before else "Nothing has to finish first."
        before = {"id": phase, "title": TITLES[phase], "state": state, "can_start": can_start, "reason": reason, "gate": protocol["phases"][phase]["gate"], "episodes_per_arm": protocol["phases"][phase]["episodes_per_arm"],
            "attempts_allowed": len(protocol["phases"][phase]["seeds_by_attempt"]), "next_seeds": protocol["phases"][phase]["seeds_by_attempt"][len(mine)] if can_start or (not mine) else None, "attempts": mine}
        phases.append(before)
    confirm = phases[-1]
    confirmed = confirm["state"] == "passed"
    result = lock["snapshot"]["result"] if lock else confirm_result(protocol, confirm["attempts"][-1]["arms"]) if confirmed else None
    ended = next((p for p in phases if p["attempts"] and not p["can_start"] and p["state"] not in {"running", "passed"}), None)
    status = ("locked" if lock else "altered" if not protocol_ok else "running" if any(p["state"] == "running" for p in phases) else "awaiting_lock" if confirmed
        else "inconclusive" if confirm["attempts"] else "stopped" if ended else "open")
    can_lock = status == "awaiting_lock"
    return {
        "id": study["id"], "name": study["name"], "question": study["question"], "created_at": study["created_at"], "runtime": study.get("runtime"), "status": status,
        "ended_because": ended["reason"] if ended and not lock else None,
        "protocol": protocol, "protocol_sha256": study["protocol_sha256"], "protocol_matches": protocol_ok, "phases": phases,
        "next_phase": next((p["id"] for p in phases if p["can_start"]), None), "result": result,
        "lock": {"can_lock": can_lock, "locked_at": lock["locked_at"] if lock else None, "sha256": lock["sha256"] if lock else None,
            "matches": digest(lock["snapshot"]) == lock["sha256"] if lock else None, "snapshot": lock["snapshot"] if lock else None,
            "reason": "The result is frozen. Nothing in this study can be started or changed." if lock else "Confirm finished. Locking freezes its result and the evidence under it." if can_lock
                else "Confirm did not finish, so there is no result to lock." if status == "inconclusive" else "Waits for confirm to finish."},
    }


def _read(id: str) -> dict[str, Any]:
    """A study as stored. The lock keeps a reader from seeing a phase that is only half started."""
    from studio import main
    with main.queue_lock:
        try:
            return db.get("study", id)
        except KeyError as exc:
            raise HTTPException(404, "There is no study with this address. It may belong to another data folder.") from exc


def study_detail(id: str) -> dict[str, Any]:
    study = _read(id)
    confirm = next((attempt for attempt in study["attempts"] if attempt["phase"] == "confirm"), None)
    return {**study_view(study, Evidence()), "notes": (_first_look(confirm) if confirm else _seen_seeds(study["protocol"], id)) + _notes(study["protocol"])}


def list_studies_view(evidence: Evidence | None = None) -> list[dict[str, Any]]:
    from studio import main
    with main.queue_lock:
        studies = db.all_records("study")
    if not studies:
        return []
    evidence = evidence or Evidence()
    return [study_view(study, evidence) for study in studies]


# --- Endpoints --------------------------------------------------------------------------------------------------

@router.get("")
def list_studies():
    return list_studies_view()


@router.post("/preview")
def preview_study(spec: StudyCreate):
    """The protocol and its hash as they would be saved. Nothing is stored and nothing runs."""
    protocol = build_protocol(spec)
    return {"protocol": protocol, "protocol_text": canonical(protocol), "protocol_sha256": digest(protocol), "notes": _seen_seeds(protocol) + _notes(protocol)}


@router.post("", status_code=201)
def create_study(spec: StudyCommit):
    """Write the protocol down and hash it. No phase starts here."""
    protocol = build_protocol(spec)
    sha = digest(protocol)
    if spec.expected_sha256 and spec.expected_sha256 != sha:
        raise HTTPException(409, "The protocol changed since you reviewed it, because a record it uses changed. Review it again before saving.")
    return study_detail(db.save("study", {"name": protocol["name"], "question": protocol["question"], "protocol": protocol, "protocol_sha256": sha, "attempts": [], "lock": None})["id"])


@router.get("/{id}")
def get_study(id: str):
    return study_detail(id)


def _open(view: dict[str, Any]) -> None:
    """Refuse any change to a study that is locked or whose protocol was edited behind the studio's back."""
    if view["status"] == "locked":
        raise HTTPException(409, "This study is locked. Nothing in it can be started, cancelled or changed.")
    if view["status"] == "altered":
        raise HTTPException(409, "The stored protocol no longer matches the hash taken when the study was created. Nothing more can run or be locked.")


def _check_inputs(protocol: dict[str, Any], arms: list[Condition], scene: Scene) -> None:
    current = _inputs(arms, protocol["judge"]["id"], protocol["task_id"], scene, protocol["horizon_steps"], protocol["instructions"])
    for part, label in (("arms", "A demonstration"), ("judge", "The judge version"), ("task", "The task")):
        if current[part] != protocol[part]:
            raise HTTPException(409, f"{label} changed since the protocol was written, so this phase would not test what the study registered. Create a new study.")


@router.post("/{id}/phases/{phase}/start", status_code=202)
def start_phase(id: str, phase: PhaseId):
    from studio import main
    with main.queue_lock:
        study = _read(id)
        view = study_view(study, Evidence())
        _open(view)
        plan = next(item for item in view["phases"] if item["id"] == phase)
        if not plan["can_start"]:
            raise HTTPException(409, f"{TITLES[phase]} cannot start. {plan['reason']}")
        protocol = study["protocol"]
        free = main.MAX_PENDING_EXPERIMENTS - len(main.cancelled)
        if len(protocol["arms"]) > free:
            raise HTTPException(429, f"{TITLES[phase]} needs {len(protocol['arms'])} places in the experiment queue and {free} {'is' if free == 1 else 'are'} free. Wait for a run to finish, then start it again.")
        seeds = plan["next_seeds"]
        scene = Scene(**{**protocol["scene"], "seed": seeds[0]})
        arms = [Condition(name=arm["name"], adapter=arm["adapter"], context_strategy=arm["context_strategy"], demo_ids=[demo["id"] for demo in arm["demonstrations"]]) for arm in protocol["arms"]]
        _check_inputs(protocol, arms, scene)
        spec = ComparisonCreate(name=f"{study['name']} / {TITLES[phase]}", conditions=arms, judge_id=protocol["judge"]["id"], adapter=arms[0].adapter, scene=scene, episodes=len(seeds),
            horizon_steps=protocol["horizon_steps"], instructions=protocol["instructions"], task_id=protocol["task_id"])
        # The attempt is recorded before its runs exist: if the process dies in between, the seeds count as used.
        attempt = {"phase": phase, "attempt": len(plan["attempts"]) + 1, "seeds": seeds, "started_at": db.now(), "comparison_id": None}
        if phase == "confirm":
            attempt["seeds_already_run"] = _used_confirm_seeds(protocol)
        db.update("study", id, attempts=[*study["attempts"], attempt])
        try:
            comparison = create_comparison(spec)
        except (HTTPException, KeyError, ValueError):  # refused before anything was saved or queued
            db.update("study", id, attempts=study["attempts"])
            raise
        db.update("study", id, attempts=[*study["attempts"], {**attempt, "comparison_id": comparison["id"]}])
        db.update("comparison", comparison["id"], study_id=id, study_phase=phase)
    return study_detail(id)


@router.post("/{id}/cancel")
def cancel_phase(id: str):
    """Stop the phase that is running. What it recorded is kept, and a stopped confirm ends the study."""
    from studio import main
    with main.queue_lock:
        view = study_view(_read(id), Evidence())
        _open(view)
        running = next((attempt for phase in view["phases"] for attempt in phase["attempts"] if attempt["status"] == "running"), None)
        if not running:
            raise HTTPException(409, "No phase of this study is running, so there is nothing to cancel.")
        for condition in db.get("comparison", running["comparison_id"])["conditions"]:
            main.cancel_experiment(condition["experiment_id"])
    return {"requested": True, "phase": running["phase"]}


@router.post("/{id}/lock")
def lock_study(id: str):
    from studio import main
    with main.queue_lock:
        study = _read(id)
        view = study_view(study, Evidence())
        _open(view)
        if not view["lock"]["can_lock"]:
            raise HTTPException(409, f"This study cannot be locked. {view['lock']['reason']}")
        confirm = view["phases"][-1]["attempts"][-1]
        locked_at = db.now()
        snapshot = {
            "format": "robot-harness-study-lock-v1",
            "study_id": id,
            "question": view["question"],
            "protocol_sha256": view["protocol_sha256"],
            "locked_at": locked_at,
            "phases": [{key: attempt[key] for key in ("phase", "attempt", "seeds", "seeds_already_run", "comparison_id", "status", "started_at", "finished_at", "runtime", "gate") if key in attempt}
                for phase in view["phases"] for attempt in phase["attempts"]],
            "result": view["result"],
            "evidence": [{"arm": arm["name"], "experiment_id": arm["experiment_id"], **{key: cell[key] for key in ("seed", "status", "episode_id", "evaluation_id")},
                "recording_sha256": _recording(cell["artifact_id"])} for arm in confirm["arms"] for cell in arm["cells"]],
        }
        db.update("study", id, lock={"locked_at": locked_at, "sha256": digest(snapshot), "snapshot": snapshot})
    return study_detail(id)


@router.get("/{id}/export")
def export_study(id: str):
    """Everything needed to check the study elsewhere, with the exact texts that were hashed."""
    view = study_detail(id)
    finished = [attempt["comparison_id"] for phase in view["phases"] for attempt in phase["attempts"] if attempt["comparison_id"] and attempt["status"] != "running"]
    return {"format": "robot-harness-study-v1", "study": view, "protocol_text": canonical(view["protocol"]),
        "lock_text": canonical(view["lock"]["snapshot"]) if view["lock"]["snapshot"] else None, "comparisons": [export_comparison(id) for id in finished]}
