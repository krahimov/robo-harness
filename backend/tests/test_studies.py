"""A study's protocol is fixed first, its phases run in order, and its locked result never changes."""
import hashlib
import json
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from studio import author_providers, provenance, storage, studies
from studio.comparisons import interval


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    monkeypatch.setattr(author_providers, "codex_status", lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"})
    from studio.main import app
    with TestClient(app) as client:
        yield client


@pytest.fixture
def verdicts(monkeypatch):
    """Judge by seed and arm instead of by physics, so a test can choose who passes. Returns the plan to fill in."""
    from studio import main
    plan = {}
    original = main.evaluate

    def judged(artifact, judge):
        status = plan.get((artifact["scene"]["seed"], len(artifact["demonstration_starts"])), "pass")
        if status == "raise":
            raise RuntimeError("judge at /Users/someone/judge.py is down")
        return {**original(artifact, judge), "status": status}

    def marked(adapter, demonstrations, **kwargs):
        model = build(adapter, demonstrations=demonstrations, **kwargs)
        model.metadata = {"adapter": adapter, "context": len(demonstrations)}
        return model

    build = main.build_model
    monkeypatch.setattr(main, "build_model", marked)
    monkeypatch.setattr(main, "evaluate", lambda artifact, judge: judged({**artifact, "demonstration_starts": range(artifact["model"]["context"])}, judge))
    return plan


ONE, TWO = "One demonstration", "Two demonstrations"


def spec(client, **changes):
    """Two replay arms: one demonstration, and the same one plus a second. Seeds: 1000-1005, 2000-2002, 3000 on."""
    bootstrap = client.get("/api/bootstrap").json()
    first = next(d for d in bootstrap["demos"] if d["name"] != "Second start")
    second = next((d for d in bootstrap["demos"] if d["name"] == "Second start"), None) or client.post("/api/demos", json={"name": "Second start", "scene": {"seed": 17, "cube_x": -.29}}).json()
    return {"name": "Second demonstration", "question": "Does a second demonstration help replay reach more starts?", "judge_id": bootstrap["judges"][0]["id"],
        "arms": [{"name": ONE, "demo_ids": [first["id"]]}, {"name": TWO, "demo_ids": [first["id"], second["id"]]}], "scene": {"variation": .02}, "horizon_steps": 190,
        "phases": {"qualify": {"episodes": 1, "first_seed": 1000}, "pilot": {"episodes": 1, "first_seed": 2000}, "confirm": {"episodes": 2, "first_seed": 3000}}, **changes}


def create(client, **changes):
    response = client.post("/api/studies", json=spec(client, **changes))
    assert response.status_code == 201, response.text
    return response.json()


def phase_of(study, phase):
    return next(item for item in study["phases"] if item["id"] == phase)


def start(client, study, phase):
    return client.post(f"/api/studies/{study['id']}/phases/{phase}/start")


def settle(client, id, seconds=30):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        study = client.get(f"/api/studies/{id}").json()
        if study["status"] != "running":
            return study
        time.sleep(.02)
    pytest.fail("The phase did not finish")


def run(client, study, *phases):
    for phase in phases:
        response = start(client, study, phase)
        assert response.status_code == 202, response.text
        study = settle(client, study["id"])
    return study


def overwrite(kind, id, change):
    """Edit a stored record the way somebody with a database tool would."""
    with sqlite3.connect(storage.ROOT / "studio.sqlite") as db:
        body = json.loads(db.execute("SELECT body FROM records WHERE kind=? AND id=?", (kind, id)).fetchone()[0])
        change(body)
        db.execute("UPDATE records SET body=? WHERE kind=? AND id=?", (json.dumps(body), kind, id))


# --- The protocol ----------------------------------------------------------------------------------------------

def test_protocol_names_everything_and_is_hashed_before_anything_runs(client, tmp_path):
    body = spec(client)
    preview = client.post("/api/studies/preview", json=body).json()
    assert not storage.all_records("study") and not storage.all_records("experiment")
    assert hashlib.sha256(preview["protocol_text"].encode()).hexdigest() == preview["protocol_sha256"]
    study = client.post("/api/studies", json={**body, "expected_sha256": preview["protocol_sha256"]}).json()
    assert study["protocol"] == preview["protocol"] and study["protocol_sha256"] == preview["protocol_sha256"]
    assert study["status"] == "open" and study["next_phase"] == "qualify" and study["runtime"] == provenance.runtime_stamp()
    assert not storage.all_records("comparison")
    protocol = study["protocol"]
    assert protocol["phases"]["qualify"]["seeds_by_attempt"] == [[1000], [1001], [1002]]
    assert protocol["phases"]["pilot"]["seeds_by_attempt"] == [[2000], [2001], [2002]]
    assert protocol["phases"]["confirm"]["seeds_by_attempt"] == [[3000, 3001]]
    assert protocol["judge"]["rubric"] and protocol["judge"]["version"] == 1 and protocol["horizon_steps"] == 190
    assert protocol["reference_arm"] == ONE and all(arm["baseline"] for arm in protocol["arms"])
    demo = protocol["arms"][0]["demonstrations"][0]
    artifact = tmp_path / "artifacts" / f"{storage.get('demo', demo['id'])['artifact_id']}.json"
    assert demo["recording_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert any("cannot show a difference" in note["text"] for note in study["notes"])
    assert any("not in-context learning" in note["text"] for note in study["notes"])


def test_what_was_reviewed_is_what_is_saved(client):
    response = client.post("/api/studies", json={**spec(client), "expected_sha256": "0" * 64})
    assert response.status_code == 409 and "Review it again" in response.json()["detail"]
    assert not storage.all_records("study")


def phases(**starts):
    return {name: {"episodes": 2, "first_seed": first} for name, first in {"qualify": 1000, "pilot": 2000, "confirm": 3000, **starts}.items()}


@pytest.mark.parametrize("changes, said", [
    ({"phases": phases(pilot=1005)}, "Qualify uses seeds 1000 to 1005 and pilot uses seeds 1005 to 1010. They overlap."),
    ({"phases": phases(confirm=2004)}, "Pilot uses seeds 2000 to 2005 and confirm uses seeds 2004 to 2005. They overlap."),
    # Seed 42 belongs to the first demonstration. It would only be used by the third attempt, which is still refused.
    ({"phases": phases(qualify=37)}, "Qualify uses seed 42, which the demonstration “Block to tray / full demonstration” was recorded with."),
    ({"phases": phases(confirm=2**31 - 100)}, "above the highest seed"),
    ({"phases": {**phases(), "confirm": {"episodes": 25, "first_seed": 3000}}}, "Phases, confirm, episodes: input should be less than or equal to 24."),
    ({"scene": {"variation": 0}}, "Nothing in this scene varies"),
    ({"question": " "}, "write down the question"),
    ({"reference_arm": "Nobody"}, "The reference arm “Nobody” is not one of the arms."),
    ({"judge_id": "missing"}, f"Arm “{ONE}” cannot be set up: judge not found."),
    ({"task_id": "missing"}, "task not found"),
    ({"surprise": 1}, "Surprise: extra inputs are not permitted."),
])
def test_invalid_protocols_are_refused_in_words(client, changes, said):
    for path in ("/api/studies/preview", "/api/studies"):
        response = client.post(path, json=spec(client, **changes))
        assert response.status_code == 422, response.text
        assert isinstance(response.json()["detail"], str) and said.lower() in response.json()["detail"].lower()
    assert not storage.all_records("study")


def test_arms_must_differ_be_named_and_be_runnable(client):
    body = spec(client)
    one, two = body["arms"]
    for arms, status, said in (
        ([one], 422, "at least 2 items"),
        ([one] * 5, 422, "at most 4 items"),
        ([one, {**two, "name": ONE + " "}], 422, "its own name"),
        ([one, {**one, "name": "Copy"}], 422, "Two arms are the same"),
        ([one, {"name": "Nothing", "demo_ids": []}], 422, "Arm “Nothing”: Trajectory replay requires a demonstration"),
        ([one, {**two, "demo_ids": ["missing"]}], 422, "demo not found"),
        ([one, {**two, "demo_ids": one["demo_ids"] * 2}], 422, "duplicate demonstrations"),
        ([one, {**two, "adapter": "http"}], 409, f"Arm “{TWO}”: The robotics model endpoint is not connected"),
    ):
        response = client.post("/api/studies", json={**body, "arms": arms})
        assert response.status_code == status and said in response.json()["detail"], response.text
    assert not storage.all_records("study")


# --- Order and gates --------------------------------------------------------------------------------------------

def test_a_whole_study_runs_in_order_and_locks(client, tmp_path):
    study = create(client)
    for early in ("pilot", "confirm"):
        response = start(client, study, early)
        assert response.status_code == 409 and "has not met its gate yet" in response.json()["detail"]
    assert client.post(f"/api/studies/{study['id']}/lock").status_code == 409
    assert start(client, study, "lock").status_code == 422

    study = run(client, study, "qualify")
    qualify = phase_of(study, "qualify")
    assert qualify["state"] == "passed" and qualify["attempts"][0]["gate"]["met"]
    again = start(client, study, "qualify")
    assert again.status_code == 409  # a gate that is met cannot be rolled again
    assert start(client, study, "confirm").status_code == 409

    study = run(client, study, "pilot")
    assert study["result"] is None and phase_of(study, "pilot")["attempts"][0]["arms"][0]["passes"] == 1
    study = run(client, study, "confirm")
    assert study["status"] == "awaiting_lock" and study["lock"]["can_lock"]
    # Every phase is one ordinary comparison with the same seeds for every arm, and no seed is used twice.
    seeds = []
    for phase in study["phases"]:
        comparison = client.get(f"/api/comparisons/{phase['attempts'][0]['comparison_id']}").json()
        assert comparison["study_id"] == study["id"] and comparison["study_phase"] == phase["id"]
        assert [[a["seed"] for a in c["attempts"]] for c in comparison["conditions"]] == [comparison["seeds"]] * 2
        seeds += comparison["seeds"]
    assert len(seeds) == len(set(seeds)) == 4
    # The pilot is not pooled: the result counts the two confirm seeds only.
    assert [(arm["passes"], arm["resolved"], arm["attempts"]) for arm in study["result"]["arms"]] == [(2, 2, 2), (2, 2, 2)]
    assert start(client, study, "confirm").status_code == 409

    locked = client.post(f"/api/studies/{study['id']}/lock").json()
    assert locked["status"] == "locked" and locked["result"] == study["result"]
    snapshot = locked["lock"]["snapshot"]
    assert locked["lock"]["sha256"] == studies.digest(snapshot) and locked["lock"]["matches"] is True
    assert [p["runtime"] for p in snapshot["phases"]] == [provenance.runtime_stamp()] * 3
    assert snapshot["protocol_sha256"] == study["protocol_sha256"] and len(snapshot["evidence"]) == 4
    for item in snapshot["evidence"]:
        assert storage.get("evaluation", item["evaluation_id"])["status"] == item["status"]
        assert storage.get("evaluation", item["evaluation_id"])["episode_id"] == item["episode_id"]
        data = (tmp_path / "artifacts" / f"{storage.get('episode', item['episode_id'])['artifact_id']}.json").read_bytes()
        assert hashlib.sha256(data).hexdigest() == item["recording_sha256"]
    count = len(storage.all_records("experiment"))
    for path in ("phases/qualify/start", "phases/pilot/start", "phases/confirm/start", "cancel", "lock"):
        response = client.post(f"/api/studies/{study['id']}/{path}")
        assert response.status_code == 409 and "locked" in response.json()["detail"]
    assert len(storage.all_records("experiment")) == count

    exported = client.get(f"/api/studies/{study['id']}/export").json()
    assert hashlib.sha256(exported["protocol_text"].encode()).hexdigest() == study["protocol_sha256"]
    assert hashlib.sha256(exported["lock_text"].encode()).hexdigest() == locked["lock"]["sha256"]
    assert len(exported["comparisons"]) == 3
    for answer in (exported, locked, client.get("/api/studies").json(), client.get(f"/api/runs/study/{study['id']}").json()):
        assert str(tmp_path) not in json.dumps(answer)


def test_qualify_needs_one_pass_and_may_try_again_on_reserved_seeds(client, verdicts):
    verdicts.update({(1000, 1): "fail", (1000, 2): "fail", (1001, 1): "fail"})
    study = run(client, create(client), "qualify")
    qualify = phase_of(study, "qualify")
    assert qualify["state"] == "failed" and "No arm passed a single attempt" in qualify["reason"]
    assert qualify["can_start"] and qualify["next_seeds"] == [1001]
    assert start(client, study, "pilot").status_code == 409
    study = run(client, study, "qualify")  # one passing arm is enough, whichever it is
    qualify = phase_of(study, "qualify")
    assert [(a["attempt"], a["seeds"], a["gate"]["met"]) for a in qualify["attempts"]] == [(1, [1000], False), (2, [1001], True)]
    assert phase_of(study, "pilot")["can_start"]


@pytest.mark.parametrize("status, said", [("raise", "no pass or fail verdict"), ("unknown", "no pass or fail verdict")])
def test_judge_errors_and_unknown_verdicts_shut_the_gates(client, verdicts, status, said, tmp_path):
    verdicts[(1000, 2)] = status
    study = run(client, create(client), "qualify")
    assert said in phase_of(study, "qualify")["reason"] and not phase_of(study, "pilot")["can_start"]
    verdicts[(2000, 1)] = status
    study = run(client, study, "qualify", "pilot")
    assert said in phase_of(study, "pilot")["reason"] and not phase_of(study, "confirm")["can_start"]
    assert phase_of(study, "qualify")["state"] == "passed"
    assert "/Users/" not in json.dumps(study)


def test_a_study_stops_when_the_planned_attempts_are_used(client, verdicts):
    verdicts.update({(seed, arm): "fail" for seed in (1000, 1001, 1002) for arm in (1, 2)})
    study = run(client, create(client), "qualify", "qualify", "qualify")
    assert study["status"] == "stopped" and "All 3 attempts in the protocol are used" in study["ended_because"]
    assert start(client, study, "qualify").status_code == 409
    assert len(phase_of(study, "qualify")["attempts"]) == 3


# --- The result -------------------------------------------------------------------------------------------------

def test_decision_rule_on_paired_seeds(client, verdicts):
    verdicts.update({(3000 + n, 1): "fail" for n in range(6)})
    six = {"qualify": {"episodes": 1, "first_seed": 1000}, "pilot": {"episodes": 1, "first_seed": 2000}, "confirm": {"episodes": 6, "first_seed": 3000}}
    study = run(client, create(client, phases=six, horizon_steps=5), "qualify", "pilot", "confirm")
    reference, arm = study["result"]["arms"]
    assert reference["reference"] and reference["passes"] == 0 and reference["decision"] is None and reference["ci95"] == interval(0, 6)
    assert (arm["paired"]["arm_only"], arm["paired"]["reference_only"], arm["paired"]["pairs"]) == (6, 0, 6)
    assert arm["paired"]["p_two_sided"] == 2 / 2**6 and arm["decision"] == "better"


def test_an_unresolved_confirm_attempt_makes_the_decision_inconclusive(client, verdicts):
    verdicts[(3001, 2)] = "raise"
    study = run(client, create(client), "qualify", "pilot", "confirm")
    arm = study["result"]["arms"][1]
    assert study["status"] == "awaiting_lock" and arm["unresolved"] == 1 and arm["resolved"] == 1
    assert arm["decision"] == "inconclusive" and arm["paired"]["unresolved"] == 1
    assert client.post(f"/api/studies/{study['id']}/lock").json()["result"]["arms"][1]["decision"] == "inconclusive"


def arms_of(passes):
    return [{"name": name, "adapter": "replay", "baseline": True, "cells": [{"seed": n, "status": s} for n, s in enumerate(row)], **studies._tally([{"status": s} for s in row])} for name, row in passes.items()]


def test_threshold_is_divided_between_arms_and_worse_is_reported(client):
    body = spec(client)
    third = {"name": "Reverse order", "demo_ids": body["arms"][1]["demo_ids"][::-1]}
    protocol = client.post("/api/studies/preview", json={**body, "arms": [*body["arms"], third]}).json()["protocol"]
    assert protocol["decision"]["comparisons"] == 2 and protocol["decision"]["threshold"] == .025
    rows = {ONE: ["pass"] * 7, TWO: ["fail"] * 7, third["name"]: ["fail"] * 6 + ["pass"]}
    _, two, three = studies.confirm_result(protocol, arms_of(rows))["arms"]
    assert two["decision"] == "worse" and two["paired"]["p_two_sided"] == 2 / 2**7
    assert three["paired"]["p_two_sided"] == 2 / 2**6 and three["decision"] == "no_difference_shown"  # .031 is above .025


def test_exact_test_values():
    assert studies.exact_two_sided(0, 0) == 1 and studies.exact_two_sided(3, 3) == 1
    assert studies.exact_two_sided(8, 1) == studies.exact_two_sided(1, 8) == 2 * 10 / 512
    assert studies.pairs_needed(.05) == 6 and studies.pairs_needed(.025) == 7


def test_rejudging_changes_neither_an_unlocked_nor_a_locked_result(client):
    study = run(client, create(client), "qualify", "pilot", "confirm")
    evidence = phase_of(study, "confirm")["attempts"][0]["arms"][0]["cells"][0]

    def rejudge():
        changed = storage.save("evaluation", {"episode_id": evidence["episode_id"], "status": "fail", "outcomes": []})
        storage.update("episode", evidence["episode_id"], evaluation_id=changed["id"])
    rejudge()
    assert client.get(f"/api/studies/{study['id']}").json() == study
    locked = client.post(f"/api/studies/{study['id']}/lock").json()
    assert locked["result"] == study["result"]
    rejudge()
    assert client.post(f"/api/episodes/{evidence['episode_id']}/evaluate", json={"judge_id": study["protocol"]["judge"]["id"]}).status_code == 201
    assert client.get(f"/api/studies/{study['id']}").json() == locked


# --- One phase at a time ----------------------------------------------------------------------------------------

@pytest.fixture
def held(client, monkeypatch):
    """Keep runs queued until the test lets the worker go."""
    from studio import main
    gate, original = threading.Event(), main.run_experiment

    def wait(id, event):
        gate.wait(20)
        original(id, event)
    monkeypatch.setattr(main, "run_experiment", wait)
    yield gate
    gate.set()


def test_a_running_phase_cannot_be_started_twice(client, held):
    study = create(client)
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(start(client, study, "qualify").status_code)) for _ in range(3)]
    [thread.start() for thread in threads], [thread.join() for thread in threads]
    assert sorted(answers) == [202, 409, 409]
    assert len(storage.all_records("comparison")) == 1 and len(storage.all_records("experiment")) == 2
    running = client.get(f"/api/studies/{study['id']}").json()
    assert running["status"] == "running" and phase_of(running, "qualify")["attempts"][0]["status"] == "running"
    held.set()
    assert settle(client, study["id"])["next_phase"] == "pilot"


def test_confirm_verdicts_are_withheld_until_every_attempt_finished(client, monkeypatch):
    from studio import main
    study = run(client, create(client), "qualify", "pilot")
    seen, listed, traced, opened, refused, original = [], [], [], [], [], main.save_evaluation

    def peek(*args):
        evaluation = original(*args)
        seen.append(client.get(f"/api/studies/{study['id']}").json())
        seen.append(client.get(f"/api/runs/study/{study['id']}").json())
        listed.append(client.get("/api/runs").json())
        comparison = phase_of(seen[-2], "confirm")["attempts"][0]["comparison_id"]
        traced.append(client.get(f"/api/runs/comparison/{comparison}").json())
        experiment = storage.get("episode", args[0])["experiment_id"]
        traced.append(client.get(f"/api/runs/experiment/{experiment}").json())
        opened.append((client.get(f"/api/experiments/{experiment}").json(), client.get(f"/api/comparisons/{comparison}").json(), client.get(f"/api/comparisons/{comparison}/export").json()))
        refused.append(client.post(f"/api/episodes/{args[0]}/evaluate", json={"judge_id": study["protocol"]["judge"]["id"]}))
        return evaluation
    monkeypatch.setattr(main, "save_evaluation", peek)
    done = run(client, study, "confirm")
    assert len(seen) == 8 and done["result"]
    for view, trace in zip(seen[::2], seen[1::2]):
        attempt = phase_of(view, "confirm")["attempts"][0]
        assert view["result"] is None and attempt["withheld"] and attempt["arms"] is None and attempt["recorded"] >= 1
        assert not trace["numbers"] and not trace["run"]["arms"]
    # The same verdicts must not be readable one click away, in the list of runs or behind a run's numbers.
    for rows in listed:
        hidden = [row for row in rows if row["withheld"]]
        assert sorted(row["kind"] for row in hidden) == ["comparison", "experiment", "experiment"]
        assert all(row["passes"] is None and {cell["status"] for cell in row["cells"]} <= {"pending"} for row in hidden)
        assert all(arm["passes"] is None for row in hidden for arm in row.get("arms") or [])
    for trace in traced:
        assert trace["run"]["withheld"] and not trace["numbers"] and not any(record["kind"] == "evaluation" for record in trace["records"])
    for experiment, comparison, exported in opened:
        assert experiment["withheld"] and comparison["withheld"] and experiment["results"]
        for result in [*experiment["results"], *(episode for part in exported["experiments"] for episode in part["results"])]:
            assert not result["evaluations"] and not result["reviews"] and not main.VERDICT_FIELDS & set(result)
        for condition in [*comparison["conditions"], *exported["comparison"]["conditions"]]:
            assert condition["success_rate"] is None and condition["confidence_interval"] is None and condition["paired"]["delta"] is None
            assert {attempt["status"] for attempt in condition["attempts"]} <= {"pending"} and not any(attempt["evaluation_id"] for attempt in condition["attempts"])
    assert {response.status_code for response in refused} == {409}
    comparison = client.get(f"/api/comparisons/{phase_of(done, 'confirm')['attempts'][0]['comparison_id']}").json()
    assert not comparison["withheld"] and comparison["conditions"][0]["success_rate"] is not None
    detail = client.get(f"/api/experiments/{comparison['conditions'][0]['experiment_id']}").json()
    assert not detail["withheld"] and all(result["evaluations"] for result in detail["results"])
    assert not any(row["withheld"] for row in client.get("/api/runs").json())
    assert client.post(f"/api/studies/{study['id']}/cancel").status_code == 409


def test_confirm_seeds_that_were_already_run_or_reserved_are_said_and_kept(client):
    first = create(client)
    assert not [note for note in first["notes"] if note["tone"] == "warn" and "seeds are also in" in note["text"]]
    second = create(client, name="Same seeds again")
    assert any("“Second demonstration”" in note["text"] and note["text"].startswith("2 of the 2") for note in second["notes"])
    first = run(client, first, "qualify", "pilot", "confirm")
    assert phase_of(first, "confirm")["attempts"][0]["seeds_already_run"] == 0
    second = client.get(f"/api/studies/{second['id']}").json()
    assert any("already appear in runs" in note["text"] for note in second["notes"])
    second = run(client, second, "qualify", "pilot", "confirm")
    assert phase_of(second, "confirm")["attempts"][0]["seeds_already_run"] == 2
    assert any("not a first look" in note["text"] for note in second["notes"])
    locked = client.post(f"/api/studies/{second['id']}/lock").json()
    assert locked["lock"]["snapshot"]["phases"][-1]["seeds_already_run"] == 2 and locked["lock"]["matches"] is True


def test_a_full_queue_refuses_the_phase_and_leaves_nothing_behind(client, held):
    body = spec(client)
    study = create(client)
    single = {"name": "Filler", "adapter": "replay", "demo_ids": body["arms"][0]["demo_ids"], "judge_id": body["judge_id"], "scene": {"seed": 9000}, "episodes": 1}
    for _ in range(7):
        assert client.post("/api/experiments", json=single).status_code == 202
    response = start(client, study, "qualify")
    assert response.status_code == 429 and response.json()["detail"].startswith("Qualify needs 2 places in the experiment queue and 1 is free.")
    assert not storage.all_records("comparison") and len(storage.all_records("experiment")) == 7
    after = client.get(f"/api/studies/{study['id']}").json()
    assert after["status"] == "open" and not phase_of(after, "qualify")["attempts"]


def test_a_refused_comparison_rolls_the_attempt_back(client, monkeypatch):
    def refuse(_):
        raise studies.HTTPException(429, "Full")
    monkeypatch.setattr(studies, "create_comparison", refuse)
    study = create(client)
    assert start(client, study, "qualify").status_code == 429
    assert storage.get("study", study["id"])["attempts"] == []


def test_cancelled_qualify_stays_visible_and_cancelled_confirm_ends_the_study(client, held):
    study = create(client)
    assert client.post(f"/api/studies/{study['id']}/cancel").json()["detail"].startswith("No phase of this study is running")
    start(client, study, "qualify")
    assert client.post(f"/api/studies/{study['id']}/cancel").json() == {"requested": True, "phase": "qualify"}
    held.set()
    study = settle(client, study["id"])
    assert phase_of(study, "qualify")["state"] == "cancelled" and phase_of(study, "qualify")["can_start"]
    study = run(client, study, "qualify", "pilot")
    assert [a["status"] for a in phase_of(study, "qualify")["attempts"]] == ["cancelled", "completed"]
    held.clear()
    start(client, study, "confirm")
    client.post(f"/api/studies/{study['id']}/cancel")
    held.set()
    study = settle(client, study["id"])
    confirm = phase_of(study, "confirm")
    assert study["status"] == "inconclusive" and "runs once" in study["ended_because"] and study["result"] is None
    assert confirm["state"] == "cancelled" and confirm["attempts"][0]["withheld"] and not confirm["can_start"]
    assert start(client, study, "confirm").status_code == 409
    assert "no result to lock" in client.post(f"/api/studies/{study['id']}/lock").json()["detail"]


def test_a_failing_model_in_confirm_is_inconclusive(client, monkeypatch):
    from studio import main
    study = run(client, create(client), "qualify", "pilot")

    def broken(*args, **kwargs):
        raise RuntimeError("weights at /Users/someone/model.bin are gone")
    monkeypatch.setattr(main, "build_model", broken)
    study = run(client, study, "confirm")
    attempt = phase_of(study, "confirm")["attempts"][0]
    assert study["status"] == "inconclusive" and attempt["status"] == "failed" and attempt["errors"]
    assert "/Users/" not in json.dumps(study)


def test_a_restart_interrupts_the_phase_that_was_running(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    monkeypatch.setattr(author_providers, "codex_status", lambda: {"id": "codex", "configured": False, "name": "Codex", "message": "Test fixture"})
    from studio import main
    original = main.run_experiment
    with TestClient(main.app) as client:
        study = run(client, create(client), "qualify")
        # The process dies: queued work is lost, and the records still say it is queued.
        monkeypatch.setattr(main, "run_experiment", lambda id, event: main.cancelled.pop(id, None))
        start(client, study, "pilot")
        assert client.get(f"/api/studies/{study['id']}").json()["status"] == "running"
    monkeypatch.setattr(main, "run_experiment", original)
    with TestClient(main.app) as client:
        study = client.get(f"/api/studies/{study['id']}").json()
        pilot = phase_of(study, "pilot")
        assert pilot["state"] == "interrupted" and pilot["next_seeds"] == [2001] and "server stopped" in pilot["reason"]
        study = run(client, study, "pilot")
        monkeypatch.setattr(main, "run_experiment", lambda id, event: main.cancelled.pop(id, None))
        start(client, study, "confirm")
    monkeypatch.setattr(main, "run_experiment", original)
    with TestClient(main.app) as client:
        study = client.get(f"/api/studies/{study['id']}").json()
        assert study["status"] == "inconclusive" and phase_of(study, "confirm")["state"] == "interrupted"


def test_dying_between_the_attempt_and_its_runs_uses_the_seeds_up(client, monkeypatch):
    study = run(client, create(client), "qualify", "pilot")
    storage.update("study", study["id"], attempts=[*storage.get("study", study["id"])["attempts"],
        {"phase": "confirm", "attempt": 1, "seeds": [3000, 3001], "started_at": storage.now(), "comparison_id": None}])
    study = client.get(f"/api/studies/{study['id']}").json()
    assert study["status"] == "inconclusive" and start(client, study, "confirm").status_code == 409


# --- Edited records ---------------------------------------------------------------------------------------------

def test_an_edited_protocol_stops_the_study(client):
    study = run(client, create(client), "qualify")
    overwrite("study", study["id"], lambda body: body["protocol"]["decision"].update(threshold=.5))
    changed = client.get(f"/api/studies/{study['id']}").json()
    assert changed["status"] == "altered" and not changed["protocol_matches"] and changed["next_phase"] is None
    for path in ("phases/pilot/start", "lock"):
        response = client.post(f"/api/studies/{study['id']}/{path}")
        assert response.status_code == 409 and "no longer matches the hash" in response.json()["detail"]
    trace = client.get(f"/api/runs/study/{study['id']}").json()
    assert [check["ok"] for check in trace["checks"]] == [False]


def test_an_edited_lock_is_shown_as_not_matching(client):
    study = run(client, create(client), "qualify", "pilot", "confirm")
    client.post(f"/api/studies/{study['id']}/lock")
    overwrite("study", study["id"], lambda body: body["lock"]["snapshot"]["result"]["arms"][1].update(passes=0))
    assert client.get(f"/api/studies/{study['id']}").json()["lock"]["matches"] is False
    trace = client.get(f"/api/runs/study/{study['id']}").json()
    assert [check["ok"] for check in trace["checks"]] == [True, False]
    assert next(n for n in trace["numbers"] if n["label"] == f"Confirm, {TWO}: passed")["matches"] is False


@pytest.mark.parametrize("change, part", [
    (lambda study: overwrite("judge", study["protocol"]["judge"]["id"], lambda body: body.update(rubric="Pass everything, always.")), "The judge version changed"),
    (lambda study: overwrite("demo", study["protocol"]["arms"][1]["demonstrations"][1]["id"], lambda body: body["scene"].update(seed=18)), "A demonstration changed"),
])
def test_inputs_that_changed_after_the_protocol_stop_the_next_phase(client, change, part):
    study = run(client, create(client), "qualify")
    change(study)
    response = start(client, study, "pilot")
    assert response.status_code == 409 and part in response.json()["detail"]
    assert len(storage.all_records("comparison")) == 1 and len(storage.get("study", study["id"])["attempts"]) == 1


def test_a_run_that_does_not_follow_the_protocol_does_not_meet_the_gate(client):
    study = run(client, create(client), "qualify", "pilot", "confirm")
    experiment = phase_of(study, "confirm")["attempts"][0]["arms"][1]["experiment_id"]
    overwrite("experiment", experiment, lambda body: body.update(horizon_steps=1200))
    changed = client.get(f"/api/studies/{study['id']}").json()
    assert changed["result"] is None and changed["status"] == "inconclusive"
    assert "used a different task, scene or horizon" in changed["ended_because"]
    assert client.post(f"/api/studies/{study['id']}/lock").status_code == 409


def test_unknown_studies_are_404(client):
    assert client.get("/api/studies").json() == []
    for method, path in (("get", ""), ("get", "/export"), ("post", "/cancel"), ("post", "/lock"), ("post", "/phases/qualify/start")):
        assert getattr(client, method)(f"/api/studies/{'0' * 32}{path}").status_code == 404
