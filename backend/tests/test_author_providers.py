import subprocess

import pytest

from studio import author_providers as providers


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(providers, "_cached_probe", None)
    monkeypatch.delenv("STUDIO_AUTHOR_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("STUDIO_AUTHOR_API_KEY", raising=False)
    monkeypatch.delenv("STUDIO_CODEX_PATH", raising=False)
    monkeypatch.setattr(providers, "codex_binary", lambda: "/test/codex")
    monkeypatch.setattr(providers, "claude_status", lambda: {
        "id": "claude",
        "name": "Claude Code (Opus 5.5 · high)",
        "model": "claude-opus-5-5",
        "effort": "high",
        "configured": False,
        "message": "Sign in to Claude Code.",
    })


def test_saved_chatgpt_login_is_default_without_reading_tokens(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-api-key")
    monkeypatch.setenv("CODEX_API_KEY", "private-other-key")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert command == ["/test/codex", "login", "status"]
        assert "OPENAI_API_KEY" not in kwargs["env"]
        assert "CODEX_API_KEY" not in kwargs["env"]
        return subprocess.CompletedProcess(command, 0, "", "Logged in using ChatGPT")
    monkeypatch.setattr(providers.subprocess, "run", run)
    status = providers.connection_status()
    assert status["provider"] == "codex"
    assert status["configured"] is True
    assert [item["configured"] for item in status["providers"]] == [True, True, False]
    assert "private-api-key" not in str(status)
    assert len(calls) == 1  # Cache protects repeated status rendering.


@pytest.mark.parametrize("returncode,text", [(1, "Not logged in. Sign in with ChatGPT"), (0, "Logged in using an API key: private-key")])
def test_missing_chatgpt_login_does_not_claim_subscription_access(monkeypatch, returncode, text):
    monkeypatch.setattr(providers.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args[0], returncode, text, ""))
    status = providers.codex_status()
    assert status["configured"] is False
    assert "private-key" not in str(status)
    assert providers.default_provider() == "openai"


def test_forced_provider_and_missing_cli_are_explicit(monkeypatch):
    monkeypatch.setattr(providers, "codex_binary", lambda: None)
    monkeypatch.setenv("STUDIO_AUTHOR_PROVIDER", "codex")
    monkeypatch.setenv("OPENAI_API_KEY", "available-api-key")
    status = providers.connection_status()
    assert status["provider"] == "codex" and not status["configured"]
    assert status["providers"][1]["configured"]
    assert "Install the Codex CLI" in status["providers"][0]["message"]
    monkeypatch.setenv("STUDIO_AUTHOR_PROVIDER", "unsupported")
    with pytest.raises(ValueError, match="must be auto"):
        providers.default_provider()


def test_login_probe_timeout_returns_safe_disconnected_status(monkeypatch):
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired("codex login status private-string", 8)
    monkeypatch.setattr(providers.subprocess, "run", run)
    status = providers.codex_status()
    assert not status["configured"]
    assert "could not be checked" in status["message"]
    assert "private-string" not in str(status)


# ---------------------------------------------------------------------------
# Codex failure classification
# ---------------------------------------------------------------------------

from studio import authoring, authoring_api, codex_author  # noqa: E402
from studio.authoring import AuthorError  # noqa: E402

# Codex prints this on every run, successful or not.
HARMLESS_WARNING = "warning: unrecognized configuration setting `tools.view_image` is ignored\n"
CLI_MESSAGE = "This Codex CLI does not support the studio's isolated authoring options. Update Codex and retry."


@pytest.mark.parametrize("failure, expected", [
    ("stream disconnected before completion: error sending request for url", "lost its connection"),
    ("ERROR: Connection reset by peer (os error 54)", "lost its connection"),
    ("error: operation timed out", "lost its connection"),
    ('{"type":"error","message":"You have hit your usage limit"}', "usage limit"),
    ('{"type":"turn.failed","error":{"message":"model_not_found"}}', "unavailable for this Codex login"),
    ("401 Unauthorized", "fresh ChatGPT sign-in"),
    ("something nobody has seen before", "could not complete the Astra request"),
])
def test_codex_failure_is_not_blamed_on_the_cli_because_of_the_ignored_setting_warning(failure, expected):
    message = codex_author._safe_failure(HARMLESS_WARNING + failure)
    assert expected in message
    assert message != CLI_MESSAGE
    # The warning alone, with no other clue, is the generic failure and not an outdated CLI.
    assert codex_author._safe_failure(HARMLESS_WARNING) != CLI_MESSAGE


@pytest.mark.parametrize("failure", [
    "error: unexpected argument '--ignore-rules' found",
    "error: unrecognized subcommand 'exec'",
    "error: unrecognized option '--output-schema'",
    "Error: unknown feature key: skill_search",
    "error: invalid config override: tools.view_image",
])
def test_codex_cli_that_rejects_an_option_is_still_reported_as_outdated(failure):
    assert codex_author._safe_failure(HARMLESS_WARNING + failure) == CLI_MESSAGE
    assert codex_author._safe_failure(failure) == CLI_MESSAGE


def test_codex_failure_message_never_repeats_the_raw_output():
    secret = "sk-private-token /Users/someone/.codex/auth.json"
    for text in (secret, HARMLESS_WARNING + secret + " connection reset", secret + " unexpected argument"):
        assert "sk-private" not in codex_author._safe_failure(text) and "/Users/" not in codex_author._safe_failure(text)


# ---------------------------------------------------------------------------
# Queue label and build budget
# ---------------------------------------------------------------------------

def test_queue_label_names_the_effort_the_job_runs_at():
    from studio import claude_provider
    code = {"builder": "code", "embodiment": "franka-freeform-v1"}
    code_world = {"builder": "mujoco", "embodiment": "code-world-v1"}
    tabletop = {"builder": "mujoco", "embodiment": "franka-panda-v1"}
    assert claude_provider.SCENE_AUTHOR_EFFORT == "medium" and claude_provider.CLAUDE_EFFORT == "high"
    assert authoring_api.author_label(code, "claude") == "Claude Opus 5.5 (medium effort)"
    assert authoring_api.author_label(code_world, "claude") == "Claude Opus 5.5 (medium effort)"
    assert authoring_api.author_label(tabletop, "claude") == "Claude Opus 5.5 (high effort)"
    assert authoring_api.author_label(code, "codex") == "GPT-6 Astra" and authoring_api.author_label(tabletop, "openai") == "GPT-6 Astra"


def test_code_scenes_get_five_builds_and_other_scenes_keep_three():
    from studio.code_world import CODE_WORLD_INSTRUCTIONS, CodeWorldProgram
    from studio.general_world import GENERAL_WORLD_RULES, GeneralWorldProgram

    assert authoring.build_budget(CodeWorldProgram) == (5, 8)
    assert authoring.build_budget(authoring.SceneProgram) == authoring.build_budget(None) == (3, 5)
    assert authoring.build_budget(GeneralWorldProgram) == (3, 5)
    assert "You may propose at most five builds." in codex_author.author_instructions(CodeWorldProgram, CODE_WORLD_INSTRUCTIONS)
    assert "You may propose at most three builds." in codex_author.author_instructions(GeneralWorldProgram, GENERAL_WORLD_RULES)
    assert "You may propose at most three builds." in codex_author.author_instructions()
    api = authoring._with_budget(authoring.AUTHOR_INSTRUCTIONS, *authoring.build_budget(CodeWorldProgram))
    assert "at most five simulation builds and eight model turns" in api and "three simulation builds" not in api
    assert authoring._with_budget(authoring.AUTHOR_INSTRUCTIONS, 3, 5) == authoring.AUTHOR_INSTRUCTIONS
    assert authoring.build_limit_message(5) == "The scene still needs work after five simulation attempts. Revise the brief and retry."
    assert codex_author.CODE_JOB_TIMEOUT_SECONDS > codex_author.JOB_TIMEOUT_SECONDS


class _ScriptedCodex:
    """A Codex session that proposes the same code scene on every turn."""

    def __init__(self):
        self.briefs = []

    def __call__(self, folder, instructions):
        self.instructions = instructions
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def run(self, prompt, photos, event):
        import json
        self.briefs.append(json.loads(prompt))
        program = {"name": "Scene", "description": "A scene.", "code": "def build_xml():\n    return '<mujoco/>'\n"}
        return json.dumps({"action": "build", "program_json": json.dumps(program), "summary": "Try again."}), {}


def test_codex_code_scene_loop_allows_exactly_five_builds(monkeypatch):
    import threading
    from studio.code_world import CODE_WORLD_INSTRUCTIONS, CodeWorldProgram

    def no_camera(artifact, indexes):
        raise RuntimeError("no renderer in this test")

    monkeypatch.setattr(codex_author, "rendered_frames", no_camera)
    compiled = []

    def failing_checks(program, task=None, embodiment=None):
        compiled.append(program.name)
        frames = [{"t": 0.0, "cube": [0.0, 0.0, 0.0]}, {"t": 1.0, "cube": [0.0, 0.0, 0.0]}]
        verification = {"status": "fail", "outcomes": [{"id": "physics_no_penetration", "status": "fail", "explanation": "still inside the wall"}]}
        return {"assumptions": []}, {"frames": frames}, verification

    session = _ScriptedCodex()
    draft = {"name": "Scene", "prompt": "Build it", "image_ids": [], "embodiment": "code-world-v1"}
    with pytest.raises(AuthorError, match="five simulation attempts"):
        codex_author.author_scene_codex(draft, None, lambda _message: None, threading.Event(), session_factory=session,
                                        program_model=CodeWorldProgram, compiler=failing_checks, extra_instructions=CODE_WORLD_INSTRUCTIONS)
    assert len(compiled) == 5
    assert [brief["builds_remaining"] for brief in session.briefs] == [5, 4, 3, 2, 1, 0]
    assert "No builds remain" in session.briefs[-1]["instruction"]
    # The failed gate check went back to the author with its explanation.
    assert session.briefs[1]["history"][0]["simulation"]["checks"][0]["explanation"] == "still inside the wall"
    assert "PHYSICS GATE" in session.instructions and "at most five builds" in session.instructions
