"""Subscription-backed Claude Code session runner for Agent-as-Teacher workflows.

Claude Code owns sign-in and token refresh. The studio never opens credential
files or logs tokens. Model replies are strictly schema-validated JSON plans;
no shell or file tools are enabled inside the teacher session.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

CLAUDE_MODEL = "claude-opus-5-5"
CLAUDE_EFFORT = "high"
SCENE_AUTHOR_EFFORT = "medium"
TURN_TIMEOUT_SECONDS = 300
# A code-scene turn returns a whole MuJoCo program, and a follow-up also has to read the previous one. In one
# measured batch 4 of 36 follow-up builds ran into the 300 s limit with a three-sentence request, so these turns get longer.
CODE_AUTHOR_TURN_TIMEOUT_SECONDS = 600


def turn_timeout_message(seconds: float) -> str:
    """What to tell the user when a turn ran out of time. The length of their prompt is not known to be the cause."""
    minutes = seconds / 60.0
    limit = f"{minutes:.0f} minutes" if minutes >= 1 and abs(minutes - round(minutes)) < 1e-9 else f"{seconds:g} seconds"
    return (f"Claude Opus 5.5 did not finish this turn within {limit}, so the turn was stopped and nothing from it was kept. "
            "Your request is unchanged: retry it.")
MAX_OUTPUT_BYTES = 2 * 1024 * 1024

_cache_lock = threading.Lock()
_cached_status: tuple[float, str, dict[str, Any]] | None = None


def claude_binary() -> str | None:
    configured = os.environ.get("STUDIO_CLAUDE_PATH", "").strip()
    return shutil.which(configured or "claude")


def claude_environment() -> dict[str, str]:
    """Allow normal CLI execution & saved login without inheriting API keys."""
    allowed = {
        "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "TEMP", "TMP",
        "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT", "WINDIR", "APPDATA",
        "LOCALAPPDATA", "USERPROFILE", "SSL_CERT_FILE", "SSL_CERT_DIR",
        "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
        "https_proxy", "http_proxy", "all_proxy", "no_proxy",
    }
    return {k: v for k, v in os.environ.items() if k in allowed}


def refresh_claude_status() -> None:
    global _cached_status
    with _cache_lock:
        _cached_status = None


def claude_status() -> dict[str, Any]:
    global _cached_status
    binary = claude_binary()
    if not binary:
        return {
            "id": "claude",
            "name": "Claude Code (Opus 5.5 · high)",
            "model": CLAUDE_MODEL,
            "effort": CLAUDE_EFFORT,
            "configured": False,
            "message": "Install Claude Code CLI and sign in with `claude` on the backend machine.",
        }
    with _cache_lock:
        if _cached_status and _cached_status[0] > time.monotonic() and _cached_status[1] == binary:
            return dict(_cached_status[2])
        logged_in = False
        auth_method = None
        try:
            proc = subprocess.run(
                [binary, "auth", "status"],
                env=claude_environment(),
                capture_output=True,
                text=True,
                timeout=10,
            )
            raw = (proc.stdout or "").strip()
            # Extract JSON object even if trailing characters appear.
            start, end = raw.find("{"), raw.rfind("}")
            if start >= 0 and end > start:
                parsed = json.loads(raw[start : end + 1])
                logged_in = bool(parsed.get("loggedIn"))
                auth_method = parsed.get("authMethod")
        except (OSError, subprocess.TimeoutExpired, ValueError):
            logged_in = False

        status = {
            "id": "claude",
            "name": "Claude Code (Opus 5.5 · high)",
            "model": CLAUDE_MODEL,
            "effort": CLAUDE_EFFORT,
            "configured": logged_in,
            "auth_method": auth_method,
            "message": (
                f"Connected via saved Claude Code login ({auth_method or 'subscription'}) using {CLAUDE_MODEL} at {CLAUDE_EFFORT} effort."
                if logged_in
                else "Sign in to Claude Code on the backend machine (`claude auth login`), then refresh."
            ),
        }
        _cached_status = (time.monotonic() + 15.0, binary, status)
        return dict(status)


class ClaudeTeacherError(RuntimeError):
    """Safe user-facing Claude Code error without raw credentials or host paths."""


class ClaudeCancelled(ClaudeTeacherError):
    """The caller's cancel event was set before or during a Claude Code turn.

    A subclass of `ClaudeTeacherError`, so existing handlers keep working;
    callers that distinguish a cancel from a failure catch this first.
    """


class ClaudeCodeSession:
    """Stateless, tool-disabled `claude -p` structured-JSON runner on Opus 5.5 high."""

    def __init__(
        self,
        folder: Path,
        system_prompt: str,
        json_schema: dict[str, Any],
        *,
        model: str = CLAUDE_MODEL,
        effort: str = CLAUDE_EFFORT,
    ):
        self.folder = Path(folder)
        self.system_prompt = system_prompt
        self.json_schema = json_schema
        self.model = model
        self.effort = effort
        self.process: subprocess.Popen | None = None
        self.round = 0
        # Seconds one turn may take; None means the module's TURN_TIMEOUT_SECONDS.
        self.turn_timeout_seconds: float | None = None

    def __enter__(self) -> "ClaudeCodeSession":
        self.binary = claude_binary()
        if not self.binary or not claude_status()["configured"]:
            raise ClaudeTeacherError(
                "Claude Code is not signed in on the backend machine. Run `claude` to authenticate first."
            )
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop()

    def _stop(self) -> None:
        proc, self.process = self.process, None
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
            proc.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                pass
            proc.wait(timeout=2)

    def command(self, *, use_schema: bool = True) -> list[str]:
        args = [
            self.binary,
            "-p",
            "--model", self.model,
            "--effort", self.effort,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--output-format", "json",
            "--system-prompt", self.system_prompt,
        ]
        if use_schema and self.json_schema:
            args.extend(["--json-schema", json.dumps(self.json_schema, separators=(",", ":"))])
        return args

    def _exec_cli(
        self,
        prompt: str,
        *,
        use_schema: bool = True,
        event: threading.Event | None = None,
        progress=None,
    ) -> dict[str, Any]:
        if event and event.is_set():
            raise ClaudeCancelled("Claude Opus 5.5 run was cancelled.")
        self.round += 1
        out_path = self.folder / f"claude-out-{self.round}.json"
        err_path = self.folder / f"claude-err-{self.round}.txt"
        in_path = self.folder / f"claude-in-{self.round}.txt"
        in_path.write_text(prompt, encoding="utf-8")
        started = time.monotonic()
        # A caller may give its session a longer limit (`turn_timeout_seconds`); the module value is the default.
        timeout = float(getattr(self, "turn_timeout_seconds", None) or TURN_TIMEOUT_SECONDS)
        deadline = started + timeout
        next_beat = started + 15.0
        try:
            with in_path.open("rb") as src, out_path.open("wb") as out, err_path.open("wb") as err:
                self.process = subprocess.Popen(
                    self.command(use_schema=use_schema),
                    stdin=src,
                    stdout=out,
                    stderr=err,
                    cwd=self.folder,
                    env=claude_environment(),
                    start_new_session=os.name == "posix",
                )
                while self.process.poll() is None:
                    if event and event.is_set():
                        raise ClaudeCancelled("Claude Opus 5.5 run was cancelled.")
                    now = time.monotonic()
                    if now >= deadline:
                        raise ClaudeTeacherError(turn_timeout_message(timeout))
                    if progress and now >= next_beat:
                        progress(f"Claude Opus 5.5 ({self.effort} effort) is writing simulation code… ({int(now - started)}s)")
                        next_beat = now + 15.0
                    if out_path.stat().st_size + err_path.stat().st_size > MAX_OUTPUT_BYTES:
                        raise ClaudeTeacherError("Claude Opus 5.5 output exceeded the safe size limit.")
                    if event:
                        event.wait(0.15)
                    else:
                        time.sleep(0.15)
                rc = self.process.returncode
            raw_out = out_path.read_text(encoding="utf-8", errors="replace").strip()
            raw_err = err_path.read_text(encoding="utf-8", errors="replace").strip()
            if rc != 0:
                lowered = (raw_out + " " + raw_err).lower()
                if any(w in lowered for w in ("rate_limit", "usage", "quota", "overloaded")):
                    raise ClaudeTeacherError("Claude Code reached a rate or usage limit. Retry shortly.")
                if any(w in lowered for w in ("unauthorized", "authentication", "login", "401")):
                    raise ClaudeTeacherError("Claude Code authentication expired. Sign in again on the backend machine.")
                raise ClaudeTeacherError("Claude Code could not complete the Opus 5.5 turn.")
            envelope = json.loads(raw_out)
            if envelope.get("is_error"):
                raise ClaudeTeacherError("Claude Code returned an error for the Opus 5.5 turn.")
            return envelope
        except (OSError, ValueError) as exc:
            if isinstance(exc, ClaudeTeacherError):
                raise
            raise ClaudeTeacherError("Could not parse response from Claude Code.") from None
        finally:
            self._stop()

    def run(self, prompt: str, event: threading.Event | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        envelope = self._exec_cli(prompt, use_schema=True, event=event)
        structured = envelope.get("structured_output")
        if not isinstance(structured, dict):
            result_text = envelope.get("result", "")
            if isinstance(result_text, str) and result_text.strip().startswith("{"):
                structured = json.loads(result_text)
            else:
                raise ClaudeTeacherError("Claude Code returned no structured JSON teacher plan.")
        usage = {
            "model": self.model,
            "effort": self.effort,
            "duration_ms": envelope.get("duration_ms"),
            "usage": envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {},
        }
        return structured, usage

    def run_text(self, prompt: str, event: threading.Event | None = None, progress=None) -> tuple[str, dict[str, Any]]:
        """Fast plain-text/Markdown turn without --json-schema tool overhead."""
        envelope = self._exec_cli(prompt, use_schema=False, event=event, progress=progress)
        text = envelope.get("result", "")
        if not isinstance(text, str) or not text.strip():
            raise ClaudeTeacherError("Claude Opus 5.5 returned an empty response.")
        usage = {
            "model": self.model,
            "effort": self.effort,
            "duration_ms": envelope.get("duration_ms"),
            "usage": envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {},
        }
        return text, usage


def _extract_python_code(text: str) -> tuple[str, str]:
    """Extract the largest fenced Python code block and surrounding summary prose."""
    import re
    matches = list(re.finditer(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE))
    if matches:
        best = max(matches, key=lambda m: len(m.group(1)))
        code = best.group(1).strip()
        prose = (text[:best.start()] + "\n" + text[best.end():]).strip()
        return code, prose
    if "def build_xml" in text:
        return text.strip(), ""
    return "", text.strip()


def _author_code_world_claude(
    draft: dict,
    parent_program: dict | None,
    progress,
    event: threading.Event,
    *,
    session_factory,
    program_model,
    compiler,
    extra_instructions: str,
):
    """Fast direct-Python code authoring for Claude Opus 5.5 (no JSON-in-JSON escaping)."""
    import tempfile
    from studio.authoring import AuthorError, build_budget, check_cancel

    # Code scenes get the larger build budget: repairing a physics-gate failure takes builds.
    max_builds = build_budget(program_model)[0]

    total_usage = {"input_tokens": 0, "output_tokens": 0}
    has_images = bool(draft.get("image_ids"))
    progress(f"Authoring MuJoCo Python/MJCF code with Claude Opus 5.5 ({SCENE_AUTHOR_EFFORT} effort).")
    system_prompt = (
        extra_instructions.split("You MUST return JSON")[0].strip()
        + "\n\n"
        + extra_instructions.split("How your `code` runs in the sandbox:")[-1].strip()
        + "\n\nOUTPUT FORMAT (IMPORTANT):\n"
        "Respond with a brief 1–2 sentence summary followed by ONE single fenced ```python ... ``` code block.\n"
        "Do NOT wrap the code in JSON. Keep the script clean, concise (~70–160 lines), and make sure it animates smoothly."
    )
    latest = None
    history: list[str] = []
    with tempfile.TemporaryDirectory(prefix="studio-claude-code-") as directory:
        folder = Path(directory)
        try:
            with session_factory(
                folder,
                system_prompt,
                {},
                model=CLAUDE_MODEL,
                effort=SCENE_AUTHOR_EFFORT,
            ) as session:
                session.turn_timeout_seconds = CODE_AUTHOR_TURN_TIMEOUT_SECONDS
                for build_num in range(1, max_builds + 1):
                    check_cancel(event)
                    parts = [
                        f"Scene name: {draft['name']}",
                        f"Robot hint: {draft.get('embodiment') or 'code-world-v1'}",
                        f"User request:\n{draft['prompt']}",
                    ]
                    if parent_program and isinstance(parent_program, dict) and parent_program.get("code"):
                        parts.append(f"Previous working code to modify:\n```python\n{parent_program['code']}\n```")
                    if has_images:
                        parts.append("Note: reference photos were attached; Claude CLI headless text mode uses your written brief.")
                    if history:
                        parts.append("Previous build feedback (fix the issue and output the complete corrected ```python script):\n" + "\n\n".join(history))
                    raw_text, usage_envelope = session.run_text("\n\n".join(parts), event=event, progress=progress)
                    check_cancel(event)
                    usage = usage_envelope.get("usage") if isinstance(usage_envelope, dict) else {}
                    if isinstance(usage, dict):
                        for key in total_usage:
                            val = usage.get(key, 0)
                            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                                total_usage[key] += val
                    code, prose = _extract_python_code(raw_text)
                    if not code:
                        history.append(f"Attempt {build_num} contained no ```python code block with def build_xml().")
                        progress(f"Attempt {build_num} had no Python block; asking Opus 5.5 to output code.")
                        continue
                    progress(f"Running Opus 5.5 MuJoCo script (attempt {build_num}/{max_builds}).")
                    try:
                        program = program_model(
                            name=draft["name"][:100],
                            description=(prose[:1500] or draft["prompt"][:1500]),
                            assumptions=[
                                f"Authored directly as Python + MuJoCo MJCF by Claude Opus 5.5 ({SCENE_AUTHOR_EFFORT} effort).",
                                "Executed in Studio's isolated local MuJoCo subprocess sandbox.",
                            ],
                            embodiment=draft.get("embodiment") or "code-world-v1",
                            code=code,
                        )
                        spec, artifact, verification = compiler(program, task=draft.get("task"), embodiment=draft.get("embodiment"))
                    except ValueError as exc:
                        err_msg = str(exc)[:1800]
                        history.append(f"Attempt {build_num} failed:\n{err_msg}")
                        progress(f"Attempt {build_num} failed ({err_msg.splitlines()[0][:120]}); sending traceback to Opus 5.5.")
                        continue

                    latest = {
                        "spec": spec,
                        "artifact": artifact,
                        "verification": verification,
                        "camera_available": False,
                        "builds": build_num,
                        "usage": total_usage,
                    }
                    if verification.get("status") == "pass" or build_num >= max_builds:
                        summary = prose[:1800] if prose else verification.get("summary", "Simulated in MuJoCo.")
                        if verification.get("status") != "pass":
                            summary += f"\n\nChecks status: {verification.get('status')}."
                        latest["summary"] = summary.strip()[:4000]
                        progress(f"Attempt {build_num} simulated cleanly ({verification.get('status')}).")
                        return latest
                    failed = [o for o in verification.get("outcomes", []) if o.get("status") != "pass"]
                    history.append(
                        f"Attempt {build_num} ran in MuJoCo but failed checks:\n"
                        + json.dumps(failed, ensure_ascii=False)
                        + f"\nTelemetry: {json.dumps(verification.get('telemetry', {}))}"
                    )
                    progress(f"Attempt {build_num} failed checks ({', '.join(o['id'] for o in failed)}); asking Opus 5.5 to repair.")
        except ClaudeTeacherError as exc:
            raise AuthorError(str(exc)) from None
    if latest is not None:
        latest["summary"] = latest.get("summary") or "Simulated last valid MuJoCo candidate."
        return latest
    raise AuthorError("Claude Opus 5.5 could not produce a runnable MuJoCo script after three attempts. Revise the prompt and retry.")


def author_scene_claude(
    draft: dict,
    parent_program: dict | None,
    progress,
    event: threading.Event,
    *,
    session_factory=None,
    program_model=None,
    compiler=None,
    extra_instructions: str = "",
):
    """Generate a scene with Claude Opus 5.5 (high effort) through Claude Code."""
    import tempfile
    from pydantic import ValidationError
    from studio.authoring import MAX_BUILDS, MAX_ROUNDS, AuthorError, SceneProgram, check_cancel
    from studio.codex_author import SceneReply, _compile_candidate, author_instructions

    check_cancel(event)
    program_model = program_model or SceneProgram
    session_factory = session_factory or ClaudeCodeSession
    if getattr(program_model, "__name__", "") == "CodeWorldProgram" and compiler is not None:
        return _author_code_world_claude(
            draft,
            parent_program,
            progress,
            event,
            session_factory=session_factory,
            program_model=program_model,
            compiler=compiler,
            extra_instructions=extra_instructions,
        )
    latest = None
    report = None
    history = []
    builds = 0
    total_usage = {"input_tokens": 0, "output_tokens": 0}
    has_images = bool(draft.get("image_ids"))
    progress(f"Reading the scene brief with Claude Opus 5.5 ({CLAUDE_EFFORT} effort).")
    instructions = author_instructions(program_model, extra_instructions)
    with tempfile.TemporaryDirectory(prefix="studio-claude-author-") as directory:
        folder = Path(directory)
        try:
            with session_factory(
                folder,
                instructions,
                SceneReply.model_json_schema(),
                model=CLAUDE_MODEL,
                effort=CLAUDE_EFFORT,
            ) as session:
                for _turn in range(MAX_ROUNDS):
                    check_cancel(event)
                    brief = {
                        "request": draft["prompt"],
                        "name": draft["name"],
                        "previous_scene": parent_program,
                        "history": history,
                        "human_task": draft.get("task"),
                        "robot_embodiment": draft.get("embodiment"),
                        "known_measurements": draft.get("measurements", []),
                        "available_assets": draft.get("assets", []),
                        "builds_remaining": MAX_BUILDS - builds,
                        "instruction": (
                            "Propose a build."
                            if not history
                            else "Inspect the simulation feedback. Repair the scene or finish with an honest summary."
                            if builds < MAX_BUILDS
                            else "No builds remain. Finish with an honest summary of the retained candidate."
                        ),
                    }
                    if has_images:
                        brief["photo_note"] = (
                            f"{len(draft['image_ids'])} reference photo(s) were attached; "
                            "Claude CLI headless JSON mode receives text and known measurements only."
                        )
                    structured, usage_envelope = session.run(json.dumps(brief, ensure_ascii=False), event=event)
                    check_cancel(event)
                    usage = usage_envelope.get("usage") if isinstance(usage_envelope, dict) else {}
                    if isinstance(usage, dict):
                        for name in total_usage:
                            count = usage.get(name, 0)
                            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                                total_usage[name] += count
                    try:
                        reply = SceneReply.model_validate(structured)
                    except ValidationError:
                        raise AuthorError(
                            "Claude Opus 5.5 returned an invalid scene response. Your draft is saved; retry generation."
                        ) from None
                    if reply.action == "finish":
                        if latest is None:
                            raise AuthorError("Claude Opus 5.5 did not build a scene. Revise the request and try again.")
                        notes = []
                        if report and not report["compiled"]:
                            notes.append(
                                f"The last proposed revision could not run. The preview preserves runnable candidate {latest['builds']}."
                            )
                        if has_images:
                            notes.append("Claude CLI text mode used your written brief and measurements without image pixels.")
                        latest.update(
                            summary="\n".join([*notes, reply.summary]).strip()[:4000]
                            or "Scene compiled and recorded with Claude Opus 5.5.",
                            usage=total_usage,
                        )
                        return latest
                    if builds >= MAX_BUILDS:
                        raise AuthorError("The scene still needs work after three simulation attempts. Revise the brief and retry.")
                    builds += 1
                    latest, report, _photos = _compile_candidate(
                        reply.program_json,
                        builds,
                        latest,
                        progress,
                        event,
                        folder,
                        draft.get("task"),
                        draft.get("embodiment"),
                        program_model,
                        compiler,
                    )
                    history.append({"proposal": reply.model_dump(), "simulation": report})
        except ClaudeTeacherError as exc:
            raise AuthorError(str(exc)) from None
    raise AuthorError("Claude Opus 5.5 reached the authoring turn limit. Revise the request and retry.")
