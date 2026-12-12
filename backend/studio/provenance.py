"""What produced a result: the code revision that ran it, and the files and bytes it rests on.

Every path returned here is relative to the data folder. Host paths are never returned, and free text that came
from an exception is passed through `without_host_paths` before it is served.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import threading
from typing import Any

BACKEND = Path(__file__).resolve().parents[1]
# Records that describe work being run. `storage.save` stamps these with `runtime_stamp()`.
STAMPED_KINDS = frozenset({"experiment", "comparison", "teacher_student_run", "scene", "study"})
_HOST_PATH = re.compile(r"(?<![\w:/.])(?:/(?:Users|home|private|var|tmp|opt|root|Volumes|Applications|usr|etc|mnt|srv)/|[A-Za-z]:\\)[^\s'\",;)\]]*")


def _git(*arguments: str) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(BACKEND), *arguments], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=1)
def _stamp() -> dict[str, Any]:
    revision = (_git("rev-parse", "HEAD") or "").strip() or None
    status = _git("status", "--porcelain", "--", "studio", "pyproject.toml", "uv.lock") if revision else None
    return {
        "revision": revision,
        # Uncommitted backend changes mean the revision alone does not reproduce the run.
        "dirty": bool(status.strip()) if status is not None else None,
        "mujoco": _version("mujoco"),
        "numpy": _version("numpy"),
        "python": platform.python_version(),
    }


def runtime_stamp() -> dict[str, Any]:
    """The revision and library versions of this server process. Read once, because the code is loaded once."""
    return dict(_stamp())


def without_host_paths(text: Any) -> Any:
    return _HOST_PATH.sub("<path>", text) if isinstance(text, str) else text


_hashes: dict[str, tuple[tuple[int, int], str]] = {}
_hash_lock = threading.Lock()


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes, remembered until its size or modification time changes."""
    stat = path.stat()
    key = (stat.st_size, stat.st_mtime_ns)
    with _hash_lock:
        known = _hashes.get(str(path))
    if known and known[0] == key:
        return known[1]
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    digest = hasher.hexdigest()
    with _hash_lock:
        _hashes[str(path)] = (key, digest)
    return digest


def file_entry(root: Path, relative: str, role: str, record: dict[str, str] | None = None) -> dict[str, Any]:
    """One evidence file, by its path inside the data folder."""
    path = root / relative
    entry: dict[str, Any] = {"path": relative, "role": role, "record": record, "exists": path.is_file(), "bytes": None, "sha256": None}
    if entry["exists"]:
        entry.update(bytes=path.stat().st_size, sha256=file_sha256(path))
    return entry


def machine() -> dict[str, Any]:
    """Facts about the machine that limit how much can run on it. No host or user name."""
    from studio import storage as db

    def sysconf(name: str) -> int | None:
        try:
            return int(os.sysconf(name))
        except (ValueError, OSError, AttributeError):
            return None

    pages, size = sysconf("SC_PHYS_PAGES"), sysconf("SC_PAGE_SIZE")
    try:
        load = [round(value, 2) for value in os.getloadavg()]
    except (OSError, AttributeError):
        load = None
    try:
        disk = shutil.disk_usage(db.ROOT if db.ROOT.exists() else db.ROOT.parent)
        storage = {"free_bytes": disk.free, "total_bytes": disk.total}
    except OSError:
        storage = None
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "load_average": load,
        "memory_bytes": pages * size if pages and size else None,
        "data_disk": storage,
    }
