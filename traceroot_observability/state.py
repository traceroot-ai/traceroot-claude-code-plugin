import errno
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path

try:
    import fcntl  # POSIX
except ImportError:  # Windows has no fcntl; lock with msvcrt instead
    fcntl = None
    import msvcrt

STATE_ROOT = Path.home() / ".claude" / "state" / "traceroot"


@dataclass
class SessionState:
    emitted_ask_keys: list = field(default_factory=list)
    git_repo: str | None = None
    git_ref: str | None = None
    snapshots: dict = field(default_factory=dict)  # parent tool_use_id -> snapshot path


def _dir(session_id: str) -> Path:
    d = STATE_ROOT / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# errno values msvcrt.locking sets when another handle holds the byte.
_WIN_LOCK_BUSY = {errno.EACCES, errno.EDEADLK}


def _lock_file(fh) -> None:
    """Block until fh holds an exclusive lock."""
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        return
    # Lock byte 0. LK_LOCK gives up after 10 tries, so poll LK_NBLCK instead,
    # retrying only while the lock is busy; any other error propagates.
    while True:
        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as e:
            if e.errno not in _WIN_LOCK_BUSY:
                raise
        time.sleep(0.05)


def _unlock_file(fh) -> None:
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    else:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def session_lock(session_id: str):
    lock = _dir(session_id) / ".lock"
    fh = open(lock, "a+")
    try:
        _lock_file(fh)
        try:
            yield
        finally:
            _unlock_file(fh)
    finally:
        fh.close()


def load_state(session_id: str) -> SessionState:
    f = _dir(session_id) / "state.json"
    if not f.exists():
        return SessionState()
    try:
        data = json.loads(f.read_text())
        # Legacy migration: emitted_turns -> emitted_asks (old name)
        if "emitted_turns" in data and "emitted_asks" not in data:
            data["emitted_asks"] = data.pop("emitted_turns")
        # Migration: emitted_asks (int) -> emitted_ask_keys (list)
        # We can't recover which keys were emitted; risk re-emitting once for
        # mid-flight sessions — acceptable (fail-safe = re-emit, not skip).
        if "emitted_asks" in data and "emitted_ask_keys" not in data:
            data.pop("emitted_asks")
            data["emitted_ask_keys"] = []
        return SessionState(**data)
    except Exception:
        return SessionState()


def save_state(session_id: str, st: SessionState) -> None:
    f = _dir(session_id) / "state.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(st)))
    os.replace(tmp, f)
