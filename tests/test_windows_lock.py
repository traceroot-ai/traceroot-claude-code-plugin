"""
Windows has no fcntl, so state.py must take the session lock with msvcrt (#24).

These tests run on any OS. They make state.py take its msvcrt path and use a
stand-in msvcrt that records calls, so they check what the lock asks Windows
for, not how Windows answers.
"""
import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot_observability import emit, spans, state

HOOK = Path(__file__).parent.parent / "hooks" / "traceroot_hook.py"


class FakeMsvcrt:
    """Records (mode, nbytes, file position) for every msvcrt.locking call."""

    LK_UNLCK = 0  # same values as the real msvcrt
    LK_NBLCK = 2

    def __init__(self):
        self.calls = []
        self.busy = 0  # this many lock attempts fail as if another handle held it
        self.error = None  # errno for a lock attempt that fails for another reason

    def locking(self, fd, mode, nbytes):
        self.calls.append((mode, nbytes, os.lseek(fd, 0, os.SEEK_CUR)))
        if mode != self.LK_NBLCK:
            return
        if self.error is not None:
            raise OSError(self.error, os.strerror(self.error))
        if self.busy:
            self.busy -= 1
            raise PermissionError(errno.EACCES, "locked by another handle")


LOCK = (FakeMsvcrt.LK_NBLCK, 1, 0)
UNLOCK = (FakeMsvcrt.LK_UNLCK, 1, 0)


@pytest.fixture
def msvcrt(tmp_path, monkeypatch):
    """Make state.py lock as it does on Windows; returns the stand-in msvcrt."""
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path)
    monkeypatch.setattr(state, "fcntl", None)
    fake = FakeMsvcrt()
    monkeypatch.setattr(state, "msvcrt", fake, raising=False)
    fake.sleeps = []
    monkeypatch.setattr(state.time, "sleep", fake.sleeps.append)
    return fake


def test_locks_byte_zero_and_unlocks_on_exit(msvcrt):
    with state.session_lock("s"):
        assert msvcrt.calls == [LOCK]
    assert msvcrt.calls == [LOCK, UNLOCK]


def test_waits_while_another_handle_holds_the_lock(msvcrt):
    msvcrt.busy = 2
    with state.session_lock("s"):
        assert msvcrt.calls == [LOCK, LOCK, LOCK]
    assert msvcrt.calls[-1] == UNLOCK
    assert len(msvcrt.sleeps) == 2


def test_other_lock_errors_are_raised_not_retried(msvcrt):
    msvcrt.error = errno.EBADF
    with pytest.raises(OSError) as exc, state.session_lock("s"):
        pytest.fail("the body must not run without the lock")
    assert exc.value.errno == errno.EBADF
    assert msvcrt.calls == [LOCK]
    assert msvcrt.sleeps == []


def test_unlocks_when_the_body_raises(msvcrt):
    with pytest.raises(ValueError), state.session_lock("s"):
        raise ValueError("boom")
    assert msvcrt.calls == [LOCK, UNLOCK]


def test_stop_exports_a_trace_without_fcntl(tmp_path, monkeypatch, msvcrt):
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    exp = InMemorySpanExporter()

    def fake_tracer(cfg, git):
        prov = TracerProvider()
        prov.add_span_processor(SimpleSpanProcessor(exp))
        return prov.get_tracer("t"), (lambda: None)

    monkeypatch.setattr(emit, "_tracer", fake_tracer)
    monkeypatch.setattr(emit, "_resolve_git", lambda payload, st: ("", ""))
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("\n".join(json.dumps(r) for r in [
        {"type": "user", "timestamp": "2026-06-22T00:00:00Z",
         "message": {"role": "user", "content": "hi"}},
        {"type": "assistant", "requestId": "r1", "timestamp": "2026-06-22T00:00:01Z",
         "message": {"id": "r1", "model": "claude-opus-4-8",
                     "content": [{"type": "text", "text": "hello"}],
                     "usage": {"input_tokens": 5, "output_tokens": 3}}},
    ]) + "\n")

    emit.handle_stop({"hook_event_name": "Stop", "session_id": "s",
                      "transcript_path": str(transcript)})

    outputs = [s.attributes.get(spans.OI["OUTPUT"]) for s in exp.get_finished_spans()
               if s.attributes.get(spans.OI["KIND"]) == "AGENT"]
    assert outputs == ["hello"]
    assert msvcrt.calls == [LOCK, UNLOCK]


# The hook as Claude Code runs it, with fcntl unavailable as on Windows. Off
# Windows there is no msvcrt either: state.py is imported against a stand-in
# that accepts every call, which is then removed, because other modules
# (subprocess on Python 3.11) take an importable msvcrt to mean Windows.
_RUN_WITHOUT_FCNTL = """
import runpy, sys, types
sys.modules["fcntl"] = None
try:
    import msvcrt
except ImportError:
    stub = types.ModuleType("msvcrt")
    stub.LK_UNLCK, stub.LK_NBLCK = 0, 2
    stub.locking = lambda fd, mode, nbytes: None
    sys.modules["msvcrt"] = stub
    sys.path.insert(0, sys.argv[2])
    try:
        import traceroot_observability.state
    except ImportError:
        pass  # the hook below hits the same error and fails open
    del sys.modules["msvcrt"]
runpy.run_path(sys.argv[1], run_name="__main__")
"""


def test_hook_writes_debug_log_without_fcntl(tmp_path):
    env = {k: v for k, v in os.environ.items()
           if k not in ("TRACEROOT_API_KEY", "CLAUDE_PLUGIN_OPTION_TRACEROOT_API_KEY",
                        "CLAUDE_PLUGIN_OPTION_TRACEROOT_PLUGIN_DEBUG")}
    env.update(HOME=str(tmp_path), USERPROFILE=str(tmp_path), TRACEROOT_PLUGIN_DEBUG="1")

    p = subprocess.run(
        [sys.executable, "-c", _RUN_WITHOUT_FCNTL, str(HOOK), str(HOOK.parent.parent)],
        input=json.dumps({"hook_event_name": "Stop", "session_id": "winsim"}),
        text=True, capture_output=True, env=env,
    )

    assert p.returncode == 0, p.stderr
    log = tmp_path / ".claude" / "state" / "traceroot" / "debug.log"
    assert log.exists(), "the hook failed before it could write debug.log"
    content = log.read_text()
    assert "hook fired: Stop session=winsim" in content
    assert "dispatch failed" not in content
