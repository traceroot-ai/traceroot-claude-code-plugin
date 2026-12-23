"""D3: an unobserved historical prompt cannot become eligible on exit or resume."""
import json

import pytest

from traceroot_observability import emit, state


@pytest.fixture
def captured(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path)
    monkeypatch.setenv("TRACEROOT_API_KEY", "local-test-key")
    monkeypatch.setattr(emit, "_resolve_git", lambda *_: ("", ""))
    monkeypatch.setattr(emit, "_tracer", lambda *_: (None, lambda roots: True))
    sent = []
    monkeypatch.setattr(emit._s, "build_ask_spans",
                        lambda tracer, turns, *a, **kw: sent.append([emit._t._user_text(t) for t in turns]))
    return sent


def hook(event, sid="A", prompt_id=None):
    emit.dispatch({"hook_event_name": event, "session_id": sid, "prompt_id": prompt_id,
                   "transcript_path": str(state.STATE_ROOT / (sid + ".jsonl"))})


def turn(text, prompt_id, sid="A"):
    p = state.STATE_ROOT / (sid + ".jsonl")
    with p.open("a") as f:
        print(json.dumps({"type": "user", "promptId": prompt_id, "timestamp": str(f.tell()),
                          "message": {"role": "user", "content": text}}), file=f)
        print(json.dumps({"type": "assistant", "message": {"content": "ok"}}), file=f)


def test_close_then_resume(captured):
    turn("CANARY", "old")
    hook("UserPromptSubmit", "B", "verify")
    turn("verification", "verify", "B")
    hook("Stop", "B")
    hook("SessionEnd", "A", "old")
    assert captured == [["verification"]]
    hook("UserPromptSubmit", "A", "new")
    turn("new question", "new")
    turn("<task-notification>old result</task-notification>", "notice")
    hook("Stop")
    hook("SessionEnd")
    assert captured == [["verification"], ["new question"]]


@pytest.mark.parametrize("bad_state", ["{}", "invalid", '{"emitted_asks": 1}'])
def test_missing_authorization_denies_history(captured, bad_state):
    turn("CANARY", "old")
    (state._dir("A") / "state.json").write_text(bad_state)
    hook("UserPromptSubmit", prompt_id="valid")
    turn("unidentified", None)
    turn("visible", "valid")
    hook("SessionEnd")
    assert captured == [["visible"]]


def test_config_change_and_missing_ids(captured, monkeypatch):
    hook("UserPromptSubmit", prompt_id="other")
    turn("other project", "other")
    monkeypatch.setenv("TRACEROOT_API_KEY", "")
    hook("UserPromptSubmit", prompt_id="disabled")
    turn("no config", "disabled")
    monkeypatch.setenv("TRACEROOT_API_KEY", "second-test-key")
    hook("UserPromptSubmit")
    turn("missing ID", None)
    hook("UserPromptSubmit", prompt_id="allowed")
    turn("current project", "allowed")
    hook("SessionEnd")
    assert captured == [["current project"]]
