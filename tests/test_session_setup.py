import hmac
import json
import time

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot_observability import emit, state


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path / "state")
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_TRACEROOT_API_KEY", "fake-setup-key")
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_TRACEROOT_HOST_URL", "https://example.org")
    monkeypatch.setattr(emit, "_resolve_git", lambda *_: (None, None))
    exp = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exp))
    monkeypatch.setattr(emit, "_tracer", lambda *_: (provider.get_tracer("test"), lambda roots: True))
    directory = tmp_path / ".config/traceroot/session-setup"
    directory.mkdir(parents=True)
    attempt = "a" * 32
    tag = hmac.digest(b"fake-setup-key", f"claude-code\0{attempt}\0https://example.org\0p".encode(),
                      "sha256").hex()
    config = dict(phase="waiting_for_turn", client="claude-code", attempt=attempt,
                  session="A", project="p", host="https://example.org", binding=tag,
                  armedAt=1, expiresAt=int(time.time() * 1000) + 10000)

    def write(**kw):
        (directory / "claude-code.json").write_text(json.dumps({**config, **kw}))
    write()
    return directory / attempt, exp, write


def submit(**kw):
    return emit.dispatch({"hook_event_name": "UserPromptSubmit", "session_id": "A",
                   "prompt_id": "new", "prompt": "hello", **kw})


def test_receipt_links_the_actual_sdk_root_after_restart(setup, tmp_path):
    path, exp, _ = setup
    submit(session_id="sibling")
    submit(agent_id="child")
    assert not path.with_suffix(".turn").exists()
    submit()
    transcript = tmp_path / "session.jsonl"
    rows = []
    for index, pid in enumerate(("old", "new")):
        rows.extend([
            {"type": "user", "promptId": pid, "timestamp": f"2026-12-22T01:01:0{index}Z",
             "message": {"role": "user", "content": pid + "-prompt"}},
            {"type": "assistant", "timestamp": f"2026-12-22T01:01:0{index}.500Z",
             "message": {"role": "assistant", "content": "assistant reply"}},
        ])
    transcript.write_text("".join(json.dumps(row) + "\n" for row in rows))
    emit.dispatch(dict(hook_event_name="SessionEnd", session_id="A", transcript_path=str(transcript)))
    receipt = path.with_suffix(".receipt")
    out = json.loads(receipt.read_text())
    roots = [s for s in exp.get_finished_spans() if s.parent is None]
    assert len(roots) == 1
    assert out["turn"] == "new" and out["session"] == "A"
    assert out["trace"] == f"{roots[0].context.trace_id:032x}"
    assert out["root"] == f"{roots[0].context.span_id:016x}"
    assert receipt.stat().st_mode & 0o777 == 0o600
    for f in (receipt, path.with_suffix(".turn")):
        assert not any(s in f.read_text() for s in ("fake-setup-key", "new-prompt", "assistant reply"))


def test_marker_is_exact_and_only_claimed_once(setup):
    path, _, write = setup
    write(session=None)
    marker = "traceroot-verify-" + path.name
    submit(prompt="mention " + marker)
    assert not path.with_suffix(".turn").exists()
    submit(prompt=marker, prompt_id="a")
    submit(prompt=marker, session_id="B", prompt_id="b")
    assert json.loads(path.with_suffix(".turn").read_text())["turn"] == "a"


@pytest.mark.parametrize("change", [{"binding": "x"}, {"host": "other"}, {"expiresAt": 1}])
def test_invalid_destination_or_expiry(setup, change):
    path, _, write = setup
    write(**change)
    submit()
    assert not path.with_suffix(".turn").exists()


def test_only_new_cli_key_is_held_until_host_is_verified(setup, monkeypatch):
    from traceroot_observability.config import load_config

    path, _, _ = setup
    key = b"fake-setup-key"
    tag = hmac.digest(key, b"traceroot:session:destination", "sha256").hex()
    pin = path.parent / (tag + ".host")
    pin.write_text("")
    assert not load_config().api_key
    pin.write_text("https://example.org")
    assert load_config().api_key == key.decode()
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_TRACEROOT_HOST_URL", "https://other.invalid")
    assert not load_config().api_key
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_TRACEROOT_API_KEY", "manual")
    assert load_config().api_key == "manual"


def verifier(path, write, monkeypatch, status, *, marker=False, tamper=False):
    from types import SimpleNamespace
    from traceroot_observability import setup as protocol

    original = json.loads((path.parent / "claude-code.json").read_text())
    node, binary, credentials = (str(path.parent / name) for name in ("node", "cli.mjs", "login"))
    session = None if marker else original["session"]
    message = "\0".join(("verify-v2", original["binding"], session or "", str(original["armedAt"]),
                         str(original["expiresAt"]), node, binary, credentials))
    signature = hmac.digest(b"fake-setup-key", message.encode(), "sha256").hex()
    write(session=session, verifier=dict(node=node, bin=binary, credentials=credentials,
                                        signature="invalid" if tamper else signature))
    calls = []

    def run(argv, **kw):
        assert argv == [node, binary, "plugins", "status", "--attempt", path.name,
                        "--json", "--timeout", "1800"]
        assert "PATH" not in kw["env"] and "NODE_OPTIONS" not in kw["env"]
        calls.append(argv)
        return SimpleNamespace(stdout=json.dumps(dict(attempt=path.name, status=status,
                                                      trace_url="https://example.org/traces/exact")))
    monkeypatch.setattr(protocol.subprocess, "run", run)
    return calls


def export(path, prompt_id="new", user_time="2026-12-22T01:01:01Z"):
    transcript = path.parent / "session.jsonl"
    rows = [
        dict(type="user", timestamp=user_time, promptId=prompt_id,
             message=dict(role="user", content="hello")),
        dict(type="assistant", timestamp="2026-12-22T01:01:02Z",
             message=dict(role="assistant", content="reply")),
    ]
    transcript.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return emit.dispatch(dict(hook_event_name="SessionEnd", session_id="A", transcript_path=str(transcript)))


@pytest.mark.parametrize("status", ["verified", "mismatch", "expired"])
def test_first_export_checks_once_and_only_shows_a_verified_link(setup, monkeypatch, status):
    path, _, write = setup
    calls = verifier(path, write, monkeypatch, status)
    submit()
    out = export(path)
    if status == "verified":
        assert "https://example.org/traces/exact" in out["systemMessage"]
    else:
        assert out is None
    assert export(path) is None
    assert len(calls) == 1
    assert submit(prompt_id="next") is None


@pytest.mark.parametrize("marker", [True, False])
def test_only_the_next_user_message_in_the_bound_chat_can_claim_a_retry(setup, monkeypatch, marker):
    path, _, write = setup
    calls = verifier(path, write, monkeypatch, "waiting_for_turn", marker=marker)
    submit(prompt="traceroot-verify-" + path.name if marker else "hello")
    assert export(path) is None
    assert submit(prompt_id="next", session_id="other") is None
    assert submit(prompt_id="next", agent_id="child") is None
    assert submit() is None
    out = submit(prompt_id="next")["hookSpecificOutput"]
    assert out["hookEventName"] == "UserPromptSubmit"
    assert f"traceroot plugins status --attempt {path.name} --json once" in out["additionalContext"]
    assert submit(prompt_id="another") is None
    assert len(calls) == 1


def test_invalid_verifier_never_runs(setup, monkeypatch):
    path, _, write = setup
    calls = verifier(path, write, monkeypatch, "verified", tamper=True)
    submit()
    assert export(path) is None
    assert not calls


def test_turn_started_before_consent_is_never_exported(setup):
    path, exp, write = setup
    write(armedAt=int(time.time() * 1000) - 1)
    submit()
    assert export(path, user_time="2025-01-01T00:00:00Z") is None
    assert not exp.get_finished_spans()
    assert not path.with_suffix(".receipt").exists()


@pytest.mark.parametrize("marker", [False, True])
def test_interrupted_first_prompt_can_recover_only_in_the_selected_chat(setup, monkeypatch, marker):
    path, _, write = setup
    calls = verifier(path, write, monkeypatch, "verified", marker=marker)
    select = "traceroot-verify-" + path.name
    submit(prompt_id="interrupted", prompt=select if marker else "first")
    submit(session_id="B", prompt_id="other", prompt=select)
    submit(agent_id="child", prompt_id="child")
    assert json.loads(path.with_suffix(".turn").read_text())["turn"] == "interrupted"
    submit()
    assert "traces/exact" in export(path)["systemMessage"]
    submit(prompt_id="later")
    for suffix in (".turn", ".receipt"):
        record = json.loads(path.with_suffix(suffix).read_text())
        assert record["session"] == "A" and record["turn"] == "new"
    assert len(calls) == 1


def test_failed_export_keeps_the_prompt_pending_without_verification(setup, monkeypatch):
    path, _, write = setup
    calls = verifier(path, write, monkeypatch, "waiting_for_turn")
    submit()
    with monkeypatch.context() as patch:
        patch.setattr(emit, "_capped_flush", lambda *_: False)
        assert export(path) is None
    assert not path.with_suffix(".receipt").exists()
    assert not path.with_suffix(".retry").exists()
    assert not calls
    assert not state.load_state("A").emitted_ask_keys
    assert len(state.load_state("A").pending_submissions) == 1
    export(path)
    assert len(calls) == 1
    assert path.with_suffix(".receipt").exists()
    assert path.with_suffix(".retry").exists()
    assert not state.load_state("A").pending_submissions


@pytest.mark.parametrize("mode", ["401", "raised", "dropped", "timeout", "wrong_root", "accepted"])
def test_sdk_flush_requires_a_positive_export_result_even_for_early_batches(mode):
    from types import SimpleNamespace
    from opentelemetry.sdk.trace.export import SpanExportResult

    def send(spans):
        if mode == "raised":
            raise OSError("network")
        return SpanExportResult.FAILURE if mode == "401" else SpanExportResult.SUCCESS

    exporter = SimpleNamespace(export=send)
    processor = SimpleNamespace(span_exporter=exporter, force_flush=lambda: mode != "timeout")
    shutdown = []
    sdk = SimpleNamespace(get_client=lambda: SimpleNamespace(span_processor=processor),
                          shutdown=lambda: shutdown.append(True))
    flush = emit._watch_exports(sdk)
    if mode != "dropped":
        try:
            exporter.export([SimpleNamespace(context=SimpleNamespace(trace_id=1, span_id=2))])
        except OSError:
            pass  # The SDK worker catches export errors before force_flush returns.
    root = ("0" * 31 + "1", "0" * 15 + ("9" if mode == "wrong_root" else "2"))
    assert flush({root}) is (mode == "accepted")
    assert exporter.export is send
    assert shutdown == [True]
