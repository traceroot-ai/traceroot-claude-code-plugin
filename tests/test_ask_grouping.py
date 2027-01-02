"""
Tests for ask-level grouping and emission (one trace per ask).

Tests:
  1. test_group_turns_into_asks_basic — grouping logic for two real-world patterns
  2. test_is_task_notification_detects_correctly — helper detection
  3. test_emit_ask_groups_query_and_subagent_turns — build_ask_spans puts both turns under one root
  4. test_handle_stop_emits_complete_asks_only — pending sub-agent defers emission
"""
import json
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot_observability import spans, emit, state
from traceroot_observability.transcript import (
    Turn, assemble_turns, group_turns_into_asks, is_task_notification)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tracer():
    prov = TracerProvider()
    exp = InMemorySpanExporter()
    prov.add_span_processor(SimpleSpanProcessor(exp))
    return prov.get_tracer("traceroot.claude-code"), exp


def _human_turn(user_text: str, ts: str, req_id: str, model: str = "claude-opus-4-8",
                tool_use_name: str | None = None, tool_use_id: str | None = None) -> Turn:
    """Build a minimal human Turn (optionally with a Task tool_use)."""
    content: list = []
    if tool_use_name and tool_use_id:
        content.append({"type": "tool_use", "id": tool_use_id, "name": tool_use_name,
                        "input": {"description": "do something"}})
    else:
        content.append({"type": "text", "text": "ok"})
    return Turn(
        user_msg={"type": "user", "timestamp": ts,
                  "message": {"role": "user", "content": user_text}},
        assistant_msgs=[{"type": "assistant", "requestId": req_id, "timestamp": ts,
                         "message": {"id": req_id, "model": model,
                                     "content": content,
                                     "usage": {"input_tokens": 5, "output_tokens": 3}}}],
        tool_results={tool_use_id: {"content": "launched", "timestamp": ts}} if tool_use_id else {},
    )


def _notif_turn(task_id: str, ts: str, req_id: str, model: str = "claude-opus-4-8") -> Turn:
    """Build a minimal task-notification Turn."""
    notif_text = f"<task-notification>\n<task-id>{task_id}</task-id>\n<result>done</result>\n</task-notification>"
    return Turn(
        user_msg={"type": "user", "timestamp": ts,
                  "message": {"role": "user", "content": notif_text}},
        assistant_msgs=[{"type": "assistant", "requestId": req_id, "timestamp": ts,
                         "message": {"id": req_id, "model": model,
                                     "content": [{"type": "text", "text": "ok notif"}],
                                     "usage": {"input_tokens": 5, "output_tokens": 3}}}],
        tool_results={},
    )


# ---------------------------------------------------------------------------
# 1. test_group_turns_into_asks
# ---------------------------------------------------------------------------

def test_group_turns_into_asks_basic():
    """
    [HUMAN, HUMAN+Tasks, NOTIF, NOTIF] → asks [[0],[1,2,3]]
    [HUMAN, HUMAN+Task, NOTIF, HUMAN, HUMAN] → [[0],[1,2],[3],[4]]
    """
    # Case 1: single human, then human+task with 2 notifs
    T0 = _human_turn("hello", "2026-06-22T00:00:00Z", "r0")
    T1 = _human_turn("run tasks", "2026-06-22T00:01:00Z", "r1",
                     tool_use_name="Task", tool_use_id="tu1")
    T2 = _notif_turn("task1", "2026-06-22T00:02:00Z", "r2")
    T3 = _notif_turn("task2", "2026-06-22T00:03:00Z", "r3")

    asks = group_turns_into_asks([T0, T1, T2, T3])
    assert len(asks) == 2, f"Expected 2 asks, got {len(asks)}"
    assert asks[0] == [T0]
    assert asks[1] == [T1, T2, T3]

    # Case 2: human, human+task, notif, human, human
    A = _human_turn("q1", "2026-06-22T00:10:00Z", "rA")
    B = _human_turn("q2", "2026-06-22T00:11:00Z", "rB",
                    tool_use_name="Task", tool_use_id="tuB")
    C = _notif_turn("taskB", "2026-06-22T00:12:00Z", "rC")
    D = _human_turn("q3", "2026-06-22T00:13:00Z", "rD")
    E = _human_turn("q4", "2026-06-22T00:14:00Z", "rE")

    asks2 = group_turns_into_asks([A, B, C, D, E])
    assert len(asks2) == 4, f"Expected 4 asks, got {len(asks2)}"
    assert asks2[0] == [A]
    assert asks2[1] == [B, C]
    assert asks2[2] == [D]
    assert asks2[3] == [E]


def test_is_task_notification_detects_correctly():
    """is_task_notification returns True only for task-notification turns."""
    notif = _notif_turn("t1", "2026-06-22T00:00:00Z", "r1")
    human = _human_turn("hello", "2026-06-22T00:01:00Z", "r2")
    assert is_task_notification(notif)
    assert not is_task_notification(human)


# ---------------------------------------------------------------------------
# 2. test_emit_ask_groups_query_and_subagent_turns
# ---------------------------------------------------------------------------

def test_emit_ask_groups_query_and_subagent_turns():
    """
    An ask = [human turn that launches a Task, task-notification turn].
    build_ask_spans must produce exactly ONE root AGENT span; both turns' LLM spans are
    direct children of that root; all spans share the same trace_id.
    """
    tracer, exp = _tracer()

    sub_llm_start = 1_700_000_001_000_000_000
    sub_llm_end   = 1_700_000_002_000_000_000
    captured = []

    def fake_emitter(t, ctx, tool_use_id, sid, mc, parent_start_ns=None):
        captured.append(tool_use_id)
        sub_span = t.start_span("claude-haiku-4-5", start_time=sub_llm_start, context=ctx,
                                 attributes={spans.OI["KIND"]: "LLM",
                                             spans.OI["SESSION"]: sid,
                                             spans.OI["MODEL"]: "claude-haiku-4-5",
                                             spans.OI["TOK_PROMPT"]: 5,
                                             spans.OI["TOK_COMPLETION"]: 10,
                                             spans.OI["TOK_TOTAL"]: 15,
                                             spans.OI["CACHE_READ"]: 0,
                                             spans.OI["CACHE_CREATE"]: 0})
        sub_span.end(end_time=sub_llm_end)
        return sub_llm_end

    turn1 = _human_turn("launch a task", "2026-06-22T01:00:00Z", "r-ask1",
                        tool_use_name="Task", tool_use_id="tu-ask1")
    turn2 = _notif_turn("ask1-task", "2026-06-22T01:01:00Z", "r-ask2")

    spans.build_ask_spans(tracer, [turn1, turn2], session_id="sess-ask", git=("o/r", "abc"),
                   tags=["claude-code"], max_chars=20000, subagent_emitter=fake_emitter)

    finished = exp.get_finished_spans()

    # Exactly ONE root AGENT span
    agent_spans = [s for s in finished if s.attributes.get(spans.OI["KIND"]) == "AGENT"]
    assert len(agent_spans) == 1, f"Expected 1 AGENT root span, got {len(agent_spans)}"
    root = agent_spans[0]

    # All spans share the same trace_id
    trace_ids = {s.context.trace_id for s in finished}
    assert len(trace_ids) == 1, f"All spans must share trace_id; got {len(trace_ids)} distinct"

    # Both turns' LLM spans are direct children of the root
    llm_under_root = [s for s in finished if s.attributes.get(spans.OI["KIND"]) == "LLM"
                      and s.parent is not None and s.parent.span_id == root.context.span_id]
    assert len(llm_under_root) >= 2, (
        f"Expected ≥2 main-session LLM spans as direct children of root, got {len(llm_under_root)}"
    )

    # sub-agent emitter was called
    assert "tu-ask1" in captured, "sub-agent emitter was not called for tu-ask1"

    # task-notification turn's LLM spans are in the SAME trace as the root
    notif_llm = [s for s in finished
                 if s.attributes.get(spans.OI["KIND"]) == "LLM"
                 and s.context.trace_id == root.context.trace_id]
    assert notif_llm, "task-notification turn LLM spans must share the ask root's trace_id"


# ---------------------------------------------------------------------------
# 3. test_handle_stop_emits_complete_asks_only
# ---------------------------------------------------------------------------

def test_handle_stop_emits_complete_asks_only(tmp_path, monkeypatch):
    """
    A human turn that launches a sub-agent but the notification hasn't arrived yet
    → handle_stop must NOT emit that ask.
    Once the notification turn is appended → emit exactly once at the next Stop.
    """
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path)
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")

    tpath = tmp_path / "sess.jsonl"

    def _j(**kw): return json.dumps(kw)

    lines = [
        # Turn 0: plain human turn (no sub-agent) — completes immediately
        _j(type="user", message={"role": "user", "content": "plain question"},
           timestamp="2026-06-22T00:00:00Z"),
        _j(type="assistant", requestId="r0", timestamp="2026-06-22T00:00:01Z",
           message={"id": "r0", "model": "claude-opus-4-8",
                    "content": [{"type": "text", "text": "answer"}],
                    "usage": {"input_tokens": 5, "output_tokens": 3}}),
        # Turn 1: human turn that launches a Task (pending notification)
        _j(type="user", message={"role": "user", "content": "run a task"},
           timestamp="2026-06-22T00:01:00Z"),
        _j(type="assistant", requestId="r1", timestamp="2026-06-22T00:01:01Z",
           message={"id": "r1", "model": "claude-opus-4-8",
                    "content": [{"type": "tool_use", "id": "tu-pending",
                                 "name": "Task", "input": {"description": "do work"}}],
                    "usage": {"input_tokens": 5, "output_tokens": 3}}),
        _j(type="user", timestamp="2026-06-22T00:01:02Z",
           # Real Claude Code shape (as in real-session-428ddacf), with text that
           # does not match the launch fallback, so only toolUseResult keeps it
           # pending. The other test in this file covers the text-only SDK shape.
           toolUseResult={"isAsync": True, "status": "async_launched"},
           message={"role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu-pending",
                                 "content": "agent running"}]}),
        # NO task-notification turn yet
    ]
    tpath.write_text("\n".join(lines) + "\n")

    exp = InMemorySpanExporter()
    def fake_tracer(cfg, git):
        prov = TracerProvider(); prov.add_span_processor(SimpleSpanProcessor(exp))
        return prov.get_tracer("t"), (lambda: None)
    monkeypatch.setattr(emit, "_tracer", fake_tracer)
    monkeypatch.setattr(emit, "_resolve_git", lambda payload, st: ("", ""))

    sid = "sess-pending"

    # First Stop: ask-0 (plain) is complete, ask-1 (pending task) is NOT
    emit.handle_stop({"hook_event_name": "Stop", "session_id": sid,
                      "transcript_path": str(tpath)})

    agent_spans_1 = [s for s in exp.get_finished_spans()
                     if s.attributes.get(spans.OI["KIND"]) == "AGENT"]
    assert len(agent_spans_1) == 1, (
        f"After first Stop (pending sub-agent): expected 1 AGENT span (ask-0 only), "
        f"got {len(agent_spans_1)}"
    )
    st1 = state.load_state(sid)
    assert len(st1.emitted_ask_keys) == 1, f"emitted_ask_keys should have 1 entry, got {st1.emitted_ask_keys}"

    # Append the task-notification turn (sub-agent completed)
    notif_text = "<task-notification>\n<task-id>tu-pending</task-id>\n<tool-use-id>tu-pending</tool-use-id>\n<status>completed</status>\n<result>done</result>\n</task-notification>"
    with open(tpath, "a") as fh:
        fh.write(_j(type="user", timestamp="2026-06-22T00:02:00Z",
                    message={"role": "user", "content": notif_text}) + "\n")
        fh.write(_j(type="assistant", requestId="r2", timestamp="2026-06-22T00:02:01Z",
                    message={"id": "r2", "model": "claude-opus-4-8",
                             "content": [{"type": "text", "text": "sub-agent done"}],
                             "usage": {"input_tokens": 5, "output_tokens": 3}}) + "\n")

    # Second Stop: ask-1 has its finish notice → emit it
    emit.handle_stop({"hook_event_name": "Stop", "session_id": sid,
                      "transcript_path": str(tpath)})

    agent_spans_2 = [s for s in exp.get_finished_spans()
                     if s.attributes.get(spans.OI["KIND"]) == "AGENT"]
    assert len(agent_spans_2) == 2, (
        f"After second Stop (notification arrived): expected 2 AGENT spans total, "
        f"got {len(agent_spans_2)}"
    )
    st2 = state.load_state(sid)
    assert len(st2.emitted_ask_keys) == 2, f"emitted_ask_keys should have 2 entries, got {st2.emitted_ask_keys}"


# ---------------------------------------------------------------------------
# 4. test_interleaved_id_match
# ---------------------------------------------------------------------------

def test_interleaved_id_match(tmp_path):
    """
    With id-matching: NOTIF for T1 attaches to Q1's ask even though Q2 was the last human turn.
    Without subagents_dir (positional): NOTIF attaches to Q2 (current open ask).

    Turns: [Q1 (launches Task T1 with toolUseId 'tu-T1'), Q2 (no subagent), NOTIF(task-id='agent-abc')]
    meta.json: agent-abc.meta.json -> {"toolUseId": "tu-T1"}
    """
    import os
    # Set up subagents dir with meta.json
    subagents_dir = str(tmp_path / "subagents")
    os.makedirs(subagents_dir)
    meta = {"toolUseId": "tu-T1"}
    with open(os.path.join(subagents_dir, "agent-abc.meta.json"), "w") as f:
        import json as _json
        _json.dump(meta, f)

    # Q1 launches a Task with tool_use_id "tu-T1"
    Q1 = _human_turn("do something", "2026-06-22T10:00:00Z", "rQ1",
                     tool_use_name="Task", tool_use_id="tu-T1")
    # Q2: a new human question with no sub-agent
    Q2 = _human_turn("unrelated question", "2026-06-22T10:01:00Z", "rQ2")
    # NOTIF: notification for task-id "abc" (maps to tu-T1 via meta.json)
    notif_text = "<task-notification>\n<task-id>abc</task-id>\n<result>done</result>\n</task-notification>"
    NOTIF = Turn(
        user_msg={"type": "user", "timestamp": "2026-06-22T10:02:00Z",
                  "message": {"role": "user", "content": notif_text}},
        assistant_msgs=[{"type": "assistant", "requestId": "rN", "timestamp": "2026-06-22T10:02:01Z",
                         "message": {"id": "rN", "model": "claude-opus-4-8",
                                     "content": [{"type": "text", "text": "ack"}],
                                     "usage": {"input_tokens": 5, "output_tokens": 3}}}],
        tool_results={},
    )

    # ID-matched: NOTIF should attach to Q1's ask (index 0)
    asks_id = group_turns_into_asks([Q1, Q2, NOTIF], subagents_dir=subagents_dir)
    assert len(asks_id) == 2, f"Expected 2 asks (id-matched), got {len(asks_id)}"
    assert asks_id[0] == [Q1, NOTIF], "NOTIF must attach to Q1's ask (id-matched)"
    assert asks_id[1] == [Q2], "Q2 ask must be [Q2] only"

    # Positional (no subagents_dir): NOTIF attaches to Q2's ask (was the open ask)
    asks_pos = group_turns_into_asks([Q1, Q2, NOTIF])
    assert len(asks_pos) == 2, f"Expected 2 asks (positional), got {len(asks_pos)}"
    assert asks_pos[0] == [Q1], "Q1 ask must be [Q1] only (positional)"
    assert asks_pos[1] == [Q2, NOTIF], "NOTIF must attach to Q2's ask (positional fallback)"


# ---------------------------------------------------------------------------
# 5. test_out_of_order_emission
# ---------------------------------------------------------------------------

def test_out_of_order_emission(tmp_path, monkeypatch):
    """
    Q1 launches a sub-agent (pending) → Q2 has no sub-agent (complete immediately).
    After first Stop: Q2 emits even though Q1 is still pending (out-of-order safe).
    After NOTIF for Q1 arrives: Q1 emits.
    Each ask emitted exactly once (by key).
    """
    import json
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from traceroot_observability import emit, state, spans

    monkeypatch.setattr(state, "STATE_ROOT", tmp_path)
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")

    tpath = tmp_path / "sess.jsonl"

    def _j(**kw): return json.dumps(kw)

    lines = [
        # Q1: human turn that launches a Task (pending notification)
        _j(type="user", message={"role": "user", "content": "run a task"},
           timestamp="2026-06-22T10:00:00Z"),
        _j(type="assistant", requestId="rQ1", timestamp="2026-06-22T10:00:01Z",
           message={"id": "rQ1", "model": "claude-opus-4-8",
                    "content": [{"type": "tool_use", "id": "tu-ooo",
                                 "name": "Task", "input": {"description": "work"}}],
                    "usage": {"input_tokens": 5, "output_tokens": 3}}),
        _j(type="user", timestamp="2026-06-22T10:00:02Z",
           message={"role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu-ooo",
                                 "content": "Async agent launched successfully."}]}),
        # Q2: new human question (no sub-agent) — should emit at first Stop
        _j(type="user", message={"role": "user", "content": "another question"},
           timestamp="2026-06-22T10:01:00Z"),
        _j(type="assistant", requestId="rQ2", timestamp="2026-06-22T10:01:01Z",
           message={"id": "rQ2", "model": "claude-opus-4-8",
                    "content": [{"type": "text", "text": "sure"}],
                    "usage": {"input_tokens": 5, "output_tokens": 3}}),
    ]
    tpath.write_text("\n".join(lines) + "\n")

    exp = InMemorySpanExporter()
    def fake_tracer(cfg, git):
        prov = TracerProvider(); prov.add_span_processor(SimpleSpanProcessor(exp))
        return prov.get_tracer("t"), (lambda: None)
    monkeypatch.setattr(emit, "_tracer", fake_tracer)
    monkeypatch.setattr(emit, "_resolve_git", lambda payload, st: ("", ""))

    sid = "sess-ooo"

    # First Stop: Q1 is pending, Q2 is complete — Q2 should emit (not Q1)
    emit.handle_stop({"hook_event_name": "Stop", "session_id": sid,
                      "transcript_path": str(tpath)})

    agent_spans_1 = [s for s in exp.get_finished_spans()
                     if s.attributes.get(spans.OI["KIND"]) == "AGENT"]
    assert len(agent_spans_1) == 1, (
        f"First Stop: expected 1 AGENT span (Q2 only), got {len(agent_spans_1)}"
    )
    # Verify Q1 not yet emitted (Q2 was emitted, Q1 is pending)
    st1 = state.load_state(sid)
    assert len(st1.emitted_ask_keys) == 1, (
        f"Expected 1 emitted key, got {len(st1.emitted_ask_keys)}"
    )

    # Set up meta.json so the notification routes to Q1 via id-matching
    import os
    subagents_dir = os.path.join(os.path.dirname(str(tpath)), sid, "subagents")
    os.makedirs(subagents_dir, exist_ok=True)
    import json as _json
    with open(os.path.join(subagents_dir, "agent-ooo-task.meta.json"), "w") as fh:
        _json.dump({"toolUseId": "tu-ooo"}, fh)

    notif_text = "<task-notification>\n<task-id>ooo-task</task-id>\n<tool-use-id>tu-ooo</tool-use-id>\n<status>completed</status>\n<result>done</result>\n</task-notification>"
    with open(tpath, "a") as fh:
        fh.write(_j(type="user", timestamp="2026-06-22T10:02:00Z",
                    message={"role": "user", "content": notif_text}) + "\n")
        fh.write(_j(type="assistant", requestId="rN", timestamp="2026-06-22T10:02:01Z",
                    message={"id": "rN", "model": "claude-opus-4-8",
                             "content": [{"type": "text", "text": "done"}],
                             "usage": {"input_tokens": 5, "output_tokens": 3}}) + "\n")

    # Second Stop: Q1 now has notification → should emit Q1 (Q2 already emitted, not re-emitted)
    emit.handle_stop({"hook_event_name": "Stop", "session_id": sid,
                      "transcript_path": str(tpath)})

    agent_spans_2 = [s for s in exp.get_finished_spans()
                     if s.attributes.get(spans.OI["KIND"]) == "AGENT"]
    assert len(agent_spans_2) == 2, (
        f"Second Stop: expected 2 total AGENT spans (Q1+Q2), got {len(agent_spans_2)}"
    )
    st2 = state.load_state(sid)
    assert len(st2.emitted_ask_keys) == 2, (
        f"Expected 2 emitted keys total, got {len(st2.emitted_ask_keys)}"
    )
    # Verify no duplicate emission
    assert len(set(st2.emitted_ask_keys)) == 2, "Keys must be unique (no duplicates)"


def test_handle_stop_emits_foreground_subagent_ask(tmp_path, monkeypatch):
    """A foreground Task/Agent returns its result inline and never sends a
    <task-notification>, so its ask must emit at Stop, not wait for SessionEnd."""
    from pathlib import Path
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path)
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")

    exp = InMemorySpanExporter()
    def fake_tracer(cfg, git):
        prov = TracerProvider(); prov.add_span_processor(SimpleSpanProcessor(exp))
        return prov.get_tracer("t"), (lambda: None)
    monkeypatch.setattr(emit, "_tracer", fake_tracer)
    monkeypatch.setattr(emit, "_resolve_git", lambda payload, st: ("", ""))

    # simple-session: turn 1 is plain, turn 2 runs a foreground Task (status=completed).
    tpath = Path(__file__).parent / "fixtures" / "simple-session" / "transcript.jsonl"
    emit.handle_stop({"hook_event_name": "Stop", "session_id": "sess-fg",
                      "transcript_path": str(tpath)})

    agent_spans = [s for s in exp.get_finished_spans()
                   if s.attributes.get(spans.OI["KIND"]) == "AGENT"]
    assert len(agent_spans) == 2, f"expected both asks at Stop, got {len(agent_spans)}"


def test_handle_stop_holds_subagent_with_no_result_row(tmp_path, monkeypatch):
    """A Task/Agent call whose tool_result row is not in the transcript yet is
    unclassified: it may be a background launch, so the ask stays pending at
    Stop and is flushed at SessionEnd."""
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path)
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")

    tpath = tmp_path / "sess.jsonl"
    lines = [
        json.dumps({"type": "user", "timestamp": "2026-06-22T00:00:00Z",
                    "message": {"role": "user", "content": "run a task"}}),
        json.dumps({"type": "assistant", "requestId": "r1", "timestamp": "2026-06-22T00:00:01Z",
                    "message": {"id": "r1", "model": "claude-opus-4-8",
                                "content": [{"type": "tool_use", "id": "tu-noresult",
                                             "name": "Agent", "input": {"description": "work"}}],
                                "usage": {"input_tokens": 5, "output_tokens": 3}}}),
        # NO tool_result row for tu-noresult
    ]
    tpath.write_text("\n".join(lines) + "\n")

    exp = InMemorySpanExporter()
    def fake_tracer(cfg, git):
        prov = TracerProvider(); prov.add_span_processor(SimpleSpanProcessor(exp))
        return prov.get_tracer("t"), (lambda: None)
    monkeypatch.setattr(emit, "_tracer", fake_tracer)
    monkeypatch.setattr(emit, "_resolve_git", lambda payload, st: ("", ""))

    payload = {"session_id": "sess-noresult", "transcript_path": str(tpath)}
    emit.handle_stop({**payload, "hook_event_name": "Stop"})
    assert not exp.get_finished_spans(), "unclassified launch must not emit at Stop"

    emit.handle_session_end({**payload, "hook_event_name": "SessionEnd"})
    agent_spans = [s for s in exp.get_finished_spans()
                   if s.attributes.get(spans.OI["KIND"]) == "AGENT"]
    assert len(agent_spans) == 1, "SessionEnd must flush the pending ask"


# ---------------------------------------------------------------------------
# Background launches: Bash and agents, finish notices by message or side note
# ---------------------------------------------------------------------------

def _prompt(text, ts="2026-06-22T00:00:00Z"):
    return {"type": "user", "timestamp": ts, "message": {"role": "user", "content": text}}


def _say(req_id, block=None, ts="2026-06-22T00:00:01Z"):
    block = block or {"type": "text", "text": "ok"}
    return {"type": "assistant", "requestId": req_id, "timestamp": ts,
            "message": {"id": req_id, "model": "claude-opus-4-8", "content": [block],
                        "usage": {"input_tokens": 5, "output_tokens": 3}}}


def _launch(tool_id, name="Bash", tur=None, flag=True, is_error=False):
    """A tool_use row and its result row. Default: a background Bash launch."""
    if tur is None:
        tur = ({"backgroundTaskId": f"task-{tool_id}"} if name == "Bash"
               else {"isAsync": True, "status": "async_launched"})
    inp = {"run_in_background": True} if flag else {}
    return [
        _say(f"r-{tool_id}", {"type": "tool_use", "id": tool_id, "name": name, "input": inp}),
        {"type": "user", "timestamp": "2026-06-22T00:00:02Z", "toolUseResult": tur,
         "message": {"role": "user", "content": [
             {"type": "tool_result", "tool_use_id": tool_id, "content": "x",
              "is_error": is_error}]}},
    ]


def _notice_text(tool_id, status="completed"):
    status_tag = f"<status>{status}</status>\n" if status else "<event>still going</event>\n"
    return (f"<task-notification>\n<task-id>task-{tool_id}</task-id>\n"
            f"<tool-use-id>{tool_id}</tool-use-id>\n{status_tag}</task-notification>")


def _message(tool_id, status="completed"):
    return [_prompt(_notice_text(tool_id, status), "2026-06-22T00:05:00Z"), _say(f"n-{tool_id}")]


def _side_note(tool_id, status="completed", mode="task-notification"):
    return [{"type": "attachment", "timestamp": "2026-06-22T00:05:00Z",
             "attachment": {"type": "queued_command", "commandMode": mode,
                            "prompt": _notice_text(tool_id, status)}}]


def _queue_row(tool_id, operation, status="failed", reason=None):
    """A queue-operation row carrying a finish notice, with the real row's keys."""
    row = {"type": "queue-operation", "operation": operation,
           "timestamp": "2026-06-22T00:05:00Z", "sessionId": "sess-bg",
           "content": _notice_text(tool_id, status)}
    if operation == "remove":
        row.update(reason=reason, commandUuid="cmd-1", deliveryId="dlv-1")
    return row


def _queued_and_taken(tool_id, status="failed"):
    """Delivered mid-turn with no attachment row: rows land before Claude's reply."""
    return [_queue_row(tool_id, "enqueue", status),
            _queue_row(tool_id, "remove", status, "absorbed_mid_turn"),
            _say(f"q-{tool_id}")]


def _stop_runner(tmp_path, monkeypatch):
    """Return stop(rows) -> number of asks emitted so far."""
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path)
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    exp = InMemorySpanExporter()

    def fake_tracer(cfg, git):
        prov = TracerProvider(); prov.add_span_processor(SimpleSpanProcessor(exp))
        return prov.get_tracer("t"), (lambda: None)

    monkeypatch.setattr(emit, "_tracer", fake_tracer)
    monkeypatch.setattr(emit, "_resolve_git", lambda payload, st: ("", ""))
    tpath = tmp_path / "bg.jsonl"

    def stop(rows):
        tpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        emit.handle_stop({"hook_event_name": "Stop", "session_id": "sess-bg",
                          "transcript_path": str(tpath)})
        return sum(1 for s in exp.get_finished_spans()
                   if s.attributes.get(spans.OI["KIND"]) == "AGENT")

    return stop


@pytest.mark.parametrize("name", ["Bash", "Agent"])
@pytest.mark.parametrize("notice", [_message, _side_note])
@pytest.mark.parametrize("status", ["completed", "failed", "killed"])
def test_background_launch_waits_for_final_notice(tmp_path, monkeypatch, name, notice, status):
    stop = _stop_runner(tmp_path, monkeypatch)
    rows = [_prompt("go"), *_launch("t1", name)]
    assert stop(rows) == 0, "still running: must not emit"
    assert stop(rows + notice("t1", status)) == 1, "final notice: must emit"


@pytest.mark.parametrize("name", ["Bash", "Agent"])
def test_side_note_alone_releases_ask(tmp_path, monkeypatch, name):
    """The notice arrived mid-work before the first Stop, with no message after."""
    stop = _stop_runner(tmp_path, monkeypatch)
    assert stop([_prompt("go"), *_launch("t1", name), *_side_note("t1")]) == 1


@pytest.mark.parametrize("name", ["Bash", "Agent"])
@pytest.mark.parametrize("notice", [_message, _side_note])
def test_progress_ping_does_not_release_ask(tmp_path, monkeypatch, name, notice):
    stop = _stop_runner(tmp_path, monkeypatch)
    assert stop([_prompt("go"), *_launch("t1", name), *notice("t1", None)]) == 0


def test_queued_human_text_is_not_a_finish_notice(tmp_path, monkeypatch):
    stop = _stop_runner(tmp_path, monkeypatch)
    rows = [_prompt("go"), *_launch("t1"), *_side_note("t1", mode="prompt")]
    assert stop(rows) == 0


@pytest.mark.parametrize("tur,flag,is_error", [
    ({"stdout": "done"}, False, False),                   # foreground
    ({"stdout": ""}, True, True),                         # errored launch
])
def test_bash_with_nothing_running_emits_at_stop(tmp_path, monkeypatch, tur, flag, is_error):
    stop = _stop_runner(tmp_path, monkeypatch)
    assert stop([_prompt("go"), *_launch("t1", tur=tur, flag=flag, is_error=is_error)]) == 1


def test_auto_backgrounded_bash_is_pending(tmp_path, monkeypatch):
    stop = _stop_runner(tmp_path, monkeypatch)
    rows = [_prompt("go"), *_launch(
        "t1", tur={"backgroundTaskId": "task-t1", "timedOutAfterMs": 120000}, flag=False)]
    assert stop(rows) == 0
    assert stop(rows + _message("t1")) == 1


def test_background_bash_with_no_result_row_is_pending(tmp_path, monkeypatch):
    stop = _stop_runner(tmp_path, monkeypatch)
    assert stop([_prompt("go"), _launch("t1")[0]]) == 0


@pytest.mark.parametrize("first", ["t-agent", "t-bash"])
def test_agent_and_bash_both_needed(tmp_path, monkeypatch, first):
    second = "t-bash" if first == "t-agent" else "t-agent"
    stop = _stop_runner(tmp_path, monkeypatch)
    rows = [_prompt("go"), *_launch("t-agent", "Agent"), *_launch("t-bash")]
    rows += _message(first)
    assert stop(rows) == 0, "one of two finished: must not emit"
    assert stop(rows + _message(second)) == 1


@pytest.mark.parametrize("name", ["Bash", "Agent"])
def test_queue_rows_alone_release_ask(tmp_path, monkeypatch, name):
    """A failed launch whose notice has queue rows but no attachment or message."""
    stop = _stop_runner(tmp_path, monkeypatch)
    rows = [_prompt("go"), *_launch("t1", name)]
    assert stop(rows) == 0
    assert stop(rows + _queued_and_taken("t1")) == 1


@pytest.mark.parametrize("operation,reason", [
    ("enqueue", None),                    # waiting, Claude has not received it
    ("remove", "delivered_to_agent"),     # handed to a sub-agent
])
def test_queue_notice_not_taken_mid_turn_holds_ask(tmp_path, monkeypatch, operation, reason):
    stop = _stop_runner(tmp_path, monkeypatch)
    rows = [_prompt("go"), *_launch("t1"), _queue_row("t1", operation, reason=reason)]
    assert stop(rows) == 0


def test_notice_in_queue_row_and_side_note_sends_once(tmp_path, monkeypatch):
    stop = _stop_runner(tmp_path, monkeypatch)
    rows = [_prompt("go"), *_launch("t1"), *_queued_and_taken("t1"),
            *_side_note("t1", "failed")]
    assert stop(rows) == 1
    assert stop(rows) == 1, "must not send again"


def test_side_note_under_later_ask_releases_launching_ask(tmp_path, monkeypatch):
    stop = _stop_runner(tmp_path, monkeypatch)
    rows = [_prompt("go"), *_launch("t1"),
            _prompt("rename this", "2026-06-22T00:01:00Z"), _say("r2")]
    assert stop(rows) == 1, "only the rename ask"
    assert stop(rows + _side_note("t1")) == 2


def test_bash_notice_message_joins_launching_ask():
    rows = [_prompt("go"), *_launch("t1"),
            _prompt("rename this", "2026-06-22T00:01:00Z"), _say("r2"), *_message("t1")]
    asks = group_turns_into_asks(assemble_turns(rows))
    assert [len(a) for a in asks] == [2, 1]
    assert is_task_notification(asks[0][1])
