import json
from pathlib import Path
from uuid import uuid4

import pytest

from traceroot_observability import emit, transcript


@pytest.fixture
def replay_submits(tmp_path):
    """Supply the missing UserPromptSubmit events of historical *test fixtures*."""
    def replay(session_id, path):
        path = Path(path)
        rows = transcript.read_all_records(str(path))
        for row in rows:
            if row.get("type") != "user" or row.get("isMeta") or transcript._is_tool_result(row):
                continue
            if transcript.is_task_notification(transcript.Turn(row)):
                continue
            prompt_id = row.setdefault("promptId", str(uuid4()))
            emit.dispatch({"hook_event_name": "UserPromptSubmit",
                           "session_id": session_id, "prompt_id": prompt_id})
        if not path.is_relative_to(tmp_path):
            path = tmp_path / path.name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path
    return replay
