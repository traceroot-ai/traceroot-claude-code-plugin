"""Private local handoff to traceroot plugins status, never a second export."""

import hmac
import json
import os
import re
import subprocess
import time
from pathlib import Path


def allows_destination(key, host):
    """New CLI keys only activate once the approved host is read back."""
    tag = hmac.digest(key.encode(), b"traceroot:session:destination", "sha256").hex()
    pin = Path.home() / ".config" / "traceroot" / "session-setup" / (tag + ".host")
    try:
        return pin.read_text() == host
    except FileNotFoundError:
        return True  # Manual key.
    except (OSError, ValueError):
        return False


def _now():
    return time.time_ns() // 1_000_000


def _active(cfg):
    directory = Path.home() / ".config" / "traceroot" / "session-setup"
    attempt = json.loads((directory / "claude-code.json").read_text())
    if (attempt["client"] != "claude-code" or attempt["phase"] != "waiting_for_turn"
            or not re.fullmatch("[a-f0-9]{32}", attempt["attempt"])
            or cfg.host_url != attempt["host"]
            or not attempt["armedAt"] <= _now() < attempt["expiresAt"]):
        return None
    data = "\0".join(attempt[k] for k in ("client", "attempt", "host", "project"))
    if not hmac.compare_digest(hmac.digest(cfg.api_key.encode(), data.encode(), "sha256").hex(),
                               attempt["binding"]):
        return None
    return directory / attempt["attempt"], attempt


def _write_once(path, record):
    # The first matching window wins. A concurrent status read of a partial
    # file is pending. No credential or transcript goes into this directory.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(record, f)


def capture_since(cfg):
    """Exclude prompts that started before the current setup, even on resumed chats."""
    try:
        active = _active(cfg)
        return active[1]["armedAt"] if active else 0
    except (OSError, KeyError, ValueError, TypeError):
        return 0


def _resume(path, payload, attempt):
    bound = json.loads(path.with_suffix(".turn").read_text())
    if (bound["session"] != payload["session_id"] or bound["turn"] == payload["prompt_id"]
            or bound["submittedAt"] < attempt["armedAt"]):
        return
    if not path.with_suffix(".receipt").exists():
        # Submit and receipt creation share the session lock. A new prompt
        # may recover an interrupted turn, but cannot change the selected chat.
        temp = path.with_suffix(".next")
        _write_once(temp, {
            "session": bound["session"], "turn": payload["prompt_id"], "submittedAt": _now(),
        })
        temp.replace(path.with_suffix(".turn"))
        return
    receipt = json.loads(path.with_suffix(".receipt").read_text())
    if (receipt["attempt"] != attempt["attempt"] or receipt["client"] != attempt["client"]
            or receipt["session"] != bound["session"] or receipt["turn"] != bound["turn"]):
        return
    # Only one subsequent top-level submit in this chat can claim the retry.
    path.with_suffix(".retry").rename(path.with_suffix(".claimed"))
    return {"hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit",
        "additionalContext": (
            f"For this turn only, run traceroot plugins status --attempt {path.name} --json once. "
            "Share trace_url only if status is verified. If pending or unavailable, "
            "give the user the command for a manual check. Do not poll."
        ),
    }}


def bind_turn(cfg, payload):
    if payload.get("agent_id"):
        return
    try:
        active = _active(cfg)
        if not active:
            return
        path, attempt = active
        if attempt.get("session") and payload["session_id"] != attempt["session"]:
            return
        if path.with_suffix(".turn").exists():
            return _resume(path, payload, attempt)
        if not attempt.get("session") and str(payload.get("prompt", "")).strip() != "traceroot-verify-" + attempt["attempt"]:
            return
        _write_once(path.with_suffix(".turn"), {
            "session": payload["session_id"], "turn": payload["prompt_id"], "submittedAt": _now(),
        })
    except (OSError, KeyError, ValueError, TypeError):
        pass  # Absent, expired, already bound or unreadable: keep normal tracing independent.


def check_delivery(cfg, path, attempt):
    """Run only the pinned CLI, with no project environment, shell or PATH lookup."""
    command = f"traceroot plugins status --attempt {path.name}"
    manual = {"systemMessage": f"Check this trace with {command}"}
    verifier = attempt.get("verifier")
    if not verifier:
        return manual
    node, binary, credentials = (verifier[k] for k in ("node", "bin", "credentials"))
    data = "\0".join(("verify-v2", attempt["binding"], attempt.get("session") or "",
                      str(attempt["armedAt"]), str(attempt["expiresAt"]), node, binary, credentials))
    signature = hmac.digest(cfg.api_key.encode(), data.encode(), "sha256").hex()
    if (not hmac.compare_digest(signature, verifier["signature"])
            or not all(os.path.isabs(p) for p in (node, binary, credentials))
            or _now() >= attempt["expiresAt"]):
        return
    home = str(Path.home())
    try:
        proc = subprocess.run(
            [node, binary, "plugins", "status", "--attempt", path.name, "--json", "--timeout", "1800"],
            cwd=home, env={
                "HOME": home, "USERPROFILE": home, "TRACEROOT_CREDENTIALS_PATH": credentials,
                "TRACEROOT_SESSION_SETUP_METRICS": os.getenv("TRACEROOT_SESSION_SETUP_METRICS", ""),
            },
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=5, check=True,
        )
        result = json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return manual
    if result.get("attempt") != path.name or _now() >= attempt["expiresAt"]:
        return
    if result.get("status") == "verified" and result.get("trace_url"):
        return {"systemMessage": f"traceroot verified this chat.\n{result['trace_url']}"}
    if result.get("status") == "waiting_for_turn":
        _write_once(path.with_suffix(".retry"), {})
    elif result.get("status") in ("needs_login", "retry"):
        return manual


def record_delivery(cfg, session, roots):
    """After flush, give the CLI the actual SDK-generated IDs to verify via GET."""
    try:
        active = _active(cfg)
        if not active:
            return
        path, attempt = active
        bound = json.loads(path.with_suffix(".turn").read_text())
        if (session != bound["session"] or bound["submittedAt"] < attempt["armedAt"]
                or (attempt.get("session") and session != attempt["session"])):
            return
        root = roots.get(bound["turn"])
        if not root:
            return
        _write_once(path.with_suffix(".receipt"), {
            "attempt": attempt["attempt"], "client": attempt["client"], "session": session,
            "turn": bound["turn"], "trace": root[0], "root": root[1], "sentAt": _now(),
        })
        return path, attempt
    except (OSError, KeyError, ValueError, TypeError):
        pass
