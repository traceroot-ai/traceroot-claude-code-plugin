"""
_resolve_git reads the repo and HEAD commit for the asks a Stop emits. A session
outlives the commit it started on, so the values must follow the working tree.
"""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from traceroot_observability import emit, state

SHA_1 = "1" * 40
SHA_2 = "2" * 40


@pytest.fixture
def checkouts(monkeypatch):
    """What git_context_from_files returns, by cwd. traceroot is not a test
    dependency, so stand in for the one module _resolve_git imports from it."""
    found = {}

    def from_files(cwd):
        repo, ref = found.get(cwd, (None, None))
        return {"git_repo": repo, "git_ref": ref}

    traceroot = ModuleType("traceroot")
    traceroot.git_context = SimpleNamespace(git_context_from_files=from_files)
    monkeypatch.setitem(sys.modules, "traceroot", traceroot)
    return found


def test_ref_follows_a_commit_made_during_the_session(checkouts):
    st = state.SessionState()
    checkouts["/repo"] = ("o/r", SHA_1)
    assert emit._resolve_git({"cwd": "/repo"}, st) == ("o/r", SHA_1)

    checkouts["/repo"] = ("o/r", SHA_2)

    assert emit._resolve_git({"cwd": "/repo"}, st) == ("o/r", SHA_2)
    assert (st.git_repo, st.git_ref) == ("o/r", SHA_2)


def test_keeps_the_last_values_when_cwd_is_not_in_a_repo(checkouts):
    st = state.SessionState()
    checkouts["/repo"] = ("o/r", SHA_1)
    emit._resolve_git({"cwd": "/repo"}, st)

    assert emit._resolve_git({"cwd": "/elsewhere"}, st) == ("o/r", SHA_1)


def test_reads_the_repo_a_subdirectory_is_in(checkouts, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for repo in (a, b):
        (repo / ".git").mkdir(parents=True)
        (repo / "src" / "pkg").mkdir(parents=True)
    checkouts[str(a)] = ("o/a", SHA_1)
    checkouts[str(b)] = ("o/b", SHA_2)
    st = state.SessionState()

    assert emit._resolve_git({"cwd": str(a / "src")}, st) == ("o/a", SHA_1)
    assert emit._resolve_git({"cwd": str(b / "src" / "pkg")}, st) == ("o/b", SHA_2)


def test_moving_to_another_repo_never_mixes_the_two(checkouts):
    st = state.SessionState()
    checkouts["/a"] = ("o/r", SHA_1)
    checkouts["/b"] = (None, SHA_2)  # a remote that is not on GitHub gives no repo name
    emit._resolve_git({"cwd": "/a"}, st)

    assert emit._resolve_git({"cwd": "/b"}, st) == (None, SHA_2)
