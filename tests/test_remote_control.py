"""Tests for the Remote Control keeper (scripts.pipeline.remote_control) and
its health check.

The keeper is what keeps a Claude session of this project reachable when the
owner is elsewhere. What must hold:

* with the session up a cycle asks tmux one question and starts nothing,
* a missing session is started once, in the project's folder, by the user's
  login shell, with an environment that carries nothing of the job's own
  (``PYTHONPATH`` = the production checkout would follow every session),
* a session that has to be started cycle after cycle is ``failing`` and the
  health report says so; one good look resets the count,
* switched off, it starts nothing; with no tmux it says so,
* the health check also names a keeper that stopped looking.

No test starts tmux: the runner is a stand-in.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from scripts.pipeline import health_check as hc
from scripts.pipeline import remote_control as rc

NOW = datetime(2026, 12, 15, 8, 0, tzinfo=UTC)
TMUX = "/opt/homebrew/bin/tmux"


class Tmux:
    """A stand-in for tmux: says whether the session is there, records calls."""

    def __init__(self, there: bool = False, stays: bool = True, refuses: str = "") -> None:
        self.there, self.stays, self.refuses = there, stays, refuses
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, argv, **kwargs):  # noqa: ANN001, ANN003, ANN204
        self.calls.append((list(argv), kwargs))
        if argv[1] == "has-session":
            return subprocess.CompletedProcess(argv, 0 if self.there else 1, "", "")
        if self.refuses:
            return subprocess.CompletedProcess(argv, 1, "", self.refuses)
        self.there = self.stays
        return subprocess.CompletedProcess(argv, 0, "", "")

    @property
    def starts(self) -> list[tuple[list[str], dict]]:
        return [c for c in self.calls if c[0][1] == "new-session"]


@pytest.fixture
def state(tmp_path) -> Path:
    return tmp_path / "remote_control.json"


def cycle(tmux: Tmux, state: Path, now: datetime = NOW, **kwargs) -> dict:
    return rc.run_cycle(now=now, run=tmux, tmux=TMUX, state_path=state, switch=kwargs.pop("switch", ""), **kwargs)


def test_with_the_session_up_nothing_is_started(state):
    tmux = Tmux(there=True)
    found = cycle(tmux, state)
    assert found["state"] == rc.UP and not tmux.starts
    assert tmux.calls[0][0] == [TMUX, "has-session", "-t", f"={rc.SESSION}"]  # the exact name, not a prefix
    assert json.loads(state.read_text())["checked_at"] == NOW.isoformat()


def test_a_missing_session_is_started_once_in_the_project_by_the_login_shell(state):
    tmux = Tmux(there=False)
    found = cycle(tmux, state)
    assert found["state"] == rc.STARTED and found["starts"] == [NOW.isoformat()]
    ((argv, kwargs),) = tmux.starts
    assert argv[:7] == [TMUX, "new-session", "-d", "-s", rc.SESSION, "-c", str(rc.REPO_ROOT)]
    assert argv[7] == "zsh -lic 'exec claude remote-control --name '\"'\"'SerieAI (Mac mini)'\"'\"' --spawn same-dir'"
    # the next look finds it and starts nothing more
    assert cycle(tmux, state, NOW + timedelta(minutes=5))["state"] == rc.UP and len(tmux.starts) == 1


def test_the_session_gets_none_of_the_jobs_own_environment(state, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/Users/somebody/dev/seriea-pipeline")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-for-the-session")
    monkeypatch.setenv("HOME", "/Users/somebody")
    tmux = Tmux(there=False)
    cycle(tmux, state)
    for _argv, kwargs in tmux.calls:
        env = kwargs["env"]
        assert "PYTHONPATH" not in env and "ANTHROPIC_API_KEY" not in env
        assert env["HOME"] == "/Users/somebody" and env["PATH"] == rc.SESSION_PATH and env["SHELL"] == "/bin/zsh"


def test_a_session_that_does_not_stay_up_is_failing_and_one_good_look_resets_it(state):
    tmux = Tmux(there=False, stays=False)  # the program inside ends at once: signed out
    seen = [cycle(tmux, state, NOW + timedelta(minutes=5 * k))["state"] for k in range(4)]
    assert seen == [rc.STARTED, rc.STARTED, rc.FAILING, rc.FAILING] and len(tmux.starts) == 4
    held = json.loads(state.read_text())
    assert held["starts_in_a_row"] == 4 and "signed out" in held["detail"]
    tmux.there = True
    assert cycle(tmux, state, NOW + timedelta(minutes=20))["starts_in_a_row"] == 0
    tmux.there, tmux.stays = False, True
    assert cycle(tmux, state, NOW + timedelta(minutes=25))["state"] == rc.STARTED  # one start is not "failing"


def test_switched_off_it_starts_nothing_and_with_no_tmux_it_says_so(state, monkeypatch):
    tmux = Tmux(there=False)
    assert cycle(tmux, state, switch="off")["state"] == rc.OFF and not tmux.calls
    monkeypatch.setattr(rc, "find_tmux", lambda: None)
    found = rc.run_cycle(now=NOW, run=tmux, state_path=state, switch="")
    assert found["state"] == rc.NO_TMUX and "brew install tmux" in found["detail"] and not tmux.calls


def test_a_tmux_that_refuses_or_hangs_is_an_error_not_a_start(state):
    refused = cycle(Tmux(there=False, refuses="duplicate session: claude-rc"), state)
    assert refused["state"] == rc.ERROR and "duplicate session" in refused["detail"] and refused["starts"] == []

    def hangs(argv, **kwargs):  # noqa: ANN001, ANN003, ANN202
        raise subprocess.TimeoutExpired(argv, 20)

    assert rc.run_cycle(now=NOW, run=hangs, tmux=TMUX, state_path=state, switch="")["state"] == rc.ERROR


def test_a_record_that_cannot_be_read_starts_the_count_again(state):
    state.write_text('{"starts_in_a_row": 2, "starts": [')
    assert rc.read_state(state) is None
    assert cycle(Tmux(there=False, stays=False), state)["state"] == rc.STARTED


# ── the health check ─────────────────────────────────────────────────────────


def _held(path: Path, **fields) -> None:
    path.write_text(json.dumps({"checked_at": NOW.isoformat(), "state": rc.UP, "detail": "the session is up", **fields}))


@pytest.mark.parametrize(
    "fields,minutes,status",
    [
        ({}, 3, "OK"),
        ({"state": rc.STARTED}, 3, "OK"),
        ({"state": rc.OFF}, 3, "OK"),
        ({"state": rc.FAILING, "detail": "the session does not stay up"}, 3, "WARNING"),
        ({"state": rc.NO_TMUX, "detail": "tmux is not installed"}, 3, "WARNING"),
        ({"state": rc.ERROR, "detail": "tmux could not be asked"}, 3, "WARNING"),
        ({}, 45, "WARNING"),  # the keeper itself stopped looking
        ({"checked_at": "yesterday"}, 3, "WARNING"),
    ],
)
def test_the_health_check_names_a_session_that_is_gone_and_a_keeper_that_stopped(state, fields, minutes, status):
    _held(state, **fields)
    found = hc.check_remote_control(now=NOW + timedelta(minutes=minutes), state_path=state)
    assert found["status"] == status
    if minutes > 30:
        assert "45 min" in found["detail"] and "every five minutes" in found["detail"]


def test_a_machine_where_the_keeper_never_ran_is_not_a_warning(state):
    assert hc.check_remote_control(now=NOW, state_path=state)["status"] == "OK"
