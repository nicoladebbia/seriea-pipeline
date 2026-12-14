"""Tests for the Remote Control keeper (scripts.pipeline.remote_control) and
its health check.

The keeper is what keeps a Claude session of this project reachable when the
owner is elsewhere. What must hold:

* with the session up a cycle asks tmux one question and starts nothing,
* a missing session is started once, in the project's folder, by the user's
  login shell, on a tmux server of the keeper's own (``-L seriea-rc``: the
  program in a new session gets the SERVER's environment, and the user's
  default server holds whatever it was started with), with an environment that
  carries nothing of the job's own (``PYTHONPATH`` = the production checkout
  would follow every session),
* a session whose program has ended (every pane dead) is not up: it is ended
  and started again in the same cycle, counted like any other start,
* a session that has to be started cycle after cycle is ``failing`` and the
  health report says so; one good look resets the count,
* what the session's program prints is kept, and a session that does not stay
  up is reported in the program's own last words, not with a guess,
* switched off, it starts nothing; with no tmux it says so,
* the health check also names a keeper that stopped looking.

Most tests use a stand-in for tmux. Two start the real one, on a throwaway
socket of their own (never the default server), with a stand-in program in the
place of Claude, and kill that server when they end.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from scripts.pipeline import health_check as hc
from scripts.pipeline import remote_control as rc

NOW = datetime(2026, 12, 15, 8, 0, tzinfo=UTC)
TMUX = "/opt/homebrew/bin/tmux"


class Tmux:
    """A stand-in for tmux: says whether the session is there, records calls.

    ``stays`` False: the program ends at once and takes the session with it
    (tmux's default). ``dead_on_exit``: it ends but tmux keeps the pane
    (``remain-on-exit``): the session is there, every pane dead."""

    def __init__(
        self,
        there: bool = False,
        stays: bool = True,
        refuses: str = "",
        dead: bool = False,
        dead_on_exit: bool = False,
        kill_refuses: str = "",
        panes_fail: bool = False,
    ) -> None:
        self.there, self.stays, self.refuses = there, stays, refuses
        self.dead, self.dead_on_exit, self.kill_refuses, self.panes_fail = dead, dead_on_exit, kill_refuses, panes_fail
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, argv, **kwargs):  # noqa: ANN001, ANN003, ANN204
        self.calls.append((list(argv), kwargs))
        verb = argv[3]  # [tmux, "-L", socket, verb, ...]
        if verb == "has-session":
            return subprocess.CompletedProcess(argv, 0 if self.there else 1, "", "")
        if verb == "list-panes":
            if self.panes_fail:
                return subprocess.CompletedProcess(argv, 1, "", "can't find session")
            return subprocess.CompletedProcess(argv, 0, "1\n" if self.dead else "0\n", "")
        if verb == "kill-session":
            if self.kill_refuses:
                return subprocess.CompletedProcess(argv, 1, "", self.kill_refuses)
            self.there = self.dead = False
            return subprocess.CompletedProcess(argv, 0, "", "")
        if self.refuses:
            return subprocess.CompletedProcess(argv, 1, "", self.refuses)
        self.there = self.stays or self.dead_on_exit
        self.dead = self.dead_on_exit
        return subprocess.CompletedProcess(argv, 0, "", "")

    @property
    def starts(self) -> list[tuple[list[str], dict]]:
        return [c for c in self.calls if c[0][3] == "new-session"]

    @property
    def verbs(self) -> list[str]:
        return [c[0][3] for c in self.calls]


@pytest.fixture
def state(tmp_path) -> Path:
    return tmp_path / "remote_control.json"


@pytest.fixture(autouse=True)
def words(tmp_path, monkeypatch) -> Path:
    """The session's log, never the repo's ``logs/``."""
    log = tmp_path / "logs" / "remote-control-session.log"
    monkeypatch.setattr(rc, "SESSION_LOG", log)
    return log


def cycle(tmux: Tmux, state: Path, now: datetime = NOW, **kwargs) -> dict:
    return rc.run_cycle(now=now, run=tmux, tmux=TMUX, state_path=state, switch=kwargs.pop("switch", ""), **kwargs)


def test_with_the_session_up_nothing_is_started(state):
    tmux = Tmux(there=True)
    found = cycle(tmux, state)
    assert found["state"] == rc.UP and not tmux.starts
    # the keeper's own server, and the exact name, not a prefix
    assert tmux.calls[0][0] == [TMUX, "-L", "seriea-rc", "has-session", "-t", f"={rc.SESSION}"]
    assert tmux.calls[1][0] == [TMUX, "-L", "seriea-rc", "list-panes", "-t", f"={rc.SESSION}:", "-F", "#{pane_dead}"]
    assert json.loads(state.read_text())["checked_at"] == NOW.isoformat()


def test_a_missing_session_is_started_once_in_the_project_by_the_login_shell(state):
    tmux = Tmux(there=False)
    found = cycle(tmux, state)
    assert found["state"] == rc.STARTED and found["starts"] == [NOW.isoformat()]
    ((argv, kwargs),) = tmux.starts
    assert argv[:9] == [TMUX, "-L", rc.SOCKET, "new-session", "-d", "-s", rc.SESSION, "-c", str(rc.REPO_ROOT)]
    assert argv[9] == "zsh -lic 'exec claude remote-control --name '\"'\"'SerieAI (Mac mini)'\"'\"' --spawn same-dir'"
    # and, in the same call, what the program prints is piped into the session's log
    assert argv[10:] == [";", "pipe-pane", "-t", f"={rc.SESSION}:", "-o", f"cat >> {rc.SESSION_LOG}"]
    # the next look finds it and starts nothing more
    assert cycle(tmux, state, NOW + timedelta(minutes=5))["state"] == rc.UP and len(tmux.starts) == 1


def test_the_session_gets_none_of_the_jobs_own_environment(state, monkeypatch):
    """The cleaned environment is the tmux CLIENT's; it reaches the program only
    because the keeper starts the server too, on a socket nobody else uses. Both
    halves are asserted: every call carries the socket and the cleaned
    environment (the real thing is the next two tests)."""
    monkeypatch.setenv("PYTHONPATH", "/Users/somebody/dev/seriea-pipeline")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-for-the-session")
    monkeypatch.setenv("HOME", "/Users/somebody")
    tmux = Tmux(there=False)
    cycle(tmux, state)
    assert tmux.verbs == ["has-session", "new-session"]
    for argv, kwargs in tmux.calls:
        assert argv[1:3] == ["-L", "seriea-rc"], f"a call on the default server: {argv}"
        env = kwargs["env"]
        assert "PYTHONPATH" not in env and "ANTHROPIC_API_KEY" not in env
        assert env["HOME"] == "/Users/somebody" and env["PATH"] == rc.SESSION_PATH and env["SHELL"] == "/bin/zsh"


def test_every_tmux_call_of_the_keeper_names_its_own_server(state):
    """Whatever the cycle does (look, end a dead session, start), it is on the
    keeper's socket: a call without ``-L`` would reach the user's own sessions."""
    for tmux in (
        Tmux(there=True),
        Tmux(there=False),
        Tmux(there=True, dead=True),
        Tmux(there=True, dead=True, panes_fail=True),
    ):
        cycle(tmux, state)
        assert tmux.calls
        for argv, _ in tmux.calls:
            assert argv[:3] == [TMUX, "-L", rc.SOCKET], argv
    assert rc.SOCKET == "seriea-rc" and rc.SOCKET != "default"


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


def test_a_session_whose_program_has_ended_is_ended_and_started_again_in_the_same_cycle(state):
    """has-session succeeds on a session whose pane is dead (remain-on-exit):
    that is not a session that is up."""
    tmux = Tmux(there=True, dead=True)
    found = cycle(tmux, state)
    assert tmux.verbs == ["has-session", "list-panes", "kill-session", "new-session"]
    assert tmux.calls[2][0] == [TMUX, "-L", rc.SOCKET, "kill-session", "-t", f"={rc.SESSION}"]
    assert found["state"] == rc.STARTED and "dead pane" in found["detail"]
    assert found["starts"] == [NOW.isoformat()] and found["starts_in_a_row"] == 1
    # the new session has a live pane: the next look is a quiet one
    assert cycle(tmux, state, NOW + timedelta(minutes=5))["state"] == rc.UP and len(tmux.starts) == 1


def test_a_dead_pane_is_not_judged_by_the_name_of_the_program_in_it(state):
    """pane_current_command reads `zsh` for the wrapper and a version string for
    the binary: the only question is whether the pane is dead."""
    tmux = Tmux(there=True)
    cycle(tmux, state)
    (panes,) = [argv for argv, _ in tmux.calls if argv[3] == "list-panes"]
    assert panes[-1] == "#{pane_dead}" and "pane_current_command" not in " ".join(panes)


def test_sessions_that_die_again_and_again_are_failing_whether_tmux_drops_them_or_keeps_the_pane(state):
    tmux = Tmux(there=False, dead_on_exit=True)  # the program ends at once and the pane stays
    seen = [cycle(tmux, state, NOW + timedelta(minutes=5 * k))["state"] for k in range(4)]
    assert seen == [rc.STARTED, rc.STARTED, rc.FAILING, rc.FAILING] and len(tmux.starts) == 4
    assert tmux.verbs.count("kill-session") == 3  # the first start found no session to end
    held = json.loads(state.read_text())
    assert held["starts_in_a_row"] == 4 and "tmux -L seriea-rc attach -t claude-rc" in held["detail"]
    tmux.dead_on_exit, tmux.dead = False, False  # one good look resets the count
    assert cycle(tmux, state, NOW + timedelta(minutes=20))["starts_in_a_row"] == 0


def test_a_session_that_cannot_be_ended_is_an_error_and_nothing_is_started_over_it(state):
    tmux = Tmux(there=True, dead=True, kill_refuses="server exited unexpectedly")
    found = cycle(tmux, state)
    assert found["state"] == rc.ERROR and "server exited unexpectedly" in found["detail"]
    assert not tmux.starts and found["starts"] == []


def test_a_session_that_vanished_between_the_two_questions_is_started(state):
    tmux = Tmux(there=True, panes_fail=True)  # has-session said yes, list-panes finds nothing
    found = cycle(tmux, state)
    assert found["state"] == rc.STARTED and tmux.verbs == ["has-session", "list-panes", "new-session"]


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
    path.write_text(
        json.dumps({"checked_at": NOW.isoformat(), "state": rc.UP, "detail": "the session is up", **fields})
    )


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


def test_a_warning_says_how_to_look_at_the_session_on_the_keepers_own_server(state):
    for fields, minutes in (({"state": rc.ERROR, "detail": "tmux could not be asked"}, 3), ({}, 45)):
        _held(state, **fields)
        found = hc.check_remote_control(now=NOW + timedelta(minutes=minutes), state_path=state)
        assert found["status"] == "WARNING"
        assert "tmux -L seriea-rc attach -t claude-rc" in found["detail"]
    _held(state, state=rc.FAILING, detail=f"the session does not stay up. {rc.look_hint()}")
    said = hc.check_remote_control(now=NOW, state_path=state)["detail"]
    assert said.count("tmux -L seriea-rc attach") == 1  # the keeper's own sentence is not repeated


def test_a_machine_where_the_keeper_never_ran_is_not_a_warning(state):
    assert hc.check_remote_control(now=NOW, state_path=state)["status"] == "OK"


# ── the real tmux, on a socket of its own ────────────────────────────────────


@pytest.fixture
def private_server(tmp_path, monkeypatch):
    """The keeper pointed at a throwaway socket, a stand-in for Claude, and a
    HOME with no tmux configuration. Never the default server: the socket name
    is this test's own, and the server is killed (and its socket removed) at the
    end, whatever happened."""
    tmux = rc.find_tmux()
    if not tmux:
        pytest.skip("tmux is not installed")
    socket = f"seriea-rc-test-{os.getpid()}"
    assert socket != "default"
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))  # no ~/.tmux.conf of the person running the suite
    monkeypatch.setattr(rc, "SOCKET", socket)
    env = rc.session_env()

    def tmux_here(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(rc.tmux_call(tmux, *args), capture_output=True, text=True, timeout=20, env=env)

    try:
        yield tmux, tmux_here
    finally:
        where = tmux_here("display-message", "-p", "#{socket_path}").stdout.strip()  # asked of OUR server only
        tmux_here("kill-server")
        if where.endswith(f"/{socket}"):
            Path(where).unlink(missing_ok=True)
        # a server whose last session has ended is gone and answers nothing, and its socket file stays:
        # tmux keeps its sockets in <TMUX_TMPDIR or /tmp>/tmux-<uid>/ (the cleaned environment names no TMUX_TMPDIR)
        (Path("/tmp") / f"tmux-{os.getuid()}" / socket).unlink(missing_ok=True)  # noqa: S108 - tmux's own socket folder


def _stand_in(monkeypatch, command: str) -> None:
    real = rc.start_command
    monkeypatch.setattr(
        rc, "start_command", lambda tmux, repo=rc.REPO_ROOT, log=None: real(tmux, repo, command=command, log=log)
    )


def _wait(until, seconds: float = 10.0) -> bool:  # noqa: ANN001
    stop = time.monotonic() + seconds
    while time.monotonic() < stop:
        if until():
            return True
        time.sleep(0.1)
    return False


def test_with_a_real_tmux_neither_the_jobs_environment_nor_a_default_server_reaches_the_program(
    private_server, tmp_path, monkeypatch, state
):
    """The claim of ``session_env``: the program a new session runs sees none of
    the job's variables. It holds only because the keeper starts the server too
    (a new session gets the SERVER's environment, not the client's)."""
    tmux, tmux_here = private_server
    seen = tmp_path / "environment.txt"
    _stand_in(monkeypatch, f"/bin/sh -c 'env > {seen}; sleep 30'")
    monkeypatch.setenv("PYTHONPATH", "/Users/somebody/dev/seriea-pipeline")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-for-the-session")

    found = rc.run_cycle(now=NOW, tmux=tmux, state_path=state, switch="")

    assert found["state"] == rc.STARTED, found
    assert _wait(lambda: seen.exists() and seen.read_text().strip()), "the program in the session never ran"
    names = {line.partition("=")[0] for line in seen.read_text().splitlines()}
    assert not names & {"PYTHONPATH", "CLAUDECODE", "ANTHROPIC_API_KEY"}, names
    assert f"PATH={rc.SESSION_PATH}" in seen.read_text().splitlines()
    # the server's own (global) environment is the cleaned one too
    server_env = tmux_here("show-environment", "-g").stdout
    assert "PYTHONPATH" not in server_env and "CLAUDECODE" not in server_env
    # and the session is on the keeper's socket, found by exact name, running
    assert tmux_here("has-session", "-t", f"={rc.SESSION}").returncode == 0
    assert rc.run_cycle(now=NOW + timedelta(minutes=5), tmux=tmux, state_path=state, switch="")["state"] == rc.UP


def test_with_a_real_tmux_a_session_whose_program_ended_is_started_again_and_then_failing(
    private_server, monkeypatch, state
):
    tmux, tmux_here = private_server
    _stand_in(monkeypatch, "/bin/sh -c 'exit 3'")
    # tmux keeps the pane of a program that ended: has-session still says yes
    assert tmux_here("new-session", "-d", "-s", "decoy", "sleep 60").returncode == 0
    assert tmux_here("set-option", "-g", "remain-on-exit", "on").returncode == 0

    def pane_dead() -> bool:
        return tmux_here("list-panes", "-t", f"={rc.SESSION}:", "-F", "#{pane_dead}").stdout.split() == ["1"]

    states = []
    for k in range(3):
        states.append(rc.run_cycle(now=NOW + timedelta(minutes=5 * k), tmux=tmux, state_path=state, switch=""))
        assert _wait(pane_dead), "the stand-in program should have ended and left a dead pane"
        if k == 0:
            assert tmux_here("has-session", "-t", f"={rc.SESSION}").returncode == 0  # the session is still "there"
    assert [f["state"] for f in states] == [rc.STARTED, rc.STARTED, rc.FAILING]
    assert "dead pane" in states[1]["detail"] and states[2]["starts_in_a_row"] == 3
    assert tmux_here("has-session", "-t", "=decoy").returncode == 0  # nobody else's session was touched


# ── a session that does not stay up is reported in its program's own words ────

SERVED = "Error: This folder is already served by a terminal `claude remote-control` on this device. Stop it first."


def test_the_last_words_are_the_programs_error_line_in_plain_text(words):
    assert rc.last_words() == ""  # no log yet
    words.parent.mkdir(parents=True)
    words.write_bytes(b"")
    assert rc.last_words() == ""
    # as a terminal receives it: colours, a carriage return, a cleared line, the shell's goodbye after the error
    words.write_bytes(b"\x1b[2K\rStarting\x1b[0m\r\n\x04\x1b[0m\x1b[31m" + SERVED.encode() + b"\x1b[0m\r\n\x1b]0;title\x07[exited 69]\r\n")
    assert rc.last_words() == SERVED
    # with no error line it is the last line, cut to a card's length
    words.write_bytes(("Connected\n" + "x" * 900 + "\n").encode())
    assert rc.last_words() == "x" * rc.WORDS_MAX
    # bytes that are no text at all are not an exception
    words.write_bytes(b"\xff\xfe\x00\x1b[")
    assert isinstance(rc.last_words(), str)


def test_a_session_that_does_not_stay_up_is_reported_in_its_programs_own_words(state, words):
    """Found the first time the job ran on the mini: the session ended at once
    because a session started by hand still served the folder, and after three
    cycles the keeper said "the usual cause is that Claude is signed out"."""
    tmux = Tmux(there=False, stays=False)

    def dies_saying(text: str) -> None:  # what the pipe would have written while the program ran
        words.write_text(text)

    first = cycle(tmux, state)
    assert first["state"] == rc.STARTED and first["last_words"] == "" and "ended saying" not in first["detail"]
    assert words.read_bytes() == b""  # emptied for the program just started
    dies_saying(f"\x1b[31m{SERVED}\x1b[0m\n")
    second = cycle(tmux, state, NOW + timedelta(minutes=5))
    assert second["state"] == rc.STARTED and second["last_words"] == SERVED
    assert second["detail"].endswith(f"The one before ended saying: “{SERVED}”")
    assert words.read_bytes() == b""  # the next program's words are its own
    dies_saying(SERVED + "\n")
    third = cycle(tmux, state, NOW + timedelta(minutes=10))
    assert third["state"] == rc.FAILING and SERVED in third["detail"] and "signed out" not in third["detail"]
    verdict = hc.check_remote_control(now=NOW + timedelta(minutes=11), state_path=state)
    assert verdict["status"] == "WARNING" and SERVED in verdict["detail"] and rc.look_command() in verdict["detail"]
    # a program that printed nothing still gets the guess
    fourth = cycle(tmux, state, NOW + timedelta(minutes=15))
    assert fourth["state"] == rc.FAILING and "signed out" in fourth["detail"] and "printed nothing" in fourth["detail"]


def test_the_first_start_after_a_reboot_explains_nothing_and_a_long_lived_log_is_cut(state, words):
    words.parent.mkdir(parents=True)
    words.write_text("space to show QR code\n")  # the screen of the session the reboot ended
    tmux = Tmux(there=False)
    found = cycle(tmux, state)
    assert found["state"] == rc.STARTED and found["detail"] == "the session was not there and was started"
    assert found["last_words"] == "space to show QR code"
    # up for weeks, redrawing its screen into the log: emptied past the cap, left alone under it
    words.write_bytes(b"x" * 500)
    assert cycle(tmux, state, NOW + timedelta(minutes=5))["state"] == rc.UP and words.stat().st_size == 500
    words.write_bytes(b"x" * (rc.LOG_KEEP_BYTES + 1))
    assert cycle(tmux, state, NOW + timedelta(minutes=10))["state"] == rc.UP and words.stat().st_size == 0


def test_with_a_real_tmux_a_program_that_ends_at_once_has_still_said_why(private_server, monkeypatch, state, words):
    """The pipe is attached in the same tmux call that starts the session: a
    program that prints one line and ends is quoted at the next cycle."""
    tmux, _tmux_here = private_server
    _stand_in(monkeypatch, "/bin/sh -c 'printf \"\\033[31mError: this folder is already served\\033[0m\\n\"; exit 69'")
    states = []
    for k in range(3):
        states.append(rc.run_cycle(now=NOW + timedelta(minutes=5 * k), tmux=tmux, state_path=state, switch=""))
        assert states[-1]["state"] in (rc.STARTED, rc.FAILING), states[-1]
        assert _wait(lambda: "already served" in rc.last_words()), "the program's line never reached the log"
    assert [f["state"] for f in states] == [rc.STARTED, rc.STARTED, rc.FAILING]
    assert states[0]["last_words"] == ""
    for later in states[1:]:
        assert later["last_words"] == "Error: this folder is already served" and "already served" in later["detail"]
