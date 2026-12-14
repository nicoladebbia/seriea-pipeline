#!/usr/bin/env python3
"""Keep a Claude Code session of this project reachable from anywhere.

The code is written with Claude, and the machine that holds the data and runs
the system is this one. ``claude remote-control`` makes a session ON this
machine that is driven from claude.ai/code or the Claude mobile app: the same
checkout, the same data, the same tools as a session started at its keyboard.
It is a foreground program with a terminal, so it lives in a tmux session
(``SESSION``), and a tmux session does not survive a reboot or a crash of the
program inside it. This job (``com.seriea-pipeline.remote-control``, every five
minutes and at load) asks tmux whether the session is there and starts it when
it is not. It never ends a live session and never touches one a person started.

* The session lives on a tmux server of its own (``tmux -L SOCKET``), never on
  the user's default one. The cleaned environment below is only the tmux
  CLIENT's: the program a new session runs gets the SERVER's environment, and
  on this machine a default server is nearly always running with whatever it
  was started with. On its own socket the keeper starts the server itself,
  from the cleaned environment, and shares no session name with anybody. To
  look at the session: ``tmux -L seriea-rc attach -t claude-rc``.
* The session is started with an environment of its own, not launchd's: the
  job's ``PYTHONPATH`` is the production checkout, and a Claude session that
  inherited it would import production's modules from every worktree it works
  in. The command runs in the user's login shell, so the tools a session needs
  (git, gh, uv, node) are on its PATH as they are at the keyboard.
* A session that exists is not necessarily running: when the program inside it
  has ended and tmux keeps the pane (``remain-on-exit``), every pane is dead.
  That session is the keeper's own, so it is ended and started again in the same
  cycle, counted as a start like any other.
* A session that has to be started again and again is not up: three starts in
  a row (``FAILING_STARTS``) is ``failing``, and ``health_check.check_remote_control``
  says so with the usual cause (Claude is signed out on this machine: sign in
  once at its keyboard, or over SSH after ``security unlock-keychain``).
* ``REMOTE_CONTROL=off`` in ``.env`` turns the keeper off (it then starts
  nothing and says so). A session already running is left alone.
* An earlier version kept the session on the default server. Such a session is
  not seen any more: end it once with ``tmux kill-session -t =claude-rc``.

What a cycle found is ``data/monitoring/remote_control.json``.

    python -m scripts.pipeline.remote_control            # one cycle
    python -m scripts.pipeline.remote_control --status   # what the last cycle found
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from config.settings import DATA_DIR, atomic_write_json, env_value

log = logging.getLogger("remote_control")

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_PATH = DATA_DIR / "monitoring" / "remote_control.json"
#: The launchd job's short name (``com.seriea-pipeline.<JOB>``).
JOB = "remote-control"
#: The tmux session the program lives in, and the name the session list shows.
SESSION = "claude-rc"
#: The keeper's own tmux server (``tmux -L``): every tmux call goes to this socket.
SOCKET = "seriea-rc"
NAME = "SerieAI (Mac mini)"
#: This many cycles in a row that each had to start the session: it does not stay up.
FAILING_STARTS = 3
KEEP_STARTS = 10
TMUX_TIMEOUT_S = 20
TMUX_PLACES = ("/opt/homebrew/bin/tmux", "/usr/local/bin/tmux", "/usr/bin/tmux")
#: What the session is started with, and nothing of the job's own environment.
SESSION_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
PASSED_ON = ("HOME", "USER", "LOGNAME", "TMPDIR", "SSH_AUTH_SOCK", "LANG")

UP, STARTED, FAILING, NO_TMUX, OFF, ERROR = "up", "started", "failing", "no_tmux", "off", "error"

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def find_tmux() -> str | None:
    """tmux by its path: a launchd job's PATH is not a terminal's."""
    for place in TMUX_PLACES:
        if os.access(place, os.X_OK):
            return place
    return shutil.which("tmux")


def session_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The environment a session is started with: who the user is and where
    their files are, a plain PATH (the login shell adds the rest), and none of
    what launchd gave this job (``PYTHONPATH`` = the production checkout)."""
    source = os.environ if environ is None else environ
    env = {name: source[name] for name in PASSED_ON if source.get(name)}
    env.setdefault("LANG", "en_US.UTF-8")
    env.update({"PATH": SESSION_PATH, "SHELL": "/bin/zsh", "TERM": "xterm-256color"})
    return env


def tmux_call(tmux: str, *args: str) -> list[str]:
    """A tmux command line on the keeper's own server."""
    return [tmux, "-L", SOCKET, *args]


def look_command(tmux: str = "tmux") -> str:
    """What a person types to look at the session (the server holds no other)."""
    return f"{tmux} -L {SOCKET} attach -t {SESSION}"


def look_hint() -> str:
    """The sentence the keeper's and the health check's words end on."""
    return f"To look at the session: `{look_command()}`"


def start_command(tmux: str, repo: Path = REPO_ROOT, command: str | None = None) -> list[str]:
    """The tmux call that starts the session: detached, in the project's
    folder, the program run by the user's login shell (interactive, so the
    profile that puts claude on the PATH is read; tmux is its terminal).
    ``command`` is the shell command the session runs: Remote Control itself
    unless a test puts a stand-in there."""
    if command is None:
        program = f"exec claude remote-control --name {shlex.quote(NAME)} --spawn same-dir"
        command = f"zsh -lic {shlex.quote(program)}"
    return tmux_call(tmux, "new-session", "-d", "-s", SESSION, "-c", str(repo), command)


def read_state(path: Path | None = None) -> dict[str, Any] | None:
    """The last cycle's record, or None when there is none or it cannot be read
    (a cycle then starts its count again: the file is this job's own notes)."""
    try:
        held = json.loads((path or STATE_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return held if isinstance(held, dict) else None


def run_cycle(
    now: datetime | None = None,
    run: Runner = subprocess.run,
    tmux: str | None = None,
    state_path: Path | None = None,
    switch: str | None = None,
) -> dict[str, Any]:
    """One look at the session, one start when it is not there. Returns what
    was put on file: ``state`` up / started / failing / no_tmux / off / error."""
    now = now or datetime.now(UTC)
    path = state_path or STATE_PATH
    before = read_state(path) or {}
    in_a_row = int(before.get("starts_in_a_row") or 0)
    starts = [s for s in (before.get("starts") or []) if isinstance(s, str)]

    def put(state: str, detail: str, **more: Any) -> dict[str, Any]:
        record = {"checked_at": now.isoformat(), "state": state, "detail": detail, "session": SESSION, "name": NAME,
                  "starts_in_a_row": in_a_row, "starts": starts[-KEEP_STARTS:], **more}  # fmt: skip
        try:
            atomic_write_json(path, record)
        except OSError as exc:
            log.error("the keeper's record could not be written: %s", exc)
        return record

    asked = (env_value("REMOTE_CONTROL") if switch is None else switch).strip().lower()
    if asked in ("off", "0", "false", "no"):
        in_a_row = 0
        return put(OFF, "switched off (REMOTE_CONTROL=off in .env): nothing is started")

    tmux = tmux or find_tmux()
    if not tmux:
        return put(NO_TMUX, "tmux is not installed on this machine (brew install tmux)")

    env = session_env()

    def ask(*args: str) -> subprocess.CompletedProcess[str]:
        return run(tmux_call(tmux, *args), capture_output=True, text=True, timeout=TMUX_TIMEOUT_S, env=env)

    exact = f"={SESSION}"  # "=" makes tmux match the whole name, not a prefix
    try:
        there = ask("has-session", "-t", exact)
        ended = ""
        if there.returncode == 0:
            panes = ask("list-panes", "-t", f"{exact}:", "-F", "#{pane_dead}")
            if panes.returncode == 0 and "0" in panes.stdout.split():
                in_a_row = 0
                return put(UP, "the session is up")
            if panes.returncode == 0:
                # tmux keeps the pane of a program that ended (remain-on-exit): it is the
                # keeper's own session, and nothing in it is running.
                gone = ask("kill-session", "-t", exact)
                if gone.returncode != 0:
                    detail = (gone.stderr or gone.stdout or "").strip()[:200]
                    return put(ERROR, f"the session's program has ended and tmux would not end the session: {detail}")
                ended = "its program had ended (a dead pane): the session was ended and "
    except (OSError, subprocess.SubprocessError) as exc:
        return put(ERROR, f"tmux could not be asked: {type(exc).__name__}: {exc}")

    try:
        made = run(start_command(tmux), capture_output=True, text=True, timeout=TMUX_TIMEOUT_S, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return put(ERROR, f"the session could not be started: {type(exc).__name__}: {exc}")
    if made.returncode != 0:
        return put(ERROR, f"tmux refused to start the session: {(made.stderr or made.stdout or '').strip()[:200]}")
    in_a_row += 1
    starts.append(now.isoformat())
    if in_a_row >= FAILING_STARTS:
        log.warning("the Remote Control session was started %d cycles in a row: it does not stay up", in_a_row)
        return put(
            FAILING,
            f"the session does not stay up: started {in_a_row} cycles in a row. The usual cause is that Claude is "
            "signed out on this machine: run `claude` once at its keyboard (over SSH, after "
            f"`security unlock-keychain ~/Library/Keychains/login.keychain-db`). {look_hint()}",
        )
    log.info("the Remote Control session was not there: started")
    if ended:
        return put(STARTED, f"the session was there but {ended}started again")
    return put(STARTED, "the session was not there and was started")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Keep the project's Remote Control session up.")
    parser.add_argument("--status", action="store_true", help="print what the last cycle found, and do nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if args.status:
        held = read_state()
        print(
            f"{held.get('state')}: {held.get('detail')} ({held.get('checked_at')})" if held else "No cycle has run yet."
        )
        return 0
    found = run_cycle()
    print(f"{found['state']}: {found['detail']}")
    # Every state is this job working: the health report reads the file.
    return 0


if __name__ == "__main__":
    sys.exit(main())
