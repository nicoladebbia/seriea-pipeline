"""Does a long-running process still run the code that is on disk?

launchd keeps three processes alive for days: the dashboard, the live loop and
the Telegram bot. A scheduled job reads the code at every run; a service reads
it once, when it starts. A fix on disk had not landed in one of them until
somebody remembered to restart it, and nothing said so: the live loop went on
asking Sofascore for a match's events after the fix that stopped it
(2026-12-05), the dashboard went on serving the gate tiers and the risk limits
it had first read (2026-12-06).

So each service asks ``report(name)`` about once a minute: the modules of this
repository it has loaded whose file changed after the process began. When that
list is not empty and the service has nothing in hand, it ends, and launchd
(KeepAlive) starts it again on the code on disk. A service somebody started by
hand in a terminal is not launchd's to restart and only says so
(``restarts_by_itself``).

Ending is asked of ``ending(name, behind)``, which says no four times: the
files changed a moment ago and may still be being written (a formatter pass, a
checkout); one of them holds a change git has not been given (work in hand: on
2026-12-06 the bot was started on the first file of an edit of three, ten
minutes before the third was saved, and crashed on a name the first no longer
had; a tree that imports is not a tree that is finished, and the commit is the
one mark of "finished" this repository has); the code on disk does not import,
so the process that launchd would start could not (it is tried in a
subprocess: a service on old code is better than no service); or the process
before this one ended for these very files and is behind them all the same.

What each service found is kept in ``data/monitoring/service_code/<name>.json``
and read by ``health_check.check_services_run_the_code_on_disk``: a service
that stays behind (it never found an idle minute, the code on disk does not
import) or that has stopped saying anything is named there. A wait is a state
with a clock.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from config.settings import DATA_DIR, atomic_write_json

ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = DATA_DIR / "monitoring" / "service_code"
JOB_PREFIX = "com.seriea-pipeline."
# launchd job -> what the health check calls it
SERVICES = {
    "web-dashboard": "the dashboard",
    "live-loop": "the live loop",
    "telegram-bot": "the Telegram bot",
}
CHECK_EVERY_S = 60
SETTLE_S = 90               # a file changed this recently may still be being written
IMPORT_CHECK_TIMEOUT_S = 180
IMPORT_RECHECK_S = 600      # code that did not import is tried again this often, and when its files change

# what ``ending`` answers
END = "end"
SETTLING = "settling"       # the files changed under SETTLE_S ago
UNCOMMITTED = "uncommitted" # one of the files holds a change that is not committed
BROKEN = "broken"           # the code on disk does not import
NOT_CURED = "not_cured"     # the process before this one ended for these very files

_LOADED_AT = time.time()
_started_at: float | None = None


def _elapsed_seconds(etime: str) -> float | None:
    """``ps -o etime=``: ``[[dd-]hh:]mm:ss``. None for anything else."""
    text = etime.strip()
    days = 0
    if "-" in text:
        head, text = text.split("-", 1)
        if not head.isdigit():
            return None
        days = int(head)
    parts = text.split(":")
    if not 2 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        return None
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    return float(days * 86400 + seconds)


def process_started_at() -> float:
    """When this process began, from the process table.

    Not "when this module was loaded": a service imports for some seconds
    before it gets here, and a file rewritten in those seconds (the formatter
    that runs after an edit, a checkout) is newer than what the process read.
    The process table cannot be asked on every machine; the fallback is the
    load time of this module, which every service imports at its top.
    """
    global _started_at
    if _started_at is None:
        elapsed = None
        try:
            out = subprocess.run(
                ["/bin/ps", "-o", "etime=", "-p", str(os.getpid())],  # noqa: S603
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if out.returncode == 0:
                elapsed = _elapsed_seconds(out.stdout)
        except (OSError, subprocess.SubprocessError):
            elapsed = None
        # etime is whole seconds: one more, so a file written in the second the
        # process began counts as newer than it
        _started_at = min(_LOADED_AT, time.time() - elapsed - 1.0) if elapsed is not None else _LOADED_AT
    return _started_at


def changed_since(started_at: float, *, now: float | None = None, modules=None, root: Path | None = None) -> list[str]:
    """The repository's own modules among ``modules`` (default: everything this
    process has loaded) whose file is newer than ``started_at`` or is gone.

    A module loaded lazily after an edit is the NEW code beside the old code of
    everything loaded before it: it is on the list too, the process is a mix.
    A file dated in the future says nothing yet (a clock that was wrong when it
    was written); it is named once the clock passes it. Counting it now would
    restart the service every minute until then.
    """
    now = time.time() if now is None else now
    root = (root or ROOT).resolve()
    changed = set()
    for module in list((sys.modules if modules is None else modules).values()):
        file = getattr(module, "__file__", None)
        if not isinstance(file, str) or not file.endswith(".py"):
            continue
        try:
            rel = Path(file).resolve().relative_to(root)
        except (OSError, ValueError):
            continue
        if rel.parts[0] in (".venv", "venv", "node_modules"):
            continue  # the interpreter's packages live inside the repository
        try:
            mtime = Path(file).stat().st_mtime
        except OSError:
            changed.add(str(rel))  # deleted or moved since it was loaded
            continue
        if started_at < mtime <= now:
            changed.add(str(rel))
    return sorted(changed)


def restarts_by_itself() -> bool:
    """True when launchd runs this process as one of the pipeline's jobs: it is
    started again when it ends. launchd puts the job's label in the
    environment; a process started from a terminal carries the terminal's."""
    return os.environ.get("XPC_SERVICE_NAME", "").startswith(JOB_PREFIX)


def state_path(name: str) -> Path:
    return STATE_DIR / f"{name}.json"


def read_state(name: str) -> dict | None:
    """What the service last said, or None (never said anything, or a file that
    cannot be read: the health check treats both as silence)."""
    try:
        data = json.loads(state_path(name).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def report(name: str, *, now: float | None = None, started_at: float | None = None, modules=None) -> list[str]:
    """What ``changed_since`` finds for this process, kept for the health check.

    ``behind_since`` is when THIS process first found itself behind: the clock
    the health check reads. A file that cannot be written is not a reason to
    stop a service (the list is still returned)."""
    now = time.time() if now is None else now
    started = process_started_at() if started_at is None else started_at
    behind = changed_since(started, now=now, modules=modules)
    before = read_state(name) or {}
    same_process = before.get("pid") == os.getpid() and before.get("started_at") == round(started, 1)
    since = (before.get("behind_since") if same_process and before.get("behind") else None) or now
    state = {
        "service": name,
        "pid": os.getpid(),
        "started_at": round(started, 1),
        "checked_at": round(now, 1),
        "behind": behind,
        "behind_since": round(float(since), 1) if behind else None,
        "restarts_by_itself": restarts_by_itself(),
        # what the last process to end itself ended for (ending): kept across starts
        "ended": before.get("ended") if isinstance(before.get("ended"), dict) else None,
        "not_cured": bool(behind) and bool(before.get("not_cured")) and same_process,
        "import_error": (before.get("import_error")
                         if behind and same_process and isinstance(before.get("import_error"), dict) else None),
        "uncommitted": (before.get("uncommitted")
                        if behind and same_process and isinstance(before.get("uncommitted"), list) else None),
    }
    _write_state(name, state)
    return behind


def _write_state(name: str, state: dict) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_json(state_path(name), state, indent=None)
    except OSError:
        pass


def _stamps(files: list[str], root: Path | None = None) -> dict[str, float | None]:
    """{file: its modification time now, None when it is gone}."""
    stamps: dict[str, float | None] = {}
    for file in files:
        try:
            stamps[file] = round((root or ROOT).joinpath(file).stat().st_mtime, 3)
        except OSError:
            stamps[file] = None
    return stamps


def modules_to_import(modules=None, root: Path | None = None) -> list[str]:
    """What the process launchd would start has to be able to import: every
    module of the repository this process has loaded whose file is still
    there (a module deleted with its last import is not asked for; one loaded
    inside a function is, the entry module alone would not reach it).

    Named by its path under the repository, not by its key in ``sys.modules``:
    the module a process was started as is there as ``__main__`` (and, once
    anything has touched multiprocessing, as ``__mp_main__`` too), names no
    new interpreter can import. ``web/app.py`` is ``web.app`` whatever this
    process calls it. The first version asked for the keys and the dashboard
    could never end: "No module named '__mp_main__'"."""
    root = (root or ROOT).resolve()
    names = set()
    for module in list((sys.modules if modules is None else modules).values()):
        file = getattr(module, "__file__", None)
        if not isinstance(file, str) or not file.endswith(".py"):
            continue
        try:
            rel = Path(file).resolve().relative_to(root)
        except (OSError, ValueError):
            continue
        if rel.parts[0] in (".venv", "venv", "node_modules") or not Path(file).exists():
            continue
        parts = rel.with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts and all(part.isidentifier() for part in parts):
            names.add(".".join(parts))
    return sorted(names)


IMPORT_CHECK_ENV = "SERVICE_CODE_IMPORT_CHECK"


def import_check_only() -> bool:
    """True in the interpreter ``import_error`` starts. It is asked one thing,
    whether the code imports: a module that starts work when it is loaded (the
    dashboard's market-analysis thread) asks this first."""
    return bool(os.environ.get(IMPORT_CHECK_ENV))


_IMPORT_ALL = "import importlib, sys\nfor name in sys.argv[1:]:\n    importlib.import_module(name)\n"


def import_error(names: list[str] | None = None, *, root: Path | None = None,
                 timeout: float = IMPORT_CHECK_TIMEOUT_S) -> str | None:
    """None when a new interpreter imports ``names`` from the code on disk, or
    the last line of what it said. A check that cannot be made (it does not
    finish, the interpreter cannot be started) is an error too: the question is
    whether a new process would come up, and nothing says it would."""
    root = (root or ROOT).resolve()
    names = modules_to_import(root=root) if names is None else names
    if not names:
        return None
    env = {k: v for k, v in os.environ.items() if k != "XPC_SERVICE_NAME"}    # the child is nobody's job
    env["PYTHONPATH"] = os.pathsep.join(x for x in (str(root), env.get("PYTHONPATH", "")) if x)
    env[IMPORT_CHECK_ENV] = "1"
    try:
        out = subprocess.run(
            [sys.executable, "-c", _IMPORT_ALL, *names],  # noqa: S603
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"the import check did not finish in {int(timeout)}s"
    except OSError as e:
        return f"the import check could not be run: {e}"
    if out.returncode == 0:
        return None
    lines = [line for line in (out.stderr or "").strip().splitlines() if line.strip()]
    return (lines[-1].strip() if lines else f"the import check ended with exit code {out.returncode}")[-300:]


def uncommitted(files: list[str], root: Path | None = None) -> list[str] | None:
    """Those of ``files`` that hold a change git has not been given: edited,
    staged, new, deleted. None when git cannot be asked (no git, not a
    repository, no answer): the question is then left to the other checks, a
    machine without git must not keep its services on old code for ever."""
    if not files:
        return []
    root = (root or ROOT).resolve()
    try:
        out = subprocess.run(
            # no optional locks: a look from a background process must never
            # stand in the way of the commit somebody is making
            ["git", "--no-optional-locks", "-C", str(root), "status", "--porcelain",  # noqa: S603, S607
             "--untracked-files=all", "--", *files],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    changed = set()
    for line in out.stdout.splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if path:
            changed.add(path)
    return sorted(changed)


def ending(name: str, behind: list[str], *, now: float | None = None, imports=None, pending=None) -> str:
    """Asked by a service about to end itself for ``behind``. END, and the
    ending is put on file; or the reason it stays up for now:

    SETTLING     one of the files changed under SETTLE_S ago: a formatter pass
                 after an edit, a checkout. Asked again in a minute, nothing
                 is said.
    UNCOMMITTED  one of the files holds a change that is not committed
                 (``uncommitted``): somebody is working on it. The service
                 ends the minute the change is committed.
    NOT_CURED    the process BEFORE this one ended for these very files as
                 they still are. A restart did not cure that (a module whose
                 file never existed, a start time that was misread), and
                 ending again would start the service once a minute for ever.
    BROKEN       the code on disk does not import (``import_error``): the
                 process launchd would start could not, and would be started
                 once a minute until somebody mends the file. Tried again when
                 the files change, and every IMPORT_RECHECK_S (the cure may be
                 a file this process never loaded).

    The health check names the last three (``uncommitted`` after a day)."""
    now = time.time() if now is None else now
    state = read_state(name) or {}
    stamps = _stamps(behind)
    newest = max((stamp for stamp in stamps.values() if stamp is not None), default=None)
    if newest is not None and now - newest < SETTLE_S:
        return SETTLING
    before = json.dumps(state, sort_keys=True)

    def answer(verdict: str) -> str:
        if json.dumps(state, sort_keys=True) != before:
            _write_state(name, state)
        return verdict

    in_hand = (pending or uncommitted)(behind) or None
    state["uncommitted"] = in_hand
    if in_hand:
        return answer(UNCOMMITTED)
    ended: dict = state["ended"] if isinstance(state.get("ended"), dict) else {}
    last: dict = ended["for"] if isinstance(ended.get("for"), dict) else {}
    again = bool(stamps) and ended.get("pid") != os.getpid() and all(
        file in last and last[file] == stamp for file, stamp in stamps.items())
    if again:
        state["not_cured"] = True
        return answer(NOT_CURED)
    broken = state.get("import_error") if isinstance(state.get("import_error"), dict) else None
    if broken and broken.get("for") == stamps and 0 <= now - float(broken.get("at") or 0) < IMPORT_RECHECK_S:
        return answer(BROKEN)
    error = (imports or import_error)()
    if error:
        state["import_error"] = {"at": round(now, 1), "for": stamps, "error": str(error)}
        return answer(BROKEN)
    state["import_error"] = None
    state["ended"] = {"at": round(now, 1), "pid": os.getpid(), "for": stamps}
    state["not_cured"] = False
    return answer(END)


def why_it_stays(name: str, verdict: str) -> str:
    """The end of a log line for a service that is behind and does not end."""
    state = read_state(name) or {}
    if verdict == UNCOMMITTED:
        files = named([str(f) for f in (state.get("uncommitted") or [])]) or "a change"
        return f"{files} is not committed: it ends by itself once the change is (or restart it by hand)"
    if verdict == BROKEN:
        error = (state.get("import_error") or {}).get("error") or "no reason on file"
        return f"the code on disk does not import ({error}): it stays up on the code it loaded"
    if verdict == NOT_CURED:
        return "a restart did not cure it: it stays up"
    return "its files changed a moment ago: it ends once they are still"


def said_how(verdict: str) -> int | None:
    """The level of a service's log line for staying up, None for none: files
    still being written are a wait of a minute, work in hand is not a fault."""
    import logging

    return {SETTLING: None, UNCOMMITTED: logging.INFO}.get(verdict, logging.WARNING)


def named(files: list[str], limit: int = 4) -> str:
    """A list of files for a log line: the first few and a count of the rest."""
    shown = ", ".join(files[:limit])
    return shown if len(files) <= limit else f"{shown} and {len(files) - limit} more"


# ---------------------------------------------------------------------------
# Work in hand
# ---------------------------------------------------------------------------
# A service ends for new code only with nothing in hand. A loop knows that by
# where it stands (between two polls); a web server does not, so whatever a
# restart would cut is counted here while it lasts: a request, an answer that
# is still being streamed, a job running on a thread of the process.

_in_hand = 0
_in_hand_lock = threading.Lock()


def begin() -> None:
    global _in_hand
    with _in_hand_lock:
        _in_hand += 1


def end() -> None:
    global _in_hand
    with _in_hand_lock:
        _in_hand = max(0, _in_hand - 1)


@contextmanager
def in_hand():
    begin()
    try:
        yield
    finally:
        end()


def anything_in_hand() -> bool:
    with _in_hand_lock:
        return _in_hand > 0


class holding:
    """A streamed answer is in hand from the moment it is handed to the server
    until its last piece is sent (or the reader goes away): the request that
    started it ends long before. A generator would begin to count only at its
    first piece, after the request was already let go: a restart could fall in
    between and the answer was never sent."""

    def __init__(self, stream):
        self._stream = iter(stream)
        self._held = True
        begin()

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._stream)
        except BaseException:   # the last piece (StopIteration) or a stream that broke
            self._let_go()
            raise

    def _let_go(self) -> None:
        if self._held:
            self._held = False
            end()

    def close(self) -> None:
        """The server calls this when the answer is sent or the reader left."""
        self._let_go()
        close = getattr(self._stream, "close", None)
        if close is not None:
            close()

    def __del__(self):   # an answer nobody ever sent or closed is not held for ever
        self._let_go()


# A web server has one more gap: a request that arrives after the last look
# found nothing in hand and before the process is gone. ``close_if_idle``
# takes that look and shuts the door in one step; a request that finds the
# door shut is refused (the caller answers 503) and asked again of the next
# process a moment later.

_closing = False


def close_if_idle() -> bool:
    """True, and the process is closing, when nothing is in hand."""
    global _closing
    with _in_hand_lock:
        if _in_hand > 0:
            return False
        _closing = True
        return True


def closing() -> bool:
    """True once ``close_if_idle`` has shut the door: a long-lived answer that
    is not counted in hand (a live stream) ends at its next look, and its
    reader reconnects to the next process."""
    return _closing


def begin_unless_closing() -> bool:
    """Count one piece of work in hand; False (and nothing counted) when the
    process is already closing."""
    global _in_hand
    with _in_hand_lock:
        if _closing:
            return False
        _in_hand += 1
        return True
