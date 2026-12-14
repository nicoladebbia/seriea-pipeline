#!/usr/bin/env python3
"""A push to ``origin/main`` reaches this machine by itself, once its tests pass here.

The pipeline runs on one always-on Mac: launchd jobs that read the code at
every run, and three services that end themselves when a COMMIT changes a
module they loaded (``scripts/utils/service_code.py``: the commit is the
deploy). The code is written on another machine and pushed to GitHub. This job
(``com.seriea-pipeline.code-sync``, every five minutes) is how the push gets
here, and the one rule is that production never sees a commit its own test
suite has not passed ON THIS MACHINE:

1. ``git fetch origin main``. A fetch that fails is put on file with the time
   it began to fail; nothing else is done on what the machine last knew.
2. Nothing to do when ``origin/main`` is HEAD or behind it.
3. It acts only on a checkout that is on ``main`` with no uncommitted change
   to a tracked file. Any other branch, a detached HEAD or work in hand is
   ``held``: a session working in this checkout is never switched away from,
   stashed or written over. ``main`` with commits of its own that
   ``origin/main`` lacks is ``diverged``: never forced, never rebased, never
   pushed.
4. The CANDIDATE is tested before production sees it: a temporary worktree at
   ``.claude/worktrees/code-sync-<sha>`` detached at the fetched commit, and
   the suite run there with the production interpreter. The child gets an
   environment of its own (no credential of this machine, ``PYTHONPATH`` = the
   worktree). The interpreter's editable install points at the production
   checkout, and a suite that imported THOSE modules would test the code
   already running: a start-up hook (`write_site_hook`) takes that install off
   the import path of the suite and of every process it starts, and before the
   suite starts the interpreter is asked, in that same environment, where it
   would import every top-level package from and whether a module the push
   deletes can still be found (`imported_from_elsewhere`). When
   ``pyproject.toml`` differs, the suite runs in a throwaway environment that
   is production's packages plus what the candidate's ``pyproject.toml`` asks
   for, and exactly that set is installed in production before the merge.
5. Passed: the checkout is looked at again (still ``main``, still clean, HEAD
   still the commit the cycle began from: somebody may have committed during
   the run) and ``git merge --ff-only <the tested commit>`` is all that is
   done to it. From the first package installed in production to the verdict
   on file the cycle cannot be interrupted (`_Stop`): a stop asked for then is
   obeyed after. Failed, or not finished in ``TEST_TIMEOUT_S``: production is
   untouched and the commit is remembered, so that it is not tested again
   every five minutes; a newer push is a new candidate.

The temporary worktree is removed in a ``finally``; one left by a killed run
is removed at the start of the next cycle. One cycle at a time (``flock``).

What a cycle found is ``data/pipeline/code_sync_state.json``
(``health_check.check_code_sync`` reads it). Two cards go out, each once: "New
code is live" (held back in the quiet hours, sent when they end) and "A code
change was NOT applied". A held or diverged checkout sends nothing by itself:
the health report says it.

    python -m scripts.pipeline.code_sync            # one cycle
    python -m scripts.pipeline.code_sync --status   # what the last cycle found
    python -m scripts.pipeline.code_sync --retry    # forget the commit that failed, then one cycle
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from config.settings import atomic_write_json, in_test_process

# Loaded here, before any merge, on purpose: the cards of a cycle are built by
# the code the cycle began with. Imported after the fast-forward, this would be
# the new commit's module called by the old one's arguments.
from scripts.pipeline import notify as _notify

log = logging.getLogger("code_sync")

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_PATH = REPO_ROOT / "data" / "pipeline" / "code_sync_state.json"
LOCK_PATH = REPO_ROOT / "data" / "pipeline" / ".code_sync.lock"
#: The launchd job's short name (``com.seriea-pipeline.<JOB>``).
JOB = "code-sync"

REMOTE = "origin"
BRANCH = "main"
REMOTE_REF = f"refs/remotes/{REMOTE}/{BRANCH}"
WORKTREE_PREFIX = "code-sync-"

GIT_TIMEOUT_S = 60
FETCH_TIMEOUT_S = 120
#: The suite takes 4 minutes in a worktree on this Mac with nothing beside it
#: (about 4,000 tests; measured 2026-12-14 at 229 s alone, 334 s to 454 s with
#: other jobs running, 636 s beside two other runs of the same suite). Nearly
#: three times the slowest: a matchday's jobs share the processor, and a suite
#: that is still running then is stuck.
TEST_TIMEOUT_S = 30 * 60
INSTALL_TIMEOUT_S = 15 * 60
#: Every step of a cycle has a limit of its own; this is all of them together,
#: for a push that changes pyproject.toml: the fetch, the suite, four installs
#: (the candidate's environment twice, production, the project's own install
#: or production put back), four short questions to uv, and the git calls.
#: `check_code_sync` asks the lock whether a cycle is running; one that has
#: run for longer than this is stuck where no limit applies.
CYCLE_MAX_S = FETCH_TIMEOUT_S + TEST_TIMEOUT_S + 4 * INSTALL_TIMEOUT_S + 4 * GIT_TIMEOUT_S + 5 * 60
#: A commit that passed and could not be applied (the merge refused, an install
#: failed, the suite could not be started) is tried again on the same checkout
#: only after this long: the first version of the pipeline's follow retried a
#: failing rebuild at every five-minute tick.
RETRY_AFTER_MIN = 60
FAILING_KEPT = 15
#: How many cycles (an hour) a card that Telegram was meant to take and did not is offered again.
CARD_ATTEMPTS = 12
TAIL_CHARS = 4000
#: The extras of this machine's install (CLAUDE.md, "Setup").
INSTALL_EXTRAS = "dev,ai"

# Verdicts of a cycle.
UP_TO_DATE = "up_to_date"  # HEAD is origin/main
AHEAD = "ahead"  # HEAD holds origin/main and commits of its own
HELD = "held"  # origin/main is ahead and the checkout is not one this job acts on
DIVERGED = "diverged"  # main and origin/main each hold commits the other lacks
FETCH_ERROR = "fetch_error"
LIVE = "live"  # tested, fast-forwarded
TESTS_FAILED = "tests_failed"  # production untouched; the commit is remembered
MOVED = "moved"  # the checkout changed while the suite ran: nothing merged this cycle
MERGE_FAILED = "merge_failed"
INSTALL_FAILED = "install_failed"
TEST_ERROR = "test_error"  # the suite could not be run at all (not the commit's fault)
ERROR = "error"  # git could not be asked
BUSY = "busy"  # another cycle holds the lock; nothing was read or written

#: What outlives a cycle. Everything else in the state file is of the last cycle alone.
_KEPT = (
    "failed",
    "live",
    "unannounced_live",
    "not_applied",
    "packages_left",
    "unfinished",
    "fetch_error_since",
    "held_since",
    "diverged_since",
    "error_since",
)

_TOOL_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin")


class CodeSyncError(RuntimeError):
    """A step of the cycle could not be done; the message is the reason put on file."""


class GitError(CodeSyncError):
    """git could not be run, gave no answer in time, or refused."""


class StateUnreadable(RuntimeError):
    """The state file is on disk and cannot be used (as opposed to: not there yet)."""


# ---------------------------------------------------------------------------
# Small things
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def parse_time(stamp: object) -> datetime | None:
    """A timestamp of the state file as an aware datetime; None for anything else."""
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


_URL_LOGIN = re.compile(r"://[^/@\s]+@")


def _last_line(text: str, limit: int = 300) -> str:
    """The last thing a tool said, without the login a remote's URL may carry:
    this line goes into the state file, the health report and a card."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return _URL_LOGIN.sub("://", lines[-1])[:limit] if lines else ""


def find_tool(name: str) -> str | None:
    """Where ``name`` is on this machine. launchd hands a job a short PATH, and
    a job started before Homebrew's folder was on it would not find ``uv``."""
    found = shutil.which(name)
    if found:
        return found
    for folder in (*_TOOL_DIRS, str(Path.home() / ".local" / "bin"), str(Path.home() / ".cargo" / "bin")):
        candidate = Path(folder) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def short(sha: object) -> str:
    return str(sha or "")[:7]


# ---------------------------------------------------------------------------
# git, on the repository it is handed
# ---------------------------------------------------------------------------


def _git(
    repo: Path, *args: str, timeout: float = GIT_TIMEOUT_S, check: bool = True
) -> subprocess.CompletedProcess[str]:
    git = find_tool("git")
    if git is None:
        raise GitError("git was not found on this machine")
    # Never a prompt (nobody is at a launchd job's terminal), and never an
    # optional lock: a look from here must not stand in the way of the commit
    # somebody is making in the same checkout.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"}
    said = " ".join(args[:2])
    try:
        out = subprocess.run(  # noqa: S603 - git by its resolved path, arguments built here
            [git, "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git {said} gave no answer in {timeout:.0f}s") from exc
    except OSError as exc:
        raise GitError(f"git {said} could not be run ({type(exc).__name__}: {exc})") from exc
    if check and out.returncode != 0:
        raise GitError(f"git {said} failed: {_last_line(out.stderr) or f'exit {out.returncode}'}")
    return out


def fetch(repo: Path) -> None:
    """Bring ``origin/main`` up to what the remote holds. Nothing else is fetched."""
    _git(repo, "fetch", "--quiet", "--no-tags", REMOTE, f"+refs/heads/{BRANCH}:{REMOTE_REF}", timeout=FETCH_TIMEOUT_S)


def resolve(repo: Path, ref: str) -> str | None:
    """The commit ``ref`` names; None when there is no such commit."""
    out = _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False)
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and sha else None


def head_sha(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def current_branch(repo: Path) -> str | None:
    """The branch that is checked out; None for a detached HEAD."""
    out = _git(repo, "symbolic-ref", "--short", "--quiet", "HEAD", check=False)
    name = out.stdout.strip()
    return name if out.returncode == 0 and name else None


def tracked_changes(repo: Path) -> list[str]:
    """Tracked files that hold a change git has not been given: edited, staged, deleted, unmerged."""
    out = _git(repo, "status", "--porcelain", "--untracked-files=no")
    return sorted({line[3:].strip() for line in out.stdout.splitlines() if line.strip()})


def is_ancestor(repo: Path, older: str, newer: str) -> bool:
    out = _git(repo, "merge-base", "--is-ancestor", older, newer, check=False)
    if out.returncode in (0, 1):
        return out.returncode == 0
    raise GitError(f"git merge-base failed: {_last_line(out.stderr) or f'exit {out.returncode}'}")


def count_commits(repo: Path, older: str, newer: str) -> int:
    """How many commits ``newer`` holds that ``older`` does not."""
    return int(_git(repo, "rev-list", "--count", f"{older}..{newer}").stdout.strip() or 0)


def commits_between(repo: Path, older: str, newer: str) -> list[dict[str, str]]:
    """The commits ``newer`` holds that ``older`` does not, newest first."""
    out = _git(repo, "log", "--format=%H%x1f%s%x1f%aI%x1f%an", f"{older}..{newer}")
    rows = []
    for line in out.stdout.splitlines():
        parts = line.split("\x1f")
        if len(parts) == 4:
            rows.append({"sha": parts[0], "subject": parts[1], "author_date": parts[2], "author": parts[3]})
    return rows


def touches(repo: Path, older: str, newer: str, path: str) -> bool:
    """Does ``path`` differ between the two commits?"""
    out = _git(repo, "diff", "--quiet", older, newer, "--", path, check=False)
    if out.returncode in (0, 1):
        return out.returncode == 1
    raise GitError(f"git diff failed: {_last_line(out.stderr) or f'exit {out.returncode}'}")


def in_the_way(repo: Path, head: str, candidate: str) -> list[str]:
    """Files the candidate ADDS that are already on disk here.

    The tree is clean and HEAD does not hold them, so each is an untracked or
    an ignored file. git refuses to merge over the first kind and writes over
    the second without a word (``data/`` is ignored here: a commit that
    force-added a state file would replace this machine's). Known before the
    suite is run, not after. ``--no-renames``: a file MOVED onto such a path is
    listed as a rename otherwise, and the push would run its whole suite to be
    refused by the merge, once an hour.

    "On disk" is not the question, though: this file system folds case, so a
    file renamed by case alone (``Notes.md`` to ``notes.md``) is found under
    its new name, and a folder the push turns into a file is found too. Both
    are tracked, and the merge takes them. git is asked which of the paths
    hold something it does NOT track (``ls-files --others``, ignored files
    included; a folder with nothing in it is in nobody's way)."""
    out = _git(repo, "diff", "--name-only", "--no-renames", "--diff-filter=A", "-z", head, candidate)
    there = sorted(path for path in out.stdout.split("\0") if path and os.path.lexists(repo / path))
    untracked: set[str] = set()
    for start in range(0, len(there), 200):
        listed = _git(
            repo,
            "--literal-pathspecs",
            "ls-files",
            "--others",
            "--directory",
            "--no-empty-directory",
            "-z",
            "--",
            *there[start : start + 200],
        )
        untracked.update(path for path in listed.stdout.split("\0") if path)
    return sorted(untracked)


def deleted_modules(repo: Path, head: str, candidate: str, limit: int = 300) -> list[str]:
    """The modules the candidate takes away (a file deleted or moved), by the
    name ``import`` knows them: ``features/venue.py`` is ``features.venue``."""
    out = _git(repo, "diff", "--name-only", "--no-renames", "--diff-filter=D", "-z", head, candidate)
    names = set()
    for path in out.stdout.split("\0"):
        if not path.endswith(".py"):
            continue
        parts = list(Path(path).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        if parts and all(part.isidentifier() for part in parts):
            names.add(".".join(parts))
    return sorted(names)[:limit]


def fast_forward(repo: Path, sha: str) -> None:
    """Move the checked-out branch to ``sha``, or raise. The commit that was
    tested, by name: ``origin/main`` may have moved since."""
    _git(repo, "merge", "--ff-only", "--no-overwrite-ignore", "--quiet", sha, timeout=FETCH_TIMEOUT_S)


# ---------------------------------------------------------------------------
# The candidate's worktree
# ---------------------------------------------------------------------------


def worktrees_root(repo: Path) -> Path:
    return repo / ".claude" / "worktrees"


def remove_worktree(repo: Path, path: Path) -> None:
    """Take a candidate's worktree away, whatever state a killed run left it in."""
    _git(repo, "worktree", "remove", "--force", str(path), check=False)
    if path.exists():
        # not a worktree git knows any more (its admin folder is gone), or one it could not delete
        shutil.rmtree(path, ignore_errors=True)
    _git(repo, "worktree", "prune", check=False)
    if path.exists():
        log.error("the temporary worktree %s could not be removed", path)


def clean_stale_worktrees(repo: Path) -> list[str]:
    """Remove every ``code-sync-*`` worktree. Called with the lock held, so
    none of them is a running cycle's: each is what a killed one left."""
    root = worktrees_root(repo)
    stale = sorted(root.glob(f"{WORKTREE_PREFIX}*")) if root.is_dir() else []
    for path in stale:
        log.warning("removing the worktree a killed cycle left: %s", path.name)
        remove_worktree(repo, path)
    return [path.name for path in stale]


@contextlib.contextmanager
def candidate_worktree(repo: Path, sha: str) -> Iterator[Path]:
    """A detached worktree of ``sha``, gone when the block ends however it ends."""
    path = worktrees_root(repo) / f"{WORKTREE_PREFIX}{sha[:10]}"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _git(repo, "worktree", "add", "--detach", "--quiet", str(path), sha, timeout=FETCH_TIMEOUT_S)
        yield path
    finally:
        remove_worktree(repo, path)


# ---------------------------------------------------------------------------
# The suite, run on the candidate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteRun:
    ok: bool
    seconds: float
    returncode: int | None
    timed_out: bool
    failing: list[str]
    tail: str


def default_test_command(python: Path) -> list[str]:
    """The project's suite. Not ``-x``: the card names the first tests that
    failed, and one of them alone sends the fix back for the second."""
    return [str(python), "-m", "pytest", "-q", f"--maxfail={FAILING_KEPT}", "-p", "no:cacheprovider"]


_ENV_KEPT = ("HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TZ")

#: ``sitecustomize.py`` for the candidate's suite; `write_site_hook` fills in the worktree.
_SITE_HOOK = '''"""Written by scripts/pipeline/code_sync.py for one test run of one candidate.

The interpreter's editable install of the project maps its packages to
ANOTHER checkout (the production one), and answers for a module the candidate
no longer has. Python runs this file at the start of every process that
inherits the suite's PYTHONPATH: it takes that install off the import path,
then runs the sitecustomize the interpreter would have run without this one.
"""
import importlib.machinery
import importlib.util
import os
import sys

WORKTREE = __WORKTREE__
CHECKOUT = __CHECKOUT__  # the checkout the candidate is to be merged into ("" when not said)


def _inside(path, root):
    path = os.path.realpath(str(path))
    return bool(root) and (path == root or path.startswith(root + os.sep))


def _of_another_checkout(mapping):
    for name, where in mapping.items():
        if _inside(where, WORKTREE):
            continue  # the candidate's own install (its packages were built for this run)
        if _inside(where, CHECKOUT):
            return True  # also for a package the candidate has deleted whole
        if os.path.lexists(os.path.join(WORKTREE, name)) or os.path.lexists(os.path.join(WORKTREE, name + ".py")):
            return True  # a name the candidate defines, served from a third place
    return False  # another project's install


def _drop_installs_of_another_checkout():
    for finder in list(sys.meta_path):
        home = sys.modules.get(str(getattr(finder, "__module__", "") or ""))
        mapping = getattr(home, "MAPPING", None)
        if home is None or not home.__name__.startswith("__editable__") or not isinstance(mapping, dict):
            continue
        if not _of_another_checkout(mapping):
            continue
        sys.meta_path.remove(finder)
        placeholder = getattr(home, "PATH_PLACEHOLDER", None)
        while placeholder in sys.path:
            sys.path.remove(placeholder)
        sys.path_importer_cache.pop(placeholder, None)
        hook = getattr(getattr(home, "_EditableNamespaceFinder", None), "_path_hook", None)
        if hook is not None:
            sys.path_hooks[:] = [entry for entry in sys.path_hooks if entry != hook]


def _the_interpreters_own():
    here = os.path.dirname(os.path.abspath(__file__))
    rest = [entry for entry in sys.path if os.path.abspath(entry or os.curdir) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is not None and spec.loader is not None:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


_drop_installs_of_another_checkout()
_the_interpreters_own()
'''


def write_site_hook(folder: Path, worktree: Path, checkout: Path | None = None) -> Path:
    """Put the start-up hook for ``worktree``'s suite in ``folder`` (a
    directory of its own, outside the worktree: nothing that walks the
    candidate's tree meets it). ``checkout`` is the one the candidate is to be
    merged into: an install that maps anything into it is taken away, which is
    what settles a package the candidate deleted WHOLE (it defines no name of
    that install's any more). Returns ``folder``, for `suite_environment`."""
    text = _SITE_HOOK.replace("__WORKTREE__", repr(os.path.realpath(worktree))).replace(
        "__CHECKOUT__", repr(os.path.realpath(checkout) if checkout is not None else "")
    )
    try:
        (folder / "sitecustomize.py").write_text(text, encoding="utf-8")
    except OSError as exc:
        raise CodeSyncError(f"the suite's start-up hook could not be written ({type(exc).__name__}: {exc})") from exc
    return folder


def suite_environment(worktree: Path, python: Path, site_hook: Path | None = None) -> dict[str, str]:
    """The environment the candidate's suite runs in: built, not inherited.

    This process has loaded the machine's ``.env`` into its own environment
    (``config.settings``), and the job's ``PYTHONPATH`` is the production
    checkout. Neither reaches the suite: it gets the worktree as its
    ``PYTHONPATH`` (after ``site_hook``, the folder of `write_site_hook`) and
    no key of this machine."""
    env = {name: os.environ[name] for name in _ENV_KEPT if name in os.environ}
    env["PATH"] = os.pathsep.join(dict.fromkeys([str(python.parent), *_TOOL_DIRS, "/usr/sbin", "/sbin"]))
    env["PYTHONPATH"] = os.pathsep.join([*([str(site_hook)] if site_hook is not None else []), str(worktree)])
    env["NOTIFY_DISABLED"] = "1"
    env["SERIEA_TEST_RUN"] = "1"
    return env


def top_level_modules(worktree: Path) -> list[str]:
    """The packages and modules at the root of ``worktree``: what ``import`` would ask for by one name."""
    names = [
        entry.name
        for entry in worktree.iterdir()
        if entry.is_dir() and entry.name.isidentifier() and (entry / "__init__.py").is_file()
    ]
    names += [entry.stem for entry in worktree.glob("*.py") if entry.stem.isidentifier()]
    return sorted(set(names))


#: Where would each name be imported from? Asked of the finders themselves, as
#: ``import`` asks them, and without running a line of the modules.
_ORIGIN_PROBE = """
import json, sys

def where(name):
    path, spec = None, None
    parts = name.split(".")
    for depth in range(1, len(parts) + 1):
        prefix = ".".join(parts[:depth])
        spec = None
        for finder in sys.meta_path:
            find = getattr(finder, "find_spec", None)
            spec = find(prefix, path) if find is not None else None
            if spec is not None:
                break
        if spec is None:
            return None
        if spec.submodule_search_locations is None:
            if depth < len(parts):
                return None  # a module, asked for something inside it
            break
        path = list(spec.submodule_search_locations)
        # What `import` leaves behind for the next level: a folder with no
        # __init__.py (scripts/data) reads its parent's path from sys.modules.
        if prefix not in sys.modules:
            parent = type(sys)(prefix)
            parent.__path__ = path
            sys.modules[prefix] = parent
    return spec.origin or next(iter(spec.submodule_search_locations or []), None) or "found, no file named"

def asked_of(name):
    try:
        return where(name)
    except Exception as exc:  # one name that cannot be asked is said by name, not as a crash of the whole question
        return f"could not be asked: {type(exc).__name__}: {exc}"

asked = json.loads(sys.argv[1])
print(json.dumps({kind: {name: asked_of(name) for name in names} for kind, names in asked.items()}))
"""


def imported_from_elsewhere(worktree: Path, python: Path, env: dict[str, str], gone: Sequence[str] = ()) -> list[str]:
    """What ``python``, started in ``worktree`` with ``env``, would import
    that is not the candidate's: a top-level module of the worktree found
    somewhere else, and a module the push deletes (``gone``) that is still
    found outside the worktree (found INSIDE it, the push made a module into a
    package or the other way round). Empty is the proof that the suite tests
    the candidate.

    The production interpreter's editable install maps ``scripts``, ``web``,
    ``config`` ... to the production checkout. The working directory and
    ``PYTHONPATH`` come before it on the import path, which settles every
    module the worktree HAS; for one it has not, that install answered with
    production's copy (``ml.training`` from a tree with no such file: a push
    that deleted a module something still imports passed its tests, and a
    push with a test that the module is gone failed them). `write_site_hook`
    takes the install away; this asks instead of assuming, in the directory
    and the environment the suite is started in."""
    names = top_level_modules(worktree)
    if not names:
        return []
    asked = json.dumps({"top": names, "gone": list(gone)})
    try:
        out = subprocess.run(  # noqa: S603 - the interpreter the suite is about to be run with
            [str(python), "-c", _ORIGIN_PROBE, asked],
            cwd=worktree,
            env=env,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CodeSyncError(f"{python} could not be asked where it imports from ({type(exc).__name__}: {exc})") from exc
    if out.returncode != 0:
        raise CodeSyncError(f"{python} could not be asked where it imports from: {_last_line(out.stderr)}")
    try:
        found = json.loads(out.stdout)
        origins, still = dict(found["top"]), dict(found["gone"])
    except (ValueError, KeyError, TypeError) as exc:
        raise CodeSyncError(f"{python} gave no answer on where it imports from ({type(exc).__name__}: {exc})") from exc
    home = os.path.realpath(worktree)

    def the_candidates(origin: object) -> bool:
        resolved = os.path.realpath(str(origin)) if origin else ""
        return resolved == home or resolved.startswith(home + os.sep)

    elsewhere = [
        f"{name} ({origins.get(name) or 'not found'})" for name in names if not the_candidates(origins.get(name))
    ]
    elsewhere += [
        f"{name}, which the push deletes ({origin})"
        for name, origin in sorted(still.items())
        if origin and not the_candidates(origin)
    ]
    return elsewhere


def _summary_node(rest: str) -> str:
    """The test id of one summary line: what stands before " - ", the first one
    that is outside the brackets of a parameter (``test_x[a - b] - why``)."""
    at = rest.find(" - ")
    while at != -1 and rest.count("[", 0, at) > rest.count("]", 0, at):
        at = rest.find(" - ", at + 1)
    return (rest if at == -1 else rest[:at]).strip()


def failing_tests(output: str) -> list[str]:
    """The test ids of pytest's short summary (``FAILED <id> - why`` / ``ERROR <id> - why``), in order."""
    found: dict[str, None] = {}
    for line in output.splitlines():
        for prefix in ("FAILED ", "ERROR "):
            if not line.startswith(prefix):
                continue
            rest = line[len(prefix) :]
            node = _summary_node(rest)
            # a captured log line ("ERROR    notify:notify.py:812 ...") is not a summary line:
            # the level is padded with spaces, and what follows names no test file first
            if rest[:1].strip() and node.split("::", 1)[0].split("[", 1)[0].endswith(".py"):
                found[node] = None
    return list(found)


def _end_group(proc: subprocess.Popen[bytes]) -> None:
    """End a suite that is still running, and everything it started: the
    worktree it runs in is about to be deleted. Asked only of a process that
    has not been waited for, so its id is still its own."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # it ended by itself between the look and the signal
    except PermissionError as exc:
        log.warning("the suite's process group %s could not be ended: %s", proc.pid, exc)
        proc.kill()
    proc.wait()


def run_suite(worktree: Path, command: Sequence[str], env: dict[str, str], timeout_s: float) -> SuiteRun:
    """Run ``command`` in ``worktree``. Raises `CodeSyncError` when it cannot be
    started at all, which says nothing about the commit; a run that does not
    end in ``timeout_s`` is ended and is a failed run."""
    started = time.monotonic()
    with tempfile.TemporaryFile() as sink:
        try:
            proc = subprocess.Popen(  # noqa: S603 - the project's own test command
                list(command),
                cwd=worktree,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            raise CodeSyncError(f"the test command could not be started ({type(exc).__name__}: {exc})") from exc
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            # also on the way out of a cycle that is being ended (SIGTERM): nothing is left running
            if proc.poll() is None:
                _end_group(proc)
        seconds = time.monotonic() - started
        sink.seek(0)
        output = sink.read().decode("utf-8", errors="replace")
    return SuiteRun(
        ok=not timed_out and proc.returncode == 0,
        seconds=round(seconds, 1),
        returncode=None if timed_out else proc.returncode,
        timed_out=timed_out,
        failing=failing_tests(output)[:FAILING_KEPT],
        tail=output[-TAIL_CHARS:],
    )


# ---------------------------------------------------------------------------
# Packages, when pyproject.toml changed
# ---------------------------------------------------------------------------


class Dependencies(Protocol):
    """How a candidate whose ``pyproject.toml`` changed gets its packages."""

    def unavailable(self) -> str | None:
        """None when packages can be installed here; else why not."""

    def build(self, worktree: Path) -> Path:
        """The interpreter of a throwaway environment for the candidate in ``worktree``."""

    def pinned(self, python: Path) -> str:
        """Every package of ``python``'s environment at its exact version, as a requirements file."""

    def apply(self, pinned: str) -> None:
        """Bring the production environment to ``pinned``."""

    def relink(self, repo: Path) -> None:
        """Make the production environment's install of the project again, from ``repo``."""


class UvDependencies:
    """The candidate's packages through ``uv``.

    The throwaway environment is not a fresh resolve: it is production's own
    packages at their versions, with the candidate installed on top, so what
    the suite passes on is production plus what the new ``pyproject.toml``
    asks for. That exact set (``pinned``) is what production then gets: a
    fresh resolve would test the newest of every package and install none of
    them."""

    def __init__(self, production_python: Path | None = None) -> None:
        # the interpreter this job runs on IS production's: launchd starts it with the venv's
        self.production_python = Path(production_python or sys.executable)

    def unavailable(self) -> str | None:
        if find_tool("uv") is None:
            return "uv was not found on this machine (looked on PATH, in /opt/homebrew/bin and /usr/local/bin)"
        return None

    def _uv(self, *args: str, cwd: Path | None = None, timeout: int = INSTALL_TIMEOUT_S) -> str:
        if in_test_process():
            raise RuntimeError(
                f"a real uv call under pytest: {list(args)}. Hand run_cycle a stand-in for `dependencies`"
            )
        uv = find_tool("uv")
        if uv is None:
            raise CodeSyncError("uv was not found on this machine")
        said = " ".join(args[:2])
        try:
            out = subprocess.run(  # noqa: S603 - uv by its resolved path, arguments built here
                [uv, *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            raise CodeSyncError(f"uv {said} gave no answer in {timeout}s") from exc
        except OSError as exc:
            raise CodeSyncError(f"uv {said} could not be run ({type(exc).__name__}: {exc})") from exc
        if out.returncode != 0:
            raise CodeSyncError(f"uv {said} failed: {_last_line(out.stderr) or f'exit {out.returncode}'}")
        return out.stdout

    def pinned(self, python: Path) -> str:
        frozen = self._uv("pip", "freeze", "--python", str(python), timeout=GIT_TIMEOUT_S)
        # not the project itself: its install names a checkout, and each environment has its own
        kept = [
            line
            for line in frozen.splitlines()
            if line.strip() and not line.startswith("-e ") and " @ file:" not in line
        ]
        return "".join(line + "\n" for line in kept)

    def build(self, worktree: Path) -> Path:
        # `.venv`, the name it has in the production checkout: what walks the tree already steps over it
        venv = worktree / ".venv"
        self._uv("venv", "--quiet", "--python", str(self.production_python), str(venv), timeout=GIT_TIMEOUT_S)
        python = venv / "bin" / "python"
        seed = venv / "production-packages.txt"
        seed.write_text(self.pinned(self.production_python), encoding="utf-8")
        self._uv("pip", "install", "--quiet", "--python", str(python), "-r", str(seed))
        self._uv("pip", "install", "--quiet", "--python", str(python), "-e", f".[{INSTALL_EXTRAS}]", cwd=worktree)
        return python

    def apply(self, pinned: str) -> None:
        with tempfile.TemporaryDirectory(prefix="code-sync-") as folder:
            wanted = Path(folder) / "tested-packages.txt"
            wanted.write_text(pinned, encoding="utf-8")
            self._uv("pip", "install", "--quiet", "--python", str(self.production_python), "-r", str(wanted))

    def relink(self, repo: Path) -> None:
        self._uv("pip", "install", "--quiet", "--no-deps", "--python", str(self.production_python), "-e", ".", cwd=repo)


# ---------------------------------------------------------------------------
# The cards
# ---------------------------------------------------------------------------


class Cards(Protocol):
    """Who is told. Each answers what `notify` answers: which channel took the card."""

    def live(self, card: dict[str, Any]) -> dict[str, Any]: ...

    def not_applied(self, card: dict[str, Any]) -> dict[str, Any]: ...


class TelegramCards:
    def live(self, card: dict[str, Any]) -> dict[str, Any]:
        return _notify.notify_code_live(
            commits=int(card.get("commits") or 0),
            subjects=[str(s) for s in card.get("subjects") or []],
            test_seconds=card.get("test_seconds"),
            packages_updated=bool(card.get("packages_updated")),
            telegram_only=bool(card.get("card_attempts")),
        )

    def not_applied(self, card: dict[str, Any]) -> dict[str, Any]:
        return _notify.notify_code_not_applied(
            subject=str(card.get("subject") or ""),
            author_date=str(card.get("author_date") or ""),
            failing=[str(t) for t in card.get("failing_tests") or []],
            timed_out_after_s=card.get("test_seconds") if card.get("timed_out") else None,
            output_tail=str(card.get("output_tail") or ""),
            # pytest stops at FAILING_KEPT failures: that many on file is "at least that many"
            at_least=len(card.get("failing_tests") or []) >= FAILING_KEPT,
            # offered again because Telegram did not take it: the other channel has it already
            telegram_only=bool(card.get("card_attempts")),
        )


def _still_owed(answer: dict[str, Any]) -> bool:
    """Is the card still to be sent? Yes while it is held back for the quiet
    hours (``deferred``) and while Telegram, the channel the reader is on, was
    meant to take it and did not (``telegram_owed``: no connection, a refusal).
    A run in which nothing may be sent (a test, NOTIFY_DISABLED) owes nothing."""
    if answer.get("suppressed"):
        return False
    return bool(answer.get("deferred") or answer.get("telegram_owed"))


def _offer(record: dict[str, Any], send: Callable[[dict[str, Any]], dict[str, Any]], what: str) -> tuple[bool, bool]:
    """Offer one owed card. Answers (done with it, the record changed).

    Held back for the quiet hours: asked again next cycle, for as long as
    they last. Meant for Telegram and not taken: counted, and given up on
    after CARD_ATTEMPTS (the health report names a failed commit for as long
    as it stands). A builder that raises is this job's own bug and is logged
    as one; the state the card describes is already on file."""
    try:
        answer = send(record)
    except Exception:  # noqa: BLE001 - what happened is on file; the card is offered again next cycle
        log.exception("the '%s' card could not be built", what)
        return False, False
    if not _still_owed(answer):
        return True, True
    if answer.get("deferred"):
        return False, False
    tries = int(record.get("card_attempts") or 0) + 1
    record["card_attempts"] = tries
    if tries < CARD_ATTEMPTS:
        return False, True
    log.error("the '%s' card was not taken by Telegram in %d tries: not offered again", what, tries)
    record["card_given_up"] = True
    return True, True


def _announce(state: dict[str, Any], cards: Cards, clock: Callable[[], datetime]) -> bool:
    """Send what is owed: the card of a sync nobody was told of yet, the card
    of a commit that failed. True when the state changed and is to be written."""
    changed = False
    owed = state.get("unannounced_live")
    if isinstance(owed, dict):
        done, touched = _offer(owed, cards.live, "new code is live")
        changed = changed or touched
        if done:
            del state["unannounced_live"]
            if isinstance(state.get("live"), dict) and not owed.get("card_given_up"):
                state["live"]["announced_at"] = _iso(clock())
    failed = state.get("failed")
    if isinstance(failed, dict) and not failed.get("announced_at") and not failed.get("card_given_up"):
        done, touched = _offer(failed, cards.not_applied, "code change was not applied")
        changed = changed or touched
        if done and not failed.get("card_given_up"):
            failed["announced_at"] = _iso(clock())
    return changed


# ---------------------------------------------------------------------------
# The state file and the lock
# ---------------------------------------------------------------------------


def read_state(path: Path | None = None) -> dict[str, Any] | None:
    """What the last cycle found. None: no cycle has written anything yet.
    Raises `StateUnreadable` for a file that is there and cannot be used."""
    path = Path(path) if path is not None else STATE_PATH
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise StateUnreadable(f"{path.name} could not be opened ({type(exc).__name__}: {exc})") from exc
    try:
        state = json.loads(text)
    except ValueError as exc:
        raise StateUnreadable(f"{path.name} is not JSON ({exc})") from exc
    if not isinstance(state, dict):
        raise StateUnreadable(f"{path.name} holds a {type(state).__name__}, not a record")
    return state


def _write_state(state: dict[str, Any], path: Path) -> None:
    # atomic_write_json: a temp file of its own beside the target, then a rename
    atomic_write_json(path, state, indent=1)


@contextlib.contextmanager
def cycle_lock(path: Path | None = None) -> Iterator[bool]:
    """One cycle at a time, across processes. Yields False, at once, when
    another cycle holds the lock: a cycle with a suite to run takes longer
    than the five minutes between two starts."""
    path = Path(path) if path is not None else LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def cycle_running(path: Path | None = None) -> bool:
    """Is a cycle running right now? Asked of the lock itself, which a cycle
    holds from its first line to its last and the system takes back from one
    that was killed: no process id to guess at. The health check asks it."""
    path = Path(path) if path is not None else LOCK_PATH
    try:
        handle = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    else:
        fcntl.flock(handle, fcntl.LOCK_UN)
        return False
    finally:
        os.close(handle)


class _Stop:
    """A stop asked for (SIGTERM: launchd unloading the job, a shutdown) while
    production is being changed is obeyed when the change is whole.

    A signal handler that raises does so wherever the main thread is, and
    ``subprocess.run`` kills its child on any exception: a stop in the middle
    of ``uv pip install`` into the production environment left it half
    upgraded, one in the middle of ``git merge`` a tree half checked out and
    an index lock no later git command gets past. `hold` is entered before
    the first package is installed; `release` is called by `run_cycle` once
    the verdict is on file, and leaves then if a stop was asked for."""

    held = False
    asked = 0

    @classmethod
    def hold(cls) -> None:
        cls.held = True

    @classmethod
    def release(cls) -> None:
        cls.held = False
        signum, cls.asked = cls.asked, 0
        if signum:
            raise SystemExit(128 + signum)


# ---------------------------------------------------------------------------
# One cycle
# ---------------------------------------------------------------------------


def _held_reason(branch: str | None, behind: int) -> str:
    changes = f"{behind} change{'s' if behind != 1 else ''}"
    where = f"the checkout is on branch {branch}" if branch else "the checkout is on no branch (a detached HEAD)"
    return f"origin/{BRANCH} is {changes} ahead and {where}, not on {BRANCH}"


def _finish(
    state: dict[str, Any], verdict: str, reason: str, clock: Callable[[], datetime], **facts: Any
) -> dict[str, Any]:
    """Write the cycle's verdict into ``state`` and keep the clocks: since when
    the fetch fails, since when the checkout is held, diverged, or git cannot
    be asked. A fetch that fails leaves the other clocks alone (it says
    nothing about the checkout), so does an error."""
    now = _iso(clock())
    state.update({"last_cycle_at": now, "verdict": verdict, "reason": reason, **facts})
    if verdict == FETCH_ERROR:
        state.setdefault("fetch_error_since", now)
    elif verdict == ERROR:
        state.setdefault("error_since", now)
    else:
        state.pop("fetch_error_since", None)
        state.pop("error_since", None)
        for name, clock_key in ((HELD, "held_since"), (DIVERGED, "diverged_since")):
            if verdict == name:
                state.setdefault(clock_key, now)
            else:
                state.pop(clock_key, None)
    return state


def run_cycle(
    repo: Path | None = None,
    *,
    test_command: Sequence[str] | None = None,
    python: Path | None = None,
    timeout_s: float | None = None,
    dependencies: Dependencies | None = None,
    cards: Cards | None = None,
    clock: Callable[[], datetime] = _utc_now,
) -> dict[str, Any]:
    """One whole cycle on ``repo`` (this checkout by default). Returns what
    was put on file; ``{"verdict": "busy"}``, with nothing read or written,
    when another cycle is running.

    ``test_command`` is run in the candidate's worktree (the project's suite
    by default); ``python`` is the production interpreter (the one running
    this); ``dependencies`` and ``cards`` are how packages are installed and
    who is told."""
    repo = Path(repo) if repo is not None else REPO_ROOT
    if in_test_process() and os.path.realpath(repo) == os.path.realpath(REPO_ROOT):
        raise RuntimeError(
            "a test started a code-sync cycle on the real checkout: hand run_cycle a repository of its own"
        )
    with cycle_lock(LOCK_PATH) as mine:
        if not mine:
            log.info("another cycle is running: nothing done")
            return {"verdict": BUSY, "reason": "another cycle holds the lock"}
        try:
            previous = read_state(STATE_PATH) or {}
        except StateUnreadable as exc:
            # the commit that failed is forgotten with it and is tested once more: said, not hidden
            log.warning("starting from nothing: %s", exc)
            previous = {}
        state = {key: previous[key] for key in _KEPT if key in previous}
        cards = cards if cards is not None else TelegramCards()
        try:
            try:
                _evaluate(
                    repo,
                    state,
                    previous,
                    test_command=test_command,
                    python=Path(python) if python is not None else Path(sys.executable),
                    timeout_s=float(timeout_s if timeout_s is not None else TEST_TIMEOUT_S),
                    dependencies=dependencies if dependencies is not None else UvDependencies(),
                    clock=clock,
                )
            except GitError as exc:
                _finish(state, ERROR, str(exc), clock)
            # the verdict first: a card that cannot be sent must not cost the state it describes
            _write_state(state, STATE_PATH)
        except BaseException:
            _Stop.held, _Stop.asked = False, 0  # leaving by an error: no hold is left standing for whoever called
            raise
        _Stop.release()  # a stop asked for while production was being changed is obeyed here
        if _announce(state, cards, clock):
            _write_state(state, STATE_PATH)
        if state.get("verdict") != previous.get("verdict") or state.get("verdict") in (LIVE, MOVED):
            log.info("%s: %s", state.get("verdict"), state.get("reason"))
        return state


def _evaluate(
    repo: Path,
    state: dict[str, Any],
    previous: dict[str, Any],
    *,
    test_command: Sequence[str] | None,
    python: Path,
    timeout_s: float,
    dependencies: Dependencies,
    clock: Callable[[], datetime],
) -> None:
    """Everything between the lock and the state file. Fills ``state``."""
    clean_stale_worktrees(repo)
    _settle_unfinished(repo, state, clock, dependencies)

    try:
        fetch(repo)
    except GitError as exc:
        _finish(state, FETCH_ERROR, str(exc), clock)
        return

    head = head_sha(repo)
    candidate = resolve(repo, REMOTE_REF)
    if candidate is None:
        raise GitError(f"the fetch left no {REMOTE}/{BRANCH} to read")
    branch = current_branch(repo)
    facts: dict[str, Any] = {"branch": branch, "head": head, "origin": candidate}

    # A commit that failed is remembered for as long as it is what origin/main
    # offers and production does not hold it; the same for one not applied.
    arrived = head == candidate or is_ancestor(repo, candidate, head)
    failed = state.get("failed")
    if isinstance(failed, dict) and (failed.get("sha") != candidate or arrived):
        del state["failed"]
    blocked = state.get("not_applied")
    if isinstance(blocked, dict) and (blocked.get("sha") != candidate or blocked.get("head") != head or arrived):
        del state["not_applied"]

    if head == candidate:
        _finish(state, UP_TO_DATE, f"this machine runs origin/{BRANCH} ({short(head)})", clock, **facts, behind=0)
        return
    if arrived:
        ahead = count_commits(repo, candidate, head)
        where = f"branch {branch}" if branch else "a detached HEAD"
        reason = f"{where} holds origin/{BRANCH} and {ahead} commit{'s' if ahead != 1 else ''} that are not pushed"
        _finish(state, AHEAD, reason, clock, **facts, behind=0, ahead=ahead)
        return

    behind = count_commits(repo, head, candidate)
    facts["behind"] = behind
    if branch != BRANCH:
        _finish(state, HELD, _held_reason(branch, behind), clock, **facts, held={"branch": branch})
        return
    if not is_ancestor(repo, head, candidate):
        ahead = count_commits(repo, candidate, head)
        reason = (
            f"{BRANCH} on this machine holds {ahead} commit{'s' if ahead != 1 else ''} origin/{BRANCH} does not have, "
            f"and origin/{BRANCH} holds {behind} this machine does not: nothing is forced, rebased or pushed from here"
        )
        _finish(state, DIVERGED, reason, clock, **facts, ahead=ahead)
        return
    dirty = tracked_changes(repo)
    if dirty:
        reason = (
            f"origin/{BRANCH} is {behind} change{'s' if behind != 1 else ''} ahead and {len(dirty)} tracked "
            f"file{'s hold' if len(dirty) != 1 else ' holds'} a change that is not committed ({', '.join(dirty[:3])}"
            f"{', ...' if len(dirty) > 3 else ''})"
        )
        _finish(state, HELD, reason, clock, **facts, held={"branch": branch, "uncommitted": len(dirty)})
        return
    obstacles = in_the_way(repo, head, candidate)
    if obstacles:
        reason = (
            f"origin/{BRANCH} adds {len(obstacles)} file{'s' if len(obstacles) != 1 else ''} already on this machine, "
            f"untracked ({', '.join(obstacles[:3])}{', ...' if len(obstacles) > 3 else ''}): "
            "the merge would refuse them or write over them"
        )
        _finish(state, HELD, reason, clock, **facts, held={"branch": branch, "in_the_way": len(obstacles)})
        return

    failed = state.get("failed")
    if isinstance(failed, dict):  # still origin/main: tested once, not again
        reason = f"{short(candidate)} failed its tests on {failed.get('at')}: not tested again, production untouched"
        _finish(state, TESTS_FAILED, reason, clock, **facts, tested=False)
        return
    blocked = state.get("not_applied")
    if isinstance(blocked, dict):
        tried = parse_time(blocked.get("at"))
        again = tried + timedelta(minutes=RETRY_AFTER_MIN) if tried else None
        if again is not None and clock() < again:
            _finish(
                state,
                str(blocked.get("verdict")),
                str(blocked.get("reason")),
                clock,
                **facts,
                tested=False,
                retry_after=_iso(again),
            )
            return
        del state["not_applied"]

    packages = touches(repo, head, candidate, "pyproject.toml")
    if packages:
        why_not = dependencies.unavailable()
        if why_not:
            reason = f"origin/{BRANCH} changes pyproject.toml and its packages cannot be installed: {why_not}"
            _finish(state, HELD, reason, clock, **facts, held={"branch": branch, "packages": True})
            return

    _test_and_apply(
        repo,
        state,
        previous,
        facts,
        head=head,
        candidate=candidate,
        packages=packages,
        test_command=test_command,
        python=python,
        timeout_s=timeout_s,
        dependencies=dependencies,
        clock=clock,
    )


def _record_live(
    state: dict[str, Any],
    *,
    old: str,
    new: str,
    commits: int,
    subjects: Sequence[str],
    test_seconds: object,
    suite_said: object,
    packages: bool,
    note: str,
    clock: Callable[[], datetime],
) -> None:
    """Put a fast-forward that happened on file, and the card it is owed."""
    state.pop("packages_left", None)
    state["live"] = {
        "old": old,
        "new": new,
        "commits": commits,
        "subjects": list(subjects)[:20],
        "test_seconds": test_seconds,
        # the suite's own last line (pytest's "N passed, M skipped in Xs"): how much was run
        "suite_said": suite_said,
        "packages_updated": packages,
        "at": _iso(clock()),
        **({"note": note} if note else {}),
    }
    # One card per sync; a sync made while an earlier one's card is still owed
    # (held back for the quiet hours, not taken by Telegram) is told with it.
    owed = state.get("unannounced_live")
    earlier = owed if isinstance(owed, dict) else {}
    state["unannounced_live"] = {
        "old": earlier.get("old", old),
        "new": new,
        "commits": commits + int(earlier.get("commits") or 0),
        "subjects": (list(subjects) + list(earlier.get("subjects") or []))[:20],
        "test_seconds": test_seconds,
        "packages_updated": packages or bool(earlier.get("packages_updated")),
    }


def _settle_unfinished(
    repo: Path, state: dict[str, Any], clock: Callable[[], datetime], dependencies: Dependencies
) -> None:
    """A cycle that ended between its first change to production and its
    verdict (killed past launchd's patience, the power, a git that stopped
    answering after the merge) left ``unfinished`` on file. Say now what it
    did, and do what it left undone: the merge landed and nobody was told
    (the record, the card, the project's own install), or the environment was
    changed for a commit that is not running.

    The question is asked of ``main`` itself, whatever is checked out now: a
    session may have begun a branch here in the minutes between."""
    record = state.get("unfinished")
    if not isinstance(record, dict):
        state.pop("unfinished", None)
        return
    sha, packages = str(record.get("sha") or ""), bool(record.get("packages"))
    # a git that cannot answer raises here, with the record still on file: asked again next cycle
    main = resolve(repo, f"refs/heads/{BRANCH}")
    if main is None:
        # "no such branch" is not "the merge did not land": the record is kept until somebody can say
        raise GitError(f"the branch {BRANCH} could not be read, and a cycle left {short(sha)} half applied to it")
    landed = bool(sha) and (main == sha or is_ancestor(repo, sha, main))
    del state["unfinished"]
    if landed:
        note = ""
        if packages:
            try:
                dependencies.relink(repo)
            except CodeSyncError as exc:
                note = (
                    "the cycle that merged it ended before the project's own install was made again, "
                    f"and it could not be made since ({exc})"
                )
                log.error("%s is live; %s", short(sha), note)
        _record_live(
            state,
            old=str(record.get("old") or ""),
            new=sha,
            commits=int(record.get("commits") or 0),
            subjects=[str(subject) for subject in record.get("subjects") or []],
            test_seconds=record.get("test_seconds"),
            suite_said=record.get("suite_said"),
            packages=packages,
            note=note,
            clock=clock,
        )
        log.warning("the cycle that merged %s ended without saying so: on file now, and its card is owed", short(sha))
        return
    if packages:
        why = "the cycle that was installing them ended before it merged the commit or put them back"
        state["packages_left"] = {"sha": sha, "at": _iso(clock()), "why": why, "in_part": True}
        log.error("production's environment may hold packages of %s, which is not running: %s", short(sha), why)
    else:
        log.warning("the cycle that was merging %s ended before the merge landed: it is tested again", short(sha))


def _not_applied(
    state: dict[str, Any], verdict: str, reason: str, clock: Callable[[], datetime], facts: dict[str, Any]
) -> None:
    """The commit is not in production and that is not a verdict on the commit:
    put it on file, to be tried again on the same checkout after RETRY_AFTER_MIN."""
    log.error("%s not applied (%s): %s", short(facts.get("origin")), verdict, reason)
    state["not_applied"] = {
        "sha": facts.get("origin"),
        "head": facts.get("head"),
        "verdict": verdict,
        "reason": reason,
        "at": _iso(clock()),
    }
    _finish(state, verdict, reason, clock, **facts, tested=True)


def _test_and_apply(
    repo: Path,
    state: dict[str, Any],
    previous: dict[str, Any],
    facts: dict[str, Any],
    *,
    head: str,
    candidate: str,
    packages: bool,
    test_command: Sequence[str] | None,
    python: Path,
    timeout_s: float,
    dependencies: Dependencies,
    clock: Callable[[], datetime],
) -> None:
    commits = commits_between(repo, head, candidate)
    newest = commits[0] if commits else {"sha": candidate, "subject": "", "author_date": "", "author": ""}

    # Said before the suite starts: a cycle with a suite to run is silent for
    # minutes, and the health check must tell that from a job that stopped.
    # The last cycle's verdict stands beside it until this one has its own. A
    # marker already there for this commit is a cycle that never ended (killed,
    # or it raised): its time is kept, or a cycle that dies at every start
    # would read as "testing since a minute ago" for good.
    before = previous.get("in_progress")
    unfinished = isinstance(before, dict) and before.get("sha") == candidate and parse_time(before.get("since"))
    marker = {
        "sha": candidate,
        "since": before["since"] if unfinished and isinstance(before, dict) else _iso(clock()),
        "pid": os.getpid(),
        "step": "testing",
    }

    def say(step: str) -> None:
        marker["step"] = step
        standing = {key: value for key, value in previous.items() if key not in _KEPT}
        _write_state({**standing, **state, "in_progress": dict(marker)}, STATE_PATH)

    say("testing")
    log.info(
        "testing %s (%d commit%s ahead of %s)",
        short(candidate),
        len(commits),
        "" if len(commits) == 1 else "s",
        short(head),
    )

    pinned = ""
    try:
        with (
            candidate_worktree(repo, candidate) as tree,
            tempfile.TemporaryDirectory(prefix=f"{WORKTREE_PREFIX}site-") as hook,
        ):
            suite_python = python
            if packages:
                try:
                    suite_python = dependencies.build(tree)
                except CodeSyncError as exc:
                    _not_applied(
                        state,
                        INSTALL_FAILED,
                        f"the packages {short(candidate)} asks for could not be installed for its tests: {exc}",
                        clock,
                        facts,
                    )
                    return
            env = suite_environment(tree, suite_python, write_site_hook(Path(hook), tree, repo))
            gone = deleted_modules(repo, head, candidate)
            elsewhere = imported_from_elsewhere(tree, suite_python, env, gone)
            if elsewhere:
                reason = "the suite would not import the candidate's own modules: " + ", ".join(elsewhere[:4])
                _not_applied(state, TEST_ERROR, reason, clock, facts)
                return
            command = list(test_command) if test_command is not None else default_test_command(suite_python)
            run = run_suite(tree, command, env, timeout_s)
            if run.ok and packages:
                pinned = dependencies.pinned(suite_python)
    except GitError:
        raise
    except CodeSyncError as exc:
        _not_applied(state, TEST_ERROR, str(exc), clock, facts)
        return

    if not run.ok:
        minutes = timeout_s / 60
        reason = (
            f"{short(candidate)} did not finish its tests in {minutes:.0f} min"
            if run.timed_out
            else f"{short(candidate)} failed its tests"
            + (f" ({run.failing[0]})" if run.failing else f" (exit {run.returncode})")
        ) + ": production untouched"
        state["failed"] = {
            "sha": candidate,
            "subject": newest["subject"],
            "author_date": newest["author_date"],
            "author": newest["author"],
            "at": _iso(clock()),
            "timed_out": run.timed_out,
            "test_seconds": run.seconds,
            "failing_tests": run.failing,
            "output_tail": run.tail,
        }
        log.warning(reason)
        _finish(state, TESTS_FAILED, reason, clock, **facts, tested=True)
        return

    # The suite ran for minutes. Is the checkout still the one it was begun on?
    def changed() -> tuple[str, str | None, str] | None:
        now_branch, now_head = current_branch(repo), head_sha(repo)
        if now_branch != BRANCH:
            return f"the checkout is on {now_branch or 'a detached HEAD'} now", now_branch, now_head
        if now_head != head:
            return f"HEAD moved to {short(now_head)}", now_branch, now_head
        if tracked_changes(repo):
            return "a tracked file holds a change that is not committed", now_branch, now_head
        return None

    def moved(found: tuple[str, str | None, str], during: str, more: str = "") -> None:
        what, now_branch, now_head = found
        reason = f"{short(candidate)} passed its tests and was not merged: {what} (it changed while {during}){more}"
        _finish(state, MOVED, reason, clock, **{**facts, "branch": now_branch, "head": now_head}, tested=True)

    found = changed()
    if found:
        moved(found, "the tests ran")
        return

    def put_back(was: str) -> str:
        """Production's packages as they were before `apply`; what to add to the reason."""
        try:
            dependencies.apply(was)
        except CodeSyncError as exc:
            state["packages_left"] = {"sha": candidate, "at": _iso(clock()), "why": str(exc)}
            log.error("production's packages could not be put back: %s", exc)
            return f"; production's packages are {short(candidate)}'s and could not be put back ({exc})"
        return "; production's packages were put back"

    # From here to the verdict on file nothing stops the cycle half way (`_Stop`),
    # and what is about to be done is on file BEFORE it is done (`unfinished`):
    # a cycle that ends in here without a verdict is settled by the next one.
    _Stop.hold()
    subjects = [row["subject"] for row in commits]
    state["unfinished"] = {
        "sha": candidate,
        "old": head,
        "at": _iso(clock()),
        "packages": packages,
        "commits": len(commits),
        "subjects": subjects[:20],
        "test_seconds": run.seconds,
        "suite_said": _last_line(run.tail).strip("= "),
    }

    def stays_out(verdict: str, reason: str, **more: Any) -> None:
        """Production is as it was (or said not to be): the commit is not applied."""
        del state["unfinished"]
        _not_applied(state, verdict, reason, clock, {**facts, **more})

    was = ""
    if packages:
        say("installing packages in production")
        try:
            was = dependencies.pinned(python)
        except CodeSyncError as exc:
            stays_out(
                INSTALL_FAILED,
                f"{short(candidate)} passed its tests and production's packages could not be listed: {exc}",
            )
            return
        try:
            dependencies.apply(pinned)
        except CodeSyncError as exc:
            reason = f"{short(candidate)} passed its tests and its packages could not be installed in production: {exc}"
            stays_out(INSTALL_FAILED, reason + put_back(was))
            return
        # An install takes its time too, and the merge acts on whatever is checked out when it runs.
        try:
            found = changed()
        except GitError as exc:
            reason = f"{short(candidate)} passed its tests and git could not be asked about the checkout after: {exc}"
            stays_out(MERGE_FAILED, reason + put_back(was))
            return
        if found:
            del state["unfinished"]
            moved(found, "its packages were installed", put_back(was))
            return
    say("merging")
    try:
        fast_forward(repo, candidate)
    except GitError as exc:
        reason = f"{short(candidate)} passed its tests and git would not merge it: {exc}"
        stays_out(MERGE_FAILED, reason + (put_back(was) if packages else ""))
        return
    # A git that cannot be asked here raises: `unfinished` stays on file, and the
    # next cycle finds the merge where it landed and says so.
    landed, on = head_sha(repo), current_branch(repo)
    if landed != candidate:
        reason = f"after the merge HEAD is {short(landed)}, not {short(candidate)}"
        stays_out(MERGE_FAILED, reason + (put_back(was) if packages else ""))
        return
    if on != BRANCH:
        # between the last look and the merge the checkout was switched: the merge moved THAT branch
        reason = (
            f"{short(candidate)} was merged into {on or 'a detached HEAD'}, not {BRANCH}: the checkout was switched "
            f"in the moment before the merge. {BRANCH} is still {short(head)}"
        )
        stays_out(MERGE_FAILED, reason, branch=on, head=landed)
        return

    note = ""
    if packages:
        say("making the project's own install again")
        try:
            dependencies.relink(repo)
        except CodeSyncError as exc:
            note = f"the project's own install could not be made again ({exc})"
            log.error("%s is live; %s", short(candidate), note)

    record = state.pop("unfinished")
    _record_live(
        state,
        old=head,
        new=candidate,
        commits=len(commits),
        subjects=subjects,
        test_seconds=run.seconds,
        suite_said=record["suite_said"],
        packages=packages,
        note=note,
        clock=clock,
    )
    reason = (
        f"{len(commits)} commit{'s' if len(commits) != 1 else ''} applied: {short(head)} -> {short(candidate)} "
        f"(tests passed in {run.seconds:.0f}s)"
    )
    _finish(state, LIVE, reason, clock, **{**facts, "head": candidate, "behind": 0}, tested=True)


def forget_failures() -> str:
    """Drop the commit that failed its tests and the one that could not be
    applied, so that the next cycle tests what origin/main holds again (a test
    that failed for a reason of this machine's, not of the commit's); and the
    two notes on the environment a person has since put right by hand
    (packages that could not be put back, the project's own install)."""
    with cycle_lock(LOCK_PATH) as mine:
        if not mine:
            return "a cycle is running: try again when it has ended"
        try:
            state = read_state(STATE_PATH)
        except StateUnreadable as exc:
            return f"nothing forgotten: {exc}"
        if not state:
            return "nothing on file to forget"
        dropped = [key for key in ("failed", "not_applied", "packages_left") if state.pop(key, None) is not None]
        live = state.get("live")
        if isinstance(live, dict) and live.pop("note", None) is not None:
            dropped.append("the note on the project's own install")
        if not dropped:
            return "no failed commit on file"
        _write_state(state, STATE_PATH)
        return "forgot " + " and ".join(dropped)


def _terminated(signum: int, _frame: object) -> None:
    # SIGTERM ends Python without running a `finally`: turn it into an exit
    # that does, so the suite is ended and the worktree removed. Not while
    # production is being changed: then it is kept for `_Stop.release`.
    if _Stop.held:
        _Stop.asked = signum
        log.warning("asked to stop while production is being changed: that is finished first")
        return
    raise SystemExit(128 + signum)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bring origin/main to this machine once its tests pass here.")
    parser.add_argument("--status", action="store_true", help="print what the last cycle found, and do nothing")
    parser.add_argument(
        "--retry",
        action="store_true",
        help="forget the commit that failed its tests or could not be applied (and a note on the "
        "environment that was put right by hand), then run a cycle",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if args.status:
        try:
            state = read_state()
        except StateUnreadable as exc:
            print(f"The state file cannot be read: {exc}")
            return 1
        print(json.dumps(state, indent=1) if state else "No cycle has run on this machine yet.")
        return 0

    signal.signal(signal.SIGTERM, _terminated)
    if args.retry:
        print(forget_failures())
    outcome = run_cycle()
    print(f"{outcome.get('verdict')}: {outcome.get('reason')}")
    # Every verdict is this job working, a failed candidate included: the exit
    # code is for a cycle that could not run, and the health report reads the file.
    return 0


if __name__ == "__main__":
    sys.exit(main())
