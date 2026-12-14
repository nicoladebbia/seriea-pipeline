"""A push to origin/main reaches this machine only once its tests pass here.

`scripts.pipeline.code_sync` is driven on real git repositories built in
tmp_path: a bare "origin", a "production" clone the cycle acts on, and a
"laptop" clone that pushes. The suite it runs on a candidate is a script kept
in the repository itself (`check.py`), never the project's own. Nothing here
opens the network: every remote is a path.
"""

from __future__ import annotations

import fcntl
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from scripts.pipeline import code_sync as cs
from scripts.pipeline import health_check as hc
from scripts.pipeline import notify as N
from tests.test_notify_gaps import _assert_telegram_parseable, _telegram_payloads

# The "suite" of the throwaway repository. It fails while a file called BROKEN
# is in the tree it runs in, says so the way pytest's short summary does, and
# writes down where it ran.
CHECK = """\
import os, pathlib, sys
with open(sys.argv[1], "a") as log:
    log.write(os.getcwd() + "\\n")
if pathlib.Path("BROKEN").exists():
    print("tests/test_thing.py F.F")
    print("FAILED tests/test_thing.py::test_it - AssertionError: planted <b>&")
    print("FAILED tests/test_thing.py::test_other[a-b] - ValueError: no")
    print("ERROR tests/test_setup.py::test_fixture - RuntimeError")
    print("2 failed, 1 error, 3 passed in 0.10s")
    sys.exit(1)
print("5 passed in 0.10s")
"""

T0 = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


#: A git with no machine behind it: no config of the user's (a signing key, a
#: hook path, a default branch of his own) reaches these repositories.
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "A Tester",
    "GIT_AUTHOR_EMAIL": "tester@example.invalid",
    "GIT_COMMITTER_NAME": "A Tester",
    "GIT_COMMITTER_EMAIL": "tester@example.invalid",
}


GIT = cs.find_tool("git") or "git"


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        [GIT, "-C", str(repo), *args], capture_output=True, text=True, check=False, env={**os.environ, **GIT_ENV}
    )
    assert out.returncode == 0, f"git {' '.join(args)}: {out.stderr}"
    return out.stdout.strip()


class Clock:
    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def forward(self, **delta: float) -> None:
        self.now += timedelta(**delta)


class Cards:
    """Who would have been told, and what `notify` would have answered."""

    def __init__(self) -> None:
        self.live_cards: list[dict[str, Any]] = []
        self.not_applied_cards: list[dict[str, Any]] = []
        self.answer: dict[str, Any] = {"telegram": True, "telegram_owed": False}

    def live(self, card: dict[str, Any]) -> dict[str, Any]:
        self.live_cards.append(json.loads(json.dumps(card)))
        return dict(self.answer)

    def not_applied(self, card: dict[str, Any]) -> dict[str, Any]:
        self.not_applied_cards.append(json.loads(json.dumps(card)))
        return dict(self.answer)


class Packages:
    """A stand-in for uv: says what it was asked, in the order it was asked."""

    CANDIDATE = "example==1.0\n"  # the environment the candidate's tests passed in
    PRODUCTION = "example==0.9\n"  # production's, before anything is installed in it

    def __init__(self, missing: str | None = None, fail: str = "") -> None:
        self.missing = missing
        self.fail = fail
        self.asked: list[str] = []
        self.listed = 0

    def unavailable(self) -> str | None:
        return self.missing

    def _step(self, name: str) -> None:
        self.asked.append(name)
        if self.fail == name:
            raise cs.CodeSyncError(f"{name} refused")

    def build(self, worktree: Path) -> Path:
        self._step("build")
        assert (worktree / "pyproject.toml").is_file()
        return Path(sys.executable)

    def pinned(self, python: Path) -> str:
        # asked twice: of the candidate's environment once its tests passed, then of production before it is changed
        self.listed += 1
        self._step("pinned" if self.listed == 1 else "production as it was")
        return self.CANDIDATE if self.listed == 1 else self.PRODUCTION

    def apply(self, pinned: str) -> None:
        assert pinned in (self.CANDIDATE, self.PRODUCTION)
        self._step("apply" if pinned == self.CANDIDATE else "put back")

    def relink(self, repo: Path) -> None:
        self._step("relink")


class World:
    def __init__(self, tmp_path: Path, template: Path) -> None:
        self.tmp = tmp_path
        self.origin = tmp_path / "origin.git"
        self.laptop = tmp_path / "laptop"
        self.prod = tmp_path / "prod"
        self.runs_log = tmp_path / "suite_runs.log"
        self.cards = Cards()
        self.clock = Clock()
        for name in ("origin.git", "laptop", "prod"):
            shutil.copytree(template / name, tmp_path / name)
        self.first = self.head(self.prod)

    def push(self, subject: str, **files: str | None) -> str:
        """Commit on the laptop (a file given as None is deleted) and push to origin/main."""
        for name, text in files.items():
            path = self.laptop / name
            if text is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
        if not files:
            (self.laptop / "notes.txt").write_text(subject)
        git(self.laptop, "add", "-A")
        git(self.laptop, "commit", "--quiet", "-m", subject)
        git(self.laptop, "push", "--quiet", "origin", "main")
        return self.head(self.laptop)

    @staticmethod
    def head(repo: Path) -> str:
        return git(repo, "rev-parse", "HEAD")

    def cycle(self, **more: Any) -> dict[str, Any]:
        more.setdefault("test_command", [sys.executable, "check.py", str(self.runs_log)])
        more.setdefault("cards", self.cards)
        more.setdefault("clock", self.clock)
        more.setdefault("dependencies", Packages(missing="no installer in this test"))
        return cs.run_cycle(self.prod, **more)

    def suite_runs(self) -> list[str]:
        return self.runs_log.read_text().splitlines() if self.runs_log.exists() else []

    def state(self) -> dict[str, Any]:
        state = cs.read_state(cs.STATE_PATH)
        assert state is not None
        return state

    def worktrees(self) -> list[str]:
        return [
            line
            for line in git(self.prod, "worktree", "list", "--porcelain").splitlines()
            if line.startswith("worktree ")
        ]

    def leftovers(self) -> list[str]:
        root = cs.worktrees_root(self.prod)
        return sorted(path.name for path in root.iterdir()) if root.is_dir() else []


@pytest.fixture(autouse=True)
def _a_git_with_no_machine_behind_it(monkeypatch):
    """The code under test runs git with the environment it finds."""
    for name, value in GIT_ENV.items():
        monkeypatch.setenv(name, value)


@pytest.fixture(scope="module")
def _three_repositories(tmp_path_factory) -> Path:
    """A bare origin, the laptop that pushes to it and the production clone,
    built once and copied for each test (their remotes are relative paths)."""
    root = tmp_path_factory.mktemp("code-sync-repositories")
    laptop = root / "laptop"
    git(root, "init", "--quiet", "--bare", "-b", "main", "origin.git")
    git(root, "init", "--quiet", "-b", "main", "laptop")
    git(laptop, "remote", "add", "origin", "../origin.git")
    (laptop / ".gitignore").write_text(".claude/\nignored/\n")
    (laptop / "check.py").write_text(CHECK)
    (laptop / "pyproject.toml").write_text('[project]\nname = "thing"\nversion = "1"\n')
    git(laptop, "add", "-A")
    git(laptop, "commit", "--quiet", "-m", "the first commit")
    git(laptop, "push", "--quiet", "origin", "main")
    git(root, "clone", "--quiet", "origin.git", "prod")
    git(root / "prod", "remote", "set-url", "origin", "../origin.git")
    return root


@pytest.fixture
def world(tmp_path, monkeypatch, _three_repositories) -> World:
    monkeypatch.setattr(cs, "STATE_PATH", tmp_path / "state" / "code_sync_state.json")
    monkeypatch.setattr(cs, "LOCK_PATH", tmp_path / "state" / ".code_sync.lock")
    monkeypatch.setattr(cs._Stop, "held", False)
    monkeypatch.setattr(cs._Stop, "asked", 0)
    return World(tmp_path, _three_repositories)


# ---------------------------------------------------------------------------
# Nothing to do, and a push that goes live
# ---------------------------------------------------------------------------


def test_a_machine_that_runs_origin_main_does_nothing(world):
    out = world.cycle()

    assert out["verdict"] == cs.UP_TO_DATE
    assert out["head"] == out["origin"] == world.first
    assert world.suite_runs() == []
    assert world.cards.live_cards == world.cards.not_applied_cards == []
    assert world.state()["last_cycle_at"] == "2026-12-14T12:00:00+00:00"


def test_a_push_that_passes_its_tests_goes_live_and_is_said_once(world):
    world.push("add the thing", **{"thing.txt": "one"})
    newest = world.push("mend the thing & more", **{"thing.txt": "two"})

    out = world.cycle()

    assert out["verdict"] == cs.LIVE
    assert World.head(world.prod) == newest
    assert (world.prod / "thing.txt").read_text() == "two"
    assert git(world.prod, "status", "--porcelain") == ""
    assert git(world.prod, "symbolic-ref", "--short", "HEAD") == "main"
    live = world.state()["live"]
    assert (live["old"], live["new"], live["commits"]) == (world.first, newest, 2)
    assert live["subjects"] == ["mend the thing & more", "add the thing"]
    assert live["test_seconds"] >= 0
    assert live["suite_said"] == "5 passed in 0.10s"  # the suite's own count, as it printed it
    # the suite ran once, in the candidate's own worktree, and that worktree is gone
    (ran_in,) = world.suite_runs()
    assert Path(ran_in).parent == cs.worktrees_root(world.prod).resolve()
    assert Path(ran_in).name.startswith(cs.WORKTREE_PREFIX)
    assert world.leftovers() == [] and len(world.worktrees()) == 1
    # one card, with what went live
    (card,) = world.cards.live_cards
    assert card["commits"] == 2 and card["subjects"][0] == "mend the thing & more"
    assert "unannounced_live" not in world.state()

    again = world.cycle()

    assert again["verdict"] == cs.UP_TO_DATE
    assert len(world.suite_runs()) == 1 and len(world.cards.live_cards) == 1
    assert world.state()["live"]["new"] == newest  # what went live last stays on file


# ---------------------------------------------------------------------------
# A push that fails its tests
# ---------------------------------------------------------------------------


def test_a_push_that_fails_its_tests_is_refused_and_tested_once(world):
    bad = world.push("break it", BROKEN="yes")

    out = world.cycle()

    assert out["verdict"] == cs.TESTS_FAILED and out["tested"] is True
    assert World.head(world.prod) == world.first
    assert not (world.prod / "BROKEN").exists()
    failed = world.state()["failed"]
    assert failed["sha"] == bad and failed["subject"] == "break it" and failed["timed_out"] is False
    assert failed["failing_tests"] == [
        "tests/test_thing.py::test_it",
        "tests/test_thing.py::test_other[a-b]",
        "tests/test_setup.py::test_fixture",
    ]
    assert "2 failed, 1 error" in failed["output_tail"]
    assert datetime.fromisoformat(failed["author_date"]).tzinfo is not None
    assert world.leftovers() == [] and len(world.worktrees()) == 1
    (card,) = world.cards.not_applied_cards
    assert card["sha"] == bad and world.cards.live_cards == []

    # the same commit, five minutes later: not tested again, not said again
    world.clock.forward(minutes=5)
    again = world.cycle()

    assert again["verdict"] == cs.TESTS_FAILED and again["tested"] is False
    assert len(world.suite_runs()) == 1 and len(world.cards.not_applied_cards) == 1
    assert world.state()["failed"]["sha"] == bad

    # a newer push is a new candidate
    fixed = world.push("mend it", BROKEN=None)
    world.clock.forward(minutes=5)
    mended = world.cycle()

    assert mended["verdict"] == cs.LIVE and World.head(world.prod) == fixed
    assert len(world.suite_runs()) == 2
    assert "failed" not in world.state()
    assert world.state()["live"]["commits"] == 2  # the broken commit and its fix arrive together


def test_a_newer_push_that_fails_too_is_its_own_refusal(world):
    world.push("break it", BROKEN="yes")
    world.cycle()
    worse = world.push("break it more", **{"more.txt": "x"})

    out = world.cycle()

    assert out["verdict"] == cs.TESTS_FAILED and out["tested"] is True
    assert world.state()["failed"]["sha"] == worse
    assert [card["sha"] for card in world.cards.not_applied_cards][-1] == worse
    assert len(world.cards.not_applied_cards) == 2 and World.head(world.prod) == world.first


def test_a_suite_that_does_not_end_is_ended_and_the_push_refused(world, tmp_path):
    world.push("a test that hangs")
    pids = tmp_path / "pids"
    hang = (
        "import os, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "open(sys.argv[1], 'w').write(f'{os.getpid()} {child.pid}')\n"
        "time.sleep(120)\n"
    )

    out = world.cycle(test_command=[sys.executable, "-c", hang, str(pids)], timeout_s=1.5)

    assert out["verdict"] == cs.TESTS_FAILED
    failed = world.state()["failed"]
    assert failed["timed_out"] is True and failed["failing_tests"] == []
    assert World.head(world.prod) == world.first
    assert world.leftovers() == []
    assert world.cards.not_applied_cards[0]["timed_out"] is True
    # nothing the suite started is left running in a worktree that no longer exists
    for pid in map(int, pids.read_text().split()):
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"process {pid} of the ended suite is still running")


# ---------------------------------------------------------------------------
# A checkout the job does not act on
# ---------------------------------------------------------------------------


def test_a_checkout_on_another_branch_is_held_and_never_touched(world):
    git(world.prod, "checkout", "--quiet", "-b", "feat/work-in-hand")
    (world.prod / "scratch.txt").write_text("a session's untracked work")
    world.push("a push while a session works here")

    out = world.cycle()

    assert out["verdict"] == cs.HELD
    assert "feat/work-in-hand" in out["reason"] and "1 change ahead" in out["reason"]
    assert out["held"] == {"branch": "feat/work-in-hand"}
    assert git(world.prod, "symbolic-ref", "--short", "HEAD") == "feat/work-in-hand"
    assert World.head(world.prod) == world.first
    assert (world.prod / "scratch.txt").read_text() == "a session's untracked work"
    assert git(world.prod, "stash", "list") == ""
    assert world.suite_runs() == [] and world.cards.live_cards == world.cards.not_applied_cards == []
    since = world.state()["held_since"]

    world.clock.forward(hours=4)
    world.cycle()

    assert world.state()["held_since"] == since  # the clock is of the wait, not of the last look

    git(world.prod, "checkout", "--quiet", "main")
    assert world.cycle()["verdict"] == cs.LIVE
    assert "held_since" not in world.state()


def test_a_detached_head_is_held(world):
    git(world.prod, "checkout", "--quiet", "--detach")
    world.push("a push")

    out = world.cycle()

    assert out["verdict"] == cs.HELD and "detached" in out["reason"]
    assert World.head(world.prod) == world.first and world.suite_runs() == []


def test_an_uncommitted_change_to_a_tracked_file_is_held(world):
    (world.prod / "check.py").write_text(CHECK + "# work in hand\n")
    world.push("a push")

    out = world.cycle()

    assert out["verdict"] == cs.HELD
    assert "1 tracked file holds a change that is not committed (check.py)" in out["reason"]
    assert out["held"] == {"branch": "main", "uncommitted": 1}
    assert (world.prod / "check.py").read_text().endswith("# work in hand\n")
    assert World.head(world.prod) == world.first and world.suite_runs() == []


def test_a_staged_change_is_work_in_hand_too(world):
    (world.prod / "new.txt").write_text("staged")
    git(world.prod, "add", "new.txt")
    world.push("a push")

    assert world.cycle()["verdict"] == cs.HELD


def test_an_untracked_file_holds_nothing(world):
    (world.prod / "notes-of-mine.txt").write_text("untracked")
    newest = world.push("a push")

    assert world.cycle()["verdict"] == cs.LIVE
    assert World.head(world.prod) == newest
    assert (world.prod / "notes-of-mine.txt").read_text() == "untracked"


@pytest.mark.parametrize("where", ["untracked.txt", "ignored/state.json"])
def test_a_file_the_push_would_write_over_is_held_before_any_test(world, where):
    """git refuses to merge over an untracked file, and writes over an IGNORED
    one without a word: the machine's own state files are ignored files."""
    mine = world.prod / where
    mine.parent.mkdir(parents=True, exist_ok=True)
    mine.write_text("this machine's own")
    theirs = world.laptop / where
    theirs.parent.mkdir(parents=True, exist_ok=True)
    theirs.write_text("the push's")
    git(world.laptop, "add", "--force", where)  # `ignored/` is in .gitignore: a commit holds it only when forced
    git(world.laptop, "commit", "--quiet", "-m", "add a file that is already there")
    git(world.laptop, "push", "--quiet", "origin", "main")

    out = world.cycle()

    assert out["verdict"] == cs.HELD and where in out["reason"]
    assert out["held"] == {"branch": "main", "in_the_way": 1}
    assert mine.read_text() == "this machine's own"
    assert World.head(world.prod) == world.first and world.suite_runs() == []


def test_a_file_moved_onto_one_already_here_is_held_before_any_test_too(world):
    """git lists a moved file as a rename, not as an added one: asked for added
    files alone, this push ran its whole suite to be refused by the merge."""
    world.push("a file", **{"old_name.txt": "the same words\n" * 20})
    assert world.cycle()["verdict"] == cs.LIVE
    (world.prod / "moved").mkdir()
    (world.prod / "moved" / "new_name.txt").write_text("this machine's own")
    (world.laptop / "moved").mkdir()
    git(world.laptop, "mv", "old_name.txt", "moved/new_name.txt")
    world.push("move the file")

    out = world.cycle()

    assert out["verdict"] == cs.HELD and "moved/new_name.txt" in out["reason"]
    assert len(world.suite_runs()) == 1  # the first push's run, and no other
    assert (world.prod / "moved" / "new_name.txt").read_text() == "this machine's own"


def test_a_file_renamed_by_case_alone_is_not_in_its_own_way(world):
    """On a file system that folds case the new name is "already on disk": it
    is the tracked file itself. Held for that, this push and every one after
    it waited for a person."""
    if not (world.prod / "CHECK.PY").exists():
        pytest.skip("this file system tells Notes.md from notes.md")
    world.push("a file", **{"Notes.md": "words\n"})
    assert world.cycle()["verdict"] == cs.LIVE
    git(world.laptop, "mv", "Notes.md", "notes.md")
    newest = world.push("the same file, in small letters")

    out = world.cycle()

    assert out["verdict"] == cs.LIVE, out["reason"]
    assert World.head(world.prod) == newest


def test_a_folder_the_push_turns_into_a_file_is_in_the_way_only_with_something_untracked_in_it(world):
    world.push("a folder", **{"thing/a.txt": "a\n"})
    assert world.cycle()["verdict"] == cs.LIVE
    git(world.laptop, "rm", "-r", "--quiet", "thing")
    newest = world.push("the folder becomes a file", thing="now a file\n")
    (world.prod / "thing" / "mine.txt").write_text("this machine's own")

    out = world.cycle()

    assert out["verdict"] == cs.HELD and "thing/mine.txt" in out["reason"]
    assert len(world.suite_runs()) == 1  # the first push's run, and no other

    (world.prod / "thing" / "mine.txt").unlink()
    world.clock.forward(minutes=5)
    out = world.cycle()

    assert out["verdict"] == cs.LIVE, out["reason"]
    assert World.head(world.prod) == newest and (world.prod / "thing").read_text() == "now a file\n"


def test_the_modules_a_push_takes_away_are_named_as_import_names_them(world):
    files = ("pkg/__init__.py", "pkg/a.py", "pkg/sub/__init__.py", "pkg/sub/b.py", "top.py")
    others = ("pkg/data.json", "pkg/not-a-module.py", "pkg/kept.py")
    old = world.push("modules", **dict.fromkeys(files + others, "x = 1\n"))
    git(world.laptop, "mv", "pkg/a.py", "pkg/renamed.py")
    gone = ("pkg/sub/__init__.py", "pkg/sub/b.py", "top.py", "pkg/data.json", "pkg/not-a-module.py")
    new = world.push("take them away", **dict.fromkeys(gone))
    cs.fetch(world.prod)

    assert cs.deleted_modules(world.prod, old, new) == ["pkg.a", "pkg.sub", "pkg.sub.b", "top"]
    assert cs.deleted_modules(world.prod, world.first, old) == []


def test_the_merge_itself_never_writes_over_an_ignored_file(world, monkeypatch):
    """The look before the suite and the merge after it are minutes apart. By
    default `git merge` replaces an ignored file with the commit's and says
    nothing: this one is told not to."""
    mine = world.prod / "ignored" / "state.json"
    theirs = world.laptop / "ignored" / "state.json"
    theirs.parent.mkdir()
    theirs.write_text("the push's")
    git(world.laptop, "add", "--force", "ignored/state.json")
    git(world.laptop, "commit", "--quiet", "-m", "a state file, forced in")
    git(world.laptop, "push", "--quiet", "origin", "main")
    monkeypatch.setattr(cs, "in_the_way", lambda *a: [])  # as if the file appeared while the suite ran
    mine.parent.mkdir()
    mine.write_text("this machine's own")

    out = world.cycle()

    assert out["verdict"] == cs.MERGE_FAILED and "git would not merge it" in out["reason"]
    assert mine.read_text() == "this machine's own"
    assert World.head(world.prod) == world.first
    assert world.cards.live_cards == [] and "live" not in world.state()


def test_commits_made_here_and_not_pushed_are_left_alone(world):
    git(world.prod, "commit", "--quiet", "--allow-empty", "-m", "made on this machine")
    local = World.head(world.prod)

    out = world.cycle()

    assert out["verdict"] == cs.AHEAD and out["ahead"] == 1
    assert World.head(world.prod) == local and world.suite_runs() == []
    assert World.head(world.laptop) == world.first  # and nothing was pushed from here
    assert git(world.origin, "rev-parse", "main") == world.first


def test_a_main_that_diverged_is_never_forced(world):
    git(world.prod, "commit", "--quiet", "--allow-empty", "-m", "made on this machine")
    local = World.head(world.prod)
    pushed = world.push("made on the laptop")

    out = world.cycle()

    assert out["verdict"] == cs.DIVERGED and out["ahead"] == 1 and out["behind"] == 1
    assert World.head(world.prod) == local
    assert git(world.origin, "rev-parse", "main") == pushed
    assert world.suite_runs() == [] and world.cards.live_cards == world.cards.not_applied_cards == []
    assert world.state()["diverged_since"] == "2026-12-14T12:00:00+00:00"


# ---------------------------------------------------------------------------
# The checkout changed while the suite ran
# ---------------------------------------------------------------------------

_WHILE_TESTING = {
    "a commit": "subprocess.run(git + ['commit', '--quiet', '--allow-empty', '-m', 'made during the run'], check=True)",
    "another branch": "subprocess.run(git + ['checkout', '--quiet', '-b', 'feat/begun-meanwhile'], check=True)",
    "an edit": "open(os.path.join(prod, 'check.py'), 'a').write('# edited during the run\\n')",
}


@pytest.mark.parametrize("what", sorted(_WHILE_TESTING))
def test_a_checkout_that_changed_during_the_run_is_not_merged_into(world, what):
    pushed = world.push("a push")
    meanwhile = (
        "import os, subprocess, sys\n"
        "prod = sys.argv[1]\n"
        "os.environ.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1')\n"
        "git = ['git', '-C', prod, '-c', 'user.name=t', '-c', 'user.email=t@example.invalid']\n" + _WHILE_TESTING[what]
    )

    out = world.cycle(test_command=[sys.executable, "-c", meanwhile, str(world.prod)])

    assert out["verdict"] == cs.MOVED and "passed its tests and was not merged" in out["reason"]
    assert not git(world.prod, "branch", "--contains", pushed)  # the push is in no branch of this checkout
    assert world.cards.live_cards == [] and "live" not in world.state()
    assert world.leftovers() == []
    if what == "an edit":
        assert (world.prod / "check.py").read_text().endswith("# edited during the run\n")
    if what == "another branch":
        assert git(world.prod, "symbolic-ref", "--short", "HEAD") == "feat/begun-meanwhile"


# ---------------------------------------------------------------------------
# The temporary worktree
# ---------------------------------------------------------------------------


def test_the_worktree_is_removed_when_the_suite_cannot_be_started(world):
    world.push("a push")

    out = world.cycle(test_command=[str(world.tmp / "no-such-interpreter"), "-m", "pytest"])

    assert out["verdict"] == cs.TEST_ERROR and "could not be started" in out["reason"]
    assert World.head(world.prod) == world.first
    assert world.leftovers() == [] and len(world.worktrees()) == 1
    # not the commit's fault: no refusal on file, nobody told a test failed
    assert "failed" not in world.state() and world.cards.not_applied_cards == []


def test_the_worktree_is_removed_when_the_cycle_itself_raises(world, monkeypatch):
    world.push("a push")

    def boom(*_a, **_k):
        raise RuntimeError("a bug of this job's own")

    monkeypatch.setattr(cs, "run_suite", boom)

    with pytest.raises(RuntimeError, match="a bug of this job's own"):
        world.cycle()

    assert world.leftovers() == [] and len(world.worktrees()) == 1
    assert World.head(world.prod) == world.first
    # and the lock is free again: the next start is not a "busy"
    monkeypatch.undo()


def test_a_cycle_that_died_leaves_a_marker_that_keeps_its_first_time(world, monkeypatch):
    """A cycle that raises at every start writes "testing" again each time: with
    a fresh time on it the health check would read a running suite for good."""
    world.push("a push")
    real = cs.run_suite
    monkeypatch.setattr(cs, "run_suite", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("dies")))
    with pytest.raises(RuntimeError):
        world.cycle()
    first = world.state()["in_progress"]["since"]
    world.clock.forward(minutes=5)
    with pytest.raises(RuntimeError):
        world.cycle()

    assert world.state()["in_progress"]["since"] == first == "2026-12-14T12:00:00+00:00"

    monkeypatch.setattr(cs, "run_suite", real)
    assert world.cycle()["verdict"] == cs.LIVE
    assert "in_progress" not in world.state()


def test_what_a_killed_cycle_left_is_cleaned_at_the_next_start(world):
    root = cs.worktrees_root(world.prod)
    root.mkdir(parents=True)
    git(world.prod, "worktree", "add", "--quiet", "--detach", str(root / "code-sync-0123456789"), "HEAD")
    (root / "code-sync-0123456789" / "half-written.txt").write_text("x")
    (root / "code-sync-not-a-worktree").mkdir()
    (root / "code-sync-not-a-worktree" / "junk").write_text("x")
    git(world.prod, "worktree", "add", "--quiet", "--detach", str(root / "agent-of-a-session"), "HEAD")

    out = world.cycle()

    assert out["verdict"] == cs.UP_TO_DATE
    assert world.leftovers() == ["agent-of-a-session"]  # somebody else's worktree is not this job's to remove
    assert len(world.worktrees()) == 2


_IMPORTS_IT = "import pkg.value, sys; print(pkg.value.__file__); sys.exit(pkg.value.VALUE != 1)"
_STARTS_A_PROCESS_THAT_IMPORTS_IT = (
    "import subprocess, sys; "
    f"sys.exit(subprocess.run([sys.executable, '-c', {_IMPORTS_IT!r}], cwd=sys.argv[1]).returncode)"
)


@pytest.mark.parametrize(
    "suite", [_IMPORTS_IT, _STARTS_A_PROCESS_THAT_IMPORTS_IT], ids=["the suite", "a process it starts"]
)
def test_the_suite_tests_the_candidates_modules_not_the_ones_production_runs(world, monkeypatch, suite):
    """The job runs with PYTHONPATH = the production checkout (launchd), and
    the interpreter's editable install points there too. A suite that imported
    THOSE modules would pass on the code already running: here the candidate
    alone holds the planted failure, and the run must see it. Also from a
    process a test starts in another directory (the suite's own is the
    worktree; such a child has only PYTHONPATH to go by)."""
    elsewhere = world.tmp / "elsewhere"
    elsewhere.mkdir()
    command = [sys.executable, "-c", suite, str(elsewhere)]
    world.push("a package", **{"pkg/__init__.py": "", "pkg/value.py": "VALUE = 1\n"})
    assert world.cycle(test_command=command)["verdict"] == cs.LIVE
    monkeypatch.setenv("PYTHONPATH", str(world.prod))
    world.push("plant a failure in the candidate", **{"pkg/value.py": "VALUE = 2\n"})

    out = world.cycle(test_command=command)

    assert out["verdict"] == cs.TESTS_FAILED
    seen = world.state()["failed"]["output_tail"].strip()
    assert Path(seen).parent.parent.name.startswith(cs.WORKTREE_PREFIX), seen
    assert (world.prod / "pkg" / "value.py").read_text() == "VALUE = 1\n"


def test_a_module_that_would_come_from_elsewhere_stops_the_run_before_it_starts(world):
    """`time` is the interpreter's own whatever the path says: a tree with a
    top-level time.py would be tested with a module that is not its own. The
    same question catches a package the editable install wins."""
    world.push("a module python will not import from the tree", **{"time.py": "VALUE = 1\n"})

    out = world.cycle()

    assert out["verdict"] == cs.TEST_ERROR
    assert "would not import the candidate's own modules: time (built-in)" in out["reason"]
    assert world.suite_runs() == [] and World.head(world.prod) == world.first
    assert world.leftovers() == []


# ---------------------------------------------------------------------------
# The interpreter's install of another checkout
# ---------------------------------------------------------------------------

# The finder setuptools writes into site-packages for an editable install
# (`__editable___<project>_finder.py`, setuptools 80), cut to what decides an
# import: a top-level name of MAPPING, and (the hole) an immediate child of
# one, looked for in the mapped folder whatever the import path says.
_FINDER = """\
import sys
from importlib.machinery import PathFinder
from importlib.util import spec_from_file_location
from pathlib import Path

MAPPING = __MAPPING__
NAMESPACES = {}
PATH_PLACEHOLDER = __name__ + ".__path_hook__"


class _EditableFinder:
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname in MAPPING:
            folder = Path(MAPPING[fullname])
            for candidate in (folder / "__init__.py", folder.with_suffix(".py")):
                if candidate.exists():
                    return spec_from_file_location(fullname, candidate)
            return None
        parent, _, _child = fullname.rpartition(".")
        if parent and parent in MAPPING:
            return PathFinder.find_spec(fullname, path=[MAPPING[parent]])
        return None


class _EditableNamespaceFinder:
    @classmethod
    def _path_hook(cls, path):
        if path == PATH_PLACEHOLDER:
            return cls
        raise ImportError

    @classmethod
    def find_spec(cls, fullname, target=None):
        return None


def install():
    if not any(finder == _EditableFinder for finder in sys.meta_path):
        sys.meta_path.append(_EditableFinder)
    if not any(hook == _EditableNamespaceFinder._path_hook for hook in sys.path_hooks):
        sys.path_hooks.append(_EditableNamespaceFinder._path_hook)
    if PATH_PLACEHOLDER not in sys.path:
        sys.path.append(PATH_PLACEHOLDER)
"""


_INSTALLS = itertools.count()


@pytest.fixture(scope="module")
def _an_environment(tmp_path_factory) -> Path:
    """An environment of its own (the standard library's, no package in it)."""
    root = tmp_path_factory.mktemp("code-sync-environment")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root / "venv")], check=True)  # noqa: S603
    return root / "venv"


@pytest.fixture
def installed_elsewhere(_an_environment):
    """Give the environment an editable install: ``install(project, {package: folder})``
    answers the interpreter. Each test's installs are taken out again."""
    (site,) = (_an_environment / "lib").glob("python*/site-packages")
    written: list[Path] = []

    def install(project: str, mapping: dict[str, Path]) -> Path:
        # A name of its own for every install: python keeps a compiled copy by the file's name,
        # second and size, and two tests write a finder of one size inside one second. The
        # second then ran with the first one's MAPPING (found by a real cycle on this suite).
        finder = site / f"__editable___{project}_{next(_INSTALLS)}_finder.py"
        finder.write_text(_FINDER.replace("__MAPPING__", repr({name: str(where) for name, where in mapping.items()})))
        pth = site / f"__editable__.{project}.pth"
        pth.write_text(f"import {finder.stem}; {finder.stem}.install()\n")
        written.extend([finder, pth])
        return _an_environment / "bin" / "python"

    yield install
    for path in written:
        path.unlink(missing_ok=True)


def _a_checkout_with(root: Path, **files: str) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def test_an_install_of_another_checkout_answers_for_a_module_the_candidate_lacks_until_the_hook(
    tmp_path, installed_elsewhere
):
    """The working directory and PYTHONPATH settle every module the candidate
    HAS. For one it deleted, the install answered with the other checkout's
    copy: the candidate's tests passed on a module production would not have."""
    production = _a_checkout_with(tmp_path / "production", **{"pkg/__init__.py": "", "pkg/gone.py": "VALUE = 1\n"})
    another = _a_checkout_with(tmp_path / "another", **{"otherthing/__init__.py": "NAME = 'another project'\n"})
    installed_elsewhere("another", {"otherthing": another / "otherthing"})
    python = installed_elsewhere("thing", {"pkg": production / "pkg"})
    tree = _a_checkout_with(tmp_path / "tree", **{"pkg/__init__.py": ""})
    (tmp_path / "hook").mkdir()

    # the hole, on this interpreter: without it the rest of this test would prove nothing
    bare = cs.suite_environment(tree, python)
    assert cs.imported_from_elsewhere(tree, python, bare, gone=["pkg.gone", "pkg.never_was"]) == [
        f"pkg.gone, which the push deletes ({production / 'pkg' / 'gone.py'})"
    ]

    env = cs.suite_environment(tree, python, cs.write_site_hook(tmp_path / "hook", tree))

    assert cs.imported_from_elsewhere(tree, python, env, gone=["pkg.gone", "pkg.never_was"]) == []
    # the install of a project that is not the candidate's is nobody's to take away
    asked = "import otherthing, sys; print(otherthing.NAME, [f.__module__ for f in sys.meta_path if 'editable' in f.__module__])"
    out = subprocess.run([str(python), "-c", asked], cwd=tree, env=env, capture_output=True, text=True, check=True)  # noqa: S603
    said, _, finders = out.stdout.strip().partition(" [")
    assert said == "another project" and finders.count("__editable___") == 1 and "__editable___another_" in finders


def test_the_hook_runs_the_sitecustomize_the_interpreter_would_have_run(tmp_path):
    """Python runs ONE sitecustomize, the first on its path, and that is the
    hook now. This machine's interpreter has one of its own (Homebrew's, in
    its standard library): the suite must start as every other process of the
    interpreter does, so the hook runs the one that comes next on the path."""
    python = Path(sys.executable)
    tree = _a_checkout_with(tmp_path / "tree", **{"pkg/__init__.py": ""})
    own = _a_checkout_with(tmp_path / "own", **{"sitecustomize.py": "import sys\nsys.the_next_one_ran = True\n"})
    (tmp_path / "hook").mkdir()
    env = cs.suite_environment(tree, python, cs.write_site_hook(tmp_path / "hook", tree))
    env["PYTHONPATH"] += os.pathsep + str(own)  # the next sitecustomize on the path, before the interpreter's
    asked = "import sys, sitecustomize; print(getattr(sys, 'the_next_one_ran', False), sitecustomize.__file__)"

    out = subprocess.run([str(python), "-c", asked], cwd=tree, env=env, capture_output=True, text=True, check=True)  # noqa: S603

    assert out.stdout.split() == ["True", str(tmp_path / "hook" / "sitecustomize.py")]


_STILL_IMPORTS_IT = "import pkg.gone"
_A_PROCESS_THAT_STILL_IMPORTS_IT = (
    f"import subprocess, sys; sys.exit(subprocess.run([sys.executable, '-c', {_STILL_IMPORTS_IT!r}]).returncode)"
)
_IS_IT_GONE = "import importlib.util, sys; sys.exit(importlib.util.find_spec('pkg.gone') is not None)"
_IS_THE_PACKAGE_GONE = "import importlib.util, sys; sys.exit(importlib.util.find_spec('pkg') is not None)"
_THE_MODULE, _THE_PACKAGE = ("pkg/gone.py",), ("pkg/gone.py", "pkg/__init__.py")


@pytest.mark.parametrize(
    ("deleted", "suite", "verdict"),
    [
        (_THE_MODULE, _STILL_IMPORTS_IT, cs.TESTS_FAILED),
        (_THE_MODULE, _A_PROCESS_THAT_STILL_IMPORTS_IT, cs.TESTS_FAILED),
        (_THE_MODULE, _IS_IT_GONE, cs.LIVE),
        (_THE_PACKAGE, "import pkg", cs.TESTS_FAILED),
        (_THE_PACKAGE, _IS_THE_PACKAGE_GONE, cs.LIVE),
    ],
    ids=[
        "something still imports it",
        "a process the suite starts imports it",
        "a test that it is gone",
        "the whole package, still imported",
        "the whole package, a test that it is gone",
    ],
)
def test_a_module_the_push_deletes_is_gone_for_its_suite(world, installed_elsewhere, deleted, suite, verdict):
    """The interpreter's editable install points at the production checkout,
    which holds the module until the push is merged. A push that deletes a
    module something still imports must fail here, not in production; and the
    project's own guard for a deleted module (`find_spec(...) is None`) must
    pass here, or no module could ever be deleted from another machine."""
    python = installed_elsewhere("thing", {"pkg": world.prod / "pkg"})
    world.push("a package", **{"pkg/__init__.py": "", "pkg/gone.py": "VALUE = 1\n"})
    assert world.cycle(python=python)["verdict"] == cs.LIVE
    world.push("delete it", **dict.fromkeys(deleted))

    out = world.cycle(test_command=[str(python), "-c", suite], python=python)

    assert out["verdict"] == verdict, out["reason"]
    if verdict == cs.TESTS_FAILED:
        missing = "pkg.gone" if deleted == _THE_MODULE else "pkg"
        assert f"ModuleNotFoundError: No module named '{missing}'" in world.state()["failed"]["output_tail"]
        assert (
            world.prod / "pkg" / "gone.py"
        ).exists()  # production still holds it: that copy was not the one imported
    else:
        assert not (world.prod / "pkg" / "gone.py").exists()


def test_a_module_deleted_from_a_folder_with_no_init_is_asked_about_like_any_other(world):
    """`scripts/data` is such a folder. python builds its path from the parent
    in sys.modules, and the question was asked without one: KeyError, the
    push refused before its suite ran, and the same again every hour."""
    files = ("pkg/__init__.py", "pkg/loose/a.py", "pkg/loose/b.py", "looser/a.py", "looser/b.py")
    world.push("a package with a folder that has no __init__", **dict.fromkeys(files, "VALUE = 1\n"))
    assert world.cycle()["verdict"] == cs.LIVE
    newest = world.push("delete a module from each", **{"pkg/loose/a.py": None, "looser/a.py": None})
    cs.fetch(world.prod)
    assert cs.deleted_modules(world.prod, world.head(world.prod), newest) == ["looser.a", "pkg.loose.a"]

    out = world.cycle()

    assert out["verdict"] == cs.LIVE, out["reason"]


@pytest.mark.parametrize(
    ("before", "after"),
    [("pkg/thing.py", "pkg/thing/__init__.py"), ("pkg/thing/__init__.py", "pkg/thing.py")],
    ids=["a module becomes a package", "a package becomes a module"],
)
def test_a_module_the_push_deletes_and_the_candidate_still_has_is_the_candidates_own(world, before, after):
    """The file is deleted, the NAME is not: it is found in the candidate's own
    tree, which is no way back to production's modules."""
    world.push("a package", **{"pkg/__init__.py": "", before: "VALUE = 1\n"})
    assert world.cycle()["verdict"] == cs.LIVE
    git(world.laptop, "rm", "--quiet", before)
    newest = world.push("the same name, another shape", **{after: "VALUE = 2\n"})
    cs.fetch(world.prod)
    assert cs.deleted_modules(world.prod, world.head(world.prod), newest) == ["pkg.thing"]

    out = world.cycle()

    assert out["verdict"] == cs.LIVE, out["reason"]


def test_a_hook_that_did_not_take_the_install_away_stops_the_run_before_it_starts(
    world, installed_elsewhere, monkeypatch
):
    """The hook is asked, not trusted: python goes on without a sitecustomize
    that raised, and a suite started then would test production's modules."""
    python = installed_elsewhere("thing", {"pkg": world.prod / "pkg"})
    world.push("a package", **{"pkg/__init__.py": "", "pkg/gone.py": "VALUE = 1\n"})
    assert world.cycle(python=python)["verdict"] == cs.LIVE
    pushed = world.push("delete the module", **{"pkg/gone.py": None})
    monkeypatch.setattr(cs, "_SITE_HOOK", "raise RuntimeError('a hook that does nothing', __WORKTREE__)\n")

    out = world.cycle(python=python)

    assert out["verdict"] == cs.TEST_ERROR
    assert "pkg.gone, which the push deletes" in out["reason"]
    assert len(world.suite_runs()) == 1 and World.head(world.prod) != pushed  # the first push's run, and no other
    assert "failed" not in world.state() and world.cards.not_applied_cards == []


def test_this_interpreters_own_install_is_taken_off_the_suites_import_path(tmp_path):
    """The same, on the interpreter running this suite and the install it
    really has: the one the job runs candidates with on the machine that
    matters. Asked of a new process with no hook, because the process running
    this test may itself be a candidate's suite with the hook applied."""
    python = Path(sys.executable)
    tree = tmp_path / "tree"
    tree.mkdir()
    (tmp_path / "hook").mkdir()
    bare = cs.suite_environment(tree, python)
    listing = (
        "import json, sys\n"
        "homes = [sys.modules.get(str(getattr(f, '__module__', ''))) for f in sys.meta_path]\n"
        "print(json.dumps({n: str(w) for h in homes if h and h.__name__.startswith('__editable__')"
        " for n, w in getattr(h, 'MAPPING', {}).items()}))"
    )
    out = subprocess.run([str(python), "-c", listing], cwd=tree, env=bare, capture_output=True, text=True, check=True)  # noqa: S603
    children = [
        f"{name}.{module.stem}"
        for name, where in sorted(json.loads(out.stdout).items())
        if Path(where).is_dir()
        for module in sorted(Path(where).glob("*.py"))
        if module.stem != "__init__" and module.stem.isidentifier()
    ]
    if not children:
        pytest.skip("this interpreter has no editable install of a package with a module in it")
    gone = children[0]
    (tree / gone.split(".")[0]).mkdir()
    (tree / gone.split(".")[0] / "__init__.py").write_text("")

    assert cs.imported_from_elsewhere(tree, python, bare, gone=[gone]) != []  # the hole is this interpreter's own

    env = cs.suite_environment(tree, python, cs.write_site_hook(tmp_path / "hook", tree))

    assert cs.imported_from_elsewhere(tree, python, env, gone=[gone]) == []


def test_the_suites_environment_is_built_not_inherited(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "a-key-of-this-machine")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "a-token")
    monkeypatch.setenv("PYTHONPATH", "/the/production/checkout")
    monkeypatch.setenv("HOME", "/Users/somebody")

    env = cs.suite_environment(tmp_path / "tree", Path("/venv/bin/python"))
    hooked = cs.suite_environment(tmp_path / "tree", Path("/venv/bin/python"), tmp_path / "hook")

    assert env["PYTHONPATH"] == str(tmp_path / "tree")
    # the hook's folder first: python finds its sitecustomize there
    assert hooked["PYTHONPATH"].split(os.pathsep) == [str(tmp_path / "hook"), str(tmp_path / "tree")]
    assert env["HOME"] == "/Users/somebody"
    assert env["PATH"].split(os.pathsep)[0] == "/venv/bin"
    assert env["NOTIFY_DISABLED"] == "1" and env["SERIEA_TEST_RUN"] == "1"
    assert not {"ODDS_API_KEY", "TELEGRAM_BOT_TOKEN"} & set(env)


def test_the_default_suite_is_the_projects_pytest_with_the_interpreter_it_is_handed():
    command = cs.default_test_command(Path("/venv/bin/python"))

    assert command[:3] == ["/venv/bin/python", "-m", "pytest"]
    assert "no:cacheprovider" in command and f"--maxfail={cs.FAILING_KEPT}" in command


def test_the_failing_tests_are_read_from_pytests_summary_and_nothing_else():
    output = "\n".join(
        [
            "ERROR    scripts.pipeline.notify:notify.py:812 Telegram send failed",  # a captured log line
            "FAILED tests/test_a.py::test_one - assert 1 == 2",
            "FAILED tests/test_a.py::test_two[x - y] - ValueError: bad - worse",
            "ERROR tests/test_b.py - ImportError: No module named 'nope'",
            "FAILED tests/test_a.py::test_one - assert 1 == 2",
            "FAILED to load the thing",
            "3 failed, 1 error in 2.00s",
        ]
    )

    assert cs.failing_tests(output) == [
        "tests/test_a.py::test_one",
        "tests/test_a.py::test_two[x - y]",
        "tests/test_b.py",
    ]


# ---------------------------------------------------------------------------
# One cycle at a time, and the state file
# ---------------------------------------------------------------------------


def test_a_second_cycle_while_one_runs_does_nothing(world):
    world.push("a push")
    cs.LOCK_PATH.parent.mkdir(parents=True)
    with open(cs.LOCK_PATH, "w") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)

        out = world.cycle()

        assert out == {"verdict": cs.BUSY, "reason": "another cycle holds the lock"}
        assert not cs.STATE_PATH.exists()
        assert World.head(world.prod) == world.first and world.suite_runs() == []
        assert cs.forget_failures().startswith("a cycle is running")

    assert world.cycle()["verdict"] == cs.LIVE


def test_the_lock_says_whether_a_cycle_is_running(world):
    assert cs.cycle_running() is False  # no cycle ever ran: no lock file, and none made by asking
    assert not cs.LOCK_PATH.exists()

    with cs.cycle_lock() as mine:
        assert mine and cs.cycle_running() is True

    assert cs.cycle_running() is False
    with cs.cycle_lock() as mine:  # asking took nothing from the next start
        assert mine


def test_the_state_file_is_whole_json_with_no_temp_file_beside_it(world):
    world.push("break it", BROKEN="yes")
    world.cycle()

    assert sorted(path.name for path in cs.STATE_PATH.parent.iterdir()) == [".code_sync.lock", "code_sync_state.json"]
    state = json.loads(cs.STATE_PATH.read_text())
    assert state == cs.read_state(cs.STATE_PATH)
    assert {"last_cycle_at", "verdict", "reason", "head", "origin", "branch", "behind", "failed"} <= set(state)
    assert cs.parse_time(state["last_cycle_at"]) == T0


def test_no_state_yet_is_not_a_state_that_cannot_be_read(tmp_path):
    path = tmp_path / "code_sync_state.json"
    assert cs.read_state(path) is None

    path.write_text('{"verdict": "live", "reas')
    with pytest.raises(cs.StateUnreadable, match="is not JSON"):
        cs.read_state(path)

    path.write_text("[]")
    with pytest.raises(cs.StateUnreadable, match="holds a list"):
        cs.read_state(path)


def test_a_state_file_that_cannot_be_read_is_started_again(world, caplog):
    cs.STATE_PATH.parent.mkdir(parents=True)
    cs.STATE_PATH.write_text("{cut off")

    with caplog.at_level("WARNING", logger="code_sync"):
        out = world.cycle()

    assert out["verdict"] == cs.UP_TO_DATE and world.state()["verdict"] == cs.UP_TO_DATE
    assert "starting from nothing" in caplog.text and "is not JSON" in caplog.text


def test_a_fetch_that_fails_is_put_on_file_with_when_it_began(world):
    git(world.prod, "checkout", "--quiet", "-b", "feat/x")
    world.push("a push")
    world.cycle()
    held_since = world.state()["held_since"]
    git(world.prod, "remote", "set-url", "origin", str(world.tmp / "gone.git"))

    world.clock.forward(minutes=5)
    out = world.cycle()

    assert out["verdict"] == cs.FETCH_ERROR and "git fetch --quiet failed" in out["reason"]
    assert out["fetch_error_since"] == "2026-12-14T12:05:00+00:00"
    # it says nothing about the checkout: the push that waits has waited since the same minute
    assert out["held_since"] == held_since
    assert world.cards.live_cards == world.cards.not_applied_cards == []

    world.clock.forward(minutes=5)
    assert world.cycle()["fetch_error_since"] == "2026-12-14T12:05:00+00:00"

    git(world.prod, "remote", "set-url", "origin", str(world.origin))
    world.clock.forward(minutes=5)
    back = world.cycle()

    assert back["verdict"] == cs.HELD and "fetch_error_since" not in back and back["held_since"] == held_since


def test_a_login_in_a_remotes_address_never_reaches_the_state_file():
    said = cs._last_line("remote: denied\nfatal: unable to access 'https://somebody:s3cret@example.invalid/x.git/'\n")

    assert "s3cret" not in said and "somebody" not in said
    assert said == "fatal: unable to access 'https://example.invalid/x.git/'"


def test_a_git_that_cannot_be_asked_is_an_error_on_file_not_a_crash(world, monkeypatch):
    world.push("a push")
    real = cs.head_sha

    def refuses(repo: Path) -> str:
        raise cs.GitError("git rev-parse HEAD gave no answer in 60s")

    monkeypatch.setattr(cs, "head_sha", refuses)
    out = world.cycle()

    assert out["verdict"] == cs.ERROR and out["reason"] == "git rev-parse HEAD gave no answer in 60s"
    assert out["error_since"] == "2026-12-14T12:00:00+00:00"
    assert world.suite_runs() == []

    monkeypatch.setattr(cs, "head_sha", real)
    world.clock.forward(minutes=5)
    assert world.cycle()["verdict"] == cs.LIVE
    assert "error_since" not in world.state()


def test_no_test_starts_a_cycle_on_the_real_checkout():
    with pytest.raises(RuntimeError, match="real checkout"):
        cs.run_cycle()


# ---------------------------------------------------------------------------
# A push that changes pyproject.toml
# ---------------------------------------------------------------------------

_NEW_PYPROJECT = '[project]\nname = "thing"\nversion = "2"\ndependencies = ["example"]\n'


def test_new_packages_are_tested_in_an_environment_of_their_own_then_installed_then_merged(world, monkeypatch):
    newest = world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})
    packages = Packages()
    asked_before_the_merge: list[str] = []
    real = cs.fast_forward

    def merge(repo: Path, sha: str) -> None:
        asked_before_the_merge.extend(packages.asked)
        real(repo, sha)

    monkeypatch.setattr(cs, "fast_forward", merge)

    out = world.cycle(dependencies=packages)

    assert out["verdict"] == cs.LIVE and World.head(world.prod) == newest
    # built before the tests, pinned once they passed, production listed and then brought to that set before
    # the merge, the project linked again after it
    assert packages.asked == ["build", "pinned", "production as it was", "apply", "relink"]
    assert asked_before_the_merge == ["build", "pinned", "production as it was", "apply"]
    assert len(world.suite_runs()) == 1
    assert world.state()["live"]["packages_updated"] is True
    assert world.cards.live_cards[0]["packages_updated"] is True


def test_a_push_that_leaves_pyproject_alone_installs_nothing(world):
    world.push("code only")
    packages = Packages()

    assert world.cycle(dependencies=packages)["verdict"] == cs.LIVE
    assert packages.asked == [] and world.state()["live"]["packages_updated"] is False


def test_new_packages_and_no_installer_is_held_with_the_reason(world):
    world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})

    out = world.cycle(dependencies=Packages(missing="uv was not found on this machine"))

    assert out["verdict"] == cs.HELD
    assert "changes pyproject.toml" in out["reason"] and "uv was not found" in out["reason"]
    assert World.head(world.prod) == world.first and world.suite_runs() == []


def test_packages_that_fail_their_tests_are_never_installed_in_production(world):
    world.push("a new dependency that breaks", **{"pyproject.toml": _NEW_PYPROJECT, "BROKEN": "yes"})
    packages = Packages()

    out = world.cycle(dependencies=packages)

    assert out["verdict"] == cs.TESTS_FAILED and packages.asked == ["build"]
    assert World.head(world.prod) == world.first


@pytest.mark.parametrize("step", ["build", "apply"])
def test_an_install_that_fails_leaves_production_alone_and_is_tried_again_after_an_hour(world, step):
    world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})

    failing = Packages(fail=step)
    out = world.cycle(dependencies=failing)

    assert out["verdict"] == cs.INSTALL_FAILED and f"{step} refused" in out["reason"]
    if step == "apply":  # an install that stopped half way: production's own packages again
        assert failing.asked[-2:] == ["apply", "put back"]
        assert out["reason"].endswith("production's packages were put back")
    assert World.head(world.prod) == world.first and world.leftovers() == []
    assert world.cards.live_cards == world.cards.not_applied_cards == []
    runs = len(world.suite_runs())
    assert runs == (0 if step == "build" else 1)

    # five minutes later: not tried again
    world.clock.forward(minutes=5)
    waiting = Packages()
    again = world.cycle(dependencies=waiting)

    assert again["verdict"] == cs.INSTALL_FAILED and again["tested"] is False
    assert again["retry_after"] == "2026-12-14T13:00:00+00:00"
    assert waiting.asked == [] and len(world.suite_runs()) == runs

    # after the hour it is, and this time it goes through
    world.clock.forward(minutes=60)
    assert world.cycle(dependencies=Packages())["verdict"] == cs.LIVE
    assert "not_applied" not in world.state()


def test_a_project_install_that_cannot_be_made_again_is_a_note_on_a_sync_that_happened(world):
    newest = world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})

    out = world.cycle(dependencies=Packages(fail="relink"))

    assert out["verdict"] == cs.LIVE and World.head(world.prod) == newest
    assert "relink refused" in world.state()["live"]["note"]


def test_a_checkout_switched_while_packages_are_installed_is_not_merged_into(world, monkeypatch):
    """The install into production takes its time, and `git merge` acts on
    whatever is checked out when it runs: a session that began a branch during
    the install had the push fast-forwarded onto that branch, under a card that
    said it was live, with `main` where it was."""
    pushed = world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})
    packages = Packages()
    install = packages.apply

    def apply(pinned: str) -> None:
        install(pinned)
        if pinned == Packages.CANDIDATE:
            git(world.prod, "checkout", "--quiet", "-b", "feat/begun-meanwhile")

    monkeypatch.setattr(packages, "apply", apply)

    out = world.cycle(dependencies=packages)

    assert out["verdict"] == cs.MOVED and "while its packages were installed" in out["reason"]
    assert out["reason"].endswith("production's packages were put back")
    assert packages.asked[-2:] == ["apply", "put back"]
    assert git(world.prod, "rev-parse", "feat/begun-meanwhile") == world.first  # no commit its session did not make
    assert git(world.prod, "rev-parse", "main") == world.first
    assert not git(world.prod, "branch", "--contains", pushed)
    assert world.cards.live_cards == [] and "live" not in world.state()


def test_a_merge_that_lands_on_another_branch_is_never_called_live(world, monkeypatch):
    """Between the last look and the merge there is a moment nothing can close;
    what happened in it is said, not called a sync."""
    world.push("a push")
    merge = cs.fast_forward

    def switched_just_before(repo: Path, sha: str) -> None:
        git(repo, "checkout", "--quiet", "-b", "feat/in-that-moment")
        merge(repo, sha)

    monkeypatch.setattr(cs, "fast_forward", switched_just_before)

    out = world.cycle()

    assert out["verdict"] == cs.MERGE_FAILED
    assert "merged into feat/in-that-moment, not main" in out["reason"]
    assert world.cards.live_cards == [] and "live" not in world.state()


def test_a_merge_that_is_refused_puts_productions_packages_back(world, monkeypatch):
    pushed = world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})
    merge = cs.fast_forward
    monkeypatch.setattr(cs, "fast_forward", lambda *_a: (_ for _ in ()).throw(cs.GitError("git said no")))
    packages = Packages()

    out = world.cycle(dependencies=packages)

    assert out["verdict"] == cs.MERGE_FAILED and "git said no" in out["reason"]
    assert out["reason"].endswith("production's packages were put back")
    assert packages.asked[-2:] == ["apply", "put back"] and "packages_left" not in world.state()

    # and when they cannot be: on file, for the health report, until a sync lands
    world.clock.forward(minutes=61)
    out = world.cycle(dependencies=Packages(fail="put back"))

    assert "could not be put back (put back refused)" in out["reason"]
    left = world.state()["packages_left"]
    assert left["sha"] == pushed and left["why"] == "put back refused"
    world.clock.forward(minutes=5)
    assert world.cycle(dependencies=Packages())["tested"] is False and "packages_left" in world.state()

    monkeypatch.setattr(cs, "fast_forward", merge)
    world.clock.forward(minutes=61)
    assert world.cycle(dependencies=Packages())["verdict"] == cs.LIVE
    assert "packages_left" not in world.state()


def test_a_git_that_stops_answering_after_the_install_puts_the_packages_back(world, monkeypatch):
    """Only the merge's own refusal was caught: a git that gave no answer to
    the look before it left production on the candidate's packages under a
    verdict that said nothing of packages."""
    world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})
    packages = Packages()
    install, look = packages.apply, cs.tracked_changes
    installed: list[str] = []

    def apply(pinned: str) -> None:
        install(pinned)
        installed.append(pinned)

    def silent_after_the_install(repo: Path) -> list[str]:
        if installed == [Packages.CANDIDATE]:
            raise cs.GitError("git status gave no answer in 60s")
        return look(repo)

    monkeypatch.setattr(packages, "apply", apply)
    monkeypatch.setattr(cs, "tracked_changes", silent_after_the_install)

    out = world.cycle(dependencies=packages)

    assert out["verdict"] == cs.MERGE_FAILED and "git status gave no answer in 60s" in out["reason"]
    assert out["reason"].endswith("production's packages were put back")
    assert packages.asked[-2:] == ["apply", "put back"]
    assert World.head(world.prod) == world.first and "unfinished" not in world.state()


class Killed(BaseException):
    """The cycle's process ending where it stands: nothing after it is run."""


def test_a_merge_nobody_could_confirm_is_said_by_the_next_cycle_that_can_ask(world, monkeypatch, tmp_path):
    """git merged, and gave no answer when asked where HEAD is. The cycle ended
    on "git could not be asked", the next found origin/main already here, and
    no record and no card ever said the push went live."""
    newest = world.push("a push")
    merge, ask, name = cs.fast_forward, cs.head_sha, cs.resolve
    silent: list[str] = []

    def fast_forward(repo: Path, sha: str) -> None:
        merge(repo, sha)
        silent.append(sha)

    def head_sha(repo: Path) -> str:
        if silent:
            raise cs.GitError("git rev-parse HEAD gave no answer in 60s")
        return ask(repo)

    def resolve(repo: Path, ref: str) -> str | None:
        if silent:
            raise cs.GitError("git rev-parse gave no answer in 60s")
        return name(repo, ref)

    monkeypatch.setattr(cs, "fast_forward", fast_forward)
    monkeypatch.setattr(cs, "head_sha", head_sha)
    monkeypatch.setattr(cs, "resolve", resolve)

    for _ in range(2):  # the cycle that merged, and one more that cannot ask either
        out = world.cycle()

        assert out["verdict"] == cs.ERROR and World.head(world.prod) == newest
        assert out["unfinished"]["sha"] == newest and "live" not in out
        assert world.cards.live_cards == []
        said = _check(tmp_path, out, now=world.clock.now)  # said at once, not after half an hour of a silent git
        assert said["status"] == "WARNING" and f"was applying {newest[:7]}" in said["detail"]
        world.clock.forward(minutes=5)

    silent.clear()
    out = world.cycle()

    assert out["verdict"] == cs.UP_TO_DATE and "unfinished" not in out
    live = out["live"]
    assert (live["old"], live["new"], live["commits"]) == (world.first, newest, 1)
    assert live["suite_said"] == "5 passed in 0.10s" and "note" not in live
    assert [card["subjects"] for card in world.cards.live_cards] == [["a push"]]

    world.cycle()
    assert len(world.cards.live_cards) == 1 and len(world.suite_runs()) == 1


@pytest.mark.parametrize("packages", [False, True], ids=["code alone", "with packages"])
def test_a_cycle_killed_after_the_merge_is_said_by_the_next(world, monkeypatch, packages):
    newest = world.push("a push", **({"pyproject.toml": _NEW_PYPROJECT} if packages else {}))
    merge = cs.fast_forward

    def merged_then_killed(repo: Path, sha: str) -> None:
        merge(repo, sha)
        raise Killed

    monkeypatch.setattr(cs, "fast_forward", merged_then_killed)
    with pytest.raises(Killed):
        world.cycle(dependencies=Packages())

    left = world.state()  # what was on file when it died: said before it was done
    assert left["in_progress"]["step"] == "merging" and left["unfinished"]["sha"] == newest
    assert "live" not in left

    monkeypatch.setattr(cs, "fast_forward", merge)
    world.clock.forward(minutes=5)
    after = Packages()
    out = world.cycle(dependencies=after)

    assert out["verdict"] == cs.UP_TO_DATE and "unfinished" not in out and "in_progress" not in out
    assert out["live"]["new"] == newest and out["live"]["packages_updated"] is packages
    # what the dead cycle left undone is done: the project's own install, when it had installed packages
    assert after.asked == (["relink"] if packages else []) and "note" not in out["live"]
    assert len(world.cards.live_cards) == 1 and len(world.suite_runs()) == 1


def test_a_merge_left_by_a_killed_cycle_is_found_on_main_whatever_is_checked_out_since(world, monkeypatch, tmp_path):
    newest = world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})
    merge = cs.fast_forward

    def merged_then_killed(repo: Path, sha: str) -> None:
        merge(repo, sha)
        raise Killed

    monkeypatch.setattr(cs, "fast_forward", merged_then_killed)
    with pytest.raises(Killed):
        world.cycle(dependencies=Packages())
    git(world.prod, "checkout", "--quiet", "-b", "feat/begun-since")

    world.clock.forward(minutes=5)
    out = world.cycle(dependencies=Packages(fail="relink"))

    assert out["verdict"] == cs.AHEAD or out["verdict"] == cs.UP_TO_DATE, out["reason"]
    assert out["live"]["new"] == newest and "relink refused" in out["live"]["note"]
    assert len(world.cards.live_cards) == 1
    said = _check(tmp_path, out, now=world.clock.now)
    assert said["status"] == "WARNING" and f"{newest[:7]} is live, and the cycle that merged it" in said["detail"]


def test_a_main_that_cannot_be_read_is_not_a_merge_that_did_not_land(world, monkeypatch):
    """Deleted on that answer, the record of a merge that DID land was gone,
    and with it the only trace that this machine runs the push."""
    newest = world.push("a push")
    merge, name = cs.fast_forward, cs.resolve

    def merged_then_killed(repo: Path, sha: str) -> None:
        merge(repo, sha)
        raise Killed

    monkeypatch.setattr(cs, "fast_forward", merged_then_killed)
    with pytest.raises(Killed):
        world.cycle()
    monkeypatch.setattr(cs, "fast_forward", merge)
    monkeypatch.setattr(cs, "resolve", lambda repo, ref: None if ref == "refs/heads/main" else name(repo, ref))

    out = world.cycle()

    assert out["verdict"] == cs.ERROR and "main could not be read" in out["reason"]
    assert out["unfinished"]["sha"] == newest and "live" not in out

    monkeypatch.setattr(cs, "resolve", name)
    assert world.cycle()["live"]["new"] == newest


def test_a_cycle_killed_before_the_merge_landed_has_the_push_tested_again(world, monkeypatch):
    newest = world.push("a push")
    merge = cs.fast_forward
    monkeypatch.setattr(cs, "fast_forward", lambda *_a: (_ for _ in ()).throw(Killed()))
    with pytest.raises(Killed):
        world.cycle()
    assert World.head(world.prod) == world.first and world.state()["unfinished"]["sha"] == newest

    monkeypatch.setattr(cs, "fast_forward", merge)
    out = world.cycle()

    assert out["verdict"] == cs.LIVE and World.head(world.prod) == newest
    assert "unfinished" not in out and "packages_left" not in out
    assert len(world.cards.live_cards) == 1 and len(world.suite_runs()) == 2


def test_a_cycle_killed_while_it_installed_packages_is_on_file_until_a_push_lands(world, monkeypatch, tmp_path):
    """The marker of a cycle that died is gone at the next cycle's first write,
    five minutes later, and the health report is taken every thirty."""
    newest = world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})
    dying = Packages()
    monkeypatch.setattr(dying, "apply", lambda _pinned: (_ for _ in ()).throw(Killed()))
    with pytest.raises(Killed):
        world.cycle(dependencies=dying)
    assert world.state()["in_progress"]["step"] == "installing packages in production"

    # the next cycle cannot apply the push (a session began a branch here): what the last one left is still said
    git(world.prod, "checkout", "--quiet", "-b", "feat/meanwhile")
    world.clock.forward(minutes=5)
    out = world.cycle(dependencies=Packages())

    assert out["verdict"] == cs.HELD and "unfinished" not in out
    left = out["packages_left"]
    assert left["sha"] == newest and left["in_part"] is True and "ended before it merged" in left["why"]
    said = _check(tmp_path, out, now=world.clock.now)
    assert said["status"] == "WARNING" and f"may hold packages of {newest[:7]}" in said["detail"]

    git(world.prod, "checkout", "--quiet", "main")
    world.clock.forward(minutes=5)
    out = world.cycle(dependencies=Packages())

    assert out["verdict"] == cs.LIVE and "packages_left" not in out


# ---------------------------------------------------------------------------
# A stop asked for while production is being changed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("during", ["the install", "the merge"])
def test_a_stop_asked_for_while_production_is_changed_is_obeyed_once_the_change_is_whole(world, monkeypatch, during):
    """launchd unloading the job is a SIGTERM. The handler raised wherever the
    cycle was, and `subprocess.run` kills its child on any exception: `uv pip
    install` half way through production's environment, `git merge` half way
    through the checkout."""
    pushed = world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})
    packages = Packages()
    install, merge = packages.apply, cs.fast_forward

    def apply(pinned: str) -> None:
        if during == "the install":
            cs._terminated(signal.SIGTERM, None)
        install(pinned)

    def fast_forward(repo: Path, sha: str) -> None:
        if during == "the merge":
            cs._terminated(signal.SIGTERM, None)
        merge(repo, sha)

    monkeypatch.setattr(packages, "apply", apply)
    monkeypatch.setattr(cs, "fast_forward", fast_forward)

    with pytest.raises(SystemExit) as stop:
        world.cycle(dependencies=packages)

    assert stop.value.code == 128 + signal.SIGTERM
    assert World.head(world.prod) == pushed and packages.asked[-1] == "relink"
    state = world.state()
    assert state["verdict"] == cs.LIVE and "in_progress" not in state
    assert (cs._Stop.held, cs._Stop.asked) == (False, 0)
    # the card is the next cycle's: the stop was obeyed before anybody was told
    assert world.cards.live_cards == [] and "unannounced_live" in state
    world.cycle()
    assert len(world.cards.live_cards) == 1


def test_a_stop_at_any_other_moment_ends_the_cycle_at_once(world, monkeypatch):
    world.push("a push")
    monkeypatch.setattr(cs, "run_suite", lambda *_a, **_k: cs._terminated(signal.SIGTERM, None))

    with pytest.raises(SystemExit) as stop:
        world.cycle()

    assert stop.value.code == 128 + signal.SIGTERM
    assert World.head(world.prod) == world.first and world.leftovers() == []
    assert cs._Stop.held is False


def test_a_cycle_that_raises_while_it_holds_a_stop_off_leaves_no_hold_standing(world, monkeypatch):
    world.push("a new dependency", **{"pyproject.toml": _NEW_PYPROJECT})
    packages = Packages()

    def a_stop_then_a_bug(_repo: Path) -> None:
        cs._terminated(signal.SIGTERM, None)
        raise RuntimeError("a bug of this job's own")

    monkeypatch.setattr(packages, "relink", a_stop_then_a_bug)

    with pytest.raises(RuntimeError):
        world.cycle(dependencies=packages)

    assert (cs._Stop.held, cs._Stop.asked) == (False, 0)


def test_no_test_reaches_the_real_uv(tmp_path):
    with pytest.raises(RuntimeError, match="a real uv call under pytest"):
        cs.UvDependencies(Path(sys.executable)).pinned(Path(sys.executable))


def test_a_tool_is_found_where_homebrew_keeps_it_when_the_path_is_launchds(tmp_path, monkeypatch):
    brew = tmp_path / "homebrew-bin"
    brew.mkdir()
    tool = brew / "uv"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", "/nowhere")
    monkeypatch.setattr(cs, "_TOOL_DIRS", (str(brew),))

    assert cs.find_tool("uv") == str(tool)
    assert cs.find_tool("a-tool-nobody-has") is None


# ---------------------------------------------------------------------------
# The cards: once each
# ---------------------------------------------------------------------------


def test_a_card_held_back_for_the_quiet_hours_is_sent_when_they_end_and_once(world):
    world.push("pushed at night")
    world.cards.answer = {"deferred": True}

    assert world.cycle()["verdict"] == cs.LIVE
    assert world.state()["unannounced_live"]["commits"] == 1
    assert "announced_at" not in world.state()["live"]

    # a second push lands before morning: one card will say both
    world.clock.forward(hours=1)
    world.push("pushed later that night")
    world.cycle()
    owed = world.state()["unannounced_live"]
    assert owed["commits"] == 2 and owed["old"] == world.first
    assert owed["subjects"] == ["pushed later that night", "pushed at night"]

    world.clock.forward(hours=8)
    world.cards.answer = {"telegram": True, "telegram_owed": False}
    world.cycle()

    assert world.cards.live_cards[-1]["commits"] == 2
    assert "unannounced_live" not in world.state()
    assert world.state()["live"]["announced_at"] == "2026-12-14T21:00:00+00:00"
    sent = len(world.cards.live_cards)

    world.cycle()
    assert len(world.cards.live_cards) == sent


def test_a_card_still_owed_is_told_with_the_next_sync_whatever_happened_between(world):
    """A commit made here by hand between two syncs moved HEAD off the commit
    the owed card was about: the card of the first sync was dropped for the
    second's."""
    world.push("pushed at night")
    world.cards.answer = {"deferred": True}
    assert world.cycle()["verdict"] == cs.LIVE

    (world.prod / "by-hand.txt").write_text("made on this machine")
    git(world.prod, "add", "by-hand.txt")
    git(world.prod, "commit", "--quiet", "-m", "made here by hand")
    git(world.prod, "push", "--quiet", "origin", "main")
    git(world.laptop, "pull", "--quiet", "--ff-only", "origin", "main")
    world.push("pushed in the morning")
    world.cards.answer = {"telegram": True, "telegram_owed": False}
    assert world.cycle()["verdict"] == cs.LIVE

    (card,) = world.cards.live_cards[-1:]
    assert card["subjects"] == ["pushed in the morning", "pushed at night"] and card["old"] == world.first


def test_a_card_telegram_did_not_take_is_offered_again_and_given_up_on(world, monkeypatch):
    monkeypatch.setattr(cs, "CARD_ATTEMPTS", 3)
    world.push("break it", BROKEN="yes")
    world.cards.answer = {"telegram": False, "macos": True, "telegram_owed": True}

    for _ in range(cs.CARD_ATTEMPTS + 3):
        world.cycle()
        world.clock.forward(minutes=5)

    assert len(world.cards.not_applied_cards) == cs.CARD_ATTEMPTS
    failed = world.state()["failed"]
    assert failed["card_given_up"] is True and "announced_at" not in failed
    assert len(world.suite_runs()) == 1


def test_a_card_offered_again_is_offered_to_telegram_alone(world, monkeypatch):
    seen: list[bool] = []

    def refused(**kw: Any) -> dict[str, Any]:
        seen.append(kw["telegram_only"])
        return {"telegram": False, "macos": not kw["telegram_only"], "telegram_owed": True}

    monkeypatch.setattr(N, "notify_code_not_applied", refused)
    world.push("break it", BROKEN="yes")

    for _ in range(3):
        world.cycle(cards=cs.TelegramCards())
        world.clock.forward(minutes=5)

    assert seen == [False, True, True]  # the desktop has it from the first try


def test_a_card_that_cannot_be_built_costs_neither_the_sync_nor_its_record(world, caplog):
    newest = world.push("a push")

    class Broken(Cards):
        def live(self, card):
            raise KeyError("a bug in the builder")

    with caplog.at_level("ERROR", logger="code_sync"):
        out = world.cycle(cards=Broken())

    assert out["verdict"] == cs.LIVE and World.head(world.prod) == newest
    assert world.state()["live"]["new"] == newest
    assert "card could not be built" in caplog.text and "a bug in the builder" in caplog.text

    world.cycle()  # the next cycle offers it again, to a builder that works

    assert len(world.cards.live_cards) == 1 and "unannounced_live" not in world.state()


def test_the_real_cards_are_built_from_what_a_cycle_puts_on_file(world, monkeypatch):
    """Through the real builders, in a process that may send nothing: built,
    not sent, and nothing left owed."""
    seen: list[tuple[str, dict]] = []
    for name in ("notify_code_live", "notify_code_not_applied"):
        real = getattr(N, name)
        monkeypatch.setattr(N, name, lambda _real=real, _name=name, **kw: (seen.append((_name, kw)), _real(**kw))[1])
    world.push("break it", BROKEN="yes")
    world.cycle(cards=cs.TelegramCards())
    world.push("mend it", BROKEN=None)
    world.cycle(cards=cs.TelegramCards())

    (failed_name, failed), (live_name, live) = seen
    assert failed_name == "notify_code_not_applied" and failed["subject"] == "break it"
    assert failed["failing"][0] == "tests/test_thing.py::test_it" and failed["timed_out_after_s"] is None
    assert failed["at_least"] is False
    assert live_name == "notify_code_live" and live["commits"] == 2 and live["subjects"] == ["mend it", "break it"]
    assert live["test_seconds"] >= 0 and live["packages_updated"] is False
    assert "unannounced_live" not in world.state() and "announced_at" in world.state()["live"]


def _by_day(mp) -> None:
    mp.setattr(N, "_is_quiet_hours", lambda prefs: False)


def _one_card(payloads: list[str]) -> str:
    """The transport is made to fail, and tries three times: one card, posted thrice."""
    assert payloads and len(set(payloads)) == 1, payloads
    return payloads[0]


def test_the_live_card_says_what_changed_in_plain_words(monkeypatch, tmp_path, _no_real_notifications):
    subjects = [f"change number {i} <b>&" for i in range(9)]

    def build(mp, tp):
        _by_day(mp)
        N.notify_code_live(commits=9, subjects=subjects, test_seconds=455.4, packages_updated=True)

    text = _one_card(_telegram_payloads(monkeypatch, _no_real_notifications, build, tmp_path))

    _assert_telegram_parseable(text, "code_live")
    assert text.count("New code is live") == 1
    assert "9 changes from GitHub are now running on the Mac mini." in text
    assert "change number 5 &lt;b&gt;&amp;" in text and "change number 6" not in text
    assert "<i>and 3 more</i>" in text
    assert "All tests passed (7m 35s) before it went live." in text
    assert "New Python packages were installed with it." in text


def test_the_not_applied_card_names_the_change_and_the_tests(monkeypatch, tmp_path, _no_real_notifications):
    failing = [f"tests/test_x.py::test_{i}[<a>&b]" for i in range(15)]

    def build(mp, tp):
        N.notify_code_not_applied(
            subject="rework <the> thing & more", author_date="2026-12-14T15:02:11+01:00", failing=failing, at_least=True
        )

    text = _one_card(_telegram_payloads(monkeypatch, _no_real_notifications, build, tmp_path))

    _assert_telegram_parseable(text, "code_not_applied")
    assert text.count("A code change was NOT applied") == 1
    assert "“rework &lt;the&gt; thing &amp; more” (14 Dec, 15:02) did not pass its tests on the Mac mini." in text
    block = text.split("<code>")[1].split("</code>")[0]
    assert block.splitlines() == [f"tests/test_x.py::test_{i}[&lt;a&gt;&amp;b]" for i in range(8)]
    assert "<i>and at least 7 more</i>" in text
    assert "The Mac mini keeps running the previous version." in text


def test_a_run_that_named_no_test_shows_its_last_lines_and_a_run_that_hung_says_so(
    monkeypatch, tmp_path, _no_real_notifications
):
    def crashed(mp, tp):
        N.notify_code_not_applied(
            subject="x",
            author_date="not a date",
            failing=[],
            output_tail="collecting ...\n\nImportError: <no> module\n",
        )

    text = _one_card(_telegram_payloads(monkeypatch, _no_real_notifications, crashed, tmp_path))
    _assert_telegram_parseable(text, "code_not_applied_tail")
    assert "“x” did not pass its tests" in text
    assert "<code>collecting ...\nImportError: &lt;no&gt; module</code>" in text

    def hung(mp, tp):
        N.notify_code_not_applied(subject="y", author_date="", failing=[], timed_out_after_s=1800.0, output_tail="....")

    monkeypatch.undo()
    text = _one_card(_telegram_payloads(monkeypatch, _no_real_notifications, hung, tmp_path))
    assert "did not finish its tests on the Mac mini: stopped after 30m 00s." in text
    assert "<code>" not in text


def _telegram_set_up(monkeypatch, tmp_path, hour: int) -> list[str]:
    """Telegram set up, quiet hours 23:00 to 07:00 (the machine's own), the
    clock at `hour`, and both transports replaced by a list of what they took."""
    sent: list[str] = []
    prefs = tmp_path / "notification_preferences.json"
    prefs.write_text(json.dumps({"quiet_hours": {"enabled": True, "start": "23:00", "end": "07:00"}}))
    monkeypatch.setattr(N, "_PREFS_PATH", prefs)
    monkeypatch.setattr(N, "now_local", lambda: datetime(2026, 12, 14, hour, 30))
    monkeypatch.setattr(N, "_sending_suppressed", lambda: False)
    monkeypatch.setattr(N, "_load_env_key", lambda key: "x" if str(key).startswith("TELEGRAM_") else "")
    monkeypatch.setattr(N, "_record_history", lambda *a, **k: None)
    monkeypatch.setattr(N, "_notify_macos", lambda *a, **k: sent.append("macos") or True)
    monkeypatch.setattr(N, "_notify_telegram", lambda *a, **k: sent.append("telegram") or True)
    return sent


def test_the_live_card_never_breaks_the_quiet_hours_and_is_not_lost_to_them(monkeypatch, tmp_path):
    sent = _telegram_set_up(monkeypatch, tmp_path, hour=2)

    assert N.notify_code_live(commits=1, subjects=["a change"], test_seconds=60) == {"deferred": True}
    assert sent == []  # nothing on any channel: the whole card waits for the morning

    monkeypatch.setattr(N, "now_local", lambda: datetime(2026, 12, 14, 7, 30))
    answer = N.notify_code_live(commits=1, subjects=["a change"], test_seconds=60)

    assert answer["telegram"] is True and answer["telegram_owed"] is False
    assert sent.count("telegram") == 1


def test_the_not_applied_card_is_an_alert_and_goes_out_in_the_quiet_hours(monkeypatch, tmp_path):
    sent = _telegram_set_up(monkeypatch, tmp_path, hour=2)

    answer = N.notify_code_not_applied(subject="a change", author_date="", failing=["tests/test_a.py::test_b"])

    assert sent.count("telegram") == 1 and answer["telegram"] is True and answer["telegram_owed"] is False


def test_neither_card_is_in_a_category_telegram_has_switched_off(monkeypatch, tmp_path):
    """`system` is off on Telegram (machine status): a card filed there is one
    the reader, who is not at this machine, never gets."""
    categories: list[str] = []
    monkeypatch.setattr(N, "notify", lambda *a, **k: categories.append(k["category"]) or {"suppressed": True})

    N.notify_code_live(commits=1, subjects=["a change"])
    N.notify_code_not_applied(subject="a change", author_date="", failing=[])

    assert categories == ["retrain", "alert"]
    assert all(N._DEFAULT_PREFERENCES["categories"][category]["telegram"] for category in categories)


def test_a_card_telegram_refused_is_still_owed(monkeypatch, tmp_path):
    _telegram_set_up(monkeypatch, tmp_path, hour=12)
    monkeypatch.setattr(N, "_notify_telegram", lambda *a, **k: False)

    assert N.notify_code_live(commits=1, subjects=["a change"])["telegram_owed"] is True
    assert N.notify_code_not_applied(subject="s", author_date="", failing=[])["telegram_owed"] is True


def test_a_card_sent_again_for_telegram_is_not_sent_to_the_desktop_twice(monkeypatch, tmp_path):
    """Offered every five minutes while Telegram is down, the whole card went to
    the desktop and into the history up to twelve times."""
    sent = _telegram_set_up(monkeypatch, tmp_path, hour=12)
    rows: list[tuple] = []
    monkeypatch.setattr(N, "_record_history", lambda *a, **_k: rows.append(a))
    monkeypatch.setattr(N, "_notify_telegram", lambda *_a, **_k: False)

    first = N.notify_code_not_applied(subject="s", author_date="", failing=[])
    again = N.notify_code_not_applied(subject="s", author_date="", failing=[], telegram_only=True)

    assert first["macos"] is True and first["telegram_owed"] is True
    assert again["macos"] is False and again["telegram_owed"] is True
    assert sent == ["macos"] and len(rows) == 1

    monkeypatch.setattr(N, "_notify_telegram", lambda *_a, **_k: sent.append("telegram") or True)
    taken = N.notify_code_live(commits=1, subjects=["a change"], telegram_only=True)

    assert taken["telegram"] is True and taken["telegram_owed"] is False
    assert sent == ["macos", "telegram"] and len(rows) == 2


def test_a_machine_with_no_telegram_owes_no_card(monkeypatch, tmp_path):
    _telegram_set_up(monkeypatch, tmp_path, hour=2)
    monkeypatch.setattr(N, "_load_env_key", lambda key: "")

    answer = N.notify_code_live(commits=1, subjects=["a change"])

    assert "deferred" not in answer and answer["telegram_owed"] is False


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def test_forgetting_the_failed_commit_has_it_tested_again(world):
    """A test that failed for a reason of this machine's (a full disk, a job
    writing the tree) is not the commit's: `--retry` has it tested again."""
    assert cs.forget_failures() == "nothing on file to forget"
    world.push("break it", BROKEN="yes")
    world.cycle()
    assert world.cycle()["tested"] is False

    assert cs.forget_failures() == "forgot failed"
    assert world.cycle()["tested"] is True
    assert len(world.suite_runs()) == 2 and len(world.cards.not_applied_cards) == 2

    world.push("mend it", BROKEN=None)
    world.cycle()
    assert cs.forget_failures() == "no failed commit on file"

    # and the two notes on the environment, once a person has put it right
    state = world.state()
    state["packages_left"] = {"sha": "e" * 40, "why": "uv refused"}
    state["live"]["note"] = "the project's own install could not be made again (uv refused)"
    cs.STATE_PATH.write_text(json.dumps(state))
    assert cs.forget_failures() == "forgot packages_left and the note on the project's own install"
    assert "packages_left" not in world.state() and "note" not in world.state()["live"]


def test_the_status_command_prints_the_file_and_runs_nothing(world, capsys):
    assert cs.main(["--status"]) == 0
    assert "No cycle has run on this machine yet." in capsys.readouterr().out

    world.cycle()

    assert cs.main(["--status"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == cs.UP_TO_DATE

    cs.STATE_PATH.write_text("{")
    assert cs.main(["--status"]) == 1
    assert "cannot be read" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The health check
# ---------------------------------------------------------------------------


def _check(
    tmp_path: Path,
    state: dict[str, Any] | str | None,
    *,
    installed: bool = True,
    now: datetime = T0,
    cycle_running: bool = False,
) -> dict:
    plist = tmp_path / "com.seriea-pipeline.code-sync.plist"
    if installed:
        plist.write_text("<plist/>")
        os.utime(plist, (T0.timestamp() - 86400, T0.timestamp() - 86400))
    path = tmp_path / "code_sync_state.json"
    if isinstance(state, str):
        path.write_text(state)
    elif state is not None:
        path.write_text(json.dumps(state))
    lock = tmp_path / ".code_sync.lock"
    if not cycle_running:
        return hc.check_code_sync(now=now, state_path=path, plist=plist, lock_path=lock)
    with cs.cycle_lock(lock) as mine:
        assert mine
        return hc.check_code_sync(now=now, state_path=path, plist=plist, lock_path=lock)


def _state(verdict: str, minutes_ago: float = 2, **more: Any) -> dict[str, Any]:
    return {
        "last_cycle_at": (T0 - timedelta(minutes=minutes_ago)).isoformat(),
        "verdict": verdict,
        "reason": f"the reason of {verdict}",
        "head": "a" * 40,
        "origin": "b" * 40,
        **more,
    }


def _hours_ago(hours: float) -> str:
    return (T0 - timedelta(hours=hours)).isoformat()


def test_a_machine_without_the_job_has_nothing_to_report(tmp_path):
    out = _check(tmp_path, None, installed=False)
    assert out["status"] == "OK" and out["installed"] is False and "not installed" in out["detail"]

    # also with a state file somebody's hand-run left behind
    out = _check(tmp_path, _state(cs.TESTS_FAILED, minutes_ago=9000), installed=False)
    assert out["status"] == "OK"


def test_an_installed_job_that_never_ran_is_said_after_its_first_half_hour(tmp_path):
    out = _check(tmp_path, None)
    assert out["status"] == "WARNING" and "never completed a cycle" in out["detail"]

    plist = tmp_path / "com.seriea-pipeline.code-sync.plist"
    os.utime(plist, (T0.timestamp() - 600, T0.timestamp() - 600))
    out = hc.check_code_sync(
        now=T0, state_path=tmp_path / "code_sync_state.json", plist=plist, lock_path=tmp_path / ".code_sync.lock"
    )
    assert out["status"] == "OK" and "installed 10 min ago" in out["detail"]


@pytest.mark.parametrize("verdict", [cs.UP_TO_DATE, cs.LIVE, cs.AHEAD, cs.MOVED])
def test_a_job_with_nothing_wrong_is_quiet(tmp_path, verdict):
    out = _check(tmp_path, _state(verdict))
    assert out["status"] == "OK" and out["verdict"] == verdict


def test_a_job_that_stopped_completing_cycles_is_said(tmp_path):
    assert _check(tmp_path, _state(cs.UP_TO_DATE, minutes_ago=29))["status"] == "OK"

    out = _check(tmp_path, _state(cs.UP_TO_DATE, minutes_ago=31))
    assert out["status"] == "WARNING" and "completed no cycle for 31 min" in out["detail"]

    out = _check(tmp_path, {"verdict": cs.UP_TO_DATE})
    assert out["status"] == "WARNING" and "completed no cycle that its state file dates" in out["detail"]


def test_a_suite_that_is_running_is_not_a_job_that_stopped(tmp_path):
    """Whether a cycle is running is asked of its lock, not read off a clock."""
    running = {"sha": "c" * 40, "since": (T0 - timedelta(minutes=20)).isoformat(), "pid": 1, "step": "testing"}
    state = _state(cs.UP_TO_DATE, minutes_ago=25, in_progress=running)

    out = _check(tmp_path, state, cycle_running=True)
    assert out["status"] == "OK" and out["detail"] == "testing: ccccccc, for 20 min"

    # the same file with nobody holding the lock: that cycle is gone and never said how it ended
    out = _check(tmp_path, state)
    assert out["status"] == "WARNING" and "ccccccc" in out["detail"]
    assert "ended without a verdict while testing" in out["detail"] and "part old" not in out["detail"]

    # killed while it installed packages: the environment may be half way
    killed = {**state, "in_progress": {**running, "step": "installing packages in production"}}
    out = _check(tmp_path, killed)
    assert out["status"] == "WARNING" and "may be part old and part new" in out["detail"]

    # running, and for longer than every limit of its steps together
    stuck = {**running, "since": (T0 - timedelta(seconds=cs.CYCLE_MAX_S + 60)).isoformat()}
    out = _check(tmp_path, _state(cs.UP_TO_DATE, minutes_ago=5, in_progress=stuck), cycle_running=True)
    assert out["status"] == "WARNING" and "longer than every limit" in out["detail"]


def test_a_cycle_that_ends_while_the_check_looks_is_read_again(tmp_path, monkeypatch):
    """Read: a marker. Asked: nobody holds the lock. Between the two the cycle
    wrote its verdict and let go: that is not a cycle that died."""
    running = {"sha": "c" * 40, "since": (T0 - timedelta(minutes=8)).isoformat(), "pid": 1, "step": "testing"}

    def ended_meanwhile(_lock: Path | None = None) -> bool:
        (tmp_path / "code_sync_state.json").write_text(json.dumps(_state(cs.LIVE, minutes_ago=0)))
        return False

    monkeypatch.setattr(cs, "cycle_running", ended_meanwhile)

    out = _check(tmp_path, _state(cs.UP_TO_DATE, minutes_ago=25, in_progress=running))

    assert out["status"] == "OK" and out["verdict"] == cs.LIVE


def test_packages_of_a_commit_that_is_not_running_and_an_install_not_made_again_are_said(tmp_path):
    left = {"sha": "e" * 40, "at": _hours_ago(1), "why": "uv refused"}
    out = _check(tmp_path, _state(cs.MERGE_FAILED, packages_left=left))

    assert out["status"] == "WARNING" and len(out["problems"]) == 2
    assert "holds the packages of eeeeeee, a commit that is not running" in out["problems"][1]
    assert "uv refused" in out["problems"][1]

    note = "the project's own install could not be made again (uv refused)"
    out = _check(tmp_path, _state(cs.LIVE, live={"new": "f" * 40, "note": note}))
    assert out["status"] == "WARNING" and f"fffffff is live, and {note}" in out["detail"]


def test_a_push_that_waits_is_said_after_three_hours_with_what_it_waits_for(tmp_path):
    reason = "origin/main is 2 changes ahead and the checkout is on branch feat/x, not on main"
    held = _state(cs.HELD, reason=reason, held_since=_hours_ago(2.9))
    out = _check(tmp_path, held)
    assert out["status"] == "OK" and "a push is waiting" in out["detail"]

    out = _check(tmp_path, {**held, "held_since": _hours_ago(3.1)})
    assert out["status"] == "WARNING" and "a push has waited 3.1h" in out["detail"] and "feat/x" in out["detail"]


def test_a_push_that_failed_its_tests_is_named_with_its_first_test(tmp_path):
    failed = {
        "sha": "d" * 40,
        "subject": "break it",
        "failing_tests": ["tests/test_a.py::test_one", "tests/test_a.py::test_two"],
        "timed_out": False,
    }
    out = _check(tmp_path, _state(cs.TESTS_FAILED, failed=failed))

    assert out["status"] == "WARNING"
    assert 'the last push (ddddddd, "break it") was not applied' in out["detail"]
    assert "it failed tests/test_a.py::test_one and 1 more" in out["detail"]
    assert "keeps running aaaaaaa" in out["detail"]

    out = _check(tmp_path, _state(cs.TESTS_FAILED, failed={**failed, "timed_out": True, "failing_tests": []}))
    assert "its tests did not finish in time" in out["detail"]

    # still what origin/main offers while the checkout sits on another branch: both are said
    out = _check(tmp_path, _state(cs.HELD, failed=failed, held_since=_hours_ago(5)))
    assert "was not applied" in out["detail"] and "a push has waited 5.0h" in out["detail"]


def test_a_fetch_that_has_failed_for_six_hours_is_said(tmp_path):
    out = _check(tmp_path, _state(cs.FETCH_ERROR, fetch_error_since=_hours_ago(5.9)))
    assert out["status"] == "OK" and "the last fetch failed" in out["detail"]

    out = _check(tmp_path, _state(cs.FETCH_ERROR, fetch_error_since=_hours_ago(6.1)))
    assert out["status"] == "WARNING" and "GitHub could not be asked for 6.1h" in out["detail"]


def test_a_diverged_main_is_said_at_once(tmp_path):
    out = _check(tmp_path, _state(cs.DIVERGED, diverged_since=_hours_ago(0.1)))
    assert out["status"] == "WARNING" and "the reason of diverged" in out["detail"]


@pytest.mark.parametrize("verdict", [cs.MERGE_FAILED, cs.INSTALL_FAILED, cs.TEST_ERROR])
def test_a_push_that_passed_and_could_not_be_applied_is_said(tmp_path, verdict):
    out = _check(tmp_path, _state(verdict))
    assert out["status"] == "WARNING" and f"the reason of {verdict}" in out["detail"]


def test_a_git_that_cannot_be_asked_is_said_after_half_an_hour(tmp_path):
    assert _check(tmp_path, _state(cs.ERROR, error_since=_hours_ago(0.4)))["status"] == "OK"
    out = _check(tmp_path, _state(cs.ERROR, error_since=_hours_ago(0.6)))
    assert out["status"] == "WARNING" and "git could not be asked about this checkout" in out["detail"]


def test_a_state_file_nobody_can_read_and_a_verdict_nobody_knows_are_said(tmp_path):
    out = _check(tmp_path, "{cut off")
    assert out["status"] == "WARNING" and "cannot be read" in out["detail"] and "is not JSON" in out["detail"]

    out = _check(tmp_path, _state("a_verdict_of_a_later_version"))
    assert out["status"] == "WARNING" and "does not know" in out["detail"]


def test_what_the_check_says_reaches_the_report(monkeypatch):
    from tests.test_health_report import _all_quiet

    _all_quiet(monkeypatch)
    monkeypatch.setattr(hc, "check_code_sync", lambda: {"status": "WARNING", "detail": "a push has waited 4.0h"})

    report = hc.run_health_check()

    assert report["overall_status"] != "HEALTHY"
    assert any("Code sync: a push has waited 4.0h" in line for line in map(str, report["issues"]))


def test_each_problem_is_a_line_of_its_own_in_the_report(monkeypatch):
    """Two problems in one sentence gave the report one key for both: when
    either ended, the other was announced again as new."""
    from tests.test_health_report import _all_quiet

    _all_quiet(monkeypatch)
    found = {"status": "WARNING", "detail": "the first; the second", "problems": ["the first", "the second"]}
    monkeypatch.setattr(hc, "check_code_sync", lambda: found)

    lines = [str(line) for line in hc.run_health_check()["issues"]]

    assert sum("Code sync: the first" in line for line in lines) == 1
    assert sum("Code sync: the second" in line for line in lines) == 1
    assert not any("the first; the second" in line for line in lines)


def test_every_verdict_a_cycle_can_write_is_one_the_check_reads(tmp_path):
    verdicts = {
        value for name, value in vars(cs).items() if name.isupper() and isinstance(value, str) and value == name.lower()
    }
    assert {cs.UP_TO_DATE, cs.HELD, cs.DIVERGED, cs.LIVE, cs.TESTS_FAILED, cs.MOVED, cs.TEST_ERROR} <= verdicts

    for verdict in verdicts - {cs.BUSY}:  # a busy start writes nothing
        out = _check(tmp_path, _state(verdict))
        assert "does not know" not in out["detail"], verdict
