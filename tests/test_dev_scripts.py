"""The second Mac's scripts (`scripts/dev/`): a clone that follows main by
itself, and the helper that reaches the mini.

`follow_main.sh` runs unattended every five minutes on a laptop that also
holds work in hand, so the rule it is held to here is: it moves the files only
when nothing can be lost (on `main`, nothing changed, a fast-forward), and it
never fails loudly when the network is away.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "dev"
FOLLOW = SCRIPTS / "follow_main.sh"
GIT = shutil.which("git") or "/usr/bin/git"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _code(name: str) -> str:
    """A script without its comment lines: prose may name what the code may not do."""
    return "\n".join(
        line for line in (SCRIPTS / name).read_text().splitlines() if not line.lstrip().startswith("#")
    )


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
    }
    done = subprocess.run([GIT, *args], cwd=cwd, env=env, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _commit(repo: Path, name: str, text: str) -> str:
    (repo / name).write_text(text)
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", f"change {name}")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path):
    """origin (bare), `air` (the clone that follows) and `other` (who pushes)."""
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    other = tmp_path / "other"
    _git(tmp_path, "clone", "-q", str(origin), str(other))
    _git(other, "checkout", "-q", "-b", "main")
    _commit(other, "a.txt", "one\n")
    _git(other, "push", "-q", "-u", "origin", "main")
    air = tmp_path / "air"
    _git(tmp_path, "clone", "-q", str(origin), str(air))
    return origin, air, other


def _follow(repo: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    return subprocess.run(["/bin/bash", str(FOLLOW), str(repo)], env=env, capture_output=True, text=True, timeout=60)


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD")


def test_a_clean_main_that_is_behind_is_fast_forwarded(repos):
    _, air, other = repos
    before = _head(air)
    new = _commit(other, "b.txt", "two\n")
    _git(other, "push", "-q")
    done = _follow(air)
    assert done.returncode == 0
    assert _head(air) == new != before
    assert f"{before[:7]} -> {new[:7]}" in done.stdout
    assert (air / "b.txt").read_text() == "two\n"


def test_nothing_new_moves_nothing(repos):
    _, air, _ = repos
    before = _head(air)
    done = _follow(air)
    assert done.returncode == 0 and "up to date" in done.stdout
    assert _head(air) == before


def test_work_not_committed_is_never_touched(repos):
    _, air, other = repos
    before = _head(air)
    (air / "a.txt").write_text("my edit in hand\n")
    _commit(other, "a.txt", "theirs\n")
    _git(other, "push", "-q")
    done = _follow(air)
    assert done.returncode == 0 and "files left alone" in done.stdout
    assert _head(air) == before
    assert (air / "a.txt").read_text() == "my edit in hand\n"
    # it still fetched: git can say how far behind the clone is
    assert _git(air, "rev-list", "--count", "HEAD..origin/main") == "1"


def test_a_new_file_not_yet_added_also_counts_as_work_in_hand(repos):
    _, air, other = repos
    before = _head(air)
    (air / "scratch.txt").write_text("notes\n")
    _commit(other, "b.txt", "two\n")
    _git(other, "push", "-q")
    assert _follow(air).returncode == 0
    assert _head(air) == before and (air / "scratch.txt").exists()


def test_a_feature_branch_is_left_where_it_is(repos):
    _, air, other = repos
    _git(air, "checkout", "-q", "-b", "feat/x")
    mine = _commit(air, "c.txt", "mine\n")
    _commit(other, "b.txt", "two\n")
    _git(other, "push", "-q")
    done = _follow(air)
    assert done.returncode == 0 and "feat/x" in done.stdout
    assert _head(air) == mine
    assert _git(air, "rev-parse", "main") != _git(air, "rev-parse", "origin/main")


def test_a_main_with_commits_of_its_own_is_not_merged_or_reset(repos):
    _, air, other = repos
    mine = _commit(air, "c.txt", "mine, on main, not pushed\n")
    _commit(other, "b.txt", "two\n")
    _git(other, "push", "-q")
    done = _follow(air)
    assert done.returncode == 0 and "nothing moved" in done.stdout
    assert _head(air) == mine
    assert not (air / "b.txt").exists()


def test_an_origin_that_cannot_be_reached_is_not_an_error(repos, tmp_path):
    _, air, _ = repos
    before = _head(air)
    _git(air, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    done = _follow(air)
    assert done.returncode == 0 and "fetch failed" in done.stdout
    assert _head(air) == before


def test_a_folder_that_is_not_there_is_not_an_error(tmp_path):
    done = _follow(tmp_path / "nowhere")
    assert done.returncode == 0 and "no folder" in done.stdout


@pytest.mark.parametrize("name", ["setup_air.sh", "mini.sh", "follow_main.sh"])
def test_every_script_parses_under_the_bash_macos_ships(name):
    """/bin/bash on a Mac is 3.2: a script written for a newer one stops at its
    first associative array on the laptop it was written for."""
    done = subprocess.run(["/bin/bash", "-n", str(SCRIPTS / name)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    text = _code(name)
    for newer in ("declare -A", "mapfile", "readarray", "${!", "&>>", "|&"):
        assert newer not in text, f"{name}: {newer} needs a newer bash than macOS ships"


def test_the_setup_never_copies_the_keys():
    """The keys stay on the machine that bets: a second Mac holding `.env`
    could stake, spend credits and send cards a second time."""
    for name in ("setup_air.sh", "mini.sh"):
        code = _code(name)
        assert ".env" not in code, name
        assert ".credentials" not in code, name


def _fake_ssh(tmp_path: Path) -> Path:
    """A stand-in for ssh that runs the "remote" command here."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh = bin_dir / "ssh"
    ssh.write_text(
        "#!/bin/bash\n"
        'while [ $# -gt 0 ]; do case "$1" in -o|-i|-F|-p|-l|-e) shift 2 ;; -*) shift ;; *) break ;; esac; done\n'
        'shift\n[ $# -eq 0 ] && exit 0\ncd "$STUB_REMOTE_HOME" && HOME="$STUB_REMOTE_HOME" exec /bin/sh -c "$*"\n'
    )
    ssh.chmod(0o755)
    return bin_dir


@pytest.mark.skipif(shutil.which("zsh") is None, reason="the mini's login shell is zsh")
def test_the_helper_runs_a_command_in_the_projects_folder_with_its_words_kept_whole(tmp_path):
    remote_home = tmp_path / "remote"
    project = remote_home / "dev" / "seriea-pipeline"
    project.mkdir(parents=True)
    (project / "here.txt").write_text("x")
    env = {
        **os.environ,
        "PATH": f"{_fake_ssh(tmp_path)}:{os.environ['PATH']}",
        "STUB_REMOTE_HOME": str(remote_home),
        "ZDOTDIR": str(tmp_path),  # no profile of this machine
    }
    done = subprocess.run(
        ["/bin/bash", str(SCRIPTS / "mini.sh"), "run", "sh", "-c", 'ls; echo "two  words; $(echo sub)"'],
        env=env, capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[:2] == ["here.txt", "two  words; sub"]


def test_the_helper_refuses_a_log_name_that_is_not_a_name(tmp_path):
    env = {**os.environ, "PATH": f"{_fake_ssh(tmp_path)}:{os.environ['PATH']}", "STUB_REMOTE_HOME": str(tmp_path)}
    done = subprocess.run(
        ["/bin/bash", str(SCRIPTS / "mini.sh"), "logs", "x; rm -rf ~"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 1 and "log name" in done.stderr
