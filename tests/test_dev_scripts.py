"""The second Mac's scripts (`scripts/dev/`): a clone that follows main by
itself, and the helper that reaches the mini.

`follow_main.sh` runs unattended every five minutes on a laptop that also
holds work in hand, so the rule it is held to here is: it moves the files only
when nothing can be lost (on `main`, nothing changed, a fast-forward), and it
never fails loudly when the network is away.

`mini.sh` and `setup_air.sh` are run here against stand-ins. THE RULE FOR EVERY
TEST BELOW THAT RUNS THEM: the PATH holds the test's own stubs and /usr/bin:/bin
and nothing else, and every program a script may call that does something
outside the test (ssh, launchctl, tmux, brew, uv, claude, tailscale ...) is a
stub that records its arguments. A remote `zsh -l` rebuilds the PATH from
/etc/paths.d (Homebrew's tmux is then found before a stub), so a command that
reaches tmux is run by a shell that reads no startup file (`zsh -f`), never by
a login shell.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "dev"
FOLLOW = SCRIPTS / "follow_main.sh"
MINI = SCRIPTS / "mini.sh"
SETUP = SCRIPTS / "setup_air.sh"
GIT = shutil.which("git") or "/usr/bin/git"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _code(name: str) -> str:
    """A script without its comment lines: prose may name what the code may not do."""
    return "\n".join(line for line in (SCRIPTS / name).read_text().splitlines() if not line.lstrip().startswith("#"))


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


# ── follow_main.sh: a dependency install that failed is tried again ──────────


def _stub(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)
    return path


#: Everything a script of this folder may call that acts outside the test. Each is a
#: stub that only records the call (a test that needs one to do more replaces it).
OUTSIDE_THE_TEST = (
    "ssh", "scp", "sftp", "ssh-copy-id", "ssh-keygen", "launchctl", "tmux", "brew", "claude", "tailscale", "nc",
    "curl", "gh", "uv", "npm", "open", "security", "osascript", "sudo", "pmset",
)  # fmt: skip


def _stub_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "stubs"
    if not directory.exists():
        directory.mkdir()
        for name in OUTSIDE_THE_TEST:
            _stub(directory, name, f'echo "{name} $*" >>"{tmp_path}/outside-the-test.log"\nexit 0\n')
    return directory


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    """The only environment a script is run in here: stubs first, then the system's."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return {
        "PATH": f"{_stub_dir(tmp_path)}:/usr/bin:/bin",
        "HOME": str(home),
        "USER": "tester",
        "ZDOTDIR": str(tmp_path / "no-zsh-profile"),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        **extra,
    }


@pytest.fixture
def uv(tmp_path):
    """A `uv` that records its calls and fails while the file `uv.fails` exists."""
    log = tmp_path / "uv.log"
    _stub(
        _stub_dir(tmp_path),
        "uv",
        f'echo "$*" >>"{log}"\n[ -e "{tmp_path}/uv.fails" ] && {{ echo "no network for uv" >&2; exit 2; }}\nexit 0\n',
    )
    return log


def _a_clone_with_an_environment(air: Path) -> None:
    (air / ".venv" / "bin").mkdir(parents=True)
    python = air / ".venv" / "bin" / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    (air / ".git" / "info" / "exclude").write_text(".venv/\n")


def _follow_with_stubs(repo: Path, tmp_path: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["/bin/bash", str(FOLLOW), str(repo)], env=_env(tmp_path), capture_output=True, text=True, timeout=60
    )


def test_a_failed_dependency_install_is_said_and_tried_again_at_the_next_run(repos, tmp_path, uv):
    _, air, other = repos
    _a_clone_with_an_environment(air)
    _commit(other, "pyproject.toml", "[project]\nname = 'x'\n")
    _git(other, "push", "-q")
    (tmp_path / "uv.fails").write_text("")
    marker = air / ".git" / "follow-main-install-failed"

    first = _follow_with_stubs(air, tmp_path)
    assert first.returncode == 0
    assert "dependency install failed" in first.stdout and "no network for uv" in first.stdout
    assert marker.exists() and len(uv.read_text().splitlines()) == 1
    assert _git(air, "status", "--porcelain") == ""  # the marker is never an untracked file

    # nothing new on main, uv still down: it tries again, and says so again
    second = _follow_with_stubs(air, tmp_path)
    assert "up to date" in second.stdout and "dependency install failed" in second.stdout
    assert marker.exists() and len(uv.read_text().splitlines()) == 2

    # uv is back: the install runs although the code did not move, and the marker goes
    (tmp_path / "uv.fails").unlink()
    third = _follow_with_stubs(air, tmp_path)
    assert "dependencies installed" in third.stdout and not marker.exists()
    assert len(uv.read_text().splitlines()) == 3

    # done: a run with nothing new asks uv nothing
    assert "up to date" in _follow_with_stubs(air, tmp_path).stdout and len(uv.read_text().splitlines()) == 3


def test_an_install_that_worked_leaves_no_marker_and_a_change_that_is_not_the_dependency_list_installs_nothing(
    repos, tmp_path, uv
):
    _, air, other = repos
    _a_clone_with_an_environment(air)
    _commit(other, "b.txt", "two\n")
    _git(other, "push", "-q")
    assert "main " in _follow_with_stubs(air, tmp_path).stdout and not uv.exists()
    _commit(other, "pyproject.toml", "[project]\nname = 'x'\n")
    _git(other, "push", "-q")
    done = _follow_with_stubs(air, tmp_path)
    assert "dependencies installed" in done.stdout and "-e .[dev,ai]" in uv.read_text()
    assert not (air / ".git" / "follow-main-install-failed").exists()


def test_no_environment_to_install_into_is_said_and_installed_when_it_appears(repos, tmp_path, uv):
    _, air, other = repos
    _commit(other, "pyproject.toml", "[project]\nname = 'x'\n")
    _git(other, "push", "-q")
    assert "no uv or no .venv" in _follow_with_stubs(air, tmp_path).stdout and not uv.exists()
    _a_clone_with_an_environment(air)
    assert "dependencies installed" in _follow_with_stubs(air, tmp_path).stdout and uv.exists()


# ── what is copied from the mini: never the keys ─────────────────────────────


def _transfers(name: str) -> list[list[str]]:
    """Every rsync / scp command of a script as its words (continuation lines joined)."""
    text = re.sub(r"\\\n\s*", " ", _code(name))
    found = []
    for line in text.splitlines():
        if not re.search(r"\b(rsync|scp)\b", line):
            continue
        lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|()")
        lexer.whitespace_split = True
        lexer.commenters = ""
        command: list[str] = []
        for token in [*lexer, ";"]:
            if token and set(token) <= set(";&|()"):  # an operator ends the command before it
                if command and command[0] in ("rsync", "scp"):
                    found.append(command)
                command = []
            else:
                command.append(token)
    return found


def _sources(words: list[str]) -> list[str]:
    """The positional words of a transfer but the last (the destination)."""
    positional, skip = [], False
    for word in words[1:]:
        if skip:
            skip = False
        elif word in ("--exclude", "--include", "-e"):
            skip = True
        elif not word.startswith("-") and not word.startswith("${"):
            positional.append(word)
    return positional[:-1]


def test_the_setup_never_copies_the_keys_by_what_it_names_to_copy():
    """The keys stay on the machine that bets: a second Mac holding `.env`
    could stake, spend credits and send cards a second time. Read from the
    commands themselves: every source of every rsync / scp."""
    commands = _transfers("mini.sh")
    assert len(commands) >= 7, "the transfers of mini.sh were not found: this test would pass on nothing"
    assert _transfers("setup_air.sh") == [] and _transfers("follow_main.sh") == []  # the setup copies through mini.sh
    for words in commands:
        for source in _sources(words):
            assert not re.search(r"\.env|credentials|id_(rsa|ed25519|ecdsa|dsa)|\.ssh|\.pem|keychain", source), source
            path = source.partition(":")[2] if ":" in source else source
            assert path not in ("", ".", "./", ".claude", ".claude/", "$REPO_ON_MINI", "$REPO_ON_MINI/", "~", "~/"), (
                f"a whole folder is copied: {source}"
            )
            if "$REPO_ON_MINI" in source:
                assert source.endswith("$REPO_ON_MINI/data/"), f"the project is copied beyond its data folder: {source}"
            if path.endswith("/"):  # a folder: it can hold anything, so the key files are left out by name
                assert "${NO_KEYS[@]}" in words, f"a folder is copied with no exclusion of key files: {words}"
    keys = " ".join(re.findall(r"^NO_KEYS=\((.*)\)", _code("mini.sh"), re.M))
    assert "'.env*'" in keys and "'.credentials*'" in keys


# ── mini.sh, run against a stand-in for ssh ──────────────────────────────────

PROJECT = "dev/seriea-pipeline"


def _fake_ssh(directory: Path) -> None:
    """A stand-in for ssh that "logs in" to a folder of this test and runs the
    command there in the shell named by STUB_REMOTE_SHELL (/bin/sh, or zsh to
    see what the mini's own shell does with it). With STUB_CAPTURE set it runs
    nothing: it keeps each command line in a file of that folder."""
    _stub(
        directory,
        "ssh",
        'while [ $# -gt 0 ]; do case "$1" in -o|-i|-F|-p|-l|-e) shift 2 ;; -*) shift ;; *) break ;; esac; done\n'
        "shift\n"
        "[ $# -eq 0 ] && exit 0\n"
        'if [ -n "${STUB_CAPTURE:-}" ]; then\n'
        '  n=$(ls "$STUB_CAPTURE" | wc -l | tr -d " "); printf "%s" "$*" >"$STUB_CAPTURE/call-$n"; exit 0\n'
        "fi\n"
        'cd "$STUB_REMOTE_HOME" && HOME="$STUB_REMOTE_HOME" exec "${STUB_REMOTE_SHELL:-/bin/sh}" -c "$*"\n',
    )


def _mini_env(tmp_path: Path, remote: Path, **extra: str) -> dict[str, str]:
    _fake_ssh(_stub_dir(tmp_path))
    return _env(tmp_path, STUB_REMOTE_HOME=str(remote), **extra)


def _run_mini(tmp_path: Path, remote: Path, *args: str, script: Path = MINI, **extra: str):
    return subprocess.run(
        ["/bin/bash", str(script), *args],
        env=_mini_env(tmp_path, remote, **extra),
        capture_output=True,
        text=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
    )


@pytest.fixture
def remote(tmp_path) -> Path:
    home = tmp_path / "remote"
    (home / PROJECT).mkdir(parents=True)
    (home / PROJECT / "here.txt").write_text("x")
    return home


needs_zsh = pytest.mark.skipif(shutil.which("zsh") is None, reason="the mini's login shell is zsh")


@needs_zsh
def test_the_helper_runs_a_command_in_the_projects_folder_with_its_words_kept_whole(tmp_path, remote):
    done = _run_mini(tmp_path, remote, "run", "sh", "-c", 'ls; echo "two  words; $(echo sub)"')
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[:2] == ["here.txt", "two  words; sub"]


@needs_zsh
def test_the_words_of_mini_run_reach_the_minis_zsh_unchanged(tmp_path, remote):
    """bash 3.2's printf %q leaves a leading = and ~ alone, and zsh turns `=ls`
    into /bin/ls and `~` into the mini's home. Each word is single-quoted by the
    helper itself. The remote shell here is zsh, as on the mini."""
    words = ["=ls", "~", "a b", "it's", "$HOME", "*", "two\nlines", "", "a'b'c", "~/x", "=(ls)", "$(echo no)"]
    done = _run_mini(tmp_path, remote, "run", "printf", "[%s]\\n", *words, STUB_REMOTE_SHELL="/bin/zsh")
    assert done.returncode == 0, done.stderr
    assert done.stdout == "".join(f"[{w}]\n" for w in words)


def test_the_helper_refuses_a_log_name_that_is_not_a_name(tmp_path, remote):
    done = _run_mini(tmp_path, remote, "logs", "x; rm -rf ~")
    assert done.returncode == 1 and "log name" in done.stderr


# A tmux of this test: sessions are lines of a file, a target matches by PREFIX
# unless it starts with "=" (as tmux does: checked on a socket of its own), every
# call is logged. It is the only tmux the commands below can reach.
TMUX_STUB = r"""
echo "$*" >>"$STUB_TMUX_DIR/log"
touch "$STUB_TMUX_DIR/sessions"
matches() {
  local want="$1" name
  while read -r name; do
    case "$want" in
      =*) [ "$name" = "${want#=}" ] && { echo "$name"; return 0; } ;;
      *) case "$name" in "$want"*) echo "$name"; return 0 ;; esac ;;
    esac
  done <"$STUB_TMUX_DIR/sessions"
  return 1
}
verb="$1"; shift
target=""; name=""
while [ $# -gt 0 ]; do
  case "$1" in -t) target="$2"; shift ;; -s) name="$2"; shift ;; esac
  shift
done
case "$verb" in
  has-session) matches "$target" >/dev/null ;;
  new-session) echo "$name" >>"$STUB_TMUX_DIR/sessions" ;;
  attach|attach-session) matches "$target" >"$STUB_TMUX_DIR/attached" ;;
esac
"""


def _remote_body(captured: Path, index: int) -> str:
    """The script the mini's login shell is handed, from the captured ssh command line."""
    words = shlex.split((captured / f"call-{index}").read_text())
    assert words[0] == "zsh" and words[1].startswith("-l"), words
    return words[2]


def _run_what_the_helper_sent(tmp_path: Path, remote: Path, body: str) -> subprocess.CompletedProcess:
    """The body, run by a zsh that reads no startup file with the test's own tmux first on the PATH."""
    env = {**_env(tmp_path), "HOME": str(remote), "STUB_TMUX_DIR": str(tmp_path / "tmux")}
    return subprocess.run(
        ["/bin/zsh", "-f", "-c", body], env=env, capture_output=True, text=True, timeout=30, cwd=remote
    )


@needs_zsh
@pytest.mark.parametrize("others", [[], ["air-shell"], ["air-shell", "air"]])
def test_mini_attaches_the_session_of_that_exact_name_never_one_that_starts_with_it(tmp_path, remote, others):
    """`tmux has-session -t air` is true when only `air-shell` exists and
    `attach -t air` then attaches `air-shell`. The target is `=air`."""
    tmux_dir = tmp_path / "tmux"
    tmux_dir.mkdir()
    (tmux_dir / "sessions").write_text("".join(f"{name}\n" for name in others))
    _stub(_stub_dir(tmp_path), "tmux", TMUX_STUB)
    captured = tmp_path / "captured"
    captured.mkdir()

    done = _run_mini(tmp_path, remote, STUB_CAPTURE=str(captured))  # `mini` = claude on the mini, nothing is run
    assert done.returncode == 0, done.stderr
    body = _remote_body(captured, 1)
    ran = _run_what_the_helper_sent(tmp_path, remote, body)

    assert ran.returncode == 0, ran.stderr
    assert (tmux_dir / "attached").read_text().strip() == "air"  # not air-shell
    made = [line for line in (tmux_dir / "log").read_text().splitlines() if line.startswith("new-session")]
    assert len(made) == (0 if "air" in others else 1)
    assert not [line for line in (tmux_dir / "log").read_text().splitlines() if re.search(r"-t air\b", line)]


@needs_zsh
def test_mini_shell_finds_its_session_by_its_whole_name(tmp_path, remote):
    """`new-session -A -s NAME` takes a name, not a target: it matches the whole
    name (checked with tmux 3.8 on a private socket: with `air-shell-2` alive it
    makes `air-shell`). The shell session is not the `air` one."""
    captured = tmp_path / "captured"
    captured.mkdir()
    assert _run_mini(tmp_path, remote, "shell", STUB_CAPTURE=str(captured)).returncode == 0
    body = _remote_body(captured, 1)
    assert "new-session -A -s 'air-shell'" in body and "-t air" not in body


# ── mini config: what differs here is kept beside the new one ────────────────


def _slug(path: Path | str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "-", str(path))


@pytest.fixture
def air(tmp_path) -> Path:
    """A second Mac's home with the project cloned at a path of its OWN, and a
    copy of the helper where `mini` would find it (the real one lives in a worktree)."""
    home = tmp_path / "home"
    clone = home / "dev" / "air-copy-of-the-project"
    (clone / ".git").mkdir(parents=True)
    (clone / "scripts" / "dev").mkdir(parents=True)
    shutil.copy(MINI, clone / "scripts" / "dev" / "mini.sh")
    return clone


def _the_minis_files(remote: Path) -> None:
    claude = remote / ".claude"
    (claude / "skills" / "demo").mkdir(parents=True)
    (claude / "agents").mkdir()
    (claude / "CLAUDE.md").write_text("rules of the mini\n")
    (claude / "agents" / "reviewer.md").write_text("agent of the mini\n")
    (claude / "skills" / "demo" / "SKILL.md").write_text("skill of the mini\n")
    memory = claude / "projects" / _slug(remote / PROJECT) / "memory"
    memory.mkdir(parents=True)
    (memory / "note.md").write_text("note of the mini\n")
    (remote / "dev" / "CLAUDE.md").write_text("workspace rules of the mini\n")


def _old(path: Path, text: str) -> None:
    """A file of this Mac's own that is older than the mini's copy (rsync -u would otherwise keep it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (946684800, 946684800))


def test_mini_config_keeps_what_it_replaces_beside_the_new_file_for_every_copy(tmp_path, remote, air):
    _the_minis_files(remote)
    user = tmp_path / "home" / ".claude"
    memory = user / "projects" / _slug(air) / "memory"  # this Mac's folder: named from ITS path
    mine = {
        user / "CLAUDE.md": "my rules",
        user / "agents" / "reviewer.md": "my agent",
        user / "skills" / "demo" / "SKILL.md": "my skill",
        memory / "note.md": "my note",
        tmp_path / "home" / "dev" / "CLAUDE.md": "my workspace rules",
    }
    for path, text in mine.items():
        _old(path, text)

    done = _run_mini(tmp_path, remote, "config", script=air / "scripts" / "dev" / "mini.sh")
    assert done.returncode == 0, done.stderr + done.stdout

    for path, text in mine.items():
        kept = sorted(path.parent.glob(f"{path.name}.before-mini-*"))
        assert len(kept) == 1, f"{path}: what was here was lost ({list(path.parent.iterdir())})"
        assert kept[0].read_text() == text
        assert "mini" in path.read_text()  # and the new one is in place
    assert (user / "skills" / "demo" / "SKILL.md").read_text() == "skill of the mini\n"
    assert (memory / "note.md").read_text() == "note of the mini\n"


def test_mini_config_finds_the_minis_notes_by_the_minis_own_path_not_this_macs(tmp_path, remote, air):
    """The two Macs' account names need not match: the notes' folder is named
    from each Mac's own path to the project."""
    _the_minis_files(remote)
    assert _slug(air) != _slug(remote / PROJECT)
    done = _run_mini(tmp_path, remote, "config", script=air / "scripts" / "dev" / "mini.sh")
    assert done.returncode == 0, done.stderr
    note = tmp_path / "home" / ".claude" / "projects" / _slug(air) / "memory" / "note.md"
    assert note.read_text() == "note of the mini\n"
    assert not (tmp_path / "home" / ".claude" / "projects" / _slug(remote / PROJECT)).exists()


def test_neither_mini_config_nor_mini_data_brings_a_key_or_the_rest_of_the_project(tmp_path, remote, air):
    """Real copies, planted keys: nothing of them may arrive on this Mac."""
    _the_minis_files(remote)
    claude = remote / ".claude"
    secrets = {
        claude / ".credentials.json": "login",
        claude / "skills" / "demo" / ".env": "skill key",
        claude / "agents" / ".env.local": "agent key",
        claude / "projects" / _slug(remote / PROJECT) / "memory" / ".env": "memory key",
        remote / PROJECT / ".env": "KEY=1",
        remote / PROJECT / "data" / ".env": "KEY=2",
        remote / PROJECT / "data" / "sub" / ".env.production": "KEY=3",
        remote / PROJECT / "data" / "sub" / ".credentials.json": "token",
        remote / ".ssh" / "id_ed25519": "private key",
        remote / PROJECT / "config" / "settings.py": "code that is not data",
    }
    for path, text in secrets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (remote / PROJECT / "data" / "sub" / "result.json").write_text("{}")

    script = air / "scripts" / "dev" / "mini.sh"
    assert _run_mini(tmp_path, remote, "config", script=script).returncode == 0
    assert _run_mini(tmp_path, remote, "data", script=script).returncode == 0

    arrived = [p for p in (tmp_path / "home").rglob("*") if p.is_file()]
    names = {p.name for p in arrived}
    assert "result.json" in names and "SKILL.md" in names  # the copies did run
    assert not [n for n in names if n.startswith((".env", ".credentials", "id_"))], names
    assert not {p.read_text() for p in arrived} & set(secrets.values()) - {"code that is not data"}
    assert "settings.py" not in names  # the project's code is not copied: only its data folder


# ── setup_air.sh ─────────────────────────────────────────────────────────────

CALLED = "called"


def _markers(tmp_path: Path, *names: str) -> Path:
    """Stubs that only record that they were called, for what a dry run must never reach."""
    folder = tmp_path / CALLED
    folder.mkdir(exist_ok=True)
    for name in names:
        _stub(_stub_dir(tmp_path), name, f'echo "$*" >>"{folder}/{name}"\nexit 0\n')
    return folder


def test_a_dry_run_creates_probes_and_installs_nothing_and_says_what_it_would_do(tmp_path):
    called = _markers(
        tmp_path, "ssh", "nc", "launchctl", "git", "uv", "brew", "gh", "claude", "tmux", "jq", "curl",
        "ssh-keygen", "ssh-copy-id", "tailscale", "plutil", "rsync", "sleep",
    )  # fmt: skip
    env = _env(tmp_path, DRY_RUN="1")
    done = subprocess.run(
        ["/bin/bash", str(SETUP)], env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL
    )
    assert done.returncode == 0, done.stderr + done.stdout
    assert sorted(p.name for p in called.iterdir()) == [], "a dry run called: " + ", ".join(
        p.name for p in called.iterdir()
    )
    assert list(Path(env["HOME"]).rglob("*")) == [], "a dry run created files in the home folder"
    assert done.stdout.count("would") >= 8 and "Done." in done.stdout
    assert (
        "ssh mini works" not in done.stdout and "already set up" not in done.stdout
    )  # no claim about what was not checked
    assert "Stopped" not in done.stderr


def test_a_dry_run_does_not_need_the_mini_at_all(tmp_path):
    """The origin lookup died at `set -e` with exit 255 and no word of why."""
    _stub(_stub_dir(tmp_path), "ssh", "exit 255\n")
    done = subprocess.run(
        ["/bin/bash", str(SETUP)],
        env=_env(tmp_path, DRY_RUN="1"),
        capture_output=True,
        text=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
    )
    assert done.returncode == 0 and "would ask the mini for the project's GitHub address" in done.stdout


def _source_step(tmp_path: Path, step: str, **extra: str) -> subprocess.CompletedProcess:
    """One step of setup_air.sh, as a function, in the stub environment."""
    return subprocess.run(
        ["/bin/bash", "-c", f'source "{SETUP}"; {step}'],
        env=_env(tmp_path, **extra),
        capture_output=True,
        text=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
    )


def test_sourcing_the_setup_runs_nothing(tmp_path):
    called = _markers(tmp_path, "ssh", "brew", "launchctl")
    done = subprocess.run(
        ["/bin/bash", "-c", f'source "{SETUP}"; echo sourced'],
        env=_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.stdout == "sourced\n" and not list(called.iterdir())


def test_the_documented_bootstrap_line_passes_the_account_name_on_the_mini():
    """The person types the mini's account in that line already."""
    lines = []
    for path in [*SCRIPTS.glob("*.sh"), ROOT / "CLAUDE.md", ROOT / "README.md", ROOT / "ARCHITECTURE_MAP.md"]:
        lines += [(path.name, line) for line in path.read_text().splitlines() if "bash <(ssh" in line]
    assert lines, "the bootstrap line is documented nowhere"
    for name, line in lines:
        assert re.search(r"MINI_USER=<\w+> +bash <\(ssh", line), f"{name}: {line}"


def _ssh_stubs(tmp_path: Path) -> Path:
    """Nothing logs in: the mini answers on its port, and every key and password is refused."""
    called = _markers(tmp_path, "ssh-copy-id", "ssh-keygen")
    _stub(_stub_dir(tmp_path), "ssh", "exit 255\n")
    _stub(_stub_dir(tmp_path), "nc", "exit 0\n")
    _stub(_stub_dir(tmp_path), "tailscale", "echo 100.64.0.9\n")
    (Path(_env(tmp_path)["HOME"]) / ".ssh").mkdir(parents=True, exist_ok=True)
    return called


def test_a_guessed_account_that_no_key_logs_in_stops_before_ssh_copy_id(tmp_path):
    """No key of this Mac is accepted and the account name was only guessed (this
    Mac's own): the mini may have no such account, so no password is asked for."""
    called = _ssh_stubs(tmp_path)
    done = _source_step(tmp_path, "setup_ssh")  # MINI_USER not given: USER is "tester"
    assert done.returncode == 1
    assert "Stopped: could not log in to the mini as 'tester'" in done.stderr
    assert "run again with MINI_USER=<name>" in done.stderr
    assert not (called / "ssh-copy-id").exists(), "ssh-copy-id was run for an account that may not exist"
    assert not (called / "ssh-keygen").exists()


def test_an_account_that_was_given_is_logged_in_as_and_a_refusal_names_the_variable(tmp_path):
    called = _ssh_stubs(tmp_path)
    _stub(_stub_dir(tmp_path), "ssh-copy-id", f'echo "$*" >>"{called}/ssh-copy-id"\nexit 1\n')
    done = _source_step(tmp_path, "setup_ssh", MINI_USER="nicoladebbia")
    assert done.returncode == 1
    assert (
        "Stopped: could not log in to the mini as 'nicoladebbia'" in done.stderr and "MINI_USER=<name>" in done.stderr
    )
    assert "nicoladebbia@nicolas-mac-mini" in (called / "ssh-copy-id").read_text()


def test_an_account_that_was_given_ends_in_a_host_entry_that_names_it(tmp_path):
    called = _ssh_stubs(tmp_path)
    flag = tmp_path / "key-installed"
    _stub(
        _stub_dir(tmp_path), "ssh", f'[ -e "{flag}" ] && exit 0\nexit 255\n'
    )  # the mini lets a key in once it is installed
    _stub(_stub_dir(tmp_path), "ssh-copy-id", f'echo "$*" >>"{called}/ssh-copy-id"\ntouch "{flag}"\nexit 0\n')
    done = _source_step(tmp_path, "setup_ssh", MINI_USER="nicoladebbia")
    assert done.returncode == 0, done.stderr + done.stdout
    config = (Path(_env(tmp_path)["HOME"]) / ".ssh" / "config").read_text()
    assert "Host mini" in config and "User nicoladebbia" in config and "HostName nicolas-mac-mini" in config


def test_a_project_the_mini_cannot_name_stops_with_words_not_with_exit_255(tmp_path):
    _stub(_stub_dir(tmp_path), "ssh", "exit 255\n")  # the mini does not answer the question
    done = _source_step(tmp_path, "setup_repo", LOCAL_REPO=str(tmp_path / "clone"))
    assert done.returncode == 1 and "Stopped: could not ask the mini for the project's GitHub address" in done.stderr


# ── setup_air.sh: the background job is unloaded, then loaded ────────────────

LAUNCHCTL_STUB = r"""
echo "$1 $2 | plist: $(head -c 3 "$STUB_PLIST" 2>/dev/null | tr -d '
')" >>"$STUB_STATE/log"
loaded() { [ -e "$STUB_STATE/loaded" ]; }
case "$1" in
  bootout)
    loaded || exit 113
    echo "${STUB_LINGER:-3}" >"$STUB_STATE/lingering"   # launchd answers before the job is gone
    exit 0 ;;
  print)
    loaded || { echo "Could not find service" >&2; exit 113; }
    if [ -e "$STUB_STATE/lingering" ]; then
      n="$(cat "$STUB_STATE/lingering")"
      if [ "$n" -le 0 ]; then rm -f "$STUB_STATE/loaded" "$STUB_STATE/lingering"; exit 113; fi
      echo $((n - 1)) >"$STUB_STATE/lingering"
    fi
    exit 0 ;;
  bootstrap)
    if loaded; then echo "Bootstrap failed: 5: Input/output error" >&2; exit 5; fi
    left="$(cat "$STUB_STATE/bootstrap_fails" 2>/dev/null || echo 0)"
    if [ "$left" -gt 0 ]; then echo $((left - 1)) >"$STUB_STATE/bootstrap_fails"; echo "Bootstrap failed: 5: Input/output error" >&2; exit 5; fi
    touch "$STUB_STATE/loaded"; exit 0 ;;
  *) exit 0 ;;
esac
"""


def _follow_job(tmp_path: Path, loaded: bool, **extra: str):
    state = tmp_path / "launchd"
    state.mkdir(exist_ok=True)
    if loaded:
        (state / "loaded").write_text("")
    plist = Path(_env(tmp_path)["HOME"]) / "Library" / "LaunchAgents" / "com.seriea-air.follow-main.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    if loaded:
        plist.write_text("OLD definition")
    _stub(_stub_dir(tmp_path), "launchctl", LAUNCHCTL_STUB)
    _stub(_stub_dir(tmp_path), "sleep", "exit 0\n")  # the waits are polls: no real time in a test
    done = _source_step(
        tmp_path,
        "setup_follow",
        LOCAL_REPO=str(tmp_path / "clone"),
        STUB_STATE=str(state),
        STUB_PLIST=str(plist),
        **extra,
    )
    log = (state / "log").read_text().splitlines() if (state / "log").exists() else []
    return done, log, state, plist


def test_the_job_is_unloaded_and_gone_before_the_new_definition_is_written_and_loaded(tmp_path):
    done, log, state, plist = _follow_job(tmp_path, loaded=True)
    assert done.returncode == 0, done.stderr + done.stdout
    verbs = [line.split()[0] for line in log]
    assert verbs[0] == "bootout"
    assert verbs.index("bootstrap") > max(i for i, v in enumerate(verbs) if v == "print")
    assert verbs.count("print") >= 4  # it waited for launchd to let go (the stub lingers for three looks)
    assert log[0].endswith("plist: OLD")  # nothing was written before the unload
    assert not [line for line in log if line.startswith("print") and not line.endswith("plist: OLD")]
    assert "<key>Label</key>" in plist.read_text() and (state / "loaded").exists()
    assert not list(plist.parent.glob("*.new"))


def test_a_first_install_has_nothing_to_unload_and_just_loads(tmp_path):
    done, log, state, plist = _follow_job(tmp_path, loaded=False)
    assert done.returncode == 0, done.stderr + done.stdout
    assert [line.split()[0] for line in log if line.split()[0] in ("bootout", "bootstrap")] == ["bootout", "bootstrap"]
    assert (state / "loaded").exists() and "com.seriea-air.follow-main" in plist.read_text()


def test_a_bootstrap_that_fails_at_first_is_tried_again(tmp_path):
    state = tmp_path / "launchd"
    state.mkdir()
    (state / "bootstrap_fails").write_text("2")
    done, log, state, _ = _follow_job(tmp_path, loaded=False)
    assert done.returncode == 0, done.stderr + done.stdout
    assert [line.split()[0] for line in log].count("bootstrap") == 3 and (state / "loaded").exists()


def test_a_bootstrap_that_never_works_stops_and_says_what_to_run(tmp_path):
    state = tmp_path / "launchd"
    state.mkdir()
    (state / "bootstrap_fails").write_text("99")
    done, log, _, plist = _follow_job(tmp_path, loaded=False)
    assert done.returncode == 1
    assert "Stopped: launchd would not load com.seriea-air.follow-main" in done.stderr
    assert "Input/output error" in done.stderr and f"launchctl bootstrap gui/{os.getuid()} {plist}" in done.stderr
    assert [line.split()[0] for line in log].count("bootstrap") == 3  # bounded


def test_a_job_that_will_not_let_go_stops_before_anything_is_written(tmp_path):
    done, log, _, plist = _follow_job(tmp_path, loaded=True, STUB_LINGER="100000")
    assert done.returncode == 1
    assert (
        "Stopped: launchd still holds com.seriea-air.follow-main" in done.stderr and "launchctl bootout" in done.stderr
    )
    assert plist.read_text() == "OLD definition"
    assert "bootstrap" not in [line.split()[0] for line in log]
    assert [line.split()[0] for line in log].count("print") == 60  # bounded
