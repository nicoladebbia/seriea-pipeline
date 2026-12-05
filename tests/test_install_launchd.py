"""scripts/utils/install_launchd.py — rendering, status and the install flow.

Nothing here may reach the real launchd: every test passes a ``FakeLaunchd``
runner and a temp LaunchAgents directory, and ``real_runner`` itself refuses to
run under pytest (asserted below) — one missed injection must not load or
unload a job on the machine the suite runs on.
"""

from __future__ import annotations

import json
import plistlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.utils import install_launchd as il

PREFIX = il.LABEL_PREFIX
UID = 501


class FakeLaunchd:
    """launchctl + plutil, in memory, for the ``gui/<UID>`` domain. Records every
    argv it is handed. ``launchctl list`` is refused outright: it answers for the
    caller's session, which over SSH is not the one the jobs are loaded into."""

    def __init__(self, loaded: dict[str, str] | None = None):
        self.loaded: dict[str, str] = dict(loaded or {})  # label -> last exit status
        self.pids: dict[str, str] = {}  # label -> pid of a run in progress
        self.calls: list[list[str]] = []
        self.fail_bootstrap: set[str] = set()
        self.stuck: set[str] = set()  # labels a bootout does not unload
        self.mute: set[str] = set()  # labels launchd will not report on
        self.ghosts: set[str] = set()  # labels whose bootstrap reports success and loads nothing
        self.no_session = False  # nobody logged in at the console: no gui/<UID>
        self.lint_rejects: set[str] = set()
        self.on_bootstrap = lambda _label: None

    def report(self, label: str) -> str:
        """What ``launchctl print gui/<uid>/<label>`` prints, cut to the lines
        that matter plus a nested block carrying a pid that is NOT the job's."""
        pid = self.pids.get(label)
        lines = [
            f"gui/{UID}/{label} = {{",
            "\tactive count = 1",
            f"\tstate = {'running' if pid else 'not running'}",
            "\tresource coalition = {",
            "\t\tpid = 999999",
            "\t\tstate = active",
            "\t}",
        ]
        if pid:
            lines.append(f"\tpid = {pid}")
        lines += [f"\tlast exit code = {self.loaded[label]}", "}"]
        return "\n".join(lines) + "\n"

    def __call__(self, argv):
        argv = list(argv)
        self.calls.append(argv)
        tool, verb = Path(argv[0]).name, argv[1]
        ok = lambda out="": subprocess.CompletedProcess(argv, 0, out, "")  # noqa: E731
        bad = lambda rc, err: subprocess.CompletedProcess(argv, rc, "", err)  # noqa: E731
        if tool == "plutil":
            assert verb == "-lint", f"only plutil -lint is allowed, got {argv}"
            path = Path(argv[2])
            if path.stem in self.lint_rejects:
                return bad(1, f"{path}: Unexpected character")
            plistlib.loads(path.read_bytes())
            return ok(f"{path}: OK")
        assert tool == "launchctl", argv
        assert verb != "list", "launchctl list reports on the caller's session, not on gui/<uid>"
        if verb == "enable":
            return ok()
        no_domain = bad(112, f"Bad request.\nCould not find domain for user gui: {UID}")
        if verb == "print":
            if argv[2] == f"gui/{UID}":
                return no_domain if self.no_session else ok(f"gui/{UID} = {{\n}}\n")
            assert argv[2].startswith(f"gui/{UID}/"), argv
            label = argv[2].split("/")[-1]
            if self.no_session:
                return no_domain
            if label in self.mute:
                return bad(1, "Could not contact launchd")
            if label in self.loaded:
                return ok(self.report(label))
            return bad(113, f'Bad request.\nCould not find service "{label}" in domain for user gui: {UID}')
        label = argv[2].split("/")[-1] if verb == "bootout" else Path(argv[3]).stem
        if verb == "bootout":
            if label in self.stuck:
                return ok()
            self.pids.pop(label, None)
            return ok() if self.loaded.pop(label, None) is not None else bad(3, "No such process")
        if verb == "bootstrap":
            assert argv[2] == f"gui/{UID}", argv
            if label in self.fail_bootstrap:
                return bad(5, "Bootstrap failed: 5: Input/output error")
            if label not in self.ghosts:
                self.loaded[label] = "0"
            self.on_bootstrap(label)
            return ok()
        raise AssertionError(f"unexpected launchctl call: {argv}")

    def verbs(self, label: str | None = None) -> list[str]:
        out = []
        for c in self.calls:
            if Path(c[0]).name != "launchctl":
                continue
            if label is None or any(label in part for part in c[2:]):
                out.append(c[1])
        return out


def _template(dirpath: Path, name: str, **extra) -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    job = {
        "Label": f"{PREFIX}{name}",
        "ProgramArguments": [il.PLACEHOLDER_PYTHON, f"{il.PLACEHOLDER_REPO}/scripts/{name}.py", "once"],
        "StartInterval": 300,
    }
    job.update(extra)
    path = dirpath / f"{PREFIX}{name}.plist"
    path.write_bytes(plistlib.dumps(job))
    return path


@pytest.fixture
def machine(tmp_path) -> il.Machine:
    """A checkout with a real (executable) interpreter file and a .env."""
    repo = tmp_path / "checkout"
    py = repo / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    (repo / ".env").write_text("X=1\n")
    return il.Machine(repo=repo, python=py, home=tmp_path / "home")


@pytest.fixture
def agents(tmp_path) -> Path:
    return tmp_path / "LaunchAgents"


def _say():
    lines: list[str] = []
    return lines, lines.append


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_render_fills_placeholders_and_adds_the_common_block(tmp_path, machine):
    t = _template(tmp_path / "t", "job", EnvironmentVariables={"BETTING_DRY_RUN_FROM_MORNING": "true"})
    body = il.render(t, machine)
    assert il.PLACEHOLDER_REPO.encode() not in body and il.PLACEHOLDER_PYTHON.encode() not in body
    job = plistlib.loads(body)
    assert job["ProgramArguments"] == [str(machine.python), f"{machine.repo}/scripts/job.py", "once"]
    assert job["WorkingDirectory"] == str(machine.repo)
    assert job["StandardOutPath"] == f"{machine.repo}/logs/launchd-job.log"
    assert job["StandardErrorPath"] == f"{machine.repo}/logs/launchd-job-err.log"
    env = job["EnvironmentVariables"]
    assert env["HOME"] == str(machine.home) and env["PYTHONPATH"] == str(machine.repo)
    path = env["PATH"].split(":")
    assert path[0] == str(machine.python.parent), "a child `python3` must resolve to the same venv"
    assert "/opt/homebrew/bin" in path and "/usr/bin" in path
    assert env["BETTING_DRY_RUN_FROM_MORNING"] == "true", "job-specific env survives"
    assert il.render(t, machine) == body, "rendering is deterministic"


def test_every_real_job_gets_the_same_env_block_and_logs_under_the_repo(machine):
    """The brief's contract, on the real templates: three of them (fanta-tracker,
    state-backup, transfer-refresh) used to have no env block at all."""
    templates = il.template_paths()
    assert templates
    common = il.common_environment(machine)
    for t in templates:
        job = plistlib.loads(il.render(t, machine))
        env = job["EnvironmentVariables"]
        assert {k: env[k] for k in common} == common, t.name
        name = il.short_name(job["Label"])
        assert job["StandardOutPath"] == str(machine.repo / "logs" / f"launchd-{name}.log")
        assert job["StandardErrorPath"] == str(machine.repo / "logs" / f"launchd-{name}-err.log")
        assert job["WorkingDirectory"] == str(machine.repo)
        assert job["ProgramArguments"][0] == str(machine.python)
        flat = plistlib.dumps(job).decode()
        assert "__REPO__" not in flat and "__PYTHON__" not in flat and ".pyenv" not in flat, t.name


def test_a_path_with_xml_metacharacters_still_renders_a_valid_plist(tmp_path):
    odd = il.Machine(repo=tmp_path / "R&D <repo>", python=tmp_path / "R&D <repo>" / "py", home=tmp_path)
    job = plistlib.loads(il.render(_template(tmp_path / "t", "job"), odd))
    assert job["WorkingDirectory"] == str(odd.repo)


@pytest.mark.parametrize(
    "extra, complaint",
    [
        ({"WorkingDirectory": "/x"}, "WorkingDirectory"),
        ({"StandardOutPath": "/x/out.log"}, "StandardOutPath"),
        ({"EnvironmentVariables": {"PATH": "/usr/bin"}}, "EnvironmentVariables.PATH"),
        ({"ProgramArguments": ["/usr/bin/python3", "x.py"]}, "must start with __PYTHON__"),
        ({"Label": "com.seriea-pipeline.other"}, "does not match the filename"),
    ],
)
def test_a_template_that_breaks_the_contract_is_refused(tmp_path, machine, extra, complaint):
    t = _template(tmp_path / "t", "job", **extra)
    with pytest.raises(il.TemplateError, match=complaint):
        il.render(t, machine)


def test_a_stripped_template_is_refused(tmp_path, machine):
    t = tmp_path / f"{PREFIX}job.plist"
    t.write_bytes(b'["python3", "x.py"]')
    with pytest.raises(il.TemplateError):
        il.render(t, machine)


def test_only_and_skip_take_short_names_or_labels_and_reject_unknown_jobs(tmp_path):
    d = tmp_path / "t"
    for n in ("a", "b", "c"):
        _template(d, n)
    assert [t.stem for t in il.select_templates(d, only=["a", f"{PREFIX}c"])] == [f"{PREFIX}a", f"{PREFIX}c"]
    assert [t.stem for t in il.select_templates(d, skip=["b"])] == [f"{PREFIX}a", f"{PREFIX}c"]
    with pytest.raises(il.InstallRefused, match="unknown job"):
        il.select_templates(d, only=["nope"])


def test_schedule_and_command_descriptions(machine):
    cal = {"StartCalendarInterval": {"Hour": 5, "Minute": 0, "Weekday": 1}}
    assert il.describe_schedule(cal) == "weekly Mon 05:00"
    assert il.describe_schedule({"StartCalendarInterval": [{"Hour": 6, "Minute": 0}, {"Hour": 18, "Minute": 0}]}) == (
        "daily 06:00, 18:00"
    )
    assert il.describe_schedule({"StartInterval": 900, "RunAtLoad": True}) == "every 15 min + at load"
    assert il.describe_schedule({"KeepAlive": True, "RunAtLoad": True}) == "always on (KeepAlive) + at load"
    job = {
        "ProgramArguments": [str(machine.python), f"{machine.repo}/web/app.py"],
        "EnvironmentVariables": {"HOME": "/h", "FLAG": "1"},
    }
    assert il.describe_command(job, machine) == "FLAG=1 .venv/bin/python web/app.py"


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


def test_status_of_each_state(tmp_path, machine, agents):
    d = tmp_path / "t"
    ok, changed, stripped, missing = (_template(d, n) for n in ("ok", "changed", "stripped", "missing"))
    agents.mkdir()
    (agents / ok.name).write_bytes(il.render(ok, machine))
    (agents / changed.name).write_bytes(il.render(changed, machine).replace(b"once", b"twice"))
    (agents / stripped.name).write_bytes(b'["python3"]')
    listing = il.parse_listing(f"812\t0\t{PREFIX}ok\n-\t1\t{PREFIX}changed\n-\t0\tcom.apple.other\n")

    s = il.job_status(ok, machine, agents, listing)
    assert (s.installed, s.matches, s.loaded, s.pid, s.last_exit, s.ok) == (True, True, True, "812", "0", True)
    s = il.job_status(changed, machine, agents, listing)
    assert (s.installed, s.matches, s.loaded, s.last_exit, s.ok) == (True, False, True, "1", False)
    s = il.job_status(stripped, machine, agents, listing)
    assert (s.installed, s.stripped, s.matches, s.loaded, s.ok) == (True, True, False, False, False)
    s = il.job_status(missing, machine, agents, listing)
    assert (s.installed, s.matches, s.loaded, s.ok) == (False, None, False, False)
    # launchctl could not be asked: loaded is unknown, never "no"
    assert il.job_status(ok, machine, agents, None).loaded is None
    assert il.parse_listing(None) is None


def _interpreter(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def test_status_judges_against_the_interpreter_the_last_install_recorded(tmp_path, machine, agents, monkeypatch):
    """--python is a supported flag: without the record every job of such an
    install would read "differs" forever. And the record is the ONLY allowance:
    "any interpreter that exists" waved through a plist hand-edited to Apple's
    /usr/bin/python3, which has none of the dependencies."""
    t = _template(tmp_path / "t", "job")
    other = _interpreter(tmp_path / "other" / "python3")
    custom = replace(machine, python=other)
    assert il.install(custom, [t], agents, FakeLaunchd(), UID, sleep=lambda _s: None, out=lambda _l: None) == 0
    assert il.recorded_python(machine.repo) == other
    judged = replace(machine, python=il.recorded_python(machine.repo))
    assert il.job_status(t, judged, agents, {}).matches is True
    assert il.job_status(t, machine, agents, {}).matches is False, "the default render is not what is installed"

    stub = _interpreter(tmp_path / "stub" / "python3")
    (agents / t.name).write_bytes(il.render(t, replace(machine, python=stub)))
    assert il.job_status(t, judged, agents, {}).matches is False, "a hand edit to a third interpreter is drift"

    # Machine.installed(): explicit flag > the record > the default venv.
    monkeypatch.setattr(il, "REPO_ROOT", machine.repo)
    assert il.Machine.installed().python == other
    assert il.Machine.installed(str(stub)).python == stub
    other.unlink()  # the recorded interpreter is gone (a data/ restored from the old machine)
    assert il.recorded_python(machine.repo) is None
    assert il.Machine.installed().python == machine.repo / ".venv" / "bin" / "python"


def test_an_install_record_from_another_checkout_or_a_broken_one_is_ignored(machine):
    path = machine.repo / il.INSTALL_RECORD
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"repo": "/somewhere/else", "python": str(machine.python)}))
    assert il.recorded_python(machine.repo) is None
    path.write_text("{not json")
    assert il.recorded_python(machine.repo) is None
    path.write_text(json.dumps(["a list"]))
    assert il.recorded_python(machine.repo) is None
    path.write_text(json.dumps({"repo": str(machine.repo), "python": str(machine.python)}))
    assert il.recorded_python(machine.repo) == machine.python


def test_has_template_tells_a_scheduled_job_from_a_retired_one(tmp_path):
    assert il.has_template("morning") and il.has_template(f"{PREFIX}settlement")
    for name in il.RETIRED_JOBS:
        assert not il.has_template(name), name
    _template(tmp_path / "t", "x")
    assert il.has_template("x", tmp_path / "t") and not il.has_template("y", tmp_path / "t")


def test_status_exit_code_and_table(tmp_path, machine, agents):
    d = tmp_path / "t"
    a, b = _template(d, "a"), _template(d, "b")
    agents.mkdir()
    (agents / a.name).write_bytes(il.render(a, machine))
    fake = FakeLaunchd({f"{PREFIX}a": "0"})
    lines, say = _say()
    statuses, retired = il.collect_status(machine, agents, fake, [a, b], UID)
    assert il.print_status(statuses, retired, out=say) == 1
    assert "1/2 job(s)" in lines[-1]
    (agents / b.name).write_bytes(il.render(b, machine))
    fake.loaded[f"{PREFIX}b"] = "0"
    assert il.print_status(*il.collect_status(machine, agents, fake, [a, b], UID), out=say) == 0
    # a retired job that is still loaded keeps the exit code non-zero
    fake.loaded[f"{PREFIX}sofascore-watcher"] = "0"
    assert il.print_status(*il.collect_status(machine, agents, fake, [a, b], UID), out=say) == 1
    assert "RETIRED" in lines[-2] and "sofascore-watcher" in lines[-2]
    assert set(fake.verbs()) == {"print"}, "status only ever asks launchd questions"
    # launchd could not report on one of them: loaded is unknown for all, never "no"
    fake.mute = {f"{PREFIX}b"}
    statuses, _ = il.collect_status(machine, agents, fake, [a, b], UID)
    assert [s.loaded for s in statuses] == [None, None]


def test_the_state_of_a_job_is_read_from_the_login_session_one_label_at_a_time():
    """`launchctl list` answers for the caller's session: over SSH none of the
    jobs is in it, every job read "not loaded" and nothing was ever "running".
    `launchctl print gui/<uid>/<label>` asks the domain the installer loads into."""
    label = f"{PREFIX}morning"
    fake = FakeLaunchd({label: "0"})
    assert il.service_state(label, UID, fake) == il.Service(known=True, loaded=True, pid="-", last_exit="0")
    assert fake.calls == [[il.LAUNCHCTL, "print", f"gui/{UID}/{label}"]]

    fake.pids[label] = "4242"
    state = il.service_state(label, UID, fake)
    assert (state.pid, state.running) == ("4242", True), "the job's own pid, not the one in a nested block"

    assert il.service_state(f"{PREFIX}absent", UID, fake) == il.Service(known=True, loaded=False)
    fake.mute = {label}
    assert il.service_state(label, UID, fake) == il.Service(known=False), "an error is not 'not loaded'"
    fake.no_session = True
    assert il.service_state(f"{PREFIX}absent", UID, fake) == il.Service(known=False), "no domain is not 'not loaded'"


@pytest.mark.parametrize(
    "report, pid, last_exit",
    [
        ("\tstate = not running\n\tlast exit code = 1\n", "-", "1"),
        ("\tstate = not running\n\tlast exit code = (never exited)\n", "-", "-"),
        ("\tstate = running\n\tpid = 76155\n\tlast terminating signal = Terminated: 15\n", "76155", "-15"),
        # Apple does not promise this layout. A report that names no pid and does
        # not SAY the job is idle must read as running: unknown is never idle.
        ("\tstate = spawn scheduled\n", "?", "-"),
        ("\tsomething = else\n", "?", "-"),
        ("", "?", "-"),
    ],
)
def test_a_report_that_does_not_say_idle_is_not_read_as_idle(report, pid, last_exit):
    done = subprocess.CompletedProcess([], 0, f"gui/{UID}/x = {{\n{report}}}\n", "")
    state = il.service_state("x", UID, lambda _argv: done)
    assert (state.loaded, state.pid, state.last_exit, state.running) == (True, pid, last_exit, pid != "-")


# ---------------------------------------------------------------------------
# Install / uninstall / dry-run
# ---------------------------------------------------------------------------


def test_install_writes_the_render_and_reloads_each_job(tmp_path, machine, agents):
    d = tmp_path / "t"
    a, b = _template(d, "a"), _template(d, "b")
    fake = FakeLaunchd({f"{PREFIX}a": "0"})  # a is already loaded from an older copy
    lines, say = _say()
    rc = il.install(machine, [a, b], agents, fake, UID, sleep=lambda _s: None, out=say)
    assert rc == 0
    for t in (a, b):
        assert (agents / t.name).read_bytes() == il.render(t, machine)
        verbs = fake.verbs(t.stem)
        assert verbs.index("bootout") < verbs.index("bootstrap"), "unload the old definition before loading the new"
    assert set(fake.loaded) == {f"{PREFIX}a", f"{PREFIX}b"}
    assert (machine.repo / "logs").is_dir(), "launchd will not create the log directory"
    assert not list(agents.glob(".*")), "no temp file left behind by the atomic write"
    assert lines[-1].startswith("2/2 job(s) installed")
    assert il.recorded_python(machine.repo) == machine.python, "the interpreter the jobs run under is recorded"
    plutil = [c for c in fake.calls if Path(c[0]).name == "plutil"]
    assert plutil and all(c[1] == "-lint" for c in plutil), "plutil -convert must never be used"


def test_a_second_install_changes_nothing_and_reloads_nothing(tmp_path, machine, agents):
    """Idempotent: a reinstall must not bounce the web dashboard, the Telegram
    bot and the live loop just because someone ran it again."""
    d = tmp_path / "t"
    a, b = _template(d, "a"), _template(d, "b", KeepAlive=True)
    fake = FakeLaunchd()
    il.install(machine, [a, b], agents, fake, UID, sleep=lambda _s: None, out=lambda _l: None)
    fake.calls.clear()
    fake.pids[b.stem] = "812"  # the service is up, as a KeepAlive job always is
    lines, say = _say()
    assert il.install(machine, [a, b], agents, fake, UID, sleep=lambda _s: None, out=say) == 0
    assert set(fake.verbs()) == {"print"}, fake.verbs()
    assert lines[1:] == ["unchanged a", "unchanged b", f"2/2 job(s) installed and loaded from {machine.repo}"]

    # ...but an unchanged file that launchd has LOST is loaded again,
    del fake.loaded[a.stem]
    assert il.install(machine, [a, b], agents, fake, UID, sleep=lambda _s: None, out=say) == 0
    assert "bootstrap" in fake.verbs(a.stem) and "bootstrap" not in fake.verbs(b.stem)
    # and --force reloads everything.
    fake.calls.clear()
    assert il.install(machine, [a, b], agents, fake, UID, force=True, sleep=lambda _s: None, out=say) == 0
    assert "bootstrap" in fake.verbs(a.stem) and "bootstrap" in fake.verbs(b.stem)


def test_a_job_that_is_running_right_now_is_not_reloaded_unless_forced(tmp_path, machine, agents):
    """`launchctl bootout` kills the whole process group: the morning pipeline
    at minute 10 of 23, or a T-30 bet commit halfway through the journal write."""
    d = tmp_path / "t"
    job = _template(d, "pipeline", StartCalendarInterval={"Hour": 8, "Minute": 0})
    service = _template(d, "service", KeepAlive=True)
    agents.mkdir()
    old = b"<plist><!-- an older definition --></plist>"
    for t in (job, service):
        (agents / t.name).write_bytes(old)
    fake = FakeLaunchd({job.stem: "0", service.stem: "0"})
    fake.pids = {job.stem: "4242", service.stem: "812"}
    lines, say = _say()

    assert il.install(machine, [job, service], agents, fake, UID, sleep=lambda _s: None, out=say) == 1
    assert (agents / job.name).read_bytes() == old, "neither rewritten nor reloaded: launchd keeps what it is running"
    assert set(fake.verbs(job.stem)) == {"print"}, "asked about, never touched"
    deferred = [line for line in lines if line.startswith("DEFERRED")]
    assert len(deferred) == 1 and "pipeline" in deferred[0] and "pid 4242" in deferred[0] and "--force" in deferred[0]
    # a KeepAlive service is ALWAYS running; a changed one is reloaded, that is what an install is for
    assert (agents / service.name).read_bytes() == il.render(service, machine)
    assert "bootstrap" in fake.verbs(service.stem)
    assert lines[-1].startswith("1/2 job(s)")

    assert il.install(machine, [job, service], agents, fake, UID, force=True, sleep=lambda _s: None, out=say) == 0
    assert (agents / job.name).read_bytes() == il.render(job, machine)


def test_install_refuses_from_a_linked_git_worktree_unless_told_it_is_meant(tmp_path, machine, agents):
    """A worktree is removed after its branch is merged — and with it the
    WorkingDirectory, PYTHONPATH and script path of every job installed from it."""
    t = _template(tmp_path / "t", "a")
    (machine.repo / ".git").write_text("gitdir: /main/.git/worktrees/x\n")  # a FILE: that is what a linked worktree has
    fake = FakeLaunchd()
    with pytest.raises(il.InstallRefused, match="linked git worktree"):
        il.install(machine, [t], agents, fake, UID, sleep=lambda _s: None)
    assert not agents.exists() and fake.calls == []
    quiet = {"sleep": lambda _s: None, "out": lambda _l: None}
    assert il.install(machine, [t], agents, fake, UID, allow_worktree=True, **quiet) == 0
    # the main checkout has a .git DIRECTORY and is never refused
    (machine.repo / ".git").unlink()
    (machine.repo / ".git").mkdir()
    assert il.preflight(machine) == []


def test_a_file_that_cannot_be_written_fails_that_job_and_not_the_run(tmp_path, machine, agents, monkeypatch):
    """An OSError used to escape as a traceback with half the jobs reloaded and
    nothing saying which."""
    d = tmp_path / "t"
    a, b = _template(d, "a"), _template(d, "b")
    real_write = il._atomic_write

    def write(path, body):
        if path.name == a.name:
            raise PermissionError(13, "Permission denied", str(path))
        real_write(path, body)

    monkeypatch.setattr(il, "_atomic_write", write)
    fake = FakeLaunchd()
    lines, say = _say()
    assert il.install(machine, [a, b], agents, fake, UID, sleep=lambda _s: None, out=say) == 1
    assert any(line.startswith("FAILED    a") and "could not write" in line for line in lines)
    assert "installed b" in lines and "bootstrap" not in fake.verbs(a.stem)


def test_install_refuses_without_an_interpreter_and_touches_nothing(tmp_path, machine, agents):
    t = _template(tmp_path / "t", "a")
    machine.python.unlink()
    fake = FakeLaunchd()
    with pytest.raises(il.InstallRefused, match="interpreter not found"):
        il.install(machine, [t], agents, fake, UID, sleep=lambda _s: None)
    assert not agents.exists() and fake.calls == []


def test_install_warns_but_proceeds_without_dotenv(tmp_path, machine, agents):
    t = _template(tmp_path / "t", "a")
    (machine.repo / ".env").unlink()
    lines, say = _say()
    assert il.install(machine, [t], agents, FakeLaunchd(), UID, sleep=lambda _s: None, out=say) == 0
    assert lines[0].startswith("WARNING:") and ".env is missing" in lines[0]
    assert (agents / t.name).exists()


def test_a_lint_failure_stops_the_install_before_anything_is_written(tmp_path, machine, agents):
    d = tmp_path / "t"
    a, b = _template(d, "a"), _template(d, "b")
    fake = FakeLaunchd()
    fake.lint_rejects = {b.stem}
    with pytest.raises(il.InstallRefused, match="plutil -lint rejected: b"):
        il.install(machine, [a, b], agents, fake, UID, sleep=lambda _s: None)
    assert not agents.exists() and set(fake.verbs()) <= {"print"}, "launchd was asked, nothing was changed"


def test_a_failed_bootstrap_is_named_and_fails_the_run(tmp_path, machine, agents):
    d = tmp_path / "t"
    a, b = _template(d, "a"), _template(d, "b")
    fake = FakeLaunchd()
    fake.fail_bootstrap = {b.stem}
    lines, say = _say()
    naps: list[float] = []
    assert il.install(machine, [a, b], agents, fake, UID, sleep=naps.append, out=say) == 1
    assert fake.verbs(b.stem).count("bootstrap") == il.BOOTSTRAP_ATTEMPTS, "bootout is async: bootstrap is retried"
    assert naps, "and it waits between attempts"
    assert any(line.startswith("FAILED") and " b " in line and "Bootstrap failed" in line for line in lines)
    assert any(line.startswith("installed a") for line in lines)
    assert lines[-1].startswith("1/2 job(s)")


def test_a_failed_bootstrap_leaves_the_job_unloaded_and_the_next_run_loads_it(tmp_path, machine, agents):
    """The rendered file is on disk after a failed bootstrap. "File equals the
    render" alone would call the job unchanged from then on; it is not loaded,
    so the rerun loads it."""
    t = _template(tmp_path / "t", "a")
    fake = FakeLaunchd()
    fake.fail_bootstrap = {t.stem}
    quiet = {"sleep": lambda _s: None}
    lines, say = _say()
    assert il.install(machine, [t], agents, fake, UID, out=say, **quiet) == 1
    assert (agents / t.name).read_bytes() == il.render(t, machine) and t.stem not in fake.loaded
    assert any("NOT loaded now" in line for line in lines)
    fake.fail_bootstrap = set()
    lines.clear()
    assert il.install(machine, [t], agents, fake, UID, out=say, **quiet) == 0
    assert "installed a" in lines and t.stem in fake.loaded


def test_a_bootout_that_never_finishes_writes_nothing_and_is_never_called_unchanged(tmp_path, machine, agents):
    """The false OK: the new file was written BEFORE the reload, bootout gave up
    silently with the old definition still loaded, bootstrap failed — and the
    next run saw "file equals the render, label loaded", said `unchanged`, exit
    0, with launchd still running the pre-migration paths. Status and the
    health check agreed. Now nothing is written until launchd has let go."""
    t = _template(tmp_path / "t", "a")
    agents.mkdir()
    old = b"<plist><!-- the definition launchd is running --></plist>"
    (agents / t.name).write_bytes(old)
    fake = FakeLaunchd({t.stem: "0"})
    fake.stuck = {t.stem}
    naps: list[float] = []
    lines, say = _say()

    assert il.install(machine, [t], agents, fake, UID, sleep=naps.append, out=say) == 1
    assert (agents / t.name).read_bytes() == old and "bootstrap" not in fake.verbs(t.stem)
    assert len(naps) == il.BOOTOUT_POLLS, "it waited the whole grace period first"
    failed = [line for line in lines if line.startswith("FAILED")]
    assert len(failed) == 1 and "still loaded" in failed[0] and "nothing was written" in failed[0]

    lines.clear()
    assert il.install(machine, [t], agents, fake, UID, sleep=lambda _s: None, out=say) == 1, (
        "and again: never 'unchanged'"
    )
    assert not any(line.startswith("unchanged") for line in lines)
    status = il.job_status(t, machine, agents, il.launchctl_listing(fake, UID, [t.stem]))
    assert (status.matches, status.loaded, status.ok) == (False, True, False), "status tells the truth meanwhile"

    fake.stuck = set()
    assert il.install(machine, [t], agents, fake, UID, sleep=lambda _s: None, out=say) == 0
    assert (agents / t.name).read_bytes() == il.render(t, machine)


def test_a_job_launchd_cannot_report_on_is_not_reloaded(tmp_path, machine, agents):
    """Unknown is not idle. The guard used to sit behind "if the listing could
    be read": with launchd not answering, a changed job was booted out — the
    morning pipeline, mid-run — and only afterwards reported as unverifiable."""
    d = tmp_path / "t"
    job = _template(d, "pipeline", StartCalendarInterval={"Hour": 8, "Minute": 0})
    service = _template(d, "service", KeepAlive=True)
    agents.mkdir()
    old = b"<plist><!-- an older definition --></plist>"
    for t in (job, service):
        (agents / t.name).write_bytes(old)
    fake = FakeLaunchd({job.stem: "0", service.stem: "0"})
    fake.pids = {job.stem: "4242"}
    fake.mute = {job.stem, service.stem}
    lines, say = _say()

    assert il.install(machine, [job, service], agents, fake, UID, sleep=lambda _s: None, out=say) == 1
    assert set(fake.verbs(job.stem)) == {"print"} and fake.pids == {job.stem: "4242"}, "the run was left alone"
    assert any(line.startswith("DEFERRED  pipeline") and "could not say" in line for line in lines)
    # the service may be bounced (launchd restarts it), but with the unload
    # unconfirmed nothing is written next to the old definition
    assert any(line.startswith("FAILED    service") and "could not confirm" in line for line in lines)
    assert (agents / service.name).read_bytes() == old and (agents / job.name).read_bytes() == old
    assert "bootstrap" not in fake.verbs()

    # --force means "reload it anyway" — and still never writes over an unconfirmed unload
    assert il.install(machine, [job], agents, fake, UID, force=True, sleep=lambda _s: None, out=say) == 1
    assert (agents / job.name).read_bytes() == old


def test_a_run_that_starts_while_the_install_is_under_way_is_seen(tmp_path, machine, agents):
    """One snapshot before the loop is a minute old by the eighteenth job. The
    state is asked per label, right before that label is touched."""
    d = tmp_path / "t"
    first = _template(d, "a")
    second = _template(d, "b", StartCalendarInterval={"Hour": 8, "Minute": 0})
    agents.mkdir()
    (agents / second.name).write_bytes(b"<plist><!-- older --></plist>")
    fake = FakeLaunchd({second.stem: "0"})

    def started(label: str) -> None:  # b's 08:00 run begins while a is being loaded
        if label == first.stem:
            fake.pids[second.stem] = "9001"

    fake.on_bootstrap = started
    lines, say = _say()
    assert il.install(machine, [first, second], agents, fake, UID, sleep=lambda _s: None, out=say) == 1
    assert "installed a" in lines and any(line.startswith("DEFERRED  b") and "pid 9001" in line for line in lines)
    assert "bootout" not in fake.verbs(second.stem)


def test_install_fails_closed_when_it_cannot_verify(tmp_path, machine, agents):
    t = _template(tmp_path / "t", "a")
    fake = FakeLaunchd()
    fake.on_bootstrap = fake.mute.add  # launchd stops answering right after the load
    lines, say = _say()
    assert il.install(machine, [t], agents, fake, UID, sleep=lambda _s: None, out=say) == 1
    assert any(line.startswith("FAILED") and "could not verify" in line for line in lines)

    # and a bootstrap that exits 0 with nothing loaded is not an install
    fake = FakeLaunchd()
    fake.ghosts = {t.stem}
    lines.clear()
    assert il.install(machine, [t], agents, fake, UID, sleep=lambda _s: None, out=say) == 1
    assert any(line.startswith("FAILED") and "not loaded after bootstrap" in line for line in lines)


def test_install_refuses_when_nobody_is_logged_in_at_the_console(tmp_path, machine, agents):
    """LaunchAgents load into gui/<uid>, which exists only while that user has
    a login session: a headless Mac reached over SSH has none until someone
    logs in. One clear refusal instead of eighteen "Bootstrap failed: 125"."""
    t = _template(tmp_path / "t", "a")
    fake = FakeLaunchd()
    fake.no_session = True
    with pytest.raises(il.InstallRefused, match=f"no gui/{UID} domain"):
        il.install(machine, [t], agents, fake, UID, sleep=lambda _s: None)
    assert not agents.exists() and il.recorded_python(machine.repo) is None
    assert fake.verbs() == ["print"], "one question, no change"


# ---------------------------------------------------------------------------
# One interpreter per checkout, and it sticks
# ---------------------------------------------------------------------------


@pytest.fixture
def checkout(tmp_path, machine, monkeypatch):
    """main() pointed at a temp checkout with three templates and a fake uid."""
    d = tmp_path / "t"
    for name in "abc":
        _template(d, name)
    monkeypatch.setattr(il, "REPO_ROOT", machine.repo)
    monkeypatch.setattr(il, "TEMPLATE_DIR", d)
    monkeypatch.setattr(il.os, "getuid", lambda: UID)
    monkeypatch.setattr(il.time, "sleep", lambda _s: None)
    monkeypatch.setattr(il.Path, "home", classmethod(lambda _cls: machine.home))
    return d


def test_the_interpreter_an_install_asked_for_sticks_until_another_is_asked_for(tmp_path, machine, agents, checkout):
    """The record used to hold whatever the LAST run rendered for: a plain
    `--only web-dashboard` after a `--python Y` install flipped it back to the
    default and 17 jobs read as drift on every health cycle — and the fix the
    health check prints (the plain installer command) undid the --python choice."""
    other = _interpreter(tmp_path / "other" / "python3")
    third = _interpreter(tmp_path / "third" / "python3")
    fake = FakeLaunchd()
    la = ["--launch-agents-dir", str(agents)]
    render_for = lambda name, py: il.render(checkout / f"{PREFIX}{name}.plist", replace(machine, python=py))  # noqa: E731

    assert il.main(["--python", str(other), *la], runner=fake) == 0
    assert il.recorded_python(machine.repo) == other

    # a plain partial run, a plain full run and --status all keep using it
    fake.calls.clear()
    assert il.main(["--only", "a", *la], runner=fake) == 0
    assert il.main(la, runner=fake) == 0
    assert il.main(["--status", *la], runner=fake) == 0
    assert set(fake.verbs()) == {"print"}, "nothing was reloaded: every job already is what a rerun renders"
    assert il.recorded_python(machine.repo) == other
    assert all((agents / f"{PREFIX}{n}.plist").read_bytes() == render_for(n, other) for n in "abc")

    # changing it for ONE job would strand the other two: refused, nothing touched
    assert il.main(["--only", "a", "--python", str(third), *la], runner=fake) == 2
    assert il.main(["--dry-run", "--only", "a", "--python", str(third), *la], runner=fake) == 2
    assert il.recorded_python(machine.repo) == other
    assert (agents / f"{PREFIX}a.plist").read_bytes() == render_for("a", other)

    # a full install changes it, and going back to the default is the same move
    assert il.main(["--python", str(third), *la], runner=fake) == 0
    assert il.recorded_python(machine.repo) == third
    assert all((agents / f"{PREFIX}{n}.plist").read_bytes() == render_for(n, third) for n in "abc")
    assert il.main(["--python", str(machine.python), *la], runner=fake) == 0
    assert il.recorded_python(machine.repo) == machine.python


def test_a_partial_first_install_may_name_its_interpreter(tmp_path, machine, agents, checkout, capsys):
    """Nothing else is installed, so nothing is stranded: `--skip x --python Y`
    on a fresh machine must work, and the later plain run finishes on Y."""
    other = _interpreter(tmp_path / "other" / "python3")
    fake = FakeLaunchd()
    la = ["--launch-agents-dir", str(agents)]
    c = checkout / f"{PREFIX}c.plist"
    # ...nor is a copy left over from the old machine: it matches no interpreter
    # of this checkout, so it is drift already and this run changes nothing about it
    agents.mkdir()
    leftover = b"<plist><!-- /Users/old/Projects, pyenv --></plist>"
    (agents / c.name).write_bytes(leftover)
    assert il.main(["--skip", "c", "--python", str(other), *la], runner=fake) == 0
    assert (agents / c.name).read_bytes() == leftover
    assert il.main(la, runner=fake) == 0
    assert (agents / c.name).read_bytes() == il.render(c, replace(machine, python=other))
    assert "refused" not in capsys.readouterr().err.lower()


def test_a_deferred_job_reads_as_drift_until_the_rerun_which_needs_no_flag(tmp_path, machine, agents, checkout):
    """The interpreter is recorded when the install starts, not when a job
    succeeds: the job that could not be reloaded IS on the old interpreter, and
    the rerun must not need the flag again to finish the move."""
    fake = FakeLaunchd()
    la = ["--launch-agents-dir", str(agents)]
    assert il.main(la, runner=fake) == 0
    other = _interpreter(tmp_path / "other" / "python3")
    fake.pids[f"{PREFIX}b"] = "4242"  # b is in the middle of a run
    assert il.main(["--python", str(other), *la], runner=fake) == 1
    assert il.recorded_python(machine.repo) == other
    b = checkout / f"{PREFIX}b.plist"
    assert (agents / b.name).read_bytes() == il.render(b, machine), "b still runs under the old interpreter"
    statuses, _ = il.collect_status(il.Machine.installed(), agents, fake, il.template_paths(checkout), UID)
    assert [s.matches for s in statuses] == [True, False, True]

    del fake.pids[f"{PREFIX}b"]
    assert il.main(la, runner=fake) == 0
    assert (agents / b.name).read_bytes() == il.render(b, replace(machine, python=other))


def test_the_health_check_asks_the_login_session_too(tmp_path, machine, agents, monkeypatch):
    """Left to itself the health check ran `launchctl list`. From the health
    monitor (a LaunchAgent) that happened to be the right session; from an SSH
    shell it reported 18 jobs installed but not loaded."""
    import os

    from scripts.pipeline import health_check as hc

    d = tmp_path / "t"
    a, b = _template(d, "a"), _template(d, "b")
    fake = FakeLaunchd()
    il.install(machine, [a, b], agents, fake, UID, sleep=lambda _s: None, out=lambda _l: None)
    fake.loaded[b.stem] = "3"  # b's last run failed
    monkeypatch.setattr(hc, "_launchctl_read", fake)
    monkeypatch.setattr(os, "getuid", lambda: UID)
    fake.calls.clear()
    out = hc.check_launchd_plists(repo_dir=d, installed_dir=agents, machine=machine)
    assert out["problems"] == ["b: last exit 3"], out
    asked = {c[2] for c in fake.calls}
    assert f"gui/{UID}/{a.stem}" in asked and f"gui/{UID}/{PREFIX}sofascore-watcher" in asked, "retired jobs too"

    del fake.loaded[a.stem]
    out = hc.check_launchd_plists(repo_dir=d, installed_dir=agents, machine=machine)
    assert "a: installed but not loaded" in out["problems"]
    fake.mute = {a.stem}
    out = hc.check_launchd_plists(repo_dir=d, installed_dir=agents, machine=machine)
    assert out["status"] == "WARNING" and "launchctl could not be asked" in out["detail"]
    assert "a: installed but not loaded" not in out["problems"], "unknown is not 'not loaded'"


def test_a_whole_set_install_removes_retired_jobs_and_a_narrowed_one_does_not(tmp_path, machine, agents):
    t = _template(tmp_path / "t", "a")
    agents.mkdir()
    old = agents / f"{PREFIX}scrape-epl-current.plist"
    old.write_bytes(b"<plist/>")
    watcher = f"{PREFIX}sofascore-watcher"
    fake = FakeLaunchd({watcher: "0"})  # loaded with no file: still has to go

    il.install(machine, [t], agents, fake, UID, retire=False, sleep=lambda _s: None, out=lambda _l: None)
    assert old.exists() and watcher in fake.loaded, "--only/--skip must touch nothing but the named jobs"

    lines, say = _say()
    assert il.install(machine, [t], agents, fake, UID, sleep=lambda _s: None, out=say) == 0
    assert not old.exists() and watcher not in fake.loaded
    assert sum(line.startswith("retired") for line in lines) == 2

    # a retired job launchd will not let go of is a failure, said once, file gone
    fake.loaded[watcher] = "0"
    fake.stuck = {watcher}
    lines.clear()
    assert il.install(machine, [t], agents, fake, UID, sleep=lambda _s: None, out=say) == 1
    assert any(line.startswith("FAILED    sofascore-watcher") and "still loaded" in line for line in lines)
    assert "unchanged a" in lines


def test_uninstall_unloads_and_removes(tmp_path, machine, agents):
    d = tmp_path / "t"
    a, b = _template(d, "a"), _template(d, "b")
    fake = FakeLaunchd()
    il.install(machine, [a, b], agents, fake, UID, sleep=lambda _s: None, out=lambda _l: None)
    lines, say = _say()
    assert il.uninstall([a], agents, fake, UID, retire=False, sleep=lambda _s: None, out=say) == 0
    assert not (agents / a.name).exists() and (agents / b.name).exists()
    assert set(fake.loaded) == {f"{PREFIX}b"}
    assert lines == ["removed   a"]

    fake.stuck = {b.stem}
    lines.clear()
    assert il.uninstall([b], agents, fake, UID, retire=False, sleep=lambda _s: None, out=say) == 1
    assert not (agents / b.name).exists(), "the file goes either way: gone at the next login at the latest"
    assert lines[0].startswith("FAILED    b") and "still loaded" in lines[0]


def test_dry_run_prints_every_job_and_touches_nothing(tmp_path, machine, agents):
    d = tmp_path / "t"
    a = _template(d, "a", RunAtLoad=True)
    b = _template(d, "b", StartCalendarInterval={"Hour": 8, "Minute": 0})
    fake = FakeLaunchd()
    lines, say = _say()
    assert il.dry_run(machine, [a, b], fake, out=say) == 0
    text = "\n".join(lines)
    assert "every 5 min + at load" in text and ".venv/bin/python scripts/a.py once" in text
    assert "2 job(s) rendered, plutil -lint OK for each. Nothing was installed." in text
    assert not agents.exists() and fake.verbs() == [], "no launchctl call and no installed file"
    assert not (machine.repo / "logs").exists()

    fake.lint_rejects = {a.stem}
    assert il.dry_run(machine, [a, b], fake, out=say) == 1


def test_dry_run_says_an_install_would_be_refused(tmp_path, machine):
    machine.python.unlink()
    lines, say = _say()
    rc = il.dry_run(machine, [_template(tmp_path / "t", "a")], FakeLaunchd(), out=say)
    assert any(line.startswith("WOULD REFUSE TO INSTALL") for line in lines)
    assert rc == 2, "a dry run used as a gate must not say 0 when the install would refuse"
    assert any("1 job(s) rendered" in line for line in lines), "the table is still printed"


# ---------------------------------------------------------------------------
# CLI + the guard that keeps tests off the real launchd
# ---------------------------------------------------------------------------


def test_the_real_runner_refuses_under_pytest():
    with pytest.raises(RuntimeError, match="under pytest"):
        il.real_runner([il.LAUNCHCTL, "list"])


def test_a_command_that_cannot_run_is_a_failed_command_not_a_traceback(monkeypatch, tmp_path):
    """Outside pytest the runner must never raise: an install that dies on a
    hung launchctl leaves half the jobs reloaded and nothing saying which."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    done = il.real_runner([str(tmp_path / "no-such-launchctl"), "list"])
    assert done.returncode == 127 and "FileNotFoundError" in done.stderr
    assert il.launchctl_listing(lambda _argv: done, UID, ["x"]) is None, "and that reads as 'could not ask'"


def test_the_installed_plist_is_never_group_or_world_writable(tmp_path, machine, agents):
    """launchd refuses such a file; the mode must not depend on the caller's umask."""
    import os

    t = _template(tmp_path / "t", "a")
    before = os.umask(0o000)
    try:
        il.install(machine, [t], agents, FakeLaunchd(), UID, sleep=lambda _s: None, out=lambda _l: None)
    finally:
        os.umask(before)
    assert (agents / t.name).stat().st_mode & 0o777 == 0o644


def test_a_relative_interpreter_is_made_absolute_but_the_venv_symlink_is_kept(tmp_path, monkeypatch):
    """resolve() would follow .venv/bin/python to the base interpreter and run
    every job outside the venv; a relative path would mean nothing to launchd."""
    base = tmp_path / "base-python"
    base.write_text("#!/bin/sh\n")
    (tmp_path / "venv" / "bin").mkdir(parents=True)
    (tmp_path / "venv" / "bin" / "python").symlink_to(base)
    monkeypatch.chdir(tmp_path)
    assert il.Machine.here("venv/bin/python").python == tmp_path / "venv" / "bin" / "python"


def test_main_dry_run_covers_the_real_templates(tmp_path, capsys):
    fake = FakeLaunchd()
    # --python / --allow-worktree: the verdict must not depend on WHERE the suite
    # runs (a worktree has no .venv and a .git file; the main checkout has both).
    argv = ["--dry-run", "--python", sys.executable, "--allow-worktree", "--launch-agents-dir", str(tmp_path / "LA")]
    rc = il.main(argv, runner=fake)
    out = capsys.readouterr().out
    assert rc == 0
    for t in il.template_paths():
        assert il.short_name(t.stem) in out
    assert fake.verbs() == [] and not (tmp_path / "LA").exists()


def test_main_refuses_an_unknown_job_with_exit_2(tmp_path, capsys):
    rc = il.main(["--status", "--only", "nope", "--launch-agents-dir", str(tmp_path)], runner=FakeLaunchd())
    assert rc == 2 and "unknown job" in capsys.readouterr().err


def test_main_install_refuses_when_the_interpreter_is_missing(tmp_path, capsys):
    fake = FakeLaunchd()
    rc = il.main(
        ["--python", str(tmp_path / "no" / "python"), "--launch-agents-dir", str(tmp_path / "LA")], runner=fake
    )
    assert rc == 2 and "interpreter not found" in capsys.readouterr().err
    assert fake.calls == [] and not (tmp_path / "LA").exists()


@pytest.mark.parametrize(
    "argv, expected",
    [
        ([], {"retire": True, "force": False, "allow_worktree": False}),
        (["--only", "morning"], {"retire": False, "force": False, "allow_worktree": False}),
        (["--skip", "morning"], {"retire": True, "force": False, "allow_worktree": False}),
        (["--force", "--allow-worktree"], {"retire": True, "force": True, "allow_worktree": True}),
    ],
)
def test_main_maps_the_flags_onto_the_install(monkeypatch, tmp_path, argv, expected):
    """--only is surgical (retired jobs are left alone); --skip is still
    "everything but", so it cleans them up like a whole-set run."""
    seen: dict = {}

    def fake_install(machine, templates, installed_dir, runner, uid, **kwargs):
        seen.update(kwargs, n=len(templates))
        return 0

    monkeypatch.setattr(il, "install", fake_install)
    assert il.main([*argv, "--launch-agents-dir", str(tmp_path)], runner=FakeLaunchd()) == 0
    n = seen.pop("n")
    assert seen == expected
    assert n == (1 if "--only" in argv else len(il.template_paths()) - ("--skip" in argv))
