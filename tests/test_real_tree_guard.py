"""The tripwire in conftest.py: no test writes the repo's real data/ or logs/.

Measured 2026-12-04: one `pytest tests/` rewrote the live bankroll.json,
history.json and risk_state.json (reduce_stakes true -> false), touched both
ledger locks, left a junk job in scheduler_state.json and fetched Wikipedia
into data/external/. Every offender believed it had redirected its paths.

Two layers, tested here against a stand-in repo under tmp_path:

- an audit hook that sees every Python-level write of this process and, once
  collection is over, REFUSES one aimed at data/ or logs/;
- a stat-only scan of the state files for the writers no hook can see
  (a subprocess, catboost / duckdb / pyarrow called directly).
"""

import contextlib
import os
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from config.settings import atomic_write_json
from tests import conftest as C

BANKROLL = "data/betting/bankroll.json"
RISK = "data/betting/risk_state.json"
STATE = "data/pipeline_state.json"


@pytest.fixture
def repo(tmp_path):
    """A stand-in repo root holding the kinds of file the real one does."""
    root = tmp_path / "repo"
    for d in (
        "data/betting",
        "data/models/universal/over_under",
        "data/features",
        "data/parsed",
        "data/external/sofascore/matches/2026",
        "data/raw/html",
        "logs",
    ):
        (root / d).mkdir(parents=True)
    (root / STATE).write_text("{}")
    (root / BANKROLL).write_text('{"balance": 1000}')
    return root


@pytest.fixture
def guard(repo):
    """A guard aimed at the stand-in and fed by the same audit hook as the real one."""
    g = C.RealTreeGuard(repo)
    C._GUARDS.append(g)
    yield g
    C._GUARDS.remove(g)


def _in_another_process(code: str, *args) -> None:
    """A writer the audit hook cannot see: it is not this process."""
    subprocess.run([sys.executable, "-I", "-S", "-c", code, *map(str, args)], check=True)  # noqa: S603 - own code


def _verbs(lines: list[str]) -> dict[str, str]:
    """{relative path: verb} out of the guard's report lines."""
    return {line.split()[1]: line.split()[0] for line in lines if line.split()[0] != "the"}


# ---------------------------------------------------------------------------
# The stat scan
# ---------------------------------------------------------------------------


def test_the_scan_names_a_created_a_modified_and_a_deleted_file(repo):
    before = C.state_snapshot(repo)
    assert C.state_diff(before, C.state_snapshot(repo)) == {}

    (repo / RISK).write_text("{}")
    (repo / BANKROLL).write_text('{"balance": 990.5}')
    (repo / STATE).unlink()

    changes = C.state_diff(before, C.state_snapshot(repo))
    assert {os.path.relpath(p, repo): verb for p, verb in changes.items()} == {
        RISK: "created",
        BANKROLL: "modified",
        STATE: "deleted",
    }


def test_a_rewrite_of_the_same_size_is_still_a_modification(repo):
    """Size alone would miss reduce_stakes true -> false padded to the same
    length; the mtime is the other half of the signature."""
    before = C.state_snapshot(repo)
    path = repo / BANKROLL
    stamp = path.stat().st_mtime_ns
    path.write_text('{"balance": 1001}')  # same 17 bytes
    os.utime(path, ns=(stamp + 2_000_000_000, stamp + 2_000_000_000))  # not left to the clock's resolution

    assert C.state_diff(before, C.state_snapshot(repo)) == {str(path): "modified"}


def test_a_rewrite_that_keeps_the_old_timestamp_is_caught_by_its_size(repo):
    """The other half: a restore that preserves mtimes (cp -p, rsync -t,
    shutil.copy2) leaves the clock where it was."""
    before = C.state_snapshot(repo)
    path = repo / BANKROLL
    stamp = path.stat().st_mtime_ns
    path.write_text('{"balance": 1000, "peak_balance": 1278.06}')
    os.utime(path, ns=(stamp, stamp))

    assert C.state_diff(before, C.state_snapshot(repo)) == {str(path): "modified"}


def test_the_scan_covers_the_state_files_and_skips_the_raw_dumps(repo):
    """The brief for the scan: state, not the tens of thousands of per-match
    JSONs. data/external is taken two levels deep and no further."""
    inside = [
        "data/pipeline_state.json",
        "data/betting/bankroll.json",
        "data/models/universal/over_under/ou_2_5_catboost.cbm",  # models: the whole subtree
        "data/features/features_serie_a.parquet",
        "data/parsed/matches.parquet",
        "data/external/referee_assignments.parquet",
        "data/external/sofascore/match_incidents.parquet",
        "data/bankroll/state.json",
        "data/pipeline/t30_ticket_state.json",
        "data/feedback/analysis.json",
        "data/calibration/temperature.json",
        "logs/pipeline.log",
    ]
    outside = [
        "data/external/sofascore/matches/2026/15234.json",  # a per-match raw dump
        "data/external/sofascore/matches/index.json",
        "data/raw/html/2026.html",
    ]
    for rel in inside + outside:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("x")
    (repo / "data/features/cache").mkdir()
    (repo / "data/features/cache/step_01.parquet").write_text("x")
    outside.append("data/features/cache/step_01.parquet")  # features/ and parsed/: their own files only

    seen = {os.path.relpath(p, repo) for p in C.state_snapshot(repo)}
    assert seen == set(inside)
    assert not seen & set(outside)


def test_a_tree_with_no_data_at_all_is_an_empty_snapshot(tmp_path):
    assert C.state_snapshot(tmp_path / "fresh-clone") == {}


# ---------------------------------------------------------------------------
# The audit hook, before it is armed: writes happen and are reported
# ---------------------------------------------------------------------------


def test_a_python_write_is_reported_with_its_verb_and_the_code_that_made_it(guard, repo):
    (repo / RISK).write_text("{}")
    with open(repo / BANKROLL, "a") as f:
        f.write("\n")
    (repo / STATE).unlink()

    lines = guard.check()
    assert _verbs(lines) == {RISK: "created", BANKROLL: "modified", STATE: "deleted"}
    here = "test_a_python_write_is_reported_with_its_verb_and_the_code_that_made_it (tests/test_real_tree_guard.py:"
    assert all(here in line for line in lines)
    assert guard.check() == [], "a write is reported once"


def test_an_atomic_write_is_reported_as_its_target_not_as_its_temp_file(guard, repo):
    atomic_write_json(repo / "data/betting/history.json", [])

    lines = guard.check()
    assert _verbs(lines) == {"data/betting/history.json": "created"}
    assert "atomic_write_json (config/settings.py:" in lines[0]


def test_what_the_hook_reported_is_not_reported_again_by_the_scan(guard, repo):
    (repo / RISK).write_text("{}")
    assert _verbs(guard.check()) == {RISK: "created"}
    assert guard.check("tests/x.py::next_test") == []


def test_reads_and_writes_elsewhere_are_none_of_its_business(guard, repo, tmp_path):
    guard.armed = True  # nothing below may be refused either
    (repo / BANKROLL).read_text()
    with open(repo / STATE, "rb") as f:
        f.read()
    os.close(os.open(repo / STATE, os.O_RDONLY))
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "frame.parquet")
    assert len(pd.read_parquet(tmp_path / "frame.parquet")) == 1
    (tmp_path / "out.json").write_text("{}")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "generated.py").write_text("")  # the repo outside data/ and logs/
    (repo / "database").mkdir()  # 'data' is a path component, not a prefix
    (repo / "database" / "x.json").write_text("{}")

    assert guard.check("tests/x.py::reader") == []


# ---------------------------------------------------------------------------
# The audit hook, armed: the write never happens
# ---------------------------------------------------------------------------


def test_once_armed_a_write_is_refused_and_reported_even_when_the_code_swallowed_it(guard, repo, tmp_path):
    guard.armed = True
    bankroll = repo / BANKROLL
    was = bankroll.read_text()
    staged = tmp_path / "staged.json"
    staged.write_text("{}")
    deep = repo / "data/external/sofascore/matches/2026/15234.json"  # outside the scan, inside the hook

    def code_under_test():
        # the shape that hid these writes: notify()'s emergency log, the script-style tests
        with contextlib.suppress(Exception):
            bankroll.write_text("{}")

    code_under_test()
    with pytest.raises(PermissionError, match="tests may not write"):
        (repo / RISK).write_text("{}")
    with pytest.raises(PermissionError):
        bankroll.unlink()
    with pytest.raises(PermissionError):
        os.replace(staged, repo / STATE)  # the second half of every atomic write
    with pytest.raises(PermissionError):
        open(repo / "logs/scheduler.log", "a")  # noqa: SIM115 - a FileHandler built at import
    with pytest.raises(PermissionError):
        os.open(repo / "data/betting/.journal.lock", os.O_WRONLY | os.O_CREAT)
    with pytest.raises(PermissionError):
        deep.write_text("{}")
    with pytest.raises(PermissionError):
        pd.DataFrame({"a": [1]}).to_parquet(repo / "data/parsed/matches.parquet")

    assert bankroll.read_text() == was and (repo / STATE).read_text() == "{}"
    assert not (repo / RISK).exists() and not deep.exists() and staged.exists()
    assert not (repo / "logs/scheduler.log").exists() and not (repo / "data/parsed/matches.parquet").exists()

    lines = guard.check("tests/x.py::writer")
    assert _verbs(lines) == {
        BANKROLL: "blocked",
        RISK: "blocked",
        STATE: "blocked",
        "logs/scheduler.log": "blocked",
        "data/betting/.journal.lock": "blocked",
        "data/external/sofascore/matches/2026/15234.json": "blocked",
        "data/parsed/matches.parquet": "blocked",
    }
    assert "code_under_test (tests/test_real_tree_guard.py:" in lines[0]
    assert guard.check("tests/x.py::next_test") == []


def test_a_path_relative_to_the_working_directory_is_resolved_first(guard, repo, monkeypatch):
    """`pd.read_parquet("data/features/features.parquet")` is a real idiom in
    this repo's tests; the write-side equivalent must not slip past."""
    guard.armed = True
    monkeypatch.chdir(repo)
    with pytest.raises(PermissionError):
        open("data/betting/risk_state.json", "w")  # noqa: SIM115

    assert _verbs(guard.check()) == {RISK: "blocked"}


def test_a_data_folder_that_is_a_symlink_is_guarded_under_both_of_its_names(tmp_path):
    """data/ may live on another volume. A path built from DATA_DIR and the
    same path after .resolve() are one file, and both are refused."""
    volume = tmp_path / "volume" / "seriea-data"
    (volume / "betting").mkdir(parents=True)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "data").symlink_to(volume, target_is_directory=True)
    (root / BANKROLL).write_text("{}")

    g = C.RealTreeGuard(root)
    g.armed = True
    C._GUARDS.append(g)
    try:
        with pytest.raises(PermissionError):
            (root / RISK).write_text("{}")
        with pytest.raises(PermissionError):
            (root / BANKROLL).resolve().write_text("[]")
        with pytest.raises(PermissionError):
            (volume / "betting" / "history.json").write_text("[]")
    finally:
        C._GUARDS.remove(g)

    assert (root / BANKROLL).read_text() == "{}" and not (root / RISK).exists()
    assert _verbs(g.check("tests/x.py::writer")) == {
        RISK: "blocked",
        BANKROLL: "blocked",
        "data/betting/history.json": "blocked",
    }
    (volume / "betting" / "history.json").write_text("[]")  # the guard is gone: the scan sees through the link too
    assert _verbs(g.check("tests/x.py::native")) == {"data/betting/history.json": "created"}


def test_the_repo_reached_through_another_spelling_is_the_same_tree(guard, repo, tmp_path):
    """~/Projects/<repo> is a symlink to ~/dev/<repo> on the machine this runs
    on, and a module imported through it builds its paths on that spelling.
    ~/Dev and ~/dev are one folder on APFS. Neither is a way round the guard."""
    guard.armed = True
    alias = tmp_path / "Projects"
    alias.symlink_to(repo, target_is_directory=True)
    link = tmp_path / "shortcut.json"
    link.symlink_to(repo / STATE)

    with pytest.raises(PermissionError):
        (alias / RISK).write_text("{}")
    with pytest.raises(PermissionError):
        open(os.path.join(str(repo).upper(), BANKROLL), "w")  # noqa: SIM115
    with pytest.raises(PermissionError):
        link.write_text("[]")  # a link in tmp_path that points into the tree

    assert not (repo / RISK).exists() and (repo / STATE).read_text() == "{}"
    assert _verbs(guard.check("tests/x.py::writer")) == {RISK: "blocked", BANKROLL: "blocked", STATE: "blocked"}


def test_the_hook_survives_arguments_it_does_not_understand():
    """An audit hook that raises aborts the call it is watching: for anything
    that is not a path under a guarded tree it must stay silent."""
    C._audit("open", (7, "w", 0))  # a file descriptor: open(fd, "w") inside atomic_write_json
    C._audit("open", (None, "w", 0))
    C._audit("open", (object(), None, None))
    C._audit("os.rename", ("only-one-argument",))
    C._audit("os.remove", (b"\xff\xfe-not-utf8", -1))
    C._audit("os.remove", ("relative-to-a-dir-fd.json", 5))
    C._audit("socket.connect", ("anything", "at all"))


# ---------------------------------------------------------------------------
# The scan as the backstop: writers the hook cannot see
# ---------------------------------------------------------------------------


def test_the_scan_catches_a_writer_in_another_process(guard, repo):
    guard.armed = True  # armed, and powerless against another process
    assert guard.check("tests/x.py::clean") == []

    _in_another_process(
        "import pathlib, sys; root = pathlib.Path(sys.argv[1]);"
        "(root / sys.argv[2]).write_text('{}');"
        "(root / sys.argv[3]).write_text('{\"balance\": 0}');"
        "(root / sys.argv[4]).unlink()",
        repo,
        RISK,
        BANKROLL,
        STATE,
    )

    lines = guard.check("tests/x.py::guilty")
    assert _verbs(lines) == {RISK: "created", BANKROLL: "modified", STATE: "deleted"}
    assert all("on disk only" in line for line in lines)
    assert guard.check("tests/x.py::next_test") == [], "the scan moves on: the next test is not blamed"


def test_on_a_big_tree_one_scan_covers_several_tests_and_names_every_one(repo):
    """The budget is per test, the scan costs what the tree costs. With every
    scan 'taking' 3 budgets, three tests share one scan and the report says so."""
    ticks = iter(range(0, 3000, 3))
    stamps: list[int] = []

    def clock():
        stamps.append(next(ticks))
        return stamps[-1]

    g = C.RealTreeGuard(repo, scan_budget_s=1.0, clock=clock)  # not in _GUARDS: every write is 'invisible'
    assert g.check("t1") == [] and len(stamps) == 2  # scanned: nothing owed yet
    (repo / RISK).write_text("{}")  # during t2
    assert g.check("t2") == [] and g.check("t3") == [] and len(stamps) == 2  # still paying for t1's scan

    lines = g.check("t4")
    assert len(stamps) == 4
    assert _verbs(lines) == {RISK: "created"}
    assert lines[-1].startswith("the scan covers 3 tests") and lines[-1].endswith("t2, t3, t4")

    (repo / RISK).unlink()  # during t5, the session's last test
    assert g.check("t5") == []  # owed again
    assert _verbs(g.check("t6", last=True)) == {RISK: "deleted"}  # the last test always closes the window


def test_a_tree_launchd_jobs_run_out_of_is_recognised_from_their_plists(tmp_path):
    """On that tree the scan stands down: the live loop's heartbeat rewrites a
    state file every 15 s, and a stat cannot tell who wrote."""
    agents = tmp_path / "LaunchAgents"
    agents.mkdir()
    main = tmp_path / "dev" / "seriea-pipeline"
    worktree = main / ".claude" / "worktrees" / "a"
    worktree.mkdir(parents=True)
    assert C.launchd_jobs_share(main, agents) is False  # nothing installed
    (agents / "com.seriea-pipeline.live-loop.plist").write_text(
        f"<array><string>python3</string><string>{main}/scripts/data/live_monitor.py</string></array>"
    )
    (agents / "com.example.other.plist").write_text(f"<string>{worktree}/x.py</string>")
    assert C.launchd_jobs_share(main, agents) is True  # the heartbeat lands here every 15 s
    assert C.launchd_jobs_share(worktree, agents) is False  # no job runs out of a worktree
    assert C.launchd_jobs_share(main, tmp_path / "no-such-dir") is False


@pytest.mark.parametrize(
    "plist",
    [
        # the committed templates name ~/Projects/<repo>, a symlink to ~/dev/<repo> on this machine
        "<key>WorkingDirectory</key><string>{alias}</string>",
        "<key>PYTHONPATH</key><string>/usr/local/lib:{alias}</string>",
        '["python3", "{alias}/scripts/pipeline/scheduler.py"]',  # a plist stripped to its JSON array
        "<string>{shouted}/web/app.py</string>",  # ~/Dev and ~/dev are one folder on APFS
    ],
)
def test_a_job_installed_under_another_spelling_of_the_repo_still_counts(tmp_path, plist):
    main = tmp_path / "dev" / "seriea-pipeline"
    main.mkdir(parents=True)
    (tmp_path / "Projects").mkdir()
    alias = tmp_path / "Projects" / "seriea-pipeline"
    alias.symlink_to(main, target_is_directory=True)
    agents = tmp_path / "LaunchAgents"
    agents.mkdir()
    (agents / "com.seriea-pipeline.job.plist").write_text(plist.format(alias=alias, shouted=str(main).upper()))

    assert C.launchd_jobs_share(main, agents) is True
    assert C.launchd_jobs_share(tmp_path / "dev" / "seriea-pipeline-old", agents) is False


def test_with_the_scan_off_the_hook_still_reports_and_nothing_is_stat_ed(repo, monkeypatch):

    g = C.RealTreeGuard(repo, scan=False)
    C._GUARDS.append(g)
    try:
        # a context, not the fixture: the real guard scans at this test's own teardown
        with monkeypatch.context() as patch:
            patch.setattr(C, "state_snapshot", lambda root: pytest.fail("scan is off: nothing may be stat-ed"))
            (repo / RISK).write_text("{}")
            assert _verbs(g.check("tests/x.py::writer")) == {RISK: "created"}
    finally:
        C._GUARDS.remove(g)


# ---------------------------------------------------------------------------
# The fixture every test runs inside
# ---------------------------------------------------------------------------


def test_the_fixture_fails_the_test_that_wrote_and_names_the_file(guard, repo, request):
    run = C.real_tree_tripwire(guard, request)
    next(run)  # setup: clean
    (repo / RISK).write_text("{}")  # the test body

    with pytest.raises(pytest.fail.Exception) as failure:
        next(run)  # teardown
    assert "This test reached for the real tree" in str(failure.value)
    assert f"created   {RISK}" in str(failure.value)


def test_the_fixture_fails_the_test_whose_write_was_refused(guard, repo, request):
    guard.armed = True
    run = C.real_tree_tripwire(guard, request)
    next(run)
    with pytest.raises(PermissionError):
        (repo / BANKROLL).write_text("{}")

    with pytest.raises(pytest.fail.Exception) as failure:
        next(run)
    assert f"blocked   {BANKROLL}" in str(failure.value)


def test_the_fixture_is_quiet_for_a_test_that_wrote_to_tmp_path(guard, request, tmp_path):
    guard.armed = True
    run = C.real_tree_tripwire(guard, request)
    next(run)
    (tmp_path / "bankroll.json").write_text("{}")
    atomic_write_json(tmp_path / "betting" / "risk_state.json", {"reduce_stakes": True})

    with pytest.raises(StopIteration):
        next(run)


def test_a_write_from_before_the_test_body_is_reported_at_setup(guard, repo, request):
    (repo / "logs/api_calls.log").write_text("")  # a log handler built when a module was imported

    with pytest.raises(pytest.fail.Exception) as failure:
        next(C.real_tree_tripwire(guard, request))
    assert "before this test's body ran" in str(failure.value)
    assert "created   logs/api_calls.log" in str(failure.value)


def test_what_no_test_is_left_to_answer_for_turns_the_run_red(guard, repo):
    reporter = SimpleNamespace(stats={})
    session = SimpleNamespace(
        exitstatus=pytest.ExitCode.OK,
        config=SimpleNamespace(pluginmanager=SimpleNamespace(get_plugin=lambda name: reporter)),
    )

    assert C.real_tree_session_end(guard, session) == []
    assert session.exitstatus == pytest.ExitCode.OK and reporter.stats == {}

    (repo / RISK).write_text("{}")  # a session-scoped fixture's teardown
    C.real_tree_session_end(guard, session)
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    # one error report: it is what puts "1 error" on the last line, under a run of green dots
    (report,) = reporter.stats["error"]
    assert report.failed and report.when == "teardown"
    assert f"created   {RISK}" in report.longrepr

    session.exitstatus = pytest.ExitCode.INTERRUPTED
    (repo / RISK).unlink()
    C.real_tree_session_end(guard, session)
    assert session.exitstatus == pytest.ExitCode.INTERRUPTED, "a worse status is never overwritten"


# ---------------------------------------------------------------------------
# The real one
# ---------------------------------------------------------------------------


def test_the_real_guard_is_aimed_at_this_repo_and_armed_for_every_test(request):
    assert C._TREE_GUARD.root == str(C.PROJECT_ROOT)
    assert C._TREE_GUARD in C._GUARDS
    assert C._TREE_GUARD.armed, "pytest_collection_finish arms it"
    assert "_real_tree_untouched" in request.fixturenames


@pytest.mark.parametrize(
    "rel", ["data/tripwire_probe.json", "data/betting/tripwire_probe.json", "logs/tripwire_probe.log"]
)
def test_the_real_guard_refuses_a_write_to_the_real_tree(rel):
    probe = C.PROJECT_ROOT / rel
    assert not probe.exists()
    try:
        with pytest.raises(PermissionError):
            probe.write_text("{}")
        assert not probe.exists()
    finally:
        # Collected here: left to the fixture, the refusal would fail this very test.
        lines = C._TREE_GUARD.check()
        if probe.exists():  # only if the guard is broken, and then nothing stops this either
            probe.unlink()
    assert _verbs(lines) == {rel: "blocked"}
