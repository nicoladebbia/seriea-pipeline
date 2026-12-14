"""Shared fixtures for the Serie A pipeline test suite."""

import errno
import os
import re
import sys
import time
from pathlib import Path
from types import FrameType

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# No test may reach a real notification channel. notify() already refuses
# under pytest (PYTEST_CURRENT_TEST); this env flag reaches children spawned by
# a test, which pytest's per-test variable also does but only while a test runs.
os.environ.setdefault("NOTIFY_DISABLED", "1")

# This is a test run, said in a way every child of it inherits, whatever the child was
# started with or without (config.settings.TEST_RUN_ENV: spelled out here, because no
# project module may be imported before the credentials below are blanked).
os.environ["SERIEA_TEST_RUN"] = "1"

# No test may see this machine's credentials. Every loader of `.env` lets a name that
# is already in the environment win (config.settings._load_dotenv_once, python-dotenv's
# load_dotenv), so a name set to "" here, before any project module is imported, is ""
# for the whole run and in every child a test starts. The one reader that opens the
# file at call time for an empty name (config.settings.env_value: notify, the bot, the
# live loop) never opens it in a test process or in a child of one (the line above).
# Found 2026-12-07, the day the keys came back: with ODDS_API_KEY in `.env`, two
# scheduler tests asked the Odds API for its event list (refused by the network guard
# below: a red suite), after passing for months on a machine with no key.
# A test that needs a key sets one (monkeypatch.setenv, or the module's constant).
_CREDENTIAL_NAME = re.compile(r"(_KEY|_TOKEN|_SECRET|_PASSWORD|_CHAT_ID)$")


def _credential_names() -> list[str]:
    """Names, never values: what `.env.example` documents and what this machine's `.env` sets."""
    names: set[str] = set()
    for filename in (".env.example", ".env"):
        try:
            text = (PROJECT_ROOT / filename).read_text()
        except OSError:
            continue
        for line in text.splitlines():
            name = line.partition("=")[0].strip().removeprefix("export ").strip()
            if "=" in line and not name.startswith("#") and _CREDENTIAL_NAME.search(name):
                names.add(name)
    return sorted(names)


CREDENTIAL_NAMES = _credential_names()
for _name in CREDENTIAL_NAMES:
    os.environ[_name] = ""


# ---------------------------------------------------------------------------
# Markers registration
# ---------------------------------------------------------------------------


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "integration: integration tests (may touch disk/data)")
    config.addinivalue_line("markers", "slow: tests that take >30 seconds")


# ---------------------------------------------------------------------------
# Tripwire: the repo's real data/ and logs/ are read-only for tests
# ---------------------------------------------------------------------------
# Measured 2026-12-04: one `pytest tests/` wrote 19 real files from 59 tests,
# among them the live bankroll.json, history.json, risk_state.json
# (reduce_stakes true -> false), both ledger locks and scheduler_state.json.
# Each of those tests believed it had redirected everything. Per-test
# discipline does not hold, so the guard is in the process, like notify's:
#
#   1. An audit hook sees every Python-level write of THIS process (open for
#      writing, rename/replace, remove, truncate, utime, link, rmtree). Once
#      collection is over, one aimed at the real data/ or logs/ raises
#      PermissionError before it happens, and the test that tried fails by
#      name even when the code under test swallowed the error, with the call
#      chain that asked for it (an atomic write shows up as a temp file name).
#      Exact, free, and it covers ALL of data/ and logs/.
#   2. A stat-only scan of the state files catches what no hook can see: a
#      subprocess, or a native writer (catboost / lightgbm save_model, duckdb,
#      pyarrow called directly). It cannot tell a test's write from another
#      process's, so it runs only on a tree no launchd job is installed for,
#      and it paces itself to SCAN_BUDGET_S per test however big the tree gets.
#
# Directories are not tracked, only files.

# What the stat scan covers: (directory under the repo root, depth). None
# walks the whole subtree, 0 takes the directory's own files, 1 adds one level
# of sub-directories. Not all of data/: the per-match raw dumps under
# data/external/<source>/<dir>/ are tens of thousands of files and hold no
# state. This only bounds the scan; the audit hook has no such limit.
STATE_SCOPE: tuple[tuple[str, int | None], ...] = (
    ("data", 0),  # pipeline_state.json and its siblings
    ("data/betting", None),
    ("data/monitoring", None),
    ("data/upcoming", None),
    ("data/predictions", None),
    ("data/fantacalcio", None),
    ("data/models", None),
    ("data/features", 0),
    ("data/parsed", 0),
    ("data/external", 1),
    ("data/pipeline", 0),  # t30_ticket_state.json
    ("data/feedback", 0),  # analysis.json, the grader's report
    ("data/calibration", 0),
    ("logs", None),
)
SCAN_BUDGET_S = 0.0025  # average stat-scan time per test: ~5 s on 2,000 tests


def _canonical(path) -> str:
    """One spelling per file: symlinks resolved, case folded. ~/Projects/<repo>
    is a symlink to ~/dev/<repo> on the machine this runs on, the launchd
    templates name the former, and APFS does not tell Dev from dev."""
    return os.path.realpath(path).casefold()


# an absolute path inside a plist: XML, or one stripped to a JSON array
_ABSOLUTE_PATH = re.compile(rb"/[^\s<>\"',:\[\]\x00-\x1f\x7f-\xff]+")


def state_snapshot(root) -> dict[str, tuple[int, int]]:
    """{path: (mtime_ns, size)} of every state file under `root`. Stat only."""
    snap: dict[str, tuple[int, int]] = {}
    stack = [(os.path.join(root, rel), depth) for rel, depth in STATE_SCOPE]
    while stack:
        base, depth = stack.pop()
        try:
            entries = os.scandir(base)
        except OSError:  # not there on a fresh checkout
            continue
        with entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if depth is None:
                            stack.append((entry.path, None))
                        elif depth > 0:
                            stack.append((entry.path, depth - 1))
                    else:
                        st = entry.stat(follow_symlinks=False)
                        snap[entry.path] = (st.st_mtime_ns, st.st_size)
                except OSError:  # gone between the listing and the stat
                    continue
    return snap


def state_diff(before: dict, after: dict) -> dict[str, str]:
    """{path: "created" | "modified" | "deleted"} between two snapshots."""
    if before == after:
        return {}
    changes = {path: "deleted" for path in before.keys() - after.keys()}
    for path, signature in after.items():
        old = before.get(path)
        if old is None:
            changes[path] = "created"
        elif old != signature:
            changes[path] = "modified"
    return changes


def launchd_jobs_share(root, agents_dir=None) -> bool:
    """True when a launchd job installed on this machine runs out of `root`.

    Those jobs write the same state files all day (the live loop's heartbeat
    every 15 s), so on that tree a file that changed during a test proves
    nothing about the test. A worktree or a fresh clone is never named in a
    plist, so the scan stays on there. Every absolute path in a plist is
    resolved before it is compared: a job installed through a symlinked or
    differently-cased spelling of the repo runs out of the same folder.

    Not detected: a process started by hand (web/app.py, cli.py). Its writes
    fail whichever test closes the scan, marked "on disk only"."""
    agents = Path(agents_dir) if agents_dir else Path.home() / "Library" / "LaunchAgents"
    home = _canonical(root)
    for plist in agents.glob("com.seriea-pipeline.*.plist"):
        try:
            raw = plist.read_bytes()
        except OSError:
            continue
        for found in set(_ABSOLUTE_PATH.findall(raw)):
            path = _canonical(os.fsdecode(found))
            if path == home or path.startswith(home + os.sep):
                return True
    return False


class RealTreeGuard:
    """Who wrote under `root`/data or `root`/logs since the last check()."""

    def __init__(self, root, *, scan: bool = True, scan_budget_s: float = SCAN_BUDGET_S, clock=time.perf_counter):
        self.root = os.path.abspath(root)
        # data/ and logs/ as the code spells them (root/data): the cheap test...
        self._dirs = {os.path.join(self.root, name): name for name in ("data", "logs")}
        self._prefixes = tuple(d + os.sep for d in self._dirs)
        # ...and as the filesystem resolves them, for every other spelling.
        self._real_dirs = {_canonical(d): d for d in self._dirs}
        self.armed = False  # True: a write raises instead of happening
        self._blocked: dict[str, str] = {}  # refused while armed -> who asked
        self._seen: dict[str, tuple[bool, str]] = {}  # let through while not armed -> (existed before?, who asked)
        self.scan = scan
        self.scan_budget_s = scan_budget_s
        self._clock = clock
        self._snap = state_snapshot(self.root) if scan else {}
        self._debt = 0.0  # scan seconds not yet paid for by tests
        self._window: list[str] = []  # tests run since the last scan
        self._told: set[str] = set()  # paths the hook already reported: the scan must not repeat them

    def on_write(self, path: str) -> None:
        """Called by the audit hook BEFORE the write, with an absolute path."""
        if path not in self._dirs and not path.startswith(self._prefixes):
            # Not under data/ or logs/ as spelled. It can still be the same
            # file: the repo reached through a symlink (~/Projects/<repo>),
            # data/ itself living on another volume, a link into the tree, or
            # another letter case. Resolve it before letting it through.
            respelled = self._respelled(path)
            if respelled is None:
                return
            path = respelled
        if self.armed:
            self._blocked.setdefault(path, _repo_callers())
            raise PermissionError(
                errno.EACCES, "tests may not write the repo's real data/ or logs/ (tests/conftest.py)", path
            )
        if path not in self._seen:
            self._seen[path] = (os.path.lexists(path), _repo_callers())

    def _respelled(self, path: str) -> str | None:
        """`path` as root/data/... when it resolves into the tree, else None."""
        try:
            resolved = os.path.realpath(path)
        except (OSError, ValueError):  # not a path the OS will open either
            return None
        folded = resolved.casefold()
        for base, spelled in self._real_dirs.items():
            if folded == base or folded.startswith(base + os.sep):
                kept_case = resolved if len(resolved) == len(folded) else folded
                return spelled + kept_case[len(base) :]
        return None

    def _rel(self, path: str) -> str:
        for base, name in self._dirs.items():
            if path == base or path.startswith(base + os.sep):
                return name + path[len(base) :]
        return os.path.relpath(path, self.root)

    def check(self, nodeid: str | None = None, *, last: bool = False) -> list[str]:
        """Report lines for everything that touched the real tree since the
        previous check; empty when clean. `nodeid` is the test that just ran
        (None before a test); `last` forces the scan that closes the session."""
        blocked, self._blocked = self._blocked, {}
        seen, self._seen = self._seen, {}
        lines = [f"blocked   {self._rel(path)}  <- {who}" for path, who in blocked.items()]
        for path, (existed, who) in seen.items():
            exists = os.path.lexists(path)
            if existed or exists:  # neither: a temp file that came and went
                verb = "modified" if existed and exists else "created" if exists else "deleted"
                lines.append(f"{verb:<9} {self._rel(path)}  <- {who}")
        if self.scan:
            self._told.update(blocked, seen)
            if nodeid is not None:
                lines += self._scan_lines(nodeid, last)
        return lines

    def _scan_lines(self, nodeid: str, last: bool) -> list[str]:
        self._window.append(nodeid)
        self._debt = max(0.0, self._debt - self.scan_budget_s)
        if self._debt > 0 and not last:
            return []  # this scan costs more than one test's budget: it covers several
        started = self._clock()
        now = state_snapshot(self.root)
        self._debt += self._clock() - started
        changes = {p: verb for p, verb in state_diff(self._snap, now).items() if p not in self._told}
        window, self._window, self._told, self._snap = self._window, [], set(), now
        if not changes:
            return []
        lines = [
            f"{verb:<9} {self._rel(path)}  [on disk only: a subprocess, a native writer, or another process]"
            for path, verb in sorted(changes.items())
        ]
        if len(window) > 1:
            lines.append(
                f"the scan covers {len(window)} tests on a tree this size; it was one of: " + ", ".join(window)
            )
        return lines


def _repo_callers(limit: int = 4) -> str:
    """The repo code that asked for a write, innermost first: 'func (file:line) <- ...'."""
    chain: list[str] = []
    frame: FrameType | None = sys._getframe(1)  # this file's own frames are filtered out below
    while frame is not None and len(chain) < limit:
        filename = frame.f_code.co_filename
        if filename.startswith(_CODE_PREFIX) and filename != __file__ and "site-packages" not in filename:
            chain.append(f"{frame.f_code.co_name} ({filename[len(_CODE_PREFIX) :]}:{frame.f_lineno})")
        frame = frame.f_back
    return " <- ".join(chain) or "code outside the repo"


_CODE_PREFIX = str(PROJECT_ROOT) + os.sep
_GUARDS: list[RealTreeGuard] = []
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
# audit event -> (indexes of the paths it writes, replaces or removes; indexes of its dir_fd arguments)
_FS_WRITES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "os.rename": ((0, 1), (2, 3)),  # os.replace and Path.rename too: the source leaves, the target is replaced
    "os.remove": ((0,), (1,)),  # os.unlink, Path.unlink
    "os.truncate": ((0,), ()),
    "os.utime": ((0,), (3,)),
    "os.link": ((1,), (3,)),
    "os.symlink": ((1,), (2,)),
    "shutil.rmtree": ((0,), (1,)),
}


def _audit(event: str, args: tuple) -> None:
    """sys.addaudithook callback: hand every file write of this process to the
    guards. Runs for EVERY audit event, so the first line is the way out.

    One blind spot: the "open" event does not carry dir_fd, so
    os.open(relative, ..., dir_fd=fd) is read against the working directory.
    Nothing in this repo opens files that way."""
    if event != "open" and event not in _FS_WRITES:
        return
    try:
        if event == "open":  # (path, mode, flags); mode is None for os.open
            mode, flags = args[1], args[2]
            if isinstance(mode, str):
                if mode == "r" or not set(mode) & {"w", "a", "x", "+"}:
                    return
            elif not (isinstance(flags, int) and flags & _WRITE_FLAGS):
                return
            raw = (args[0],)
        else:
            path_idx, fd_idx = _FS_WRITES[event]
            if any(args[i] not in (-1, None) for i in fd_idx if i < len(args)):
                return  # relative to an open directory, not to the cwd: not resolvable here
            raw = tuple(args[i] for i in path_idx)
        paths = [os.path.abspath(os.fsdecode(p)) for p in raw if not isinstance(p, int)]
    except (TypeError, ValueError, OSError, IndexError):
        return  # an audit hook that raises aborts the call it is watching
    for guard in _GUARDS:
        for path in paths:
            guard.on_write(path)


# REAL_TREE_SCAN=0 stands the stat scan down by hand, for a run made while a
# backfill or a hand-started job is writing the tree (the scan cannot tell their
# writes from a test's and fails whichever test closes the window). The audit
# hook, which sees only this process, stays on either way.
_TREE_GUARD = RealTreeGuard(
    PROJECT_ROOT,
    scan=os.environ.get("REAL_TREE_SCAN", "1") != "0" and not launchd_jobs_share(PROJECT_ROOT),
)
_GUARDS.append(_TREE_GUARD)
sys.addaudithook(_audit)

_REAL_TREE_RULE = (
    "Tests may not write the repo's real data/ or logs/ (a 'blocked' write was refused, the others happened). "
    "Send it to tmp_path: monkeypatch the path constant the module resolves, or pass its path argument."
)


def pytest_collection_finish(session):
    """Imports are over: from here on a write to the real tree is refused."""
    _TREE_GUARD.armed = True


def real_tree_tripwire(guard: RealTreeGuard, request):
    """What the autouse fixture below runs, around one test."""
    early = guard.check()
    if early:
        pytest.fail(
            "\n  ".join(
                [
                    "Something reached for the real tree before this test's body ran: an import at collection time, a "
                    "module/session-scoped fixture, or the previous test's teardown. " + _REAL_TREE_RULE,
                    *early,
                ]
            ),
            pytrace=False,
        )
    yield
    late = guard.check(request.node.nodeid, last=request.node is request.session.items[-1])
    if late:
        pytest.fail("\n  ".join(["This test reached for the real tree. " + _REAL_TREE_RULE, *late]), pytrace=False)


def real_tree_session_end(guard: RealTreeGuard, session) -> list[str]:
    """After the last teardown: the scan window still open (the last test may
    have been skipped) and whatever session-scoped teardown wrote. No test is
    left to fail, so the run goes red: exit status 1, and one error report of
    its own so the ERRORS section and the count on the last line both show it
    (a section printed here would sit above a green "N passed")."""
    lines = guard.check("<after the last test>", last=True)
    if lines:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.stats.setdefault("error", []).append(
                pytest.TestReport(
                    nodeid="tests/conftest.py::real data/ or logs/ touched outside any test",
                    location=("tests/conftest.py", None, "the test session"),
                    keywords={},
                    outcome="failed",
                    when="teardown",
                    longrepr="\n  ".join(
                        ["After the last test, or in a scan no test closed. " + _REAL_TREE_RULE, *lines]
                    ),
                )
            )
        if session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
    return lines


def pytest_sessionfinish(session, exitstatus):
    real_tree_session_end(_TREE_GUARD, session)


# ---------------------------------------------------------------------------
# Sample data fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def features_df():
    """Load a session-scoped sample of features.parquet (first 300 rows).

    Skips the entire test if the file does not exist on disk.
    """
    from config.settings import DATA_DIR

    path = DATA_DIR / "features" / "features.parquet"
    if not path.exists():
        pytest.skip("features.parquet not found -- data not built yet")

    df = pd.read_parquet(path)
    df = df.sort_values("match_date").reset_index(drop=True)
    # Return first 300 rows for speed; enough for meaningful tests
    return df.head(300).copy()


@pytest.fixture(scope="session")
def full_features_df():
    """Load the full features.parquet (session-scoped, read once).

    Skips if file does not exist.
    """
    from config.settings import DATA_DIR

    path = DATA_DIR / "features" / "features.parquet"
    if not path.exists():
        pytest.skip("features.parquet not found -- data not built yet")

    df = pd.read_parquet(path)
    return df.sort_values("match_date").reset_index(drop=True)


@pytest.fixture
def sample_matches_df():
    """Create a minimal synthetic matches DataFrame for unit-level tests."""
    np.random.seed(42)
    n = 50
    teams = ["Inter", "Milan", "Juventus", "Roma", "Napoli", "Lazio", "Atalanta", "Fiorentina", "Torino", "Bologna"]
    home_teams = np.random.choice(teams, size=n)
    away_teams = np.random.choice(teams, size=n)
    # Ensure no team plays itself
    for i in range(n):
        while away_teams[i] == home_teams[i]:
            away_teams[i] = np.random.choice(teams)

    df = pd.DataFrame(
        {
            "match_id": [f"match_{i}" for i in range(n)],
            "season": ["2024-2025"] * n,
            "match_date": pd.date_range("2024-08-18", periods=n, freq="7D"),
            "home_team": home_teams,
            "away_team": away_teams,
            "home_score": np.random.randint(0, 4, size=n),
            "away_score": np.random.randint(0, 4, size=n),
        }
    )
    results = []
    for _, row in df.iterrows():
        if row["home_score"] > row["away_score"]:
            results.append("H")
        elif row["home_score"] == row["away_score"]:
            results.append("D")
        else:
            results.append("A")
    df["result"] = results
    return df


@pytest.fixture
def sample_prediction():
    """A single prediction dict matching the pipeline's output format."""
    return {
        "match": "Inter vs Milan",
        "home_team": "Inter",
        "away_team": "Milan",
        "date": "2026-02-09",
        "predicted_outcome": "Home Win",
        "probabilities": {
            "home": 0.48,
            "draw": 0.27,
            "away": 0.25,
        },
        "confidence": "HIGH",
        "factors": {
            "home_factors": ["home_favorite", "big_stadium"],
            "away_factors": [],
            "neutral_factors": ["derby"],
        },
    }


@pytest.fixture
def sample_odds():
    """Sample odds dict for a single match (multi-bookmaker)."""
    return {
        "Inter vs Milan": {
            "bookmakers": [
                {
                    "bookmaker": "Pinnacle",
                    "home": 2.10,
                    "draw": 3.30,
                    "away": 3.80,
                },
                {
                    "bookmaker": "Bet365",
                    "home": 2.15,
                    "draw": 3.40,
                    "away": 3.90,
                },
                {
                    "bookmaker": "Unibet",
                    "home": 2.12,
                    "draw": 3.35,
                    "away": 3.85,
                },
            ],
        },
    }


@pytest.fixture(autouse=True)
def _real_tree_untouched(request):
    """Fails the test that writes the repo's real data/ or logs/, naming the files."""
    yield from real_tree_tripwire(_TREE_GUARD, request)


@pytest.fixture
def ledger_in_tmp(tmp_path, monkeypatch):
    """The whole ledger in tmp_path: its journal and the caches rebuilt from it.

    ledger.rebuild_caches() runs at the end of EVERY settlement path and reads
    the ledger module's own JOURNAL_PATH, so redirecting bet_journal alone left
    it rebuilding the real bankroll.json / history.json. Same file name as the
    journal redirects use, so both modules agree on one journal, as in production.
    """
    from scripts.betting import ledger as _ledger

    for name, fname in (
        ("JOURNAL_PATH", "bet_journal.json"),
        ("BANKROLL_PATH", "bankroll.json"),
        ("HISTORY_PATH", "history.json"),
    ):
        monkeypatch.setattr(_ledger, name, tmp_path / fname)

    # the risk gates read the same journal, through the PRODUCTION reader (the
    # autouse fixture below hands them an empty record so no test reads the
    # live one; a copy of the reader's body stood here, so no test ran the
    # reader itself and putting its old ``except Exception: return []`` back
    # kept every test green)
    from scripts.betting import risk_controls as _rc

    monkeypatch.setattr(_rc, "_load_settled_bets", _production_settled_reader())

    def _forget_cached_metrics() -> None:
        # web.app keeps ledger.get_metrics() for 15 s: a page asked under this
        # fixture left the tmp ledger's numbers for the next test file to read
        # (/api/betting said 1000.0 beside the live journal's balance).
        web = sys.modules.get("web.app")
        if web is not None:
            web._LEDGER_METRICS_CACHE.clear()

    _forget_cached_metrics()
    yield tmp_path
    _forget_cached_metrics()


@pytest.fixture
def engine_artifacts_in_tmp(tmp_path, monkeypatch):
    """A test that builds the prediction engine (or runs it over the fixtures)
    asks for this. The engine writes as it loads: the player-xG profiles are
    rebuilt and SAVED on every init, and a run with fixtures on disk goes on
    to write current_form.json, weather.json and predictions.json. Every JSON
    the modules below write under data/ lands at the same relative path under
    tmp_path instead. Only the writes move: the engine still reads whatever
    real data is on disk. (A writer this list misses is refused by the
    tripwire and named in the failure; add its module here.)"""
    import importlib

    from config import settings as _settings

    out = tmp_path / "engine_data"
    real = Path(_settings.DATA_DIR)

    def _write_under_tmp(path, *args, **kwargs):
        path = Path(path)
        if path.is_relative_to(real):
            path = out / path.relative_to(real)
        return _settings.atomic_write_json(path, *args, **kwargs)

    for name in (
        "features.player_xg_model",
        "scripts.prediction.ensemble_prediction_engine",
        "scripts.prediction.current_form_calculator",
        "scripts.prediction.weather_integration",
        # the engine hands every file it writes to the prediction archive
        "scripts.analysis.feedback_analyzer",
    ):
        monkeypatch.setattr(importlib.import_module(name), "atomic_write_json", _write_under_tmp)
    return out


@pytest.fixture(autouse=True)
def _risk_state_isolated(tmp_path, monkeypatch):
    """risk_state.json is rewritten by every check_risk_gates() call, and a
    plain read reaches one (ledger.get_metrics -> alerts -> the gates). The
    live file flipped from reduce_stakes=true to false after a suite run."""
    from scripts.betting import risk_controls as _rc

    monkeypatch.setattr(_rc, "RISK_STATE_PATH", tmp_path / "risk_state.json")


_PRODUCTION_READERS: dict = {}


def _production_settled_reader():
    """risk_controls._load_settled_bets as the module defines it, kept from
    before the first test patched it."""
    from scripts.betting import risk_controls as _rc

    return _PRODUCTION_READERS.setdefault("settled", _rc._load_settled_bets)


@pytest.fixture(autouse=True)
def _risk_gates_read_no_live_record(monkeypatch):
    """The betting engine sizes every bet through the risk gates, and the
    gates read the real journal's settled record: without this a test of a
    stake halves on the day the live bankroll is 15% off its peak. A test of
    the gates hands them its own record (``_load_settled_bets``); a test with
    ``ledger_in_tmp`` reads the journal it wrote there, as in production."""
    from scripts.betting import risk_controls as _rc

    _production_settled_reader()
    monkeypatch.setattr(_rc, "_load_settled_bets", lambda: [])


@pytest.fixture(autouse=True)
def _risk_limits_are_not_the_live_files(tmp_path, monkeypatch):
    """The risk limits are a person's to change (config/bankroll.yaml: raising
    one is how a pause is lifted) and the gates read the file at every call.
    A test of a stake reads the hardcoded copy of them instead: no file at the
    path the loader looks at. A test of the file hands the loader its own."""
    from scripts.betting import bankroll_loader as _bl

    monkeypatch.setattr(_bl, "_CONFIG_PATH", tmp_path / "no_bankroll.yaml")


@pytest.fixture(autouse=True)
def _promotion_state_isolated(tmp_path, monkeypatch):
    """market_promotion.json is rewritten after every settle; a test that
    settles picks must never write the real one (2026-07-13 ledger drift was
    exactly this class of leak, on bankroll.json)."""
    from scripts.betting import market_promotion as _mp

    monkeypatch.setattr(_mp, "STATE_PATH", tmp_path / "market_promotion.json")


@pytest.fixture(autouse=True)
def _priced_rows_isolated(tmp_path, monkeypatch):
    """Every T-30 slate build (``picks.build_picks(journal=True)``) records its
    priced rows and every settling run grades them: a test that drives either
    must never write the live table or its report, nor grade against it."""
    from scripts.betting import priced_rows as _pr

    monkeypatch.setattr(_pr, "PRICED_ROWS_PATH", tmp_path / "priced_rows.parquet")
    monkeypatch.setattr(_pr, "REPORT_PATH", tmp_path / "priced_rows_report.json")
    _pr._CACHE.clear()


@pytest.fixture(autouse=True)
def _served_replay_isolated(tmp_path, monkeypatch):
    """The trainers leave out the columns data/monitoring/served_replay.json
    names (ml.feature_selection.unserved_columns), and the health check writes
    that file: a test that selects columns must not depend on what the live
    replay last found, and a test of the check must not write the live file."""
    from ml import feature_selection as _fs

    monkeypatch.setattr(_fs, "SERVED_REPLAY_PATH", tmp_path / "monitoring" / "served_replay.json")


@pytest.fixture(autouse=True)
def _sofascore_cooldown_isolated(tmp_path, monkeypatch):
    """The shared Sofascore cooldown is a file under data/monitoring; a test
    that exercises a 403 must park a temp dir, never the live ingest."""
    from scraper import sofascore_client as _sc

    monkeypatch.setattr(_sc, "COOLDOWN_DIR", tmp_path / "sofascore_cooldown")
    monkeypatch.setattr(_sc, "_LAST_STATUS", None)
    monkeypatch.setattr(_sc, "_sessions", {})
    yield


_LOCAL_HOSTS = ("127.", "localhost", "::1", "0.0.0.0")  # noqa: S104 (hosts a test may reach, not an address to bind)


def _is_local_host(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    return host is None or (isinstance(host, str) and (host == "" or host.startswith(_LOCAL_HOSTS)))


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """No test opens the network: the attempt is refused where it is made and
    the test fails afterwards, naming the host.

    Both halves are needed. The refusal keeps a suite run from depending on a
    site being up; the failure is there because the code under test nearly
    always catches a failed fetch and carries on, so a refusal alone is
    invisible. Found 2026-12-05: two smoke tests asked Open-Meteo for a
    forecast per fixture on every run, and passed either way.

    Covers Python sockets (requests, urllib, http.client) and curl_cffi, which
    has its own transport. A child process a test starts is not covered."""
    import socket

    attempts: list[str] = []
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def _connect(sock, address):
        host = address[0] if isinstance(address, tuple) else address
        if sock.family == socket.AF_UNIX or _is_local_host(host):
            return real_connect(sock, address)
        attempts.append(f"connect {address}")
        raise OSError(errno.ENETUNREACH, f"tests may not open the network (connect to {address})")

    def _getaddrinfo(host, *args, **kwargs):
        if _is_local_host(host):
            return real_getaddrinfo(host, *args, **kwargs)
        attempts.append(f"resolve {host!r}")
        raise socket.gaierror(socket.EAI_NONAME, f"tests may not open the network (resolve {host!r})")

    monkeypatch.setattr(socket.socket, "connect", _connect)
    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)

    try:
        from curl_cffi import requests as _cffi
    except ImportError:  # the optional transport is not installed
        _cffi = None
    if _cffi is not None:

        def _cffi_request(_session, method, url, *args, **kwargs):
            attempts.append(f"curl_cffi {method} {url}")
            raise OSError(errno.ENETUNREACH, f"tests may not open the network ({method} {url})")

        monkeypatch.setattr(_cffi.Session, "request", _cffi_request)

    yield attempts
    if attempts:
        seen = sorted(set(attempts))
        pytest.fail(
            f"the test reached for the network {len(attempts)} time(s): " + "; ".join(seen[:5]) + " (stub the fetch)",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _no_real_notifications(monkeypatch):
    """Tripwire behind notify's own pytest guard: if that guard is ever removed,
    the test that reaches a transport fails loudly instead of posting to
    Telegram (2026-09-06: 101 real "Matchweek 3" cards from one afternoon of
    test runs)."""
    from scripts.pipeline import notify as _n

    class _Transports(tuple):
        """(telegram, macos), as a test of the transports unpacks it; ``call``
        is the Bot API request behind a picture and an edit of a card."""

        call = None

    originals = _Transports((_n._notify_telegram, _n._notify_macos))
    originals.call = _n._telegram_call

    def _trip(*a, **k):
        raise AssertionError("test reached a real notification transport")

    monkeypatch.setattr(_n, "_notify_telegram", _trip)
    monkeypatch.setattr(_n, "_notify_macos", _trip)
    monkeypatch.setattr(_n, "_telegram_call", _trip)
    yield originals  # a test of the transports themselves requests this fixture


@pytest.fixture(autouse=True)
def _live_cards_isolated(tmp_path, monkeypatch):
    """The live cards keep what they sent under data/pipeline, crests under
    data/external/espn and the league's player pictures under data/external/lega,
    and fetch the last two from the network. A test that drives the live
    monitor writes all of it in tmp, asks no site, and gets its cards as text:
    drawing a picture (0.6 s) is for the tests of the pictures, which take the
    real functions from what this fixture yields."""
    import types as _types

    from scraper import lega_seriea as _lega
    from scripts.data import live_cards as _cards

    monkeypatch.setattr(_cards, "SENT_STATE_FILE", tmp_path / "live_cards" / "live_cards_sent.json")
    monkeypatch.setattr(_cards, "CREST_DIR", tmp_path / "live_cards" / "crests")
    monkeypatch.setattr(_cards, "_crest_failed", {})  # what one test could not fetch is not the next one's
    monkeypatch.setattr(_lega, "SOURCE_FILE", tmp_path / "lega" / "source.json")
    monkeypatch.setattr(_lega, "LINEUP_DIR", tmp_path / "lega" / "lineups")
    monkeypatch.setattr(_lega, "IMAGE_DIR", tmp_path / "lega" / "player_images")
    monkeypatch.setattr(_lega, "IMAGE_INDEX", tmp_path / "lega" / "player_images.json")
    monkeypatch.setenv(_lega.SWITCH_ENV, "off")
    real = _types.SimpleNamespace(render=_cards._render, fetch_crest=_cards.fetch_crest, club_art=_cards._club_art)
    monkeypatch.setattr(_cards, "_render", lambda card: None)
    monkeypatch.setattr(_cards, "fetch_crest", lambda url, budget_s=0.0: None)
    # the dashboard's reader of the club calendars reads the repo's data folder
    monkeypatch.setattr(
        _cards,
        "_club_art",
        lambda name, team: {"id": str(team.get("id") or ""), "crest": str(team.get("logo") or ""),
                            "color": str(team.get("color") or "")},
    )
    yield real


@pytest.fixture(autouse=True)
def _service_code_state_isolated(tmp_path, monkeypatch):
    """What a long-running process says about its code is a file under
    data/monitoring; a test that drives a service's loop writes it in tmp.

    The door a dashboard shuts before it ends is a module flag: a test that
    drives the ending with a stub in place of the exit would leave it shut and
    every later request in the run answered 503. And "does the code on disk
    import" starts an interpreter that imports everything the test process has
    loaded: a test that means to ask it says so (``imports=``)."""
    from scripts.utils import service_code as _svc

    monkeypatch.setattr(_svc, "STATE_DIR", tmp_path / "service_code")
    monkeypatch.setattr(_svc, "_closing", False)
    monkeypatch.setattr(_svc, "_in_hand", 0)

    def _no_interpreter(*_a, **_k):
        raise AssertionError("a test started the import check of the whole process: pass imports= to ending()")

    import types as _types

    real = _types.SimpleNamespace(import_error=_svc.import_error, uncommitted=_svc.uncommitted)
    monkeypatch.setattr(_svc, "import_error", _no_interpreter)
    # nor is git asked about the repository the tests run in: its answer is
    # whatever somebody has not committed today
    monkeypatch.setattr(_svc, "uncommitted", lambda files, root=None: [])
    yield real  # a test of the two checks themselves asks for this fixture
