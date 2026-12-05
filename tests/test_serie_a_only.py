"""The system runs Serie A only. The Premier League stays in the tree and in
``LEAGUE_REGISTRY``, but while it is not in ``ACTIVE_LEAGUES`` nothing may
schedule, fetch, scrape, train, serve or health-check it.

Two halves:

1. A STATIC guard: no non-test module names a non-Serie A league as work to do
   in a function default, a CLI default, a loop over a literal list (also one
   hidden behind ``leagues or [...]``), a loop over a whole league-keyed dict, a
   returned league list or a module-level league list. Work follows
   ``ACTIVE_LEAGUES``, never a literal.
2. BEHAVIOUR: each site that used to carry such a literal is driven with the
   list as shipped (nothing happens for the Premier League) and, where it is
   cheap, with the Premier League switched back on (the same call does the
   work) — so the test proves the site follows the list rather than that the
   code is simply gone.

The read-fallback idiom (``x.parquet`` then ``x_premier_league.parquet`` when it
exists) and the registries (``LEAGUE_REGISTRY``, alias and badge dicts) are not
work and do not trip the guard: it looks for the bare league KEY as a value to
iterate, return or default to, not for a filename or a dict key.

The guard is syntactic and says so: it cannot see a league reached through an
imported registry (``for lg in LEAGUE_REGISTRY`` in another module), a call
argument, or a shell script. The behaviour half exists because of that.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import pytest

from config.leagues import ACTIVE_LEAGUES, LEAGUE_REGISTRY, active_league_files, is_league_active
from tests.league_fixtures import active_leagues

ROOT = Path(__file__).resolve().parent.parent
EPL = "premier_league"
BOTH = ("serie_a", EPL)


# ---------------------------------------------------------------------------
# The list as shipped
# ---------------------------------------------------------------------------


def test_serie_a_is_the_only_active_league_and_the_registry_is_intact():
    """Switching a league back on is this one list. Whoever does it edits this
    test on purpose — and then reads the rest of the file, which says what
    starts running again."""
    assert ACTIVE_LEAGUES == ["serie_a"]
    assert EPL in LEAGUE_REGISTRY, "the Premier League config stays; only the active list changed"
    assert is_league_active("serie_a") and not is_league_active(EPL)


def test_active_league_files_names_one_file_per_active_league():
    assert active_league_files("predictions") == ["predictions.json"]
    assert active_league_files("player_match_stats", ".parquet") == ["player_match_stats.parquet"]
    with active_leagues(*BOTH):
        assert active_league_files("odds_full") == ["odds_full.json", "odds_full_premier_league.json"]
        assert is_league_active(EPL), "read at call time, not copied at import"


# ---------------------------------------------------------------------------
# 1. Static guard
# ---------------------------------------------------------------------------

#: Every league the registry knows except the one that is always on.
OTHER_LEAGUES = frozenset(LEAGUE_REGISTRY) - {"serie_a"}
NOT_CODE = {"tests", "data", "logs", "docs", "catboost_info", "node_modules"}

#: (file, name) -> why a literal league list is allowed there. Each entry is a
#: REGISTRY that is only ever read through a filter on ACTIVE_LEAGUES, or a walk
#: over files already on disk. Adding an entry needs the same justification.
ALLOWED = {
    ("scripts/betting/betting_unified.py", "module-level league list PREDICTION_FILES"): (
        "file -> league registry; both readers iterate active_prediction_files()"
    ),
    ("scripts/data/sofascore_watcher.py", "module-level league list WATCHABLE_LEAGUES"): (
        "what the job CAN own; a tick iterates watched_leagues()"
    ),
    ("features/first_half_splits.py", "module-level league list SOFASCORE_MATCHES_DIRS"): (
        "walks match JSONs already on disk; fetches nothing"
    ),
    ("features/missing_players.py", "module-level league list SOFASCORE_MATCHES_DIRS"): (
        "walks match JSONs already on disk; fetches nothing"
    ),
    ("config/leagues.py", "loop over the whole league registry LEAGUE_REGISTRY in <module>"): (
        "builds the league name -> matchweeks lookup table"
    ),
    ("scraper/injuries.py", "loop over the whole league registry LEAGUE_TEAMS_TM in def scrape_team_injuries_tm"): (
        "finds which mapping holds the ONE team asked for; fetches that team only"
    ),
    ("scripts/diagnostics/deep_backtest_1x2.py", "loop over the whole league registry LEAGUES in def main"): (
        "manual diagnostic over feature parquets on disk; not scheduled, fetches nothing"
    ),
    ("scripts/diagnostics/deep_backtest_1x2_subset.py", "loop over the whole league registry LEAGUES in <module>"): (
        "manual diagnostic over feature parquets on disk; not scheduled, fetches nothing"
    ),
}

#: NOT blessed: sites that still name the Premier League as work, in modules this
#: change was not allowed to edit. Each value is the fix. The entry fails the
#: test the day the site is fixed ("no longer matches anything"), which is the
#: cue to delete it — until then the guard reports nothing ELSE in those files.
KNOWN_GAPS: dict[tuple[str, str], str] = {}


def _names_a_league(node: ast.AST) -> bool:
    """The bare league key, a list/tuple/set holding it (nested too), or a
    comma-separated CLI string naming it ("serie_a,premier_league")."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(OTHER_LEAGUES & {part.strip() for part in node.value.split(",")})
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return any(_names_a_league(e) for e in node.elts)
    return False


def _holds_a_league_list(expr: ast.AST) -> bool:
    """A league list anywhere inside an expression, so that
    ``for lg in (leagues or ["serie_a", "premier_league"])`` is seen too."""
    return any(isinstance(n, (ast.List, ast.Tuple, ast.Set)) and _names_a_league(n) for n in ast.walk(expr))


def _module_assignments(tree: ast.Module) -> list[tuple[str, ast.expr]]:
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        out.append((getattr(target, "id", "?"), value))
    return out


class _WorkScan(ast.NodeVisitor):
    """Collects (line, what) for every place a module names another league as
    work. ``what`` carries the enclosing function, so an allowlist entry covers
    one site and not every loop in the file."""

    def __init__(self, registries: set[str]) -> None:
        self.registries = registries  # module-level dicts keyed by league, defined in this file
        self.hits: list[tuple[int, str]] = []
        self._scope = ["<module>"]

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
        self.hits += [(d.lineno, f"default of def {node.name}") for d in defaults if _names_a_league(d)]
        self._scope.append(f"def {node.name}")
        self.generic_visit(node)
        self._scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            flag = next((a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)), "?")
            self.hits += [
                (kw.value.lineno, f"argparse default of {flag}")
                for kw in node.keywords
                if kw.arg == "default" and _names_a_league(kw.value)
            ]
        self.generic_visit(node)

    def _loop(self, node: ast.For | ast.AsyncFor | ast.comprehension) -> None:
        it = node.iter
        if _holds_a_league_list(it):
            self.hits.append((it.lineno, f"loop over a literal league list in {self._scope[-1]}"))
        # `for slug in SLUGS.values()` with SLUGS = {"serie_a": ..., "premier_league": ...}
        whole = it
        if (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Attribute)
            and it.func.attr in {"values", "items", "keys"}
        ):
            whole = it.func.value
        if isinstance(whole, ast.Name) and whole.id in self.registries:
            self.hits.append((it.lineno, f"loop over the whole league registry {whole.id} in {self._scope[-1]}"))
        self.generic_visit(node)

    visit_For = visit_AsyncFor = visit_comprehension = _loop

    def visit_Return(self, node: ast.Return) -> None:
        if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)) and _names_a_league(node.value):
            self.hits.append((node.lineno, f"return of a literal league list in {self._scope[-1]}"))
        self.generic_visit(node)


def _work_literals(source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    assignments = _module_assignments(tree)
    registries = {
        name
        for name, value in assignments
        if isinstance(value, ast.Dict)
        and any(isinstance(k, ast.Constant) and k.value in OTHER_LEAGUES for k in value.keys)
    }
    scan = _WorkScan(registries)
    scan.visit(tree)
    hits = scan.hits
    for name, value in assignments:
        if isinstance(value, (ast.List, ast.Tuple, ast.Set)) and _names_a_league(value):
            hits.append((value.lineno, f"module-level league list {name}"))
    return hits


def _code_files() -> list[Path]:
    files = [p for p in ROOT.glob("*.py")]
    for top in sorted(ROOT.iterdir()):
        if top.is_dir() and not top.name.startswith(".") and top.name not in NOT_CODE:
            files += sorted(top.rglob("*.py"))
    return files


def test_the_scanner_sees_each_kind_of_work_literal_and_ignores_lookups():
    """A guard is only worth what it can catch: each shape it claims to find,
    and each idiom it promises to leave alone."""
    flagged = _work_literals(
        "LEAGUES = ['serie_a', 'premier_league']\n"
        "PAIRS: list = [('a.json', 'serie_a'), ('b.json', 'premier_league')]\n"
        "def scrape(leagues=('serie_a', 'premier_league')): ...\n"
        "def train(*, league='premier_league'): ...\n"
        "ap.add_argument('--leagues', default='serie_a,premier_league')\n"
        "for lg in ('serie_a', 'premier_league'): pass\n"
        "ids = [x for lg in ['premier_league'] for x in load(lg)]\n"
        "SLUGS = {'serie_a': 'ita.1', 'premier_league': 'eng.1'}\n"
        "def main(leagues=None):\n"
        "    for lg in (leagues or ['serie_a', 'premier_league']): heal(lg)\n"  # the default hidden in an `or`
        "    for slug in SLUGS.values(): fetch(slug)\n"  # every league the dict knows, active or not
        "    return [(a, 'serie_a'), (b, 'premier_league')]\n"
    )
    assert sorted(flagged) == [
        (1, "module-level league list LEAGUES"),
        (2, "module-level league list PAIRS"),
        (3, "default of def scrape"),
        (4, "default of def train"),
        (5, "argparse default of --leagues"),
        (6, "loop over a literal league list in <module>"),
        (7, "loop over a literal league list in <module>"),
        (10, "loop over a literal league list in def main"),
        (11, "loop over the whole league registry SLUGS in def main"),
        (12, "return of a literal league list in def main"),
    ]
    assert not _work_literals(
        "REGISTRY = {'serie_a': 1, 'premier_league': 2}\n"  # a registry
        "ALIASES = {'epl': 'premier_league'}\n"
        "for fname in ('stats.parquet', 'stats_premier_league.parquet'):\n"  # the read-fallback idiom
        "    if (d / fname).exists(): pass\n"
        "def badge(league): return 'EPL' if league == 'premier_league' else 'SA'\n"  # a lookup
        "def scrape(leagues=None): leagues = leagues or ACTIVE_LEAGUES\n"
        "ap.add_argument('--leagues', default=','.join(ACTIVE_LEAGUES))\n"
        "ap.add_argument('--league', default='serie_a')\n"
        "LEAGUE = 'premier_league'\n"  # a single-league module's own name, guarded by is_league_active
        "SLUGS = {'serie_a': 'ita.1', 'premier_league': 'eng.1'}\n"
        "def find(league): return SLUGS.get(league)\n"  # a lookup in the registry
        "def active(): return [SLUGS[lg] for lg in ACTIVE_LEAGUES if lg in SLUGS]\n"  # the active list drives it
        "def files(): return ['fixtures.json', 'fixtures_premier_league.json']\n"  # filenames, not league keys
    )


def test_no_module_names_another_league_as_work_to_do():
    assert OTHER_LEAGUES >= {EPL}
    files = _code_files()
    assert len(files) > 200, "the scan is not looking at the code base"
    found = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        for lineno, what in _work_literals(path.read_text()):
            found[(rel, what)] = lineno
    tolerated = {**ALLOWED, **KNOWN_GAPS}
    unexpected = {f"{rel}:{line}: {what}" for (rel, what), line in found.items() if (rel, what) not in tolerated}
    assert not unexpected, (
        "a league other than Serie A is named as work to do — iterate config.leagues.ACTIVE_LEAGUES "
        f"(or gate a single-league module on is_league_active) instead: {sorted(unexpected)}"
    )
    stale = set(tolerated) - set(found)
    assert not stale, f"allowlist / known-gap entries that no longer match anything — remove them: {sorted(stale)}"


def test_the_allowlisted_registries_are_only_read_through_the_active_filter():
    from scripts.betting import betting_unified as bu
    from scripts.data import sofascore_watcher as w

    assert bu.active_prediction_files() == [("predictions.json", "serie_a")]
    assert w.watched_leagues() == ()
    with active_leagues(*BOTH):
        assert bu.active_prediction_files() == list(bu.PREDICTION_FILES)
        assert w.watched_leagues() == (EPL,)
    # ...and nothing else in the tree reads the raw registries.
    for name, owner in (
        ("PREDICTION_FILES", "scripts/betting/betting_unified.py"),
        ("WATCHABLE_LEAGUES", "scripts/data/sofascore_watcher.py"),
    ):
        users = [p.relative_to(ROOT).as_posix() for p in _code_files() if name in p.read_text()]
        assert users == [owner], (name, users)


# ---------------------------------------------------------------------------
# 2a. Single-league entry points: a no-op with one INFO line, exit 0
# ---------------------------------------------------------------------------


class _Worked(BaseException):
    """Raised by the stubbed work function. BaseException so that no
    ``except Exception`` on the way up can swallow the evidence."""


def _epl_only_entry_points():
    from scripts.data import scrape_epl_match_reports, sofascore_watcher
    from scripts.models import train_epl
    from scripts.prediction import generate_epl_supplementary

    return {
        "sofascore_watcher": (sofascore_watcher, sofascore_watcher.main, [], ["run_tick"]),
        "train_epl": (train_epl, train_epl.main, ["train_epl"], ["train_league_model", "dry_run"]),
        "scrape_epl_match_reports": (
            scrape_epl_match_reports,
            scrape_epl_match_reports.main,
            ["scrape_epl_match_reports", "--season", "current"],
            ["extract_match_urls", "download_match_reports", "parse_all_epl_seasons"],
        ),
        "generate_epl_supplementary": (
            generate_epl_supplementary,
            generate_epl_supplementary.generate_all_epl_supplementary,
            [],
            [
                "generate_epl_bookmaker_analysis",
                "generate_epl_sentiment",
                "generate_epl_weather",
                "generate_epl_injuries",
            ],
        ),
    }


@pytest.mark.parametrize(
    "name", ["sofascore_watcher", "train_epl", "scrape_epl_match_reports", "generate_epl_supplementary"]
)
def test_an_epl_only_job_is_a_no_op_while_the_league_is_inactive(name, monkeypatch, tmp_path, caplog):
    module, entry, argv, work = _epl_only_entry_points()[name]
    reached: list[str] = []

    def stub(fn_name):
        def _work(*_a, **_k):
            reached.append(fn_name)
            raise _Worked(fn_name)

        return _work

    for fn_name in work:
        monkeypatch.setattr(module, fn_name, stub(fn_name))
    if argv:
        monkeypatch.setattr("sys.argv", argv)
    # generate_epl_supplementary only starts when there is something to process.
    (tmp_path / "predictions_premier_league.json").write_text(
        json.dumps({"predictions": [{"match": "Arsenal vs Chelsea", "home_team": "Arsenal", "away_team": "Chelsea"}]})
    )
    if hasattr(module, "UPCOMING_DIR"):
        monkeypatch.setattr(module, "UPCOMING_DIR", tmp_path)
    for attr in ("HEARTBEAT_PATH", "TICK_PATH"):  # the watcher must not leave a heartbeat either
        if hasattr(module, attr):
            monkeypatch.setattr(module, attr, tmp_path / attr.lower())

    caplog.set_level(logging.INFO)
    assert entry() in (None, 0), "a retired job must exit 0, not page anyone"
    assert reached == [], f"{name} did work for an inactive league: {reached}"
    lines = [r for r in caplog.records if r.name == module.log.name]
    assert len(lines) == 1 and lines[0].levelno == logging.INFO, [r.getMessage() for r in lines]
    assert "ACTIVE_LEAGUES" in lines[0].getMessage()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["predictions_premier_league.json"], "it wrote something"

    # The same call, the league switched back on: the work is reached. Without
    # this the test would pass just as well on a module whose body was deleted.
    with active_leagues(*BOTH), pytest.raises(_Worked):
        entry()
    assert reached, name


def test_a_leftover_epl_predictions_file_yields_no_predictions(monkeypatch, tmp_path):
    """``run_full_pipeline`` re-merges and re-enriches the EPL whenever this
    list is non-empty, so it is the one gate between a file left on disk and
    weather / referee / injury / sentiment fetches for a league nobody runs."""
    from scripts.prediction import generate_epl_supplementary as ges

    row = {"match": "Arsenal vs Chelsea"}
    (tmp_path / "predictions_premier_league.json").write_text(json.dumps({"predictions": [row]}))
    monkeypatch.setattr(ges, "UPCOMING_DIR", tmp_path)
    assert ges.get_epl_predictions() == []
    with active_leagues(*BOTH):
        assert ges.get_epl_predictions() == [row]


# ---------------------------------------------------------------------------
# 2b. Multi-league jobs: the default is the active list
# ---------------------------------------------------------------------------


def test_the_friendlies_scrape_looks_up_active_leagues_only(monkeypatch):
    from scraper import sofascore_friendlies as sf

    asked: list[list[str]] = []
    monkeypatch.setattr(sf, "fetch_club_ids", lambda keys: asked.append(list(keys)) or {})
    assert sf.scrape_friendlies(dry_run=True).empty
    with active_leagues(*BOTH):
        sf.scrape_friendlies(dry_run=True)
    sf.scrape_friendlies([EPL], dry_run=True)  # an explicit request is still honoured
    assert asked == [["serie_a"], list(BOTH), [EPL]]


def test_the_friendlies_cli_default_is_the_active_list(monkeypatch):
    from scraper import sofascore_friendlies as sf

    asked: list[list[str]] = []
    monkeypatch.setattr(sf, "scrape_friendlies", lambda keys, **_k: asked.append(list(keys)) or pd.DataFrame())
    monkeypatch.setattr("sys.argv", ["sofascore_friendlies", "--force"])
    sf.main()
    assert asked == [["serie_a"]]


def test_the_match_record_chain_heals_active_leagues_only(monkeypatch, capsys):
    from scripts.data import match_record_chain as chain

    healed: list[str] = []

    def fake_heal(season=None, league="serie_a", dry_run=False, **_k):
        healed.append(league)
        return {
            "finished_fixtures": 0, "matches_missing_before": 0, "matches_filled": 0, "matches_partial": 0,
            "matches_unfilled": 0, "rows_written": 0, "sources": {}, "matches": [],
        }  # fmt: skip

    monkeypatch.setattr(chain, "heal_missing", fake_heal)
    assert chain.main([]) == 0
    with active_leagues(*BOTH):
        chain.main([])
    chain.main(["--league", EPL])
    capsys.readouterr()
    assert healed == ["serie_a", *BOTH, EPL]


def test_the_espn_live_lookup_searches_active_scoreboards_only(monkeypatch):
    """A fixture not on the Serie A board used to cost a Premier League request
    as well: the loop ran over every league the slug table knows."""
    from scripts.data import live_espn as le

    boards: list[str] = []
    monkeypatch.setattr(le, "_scoreboard", lambda slug, _date: boards.append(slug))
    assert le.fetch_live_data_for_match("Roma", "Lazio") is None
    assert boards == [le.LEAGUE_SLUGS["serie_a"]]
    with active_leagues(*BOTH):
        le.fetch_live_data_for_match("Roma", "Lazio")
    assert boards[1:] == [le.LEAGUE_SLUGS["serie_a"], le.LEAGUE_SLUGS[EPL]]


def test_the_walk_forward_trainer_trains_active_leagues_only_under_all(monkeypatch, tmp_path, capsys):
    """``--all`` meant every league the trainer has a feature file for."""
    from scripts.models import train_walkforward as tw

    trained: list[str] = []
    monkeypatch.setattr(tw, "walkforward_train_market", lambda lg, _mk, *_a, **_k: trained.append(lg) or {})
    monkeypatch.setattr(tw, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["train_walkforward", "--all"])
    assert tw.main() == 0
    assert set(trained) == {"serie_a"} and len(trained) == len(tw.MARKETS)
    trained.clear()
    with active_leagues(*BOTH):
        assert tw.main() == 0
    assert set(trained) == set(BOTH)
    capsys.readouterr()


def test_the_incident_scraper_does_not_queue_a_leftover_epl_parquet(monkeypatch, tmp_path):
    """``get_match_ids`` is the list the scraper then FETCHES. The EPL parquet
    stays on disk; it must not turn into thousands of Sofascore requests."""
    from scraper import sofascore_events as se

    pd.DataFrame({"match_id": [1, 2]}).to_parquet(tmp_path / "player_match_stats.parquet")
    pd.DataFrame({"match_id": [900, 901]}).to_parquet(tmp_path / "player_match_stats_premier_league.parquet")
    monkeypatch.setattr(se, "_SOFASCORE_DIR", tmp_path)
    assert se.get_match_ids() == [1, 2]
    with active_leagues(*BOTH):
        assert se.get_match_ids() == [1, 2, 900, 901]


# ---------------------------------------------------------------------------
# 2c. Health and validation: an inactive league is absent — not green, not red
# ---------------------------------------------------------------------------


def _age(path: Path, hours: float) -> None:
    then = time.time() - hours * 3600
    os.utime(path, (then, then))


def test_the_validator_says_nothing_about_an_inactive_leagues_files(monkeypatch, tmp_path):
    from scripts.utils import data_validator as dv

    for fname in ("predictions.json", "odds_full.json"):
        (tmp_path / fname).write_text("{}")
    for fname in ("predictions_premier_league.json", "odds_full_premier_league.json"):
        (tmp_path / fname).write_text("{}")
        _age(tmp_path / fname, 24 * 90)  # three months stale: what a switched-off league leaves behind
    monkeypatch.setattr(dv, "UPCOMING_DIR", tmp_path)

    issues: dict[str, list] = {"critical": [], "warning": [], "info": []}
    dv._check_staleness(issues)
    assert not any(EPL in line for lines in issues.values() for line in lines), issues
    assert not any(EPL in fname for fname in dv._freshness_limits())

    with active_leagues(*BOTH):
        issues = {"critical": [], "warning": [], "info": []}
        dv._check_staleness(issues)
        assert sum(EPL in line for line in issues["warning"]) == 2, issues


def test_an_inactive_leagues_fixture_file_cannot_vouch_for_fixture_freshness(monkeypatch, tmp_path):
    """The newest fixture source decides "fixtures stale". A leftover EPL season
    file touched last would say "fresh" about fixtures nobody is predicting."""
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    season = hc.get_current_season().replace("-", "_")
    sofa = tmp_path / "external" / "sofascore"
    sofa.mkdir(parents=True)
    serie_a, epl = sofa / f"fixtures_{season}.json", sofa / f"fixtures_{season}_premier_league.json"
    serie_a.write_text("[]")
    epl.write_text("[]")
    _age(serie_a, 72)
    assert hc._freshest_fixture_source() == serie_a
    with active_leagues(*BOTH):
        assert hc._freshest_fixture_source() == epl


def _silent_failure_inputs(data_dir: Path) -> None:
    """Serie A healthy; the EPL carrying the defect a frozen league keeps
    forever (a past fixture that never got a result)."""
    parsed = data_dir / "parsed"
    parsed.mkdir(parents=True)
    pd.DataFrame({"league": ["serie_a", "serie_a"], "sofascore_id": ["11", "12"]}).to_parquet(
        parsed / "match_id_mapping.parquet"
    )
    # Naive dates, like the real matches.parquet: the check used to compare them
    # with an aware "now", raise, and report status ERROR on every real run.
    pd.DataFrame(
        {
            "league": ["serie_a", EPL],
            "match_date": pd.to_datetime(["2026-08-23", "2026-03-22"]),
            "home_score": [2.0, None],
        }
    ).to_parquet(parsed / "matches.parquet")


def test_the_silent_failure_checks_skip_an_inactive_leagues_frozen_rows(monkeypatch, tmp_path):
    from scripts.pipeline import health_check as hc

    _silent_failure_inputs(tmp_path)
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)

    checks = hc.check_silent_failures()
    mapping, results = checks["mapping_coverage"], checks["results_staleness"]
    assert results == {"status": "OK", "issues": [], "serie_a_past_unresulted": 0}
    assert mapping == {"status": "OK", "issues": [], "rows": 2, "with_event_id": 2}

    with active_leagues(*BOTH):
        checks = hc.check_silent_failures()
    assert any(issue.startswith(f"{EPL}: 1 past-dated") for issue in checks["results_staleness"]["issues"])


def _record_index(path: Path, events: dict[int, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"event_id": list(events), "season": list(events.values())}).to_parquet(path)


def test_a_match_of_the_record_the_mapping_does_not_hold_is_a_warning_that_names_the_seasons(tmp_path):
    """2026-12-05: ids for 2,281 of 6,209 matches, ten seasons of shots reaching
    no feature, and a check that said OK because one row had an id."""
    from scripts.pipeline import health_check as hc

    mapping, index = tmp_path / "match_id_mapping.parquet", tmp_path / "espn" / "matches.parquet"
    _record_index(index, {101: "2013-2014", 102: "2019-2020", 201: "2025-2026", 202: "2026-2027"})
    pd.DataFrame(
        {"match_id": ["a", "b", "c"], "sofascore_id": ["201", "202", None], "fbref_hash": [None] * 3}
    ).to_parquet(mapping)

    found = hc._mapping_coverage(mapping, index)
    assert found["status"] == "WARNING" and found["stranded"] == 2 and found["record_matches"] == 4
    assert len(found["issues"]) == 1
    assert found["issues"][0].startswith("2 of 4 matches of the ESPN record (2013-2014 to 2019-2020)")
    assert "build_espn_record" in found["issues"][0]

    pd.DataFrame({"match_id": list("abcd"), "sofascore_id": ["101", "102", "201", "202"]}).to_parquet(mapping)
    assert hc._mapping_coverage(mapping, index) == {
        "status": "OK",
        "issues": [],
        "rows": 4,
        "with_event_id": 4,
        "record_matches": 4,
        "stranded": 0,
    }


def test_the_mapping_check_reports_a_missing_file_an_empty_one_and_an_unreadable_one(tmp_path):
    from scripts.pipeline import health_check as hc

    mapping, index = tmp_path / "match_id_mapping.parquet", tmp_path / "no-record.parquet"
    assert hc._mapping_coverage(mapping, index)["status"] == "MISSING"

    pd.DataFrame({"match_id": ["a"], "sofascore_id": [None]}).to_parquet(mapping)
    empty = hc._mapping_coverage(mapping, index)
    assert empty["status"] == "WARNING" and "no row" in empty["issues"][0]

    mapping.write_text("not a parquet file")
    broken = hc._mapping_coverage(mapping, index)
    assert broken["status"] == "ERROR" and broken["issues"] == [] and broken["error"]


def test_a_missing_friendlies_file_is_judged_by_whether_the_signal_is_in_use(monkeypatch, tmp_path):
    """friendlies-refresh is retired, so ``friendlies_<season>.parquet`` is no
    longer written. In the WINTER window the season is under way and the signal
    is not used: warning "nobody has any signal" there is a false alarm on
    every 30-minute cycle from 15 December to 10 January. Before matchweek 1 it
    is a real loss and stays a WARNING — one that says nothing scheduled will
    fix it, and what does."""
    from datetime import datetime

    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "parsed").mkdir()
    pd.DataFrame({"season": ["2026-2027"] * 140, "home_score": [1.0] * 140}).to_parquet(
        tmp_path / "parsed" / "matches.parquet", index=False
    )
    monkeypatch.setattr(hc, "now_local", lambda: datetime(2026, 12, 20, 12, 0))
    out = hc.check_preseason_coverage()
    assert out["status"] == "OK" and "under way" in out["detail"], out

    monkeypatch.setattr(hc, "now_local", lambda: datetime(2027, 6, 10, 12, 0))  # 2027-2028: nothing played yet
    out = hc.check_preseason_coverage()
    assert out["status"] == "WARNING" and out["not_scheduled"] is True, out
    assert "nobody has any signal" in out["detail"] and "retired" in out["detail"]
    assert "scraper.sofascore_friendlies" in out["detail"]

    monkeypatch.setattr("scripts.utils.install_launchd.has_template", lambda name, *_a: name == "friendlies-refresh")
    out = hc.check_preseason_coverage()
    assert out["status"] == "WARNING" and "retired" not in out["detail"] and "not_scheduled" not in out, out


def test_an_unknown_league_label_is_still_reported():
    """Skipping is for leagues the registry knows and the active list leaves
    out. A label nobody recognises is a finding — fail open on it."""
    from scripts.pipeline.health_check import _is_inactive_league

    assert _is_inactive_league(EPL) and _is_inactive_league("la_liga")
    assert not _is_inactive_league("serie_a")
    for label in ("(none)", "_all", "serie_b", None, float("nan")):
        assert not _is_inactive_league(label), label
    with active_leagues(*BOTH):
        assert not _is_inactive_league(EPL)


@pytest.fixture
def web(monkeypatch, tmp_path):
    """web.app with the live Sofascore scrape replaced by a recorder and the
    heartbeat directory empty (no watcher has ever run on this machine)."""
    import web.app as wa

    scraped: list[str] = []
    monkeypatch.setattr(wa, "_live_standings_via_html", lambda league: scraped.append(league) or {})
    monkeypatch.setattr("config.settings.DATA_DIR", tmp_path)
    return wa, scraped


def test_data_freshness_reports_the_active_league_and_needs_no_watcher_heartbeat(web):
    """The watcher that writes the heartbeat owns only the EPL table and is
    retired. Requiring its heartbeat pinned ``ok: False`` / "No refresh has ever
    run" — a red banner on every page — on a Serie A-only system forever."""
    wa, scraped = web
    body = wa.app.test_client().get("/api/data-freshness").get_json()
    assert body["watcher_expected"] is False
    assert "No refresh has ever run" not in body["message"]
    assert body["any_failure"] is False and body["stale_hours"] is None
    assert list(body["leagues_health"]) == ["serie_a"]
    assert list(body["fixtures_age_hours"]) == ["serie_a"]
    assert EPL not in json.dumps(body), "an inactive league is absent from the report"
    assert set(scraped) == {"serie_a"}, "and nothing is scraped for it"


def test_data_freshness_requires_the_heartbeat_only_when_the_watcher_is_scheduled(web, monkeypatch):
    """Re-activating the Premier League is an edit to ``ACTIVE_LEAGUES``; the
    job that writes the heartbeat is retired and comes back separately. In
    between, demanding the heartbeat is a red banner nothing scheduled can
    clear — the league is still judged by its own table-vs-calendar check."""
    wa, scraped = web
    with active_leagues(*BOTH):
        body = wa.app.test_client().get("/api/data-freshness").get_json()
    assert body["watcher_expected"] is False and "No refresh has ever run" not in body["message"]
    assert set(body["leagues_health"]) == set(BOTH) and set(scraped) == set(BOTH)

    # The job restored (a template under config/launchd/): now a missing heartbeat IS the finding.
    monkeypatch.setattr("scripts.utils.install_launchd.has_template", lambda name, *_a: name == "sofascore-watcher")
    with active_leagues(*BOTH):
        body = wa.app.test_client().get("/api/data-freshness").get_json()
    assert body["watcher_expected"] is True
    assert body["ok"] is False and "No refresh has ever run" in body["message"]
    # ...and with the job scheduled but no watched league active, it is still not expected.
    assert wa.app.test_client().get("/api/data-freshness").get_json()["watcher_expected"] is False


def test_the_off_season_message_names_the_active_leagues_only(web, monkeypatch):
    """It said "Serie A & EPL dormant" from a literal, whatever was running."""
    wa, _ = web
    monkeypatch.setattr(wa, "_club_leagues_dormant", lambda *a, **k: {lg: True for lg in ACTIVE_LEAGUES})
    body = wa.app.test_client().get("/api/data-freshness").get_json()
    assert body["severity"] == "offseason_dormant" and body["ok"] is True
    assert "Serie A dormant" in body["message"]
    assert "EPL" not in body["message"] and "Premier" not in body["message"]


def test_an_inactive_leagues_standings_are_empty_and_cost_no_scrape(web, monkeypatch):
    """``/api/standings/<league>`` passes the URL segment straight to a
    function that live-scrapes Sofascore: a bookmark must not keep scraping."""
    wa, scraped = web
    monkeypatch.setattr(wa, "_compute_standings", lambda league: scraped.append(f"parquet:{league}") or {})
    body = wa.app.test_client().get(f"/api/standings/{EPL}").get_json()
    assert body == {"league": EPL, "season": "", "current_matchweek": 0, "standings": []}
    assert scraped == []
    with active_leagues(*BOTH):
        wa.app.test_client().get(f"/api/standings/{EPL}")
    assert scraped == [f"parquet:{EPL}", EPL]


# ---------------------------------------------------------------------------
# 2d. Dashboard and Telegram: no dead switcher on a one-league system
# ---------------------------------------------------------------------------

#: page -> the element that IS its league switcher.
SWITCHERS = {
    "/": 'id="league-filter"',
    "/betting": 'id="vb-league-tabs"',
    "/analytics": 'id="analytics-league-tabs"',
    "/live": 'id="live-league-tabs"',
    "/matches": 'id="matches-league-tabs"',
    "/predictions": 'id="pred-league-tabs"',
    "/players": 'id="league-tabs"',
    "/standings": 'id="league-select"',
}


@pytest.mark.parametrize("page", sorted(SWITCHERS))
def test_a_one_league_system_renders_no_league_switcher(page):
    import web.app as wa

    client = wa.app.test_client()
    resp = client.get(page)
    assert resp.status_code == 200, f"{page}: an error page has no switcher either"
    html = resp.get_data(as_text=True)
    assert "</html>" in html and SWITCHERS[page] not in html, f"{page} draws a switcher with one league to switch to"
    with active_leagues(*BOTH):
        resp = client.get(page)
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert SWITCHERS[page] in html and ">Premier League</" in html, f"{page}: the switcher follows the active list"


def test_a_bookmarked_inactive_league_falls_back_to_the_active_one():
    import web.app as wa

    client = wa.app.test_client()
    resp = client.get(f"/standings?league={EPL}")
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "<title>Serie A Standings" in html and 'const _leagueParam = "serie_a";' in html
    assert "Premier League Standings" not in html, "the page must not ask the API for a league nobody runs"
    with active_leagues(*BOTH):
        resp = client.get(f"/standings?league={EPL}")
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "<title>Premier League Standings" in html and f'const _leagueParam = "{EPL}";' in html


class _Conversation:
    league_filter = None

    def set_league_filter(self, league_key):
        self.league_filter = league_key


def test_telegram_refuses_a_filter_on_an_inactive_league():
    """The filter would empty /bets and /today with nothing on the card saying why."""
    from scripts.pipeline import telegram_bot as tb

    chat = _Conversation()
    reply = tb._handle_league("epl", chat)
    assert "not active" in reply and "Serie A" in reply
    assert chat.league_filter is None

    usage = tb._handle_league("", chat)
    assert "/league serie_a" in usage and "epl" not in usage.lower() and "Premier" not in usage
    assert "epl" not in tb._handle_league("nonsense", chat)

    with active_leagues(*BOTH):
        assert "Premier League" in tb._handle_league("epl", chat)
        assert chat.league_filter == EPL
        assert f"/league {EPL}" in tb._handle_league("", chat)


def test_a_saved_filter_on_a_league_that_is_no_longer_active_is_dropped(monkeypatch, tmp_path):
    """Saved while the Premier League ran, it would empty /today and /bets for
    good: /league refuses to name an inactive league, so nothing could undo it."""
    from scripts.pipeline import telegram_bot as tb

    pref = tmp_path / "pref.json"
    monkeypatch.setattr(tb, "_LEAGUE_PREFS_FILE", pref)
    monkeypatch.setattr(tb, "_CONVERSATION_FILE", tmp_path / "conversation.json")
    pref.write_text(json.dumps({"league_filter": EPL}))
    assert tb.ConversationManager().league_filter is None
    with active_leagues(*BOTH):
        assert tb.ConversationManager().league_filter == EPL
    pref.write_text(json.dumps({"league_filter": "serie_a"}))
    assert tb.ConversationManager().league_filter == "serie_a"


def test_the_start_card_offers_the_league_filter_only_when_there_is_a_choice():
    from scripts.pipeline import telegram_bot as tb

    assert "/league" not in tb._handle_start()
    with active_leagues(*BOTH):
        assert "/league" in tb._handle_start()


def test_a_match_dated_today_is_not_an_unresulted_past_match(monkeypatch, tmp_path):
    """match_date is midnight of the match day: a 20:45 kickoff was "past" from
    00:00 on. The row gets its day and the overnight ingest (36h)."""
    from datetime import UTC, datetime

    from scripts.pipeline import health_check as hc

    parsed = tmp_path / "parsed"
    parsed.mkdir(parents=True)
    today = pd.Timestamp("2026-12-05")
    pd.DataFrame(
        {
            "league": ["serie_a", "serie_a", "serie_a"],
            "match_date": [today, today - pd.Timedelta(days=1), today - pd.Timedelta(days=3)],
            "home_score": [None, None, None],
        }
    ).to_parquet(parsed / "matches.parquet")
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)

    # The clock is fixed: on the real one this test passed before noon UTC and
    # failed after it (yesterday's match turns 36h old at 12:00).
    monkeypatch.setattr(hc, "now_utc", lambda: datetime(2026, 12, 5, 10, 0, tzinfo=UTC))
    results = hc.check_silent_failures()["results_staleness"]
    assert results["status"] == "WARNING" and results["serie_a_past_unresulted"] == 1

    monkeypatch.setattr(hc, "now_utc", lambda: datetime(2026, 12, 5, 13, 0, tzinfo=UTC))
    assert hc.check_silent_failures()["results_staleness"]["serie_a_past_unresulted"] == 2

    monkeypatch.setattr(hc, "now_utc", lambda: datetime(2026, 12, 6, 11, 59, tzinfo=UTC))
    assert hc.check_silent_failures()["results_staleness"]["serie_a_past_unresulted"] == 2
    monkeypatch.setattr(hc, "now_utc", lambda: datetime(2026, 12, 6, 12, 1, tzinfo=UTC))
    assert hc.check_silent_failures()["results_staleness"]["serie_a_past_unresulted"] == 3


def test_a_job_that_is_not_installed_and_a_dead_live_loop_reach_the_issue_list(monkeypatch):
    """Both checks were computed and never read: the overall status stayed
    HEALTHY with no job installed and no live loop."""
    from scripts.pipeline import health_check as hc

    quiet = {"status": "OK"}
    for name in (
        "check_data_freshness", "check_data_quality", "check_silent_failures", "check_model_freshness",
        "check_feature_model_alignment",
    ):
        monkeypatch.setattr(hc, name, lambda: {})
    for name in (
        "check_disk_space", "check_lineup_sources", "check_player_stats_coverage", "check_picks_journal_activity",
        "check_referee_coverage", "check_match_record_completeness", "check_log_sizes",
        "check_model_metadata_consistency", "check_calibration_drift", "check_preseason_coverage",
        "check_served_inputs", "check_served_vs_trained", "check_stadiums_on_file",
        "check_engine_row_parity",
    ):
        monkeypatch.setattr(hc, name, lambda: dict(quiet))
    monkeypatch.setattr(hc, "check_betting_health", lambda: {"status": "OK", "details": {}})
    monkeypatch.setattr(hc, "check_system_integrity", lambda: {"imports_ok": True})
    monkeypatch.setattr(hc, "check_launchd_plists", lambda: dict(quiet))
    monkeypatch.setattr(hc, "check_live_loop", lambda: dict(quiet))
    assert hc.run_health_check()["overall_status"] == "HEALTHY"

    monkeypatch.setattr(
        hc, "check_launchd_plists",
        lambda: {"status": "WARNING", "detail": "morning: not installed", "fix": "python scripts/utils/install_launchd.py"},
    )
    monkeypatch.setattr(hc, "check_live_loop", lambda: {"status": "CRITICAL", "detail": "heartbeat 900s old"})
    result = hc.run_health_check()
    assert result["overall_status"] == "CRITICAL"
    assert ("WARNING", "Scheduled jobs: morning: not installed — fix: python scripts/utils/install_launchd.py") in result["issues"]
    assert ("CRITICAL", "Live loop: heartbeat 900s old") in result["issues"]
