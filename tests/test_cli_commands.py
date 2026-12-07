"""The command line offers what is true of the system, and nothing that can damage it.

Until 2026-12-06 ``cli.py`` was the pre-rebuild one. ``features --season X``
cut the match table to one season and wrote those 380 rows over the frame the
models train on. ``import-historical`` would have appended four other leagues
to the Serie A match table (it crashed first, on a season file's blank last
lines). ``fetch-odds`` and ``fetch-transfers`` defaulted to the last entry of
a hand-kept season list, a season behind. ``ml train / train-rich / optimize /
backtest / ablation`` trained a three-model blend nothing has loaded since the
served 1X2 became the gated model alone, into the served models' folder, with
the closing prices as inputs and no gate; ``ml evaluate / importance`` raised
on the files those never wrote. ``scrape-fixtures`` and ``fetch-referees``
asked two sites that refuse this machine, and ``status`` said "not yet
created" of five tables that are on file under other names.
"""

from __future__ import annotations

import inspect

import pandas as pd
import pytest
from click.testing import CliRunner

import cli


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(cli, "ensure_dirs", lambda: None)  # creates folders under the repo's data/
    runner = CliRunner()
    return lambda *args: runner.invoke(cli.main, list(args), catch_exceptions=False)


def test_the_commands_are_the_ones_that_are_true_of_the_rebuilt_system():
    assert set(cli.main.commands) == {
        "features",
        "fetch-odds",
        "fetch-transfers",
        "fetch-weather",
        "import-historical",
        "ml",
        "status",
    }
    assert set(cli.ml.commands) == {"retrain", "retrain-history", "rollback"}
    source = inspect.getsource(cli)
    for gone in ("ml.training", "ml.persistence", "scraper.fixtures", "scraper.referee", "SEASONS"):
        assert gone not in source, f"cli.py reads {gone} again"


def test_every_command_answers_help(run):
    """A command whose options no longer fit its function fails here, not at
    the first time somebody needs it."""
    assert run("--help").exit_code == 0
    for name, command in cli.main.commands.items():
        out = run(name, "--help")
        assert out.exit_code == 0 and "Usage:" in out.output, name
        for sub in getattr(command, "commands", {}):
            out = run(name, sub, "--help")
            assert out.exit_code == 0 and "Usage:" in out.output, f"{name} {sub}"


def test_the_frame_is_built_from_every_season_or_not_at_all(run, monkeypatch):
    from features import build

    assert not inspect.signature(build.build_features).parameters  # no season to cut the frame to
    assert [p.name for p in cli.main.commands["features"].params] == []
    built = []
    monkeypatch.setattr(build, "build_features", lambda: built.append(1) or pd.DataFrame({"a": [1]}))
    assert run("features").exit_code == 0 and built == [1]
    assert run("features", "--season", "2025-2026").exit_code != 0


def test_fetch_odds_asks_for_the_season_being_played_unless_told_another(run, monkeypatch):
    from config import settings
    from scraper import odds

    asked = []
    monkeypatch.setattr(settings, "get_current_season", lambda: "2026-2027")
    monkeypatch.setattr(
        odds,
        "refresh_season_file",
        lambda: asked.append("refresh") or {"season": "2026-2027", "status": "updated", "rows_after": 138},
    )
    monkeypatch.setattr(odds, "download_odds", lambda season: asked.append(season) or pd.DataFrame({"a": range(380)}))

    out = run("fetch-odds")
    assert asked == ["refresh"] and "2026-2027: updated (138 matches on file)" in out.output
    out = run("fetch-odds", "--season", "2024-2025")
    assert asked == ["refresh", "2024-2025"] and "2024-2025: 380 matches on file" in out.output
    run("fetch-odds", "--season", "2026-2027")  # the season in play is never read cache-first
    assert asked[-1] == "refresh"


def test_fetch_transfers_defaults_to_the_season_the_transfer_job_works_on(run, monkeypatch):
    """The scheduled job works on `transfer_season()` (from 1 June the season
    about to start); this command asked for the season being played, so a hand
    run in June or July wrote last season's files beside the job's."""
    from config import settings
    from scraper import transfermarkt as tm

    seen = []
    monkeypatch.setattr(settings, "get_current_season", lambda: "2026-2027")
    monkeypatch.setattr(settings, "transfer_season", lambda: "2027-2028")
    for name in ("scrape_squad_market_values", "scrape_prior_season_squads", "scrape_transfers"):
        monkeypatch.setattr(tm, name, lambda season, _n=name: seen.append((_n, season)) or pd.DataFrame())
    assert run("fetch-transfers").exit_code == 0
    assert {season for _, season in seen} == {"2027-2028"} and len(seen) == 3
    seen.clear()
    assert run("fetch-transfers", "--season", "2025-2026").exit_code == 0
    assert {season for _, season in seen} == {"2025-2026"}


def test_status_reads_the_tables_the_record_writes(run, monkeypatch, tmp_path):
    from scripts.data import build_espn_record as rec
    from storage import paths

    pd.DataFrame({"match_id": ["a", "b"], "home_score": [1, 2]}).to_parquet(tmp_path / "matches.parquet")
    pd.DataFrame({"match_id": [1, 2, 3]}).to_parquet(tmp_path / "players.parquet")
    (tmp_path / "shots.parquet").write_bytes(b"cut off mid-write")
    monkeypatch.setattr(rec, "MATCHES_PATH", tmp_path / "matches.parquet")
    monkeypatch.setattr(rec, "PLAYER_DIR_PATH", tmp_path / "profiles.parquet")
    monkeypatch.setattr(
        rec, "TABLES", {"players": (tmp_path / "players.parquet", int), "shots": (tmp_path / "shots.parquet", str)}
    )
    monkeypatch.setattr(paths, "features_path", lambda league=None: tmp_path / f"features_{league}.parquet")

    out = run("status").output

    assert "matches: 2 rows x 2 columns, written " in out and "players: 3 rows x 1 columns" in out
    assert f"player profiles: no file at {tmp_path / 'profiles.parquet'}" in out  # which of the two it is
    assert "shots:" in out and "cannot be read" in out
    assert "features: no file at" in out and "features_serie_a.parquet" in out
    assert "not yet created" not in out


def test_the_import_command_reports_what_the_importer_did(run, monkeypatch):
    from scraper import historical

    monkeypatch.setattr(
        historical,
        "import_all_historical",
        lambda: {
            "rows": 8118,
            "added": 0,
            "on_file": 8110,
            "seasons": 21,
            "unreadable": {"2026-2027": "no file for the season"},
        },
    )
    out = run("import-historical").output
    assert "8118 rows (0 added, 8110 were on file) from 21 seasons" in out
    assert "2026-2027: not imported (no file for the season)" in out
