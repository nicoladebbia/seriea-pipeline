"""The injury scraper follows the clubs that are playing, not a typed list.

2026-12-05: the Transfermarkt id table still listed four relegated clubs and
lacked Frosinone, Monza and Venezia, so three clubs' absentees were never
fetched and four requests a run were spent on clubs with no fixture.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from scraper import injuries as inj


def test_only_the_clubs_playing_this_season_are_scraped(monkeypatch):
    playing = {"Inter", "Milan", "Frosinone"}
    monkeypatch.setattr(inj, "clubs_this_season", lambda league="serie_a": playing)
    teams = inj.teams_to_scrape()
    assert set(teams) == playing
    assert "Verona" in inj.SERIE_A_TEAMS_TM and "Verona" not in teams      # on file, not in the league


def test_a_club_in_the_league_with_no_id_is_named(monkeypatch, caplog):
    monkeypatch.setattr(inj, "clubs_this_season", lambda league="serie_a": {"Inter", "Catanzaro"})
    with caplog.at_level(logging.WARNING, logger=inj.log.name):
        teams = inj.teams_to_scrape()
    assert teams == ["Inter"]
    assert "Catanzaro" in caplog.text and "no Transfermarkt id" in caplog.text


def test_with_no_season_on_record_the_whole_table_is_scraped_and_the_log_says_so(monkeypatch, caplog):
    monkeypatch.setattr(inj, "clubs_this_season", lambda league="serie_a": set())
    with caplog.at_level(logging.WARNING, logger=inj.log.name):
        assert inj.teams_to_scrape() == list(inj.SERIE_A_TEAMS_TM)
    assert "the season's clubs are not on file" in caplog.text


def test_the_injury_fetch_and_the_squad_fetch_ask_by_one_id_table():
    """Two tables kept by hand: the fix of 2026-12-04 (Cremonese 2239, Pisa
    4172, from Transfermarkt's own league pages) landed on one, and the injury
    fetch went on holding 3898 and 1029."""
    import ast
    from pathlib import Path

    from scraper import transfermarkt as tm

    assert inj.SERIE_A_TEAMS_TM is tm.SERIE_A_TEAMS_TM and inj.LEAGUE_TEAMS_TM is tm.LEAGUE_TEAMS_TM
    assert inj.SERIE_A_TEAMS_TM["Cremonese"][1] == 2239 and inj.SERIE_A_TEAMS_TM["Pisa"][1] == 4172
    tree = ast.parse(Path(inj.__file__).read_text())
    typed = [
        target.id
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name) and target.id.endswith("_TM")
    ]
    assert typed == [], f"scraper/injuries.py keeps a Transfermarkt table of its own again: {typed}"


def test_the_season_clubs_are_read_from_the_match_record(monkeypatch, tmp_path):
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    pd.DataFrame(
        {
            "season": ["2026-2027", "2026-2027", "2025-2026", "2026-2027"],
            "league": ["serie_a", "serie_a", "serie_a", "premier_league"],
            "home_team": ["Inter", "Monza", "Verona", "Arsenal"],
            "away_team": ["Milan", "Inter", "Pisa", "Chelsea"],
        }
    ).to_parquet(parsed / "matches.parquet")
    from scripts.utils import match_timing

    monkeypatch.setattr(match_timing, "DATA_DIR", tmp_path)
    monkeypatch.setattr(match_timing, "get_current_season", lambda: "2026-2027")
    assert inj.clubs_this_season() == {"Inter", "Milan", "Monza"}
    # a table that is not there is "cannot tell", never an exception in the scrape
    monkeypatch.setattr(match_timing, "DATA_DIR", tmp_path / "nowhere")
    assert inj.clubs_this_season() == set()
    # and so is one that cannot be read
    monkeypatch.setattr(match_timing, "DATA_DIR", tmp_path)
    (parsed / "matches.parquet").write_bytes(b"not a parquet file")
    assert inj.clubs_this_season() == set()


def test_every_club_of_the_season_on_record_has_an_id():
    """On the real record: fails the day a promoted club has no line in the table."""
    playing = inj.clubs_this_season()
    if not playing:
        pytest.skip("no current-season matches on disk")
    assert sorted(playing - set(inj.SERIE_A_TEAMS_TM)) == []
