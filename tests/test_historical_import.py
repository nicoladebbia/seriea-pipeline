"""The match table is started from football-data.co.uk's results: Serie A, once.

``python cli.py import-historical`` is the documented way to start
``data/parsed/matches.parquet`` in an empty folder. On 2026-12-06 it could not
run: a season file read from disk kept its blank last lines (the download path
dropped them, the cache path did not) and the first such season raised
``NaTType does not support strftime``. Past that line it would have appended
the Premier League, La Liga, the Bundesliga and Ligue 1 (every league in
``config.settings.LEAGUES``) to a table every reader takes for Serie A, and a
match ESPN had dated a day apart from football-data a second time.
"""

from __future__ import annotations

import contextlib

import pandas as pd
import pytest

from scraper import historical as h
from scraper import odds as so

CSV = (
    "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HS,AS,HST,AST,HF,AF,HC,AC,HY,AY,HR,AR\n"
    "I1,26/08/2012,19:45,Juventus,Parma,2,0,H,0,0,20,6,9,2,14,12,7,2,1,3,0,0\n"
    "I1,26/08/2012,19:45,Milan,Sampdoria,0,1,A,0,0,15,9,4,3,11,17,8,3,2,2,0,0\n"
    ",,,,,,,,,,,,,,,,,,,,,\n"
    ",,,,,,,,,,,,,,,,,,,,,\n"
)


@pytest.fixture
def table(monkeypatch, tmp_path):
    """An empty data folder: the match table path, and the leagues the site was asked for."""
    path = tmp_path / "parsed" / "matches.parquet"
    asked: list[tuple[str, str]] = []

    def season_file(season, league=None):
        asked.append((season, league or "serie_a"))
        if season == "2012-2013":
            return pd.read_csv(pd.io.common.StringIO(CSV))
        return pd.DataFrame()

    monkeypatch.setattr(h, "parsed_path", lambda name: path)
    monkeypatch.setattr(h, "download_odds", season_file)
    monkeypatch.setattr(h, "_table_lock", contextlib.nullcontext)
    monkeypatch.setattr(h.time, "sleep", lambda s: None)
    return path, asked


def test_a_season_file_read_from_disk_loses_its_blank_lines(monkeypatch, tmp_path):
    """The reader, not only the importer: the frame's price merge reads the same file."""
    monkeypatch.setattr(so, "ODDS_DIR", tmp_path)
    (tmp_path / "I1_1213.csv").write_text(CSV)
    assert len(so.download_odds("2012-2013")) == 2


def test_a_season_with_blank_lines_is_imported(table):
    season = h.import_historical_season("2012-2013")
    assert list(season["match_id"]) == ["2012-08-26_Juventus_Parma", "2012-08-26_Milan_Sampdoria"]
    assert list(season["home_score"]) == [2, 0]


def test_only_serie_a_is_imported_and_through_the_season_being_played(table, monkeypatch):
    path, asked = table
    monkeypatch.setattr(h, "get_current_season", lambda: "2026-2027")

    report = h.import_all_historical()

    assert {league for _, league in asked} == {"serie_a"}
    seasons = [season for season, _ in asked]
    assert seasons[0] == "2005-2006" and seasons[-1] == "2026-2027" and len(seasons) == 22
    written = pd.read_parquet(path)
    assert report == {"rows": 2, "added": 2, "on_file": 0, "seasons": 1,
                      "unreadable": {s: "no file for the season" for s in seasons if s != "2012-2013"}}
    assert set(written["league"]) == {"serie_a"}
    assert list(written["result"]) == ["H", "A"]            # the column every grader reads


def test_a_match_on_file_is_never_touched_or_added_again(table):
    """ESPN dated Milan v Sampdoria the 27th and filled its possession: the same
    pairing of the same season is that match, whatever day football-data says."""
    path, _ = table
    on_file = pd.DataFrame({
        "match_id": ["2012-08-27_Milan_Sampdoria"], "season": ["2012-2013"], "league": ["serie_a"],
        "match_date": pd.to_datetime(["2012-08-27"]), "home_team": ["Milan"], "away_team": ["Sampdoria"],
        "home_score": [0.0], "away_score": [1.0], "home_possession": [61.0], "data_source": ["espn"],
    })
    path.parent.mkdir(parents=True)
    on_file.to_parquet(path)

    report = h.import_all_historical(seasons=["2012-2013"])

    written = pd.read_parquet(path)
    assert report["added"] == 1 and report["on_file"] == 1 and len(written) == 2
    milan = written[written["home_team"] == "Milan"].iloc[0]
    assert milan["match_id"] == "2012-08-27_Milan_Sampdoria" and milan["home_possession"] == 61.0
    assert milan["data_source"] == "espn"

    again = h.import_all_historical(seasons=["2012-2013"])   # nothing new: nothing written
    assert again["added"] == 0 and again["rows"] == 2


def test_a_table_that_cannot_be_read_is_not_started_over(table):
    path, _ = table
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a parquet file")
    with pytest.raises(Exception, match="(?i)parquet|magic|footer"):
        h.import_all_historical(seasons=["2012-2013"])
    assert path.read_bytes() == b"not a parquet file"
