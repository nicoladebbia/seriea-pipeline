"""Cup and European fixture congestion (features/european_congestion.py)."""

from __future__ import annotations

import json
import logging
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from features import european_congestion as ec

COLUMNS = [f"{side}_{name}" for side in ("home", "away") for name in ec.COLUMNS]


def _cup(date: str, home: str, away: str, played: bool = True) -> dict:
    year, month = int(date[:4]), int(date[5:7])
    start = year if month >= 7 else year - 1
    return {"event_id": f"{date}{home}", "date": date, "home_team": home, "away_team": away,
            "season": f"{start}-{start + 1}", "played": played}


@pytest.fixture
def files(tmp_path, monkeypatch):
    """The three input files in a temp folder; write(european, coppa, calendars) fills them."""
    paths = {
        "EUROPEAN_PATH": tmp_path / "european_matches.json",
        "COPPA_PATH": tmp_path / "coppa_italia_matches.json",
        "CALENDARS_PATH": tmp_path / "club_calendars.json",
    }
    for name, path in paths.items():
        monkeypatch.setattr(ec, name, path)

    def write(european=(), coppa=(), calendars=None):
        paths["EUROPEAN_PATH"].write_text(json.dumps(list(european)))
        paths["COPPA_PATH"].write_text(json.dumps(list(coppa)))
        if calendars is not None:
            seasons = {season: dict.fromkeys(clubs, "2026-12-05T10:00:00+00:00") for season, clubs in calendars.items()}
            paths["CALENDARS_PATH"].write_text(json.dumps({"seasons": seasons}))

    return write


def _frame(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["season", "match_date", "home_team", "away_team"]).assign(
        match_date=lambda d: pd.to_datetime(d["match_date"])
    )


def test_a_cup_match_counts_in_the_days_before_a_league_match_and_never_on_its_own_day(files):
    files(
        european=[_cup("2024-03-01", "Inter", "Porto"), _cup("2024-03-07", "Atletico", "Inter"),
                  _cup("2024-03-10", "Inter", "Benfica")],  # the league match's own day
        coppa=[_cup("2024-03-05", "Inter", "Lazio")],
        calendars={"2023-2024": ["Inter", "Lazio", "Genoa", "Empoli"]},
    )  # fmt: skip
    df = ec.add_european_congestion_features(
        _frame([
            ("2023-2024", "2024-03-04", "Genoa", "Inter"),
            ("2023-2024", "2024-03-10", "Inter", "Empoli"),
        ])
    )  # fmt: skip
    row = df.iloc[1]
    assert row["home_european_matches_last_7d"] == 1  # the 7th; the 1st is nine days back, the 10th is today
    assert row["home_european_matches_last_14d"] == 2
    assert row["home_coppa_matches_last_7d"] == 1 and row["home_coppa_matches_last_14d"] == 1
    assert row["home_days_since_european"] == 3
    assert row["home_total_congestion_7_including_cups"] == 3  # league on the 4th, cup on the 5th, Europe on the 7th
    assert row["home_total_congestion_14_including_cups"] == 4
    # the first league match: Europe three days before, nothing else
    assert (
        df.iloc[0]["away_european_matches_last_7d"] == 1 and df.iloc[0]["away_total_congestion_7_including_cups"] == 1
    )
    assert list(df.columns[-14:]) == COLUMNS  # in this order: the frame's copy-dedup keeps the earlier column


def test_a_club_with_a_calendar_on_file_and_no_cup_match_played_none(files):
    files(european=[_cup("2024-03-07", "Atletico", "Inter")], calendars={"2023-2024": ["Inter", "Empoli"]})
    row = ec.add_european_congestion_features(_frame([("2023-2024", "2024-03-10", "Inter", "Empoli")])).iloc[0]
    assert row["away_european_matches_last_14d"] == 0 and row["away_coppa_matches_last_14d"] == 0
    assert row["away_total_congestion_14_including_cups"] == 0
    assert np.isnan(row["away_days_since_european"])  # no night this season


def test_days_since_europe_stays_inside_the_season(files):
    """It reached back across seasons: 4,840 days for a club last in Europe in
    2013, growing with the calendar and starting where the archive starts."""
    files(
        european=[_cup("2024-05-22", "Atalanta", "Leverkusen"),    # last season's final
                  _cup("2024-09-19", "Atalanta", "Arsenal"),
                  _cup("2024-05-09", "Roma", "Leverkusen")],       # Roma: nothing this season
        calendars={"2024-2025": ["Atalanta", "Roma", "Lecce"], "2023-2024": ["Atalanta", "Roma"]},
    )  # fmt: skip
    df = ec.add_european_congestion_features(
        _frame([
            ("2023-2024", "2024-05-26", "Atalanta", "Roma"),      # four days after the final, seventeen after Roma's night
            ("2024-2025", "2024-08-25", "Atalanta", "Lecce"),     # a new season, no night yet: not "95 days"
            ("2024-2025", "2024-09-22", "Roma", "Atalanta"),      # three days after Arsenal; Roma has none this season
        ])
    )  # fmt: skip
    assert df.iloc[0]["home_days_since_european"] == 4 and df.iloc[0]["away_days_since_european"] == 17
    assert np.isnan(df.iloc[1]["home_days_since_european"])
    assert df.iloc[2]["away_days_since_european"] == 3 and np.isnan(df.iloc[2]["home_days_since_european"])
    # the counts are days, not seasons: nothing else is blank on those rows
    assert df[[c for c in COLUMNS if "days_since" not in c]].notna().all().all()


def test_a_cup_night_still_to_play_counts_on_the_fixture_row_served_before_it(files):
    """The calendar listed a match once it was played, so the row served on
    Thursday for Sunday said "no cup match this week" and the row trained on
    Monday said one: Inter v Torino on 13 December 2026, four days after
    Dortmund away."""
    played = [_cup("2026-11-25", "Inter", "Benfica")]
    coming = _cup("2026-12-09", "Dortmund", "Inter", played=False)
    frame = _frame([("2026-2027", "2026-12-13", "Inter", "Torino")])
    files(european=played + [coming], calendars={"2026-2027": ["Inter", "Torino"]})
    served = ec.add_european_congestion_features(frame.copy()).iloc[0]
    assert served["home_european_matches_last_7d"] == 1 and served["home_european_matches_last_14d"] == 1
    assert served["home_days_since_european"] == 4
    assert served["home_total_congestion_7_including_cups"] == 1
    # ... which is the row it is trained on once the night has been played
    files(european=played + [dict(coming, played=True)], calendars={"2026-2027": ["Inter", "Torino"]})
    trained = ec.add_european_congestion_features(frame.copy()).iloc[0]
    pd.testing.assert_series_equal(served[COLUMNS], trained[COLUMNS])
    # without the night on file the two rows differed in four columns
    files(european=played, calendars={"2026-2027": ["Inter", "Torino"]})
    before = ec.add_european_congestion_features(frame.copy()).iloc[0]
    assert before["home_european_matches_last_7d"] == 0 and before["home_days_since_european"] == 18


def test_a_season_with_no_calendar_on_file_is_blank_not_a_free_week(files):
    """Only the current season's calendars had been fetched: every earlier row
    said 0 European matches, three days after a Champions League night included,
    and three models trained on it. The same row a season later, calendar on
    file, counted the match."""
    files(
        european=[_cup("2026-03-07", "Atletico", "Inter")],
        calendars={"2025-2026": ["Inter", "Empoli"]},
    )
    df = ec.add_european_congestion_features(
        _frame([
            ("2023-2024", "2024-03-10", "Inter", "Empoli"),
            ("2025-2026", "2026-03-10", "Inter", "Empoli"),
        ])
    )  # fmt: skip
    assert df.iloc[0][COLUMNS].isna().all()
    assert df.iloc[1]["home_european_matches_last_7d"] == 1 and df.iloc[1]["away_european_matches_last_7d"] == 0
    # a club of the season whose own calendar is missing is blank beside one that has it
    files(european=[_cup("2026-03-07", "Atletico", "Inter")], calendars={"2025-2026": ["Inter"]})
    row = ec.add_european_congestion_features(_frame([("2025-2026", "2026-03-10", "Inter", "Empoli")])).iloc[0]
    assert row["home_european_matches_last_7d"] == 1
    assert row[[c for c in COLUMNS if c.startswith("away_")]].isna().all()


def test_no_list_of_calendars_means_no_cup_columns(files, caplog):
    files(european=[_cup("2024-03-07", "Atletico", "Inter")])  # the matches are there, the list is not
    frame = _frame([("2023-2024", "2024-03-10", "Inter", "Empoli")])
    with caplog.at_level(logging.WARNING, logger=ec.log.name):
        out = ec.add_european_congestion_features(frame.copy())
    assert list(out.columns) == list(frame.columns)
    assert "no club calendar on file" in caplog.text


def test_a_club_of_the_newest_season_with_no_calendar_is_named(files, caplog):
    files(calendars={"2025-2026": ["Inter"], "2023-2024": ["Inter"]})
    frame = _frame([
        ("2023-2024", "2024-03-10", "Inter", "Empoli"),  # an old gap is counted, not named
        ("2025-2026", "2026-03-10", "Inter", "Frosinone"),
    ])  # fmt: skip
    with caplog.at_level(logging.WARNING, logger=ec.log.name):
        ec.add_european_congestion_features(frame)
    assert "no 2025-2026 calendar on file for Frosinone" in caplog.text
    assert "Empoli" not in caplog.text


def test_an_unplayed_fixture_counts_as_a_league_match_of_the_week(files):
    """The served frame looks two rounds ahead: by the second fixture the first
    will have been played, and its training row will count it."""
    files(calendars={"2025-2026": ["Inter", "Empoli", "Genoa"]})
    df = ec.add_european_congestion_features(
        _frame([
            ("2025-2026", "2026-03-10", "Inter", "Empoli"),
            ("2025-2026", "2026-03-14", "Genoa", "Inter"),
        ])
    )  # fmt: skip
    assert df.iloc[1]["away_total_congestion_7_including_cups"] == 1
    assert df.iloc[0]["home_total_congestion_7_including_cups"] == 0


# ---- the health check ------------------------------------------------------


def _health_world(monkeypatch, tmp_path, calendars, played, coming):
    """A data folder with a list of calendars, a match record and the served fixtures."""
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    for folder in ("features", "parsed"):
        (tmp_path / folder).mkdir(exist_ok=True)
    if calendars is not None:
        (tmp_path / "parsed" / "club_calendars.json").write_text(json.dumps({"seasons": calendars}))
    pd.DataFrame(played, columns=["season", "home_team", "away_team"]).to_parquet(tmp_path / "parsed" / "matches.parquet")
    pd.DataFrame(coming, columns=["home_team", "away_team"]).to_parquet(
        tmp_path / "features" / "upcoming_features_serie_a.parquet"
    )
    return hc


def test_the_health_check_names_a_missing_calendar_an_old_one_and_a_training_season_without(monkeypatch, tmp_path):
    from config.settings import get_current_season
    from scripts.pipeline import health_check as hc
    from scripts.utils.match_timing import now_utc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    assert hc.check_club_calendars()["status"] == "OK"  # nothing served yet

    season = get_current_season()
    fresh = now_utc().isoformat()
    stale = (now_utc() - timedelta(days=hc.CLUB_CALENDAR_MAX_AGE_DAYS + 1)).isoformat()
    played = [("2019-2020", "Inter", "Empoli"), ("2012-2013", "Inter", "Siena"), (season, "Inter", "Empoli")]
    coming = [("Inter", "Empoli")]
    full = {"2019-2020": {"Inter": fresh, "Empoli": fresh}, season: {"Inter": fresh, "Empoli": fresh}}

    hc = _health_world(monkeypatch, tmp_path, full, played, coming)
    ok = hc.check_club_calendars()
    assert ok["status"] == "OK" and ok["clubs"] == [], ok  # 2012-13 is before anything trains: not asked for

    # a club with a fixture coming and no calendar of this season
    _health_world(monkeypatch, tmp_path, {**full, season: {"Inter": fresh}}, played, coming)
    named = hc.check_club_calendars()
    assert named["status"] == "WARNING" and named["clubs"] == ["Empoli"] and "Empoli" in named["detail"]

    # a calendar nobody has listed for days: a cup match played since is not in it
    _health_world(monkeypatch, tmp_path, {**full, season: {"Inter": fresh, "Empoli": stale}}, played, coming)
    old = hc.check_club_calendars()
    assert old["status"] == "WARNING" and old["clubs"] == ["Empoli"] and "last listed" in old["detail"]
    _health_world(monkeypatch, tmp_path, {**full, season: {"Inter": fresh, "Empoli": None}}, played, coming)
    assert hc.check_club_calendars()["clubs"] == ["Empoli"]  # undated is not "lately"

    # a season the models train on with a club's calendar missing: what the first archive looked like
    _health_world(monkeypatch, tmp_path, {**full, "2019-2020": {"Inter": fresh}}, played, coming)
    gap = hc.check_club_calendars()
    assert gap["status"] == "WARNING" and gap["seasons"] == {"2019-2020": 1}
    assert "--schedules --from 2019-2020" in gap["detail"]

    # no list at all: the columns are not built, and that is said
    (tmp_path / "parsed" / "club_calendars.json").unlink()
    assert "no list of club calendars" in hc.check_club_calendars()["detail"]

    # a served file it cannot read is not a pass
    pd.DataFrame({"elsewhere": [1]}).to_parquet(tmp_path / "features" / "upcoming_features_serie_a.parquet")
    assert hc.check_club_calendars()["status"] == "WARNING"


def test_the_archive_on_this_machine_holds_every_training_seasons_calendars():
    """The live list, when there is one: every Serie A club of every season the
    models train on. Skips where no record has been built; fails on a gap."""
    from config.settings import DATA_DIR
    from ml.config import ValidationConfig

    listing, record = DATA_DIR / "parsed" / "club_calendars.json", DATA_DIR / "parsed" / "matches.parquet"
    if not listing.exists() or not record.exists():
        pytest.skip("no club calendar list or match record on this machine")
    calendars = json.loads(listing.read_text())["seasons"]
    played = pd.read_parquet(record, columns=["season", "home_team", "away_team"])
    played = played[played["season"].astype(str) >= ValidationConfig().min_train_season]
    missing = {
        (season, club)
        for season, rows in played.groupby(played["season"].astype(str))
        for club in set(rows["home_team"]) | set(rows["away_team"])
        if club not in calendars.get(season, {})
    }
    assert not missing, sorted(missing)[:10]
