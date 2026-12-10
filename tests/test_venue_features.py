"""Venue features describe the ground, never the crowd that turned up.

``capacity_ratio`` was the match's own attendance over the stadium's capacity:
the real gate on every played row, and 0.0 on every fixture, because a crowd
is counted after kick-off. Both O/U models and the draw detector were trained
on it (found 2026-12-04 by rebuilding two played matchweeks as fixtures and
diffing every model input). To the models, every match they were asked about
looked like the closed grounds of 2020-21.
"""

import numpy as np
import pandas as pd

import pytest

from features.venue import ALL_STADIUMS, add_venue_features, clubs_without_a_stadium


def _matches(attendance) -> pd.DataFrame:
    return pd.DataFrame({
        "home_team": ["Inter", "Napoli", "Lecce"],
        "away_team": ["Milan", "Juventus", "Torino"],
        "match_date": pd.to_datetime(["2026-11-21", "2026-11-22", "2026-11-23"]),
        "attendance": attendance,
    })


def test_the_crowd_of_the_match_changes_no_venue_feature():
    played = add_venue_features(_matches([74_000.0, 51_000.0, 22_000.0]))
    unplayed = add_venue_features(_matches([np.nan, np.nan, np.nan]))
    empty = add_venue_features(_matches([0.0, 0.0, 0.0]))

    features = [c for c in played.columns if c != "attendance"]
    assert {"travel_distance_km", "home_stadium_capacity", "altitude_diff", "long_travel"} <= set(features)
    pd.testing.assert_frame_equal(played[features], unplayed[features])
    pd.testing.assert_frame_equal(played[features], empty[features])
    # the ground itself is known
    assert played["home_stadium_capacity"].notna().all()
    assert played.loc[0, "travel_distance_km"] == 0 or played.loc[0, "travel_distance_km"] < 20   # a Milan derby


def test_no_column_is_built_from_the_attendance():
    out = add_venue_features(_matches([74_000.0, 51_000.0, 22_000.0]))
    assert "capacity_ratio" not in out.columns


# ---------------------------------------------------------------------------
# a club the table does not hold is blank, never "0 km"
# ---------------------------------------------------------------------------


def test_a_ground_nobody_measured_is_blank_not_a_derby(caplog):
    """Until 2026-12-04 an unknown club gave travel_distance_km = 0.0 and altitude_diff = 0.0:
    35% of all Serie A rows said the away side had not travelled."""
    matches = pd.DataFrame({
        "home_team": ["Inter", "Atlantide FC", "Napoli", "Inter"],
        "away_team": ["Milan", "Inter", "Atlantide FC", "Napoli"],
    }, index=[7, 3, 9, 1])

    with caplog.at_level("WARNING"):
        out = add_venue_features(matches)

    assert list(out.index) == [7, 3, 9, 1]                              # rows as they came
    assert out.loc[7, "travel_distance_km"] == 0.0 and out.loc[7, "long_travel"] == 0.0   # the derby is a measured zero
    assert out.loc[1, "travel_distance_km"] > 500 and out.loc[1, "long_travel"] == 1.0
    for row in (3, 9):
        assert out.loc[row, ["travel_distance_km", "travel_distance_norm", "altitude_diff", "long_travel",
                             "altitude_advantage"]].isna().all()
    assert np.isnan(out.loc[3, "home_stadium_capacity"]) and out.loc[9, "home_stadium_capacity"] > 0
    assert clubs_without_a_stadium(matches) == ["Atlantide FC"]
    assert "Atlantide FC" in caplog.text


def test_every_club_that_has_played_in_serie_a_since_2005_has_its_ground_on_file():
    """The record on disk is the list: a club promoted next summer fails this until its line is added."""
    from config.settings import DATA_DIR

    path = DATA_DIR / "parsed" / "matches.parquet"
    if not path.exists():
        pytest.skip("no match record on disk")
    matches = pd.read_parquet(path, columns=["home_team", "away_team", "league"])
    matches = matches[matches["league"] == "serie_a"]
    assert len(matches) > 5000
    assert clubs_without_a_stadium(matches) == []


def test_a_ground_on_file_is_a_real_place():
    from features.venue import SERIE_A_STADIUMS, haversine_distance

    rome = (41.9, 12.5)
    for club, ground in SERIE_A_STADIUMS.items():
        assert 1_000 <= ground["capacity"] <= 90_000, club
        assert -5 <= ground["altitude_m"] <= 1_000, club
        assert 36.0 <= ground["lat"] <= 47.5 and 6.5 <= ground["lon"] <= 18.6, club      # Italy
        assert haversine_distance(*rome, ground["lat"], ground["lon"]) < 750, club
    assert ALL_STADIUMS["Carpi"]["city"] == "Modena"                     # its Serie A season was played at the Braglia


def test_the_health_check_names_a_club_with_a_fixture_and_no_ground(monkeypatch, tmp_path):
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(hc, "_season_clubs", lambda: set())
    assert hc.check_stadiums_on_file()["status"] == "OK"                 # nothing served yet
    (tmp_path / "features").mkdir()
    served = tmp_path / "features" / "upcoming_features_serie_a.parquet"

    pd.DataFrame({"home_team": ["Inter", "Atlantide FC"], "away_team": ["Milan", "Napoli"]}).to_parquet(served)
    named = hc.check_stadiums_on_file()
    assert named["status"] == "WARNING" and named["clubs"] == ["Atlantide FC"] and "Atlantide FC" in named["detail"]

    pd.DataFrame({"home_team": ["Inter"], "away_team": ["Milan"]}).to_parquet(served)
    assert hc.check_stadiums_on_file()["status"] == "OK"

    pd.DataFrame({"elsewhere": [1]}).to_parquet(served)                  # a file it cannot read is not a pass
    assert hc.check_stadiums_on_file()["status"] == "WARNING"


def test_a_promoted_club_is_named_from_the_day_the_calendar_lists_it(monkeypatch, tmp_path):
    """The fixture rows look ten days ahead: a club with no ground was named
    ten days before its first match. The season's clubs are on file from the
    first days of August, with no fixture row built yet."""
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(hc, "_season_clubs", lambda: {"Inter", "Milan", "Atlantide FC"})
    named = hc.check_stadiums_on_file()
    assert named["status"] == "WARNING" and named["clubs"] == ["Atlantide FC"]

    # with fixture rows: both lists are asked, a club is named once
    (tmp_path / "features").mkdir()
    pd.DataFrame({"home_team": ["Atlantide FC", "Lemuria"], "away_team": ["Inter", "Milan"]}).to_parquet(
        tmp_path / "features" / "upcoming_features_serie_a.parquet"
    )
    assert hc.check_stadiums_on_file()["clubs"] == ["Atlantide FC", "Lemuria"]

    monkeypatch.setattr(hc, "_season_clubs", lambda: {"Inter", "Milan"})
    (tmp_path / "features" / "upcoming_features_serie_a.parquet").unlink()
    assert hc.check_stadiums_on_file()["status"] == "OK"


def test_a_club_of_the_season_with_no_transfermarkt_id_is_in_the_health_report(monkeypatch):
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "_season_clubs", lambda: {"Inter", "Milan", "Atlantide FC"})
    named = hc.check_transfermarkt_ids_on_file()
    assert named["status"] == "WARNING" and named["clubs"] == ["Atlantide FC"]
    assert "SERIE_A_TEAMS_TM" in named["detail"]

    monkeypatch.setattr(hc, "_season_clubs", lambda: {"Inter", "Milan"})
    assert hc.check_transfermarkt_ids_on_file()["status"] == "OK"
    monkeypatch.setattr(hc, "_season_clubs", lambda: set())
    assert hc.check_transfermarkt_ids_on_file()["status"] == "OK"        # cannot tell yet: other checks own that

    def unreadable():
        raise OSError("no calendar")

    monkeypatch.setattr(hc, "_season_clubs", unreadable)
    assert hc.check_transfermarkt_ids_on_file()["status"] == "WARNING"   # a check that cannot run is not a pass


def test_travel_fatigue_is_blank_when_the_distance_is():
    """It was ``(distance / rest).fillna(0)``: a club with no ground on file had not travelled and was not tired."""
    from features.build import _add_contextual_features

    frame = pd.DataFrame({
        "match_date": pd.to_datetime(["2026-11-21", "2026-11-22", "2026-11-23"]),
        "travel_distance_km": [480.0, np.nan, 0.0],
        "home_rest_days": [6.0, 6.0, 7.0],
        "away_rest_days": [4.0, 4.0, np.nan],
    })
    out = _add_contextual_features(frame)

    assert out.loc[0, "away_travel_fatigue"] == 120.0 and out.loc[0, "home_travel_fatigue"] == 80.0
    assert np.isnan(out.loc[1, "away_travel_fatigue"]) and np.isnan(out.loc[1, "home_travel_fatigue"])
    assert out.loc[2, "home_travel_fatigue"] == 0.0                      # a derby is a measured zero
    assert np.isnan(out.loc[2, "away_travel_fatigue"])                   # rest unknown


def test_a_frame_with_no_weather_archive_gets_no_invented_weather(monkeypatch, tmp_path, caplog):
    """The fallback wrote typical weather by month and city (Rome's for an unknown club) into columns no model reads."""
    import config.settings as settings
    from features.build import _add_weather

    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    frame = pd.DataFrame({"match_id": ["a"], "home_team": ["Atlantide FC"], "match_date": pd.to_datetime(["2026-11-21"])})
    with caplog.at_level("WARNING"):
        out = _add_weather(frame)

    assert list(out.columns) == list(frame.columns)
    assert "No weather archive" in caplog.text
