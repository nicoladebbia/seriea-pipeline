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

from features.venue import add_venue_features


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
