"""Shot-based rolling features must exist on the rows that get SERVED.

Both modules roll over team-match rows built from the shots themselves, so an
unplayed fixture (no shots) had no row to roll onto: 64 columns filled for
every played match of the season came back NaN on the upcoming frame
(2026-12-05: 5 of the 1X2 model's 39 inputs, 9 of O/U 2.5's 47).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features import shot_level_xg as SL
from features import situational_xg as SX

STATS = ["shot_xg_mean", "shot_dist_mean", "openplay_xg", "setpiece_xg", "counter_xg", "penalty_xg",
         "bigchance_rate", "close_rate"]


def _frame():
    """Alfa host Beta six times (played), then twice more (not played yet)."""
    rows = []
    for i in range(8):
        played = i < 6
        rows.append({
            "match_id": f"2026-10-{i + 1:02d}_Alfa_Beta", "home_team": "Alfa", "away_team": "Beta",
            "match_date": pd.Timestamp("2026-10-01") + pd.Timedelta(i, "D"), "season": "2026-2027",
            "league": "serie_a", "home_score": 1.0 if played else np.nan, "away_score": 0.0 if played else np.nan,
        })
    return pd.DataFrame(rows)


def _team_rows(frame, stat_cols, value):
    """One home and one away stat row per PLAYED match: `value(i, is_home)`."""
    out = []
    for i, m in enumerate(frame[frame["home_score"].notna()].itertuples()):
        for is_home in (True, False):
            row = {"match_id": m.match_id, "home_team": m.home_team, "away_team": m.away_team,
                   "match_date": m.match_date, "season": m.season, "league": m.league, "is_home": is_home,
                   "team": m.home_team if is_home else m.away_team,
                   "opponent": m.away_team if is_home else m.home_team}
            row.update({c: value(i, is_home) for c in stat_cols})
            out.append(row)
    return pd.DataFrame(out)


def test_only_unplayed_uncovered_matches_get_placeholder_rows():
    frame = _frame()
    covered = set(frame["match_id"][:6])
    got = SL.fixture_team_rows(frame, covered)
    assert sorted(got["match_id"].unique()) == sorted(frame["match_id"][6:])
    assert len(got) == 4 and set(got["team"]) == {"Alfa", "Beta"}
    # a PLAYED match the shot data does not cover stays without a row: its NaN is the truth
    assert SL.fixture_team_rows(frame, set(frame["match_id"][:5]))["match_id"].nunique() == 2
    assert SL.fixture_team_rows(frame.drop(columns=["home_score"]), covered).empty


def test_a_fixture_gets_its_teams_last_matches_and_had_nothing_before():
    frame = _frame()
    played = _team_rows(frame, STATS, lambda i, is_home: float(i + 1) if is_home else 10.0)
    fixture_ids = list(frame["match_id"][6:])

    before = SL._pivot_home_away(SL._rolling_per_team(played))
    assert not set(fixture_ids) & set(before["match_id"]), "precondition: the fixtures had no row at all"

    rows = pd.concat([played, SL.fixture_team_rows(frame, set(played["match_id"])).drop(columns=["opponent"])],
                     ignore_index=True)
    after = SL._pivot_home_away(SL._rolling_per_team(rows)).set_index("match_id")
    first, second = after.loc[fixture_ids[0]], after.loc[fixture_ids[1]]
    # Alfa's home values were 1..6: the last five average 4.0, the last six... there are only six
    assert first["home_shot_openplay_xg_roll_5"] == pytest.approx(4.0)
    assert first["home_shot_openplay_xg_roll_10"] == pytest.approx(3.5)
    assert first["away_shot_openplay_xg_roll_5"] == pytest.approx(10.0)
    # the second fixture's window holds the first one's empty row: it is skipped, not counted as zero
    assert second["home_shot_openplay_xg_roll_5"] == pytest.approx(4.5)
    # and the played rows are exactly what they were
    pd.testing.assert_frame_equal(after.loc[before["match_id"]].reset_index(), before, check_like=True)


def test_situational_shares_reach_the_fixture_row_too():
    frame = _frame()
    cols = ["total_xg", "openplay_xg", "setpiece_xg", "counter_xg", "penalty_xg",
            "conceded_total_xg", "conceded_openplay_xg", "conceded_setpiece_xg", "conceded_counter_xg",
            "conceded_penalty_xg"]
    played = _team_rows(frame, cols, lambda i, is_home: 1.0)
    played["total_xg"] = 4.0            # four situations at 1.0 each: every share is a quarter
    played["conceded_total_xg"] = 4.0
    rows = pd.concat([played, SL.fixture_team_rows(frame, set(played["match_id"]))], ignore_index=True)
    out = SX._pivot_home_away(SX._rolling_team_shares(rows)).set_index("match_id")
    fixture = out.loc[frame["match_id"].iloc[6]]
    share_cols = [c for c in out.columns if "xg_share_" in c or "xg_conceded_share_" in c]
    assert share_cols and fixture[share_cols].notna().all()
    assert fixture["home_xg_share_setpiece_roll_5"] == pytest.approx(0.25)
    assert fixture["away_xg_conceded_share_counter_roll_10"] == pytest.approx(0.25)
