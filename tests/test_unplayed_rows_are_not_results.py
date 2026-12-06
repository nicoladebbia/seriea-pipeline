"""An unplayed fixture row is not a result.

The served frame looks two rounds ahead, so a club has two fixture rows in it and
the second one has the first (no score yet) in its history. Found 2026-12-04 by
rebuilding the second round without the first in the frame: the streak loop
counted the unplayed match as a 0-0 nobody won (every streak reset, one clean
sheet more, one match of form points fewer), the momentum gradient and the draw
tendency of the next row came out blank, and a rolling clean-sheet rate read it
as a match with a goal conceded. O/U 1.5 reads `home_winless_run`,
`away_clean_sheet_streak` and `away_unbeaten_run`; O/U 2.5 reads
`home_form_points_3`.

Each test builds one club's history twice, with and without an unplayed row
before the fixture in question, and asks for the same numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from features.base import build_team_match_log
from features.build import _add_league_draw_features
from features.derived import _add_momentum_sequences
from features.enhanced_momentum import add_momentum_features
from features.league_position import add_league_position_features

# Roma's eight played matches (scored, conceded), oldest first, then fixtures
PLAYED = [(2, 0), (1, 1), (3, 1), (0, 1), (2, 2), (1, 0), (4, 0), (1, 0)]
OPPONENTS = ["Lazio", "Milan", "Inter", "Napoli", "Genoa", "Parma", "Lecce", "Como"]


def _matches(fixtures: int) -> pd.DataFrame:
    """Roma at home eight times, then `fixtures` unplayed home matches."""
    rows: list[tuple[str, str, str, float, float]] = []
    for i, ((gs, gc), opp) in enumerate(zip(PLAYED, OPPONENTS, strict=True)):
        rows.append((f"2026-09-{1 + 3 * i:02d}", "Roma", opp, gs, gc))
    for k in range(fixtures):
        rows.append((f"2026-10-{1 + 7 * k:02d}", "Roma", OPPONENTS[k], np.nan, np.nan))
    df = pd.DataFrame(rows, columns=["match_date", "home_team", "away_team", "home_score", "away_score"])
    df["match_date"] = pd.to_datetime(df["match_date"])
    df["season"] = "2026-2027"
    df["league"] = "serie_a"
    df["match_id"] = df["match_date"].dt.strftime("%Y-%m-%d") + "_" + df["home_team"] + "_" + df["away_team"]
    df["home_xg"] = np.nan
    df["away_xg"] = np.nan
    return df


def _roma_last_row(frame: pd.DataFrame) -> pd.Series:
    roma = frame[frame["team"] == "Roma"].sort_values("match_date")
    return roma.iloc[-1]


def test_an_unplayed_match_is_no_clean_sheet_and_no_goal_conceded():
    log = build_team_match_log(_matches(fixtures=1))
    roma = log[log["team"] == "Roma"].sort_values("match_date")
    assert np.isnan(roma["clean_sheet"].iloc[-1])
    # played rows are what they were: 0-conceded matches are 1, the rest 0
    assert roma["clean_sheet"].iloc[:-1].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def test_streaks_and_form_points_read_the_matches_played():
    one = _roma_last_row(add_momentum_features(build_team_match_log(_matches(fixtures=1))))
    two = _roma_last_row(add_momentum_features(build_team_match_log(_matches(fixtures=2))))
    # after W D W L D W W W: three wins running, six unbeaten, three clean sheets
    assert one["win_streak"] == 3
    assert one["unbeaten_run"] == 4
    assert one["winless_run"] == 0
    assert one["scoring_streak"] == 4
    assert one["clean_sheet_streak"] == 3
    assert one["form_points_3"] == 9
    assert one["form_points_5"] == 10
    for col in (
        "win_streak",
        "unbeaten_run",
        "winless_run",
        "loss_streak",
        "scoring_streak",
        "clean_sheet_streak",
        "form_points_3",
        "form_points_5",
    ):
        assert two[col] == one[col], col


def test_momentum_sequences_read_the_matches_played():
    one = _roma_last_row(_add_momentum_sequences(build_team_match_log(_matches(fixtures=1))))
    two = _roma_last_row(_add_momentum_sequences(build_team_match_log(_matches(fixtures=2))))
    points = [3, 1, 3, 0, 1, 3, 3, 3]
    assert one["momentum_gradient"] == np.polyfit(range(5), points[-5:], 1)[0]
    assert one["last3_vs_prev3"] == sum(points[-3:]) - sum(points[-6:-3])
    for col in ("momentum_gradient", "ewma_form", "last3_vs_prev3"):
        assert not np.isnan(two[col]), col
        assert two[col] == one[col], col


def test_momentum_sequences_of_played_rows_are_what_they_were():
    """The same numbers the shift(1)-then-roll form gave on a history with no
    unplayed row in it: a gradient needs five results, the EWMA three."""
    log = build_team_match_log(_matches(fixtures=0))
    out = _add_momentum_sequences(log.copy())
    roma = out[out["team"] == "Roma"].sort_values("match_date").reset_index(drop=True)
    pts = roma["points"].shift(1)
    old_gradient = pts.rolling(5, min_periods=3).apply(
        lambda w: np.polyfit(range(len(w)), w, 1)[0] if len(w) >= 3 and not w.isna().any() else np.nan, raw=False
    )
    old_ewma = pts.ewm(alpha=0.3, min_periods=3).mean()
    old_accel = pts.rolling(3, min_periods=2).sum() - pts.shift(3).rolling(3, min_periods=2).sum()
    np.testing.assert_allclose(roma["momentum_gradient"], old_gradient, equal_nan=True)
    np.testing.assert_allclose(roma["ewma_form"], old_ewma, equal_nan=True)
    np.testing.assert_allclose(roma["last3_vs_prev3"], old_accel, equal_nan=True)


def test_draw_tendency_reads_the_matches_played():
    one = _add_league_draw_features(_matches(fixtures=1)).sort_values("match_date").iloc[-1]
    two = _add_league_draw_features(_matches(fixtures=2)).sort_values("match_date").iloc[-1]
    assert one["home_draw_tendency_10"] == 2 / 8
    assert one["home_draw_tendency_5"] == 1 / 5
    assert two["home_draw_tendency_10"] == one["home_draw_tendency_10"]
    assert two["home_draw_tendency_5"] == one["home_draw_tendency_5"]


def _league(fixtures: int) -> pd.DataFrame:
    """Four clubs, six played rounds, then `fixtures` unplayed Roma v Lazio rows."""
    rounds = [
        [("Roma", "Lazio", 1, 0), ("Milan", "Inter", 2, 0)],
        [("Lazio", "Milan", 3, 0), ("Inter", "Roma", 2, 0)],
        [("Roma", "Milan", 0, 1), ("Lazio", "Inter", 1, 1)],
        [("Lazio", "Roma", 0, 2), ("Inter", "Milan", 1, 0)],
        [("Milan", "Lazio", 0, 0), ("Roma", "Inter", 3, 0)],
        [("Milan", "Roma", 0, 1), ("Inter", "Lazio", 0, 2)],
    ]
    rows: list[tuple[str, str, str, float, float]] = []
    for r, games in enumerate(rounds):
        for home, away, hs, as_ in games:
            rows.append((f"2026-09-{1 + 4 * r:02d}", home, away, hs, as_))
    for k in range(fixtures):
        rows.append((f"2026-10-{1 + 7 * k:02d}", "Roma", "Lazio", np.nan, np.nan))
    df = pd.DataFrame(rows, columns=["match_date", "home_team", "away_team", "home_score", "away_score"])
    df["match_date"] = pd.to_datetime(df["match_date"])
    df["season"] = "2026-2027"
    df["league"] = "serie_a"
    return df


def test_position_momentum_counts_the_matches_played():
    one = add_league_position_features(_league(fixtures=1)).sort_values("match_date").iloc[-1]
    two = add_league_position_features(_league(fixtures=2)).sort_values("match_date").iloc[-1]
    assert not np.isnan(one["home_position_momentum"])
    assert two["home_position_momentum"] == one["home_position_momentum"]
    assert two["away_position_momentum"] == one["away_position_momentum"]


def test_season_yellows_count_what_was_shown_before_the_match_and_nothing_for_a_fixture():
    """``home_total_yellows`` / ``away_total_yellows``: a match's own cards are
    not in its row, a fixture with no cards yet adds none to the next row, and
    the count restarts with the season."""
    from features.suspensions import compute_suspension_features

    rows = [
        # date, season, home, away, home yellows, away yellows
        ("2026-05-20", "2025-2026", "Roma", "Lazio", 4, 5),
        ("2026-09-01", "2026-2027", "Roma", "Lazio", 2, 3),
        ("2026-09-08", "2026-2027", "Milan", "Roma", 1, 4),
        ("2026-09-15", "2026-2027", "Roma", "Inter", np.nan, np.nan),   # not played yet
        ("2026-09-22", "2026-2027", "Lazio", "Roma", np.nan, np.nan),   # the round after
    ]
    df = pd.DataFrame(rows, columns=["match_date", "season", "home_team", "away_team",
                                     "home_yellow_cards", "away_yellow_cards"])
    out = compute_suspension_features(df.sample(frac=1.0, random_state=3))      # any row order in
    assert list(out["match_date"]) == [r[0] for r in rows]                       # date order out
    assert list(out["home_total_yellows"]) == [0, 0, 0, 6, 3]
    assert list(out["away_total_yellows"]) == [0, 0, 2, 0, 6]
    assert "_date" not in out.columns and len(out.columns) == len(df.columns) + 2
    # no card columns in the frame: returned as it came
    bare = df.drop(columns=["home_yellow_cards", "away_yellow_cards"])
    assert compute_suspension_features(bare) is bare
