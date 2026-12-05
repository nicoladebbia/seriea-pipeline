"""The manager columns say what their names say, as of the row's own day.

Rewritten 2026-12-05 with their source (``tests/test_manager_history.py``). Each
test is a thing the old version got wrong on the real record:

* the head-to-head was computed at the first meeting of a pair and reused for
  every later one (the count never passed 3 in twenty seasons; Allegri and
  Gasperini had met 25 times), and "never met" read as a 0.0 win rate;
* a club coming back into the record restarted every count, so a promoted
  club's manager of three years was "new" and "changed".

No test here touches the network or the repo's ``data/``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config.managers as cm
from features.manager import MANAGER_COLUMNS, add_manager_features

# (team, manager, appointed, left)
HISTORY = [
    ("Alfa", "Aldo Primo", "2019-06-10", "2021-10-04"),
    ("Alfa", "Ugo Standin", "2021-03-01", "2021-03-20"),  # on the bench through a ban of Primo's
    ("Alfa", "Bruno Secondo", "2021-10-05", None),
    ("Beta", "Carlo Terzo", "2018-07-01", None),
    ("Gamma", "Dino Quarto", "2018-06-20", None),  # promoted for 2021-22 under the same man
    ("Delta", "Ezio Quinto", "2021-06-15", None),  # promoted for 2021-22, appointed that summer
    ("Delta", "Élio Sesto", "2019-07-01", "2021-05-30"),
    ("Epsilon", "Franco Settimo", "2021-04-03", "2021-06-30"),  # caretaker to the end of the season...
    ("Epsilon", "Franco Settimo", "2021-07-08", None),  # ...then appointed, no league match in between
]


@pytest.fixture(autouse=True)
def history(tmp_path, monkeypatch):
    path = tmp_path / "manager_history_serie_a.parquet"
    pd.DataFrame(HISTORY, columns=["team", "manager", "start_date", "end_date"]).to_parquet(path)
    monkeypatch.setattr(cm, "manager_history_file", lambda league="serie_a": path)
    return path


def _frame(rows: list[tuple]) -> pd.DataFrame:
    """(date, season, home, away, home goals, away goals); managers from the history."""
    df = pd.DataFrame(rows, columns=["match_date", "season", "home_team", "away_team", "home_score", "away_score"])
    df["match_date"] = pd.to_datetime(df["match_date"])
    return cm.backfill_managers(df)


def _col(out: pd.DataFrame, name: str) -> list:
    return [None if pd.isna(v) else float(v) for v in out[name]]


def test_the_head_to_head_is_counted_at_every_meeting_not_at_the_first():
    out = add_manager_features(
        _frame(
            [
                ("2020-09-20", "2020-2021", "Alfa", "Beta", 2, 0),  # Primo beats Terzo
                ("2021-01-24", "2020-2021", "Beta", "Alfa", 1, 1),
                ("2021-08-22", "2021-2022", "Alfa", "Beta", 0, 3),  # Terzo wins
                ("2021-09-26", "2021-2022", "Beta", "Alfa", 0, 1),  # Primo wins away
                ("2022-02-06", "2021-2022", "Alfa", "Beta", 1, 0),  # Secondo's first meeting with Terzo
            ]
        )
    )
    assert _col(out, "manager_h2h_matches") == [0, 1, 2, 3, 0]
    # the share won by TODAY's home manager, whichever way round the earlier meetings were
    assert _col(out, "manager_h2h_home_winrate") == [None, 0.0, 0.5, pytest.approx(1 / 3), None]


def test_never_met_is_blank_not_a_win_rate_of_zero():
    out = add_manager_features(_frame([("2020-09-20", "2020-2021", "Alfa", "Beta", 2, 0)]))
    assert out.loc[0, "manager_h2h_matches"] == 0 and pd.isna(out.loc[0, "manager_h2h_home_winrate"])


def test_an_unplayed_fixture_is_not_a_meeting():
    out = add_manager_features(
        _frame(
            [
                ("2020-09-20", "2020-2021", "Alfa", "Beta", 2, 0),
                ("2021-01-24", "2020-2021", "Beta", "Alfa", np.nan, np.nan),  # served: not played yet
                ("2021-02-07", "2020-2021", "Alfa", "Beta", np.nan, np.nan),  # the round after it
            ]
        )
    )
    assert _col(out, "manager_h2h_matches") == [0, 1, 1]
    assert _col(out, "manager_h2h_home_winrate") == [None, 0.0, 1.0]
    assert _col(out, "home_manager_tenure") == [1, 2, 3]  # Alfa home, Beta home, Alfa home
    assert _col(out, "away_manager_tenure") == [1, 2, 3]


def test_a_change_of_manager_in_season_and_the_days_since():
    out = add_manager_features(
        _frame(
            [
                ("2021-08-22", "2021-2022", "Alfa", "Beta", 1, 0),
                ("2021-09-26", "2021-2022", "Alfa", "Gamma", 0, 2),
                ("2021-10-17", "2021-2022", "Alfa", "Beta", 1, 1),  # Secondo, appointed on the 5th
                ("2021-10-24", "2021-2022", "Alfa", "Gamma", 1, 1),
                ("2021-10-31", "2021-2022", "Alfa", "Beta", 1, 1),
                ("2021-11-07", "2021-2022", "Alfa", "Gamma", 1, 1),
            ]
        )
    )
    assert list(out["home_manager"]) == ["Aldo Primo"] * 2 + ["Bruno Secondo"] * 4
    assert _col(out, "home_manager_tenure") == [1, 2, 1, 2, 3, 4]
    assert _col(out, "home_manager_changed") == [None, 0, 1, 0, 0, 0]  # the record's first row: not known
    assert _col(out, "home_manager_is_new") == [None, None, 1, 1, 1, 0]
    assert _col(out, "home_manager_days") == [804, 839, 12, 19, 26, 33]


def test_a_promoted_clubs_manager_of_three_years_is_not_new():
    out = add_manager_features(
        _frame(
            [
                ("2021-05-23", "2020-2021", "Alfa", "Beta", 1, 0),  # last season ends; Gamma and Delta were not in it
                ("2021-08-22", "2021-2022", "Gamma", "Alfa", 1, 0),
                ("2021-08-22", "2021-2022", "Delta", "Beta", 1, 0),
                ("2021-08-29", "2021-2022", "Alfa", "Gamma", 1, 0),
                ("2021-08-29", "2021-2022", "Beta", "Delta", 1, 0),
            ]
        )
    ).set_index("home_team")
    # Quarto has had Gamma since 2018: first row in the record, nothing changed
    assert out.loc["Gamma", ["home_manager_changed", "home_manager_is_new", "home_manager_tenure"]].tolist() == [
        0,
        0,
        1,
    ]
    assert out.loc["Gamma", "home_manager_days"] == (pd.Timestamp("2021-08-22") - pd.Timestamp("2018-06-20")).days
    # Quinto was appointed after last season's final day: a new man, and Delta is promoted too
    assert out.loc["Delta", ["home_manager_changed", "home_manager_is_new", "home_manager_tenure"]].tolist() == [
        1,
        1,
        1,
    ]
    # the week after, away: Quarto is still not new, Quinto still is (his second match)
    by_match = out.reset_index().set_index(["home_team", "away_team"])
    assert by_match.loc[("Alfa", "Gamma"), ["away_manager_is_new", "away_manager_tenure"]].tolist() == [0, 2]
    assert by_match.loc[("Beta", "Delta"), ["away_manager_is_new", "away_manager_tenure"]].tolist() == [1, 2]


def test_a_club_seen_last_season_is_compared_with_its_last_match_whatever_the_appointment_date():
    """Alfa finished 2020-21 under Primo and he is still there in August: no change,
    though the record's previous match day is months back."""
    out = add_manager_features(
        _frame(
            [
                ("2021-05-23", "2020-2021", "Alfa", "Beta", 1, 0),
                ("2021-08-22", "2021-2022", "Alfa", "Beta", 1, 0),
            ]
        )
    )
    assert _col(out, "home_manager_changed") == [None, 0] and _col(out, "home_manager_tenure") == [1, 2]


def test_the_same_man_under_a_new_appointment_is_not_a_change_of_manager():
    """Inzaghi at Lazio, 2016: caretaker through the spring, appointed manager
    in July. The appointment date moved, the bench did not: the row was flagged
    "changed" and "new" (found in review, 2026-12-05)."""
    out = add_manager_features(
        _frame(
            [
                ("2021-05-16", "2020-2021", "Epsilon", "Beta", 1, 0),
                ("2021-05-23", "2020-2021", "Beta", "Epsilon", 0, 0),
                ("2021-08-22", "2021-2022", "Epsilon", "Beta", 2, 1),  # first match after the appointment
                ("2021-08-29", "2021-2022", "Beta", "Epsilon", 1, 1),
            ]
        )
    )
    epsilon = ["home", "away", "home", "away"]
    changed = [_col(out, f"{side}_manager_changed")[i] for i, side in enumerate(epsilon)]
    is_new = [_col(out, f"{side}_manager_is_new")[i] for i, side in enumerate(epsilon)]
    tenure = [_col(out, f"{side}_manager_tenure")[i] for i, side in enumerate(epsilon)]
    days = [_col(out, f"{side}_manager_days")[i] for i, side in enumerate(epsilon)]
    assert changed[1:] == [0.0, 0.0, 0.0]            # the first row has no earlier match to compare with
    assert is_new[2:] == [0.0, 0.0]                  # a spell that began with no change is not a new man's
    assert tenure == [1.0, 2.0, 1.0, 2.0]            # the count is per appointment and says so
    assert days == [43.0, 50.0, 45.0, 52.0]          # days since THIS appointment


def test_a_stand_in_does_not_restart_the_managers_count():
    out = add_manager_features(
        _frame(
            [
                ("2021-02-14", "2020-2021", "Alfa", "Beta", 1, 0),
                ("2021-02-21", "2020-2021", "Alfa", "Gamma", 1, 0),
                ("2021-03-07", "2020-2021", "Alfa", "Beta", 1, 0),  # Standin on the bench
                ("2021-03-14", "2020-2021", "Alfa", "Gamma", 1, 0),
                ("2021-04-04", "2020-2021", "Alfa", "Beta", 1, 0),  # Primo back
            ]
        )
    )
    assert list(out["home_manager"]) == ["Aldo Primo", "Aldo Primo", "Ugo Standin", "Ugo Standin", "Aldo Primo"]
    assert _col(out, "home_manager_tenure") == [1, 2, 1, 2, 3]
    assert _col(out, "home_manager_changed") == [None, 0, 1, 0, 1]  # the bench did change, both times
    assert _col(out, "home_manager_is_new")[-1] is None  # his spell began before the record


def test_nobody_on_file_is_blank_in_every_column_and_one_spelling_is_one_man():
    frame = _frame(
        [
            ("2020-09-20", "2020-2021", "Atlantis", "Delta", 2, 0),  # no manager on file; Sesto has Delta
            ("2021-01-24", "2020-2021", "Delta", "Beta", 1, 1),
        ]
    )
    assert list(frame["home_manager"]) == [None, "Elio Sesto"]
    frame.loc[1, "home_manager"] = "Élio Sesto"  # a row that came with its own spelling
    out = add_manager_features(frame)
    home = [c for c in MANAGER_COLUMNS if c.startswith("home_")]
    assert out.loc[0, home].isna().all() and pd.isna(out.loc[0, "manager_h2h_matches"])
    assert out.loc[0, "away_manager_tenure"] == 1 and out.loc[1, "home_manager_tenure"] == 2
    assert out.loc[1, "home_manager_days"] == (pd.Timestamp("2021-01-24") - pd.Timestamp("2019-07-01")).days


def test_the_frame_comes_back_in_date_order_with_floats_and_no_scratch_column():
    out = add_manager_features(
        _frame(
            [
                ("2021-01-24", "2020-2021", "Beta", "Alfa", 1, 1),
                ("2020-09-20", "2020-2021", "Alfa", "Beta", 2, 0),
            ]
        )
    )
    assert list(out["home_team"]) == ["Alfa", "Beta"] and "_date" not in out.columns
    assert all(out[c].dtype == "float64" for c in MANAGER_COLUMNS)


def test_a_frame_with_no_season_column_compares_each_row_with_the_clubs_last():
    frame = _frame(
        [
            ("2021-09-26", "2021-2022", "Alfa", "Beta", 0, 2),
            ("2021-10-17", "2021-2022", "Alfa", "Beta", 1, 1),
        ]
    ).drop(columns=["season"])
    out = add_manager_features(frame)
    assert _col(out, "home_manager_changed") == [None, 1] and _col(out, "away_manager_changed") == [None, 0]


def test_a_blank_is_trained_as_the_median_where_zero_would_be_a_claim():
    """0 days is "appointed today" and 0.0 is "lost every meeting": the imputer
    (and so the engine, which serves a blank as the trainer wrote it) uses the
    fit rows' median for those two and 0 for the counts and flags."""
    from ml.data import _smart_impute, blank_fill_values

    cols = [
        "home_manager_days",
        "manager_h2h_home_winrate",
        "home_manager_tenure",
        "manager_h2h_matches",
        "away_manager_is_new",
    ]
    df = pd.DataFrame(
        {
            "home_manager_days": [100.0, 300.0, 500.0, np.nan],
            "manager_h2h_home_winrate": [0.2, 0.4, 0.9, np.nan],
            "home_manager_tenure": [3.0, 9.0, 30.0, np.nan],
            "manager_h2h_matches": [1.0, 2.0, 5.0, np.nan],
            "away_manager_is_new": [1.0, 1.0, 1.0, np.nan],
        }
    )
    assert _smart_impute(df, cols).iloc[-1].tolist() == [300.0, 0.4, 0.0, 0.0, 0.0]
    assert blank_fill_values(df, cols) == {
        "home_manager_days": 300.0,
        "manager_h2h_home_winrate": 0.4,
        "home_manager_tenure": 0.0,
        "manager_h2h_matches": 0.0,
        "away_manager_is_new": 0.0,
    }
