"""Formation features are read as of each match, from the match record.

The module used to read a lineups file the rebuilt system does not write, save
the empty result, and treat the saved file as loaded: every team was a
4-2-3-1 and every column a constant. Had the file existed the columns would
have leaked (the team's all-time profile and a pairing rate that included the
row's own result). These tests pin the walk that replaced it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features import formation_analysis as FA


def _match(date, home, away, hf, af, hs, as_):
    return {"match_date": pd.Timestamp(date), "home_team": home, "away_team": away,
            "home_formation": hf, "away_formation": af, "home_score": hs, "away_score": as_}


def _record() -> pd.DataFrame:
    rows = []
    shapes = {"Inter": "3-5-2", "Milan": "4-3-3", "Roma": "3-4-2-1", "Lazio": "4-2-3-1"}
    teams = list(shapes)
    day = pd.Timestamp("2026-08-01")
    rng = np.random.default_rng(7)
    for round_no in range(12):
        order = teams[round_no % 4:] + teams[:round_no % 4]
        for home, away in ((order[0], order[1]), (order[2], order[3])):
            rows.append(_match(day, home, away, shapes[home], shapes[away], int(rng.integers(0, 4)), int(rng.integers(0, 3))))
        day += pd.Timedelta(7, unit="D")
    return pd.DataFrame(rows)


def test_a_shape_is_read_off_its_own_string():
    assert FA.formation_lines("3-4-2-1") == (3.0, 1.0), "the fourth most used shape, once filed as a back four"
    assert FA.formation_lines("4-3-3") == (4.0, 3.0) and FA.formation_lines("5-3-2") == (5.0, 2.0)
    for junk in (None, float("nan"), "", "unknown", "4-4", "4-x-2", 442):
        assert FA.clean_formation(junk) is None
        assert all(math.isnan(v) for v in FA.formation_lines(junk))


def test_a_rows_features_come_only_from_matches_before_its_date():
    record = _record()
    full = FA.walk_formations(record)
    cols = list(FA.FEATURE_COLUMNS)
    i = 15                                   # a row in the middle of the record

    # nothing after the row can change it: the truncated record gives the same numbers
    truncated = FA.walk_formations(record.iloc[: i + 1])
    pd.testing.assert_series_equal(full.loc[i, cols].astype(float), truncated.loc[i, cols].astype(float))

    # its own result and its own shapes cannot change it either
    changed = record.copy()
    changed.loc[i, ["home_score", "away_score"]] = [9, 0]
    changed.loc[i, ["home_formation", "away_formation"]] = ["5-4-1", "5-4-1"]
    again = FA.walk_formations(changed)
    pd.testing.assert_series_equal(full.loc[i, cols].astype(float), again.loc[i, cols].astype(float))
    # ...and a match played the same day does not inform it
    twin = i - 1 if record.loc[i - 1, "match_date"] == record.loc[i, "match_date"] else i + 1
    assert record.loc[twin, "match_date"] == record.loc[i, "match_date"]
    changed.loc[twin, ["home_score", "away_score"]] = [0, 9]
    pd.testing.assert_series_equal(full.loc[i, cols].astype(float),
                                   FA.walk_formations(changed).loc[i, cols].astype(float))
    # while the row after that date does see it
    later = record.index[record["match_date"] > record.loc[i, "match_date"]]
    assert not FA.walk_formations(changed).loc[later, cols].astype(float).equals(full.loc[later, cols].astype(float))


def test_the_first_match_knows_nothing_and_says_so():
    walked = FA.walk_formations(_record())
    first = walked.iloc[0]
    assert first[list(FA.FEATURE_COLUMNS)].isna().all(), "no history is NaN, not a default 4-2-3-1 at 45% / 27%"
    assert first["expected_home_formation"] is None


def test_a_fixture_is_served_the_row_it_would_be_trained_on():
    record = _record()
    fixture = _match("2026-12-06", "Inter", "Roma", None, None, np.nan, np.nan)
    frame = pd.concat([record, pd.DataFrame([fixture])], ignore_index=True)
    out = FA.add_formation_features(frame)
    row = out.iloc[-1]

    db = FA.FormationDatabase()
    assert db.build_from_data(record) is True
    served = db.features_for("Inter", "Roma")
    for col in FA.FEATURE_COLUMNS:
        assert row[col] == pytest.approx(served[col], nan_ok=True), col
    assert served["home_formation_defenders"] == 3.0 and served["away_formation_forwards"] == 1.0

    # the shape each side is expected in sits beside the actual one, never in it:
    # a fixture's actual shape stays blank, a played row keeps the one it used
    assert (row["home_expected_formation"], row["away_expected_formation"]) == ("3-5-2", "3-4-2-1")
    assert row["home_formation"] is None and row["away_formation"] is None
    assert list(out["home_formation"].iloc[:-1]) == list(record["home_formation"])
    # so the step can run over its own output and say the same thing
    again = FA.add_formation_features(out)
    pd.testing.assert_frame_equal(again[list(FA.FEATURE_COLUMNS)], out[list(FA.FEATURE_COLUMNS)])
    # and the fixture changed nothing: the database after it is the database before it
    after = FA.FormationDatabase()
    FA.walk_formations(frame, after)
    assert after.matchup_matrix.total == db.matchup_matrix.total
    assert after.get_profile("Inter").history == db.get_profile("Inter").history

    card = db.get_matchup_advantage("Inter", "Roma")
    assert card["home_formation"] == "3-5-2" and card["away_formation"] == "3-4-2-1"
    assert card["confidence"] in ("low", "medium", "high") and card["matches"] == served["formation_matchup_n"]


def test_a_pairing_is_shrunk_toward_the_league_rate_so_far():
    matrix = FA.FormationMatchupMatrix()
    assert math.isnan(matrix.get_matchup_stats("4-3-3", "3-5-2")["home_win_rate"]), "before the first match"
    for _ in range(40):
        matrix.add("4-4-2", "4-4-2", 1, 1)                    # the league so far: all draws
    never_met = matrix.get_matchup_stats("4-3-3", "3-5-2")
    assert never_met["matches"] == 0 and never_met["home_win_rate"] == 0.0 and never_met["draw_rate"] == 1.0
    assert never_met["advantage"] == 0.0

    matrix.add("4-3-3", "3-5-2", 2, 0)
    matrix.add("4-3-3", "3-5-2", 3, 1)
    base_home, _ = matrix.base_rates()
    two_from_two = matrix.get_matchup_stats("4-3-3", "3-5-2")
    assert two_from_two["matches"] == 2
    assert two_from_two["home_win_rate"] == pytest.approx((2 + FA.PRIOR_MATCHES * base_home) / (2 + FA.PRIOR_MATCHES))
    assert two_from_two["home_win_rate"] < 0.2, "two wins from two is not a 100% home-win pairing"
    assert matrix.get_matchup_stats(None, "3-5-2")["matches"] == 0


def test_flexibility_and_recent_change_need_history():
    profile = FA.TeamFormationProfile("Como")
    assert math.isnan(profile.formation_flexibility) and math.isnan(profile.formation_changed_recently)
    for shape in ["4-2-3-1"] * 5:
        profile.add(shape)
    assert profile.formation_flexibility == 0.0 and profile.formation_changed_recently == 0.0
    profile.add("3-4-2-1")
    assert 0 < profile.formation_flexibility < 1 and profile.formation_changed_recently == 1.0
    assert profile.recent_formation == "3-4-2-1" and profile.preferred_formation == "4-2-3-1"
    for _ in range(FA.HISTORY_MATCHES):
        profile.add("3-4-2-1")
    assert profile.formation_counts == {"3-4-2-1": FA.HISTORY_MATCHES}, "only the last season of matches counts"


def test_the_database_is_rebuilt_from_the_record_never_loaded_from_a_saved_copy(tmp_path, monkeypatch):
    assert not hasattr(FA.FormationDatabase, "load") and not hasattr(FA.FormationDatabase, "save")
    monkeypatch.setattr(FA, "parsed_path", lambda name: tmp_path / f"{name}.parquet")
    assert FA.FormationDatabase().build_from_data() is False, "no record on disk: not available, and nothing is written"
    assert list(tmp_path.iterdir()) == []
    _record().to_parquet(tmp_path / "matches.parquet")
    db = FA.FormationDatabase()
    assert db.build_from_data() is True and db.get_profile("Lazio").recent_formation == "4-2-3-1"
