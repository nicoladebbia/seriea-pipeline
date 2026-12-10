"""The league table a match row reads is the table as the match's DAY began.

Until 2026-12-04 the table moved one row at a time: a match read the results
of whichever matches of its own day sat above it in the frame. The training
row of a Sunday 18:00 match knew the 15:00 scores, the row served that morning
did not, and an unstable sort changed the order inside a day (and with it the
positions) from one build to the next. A blind rebuild of two played
matchweeks is what showed it: ``away_position_momentum`` moved on a match none
of whose inputs had changed. Ties were broken by which club the frame happened
to mention first, the points gaps to 4th and 18th were a straight line through
the two sides' own positions, and "momentum over five matches" counted five
matches on the same side of the fixture, across seasons.
"""

import numpy as np
import pandas as pd
import pytest

from features.build import _add_league_position_context
from features.league_position import (
    CL_PLACE,
    MOMENTUM_MATCHES,
    RELEGATION_PLACE,
    _compute_standings,
    add_league_position_features,
)

CLUBS = [f"C{i:02d}" for i in range(20)]


def _season(season: str, start: str, rounds: int, seed: int) -> pd.DataFrame:
    """A round-robin slice: ten matches a round, five on each of two days, scores from a seeded draw."""
    rng = np.random.default_rng(seed)
    order = list(CLUBS)
    rows = []
    day = pd.Timestamp(start)
    for rnd in range(rounds):
        pairs = [(order[i], order[-1 - i]) for i in range(10)]
        for k, (a, b) in enumerate(pairs):
            home, away = (a, b) if (rnd + k) % 2 == 0 else (b, a)
            date = day + pd.Timedelta(0 if k < 5 else 1, unit="D")
            rows.append(
                {
                    "match_id": f"{date.date()}_{home}_{away}",
                    "season": season,
                    "league": "serie_a",
                    "match_date": date,
                    "matchweek": rnd + 1,
                    "home_team": home,
                    "away_team": away,
                    "home_score": float(rng.integers(0, 4)),
                    "away_score": float(rng.integers(0, 4)),
                }
            )
        order = [order[0]] + [order[-1]] + order[1:-1]
        day += pd.Timedelta(7, unit="D")
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.concat(
        [_season("2024-2025", "2024-08-17", 12, seed=1), _season("2025-2026", "2025-08-16", 8, seed=2)],
        ignore_index=True,
    )


def _reference(df: pd.DataFrame) -> pd.DataFrame:
    """Slow and obvious: for every row, the table of the season's finished matches dated BEFORE it."""
    out = []
    for _, r in df.iterrows():
        season = df[df["season"] == r["season"]]
        clubs = sorted(set(season["home_team"]) | set(season["away_team"]))
        table = {c: {"points": 0, "gd": 0, "gf": 0, "played": 0} for c in clubs}
        earlier = season[
            (season["match_date"].dt.normalize() < r["match_date"].normalize()) & season["home_score"].notna()
        ]
        for _, e in earlier.iterrows():
            hs, as_ = int(e["home_score"]), int(e["away_score"])
            for club, scored, conceded in ((e["home_team"], hs, as_), (e["away_team"], as_, hs)):
                line = table[club]
                line["gf"] += scored
                line["gd"] += scored - conceded
                line["played"] += 1
                line["points"] += 3 if scored > conceded else (1 if scored == conceded else 0)
        ranked = sorted(clubs, key=lambda c: (-table[c]["points"], -table[c]["gd"], -table[c]["gf"], c))
        place = {c: i + 1 for i, c in enumerate(ranked)}
        anyone = any(line["played"] for line in table.values())
        at = {p: (float(table[ranked[p - 1]]["points"]) if anyone else np.nan) for p in (CL_PLACE, RELEGATION_PLACE)}
        row = {"match_id": r["match_id"]}
        for prefix in ("home", "away"):
            club = r[f"{prefix}_team"]
            row[f"{prefix}_league_pos"] = float(place[club]) if table[club]["played"] else np.nan
            row[f"{prefix}_league_points"] = float(table[club]["points"])
            row[f"{prefix}_league_gd"] = float(table[club]["gd"])
            row[f"{prefix}_points_to_cl_zone"] = table[club]["points"] - at[CL_PLACE]
            row[f"{prefix}_points_to_relegation"] = table[club]["points"] - at[RELEGATION_PLACE]
        out.append(row)
    return pd.DataFrame(out).set_index("match_id")


def _by_match(df: pd.DataFrame) -> pd.DataFrame:
    return add_league_position_features(df).set_index("match_id").sort_index()


def test_every_row_reads_the_table_of_the_matches_dated_before_it(frame):
    got = _by_match(frame)
    want = _reference(frame).sort_index()

    for col in want.columns:
        assert np.allclose(got[col].to_numpy(dtype=float), want[col].to_numpy(dtype=float), equal_nan=True), col
    # the fixture is not empty of the cases that matter
    assert got["home_league_pos"].notna().sum() == len(frame) - 20      # all but each season's first round
    assert (got["home_points_to_relegation"] > 0).any() and (got["home_points_to_cl_zone"] < 0).any()


def test_a_match_does_not_read_a_result_of_its_own_day():
    """Two matches on one date: neither sees the other, whichever is listed first."""
    base = pd.DataFrame(
        [
            {
                "match_id": "d1_A_B",
                "match_date": "2025-08-16",
                "home_team": "A",
                "away_team": "B",
                "home_score": 1.0,
                "away_score": 0.0,
            },
            {
                "match_id": "d1_C_D",
                "match_date": "2025-08-16",
                "home_team": "C",
                "away_team": "D",
                "home_score": 2.0,
                "away_score": 2.0,
            },
            {
                "match_id": "d2_A_C",
                "match_date": "2025-08-23 15:00",
                "home_team": "A",
                "away_team": "C",
                "home_score": 3.0,
                "away_score": 0.0,
            },
            {
                "match_id": "d2_B_D",
                "match_date": "2025-08-23 18:00",
                "home_team": "B",
                "away_team": "D",
                "home_score": 0.0,
                "away_score": 1.0,
            },
        ]
    ).assign(season="2025-2026", league="serie_a")

    got = _by_match(base)

    # 18:00 on the 23rd: A has 3 points from the 16th, not the 6 it had by 17:00
    late = got.loc["d2_B_D"]
    assert late["home_league_points"] == 0 and late["away_league_points"] == 1
    assert late["home_league_pos"] == 4  # B: 0 points, behind C and D (1 each) and A (3)
    assert got.loc["d2_A_C", "home_league_points"] == 3
    # and the first day of a season reads an empty table
    assert np.isnan(got.loc["d1_C_D", "home_league_pos"]) and got.loc["d1_C_D", "home_league_points"] == 0
    assert np.isnan(got.loc["d1_C_D", "home_points_to_cl_zone"])


def test_the_order_of_the_rows_changes_nothing(frame):
    straight = _by_match(frame)
    shuffled = _by_match(frame.sample(frac=1.0, random_state=7).reset_index(drop=True))

    numeric = [
        c for c in straight.columns if c.endswith(("_pos", "_points", "_gd", "_momentum", "_zone", "_diff", "_race"))
    ]
    assert len(numeric) >= 14
    pd.testing.assert_frame_equal(straight[numeric], shuffled[numeric])


def test_fixtures_read_the_table_and_do_not_move_it(frame):
    """The served row and the training row are the same row: appending the next
    round as fixtures changes no played row, and each fixture reads the table
    its played twin would have read."""
    played = frame[frame["season"] == "2025-2026"]
    last_round = played[played["matchweek"] == played["matchweek"].max()]
    before = played[played["matchweek"] < played["matchweek"].max()]
    as_fixtures = last_round.assign(home_score=np.nan, away_score=np.nan)

    served = _by_match(pd.concat([before, as_fixtures], ignore_index=True))
    trained = _by_match(played)

    cols = [
        "home_league_pos",
        "away_league_pos",
        "home_league_points",
        "away_points_to_cl_zone",
        "home_position_momentum",
    ]
    first_day = last_round[last_round["match_date"] == last_round["match_date"].min()]["match_id"]
    pd.testing.assert_frame_equal(served.loc[first_day, cols], trained.loc[first_day, cols])
    pd.testing.assert_frame_equal(
        served.loc[before["match_id"], cols].sort_index(), trained.loc[before["match_id"], cols].sort_index()
    )
    # the second day of the round is served without the first day's results, as it is on the
    # morning it is built: its clubs' own points are the same, their places in the table are not
    second_day = last_round[last_round["match_date"] > last_round["match_date"].min()]["match_id"]
    table = ["home_league_pos", "away_league_pos"]
    assert not served.loc[second_day, table].equals(trained.loc[second_day, table])


def test_level_clubs_are_ranked_by_name_not_by_who_was_seen_first():
    stats = {
        name: {"points": 3, "gd": 1, "gf": 2, "wins": 1, "draws": 0, "losses": 0, "played": 1}
        for name in ("Verona", "Atalanta", "Milan")
    }
    table = _compute_standings(stats)
    assert [table[c]["position"] for c in ("Atalanta", "Milan", "Verona")] == [1, 2, 3]
    assert _compute_standings(dict(reversed(list(stats.items())))) == table


def test_momentum_is_the_clubs_own_last_five_matches_this_season(frame):
    got = add_league_position_features(frame)
    club = "C03"
    mine = got[(got["home_team"] == club) | (got["away_team"] == club)].sort_values("match_date")
    for season, rows in mine.groupby("season"):
        pos = np.where(rows["home_team"] == club, rows["home_league_pos"], rows["away_league_pos"]).astype(float)
        mom = np.where(
            rows["home_team"] == club, rows["home_position_momentum"], rows["away_position_momentum"]
        ).astype(float)
        # nothing to compare with in the club's first five matches of a season, last season's table included
        assert np.isnan(mom[:MOMENTUM_MATCHES]).all(), season
        want = pos[:-MOMENTUM_MATCHES] - pos[MOMENTUM_MATCHES:]
        assert np.allclose(mom[MOMENTUM_MATCHES:], want, equal_nan=True), season
        assert np.isfinite(mom[MOMENTUM_MATCHES + 1 :]).all(), season
    assert got["position_momentum_diff"].notna().all()


def test_the_zone_comes_from_the_position_and_the_gaps_are_left_alone(frame):
    got = _add_league_position_context(add_league_position_features(frame))
    known = got[got["home_league_pos"].notna()]
    assert set(known["home_position_zone"].unique()) == {1.0, 2.0, 3.0, 4.0, 5.0}
    assert (known.loc[known["home_league_pos"] >= RELEGATION_PLACE, "home_position_zone"] == 5).all()
    assert got.loc[got["home_league_pos"].isna(), "home_position_zone"].isna().all()
    # the context step no longer writes its own straight-line gaps over the table's
    again = add_league_position_features(frame)
    pd.testing.assert_series_equal(got["home_points_to_cl_zone"], again["home_points_to_cl_zone"])
