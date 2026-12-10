"""The shot xG model, on a synthetic shot table whose truth is known.

Four completed seasons (372 matches, 6,200 open-play shots and 100 penalties
each) and one season in progress (120 matches). A shot scores with probability
``sigmoid(0.9 - 0.17 * metres - 0.6 * header + 0.5 * fast_break)``, the metres
computed here from the pitch dimensions, not by the module under test. Each
season converts its penalties at its own exact rate, so "priced by the OTHER
seasons" has one right answer per season.

Nothing touches ``data/``: every model file is under ``tmp_path`` and the
module's default paths are redirected there as well.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from scripts.models import shot_xg as sx

COMPLETE = ["2021-2022", "2022-2023", "2023-2024", "2024-2025"]
CURRENT = "2025-2026"
# Exact penalty conversion per season: 100 penalties each, this many scored.
PENALTIES_SCORED = {"2021-2022": 100, "2022-2023": 50, "2023-2024": 80, "2024-2025": 70, CURRENT: 90}


def _metres(shot_x: np.ndarray, shot_y: np.ndarray) -> np.ndarray:
    """Distance to the goal centre on a 105 x 68 pitch (the generator's own geometry)."""
    return np.hypot(shot_x * 1.05, (shot_y - 50.0) * 0.68)


def _zone(shot_x: np.ndarray, shot_y: np.ndarray) -> np.ndarray:
    zone = np.full(len(shot_x), "outside the box", dtype=object)
    inside = shot_x <= 17.0
    zone[inside & (shot_y > 60.0)] = "the left side of the box"
    zone[inside & (shot_y < 40.0)] = "the right side of the box"
    zone[inside & (shot_y >= 40.0) & (shot_y <= 60.0)] = "the centre of the box"
    return zone


def make_season(
    season: str,
    seed: int,
    n_open: int = 6200,
    n_matches: int = 372,
    n_penalties: int = 100,
    missing: float = 0.03,
    all_goals: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, 38.0, n_open)
    y = np.clip(rng.normal(50.0, 13.0, n_open), 4.0, 96.0)
    header = (rng.random(n_open) < 0.15).astype(int)
    situation = rng.choice(
        ["regular", "assisted", "corner", "set-piece", "fast-break", "free-kick"],
        size=n_open,
        p=[0.25, 0.50, 0.10, 0.05, 0.07, 0.03],
    )
    logit = 0.9 - 0.17 * _metres(x, y) - 0.6 * header + 0.5 * (situation == "fast-break")
    goal = (rng.random(n_open) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    body = np.where(
        header == 1, "head", rng.choice(["right-foot", "left-foot", "other"], size=n_open, p=[0.6, 0.37, 0.03])
    )
    match_no = rng.permutation(np.arange(n_open) % n_matches)
    zone = _zone(x, y)
    lost = rng.random(n_open) < missing
    open_play = pd.DataFrame(
        {
            "season": season,
            "match_id": [f"{season[:4]}{m:04d}" for m in match_no],
            "shot_x": np.where(lost, np.nan, np.round(x, 2)),
            "shot_y": np.where(lost, np.nan, np.round(y, 2)),
            "zone": zone,
            "body_part": body,
            "is_header": header,
            "situation": situation,
            "from_cross": (rng.random(n_open) < 0.2).astype(int),
            "from_through_ball": (rng.random(n_open) < 0.05).astype(int),
            "from_headed_pass": (rng.random(n_open) < 0.03).astype(int),
            "is_penalty": 0,
            "is_goal": 1 if all_goals else goal,
        }
    )
    scored = n_penalties if all_goals else min(PENALTIES_SCORED.get(season, 75), n_penalties)
    penalties = pd.DataFrame(
        {
            "season": season,
            "match_id": [f"{season[:4]}{m % n_matches:04d}" for m in range(n_penalties)],
            "shot_x": 11.5,
            "shot_y": 50.0,
            "zone": None,
            "body_part": "right-foot",
            "is_header": 0,
            "situation": "penalty",
            "from_cross": 0,
            "from_through_ball": 0,
            "from_headed_pass": 0,
            "is_penalty": 1,
            "is_goal": [1] * scored + [0] * (n_penalties - scored),
        }
    )
    return pd.concat([open_play, penalties], ignore_index=True)


def make_table(pathological: str | None = None) -> pd.DataFrame:
    parts = [make_season(s, seed=100 + i, all_goals=(s == pathological)) for i, s in enumerate(COMPLETE)]
    parts.append(make_season(CURRENT, seed=999, n_open=1900, n_matches=120, all_goals=(CURRENT == pathological)))
    table = pd.concat(parts, ignore_index=True)
    table.index = np.arange(len(table)) * 3 + 11  # not a RangeIndex: scores must come back on the caller's index
    return table


@pytest.fixture(autouse=True)
def _model_paths_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(sx, "MODEL_PATH", tmp_path / "default" / "model.json")
    monkeypatch.setattr(sx, "SHOTS_PATH", tmp_path / "default" / "all_shots_with_xg.parquet")


@pytest.fixture(scope="module")
def shots() -> pd.DataFrame:
    return make_table()


@pytest.fixture(scope="module")
def model(shots) -> dict:
    fitted = sx.fit(shots)
    assert fitted is not None
    return fitted


@pytest.fixture(scope="module")
def scores(shots, model) -> pd.Series:
    return sx.score(shots, model)


def _row(**over) -> dict:
    base = {
        "season": COMPLETE[0],
        "match_id": "x",
        "shot_x": 10.0,
        "shot_y": 50.0,
        "zone": "the centre of the box",
        "body_part": "right-foot",
        "is_header": 0,
        "situation": "regular",
        "from_cross": 0,
        "from_through_ball": 0,
        "from_headed_pass": 0,
        "is_penalty": 0,
        "is_goal": 0,
    }
    base.update(over)
    return base


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------


def _angle_between_posts(shot_x: float, shot_y: float) -> float:
    """The angle the goal mouth subtends, straight from the two post vectors."""
    px, py = shot_x * 1.05, (shot_y - 50.0) * 0.68
    a = np.array([-px, 3.66 - py])
    b = np.array([-px, -3.66 - py])
    return float(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0)))


def test_a_shot_from_the_centre_of_the_goal_line_is_at_distance_zero_looking_at_the_whole_goal():
    dist, angle = sx.geometry(np.array([0.0]), np.array([50.0]))
    assert dist[0] == pytest.approx(0.0, abs=1e-9)
    assert angle[0] == pytest.approx(math.pi)
    # on the goal line but outside the post there is no goal to aim at
    _, wide = sx.geometry(np.array([0.0]), np.array([80.0]))
    assert wide[0] == pytest.approx(0.0, abs=1e-9)


def test_the_angle_shrinks_as_the_shot_moves_wide_and_as_it_moves_back():
    ys = np.array([50.0, 55.0, 60.0, 70.0, 85.0, 98.0])
    dist, angle = sx.geometry(np.full(len(ys), 10.0), ys)
    assert np.all(np.diff(angle) < 0) and np.all(np.diff(dist) > 0)
    assert np.all(angle > 0) and np.all(angle < math.pi)
    # the pitch is symmetric
    d_left, a_left = sx.geometry(np.array([10.0]), np.array([64.0]))
    d_right, a_right = sx.geometry(np.array([10.0]), np.array([36.0]))
    assert d_left[0] == pytest.approx(d_right[0]) and a_left[0] == pytest.approx(a_right[0])
    xs = np.array([2.0, 6.0, 11.5, 17.0, 30.0, 50.0])
    dist, angle = sx.geometry(xs, np.full(len(xs), 50.0))
    assert np.all(np.diff(angle) < 0) and np.all(np.diff(dist) > 0)


def test_geometry_agrees_with_the_post_vectors_everywhere():
    rng = np.random.default_rng(7)
    xs, ys = rng.uniform(0.3, 60.0, 400), rng.uniform(1.0, 99.0, 400)
    dist, angle = sx.geometry(xs, ys)
    assert dist == pytest.approx(_metres(xs, ys))
    assert angle == pytest.approx([_angle_between_posts(x, y) for x, y in zip(xs, ys, strict=True)], abs=1e-9)
    # including the tight spots inside the six-yard box where arctan2 goes negative
    close_x, close_y = np.array([0.5, 1.0, 2.0]), np.array([52.0, 47.0, 53.0])
    _, tight = sx.geometry(close_x, close_y)
    assert tight == pytest.approx([_angle_between_posts(x, y) for x, y in zip(close_x, close_y, strict=True)])
    assert np.all(tight > math.pi / 2)


def test_the_penalty_spot_is_about_eleven_metres_out():
    dist, angle = sx.geometry(np.array([11.5]), np.array([50.0]))
    # 11.5% of 105 m. The real spot is 11.0 m: Opta stretches the penalty area a little and the
    # conversion is a straight scaling, the same at fit time and at scoring time.
    assert dist[0] == pytest.approx(12.075)
    assert abs(dist[0] - 11.0) < 1.2
    assert angle[0] == pytest.approx(2.0 * math.atan(3.66 / 12.075))


# ---------------------------------------------------------------------------
# zones and the design matrix
# ---------------------------------------------------------------------------


def test_zone_table_is_the_median_position_of_each_zone_over_located_shots():
    frame = pd.DataFrame(
        [
            _row(zone="A", shot_x=4.0, shot_y=40.0),
            _row(zone="A", shot_x=6.0, shot_y=50.0),
            _row(zone="A", shot_x=20.0, shot_y=90.0),
            _row(zone="A", shot_x=np.nan, shot_y=np.nan),  # not located: no vote
            _row(zone="A", shot_x=99.0, shot_y=np.nan),  # half a position is no position
            _row(zone="B", shot_x=30.0, shot_y=20.0),
            _row(zone=None, shot_x=10.0, shot_y=60.0),  # no zone: counts for "*" only
        ]
    )
    table = sx.zone_table(frame)
    assert set(table) == {"*", "A", "B"}
    assert table["A"] == [6.0, 50.0] and table["B"] == [30.0, 20.0]
    assert table["*"] == [10.0, 50.0]  # median over the five located shots


def test_design_matrix_columns_and_values():
    frame = pd.DataFrame(
        [
            _row(shot_x=10.0, shot_y=50.0),
            _row(shot_x=10.0, shot_y=50.0, is_header=1, body_part="head", situation="corner", from_cross=1),
            _row(shot_x=0.0, shot_y=50.0, body_part="other", situation="fast-break", from_through_ball=1),
            _row(situation="free-kick", from_headed_pass=1),
            _row(situation="set-piece"),
            _row(situation="assisted"),
        ]
    )
    matrix = sx.design(frame, {"*": [15.0, 50.0]})
    assert matrix.shape == (6, len(sx.FEATURES)) and np.isfinite(matrix).all()
    col = {name: matrix[:, i] for i, name in enumerate(sx.FEATURES)}
    assert col["dist_m"][0] == pytest.approx(10.5) and col["log_dist"][0] == pytest.approx(math.log(10.5))
    assert col["goal_angle"][0] == pytest.approx(2.0 * math.atan(3.66 / 10.5))
    assert col["dist_m"][2] == pytest.approx(0.5)  # floored: log(0) never reaches the fit
    assert list(col["header"]) == [0, 1, 0, 0, 0, 0] and col["header_x_dist"][1] == pytest.approx(10.5)
    assert list(col["other_body"]) == [0, 0, 1, 0, 0, 0]
    assert list(col["sit_corner"]) == [0, 1, 0, 0, 0, 0]
    assert list(col["sit_fast_break"]) == [0, 0, 1, 0, 0, 0]
    assert list(col["sit_free_kick"]) == [0, 0, 0, 1, 0, 0]
    assert list(col["sit_set_piece"]) == [0, 0, 0, 0, 1, 0]
    assert list(col["sit_assisted"]) == [0, 0, 0, 0, 0, 1]
    assert list(col["from_cross"]) == [0, 1, 0, 0, 0, 0]
    assert list(col["from_through_ball"]) == [0, 0, 1, 0, 0, 0]
    assert list(col["from_headed_pass"]) == [0, 0, 0, 1, 0, 0]


def test_a_shot_without_coordinates_is_placed_at_its_zones_median():
    zones = {"*": [20.0, 50.0], "the left side of the box": [9.0, 66.0]}
    frame = pd.DataFrame(
        [
            _row(shot_x=np.nan, shot_y=np.nan, zone="the left side of the box"),
            _row(shot_x=9.0, shot_y=66.0, zone="the left side of the box"),
            _row(shot_x=np.nan, shot_y=np.nan, zone="a zone the table has never seen"),
            _row(shot_x=np.nan, shot_y=np.nan, zone=None),
            _row(shot_x=20.0, shot_y=50.0, zone=None),
            _row(shot_x=30.0, shot_y=np.nan, zone="the left side of the box"),  # half a position
        ]
    )
    matrix = sx.design(frame.copy(), zones)
    assert np.isfinite(matrix).all() and len(matrix) == len(frame)  # priced, not dropped
    assert matrix[0] == pytest.approx(matrix[1])
    assert matrix[2] == pytest.approx(matrix[4]) and matrix[3] == pytest.approx(matrix[4])
    assert matrix[5] == pytest.approx(matrix[1])
    assert not np.allclose(matrix[0], matrix[4])  # the zone decided where he stood


def test_pricing_an_unlocated_shot_does_not_write_a_position_into_the_callers_table():
    """`shots['shot_x'].to_numpy(dtype='float64', na_value=np.nan)` returns a VIEW of a float column (verified:
    np.shares_memory is True on pandas 2.3.3), and design wrote the zone median into it. Both callers happened
    to pass a boolean-indexed copy, so the shot table on disk was not touched; a caller passing its own frame
    got every 'no position' turned into a measured-looking one."""
    frame = pd.DataFrame(
        [
            _row(shot_x=np.nan, shot_y=np.nan, zone="the left side of the box"),
            _row(shot_x=9.0, shot_y=66.0, zone="the left side of the box"),
            _row(shot_x=30.0, shot_y=np.nan, zone=None),
        ]
    )
    before = frame.copy()
    matrix = sx.design(frame, {"*": [20.0, 50.0], "the left side of the box": [9.0, 66.0]})
    assert matrix[0] == pytest.approx(matrix[1])  # the fill happened: this is not a no-op passing
    pd.testing.assert_frame_equal(frame, before)


def test_unlocated_shots_are_priced_under_copy_on_write(model):
    """The other face of the same lines: with copy-on-write on (the pandas 3 default) that view is read-only and
    the fill raised 'assignment destination is read-only', so score() failed for any table holding one shot
    without coordinates (about 3% of the archive)."""
    with pd.option_context("mode.copy_on_write", True):
        frame = pd.DataFrame(
            [
                _row(season=CURRENT, shot_x=np.nan, shot_y=np.nan, zone="the centre of the box"),
                _row(season=CURRENT, shot_x=9.0, shot_y=50.0),
            ]
        )
        located_only = sx.score(frame.iloc[[1]], model)
        assert located_only.notna().all()  # a located shot prices fine: the failure is the fill
        priced = sx.score(frame, model)
    assert priced.notna().all() and priced.iloc[1] == located_only.iloc[0]


# ---------------------------------------------------------------------------
# which seasons are fit to train on
# ---------------------------------------------------------------------------


def test_completed_seasons_need_every_match_and_most_coordinates(shots):
    assert sx.completed_seasons(shots) == COMPLETE  # the 120-match season is not one of them
    assert shots[shots["season"] == CURRENT]["match_id"].nunique() == 120

    def season(name: str, matches: int, missing: float) -> pd.DataFrame:
        n = matches * 10
        located = int(round(n * (1.0 - missing)))
        return pd.DataFrame(
            {
                "season": name,
                "match_id": [f"{name}-{i % matches}" for i in range(n)],
                "shot_x": [10.0] * located + [np.nan] * (n - located),
                "shot_y": [50.0] * located + [np.nan] * (n - located),
            }
        )

    assert sx.COMPLETE_SEASON_MATCHES == 370 and sx.MIN_COORD_SHARE == 0.80
    table = pd.concat(
        [
            season("2010-2011", 380, 1.00),  # no coordinates at all before 2013-14
            season("2014-2015", 380, 0.21),  # just under four fifths located
            season("2015-2016", 380, 0.20),  # exactly four fifths: in
            season("2016-2017", 369, 0.00),  # one match short
            season("2017-2018", 370, 0.00),  # exactly enough
            season("2018-2019", 380, 0.03),
        ],
        ignore_index=True,
    )
    assert sx.completed_seasons(table) == ["2015-2016", "2017-2018", "2018-2019"]
    assert sx.completed_seasons(table.sample(frac=1.0, random_state=3)) == ["2015-2016", "2017-2018", "2018-2019"]


# ---------------------------------------------------------------------------
# the fit
# ---------------------------------------------------------------------------


def test_fit_returns_a_fold_per_season_plus_all(shots, model):
    assert model["seasons"] == COMPLETE and sorted(model["folds"]) == COMPLETE
    assert CURRENT not in model["folds"]
    assert model["features"] == list(sx.FEATURES)
    for params in [model["all"], *model["folds"].values()]:
        assert set(params) == {"mean", "std", "coef", "intercept"}
        assert len(params["mean"]) == len(params["std"]) == len(params["coef"]) == len(sx.FEATURES)
        assert all(s > 0 for s in params["std"])
    # four different training sets give four different fits, none of them the all-seasons one
    intercepts = {round(p["intercept"], 9) for p in [model["all"], *model["folds"].values()]}
    assert len(intercepts) == 5
    json.dumps(model)  # the artifact is plain JSON


def test_fit_beats_the_base_rate_and_is_calibrated(shots, model):
    metrics = model["metrics"]
    train = shots[shots["season"].isin(COMPLETE)]
    open_play = train[train["is_penalty"] == 0]
    assert metrics["validation"] == "leave-one-season-out"
    assert metrics["shots"] == len(open_play) == 4 * 6200
    assert metrics["goals"] == int(open_play["is_goal"].sum())
    assert metrics["penalties"] == 400
    assert metrics["log_loss"] < metrics["base_rate_log_loss"]
    assert metrics["skill"] == pytest.approx(1.0 - metrics["log_loss"] / metrics["base_rate_log_loss"], abs=2e-5)
    assert metrics["skill"] > 0.10
    # held-out xG adds up to the goals that were scored
    assert metrics["xg_total"] == pytest.approx(metrics["goals"], rel=0.05)

    deciles = metrics["calibration_deciles"]
    assert len(deciles) == 10 and sum(d["n"] for d in deciles) == metrics["shots"]
    predicted = [d["predicted"] for d in deciles]
    observed = [d["observed"] for d in deciles]
    assert predicted == sorted(predicted) and predicted[-1] > 10 * predicted[0]
    assert observed[-1] > observed[4] > observed[0]
    assert sum(1 for a, b in zip(observed, observed[1:], strict=False) if b < a) <= 2  # monotone but for noise
    assert max(abs(p - o) for p, o in zip(predicted, observed, strict=True)) < 0.03


def test_the_fit_recovers_what_generated_the_shots(model):
    ladder = pd.DataFrame([_row(season=CURRENT, shot_x=x) for x in (2.0, 5.0, 8.0, 11.5, 17.0, 25.0, 35.0)])
    priced = sx.score(ladder, model)
    assert priced.is_monotonic_decreasing and priced.is_unique
    truth = 1.0 / (1.0 + np.exp(-(0.9 - 0.17 * ladder["shot_x"].to_numpy() * 1.05)))
    assert priced.to_numpy() == pytest.approx(truth, abs=0.05)
    pair = pd.DataFrame(
        [
            _row(season=CURRENT, shot_x=11.0),
            _row(season=CURRENT, shot_x=11.0, is_header=1, body_part="head"),
            _row(season=CURRENT, shot_x=11.0, situation="fast-break"),
        ]
    )
    foot, head, counter = sx.score(pair, model)
    assert head < foot < counter


@pytest.mark.parametrize(
    ("label", "seasons", "n_open"),
    [
        ("one completed season", COMPLETE[:1], 25_000),
        ("too few shots", COMPLETE, 4_000),
    ],
)
def test_too_little_to_fit_is_none_and_writes_nothing(tmp_path, label, seasons, n_open):
    parts = [make_season(s, seed=5 + i, n_open=n_open) for i, s in enumerate(seasons)]
    parts.append(make_season(CURRENT, seed=77, n_open=1900, n_matches=120))
    table = pd.concat(parts, ignore_index=True)
    assert sx.completed_seasons(table) == seasons  # the seasons themselves qualify: it is the amount that does not
    assert sx.fit(table) is None
    path = tmp_path / "models" / "model.json"
    assert sx.assign(table, path) is None
    assert not path.exists() and not path.parent.exists()
    assert not sx.MODEL_PATH.exists()


def test_the_shot_floor_is_counted_on_open_play_shots():
    assert sx.MIN_SHOTS == 20_000
    # 4 x 4,999 open-play shots + 400 penalties = 20,396 rows, but 19,996 open-play: not enough
    short = pd.concat([make_season(s, seed=i, n_open=4_999) for i, s in enumerate(COMPLETE)], ignore_index=True)
    assert len(short) > sx.MIN_SHOTS and sx.fit(short) is None
    enough = pd.concat([make_season(s, seed=i, n_open=5_000) for i, s in enumerate(COMPLETE)], ignore_index=True)
    assert sx.fit(enough) is not None


# ---------------------------------------------------------------------------
# scoring: no shot is priced by a fit that saw it
# ---------------------------------------------------------------------------


def test_scores_come_back_on_the_callers_index_for_every_shot(shots, scores):
    assert scores.index.equals(shots.index) and not isinstance(shots.index, pd.RangeIndex)
    assert scores.notna().all() and ((scores > 0) & (scores < 1)).all()
    assert (scores == scores.round(4)).all()
    assert shots["shot_x"].isna().sum() > 500  # the unlocated shots are in there, priced
    assert sx.score(shots.iloc[0:0], {"folds": {}}).empty


def test_a_season_is_priced_by_the_fold_that_left_it_out(shots, model, scores):
    held_out = COMPLETE[1]
    twisted = make_table(pathological=held_out)  # every shot of that season now scores
    assert twisted.index.equals(shots.index)
    same_inputs = [c for c in shots.columns if c != "is_goal"]
    pd.testing.assert_frame_equal(twisted[same_inputs], shots[same_inputs])
    in_season = shots["season"] == held_out
    assert twisted.loc[in_season, "is_goal"].eq(1).all() and shots.loc[in_season, "is_goal"].mean() < 0.2
    assert twisted.loc[~in_season, "is_goal"].equals(shots.loc[~in_season, "is_goal"])

    twisted_model = sx.fit(twisted)
    rescored = sx.score(twisted, twisted_model)

    # the season whose outcomes changed is priced exactly as before: its fold never saw them
    pd.testing.assert_series_equal(rescored[in_season], scores[in_season])
    assert twisted_model["folds"][held_out] == model["folds"][held_out]
    assert twisted_model["penalty_rate"][held_out] == model["penalty_rate"][held_out]

    # every other season's fold DID see them, and its prices moved a long way
    for other in [s for s in COMPLETE if s != held_out] + [CURRENT]:
        rows = (shots["season"] == other) & (shots["is_penalty"] == 0)
        assert rows.sum() > 1000
        assert rescored[rows].mean() > scores[rows].mean() + 0.15, other
    assert twisted_model["all"] != model["all"]


def test_a_shot_scores_the_same_alone_as_in_the_table(shots, model, scores):
    sample = shots.groupby("season", group_keys=False).head(40)
    assert sample["season"].nunique() == 5
    pd.testing.assert_series_equal(sx.score(sample, model), scores.loc[sample.index])
    # and the fold really is chosen by the shot's season: relabel one shot and its price changes
    one = shots[(shots["season"] == COMPLETE[0]) & (shots["is_penalty"] == 0)].head(50)
    relabelled = one.assign(season=COMPLETE[2])
    assert not sx.score(relabelled, model).equals(sx.score(one, model))
    unknown = one.assign(season="1999-2000")  # a season the model has no fold for: the all-seasons fit
    pd.testing.assert_series_equal(sx.score(unknown, model), sx.score(one.assign(season=CURRENT), model))


def test_a_penalty_is_worth_the_other_seasons_conversion_rate(shots, model, scores):
    assert PENALTIES_SCORED["2021-2022"] == 100  # this season scored every one of its own
    for season in COMPLETE:
        others = sum(PENALTIES_SCORED[s] for s in COMPLETE if s != season) / 300.0
        assert model["penalty_rate"][season] == pytest.approx(others)
        rows = (shots["season"] == season) & (shots["is_penalty"] == 1)
        assert rows.sum() == 100
        assert scores[rows].nunique() == 1 and scores[rows].iloc[0] == pytest.approx(round(others, 4))
        own = PENALTIES_SCORED[season] / 100.0
        assert abs(scores[rows].iloc[0] - own) > 0.01  # not its own rate
    everything = sum(PENALTIES_SCORED[s] for s in COMPLETE) / 400.0
    assert model["penalty_rate"]["all"] == pytest.approx(everything)
    current = (shots["season"] == CURRENT) & (shots["is_penalty"] == 1)
    assert scores[current].nunique() == 1 and scores[current].iloc[0] == pytest.approx(everything)
    # a penalty is not run through the open-play model: the spot would be worth far less
    as_open_play = pd.DataFrame([_row(season=CURRENT, shot_x=11.5, shot_y=50.0)])
    assert sx.score(as_open_play, model).iloc[0] < 0.4


def test_an_unlocated_shot_is_priced_from_its_zone_not_dropped(model):
    zone = "the centre of the box"
    median_x, median_y = model["zones"][zone]
    assert 1.0 < median_x < 17.0 and 40.0 <= median_y <= 60.0
    frame = pd.DataFrame(
        [
            _row(season=CURRENT, shot_x=np.nan, shot_y=np.nan, zone=zone),
            _row(season=CURRENT, shot_x=median_x, shot_y=median_y, zone=zone),
            _row(season=CURRENT, shot_x=np.nan, shot_y=np.nan, zone="outside the box"),
            _row(season=CURRENT, shot_x=np.nan, shot_y=np.nan, zone=None),
        ],
        index=[40, 10, 30, 20],
    )
    priced = sx.score(frame, model)
    assert list(priced.index) == [40, 10, 30, 20] and priced.notna().all()
    assert priced[40] == priced[10]
    assert priced[30] < priced[40]  # further out, by the zone alone
    star = pd.DataFrame([_row(season=CURRENT, shot_x=model["zones"]["*"][0], shot_y=model["zones"]["*"][1])])
    assert priced[20] == sx.score(star, model).iloc[0]
    assert set(model["zones"]) == {
        "*",
        "outside the box",
        "the centre of the box",
        "the left side of the box",
        "the right side of the box",
    }


# ---------------------------------------------------------------------------
# assign: refit only when the set of completed seasons changes
# ---------------------------------------------------------------------------


@pytest.fixture
def counted_fit(monkeypatch) -> list[list[str]]:
    calls: list[list[str]] = []
    real = sx.fit

    def _counting(table: pd.DataFrame):
        calls.append(sx.completed_seasons(table))
        return real(table)

    monkeypatch.setattr(sx, "fit", _counting)
    return calls


def test_assign_fits_once_and_then_reads_the_stored_model(shots, scores, tmp_path, counted_fit):
    path = tmp_path / "models" / "shot_xg" / "model.json"
    first = sx.assign(shots, path)
    assert counted_fit == [COMPLETE] and path.exists()
    pd.testing.assert_series_equal(first, scores)
    stored = json.loads(path.read_text())
    assert stored["seasons"] == COMPLETE and stored["features"] == list(sx.FEATURES)
    assert sx.load(path) == stored
    written = path.read_bytes()

    second = sx.assign(shots, path)
    assert counted_fit == [COMPLETE]  # no second fit
    pd.testing.assert_series_equal(second, first)
    assert path.read_bytes() == written


def test_the_season_being_played_never_triggers_a_refit_and_never_moves_a_price(shots, tmp_path, counted_fit):
    path = tmp_path / "model.json"
    before = sx.assign(shots, path)
    written = path.read_bytes()
    assert len(counted_fit) == 1

    # two more matchdays of the current season land
    more = make_season(CURRENT, seed=4242, n_open=300, n_matches=20, n_penalties=4)
    more["match_id"] = "new-" + more["match_id"]
    grown = pd.concat([shots, more], ignore_index=True)
    assert sx.completed_seasons(grown) == COMPLETE
    after = sx.assign(grown, path)
    assert len(counted_fit) == 1 and path.read_bytes() == written
    assert len(after) == len(shots) + len(more) and after.notna().all()
    assert after.iloc[: len(shots)].to_numpy() == pytest.approx(before.to_numpy(), abs=0)


def test_a_newly_completed_season_refits_once(shots, tmp_path, counted_fit):
    path = tmp_path / "model.json"
    first = sx.assign(shots, path)
    assert counted_fit == [COMPLETE]

    finished = make_season(CURRENT, seed=31337)  # the current season, now with all its matches
    rolled = pd.concat([shots[shots["season"] != CURRENT], finished], ignore_index=True)
    assert sx.completed_seasons(rolled) == [*COMPLETE, CURRENT]
    second = sx.assign(rolled, path)
    assert counted_fit == [COMPLETE, [*COMPLETE, CURRENT]]
    assert json.loads(path.read_text())["seasons"] == [*COMPLETE, CURRENT]
    # the older seasons are now priced by folds that also trained on the new one
    old_rows = (shots["season"] == COMPLETE[0]).to_numpy()
    assert not np.array_equal(second.iloc[: old_rows.sum()].to_numpy(), first[old_rows].to_numpy())

    sx.assign(rolled, path)
    assert len(counted_fit) == 2  # and then it is stable again


def test_training_seasons_whose_shots_changed_refit_once(shots, tmp_path, counted_fit):
    """A re-parse that reads shots the parser used to skip (2,261 free kicks that did not score, 2026-12)
    leaves the list of completed seasons as it was, so the stored model was kept: it priced the new rows with
    the coefficient it had learned from the free kicks that were on record, 0.27 xG a shot where 1 in 10
    goes in. The model is refitted when the shots of its training seasons are not the ones it was fitted on."""
    path = tmp_path / "model.json"
    sx.assign(shots, path)
    fitted_on = json.loads(path.read_text())
    assert counted_fit == [COMPLETE]
    assert {k: fitted_on["metrics"][k] for k in ("shots", "goals", "penalties")} == sx.trained_on(shots, COMPLETE)

    # the same matches, read again: 300 more free kicks in every completed season, none of them a goal
    found = [make_season(s, seed=700 + i, n_open=300, n_penalties=0) for i, s in enumerate(COMPLETE)]
    extra = pd.concat(found, ignore_index=True).assign(is_goal=0, situation="free-kick")
    reparsed = pd.concat([shots, extra], ignore_index=True)
    assert sx.completed_seasons(reparsed) == COMPLETE and set(extra["match_id"]) <= set(shots["match_id"])
    priced = sx.assign(reparsed, path)
    assert counted_fit == [COMPLETE, COMPLETE]
    stored = json.loads(path.read_text())
    assert stored["metrics"]["shots"] == fitted_on["metrics"]["shots"] + 1200
    assert stored["metrics"]["goals"] == fitted_on["metrics"]["goals"]
    # the new rows are priced by a model that has seen them, not by the one that never had
    new_rows = priced.iloc[len(shots) :]
    assert new_rows.notna().all()
    assert new_rows.mean() < 0.5 * sx.score(extra, fitted_on).mean()

    sx.assign(reparsed, path)
    assert len(counted_fit) == 2  # and then it is stable again
    # one goal of a training season read differently is a different training set too
    flipped = reparsed.copy()
    row = flipped.index[(flipped["season"] == COMPLETE[0]) & (flipped["is_penalty"] == 0) & (flipped["is_goal"] == 0)][
        0
    ]
    flipped.loc[row, "is_goal"] = 1
    sx.assign(flipped, path)
    assert len(counted_fit) == 3 and json.loads(path.read_text())["metrics"]["goals"] == stored["metrics"]["goals"] + 1


def test_a_stored_model_from_another_feature_list_or_a_broken_file_is_refitted(shots, tmp_path, counted_fit):
    path = tmp_path / "model.json"
    sx.assign(shots, path)
    stored = json.loads(path.read_text())
    stored["features"] = [*stored["features"], "something_removed_since"]
    path.write_text(json.dumps(stored))
    sx.assign(shots, path)
    assert len(counted_fit) == 2 and json.loads(path.read_text())["features"] == list(sx.FEATURES)

    path.write_text("{ not json")
    assert sx.load(path) is None
    assert sx.assign(shots, path) is not None
    assert len(counted_fit) == 3 and sx.load(path)["seasons"] == COMPLETE
    assert sx.load(tmp_path / "missing.json") is None


def test_when_a_refit_is_due_but_impossible_the_stored_model_still_prices(shots, scores, tmp_path, counted_fit):
    path = tmp_path / "model.json"
    sx.assign(shots, path)
    written = path.read_bytes()
    # only the current season's shots are passed: no completed season in sight
    current = shots[shots["season"] == CURRENT]
    assert sx.completed_seasons(current) == []
    priced = sx.assign(current, path)
    assert counted_fit == [COMPLETE, []]  # it tried, and could not
    assert priced is not None
    pd.testing.assert_series_equal(priced, scores[current.index])
    assert path.read_bytes() == written  # the good model is not overwritten by nothing


def test_assign_without_a_path_uses_the_module_model_path(shots, counted_fit):
    assert not sx.MODEL_PATH.exists()
    assert sx.assign(shots) is not None
    assert sx.MODEL_PATH.exists() and sx.load()["seasons"] == COMPLETE


# ---------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------


def test_main_fit_reads_the_espn_rows_of_the_shot_table_and_stores_the_model(shots, monkeypatch, capsys):
    table = shots.assign(source="espn")
    other = make_season("2019-2020", seed=1).assign(source="sofascore")  # another feed's rows: not ours to fit on
    sx.SHOTS_PATH.parent.mkdir(parents=True)
    pd.concat([table, other], ignore_index=True).to_parquet(sx.SHOTS_PATH)

    monkeypatch.setattr("sys.argv", ["shot_xg"])
    assert sx.main() == 1  # nothing stored yet
    monkeypatch.setattr("sys.argv", ["shot_xg", "--fit"])
    assert sx.main() == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["seasons"] == COMPLETE and printed["skill"] > 0.10
    assert sx.load()["seasons"] == COMPLETE
    monkeypatch.setattr("sys.argv", ["shot_xg"])
    assert sx.main() == 0 and json.loads(capsys.readouterr().out)["seasons"] == COMPLETE
