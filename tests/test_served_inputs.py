"""A model may only read inputs the served fixture rows carry.

The models are served ``upcoming_features_serie_a.parquet`` — the feature
pipeline run on unplayed matches. Measured 2026-12-04 on the models retrained
that day: both O/U models read one referee input each (0% filled on the 19
served fixtures, 90% in training), and the draw detector read 100 odds-derived
columns (closing prices among them) and was fed 0.0 for every one.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml.feature_selection import exclude_odds, unserved_columns

PRICES = [
    "odds_B365H",
    "odds_PSCH",
    "odds_AvgC_gt_2.5",
    "pinnacle_home_prob",
    "market_draw_prob",
    "market_ou_over_prob",
    "line_vel_pin_home",
    "steam_move_flag",
    "ah_line_abs",
    "ou_consistency",
]
# the seven "disagreement" columns the old filter kept
FORMER_KEEP = [
    "market_elo_disagreement",
    "sharp_soft_home_div",
    "sharp_soft_draw_div",
    "sharp_soft_away_div",
    "odds_consistency",
    "odds_home_fav",
    "sharp_soft_x_elo",
]
REFEREE = ["ref_avg_yellows", "ref_matches_officiated", "ref_away_team_cards"]
SERVED = [
    "elo_diff",
    "home_roll_5_points",
    "es_xg_for_home_5",
    "weather_temperature_2m_min",
    "home_preferred_formation",
]


def test_no_price_and_no_referee_column_survives_the_filter():
    names = PRICES + FORMER_KEEP + REFEREE + SERVED
    assert set(unserved_columns(names)) == set(PRICES + FORMER_KEEP + REFEREE)

    frame = pd.DataFrame(np.ones((3, len(names) + 1)), columns=[*names, "_has_weather"])
    kept_frame, kept = exclude_odds(frame, names)
    assert kept == SERVED
    assert list(kept_frame.columns) == [*SERVED, "_has_weather"]


# ---------------------------------------------------------------------------
# the health check that finds the next one
# ---------------------------------------------------------------------------


def _frames(tmp_path, served_rows: int = 3):
    features = tmp_path / "features"
    features.mkdir(parents=True)
    played = pd.DataFrame(
        {
            "season": ["2024-2025"] * 4 + ["2025-2026"] * 4 + ["2026-2027"] * 4,
            "match_date": pd.date_range("2025-01-01", periods=12, freq="7D"),
            "elo_diff": np.arange(12.0),
            "ref_avg_yellows": [4.0] * 12,  # filled in training
            "weather_rain_sum": [np.nan] * 4 + [1.0] * 8,  # filled in the newest two seasons
            "home_xi_quality_score": [np.nan] * 11 + [1.0],  # sparse in training too
            "old_only": [1.0] * 4 + [np.nan] * 8,  # filled only before the window
        }
    )
    played.to_parquet(features / "features_serie_a.parquet")
    served = pd.DataFrame(
        {
            "elo_diff": [5.0] * served_rows,
            "ref_avg_yellows": [np.nan] * served_rows,
            "home_xi_quality_score": [np.nan] * served_rows,
            "old_only": [np.nan] * served_rows,
        }
    )  # weather_rain_sum is not a column of the served file at all
    served.to_parquet(features / "upcoming_features_serie_a.parquet")


def test_the_check_names_the_model_and_the_inputs_it_will_never_be_served(monkeypatch, tmp_path):
    from scripts.pipeline import health_check as hc

    _frames(tmp_path)
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    models = {"ou_2_5": tmp_path / "ou.cbm", "xg_home": tmp_path / "xg.cbm", "absent": tmp_path / "none.cbm"}
    for name in ("ou.cbm", "xg.cbm"):
        (tmp_path / name).write_bytes(b"x")
    lists = {
        "ou.cbm": ["elo_diff", "ref_avg_yellows", "weather_rain_sum", "home_xi_quality_score", "old_only"],
        # abs_elo_diff is in neither file: the engine computes it, not this check's business
        "xg.cbm": ["elo_diff", "abs_elo_diff"],
    }

    result = hc.check_served_inputs(models, feature_names=lambda path: lists[path.name])

    assert result["status"] == "WARNING"
    assert result["models"] == {"ou_2_5": ["ref_avg_yellows", "weather_rain_sum"]}
    assert "ou_2_5: 2 (ref_avg_yellows, weather_rain_sum)" in result["detail"]

    clean = hc.check_served_inputs(
        {"xg_home": tmp_path / "xg.cbm"}, feature_names=lambda path: lists[path.name]
    )
    assert clean["status"] == "OK" and clean["models"] == {}


def test_the_check_says_nothing_when_no_fixture_is_served_and_says_so_when_it_cannot_run(monkeypatch, tmp_path):
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    assert hc.check_served_inputs({})["status"] == "OK"  # files not built yet

    _frames(tmp_path, served_rows=0)
    (tmp_path / "m.cbm").write_bytes(b"x")
    quiet = hc.check_served_inputs(
        {"m": tmp_path / "m.cbm"}, feature_names=lambda path: ["elo_diff", "ref_avg_yellows"]
    )
    assert quiet["status"] == "OK" and "no upcoming fixture" in quiet["detail"]

    def broken(path):
        raise OSError("model unreadable")

    failed = hc.check_served_inputs({"m": tmp_path / "m.cbm"}, feature_names=broken)
    assert failed["status"] == "WARNING" and "OSError" in failed["detail"]


def test_an_input_that_is_one_rare_value_on_every_served_row_is_named_too(monkeypatch, tmp_path):
    """Filled, so a fill-rate check passes it: market minus Elo with no market is 0.0 on every fixture."""
    from scripts.pipeline import health_check as hc

    features = tmp_path / "features"
    features.mkdir(parents=True)
    rng = np.random.default_rng(3)
    pd.DataFrame(
        {
            "season": ["2025-2026"] * 200,
            "match_date": np.repeat(pd.date_range("2025-09-01", periods=20, freq="7D"), 10),
            "market_elo_disagreement": rng.normal(-0.08, 0.07, 200).round(4),
            "is_derby": [1.0] * 10 + [0.0] * 190,  # 0 on every fixture is an ordinary week
            # one value per matchday by construction: the same on every fixture is right
            "league_avg_goals": np.repeat(np.linspace(2.5, 2.9, 20).round(4), 10),
            "elo_diff": rng.normal(0, 80, 200),
        }
    ).to_parquet(features / "features_serie_a.parquet")
    pd.DataFrame(
        {
            "market_elo_disagreement": [0.0] * 10,
            "is_derby": [0.0] * 10,
            "league_avg_goals": [2.6757] * 10,
            "elo_diff": rng.normal(0, 80, 10),
        }
    ).to_parquet(features / "upcoming_features_serie_a.parquet")
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "m.cbm").write_bytes(b"x")
    names = ["market_elo_disagreement", "is_derby", "league_avg_goals", "elo_diff"]

    result = hc.check_served_inputs({"1x2": tmp_path / "m.cbm"}, feature_names=lambda path: names)
    assert result["models"] == {"1x2": ["market_elo_disagreement"]}

    # two fixtures sharing a value prove nothing
    pd.DataFrame(
        {
            "market_elo_disagreement": [0.0] * 2,
            "is_derby": [0.0] * 2,
            "league_avg_goals": [2.7] * 2,
            "elo_diff": [1.0, 2.0],
        }
    ).to_parquet(features / "upcoming_features_serie_a.parquet")
    assert hc.check_served_inputs({"1x2": tmp_path / "m.cbm"}, feature_names=lambda path: names)["status"] == "OK"


def test_a_signed_xg_column_is_not_clipped_as_an_impossible_value():
    """goals minus xG is negative for a side scoring below its chances. The
    validator's raw-xG rule (>= 0) matched on "xg" in the name and zeroed the
    negative half of eleven such columns on every build."""
    import pandas as pd

    from features.build import _validate_features

    signed = [
        "home_goals_minus_xg_cumulative",
        "away_goals_conceded_minus_xga_cumulative",
        "home_adj_xg_balance_5",
        "goal_total_vs_xg",
        "home_es_goals_minus_xg_15",
        "away_es_conceded_minus_xga_15",
        "xg_diff",
    ]
    frame = pd.DataFrame({name: [-1.5, 0.0, 2.25] for name in signed})
    frame["home_roll_5_xg_for"] = [-0.01, 0.9, 1.4]  # a raw xG average: a negative IS impossible
    out = _validate_features(frame.copy())
    for name in signed:
        assert list(out[name]) == [-1.5, 0.0, 2.25], name
    assert list(out["home_roll_5_xg_for"]) == [0.0, 0.9, 1.4]


# ---------------------------------------------------------------------------
# served rows are kept and put next to the rows the models are then trained on
# ---------------------------------------------------------------------------


def _served(match_ids, dates, built_at, **cols) -> pd.DataFrame:
    return pd.DataFrame({"match_id": match_ids, "match_date": pd.to_datetime(dates), "built_at": built_at, **cols})


def test_the_archive_keeps_the_last_row_each_fixture_was_served_as(monkeypatch, tmp_path):
    from features import build as fb

    monkeypatch.setattr(fb, "upcoming_features_path", lambda league: tmp_path / f"upcoming_features_{league}.parquet")
    now = pd.Timestamp("2026-12-05T08:00:00Z")
    first = _served(["a", "b"], ["2026-12-05", "2026-12-06"], "2026-12-04T08:00:00+00:00", elo_diff=[10.0, 20.0])
    assert fb.archive_served_rows(first, "serie_a", pd.Timestamp("2026-12-04T08:00:00Z")) == 2

    # the next day: "a" has kicked off and is no longer a fixture, "b" is rebuilt, "c" is new
    second = _served(["b", "c"], ["2026-12-06", "2026-12-12"], "2026-12-05T08:00:00+00:00", elo_diff=[21.0, 30.0])
    assert fb.archive_served_rows(second, "serie_a", now) == 3

    held = pd.read_parquet(fb.served_rows_path("serie_a")).set_index("match_id")
    assert held.loc["a", "elo_diff"] == 10.0  # the row "a" was last served as
    assert held.loc["b", "elo_diff"] == 21.0  # replaced by the newer build
    assert held.loc["b", "built_at"].startswith("2026-12-05")
    assert fb.served_rows_path("serie_a").parent == tmp_path

    # a row long past its match is dropped
    later = pd.Timestamp("2027-02-20T08:00:00Z")
    third = _served(["z"], ["2027-02-21"], later.isoformat(), elo_diff=[1.0])
    assert fb.archive_served_rows(third, "serie_a", later) == 1


def test_a_failed_archive_never_fails_the_build(monkeypatch, tmp_path):
    from features import build as fb

    def full_disk(df, path):
        raise OSError("No space left on device")

    monkeypatch.setattr(fb, "upcoming_features_path", lambda league: tmp_path / "u.parquet")
    monkeypatch.setattr(fb, "_atomic_to_parquet", full_disk)
    rows = _served(["a"], ["2026-12-05"], "2026-12-05T08:00:00+00:00", elo_diff=[1.0])
    assert fb.archive_served_rows(rows, "serie_a", pd.Timestamp("2026-12-05T08:00:00Z")) == 0
    assert not fb.served_rows_path("serie_a").exists()


def test_the_archive_records_how_many_results_each_row_was_built_on(monkeypatch, tmp_path):
    from features import build as fb

    monkeypatch.setattr(fb, "upcoming_features_path", lambda league: tmp_path / f"upcoming_features_{league}.parquet")
    played = pd.Series(pd.to_datetime(["2026-11-29", "2026-11-30", "2026-12-04", "2026-12-05", None]))
    rows = _served(
        ["a", "b", "c"],
        ["2026-12-05", "2026-12-06", "2026-11-29"],
        "2026-12-05T08:00:00+00:00",
        elo_diff=[1.0, 2.0, 3.0],
    )

    assert list(fb.results_known_before(rows["match_date"], played)) == [3, 4, 0]  # the match's own day is not known
    fb.archive_served_rows(rows, "serie_a", pd.Timestamp("2026-12-05T08:00:00Z"), played_dates=played)
    held = pd.read_parquet(fb.served_rows_path("serie_a")).set_index("match_id")
    assert held["known_results"].to_dict() == {"a": 3, "b": 4, "c": 0}


EARLIER = 4  # played matches dated before the compared matchday in _served_and_trained


def _signed_frame(frame: pd.DataFrame, path, code="today") -> None:
    """A training frame on file as ``build_features`` writes it: signed with the
    feature code that built it ("today" = the code's own, None = unsigned)."""
    import features.build as fb

    fb._atomic_to_parquet(frame, path, built_by=fb.feature_code_signature() if code == "today" else code)


def _served_and_trained(tmp_path, capacity_served, capacity_trained, knew=EARLIER, n=6, built_by="today",
                        frame_code="today"):
    """n matches of 2026-11-21, served and since played; EARLIER results dated before them.

    ``built_by``: the feature-code signature on the kept rows ("today" = the
    code's own, None = rows kept before rows were signed). ``frame_code``: the
    same for the training frame."""
    features = tmp_path / "features"
    features.mkdir(parents=True, exist_ok=True)
    ids = [f"2026-11-21_H{i}_A{i}" for i in range(n)]
    served = _served(
        ids,
        ["2026-11-21"] * n,
        "2026-11-21T08:00:00+00:00",
        elo_diff=np.arange(n, dtype=float),
        capacity_ratio=capacity_served,
        weather_rain_sum=[0.0] * n,
        home_league_pos=[np.nan] + [3.0] * (n - 1),
    )
    if knew is not None:
        served["known_results"] = knew
    if built_by is not None:
        import features.build as fb

        served["built_by"] = fb.feature_code_signature() if built_by == "today" else built_by
    served.to_parquet(features / "served_rows_serie_a.parquet")
    before = [f"2026-11-14_P{i}_Q{i}" for i in range(EARLIER)]
    _signed_frame(pd.DataFrame(
        {
            "match_id": [*before, *ids, "2026-11-28_X_Y"],
            "match_date": pd.to_datetime(["2026-11-14"] * EARLIER + ["2026-11-21"] * n + ["2026-11-28"]),
            "home_score": [2.0] * EARLIER + [1.0] * n + [np.nan],
            "elo_diff": [0.0] * EARLIER + [*np.arange(n, dtype=float), 9.0],
            "capacity_ratio": [0.5] * EARLIER + [*capacity_trained, 0.0],
            "weather_rain_sum": [4.2] * (EARLIER + n + 1),  # the measured day, not the forecast
            "home_league_pos": [5.0] * EARLIER + [np.nan] + [3.0] * n,
        }
    ), features / "features_serie_a.parquet", code=frame_code)


def test_an_input_served_as_one_value_and_trained_on_another_is_named(monkeypatch, tmp_path):
    """capacity_ratio: 0.0 on every fixture, the real gate once the match is played."""
    from scripts.pipeline import health_check as hc

    _served_and_trained(tmp_path, [0.0] * 6, [0.83, 0.71, 0.0, 0.95, 0.66, 0.0])
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "ou.cbm").write_bytes(b"x")
    (tmp_path / "x.cbm").write_bytes(b"x")
    lists = {"ou.cbm": ["elo_diff", "capacity_ratio", "weather_rain_sum", "home_league_pos"], "x.cbm": ["elo_diff"]}

    result = hc.check_served_vs_trained(
        {"ou_2_5": tmp_path / "ou.cbm", "1x2": tmp_path / "x.cbm"}, feature_names=lambda path: lists[path.name]
    )

    assert result["status"] == "WARNING"
    assert result["models"] == {"ou_2_5": ["capacity_ratio"]}  # not the forecast weather, not the shared NaN
    assert result["differs"] == {"capacity_ratio": 4} and result["matches"] == 6
    assert "capacity_ratio 4/6" in result["detail"]


def test_rows_that_agree_pass_and_too_few_matches_say_so(monkeypatch, tmp_path):
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    assert hc.check_served_vs_trained({})["status"] == "OK"  # nothing kept yet
    (tmp_path / "ou.cbm").write_bytes(b"x")
    models, names = {"ou_2_5": tmp_path / "ou.cbm"}, (lambda path: ["elo_diff", "capacity_ratio", "home_league_pos"])

    same = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    _served_and_trained(tmp_path, same, same)
    clean = hc.check_served_vs_trained(models, feature_names=names)
    assert clean["status"] == "OK" and clean["matches"] == 6 and "6 played matches" in clean["detail"]

    # one odd match in six is under the share: noted nowhere, not a pattern
    _served_and_trained(tmp_path, same, [0.5, 0.6, 0.7, 0.8, 0.9, 0.2])
    assert hc.check_served_vs_trained(models, feature_names=names)["status"] == "OK"

    # three played matches cannot say anything either way
    _served_and_trained(tmp_path, [0.0] * 3, [0.8] * 3, n=3)
    few = hc.check_served_vs_trained(models, feature_names=names)
    assert few["status"] == "OK" and few["matches"] == 3 and "5 needed" in few["detail"]


def test_a_row_built_before_an_earlier_result_landed_is_counted_not_compared(monkeypatch, tmp_path):
    """Built the evening before, or on a day ESPN refused the ingest: the row lacks a
    result the frame rightly has. That is a late build, not a leaking input, and no
    calendar can tell (a build at 21:56 in New York is already match day in Rome)."""
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "ou.cbm").write_bytes(b"x")
    models, names = {"ou_2_5": tmp_path / "ou.cbm"}, (lambda path: ["capacity_ratio"])

    _served_and_trained(tmp_path, [0.0] * 6, [0.8] * 6, knew=EARLIER - 1)
    early = hc.check_served_vs_trained(models, feature_names=names)
    assert early["status"] == "OK" and early["matches"] == 0 and early["served_early"] == 6
    assert "6 served before an earlier result had landed" in early["detail"]

    # rows kept before the count existed say nothing about what they knew
    _served_and_trained(tmp_path, [0.0] * 6, [0.8] * 6, knew=None)
    old = hc.check_served_vs_trained(models, feature_names=names)
    assert old["status"] == "OK" and old["matches"] == 0 and old["uncounted"] == 6

    # the same rows, built on the results the frame has: now the difference is a finding
    _served_and_trained(tmp_path, [0.0] * 6, [0.8] * 6)
    assert hc.check_served_vs_trained(models, feature_names=names)["status"] == "WARNING"


def test_a_row_built_by_earlier_feature_code_is_counted_not_compared(monkeypatch, tmp_path):
    """The training row is always today's code. Five rows served with a
    matchweek one too high went on naming the points pace after the fix, for
    the 45 days a served row is kept: nobody could tell whether it had worked.
    Rows are compared only when built by the code that builds them now."""
    import features.build as fb
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "ou.cbm").write_bytes(b"x")
    models, names = {"ou_2_5": tmp_path / "ou.cbm"}, (lambda path: ["capacity_ratio"])

    _served_and_trained(tmp_path, [0.0] * 6, [0.8] * 6, built_by="0123456789ab")
    earlier = hc.check_served_vs_trained(models, feature_names=names)
    assert earlier["status"] == "OK" and earlier["matches"] == 0 and earlier["earlier_code"] == 6
    assert "6 built by earlier feature code" in earlier["detail"]

    # rows kept before rows were signed: nobody knows which code built them
    _served_and_trained(tmp_path, [0.0] * 6, [0.8] * 6, built_by=None)
    unsigned = hc.check_served_vs_trained(models, feature_names=names)
    assert unsigned["status"] == "OK" and unsigned["earlier_code"] == 6

    # built by today's code and still different: the finding stands
    _served_and_trained(tmp_path, [0.0] * 6, [0.8] * 6)
    found = hc.check_served_vs_trained(models, feature_names=names)
    assert found["status"] == "WARNING" and found["earlier_code"] == 0

    # the frame is held to the same signature: a training row of earlier code
    # differs from a served row of today's wherever the code was changed
    monkeypatch.setattr(hc, "_feature_code_age_hours", lambda: 0.2)
    for code in ("0123456789ab", None):
        _served_and_trained(tmp_path, [0.0] * 6, [0.8] * 6, frame_code=code)
        waiting = hc.check_served_vs_trained(models, feature_names=names)
        assert waiting["status"] == "OK" and waiting["matches"] == 0
        assert "once the settlement job has built it again" in waiting["detail"]

    # the signature is the code's: it moves when the epoch is bumped
    assert len(fb.feature_code_signature()) == 12
    fb.feature_code_signature.cache_clear()
    before = fb.feature_code_signature()
    monkeypatch.setattr(fb, "SERVED_ROWS_EPOCH", "another day")
    fb.feature_code_signature.cache_clear()
    assert fb.feature_code_signature() != before
    monkeypatch.undo()
    fb.feature_code_signature.cache_clear()
    assert fb.feature_code_signature() == before


def test_a_frame_left_behind_its_code_is_a_warning_and_starts_the_blind_clock(monkeypatch, tmp_path):
    """Both checks that need a frame of today's code said "OK, compared once it
    is built again (the daily run does)". No scheduled run did: after a change
    under features/ the frame waited for the next result, two weeks in a winter
    break, and the early return sat before the clock that says how long
    nothing has been compared."""
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "ou.cbm").write_bytes(b"x")
    models, names = {"ou_2_5": tmp_path / "ou.cbm"}, (lambda path: ["capacity_ratio"])
    _served_and_trained(tmp_path, [0.0] * 6, [0.8] * 6, frame_code="0123456789ab")

    monkeypatch.setattr(hc, "_feature_code_age_hours", lambda: 0.1)
    due = hc.check_served_vs_trained(models, feature_names=names)
    assert due["status"] == "OK" and due["blind_days"] == 0.0
    state = json.loads((tmp_path / "monitoring" / "served_vs_trained.json").read_text())
    assert "blind_since" in state          # the clock runs from the first look that could not compare

    monkeypatch.setattr(hc, "_feature_code_age_hours", lambda: hc.FRAME_BEHIND_CODE_MAX_H)
    late = hc.check_served_vs_trained(models, feature_names=names)
    assert late["status"] == "WARNING" and late["matches"] == 0
    assert "earlier feature code (0123456789ab" in late["detail"] and "has not built one" in late["detail"]

    monkeypatch.setattr(hc, "_feature_code_age_hours", lambda: float("inf"))   # the folder cannot be read
    assert hc.check_served_vs_trained(models, feature_names=names)["status"] == "WARNING"


def test_a_file_built_across_a_code_change_is_not_signed(monkeypatch, tmp_path, caplog):
    """The signature was taken at its first call, which in a frame build came
    after the build, at the write. An edit under features/ that landed while
    the settlement job was rebuilding left a frame of the OLD code signed with
    the NEW signature: the replay accepted it and named every column the edit
    had changed, and nothing asked for a rebuild."""
    fb, code = _features_copy(monkeypatch, tmp_path)
    try:
        loaded = fb.feature_code_signature()            # pinned when the code is loaded
        assert fb.signature_of_this_build() == loaded
        frame = tmp_path / "frame.parquet"
        fb._atomic_to_parquet(pd.DataFrame({"a": [1]}), frame, built_by=fb.signature_of_this_build())
        assert fb.frame_built_by(frame) == loaded

        (code / "form.py").write_text("def points(row):\n    return 2 * row.wins + row.draws\n")   # mid-build
        with caplog.at_level("WARNING"):
            assert fb.signature_of_this_build() is None
        assert "changed while this was being built" in caplog.text
        fb._atomic_to_parquet(pd.DataFrame({"a": [1]}), frame, built_by=fb.signature_of_this_build())
        assert not fb.frame_built_by(frame)             # a frame of no code: built again by the next run
        assert fb.frame_built_by(frame) != fb.feature_code_on_disk()
    finally:
        monkeypatch.undo()
        fb.feature_code_signature.cache_clear()


def test_the_signature_is_pinned_when_the_code_is_loaded():
    """Not at the first write: `features.build` hashes its folder as it is
    imported, so the first caller reads a value that was already there."""
    import features.build as fb

    from pathlib import Path

    source = Path(fb.__file__).read_text()
    tail = source[source.index("def signature_of_this_build"):]
    tail = tail[:tail.index("\ndef ", 10)]
    assert "\nfeature_code_signature()" in tail, "the module no longer pins the signature at import"
    for write in ("built_by=feature_code_signature()", 'feats["built_by"] = feature_code_signature()'):
        assert write not in source, "a build signs with signature_of_this_build(), which checks the code did not move"


def test_no_replay_of_the_frame_on_file_is_told_apart_from_a_replay_that_named_nothing(monkeypatch, tmp_path):
    """`replay_named_columns` answers [] for both. The retrain asks `replay_gap`."""
    import features.build as fb
    from ml import feature_selection as fs

    frame = tmp_path / "features_serie_a.parquet"
    _signed_frame(pd.DataFrame({"match_id": ["a"], "home_score": [1.0]}), frame)
    monkeypatch.setattr(fs, "SERVED_REPLAY_FRAME", frame)
    assert fs.replay_gap() == "no replay on file"
    fs.SERVED_REPLAY_PATH.parent.mkdir(parents=True, exist_ok=True)
    fs.SERVED_REPLAY_PATH.write_text("{not json")
    assert fs.replay_gap() == "the replay file cannot be read"
    good = {"built_by": fb.feature_code_signature(), "frame": fs.frame_identity(frame), "differs": {}}
    fs.SERVED_REPLAY_PATH.write_text(json.dumps(good))
    assert fs.replay_gap() == "" and fs.replay_named_columns() == []
    fs.SERVED_REPLAY_PATH.write_text(json.dumps(good | {"built_by": "0123456789ab"}))
    assert fs.replay_gap() == "the replay on file is of earlier feature code"
    fs.SERVED_REPLAY_PATH.write_text(json.dumps(good | {"frame": [1, 2]}))
    assert fs.replay_gap() == "the replay on file is of another frame than the one on file"


def _features_copy(monkeypatch, tmp_path):
    """features.build looking at a folder of two small modules; returns (fb, folder)."""
    import features.build as fb

    code = tmp_path / "features"
    code.mkdir()
    (code / "build.py").write_text("x = 1\n")
    (code / "form.py").write_text('def points(row):\n    """Three for a win."""\n    return 3 * row.wins + row.draws\n')
    monkeypatch.setattr(fb, "__file__", str(code / "build.py"))
    fb.feature_code_signature.cache_clear()
    return fb, code


def test_the_signature_is_of_what_the_code_does_not_of_its_bytes(monkeypatch, tmp_path):
    """It was a hash of the bytes: a comment, a docstring or a formatter pass
    made every kept row "built by earlier code", and on a day with seventeen
    commits under features/ no played match could be compared with its
    training row. The check said OK over nothing."""
    fb, code = _features_copy(monkeypatch, tmp_path)
    try:
        before = fb.feature_code_on_disk()
        (code / "form.py").write_text(
            "def points(row):\n    \"\"\"Three points for a win, one for a draw.\"\"\"\n"
            "    # the league's rule since 1994-95\n    return (3 * row.wins\n            + row.draws)\n")
        assert fb.feature_code_on_disk() == before  # a docstring, a comment, a line break
        (code / "form.py").write_text("def points(row):\n    return 2 * row.wins + row.draws\n")
        assert fb.feature_code_on_disk() != before  # what it computes
        (code / "form.py").write_text("def points(row:\n")
        assert len(fb.feature_code_on_disk()) == 12  # a module that does not parse is its bytes, not a crash
    finally:
        monkeypatch.undo()
        fb.feature_code_signature.cache_clear()


def test_a_process_that_loaded_earlier_code_builds_no_fixture_rows(monkeypatch, tmp_path, caplog):
    """The dashboard is a process that lives for weeks. Started before an edit,
    it called rows of the new code stale, built them again with the old code in
    its memory and stamped them with the old signature, for the next fresh
    process to build a third time."""
    fb, code = _features_copy(monkeypatch, tmp_path)
    try:
        loaded = fb.feature_code_signature()        # what this process started with
        assert fb.runs_the_code_on_disk()
        (code / "form.py").write_text("def points(row):\n    return 2 * row.wins + row.draws\n")
        assert fb.feature_code_signature() == loaded and not fb.runs_the_code_on_disk()

        asked = []
        monkeypatch.setattr("scripts.utils.match_timing._load_sofascore_fixtures", lambda *a, **k: asked.append(1) or [])
        with caplog.at_level("WARNING"):
            assert fb.build_upcoming_feature_rows() == {}
        assert asked == [] and "loaded the feature code before it was last changed" in caplog.text

        # and the rows a fresh process built are not stale to it: the rule reads the disk
        served = tmp_path / "upcoming_features_serie_a.parquet"
        pd.DataFrame({"match_id": ["a"], "built_by": [fb.feature_code_on_disk()]}).to_parquet(served)
        monkeypatch.setattr(fb, "upcoming_features_path", lambda league: served)
        monkeypatch.setattr(fb, "upcoming_rows_sources", lambda league: [tmp_path / "no_frame", tmp_path / "no_cup"])
        assert fb.upcoming_rows_stale() is None
        pd.DataFrame({"match_id": ["a"], "built_by": [loaded]}).to_parquet(served)
        assert fb.upcoming_rows_stale() == "built by earlier feature code"
    finally:
        monkeypatch.undo()
        fb.feature_code_signature.cache_clear()


def test_a_long_stretch_with_nothing_comparable_is_said(monkeypatch, tmp_path):
    """A row is never built again once its match is played, so every change
    under features/ makes the rows kept before it uncomparable. One change
    costs the days to the next round; changes that come faster than rounds are
    played left the check saying "OK, not compared" for as long as they did."""
    from datetime import timedelta

    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "ou.cbm").write_bytes(b"x")
    models, names = {"ou_2_5": tmp_path / "ou.cbm"}, (lambda path: ["capacity_ratio"])
    start = hc.now_utc()
    clock = {"now": start}
    monkeypatch.setattr(hc, "now_utc", lambda: clock["now"])

    _served_and_trained(tmp_path, [0.8] * 6, [0.8] * 6)
    assert hc.check_served_vs_trained(models, feature_names=names)["status"] == "OK"   # compared today

    _served_and_trained(tmp_path, [0.8] * 6, [0.8] * 6, built_by="0123456789ab")       # the code changed
    clock["now"] = start + timedelta(days=6)
    week = hc.check_served_vs_trained(models, feature_names=names)
    assert week["status"] == "OK" and 5.9 < week["blind_days"] < 6.1                   # the days to the next round

    clock["now"] = start + timedelta(days=hc.SERVED_TRAINED_BLIND_DAYS + 1)
    blind = hc.check_served_vs_trained(models, feature_names=names)
    assert blind["status"] == "WARNING" and blind["earlier_code"] == 6
    assert "no played match has been compared with its training row for 22 days" in blind["detail"]

    _served_and_trained(tmp_path, [0.8] * 6, [0.8] * 6)                                # a round served by today's code
    assert hc.check_served_vs_trained(models, feature_names=names)["status"] == "OK"
    _served_and_trained(tmp_path, [0.8] * 6, [0.8] * 6, built_by="0123456789ab")
    assert hc.check_served_vs_trained(models, feature_names=names)["blind_days"] < 0.001  # the clock starts again


def test_the_blind_stretch_is_said_whatever_left_the_played_matches_out(monkeypatch, tmp_path):
    """The warning asked for five rows of EARLIER CODE. Six played matches on
    file, every one served before an earlier result had landed (the rows not
    following the results for three weeks), or three of each kind, compared
    nothing for as long as it lasted and said OK. What is asked is the
    docstring's own sentence: played matches on file and none comparable."""
    from datetime import timedelta

    import features.build as fb
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "ou.cbm").write_bytes(b"x")
    models, names = {"ou_2_5": tmp_path / "ou.cbm"}, (lambda path: ["capacity_ratio"])
    start = hc.now_utc()
    clock = {"now": start}
    monkeypatch.setattr(hc, "now_utc", lambda: clock["now"])
    late = start + timedelta(days=hc.SERVED_TRAINED_BLIND_DAYS + 1)

    def after_three_weeks(n=6, **rows):
        (tmp_path / "monitoring" / "served_vs_trained.json").unlink(missing_ok=True)
        _served_and_trained(tmp_path, [0.8] * n, [0.8] * n, n=n, **rows)
        clock["now"] = start
        first = hc.check_served_vs_trained(models, feature_names=names)
        clock["now"] = late
        return first, hc.check_served_vs_trained(models, feature_names=names)

    first, early = after_three_weeks(knew=EARLIER - 1)                # every row built before a result landed
    assert first["status"] == "OK" and first["served_early"] == 6
    assert early["status"] == "WARNING" and early["earlier_code"] == 0 and early["served_early"] == 6
    assert "for 22 days" in early["detail"] and "not following the results" in early["detail"]
    assert "feature code has changed" not in early["detail"]          # the reason given is the one that holds

    today = fb.feature_code_signature()
    _, mixed = after_three_weeks(built_by=["0123456789ab"] * 3 + [today] * 3, knew=[EARLIER] * 3 + [EARLIER - 1] * 3)
    assert mixed["status"] == "WARNING" and mixed["earlier_code"] == 3 and mixed["served_early"] == 3

    _, old = after_three_weeks(knew=None)                             # kept before results were counted
    assert old["status"] == "WARNING" and old["uncounted"] == 6

    # three played matches on file say nothing either way, however long it lasts:
    # a break in the calendar is not a blind check
    _, quiet = after_three_weeks(n=3)
    assert quiet["status"] == "OK" and quiet["matches"] == 3 and quiet["blind_days"] > hc.SERVED_TRAINED_BLIND_DAYS


def test_fixtures_served_but_not_kept_is_a_warning(monkeypatch, tmp_path):
    """archive_served_rows never fails the build; a comparison nobody feeds must not read as a pass."""
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "ou.cbm").write_bytes(b"x")
    models, names = {"ou_2_5": tmp_path / "ou.cbm"}, (lambda path: ["capacity_ratio"])
    same = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    _served_and_trained(tmp_path, same, same)
    served = tmp_path / "features" / "upcoming_features_serie_a.parquet"

    # the served file is from the build the archive last saw: fed
    _served(["x"], ["2026-11-28"], "2026-11-21T08:00:00+00:00", elo_diff=[1.0]).to_parquet(served)
    assert hc.check_served_vs_trained(models, feature_names=names)["status"] == "OK"

    # a newer build was served and the archive did not move
    _served(["x"], ["2026-11-28"], "2026-11-22T08:00:00+00:00", elo_diff=[1.0]).to_parquet(served)
    stale = hc.check_served_vs_trained(models, feature_names=names)
    assert stale["status"] == "WARNING" and "not kept" in stale["detail"] and "2026-11-21" in stale["detail"]

    # no archive at all beside a served file
    (tmp_path / "features" / "served_rows_serie_a.parquet").unlink()
    never = hc.check_served_vs_trained(models, feature_names=names)
    assert never["status"] == "WARNING" and "kept never" in never["detail"]


def test_a_check_that_cannot_run_does_not_pass(monkeypatch, tmp_path):
    from scripts.pipeline import health_check as hc

    _served_and_trained(tmp_path, [0.0] * 6, [0.8] * 6)
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "ou.cbm").write_bytes(b"x")

    def broken(path):
        raise RuntimeError("model file unreadable")

    failed = hc.check_served_vs_trained({"ou_2_5": tmp_path / "ou.cbm"}, feature_names=broken)
    assert failed["status"] == "WARNING" and "unreadable" in failed["detail"]


# ---------------------------------------------------------------------------
# a blank input is served as the number its trainer made of one
# ---------------------------------------------------------------------------


def _blank_frame():
    """Two seasons; which inputs are ever blank is the point."""
    return pd.DataFrame(
        {
            "season": ["2024-2025"] * 4 + ["2025-2026"] * 4,
            "home_roll_5_goals_scored": [
                1.0,
                2.0,
                np.nan,
                1.5,
                0.5,
                np.nan,
                2.5,
                3.0,
            ],  # rolling, blank at season start
            "h2h_home_win_rate": [0.5, np.nan, 0.6, 0.2, np.nan, 0.4, 0.9, 0.1],  # no earlier meeting
            "home_squad_value": [100.0, 200.0, 300.0, np.nan, 500.0, 700.0, 900.0, np.nan],  # a season's median
            "home_stadium_capacity": [30000.0, 40000.0, np.nan, 50000.0, 60000.0, 20000.0, np.nan, 25000.0],
            "elo_diff": [-200.0, -50.0, 0.0, 40.0, 60.0, 100.0, 150.0, 300.0],  # never blank
            "odds_B365H": [2.0, np.nan, 1.8, 2.2, np.nan, 3.0, 1.5, 2.5],  # a price: left blank
            "home_team": list("abcdefgh"),
        }
    )


def test_a_blank_takes_the_value_the_loaders_imputer_wrote_into_one():
    from ml.data import blank_fill_values

    fills = blank_fill_values(
        _blank_frame(),
        [
            "home_roll_5_goals_scored",
            "h2h_home_win_rate",
            "home_squad_value",
            "home_stadium_capacity",
            "elo_diff",
            "odds_B365H",
            "home_team",
            "nowhere",
        ],
    )

    assert fills["home_roll_5_goals_scored"] == 0.0  # not the 1.75 median serving used
    assert fills["h2h_home_win_rate"] == pytest.approx(1 / 3)
    assert fills["home_squad_value"] == 700.0  # the newest season's median, not all-time 300
    assert fills["home_stadium_capacity"] == 0.0  # what a club with no stadium on file was trained at
    assert fills["elo_diff"] == 50.0  # never blank in training: the median says least
    assert "odds_B365H" not in fills  # the imputer leaves a price blank; so does serving
    assert "home_team" not in fills and "nowhere" not in fills


def test_the_xg_regressors_rule_is_their_own_trainers():
    from ml.data import blank_fill_values, impute_by_name

    frame = _blank_frame().assign(home_elo=[1500.0, np.nan, 1600.0, 1700.0, 1550.0, 1650.0, 1750.0, 1450.0])
    fills = blank_fill_values(
        frame, ["home_squad_value", "h2h_home_win_rate", "home_stadium_capacity", "home_elo"], impute=impute_by_name
    )

    assert fills["home_squad_value"] == 0.0  # the xG trainer's imputer knows no season medians
    assert fills["h2h_home_win_rate"] == pytest.approx(1 / 3)
    assert fills["home_stadium_capacity"] == 0.0  # was served as 30,000
    assert fills["home_elo"] == 1450.0  # the trainer forward-fills an Elo


def test_an_input_the_row_lacks_and_one_it_holds_blank_are_filled_alike():
    from scripts.prediction.ensemble_prediction_engine import fill_blanks_as_trained

    names = ["elo_diff", "home_roll_5_goals_scored", "home_squad_value", "odds_B365H"]
    fills = {"elo_diff": 50.0, "home_roll_5_goals_scored": 0.0, "home_squad_value": 700.0}
    lacks = pd.DataFrame([{"elo_diff": -120.0, "extra": 1.0}])
    blank = pd.DataFrame(
        [{"odds_B365H": np.nan, "home_squad_value": np.nan, "home_roll_5_goals_scored": np.nan, "elo_diff": -120.0}]
    )

    for row in (lacks, blank):
        X = fill_blanks_as_trained(row, names, fills)
        assert list(X.columns) == names  # training order, whatever the row's
        assert X.iloc[0, :3].tolist() == [-120.0, 0.0, 700.0]
        assert np.isnan(X.iloc[0, 3])  # no trained fill: stays blank


class _Capture:
    """A model that remembers the matrix it was asked about."""

    def predict_proba(self, X):
        self.X = X
        return np.array([[0.4, 0.6]])


def test_each_predictor_serves_a_blank_as_its_trainer_filled_it():
    from scripts.prediction import ensemble_prediction_engine as eng

    row = pd.DataFrame([{"elo_diff": 80.0, "home_stadium_capacity": np.nan}])

    ou = eng.OverUnderPredictor()
    ou.models[2.5], ou.loaded = _Capture(), True
    ou.feature_names[2.5] = ["elo_diff", "home_stadium_capacity", "home_squad_value", "engine_made_flag"]
    ou._blank_fills[2.5] = {"elo_diff": 50.0, "home_stadium_capacity": 0.0, "home_squad_value": 700.0}
    assert ou.predict(row, 2.5) == 0.6
    # the row's blank, an input it lacks, and one neither the row nor the frame holds
    assert ou.models[2.5].X.iloc[0].tolist() == [80.0, 0.0, 700.0, 0.0]

    xg = eng.XGPredictor.__new__(eng.XGPredictor)
    xg.feature_names = ["home_stadium_capacity", "elo_diff", "home_form_points_5", "nowhere"]
    xg._blank_fills = {"home_stadium_capacity": 0.0, "home_form_points_5": 7.0}
    # 30,000 and 5.0 were the "sensible defaults"; the trainer wrote 0.0 into the first blank
    assert xg._prepare_features(row).iloc[0].tolist() == [0.0, 80.0, 7.0, 0.0]

    clf = eng.MLClassifier.__new__(eng.MLClassifier)
    clf.feature_names = ["elo_diff", "home_stadium_capacity", "home_roll_5_goals_scored", "_has_odds"]
    clf._blank_fills = {"home_stadium_capacity": 0.0, "home_roll_5_goals_scored": 0.0}
    X = clf._prepare_features(row)
    assert list(X.columns) == clf.feature_names
    assert X.iloc[0].tolist() == [80.0, 0.0, 0.0, 0.0]  # the rolling blank is 0.0, not a league median


# ---------------------------------------------------------------------------
# what the engine does to the row on the way to the models
# ---------------------------------------------------------------------------


def _replay_world(monkeypatch, tmp_path, day="2026-12-06"):
    """A frame on file and a last played day; returns (hc, frame path)."""
    from scripts.pipeline import health_check as hc

    from ml import feature_selection as fs

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(hc, "_day_to_replay", lambda: day)
    frame = tmp_path / "features" / "features_serie_a.parquet"
    frame.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(fs, "SERVED_REPLAY_FRAME", frame)
    _signed_frame(pd.DataFrame({"match_id": ["a"], "home_score": [1.0]}), frame)
    return hc, frame


def test_the_day_replayed_is_the_busiest_recent_one_and_the_earlier_of_a_tie(monkeypatch, tmp_path):
    """Not the last: a round's later day is where "the round after the last one
    played" is wrong, and only a day with results after it can show a training
    value that reads a later result."""
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    assert hc._day_to_replay() is None  # no match table

    def table(days: dict[str, int], unplayed: str | None = None) -> None:
        dates = [d for d, n in days.items() for _ in range(n)]
        scores = [1.0] * len(dates)
        if unplayed:
            dates, scores = [*dates, unplayed, unplayed, unplayed, unplayed, unplayed], [*scores, *[np.nan] * 5]
        (tmp_path / "parsed").mkdir(exist_ok=True)
        pd.DataFrame({"match_date": pd.to_datetime(dates), "home_score": scores}).to_parquet(
            tmp_path / "parsed" / "matches.parquet")

    table({"2026-11-22": 6, "2026-11-28": 3, "2026-11-29": 4, "2026-11-30": 2, "2026-12-05": 3, "2026-12-06": 2})
    assert hc._day_to_replay() == "2026-11-29"  # 22 November had more and is outside the window
    table({"2026-11-29": 4, "2026-12-05": 4, "2026-12-06": 2}, unplayed="2026-12-07")
    assert hc._day_to_replay() == "2026-11-29"  # a tie: the one with more results after it; fixtures are not a day
    table({"2026-12-06": 2})
    assert hc._day_to_replay() == "2026-12-06"
    pd.DataFrame({"match_date": pd.to_datetime(["2026-12-07"]), "home_score": [np.nan]}).to_parquet(
        tmp_path / "parsed" / "matches.parquet")
    assert hc._day_to_replay() is None  # nothing played yet


def test_a_played_day_is_replayed_once_and_again_when_the_day_the_code_or_the_frame_moves(monkeypatch, tmp_path):
    from features import build as fb
    from ml import feature_selection as fs

    hc, frame = _replay_world(monkeypatch, tmp_path)
    days = []

    def measure(day):
        days.append(day)
        return {"day": day, "matches": 5, "columns": 866, "differs": {}}

    first = hc.check_served_replay(measure)
    assert first["status"] == "OK" and first["matches"] == 5 and "all 866 model-eligible columns" in first["detail"]
    assert hc.check_served_replay(measure)["status"] == "OK" and days == ["2026-12-06"]  # kept: 45 s, not every 30 min
    assert json.loads(fs.SERVED_REPLAY_PATH.read_text())["built_by"] == fb.feature_code_signature()

    monkeypatch.setattr(hc, "_day_to_replay", lambda: "2026-12-07")  # a new played day
    hc.check_served_replay(measure)
    assert days == ["2026-12-06", "2026-12-07"]

    # the frame built again (a result ingested): replayed on the new one
    _signed_frame(pd.DataFrame({"match_id": ["a", "b"], "home_score": [1.0, 2.0]}), frame)
    hc.check_served_replay(measure)
    assert len(days) == 3
    assert json.loads(fs.SERVED_REPLAY_PATH.read_text())["frame"] == fs.frame_identity(frame)

    # a feature module edited: the frame on file is the earlier code's. Fixture
    # rows of today's code beside it differ wherever the code was changed; the
    # first version took that replay and filed every fixed column under
    # today's signature, for the trainers to leave out
    monkeypatch.setattr(fb, "feature_code_signature", lambda: "0123456789ab")
    monkeypatch.setattr(fb, "feature_code_on_disk", lambda: "0123456789ab")
    monkeypatch.setattr(hc, "_feature_code_age_hours", lambda: 0.2)
    waiting = hc.check_served_replay(measure)
    assert len(days) == 3 and waiting["status"] == "OK"
    assert "a played day is replayed on it once the settlement job has built it again" in waiting["detail"]
    assert fs.replay_named_columns() == [] and fs.replay_gap() == "the replay on file is of earlier feature code"
    # ... and a rebuild that is hours late is no longer "OK, waiting"
    monkeypatch.setattr(hc, "_feature_code_age_hours", lambda: hc.FRAME_BEHIND_CODE_MAX_H + 1)
    late = hc.check_served_replay(measure)
    assert len(days) == 3 and late["status"] == "WARNING" and "has not built one" in late["detail"]
    _signed_frame(pd.DataFrame({"match_id": ["a", "b"], "home_score": [1.0, 2.0]}), frame)  # built by the new code
    hc.check_served_replay(measure)
    assert len(days) == 4

    # a frame nobody signed (written before frames were): the same wait
    pd.DataFrame({"match_id": ["a"], "home_score": [1.0]}).to_parquet(frame)
    assert "code nobody signed" in hc.check_served_replay(measure)["detail"] and len(days) == 4

    # and a process that loaded the code before its last change replays nothing
    _signed_frame(pd.DataFrame({"match_id": ["a"], "home_score": [1.0]}), frame)
    monkeypatch.setattr(fb, "feature_code_on_disk", lambda: "ba9876543210")
    assert "nothing replayed here" in hc.check_served_replay(measure)["detail"] and len(days) == 4


def test_a_column_built_differently_is_named_with_the_model_that_reads_it(monkeypatch, tmp_path):
    hc, _ = _replay_world(monkeypatch, tmp_path)
    monkeypatch.setattr(hc, "_active_models", lambda: {"ou_2_5": tmp_path / "ou.cbm", "xg_home": tmp_path / "xg.cbm"})
    (tmp_path / "ou.cbm").write_bytes(b"model")
    (tmp_path / "xg.cbm").write_bytes(b"model")
    reads = {"ou.cbm": ["home_ppg_pace", "elo_diff"], "xg.cbm": ["elo_diff"]}
    found = hc.check_served_replay(
        lambda day: {"day": day, "matches": 5, "columns": 866,
                     "differs": {"home_ppg_pace": 5, "away_ppg_pace": 5, "home_relegation_gap": 2}},
        feature_names=lambda path: reads[path.name],
    )
    assert found["status"] == "WARNING" and found["models"] == {"ou_2_5": ["home_ppg_pace"]}
    assert "3 of 866 model-eligible columns" in found["detail"] and "5 match(es) of 2026-12-06" in found["detail"]
    assert "away_ppg_pace 5/5, home_ppg_pace 5/5, home_relegation_gap 2/5" in found["detail"]
    assert "read by ou_2_5 (home_ppg_pace)" in found["detail"]

    # nobody reads one: still said, because the next retrain may select it
    monkeypatch.setattr(hc, "_active_models", lambda: {})
    quiet = hc.check_served_replay(lambda day: {})  # kept: not measured again
    assert quiet["status"] == "WARNING" and "no model on file reads one" in quiet["detail"]


def test_a_replay_that_failed_or_found_no_match_keeps_nothing(monkeypatch, tmp_path):
    """A failure is not a pass, and neither is kept: the next cycle asks again."""
    from ml import feature_selection as fs

    hc, _ = _replay_world(monkeypatch, tmp_path)

    def broken(day):
        raise RuntimeError("no rows survived the pipeline")

    failed = hc.check_served_replay(broken)
    assert failed["status"] == "WARNING" and "RuntimeError: no rows survived the pipeline" in failed["detail"]
    assert not fs.SERVED_REPLAY_PATH.exists()

    # the match table holds the day and the frame does not yet (a build behind)
    behind = hc.check_served_replay(lambda day: {"day": day, "matches": 0, "columns": 0, "differs": {}})
    assert behind["status"] == "OK" and "does not hold the matches of 2026-12-06 yet" in behind["detail"]
    assert not fs.SERVED_REPLAY_PATH.exists()

    monkeypatch.setattr(hc, "_day_to_replay", lambda: None)
    assert hc.check_served_replay(broken)["status"] == "OK"  # nothing played yet: nothing to replay


def test_no_trainer_selects_a_column_the_replay_named_while_the_code_is_the_same(monkeypatch, tmp_path, caplog):
    """The retrain of 2026-12-06 selected the points pace for O/U 2.5 and both
    xG regressors while a fixture was served it a matchweek out. And a finding
    of earlier feature code is not today's: the fix would stay locked out."""
    from features import build as fb
    from ml import feature_selection as fs

    names = [*SERVED, "home_ppg_pace", "away_ppg_pace"]
    assert unserved_columns(names) == []  # no replay on file
    on_file = tmp_path / "features_serie_a.parquet"
    on_file.write_bytes(b"the frame the replay was taken on")
    monkeypatch.setattr(fs, "SERVED_REPLAY_FRAME", on_file)
    fs.SERVED_REPLAY_PATH.parent.mkdir(parents=True, exist_ok=True)
    found = {"built_by": fb.feature_code_signature(), "frame": fs.frame_identity(on_file),
             "differs": {"home_ppg_pace": 5, "away_ppg_pace": 5}}
    fs.SERVED_REPLAY_PATH.write_text(json.dumps(found))
    assert fs.replay_named_columns() == ["away_ppg_pace", "home_ppg_pace"]
    assert unserved_columns(names) == ["home_ppg_pace", "away_ppg_pace"]
    frame = pd.DataFrame(np.ones((3, len(names))), columns=names)
    with caplog.at_level("WARNING"):
        assert exclude_odds(frame, names)[1] == SERVED
    assert "away_ppg_pace, home_ppg_pace" in caplog.text  # by name: a retrain on fewer columns says which

    fs.SERVED_REPLAY_PATH.write_text(json.dumps(found | {"built_by": "0123456789ab"}))
    assert fs.replay_named_columns() == [] and unserved_columns(names) == []
    fs.SERVED_REPLAY_PATH.write_text("not json")
    assert fs.replay_named_columns() == []

    # a finding on another frame is not this frame's: a replay that failed, or
    # compared nothing, leaves the file of the build before, and the trainers
    # went on dropping what that one had named
    fs.SERVED_REPLAY_PATH.write_text(json.dumps(found))
    on_file.write_bytes(b"the frame built again, one more result in it")
    assert fs.replay_named_columns() == [] and unserved_columns(names) == []
    on_file.unlink()
    assert fs.replay_named_columns() == []


def test_the_replays_comparison_names_a_column_for_each_way_two_builds_differ():
    """The comparison itself had no test: every replay test handed the check a
    finished measurement."""
    from scripts.pipeline import health_check as hc

    trained = pd.DataFrame({
        "same": [1.0, 2.0, 3.0],
        "both_blank": [1.0, np.nan, 3.0],
        "float_noise": [0.1 + 0.2, 1e9, 3.0],
        "one_differs": [1.0, 2.0, 3.0],
        "blank_when_served": [1.0, 2.0, 3.0],
        "filled_when_served": [np.nan, 2.0, 3.0],
        "not_a_number_when_served": [1.0, 2.0, 3.0],
        "no_such_column_for_a_fixture": [1.0, np.nan, 3.0],
        "whole_number": [1, 2, 3],
    }, index=["a", "b", "c"])
    served = pd.DataFrame({
        "same": [1.0, 2.0, 3.0],
        "both_blank": [1.0, np.nan, 3.0],
        "float_noise": [0.3, 1e9 + 1.0, 3.0],
        "one_differs": [1.0, 2.5, 3.0],
        "blank_when_served": [np.nan, np.nan, 3.0],
        "filled_when_served": [0.0, 2.0, 3.0],
        "not_a_number_when_served": ["1.0", "two", 3.0],
        "whole_number": [1.0, 2.0, 4.0],
    }, index=["a", "b", "c"])
    assert hc.columns_built_differently(served, trained, list(trained.columns)) == {
        "one_differs": 1,
        "blank_when_served": 2,             # a blank beside a number is a difference
        "filled_when_served": 1,            # and so is 0 beside a blank: 0 is a measurement
        "not_a_number_when_served": 1,      # "1.0" is 1.0; "two" is a blank on its side
        "no_such_column_for_a_fixture": 3,  # every row, the blank one too
        "whole_number": 1,
    }


def test_a_replayed_fixture_carries_the_calendars_matchweek_as_a_served_one_does(monkeypatch, tmp_path):
    """The replay handed the pipeline no matchweek, so every replayed fixture
    took the fallback (the home side's n-th match in the played table): "no
    column differs" said nothing about the number production serves."""
    import features.build as fb

    hc, frame = _replay_world(monkeypatch, tmp_path)
    played = pd.DataFrame({
        "match_id": ["m1", "m2", "m0"], "home_team": ["Inter", "Genoa", "Roma"], "away_team": ["Torino", "Parma", "Lazio"],
        "match_date": pd.to_datetime(["2026-12-06", "2026-12-06", "2026-11-29"]), "season": "2026-2027",
        "home_score": [2.0, 1.0, 0.0],
    })
    _signed_frame(played.assign(home_ppg_pace=[1.5, 1.0, 2.0]), frame)
    monkeypatch.setattr(fb, "_load_historical_matches", lambda league: played)
    monkeypatch.setattr(fb, "get_ml_feature_columns", lambda df: ["home_ppg_pace"])
    asked = {}

    def calendar(now, horizon_days=None, **kwargs):
        asked["from"], asked["days"] = now, horizon_days
        return [{"home_team": "Inter", "away_team": "Torino", "league": "serie_a", "matchweek": 14},
                {"home_team": "Genoa", "away_team": "Parma", "league": "serie_a", "matchweek": None},
                {"home_team": "Arsenal", "away_team": "Chelsea", "league": "premier_league", "matchweek": 15}]

    monkeypatch.setattr("scripts.utils.match_timing._load_sofascore_fixtures", calendar)
    handed = {}

    def build(fixtures, league, historical):
        handed["fixtures"], handed["known"] = fixtures.copy(), list(historical["match_id"])
        return fixtures.assign(match_id=["m1", "m2"], home_ppg_pace=[1.5, 0.9])

    monkeypatch.setattr(fb, "build_upcoming_features", build)
    found = hc._replay_played_day("2026-12-06")

    weeks = dict(zip(handed["fixtures"]["home_team"], handed["fixtures"]["matchweek"]))
    assert weeks["Inter"] == 14 and pd.isna(weeks["Genoa"])   # the calendar's count; its silence is the fallback's
    assert handed["known"] == ["m0"]                           # built on the results dated before the day
    assert asked["from"].isoformat() == "2026-12-05T18:00:00+00:00" and asked["days"] == 2
    assert found == {"day": "2026-12-06", "matches": 2, "columns": 1, "differs": {"home_ppg_pace": 1},
                     "calendar_matchweeks": 1}


def _parity_files(tmp_path):
    features = tmp_path / "features"
    features.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"home_team": ["Inter"], "away_team": ["Milan"]}).to_parquet(
        features / "upcoming_features_serie_a.parquet"
    )
    pd.DataFrame({"home_team": ["Inter"], "away_team": ["Roma"]}).to_parquet(features / "features_serie_a.parquet")
    return features / "upcoming_features_serie_a.parquet"


def test_the_engine_row_is_measured_once_per_build_and_again_when_anything_moves(monkeypatch, tmp_path):
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(hc, "_active_models", lambda: {"ou_2_5": tmp_path / "ou.cbm"})
    calls = []

    def measure():
        calls.append(1)
        return {"fixtures": 19, "models": {"ou_2_5": {"inputs": 45, "differ": {}}, "xg": {"inputs": 124, "differ": {}}}}

    assert hc.check_engine_row_parity(measure)["status"] == "OK" and calls == []  # nothing served yet
    served = _parity_files(tmp_path)

    first = hc.check_engine_row_parity(measure)
    assert first["status"] == "OK" and first["fixtures"] == 19 and "2 model(s)" in first["detail"]
    assert hc.check_engine_row_parity(measure)["status"] == "OK" and len(calls) == 1  # kept, not re-taken every 30 min
    assert (tmp_path / "monitoring" / "engine_row_parity.json").exists()

    pd.DataFrame({"home_team": ["Inter", "Napoli"], "away_team": ["Milan", "Lecce"]}).to_parquet(served)  # a new build
    hc.check_engine_row_parity(measure)
    (tmp_path / "ou.cbm").write_bytes(b"retrained")  # a new model
    hc.check_engine_row_parity(measure)
    assert len(calls) == 3


def test_a_model_fed_something_else_is_named_and_a_failed_measurement_is_not_a_pass(monkeypatch, tmp_path):
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(hc, "_active_models", lambda: {})
    _parity_files(tmp_path)

    def broken():
        raise RuntimeError("Inter v Milan was not served from its pipeline row")

    failed = hc.check_engine_row_parity(broken)
    assert failed["status"] == "WARNING" and "not served from its pipeline row" in failed["detail"]
    assert not (tmp_path / "monitoring" / "engine_row_parity.json").exists()  # so the next cycle measures again

    skewed = hc.check_engine_row_parity(
        lambda: {
            "fixtures": 19,
            "models": {
                "catboost_no_odds": {"inputs": 30, "differ": {"elo_diff": 19, "h2h_home_win_rate": 12}},
                "ou_2_5": {"inputs": 45, "differ": {}},
            },
        }
    )
    assert skewed["status"] == "WARNING" and skewed["models"] == {
        "catboost_no_odds": {"elo_diff": 19, "h2h_home_win_rate": 12}
    }
    assert "elo_diff 19/19" in skewed["detail"] and "ou_2_5" not in skewed["detail"]


def test_on_the_files_on_disk_every_model_is_fed_its_trainers_row():
    """The real engine, the real models, the fixtures being served today. Switching either
    fix off makes this fail: an overwritable pipeline row moves elo_diff on every fixture,
    the old blank defaults move home_stadium_capacity and the manager flags."""
    from config.settings import DATA_DIR, MODELS_DIR

    needed = [
        DATA_DIR / "features" / "upcoming_features_serie_a.parquet",
        DATA_DIR / "features" / "features_serie_a.parquet",
        MODELS_DIR / "universal" / "over_under" / "ou_2_5_catboost_latest.cbm",
    ]
    if not all(path.exists() for path in needed):
        pytest.skip("no served fixtures or models on disk")
    from scripts.pipeline import health_check as hc

    measured = hc._measure_engine_row_parity()

    if not measured["fixtures"]:
        pytest.skip("no fixture is being served")
    assert {"ou_2_5", "xg", "catboost_no_odds"} <= set(measured["models"])
    assert {name: m["differ"] for name, m in measured["models"].items() if m["differ"]} == {}
