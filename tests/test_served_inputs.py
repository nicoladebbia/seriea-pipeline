"""A model may only read inputs the served fixture rows carry.

The models are served ``upcoming_features_serie_a.parquet`` — the feature
pipeline run on unplayed matches. Measured 2026-12-04 on the models retrained
that day: both O/U models read one referee input each (0% filled on the 19
served fixtures, 90% in training), and the draw detector read 100 odds-derived
columns (closing prices among them) and was fed 0.0 for every one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.draw_specialist import draw_detector_features
from ml.feature_selection import exclude_odds, unserved_columns

PRICES = [
    "odds_B365H", "odds_PSCH", "odds_AvgC_gt_2.5", "pinnacle_home_prob", "market_draw_prob", "market_ou_over_prob",
    "line_vel_pin_home", "steam_move_flag", "ah_line_abs", "ou_consistency",
]
# the seven "disagreement" columns the old filter kept
FORMER_KEEP = [
    "market_elo_disagreement", "sharp_soft_home_div", "sharp_soft_draw_div", "sharp_soft_away_div",
    "odds_consistency", "odds_home_fav", "sharp_soft_x_elo",
]
REFEREE = ["ref_avg_yellows", "ref_matches_officiated", "ref_away_team_cards"]
SERVED = ["elo_diff", "home_roll_5_points", "es_xg_for_home_5", "weather_temperature_2m_min", "home_preferred_formation"]


def test_no_price_and_no_referee_column_survives_the_filter():
    names = PRICES + FORMER_KEEP + REFEREE + SERVED
    assert set(unserved_columns(names)) == set(PRICES + FORMER_KEEP + REFEREE)

    frame = pd.DataFrame(np.ones((3, len(names) + 1)), columns=[*names, "_has_weather"])
    kept_frame, kept = exclude_odds(frame, names)
    assert kept == SERVED
    assert list(kept_frame.columns) == [*SERVED, "_has_weather"]


def test_the_draw_detector_reads_no_price_and_serving_uses_the_trainers_definition():
    import inspect

    from scripts.models import retrain_draw_detector as trainer
    from scripts.prediction import ensemble_prediction_engine as engine

    row = pd.DataFrame(
        {
            "elo_diff": [-30.0, np.nan],
            "home_roll_5_points": [9.0, np.nan],
            "away_roll_5_points": [6.0, 4.0],
            "odds_B365H": [1.5, 1.5],
            "odds_B365D": [4.0, 4.0],
            "odds_B365A": [6.0, 6.0],
            "odds_PSD": [4.1, 4.1],
        }
    )
    out = draw_detector_features(row)
    added = set(out.columns) - set(row.columns)
    assert added == {
        "abs_elo_diff", "elo_close", "form_diff_abs", "total_goals_form", "goals_form_diff", "defense_parity",
        "attack_weakness", "combined_draw_tendency", "draw_tendency_product",
    }
    # the same row with other prices gives the same inputs
    repriced = row.assign(odds_B365H=9.0, odds_B365D=9.0, odds_B365A=1.1, odds_PSD=9.0)
    pd.testing.assert_frame_equal(out[sorted(added)], draw_detector_features(repriced)[sorted(added)])
    assert out["abs_elo_diff"].tolist() == [30.0, 0.0] and out["form_diff_abs"].tolist() == [3.0, 4.0]

    # one definition: neither side carries a copy of the formulas
    for source in (inspect.getsource(trainer), inspect.getsource(engine.DrawDetector)):
        assert "draw_detector_features" in source
        assert "draw_tendency_product\"] =" not in source and "odds_" not in source


class _RecordingModel:
    feature_names_ = ["elo_diff", "abs_elo_diff", "es_squad_xg90_home"]

    def __init__(self) -> None:
        self.seen: pd.DataFrame | None = None

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.seen = X
        return np.array([[0.7, 0.3]])


def test_an_input_the_served_row_lacks_reaches_the_draw_model_as_missing_not_as_zero(caplog):
    from scripts.prediction.ensemble_prediction_engine import DrawDetector

    detector = DrawDetector()
    detector.model = _RecordingModel()
    detector.feature_names = list(detector.model.feature_names_)
    detector.loaded = True

    with caplog.at_level("WARNING"):
        prob = detector.predict_draw_prob(pd.DataFrame({"elo_diff": [12.0]}))

    assert prob == pytest.approx(0.3)
    seen = detector.model.seen
    assert list(seen.columns) == detector.feature_names
    assert seen["abs_elo_diff"].iloc[0] == 12.0
    assert np.isnan(seen["es_squad_xg90_home"].iloc[0])  # was 0.0: a measurement the row does not hold
    assert "es_squad_xg90_home" in caplog.text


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
            "ref_avg_yellows": [4.0] * 12,                       # filled in training
            "weather_rain_sum": [np.nan] * 4 + [1.0] * 8,        # filled in the newest two seasons
            "home_xi_quality_score": [np.nan] * 11 + [1.0],      # sparse in training too
            "old_only": [1.0] * 4 + [np.nan] * 8,                # filled only before the window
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
    models = {"ou_2_5": tmp_path / "ou.cbm", "draw_detector": tmp_path / "draw.cbm", "absent": tmp_path / "none.cbm"}
    for name in ("ou.cbm", "draw.cbm"):
        (tmp_path / name).write_bytes(b"x")
    lists = {
        "ou.cbm": ["elo_diff", "ref_avg_yellows", "weather_rain_sum", "home_xi_quality_score", "old_only"],
        # abs_elo_diff is in neither file: the engine computes it, not this check's business
        "draw.cbm": ["elo_diff", "abs_elo_diff"],
    }

    result = hc.check_served_inputs(models, feature_names=lambda path: lists[path.name])

    assert result["status"] == "WARNING"
    assert result["models"] == {"ou_2_5": ["ref_avg_yellows", "weather_rain_sum"]}
    assert "ou_2_5: 2 (ref_avg_yellows, weather_rain_sum)" in result["detail"]

    clean = hc.check_served_inputs({"draw_detector": tmp_path / "draw.cbm"}, feature_names=lambda path: lists[path.name])
    assert clean["status"] == "OK" and clean["models"] == {}


def test_the_check_says_nothing_when_no_fixture_is_served_and_says_so_when_it_cannot_run(monkeypatch, tmp_path):
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    assert hc.check_served_inputs({})["status"] == "OK"  # files not built yet

    _frames(tmp_path, served_rows=0)
    (tmp_path / "m.cbm").write_bytes(b"x")
    quiet = hc.check_served_inputs({"m": tmp_path / "m.cbm"}, feature_names=lambda path: ["elo_diff", "ref_avg_yellows"])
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
            "is_derby": [1.0] * 10 + [0.0] * 190,       # 0 on every fixture is an ordinary week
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
        {"market_elo_disagreement": [0.0] * 2, "is_derby": [0.0] * 2, "league_avg_goals": [2.7] * 2, "elo_diff": [1.0, 2.0]}
    ).to_parquet(features / "upcoming_features_serie_a.parquet")
    assert hc.check_served_inputs({"1x2": tmp_path / "m.cbm"}, feature_names=lambda path: names)["status"] == "OK"


def test_a_signed_xg_column_is_not_clipped_as_an_impossible_value():
    """goals minus xG is negative for a side scoring below its chances. The
    validator's raw-xG rule (>= 0) matched on "xg" in the name and zeroed the
    negative half of eleven such columns on every build."""
    import pandas as pd

    from features.build import _validate_features

    signed = ["home_goals_minus_xg_cumulative", "away_goals_conceded_minus_xga_cumulative", "home_adj_xg_balance_5",
              "goal_total_vs_xg", "home_es_goals_minus_xg_15", "away_es_conceded_minus_xga_15", "xg_diff"]
    frame = pd.DataFrame({name: [-1.5, 0.0, 2.25] for name in signed})
    frame["home_roll_5_xg_for"] = [-0.01, 0.9, 1.4]            # a raw xG average: a negative IS impossible
    out = _validate_features(frame.copy())
    for name in signed:
        assert list(out[name]) == [-1.5, 0.0, 2.25], name
    assert list(out["home_roll_5_xg_for"]) == [0.0, 0.9, 1.4]
