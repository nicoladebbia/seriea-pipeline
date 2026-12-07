"""The served 1X2 is the model the release gate scores, and nothing else.

Until 2026-12-05 it was a blend on typed weights (the model at 60.5%, the
bookmakers' price at 20.5%, the xG leg, a table of typed "factor lifts" and
line-up xG), with a second typed table for a match with no price in which the
factor lifts carried 35-40% and the model 20%, and a factor-only prediction
that stood in for the whole engine when it failed to start.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

import scripts.prediction.ensemble_prediction_engine as eng
from scripts.prediction import component_ledger as cl
from scripts.prediction import predict_unified

ROOT = Path(__file__).resolve().parents[1]

MODEL = {"prob_H": 0.50, "prob_D": 0.27, "prob_A": 0.23}
XG = {"prob_H": 0.40, "prob_D": 0.30, "prob_A": 0.30}
LINEUP = {"prob_H": 0.45, "prob_D": 0.25, "prob_A": 0.30}
PRICE = {"prob_H": 0.70, "prob_D": 0.18, "prob_A": 0.12}


def _bare(weights=None):
    ep = eng.EnsemblePredictor.__new__(eng.EnsemblePredictor)
    ep.weights = dict(weights or eng.ENSEMBLE_WEIGHTS)
    return ep


# ----------------------------------------------------------------- the shares


def test_the_weights_in_use_are_the_model_alone():
    assert eng.ENSEMBLE_WEIGHTS == {"ml": 1.0, "xg": 0.0, "player_xg": 0.0}
    assert set(eng.ENSEMBLE_WEIGHTS) == set(eng.MIX_LEGS)
    assert "market" not in eng.MIX_LEGS and "factor" not in eng.MIX_LEGS


def test_with_every_leg_answering_the_served_number_is_the_models():
    legs = {"ml": MODEL, "xg": XG, "player_xg": LINEUP, "market": PRICE}
    ep = _bare()
    assert ep._mix_weights(legs) == {"ml": 1.0}
    served = ep._combine_predictions(legs)
    for k in ("prob_H", "prob_D", "prob_A"):
        assert served[k] == pytest.approx(MODEL[k])
        assert served["raw_" + k] == pytest.approx(MODEL[k])


def test_a_price_on_file_does_not_move_the_number():
    """The same fixture, before and after a price lands, is the same 1X2."""
    ep = _bare()
    without = ep._combine_predictions({"ml": MODEL, "xg": XG})
    with_price = ep._combine_predictions({"ml": MODEL, "xg": XG, "market": PRICE})
    assert without == with_price


def test_a_confirmed_team_sheet_does_not_reweight_the_blend():
    """The line-up leg went to 12% on a confirmed sheet, from a typed constant."""
    ep = _bare()
    assert "lineup_source" not in ep._combine_predictions.__code__.co_varnames
    assert ep._mix_weights({"ml": MODEL, "player_xg": LINEUP}) == {"ml": 1.0}


def test_with_no_model_the_xg_leg_stands_in_and_nothing_else_does():
    ep = _bare()
    assert ep._mix_weights({"xg": XG, "player_xg": LINEUP, "market": PRICE}) == {"xg": 1.0}
    served = ep._combine_predictions({"xg": XG, "market": PRICE})
    assert served["prob_H"] == pytest.approx(XG["prob_H"])
    # neither the price nor the line-up leg is a 1X2 on its own
    assert ep._mix_weights({"player_xg": LINEUP, "market": PRICE}) == {}
    assert ep._mix_weights({"market": PRICE}) == {}
    assert ep._mix_weights({}) == {}


def test_a_model_that_could_not_score_the_row_is_not_served():
    blank = {"prob_H": float("nan"), "prob_D": 0.3, "prob_A": 0.3}
    ep = _bare()
    assert ep._mix_weights({"ml": blank, "xg": XG}) == {"xg": 1.0}
    assert ep._mix_weights({"ml": blank}) == {}


def test_a_share_the_ledger_deployed_is_applied_over_the_legs_that_answered():
    ep = _bare({"ml": 0.8, "xg": 0.2, "player_xg": 0.0})
    assert ep._mix_weights({"ml": MODEL, "xg": XG, "market": PRICE}) == pytest.approx({"ml": 0.8, "xg": 0.2})
    served = ep._combine_predictions({"ml": MODEL, "xg": XG, "market": PRICE})
    assert served["prob_H"] == pytest.approx(0.8 * 0.50 + 0.2 * 0.40)
    # the xG leg did not answer for this match: the model carries all of it
    assert ep._mix_weights({"ml": MODEL, "market": PRICE}) == {"ml": 1.0}


def test_the_engine_can_serve_only_with_a_carrier_loaded():
    ep = _bare()
    ep.available_methods = ["player_xg", "market"]
    assert ep.can_serve_1x2() is False
    ep.available_methods = ["xg", "market"]
    assert ep.can_serve_1x2() is True
    ep.available_methods = ["ml"]
    assert ep.can_serve_1x2() is True


def test_a_share_for_a_leg_outside_the_mix_is_refused():
    """Weights handed to the predictor skipped the filter the weights file goes
    through: {"ml": 0.5, "market": 0.5} served half the price."""
    with pytest.raises(ValueError, match="market"):
        eng.EnsemblePredictor(weights={"ml": 0.5, "market": 0.5})
    with pytest.raises(ValueError, match="factor"):
        eng.EnsemblePredictor(weights={"ml": 0.9, "factor": 0.1})
    # and a predictor that holds such a share anyway does not serve it
    ep = _bare({"ml": 0.5, "market": 0.5})
    assert ep._mix_weights({"ml": MODEL, "market": PRICE}) == {"ml": 1.0}
    assert ep._combine_predictions({"ml": MODEL, "market": PRICE})["prob_H"] == pytest.approx(0.50)
    priced_only = _bare({"market": 1.0})
    assert priced_only._mix_weights({"market": PRICE}) == {}
    priced_only.available_methods = ["market"]
    assert priced_only.can_serve_1x2() is False


# ------------------------------------------------------- the model that loads


def _model_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(eng, "MODELS_DIR", tmp_path)
    (tmp_path / "universal").mkdir()
    return tmp_path / "universal"


def _older_models_would_load(monkeypatch, universal):
    """The two models that were tried after the gated one, made loadable."""
    import ml.ensemble as ensemble_module

    class _Blend:
        feature_names = ["home_elo"]
        model_order = ["xgb"]
        weights = [1.0]
        blend_calibrator = None

    monkeypatch.setattr(ensemble_module.WeightedAverageEnsemble, "load", classmethod(lambda cls, name: _Blend()))
    (universal / "catboost_upcoming.cbm").write_bytes(b"an older model, trained with the odds")


def test_with_no_gated_model_on_file_no_other_model_is_loaded(monkeypatch, tmp_path):
    universal = _model_dir(monkeypatch, tmp_path)
    _older_models_would_load(monkeypatch, universal)
    clf = eng.MLClassifier()
    assert clf.load_model() is False
    assert clf.loaded is False and clf.model is None and clf.use_ensemble is False


def test_a_gated_model_that_cannot_be_read_is_an_error_and_nothing_stands_in_under_its_name(
    monkeypatch, tmp_path, caplog
):
    universal = _model_dir(monkeypatch, tmp_path)
    _older_models_would_load(monkeypatch, universal)
    (universal / "catboost_no_odds.cbm").write_bytes(b"half a file")
    clf = eng.MLClassifier()
    with caplog.at_level("ERROR", logger=eng.log.name):
        assert clf.load_model() is False
    assert clf.loaded is False and clf.model is None and clf.use_ensemble is False
    assert any("could not be loaded" in record.getMessage() for record in caplog.records)
    assert clf.predict(pd.DataFrame([{"home_elo": 1600.0}])) is None


def test_no_switch_moves_the_models_number_after_its_class_bias(monkeypatch):
    """DRAW_BOOST multiplied the draw after the measured correction: typed, off
    by default, and one environment variable away from the served number."""
    monkeypatch.setenv("DRAW_BOOST", "0.30")

    class _Model:
        def predict_proba(self, X):
            return [[0.5, 0.3, 0.2]]

    clf = eng.MLClassifier()
    clf.model, clf.loaded, clf.feature_names, clf._class_bias = _Model(), True, ["home_elo"], None
    clf._blank_fills = {}
    clf._check_drift = lambda X: None
    out = clf.predict(pd.DataFrame([{"home_elo": 1600.0}]))
    assert out == {"prob_H": 0.5, "prob_D": 0.3, "prob_A": 0.2}
    assert "DRAW_BOOST" not in (ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()


# ------------------------------------------------- predict(), legs stubbed out


class _Leg:
    def __init__(self, answer):
        self.answer = answer

    def predict(self, *args, **kwargs):
        return None if self.answer is None else dict(self.answer)

    def explain_last(self):
        return None

    last_drift = None


class _Rows:
    """The fixture rows on file: one row for the fixture, or none."""

    path = Path("upcoming_features_serie_a.parquet")

    def __init__(self, on_file=True):
        self.on_file = on_file
        self.asked = []

    def holds(self, home, away, match_date):
        return self.on_file

    def row_for(self, home, away, match_date):
        self.asked.append((home, away, match_date))
        return pd.DataFrame([{"home_elo": 1600.0, "away_elo": 1500.0}]) if self.on_file else None


class _NoOverUnder:
    loaded = False


def _engine(*, model=MODEL, xg=XG, price=PRICE, row=True, weights=None):
    ep = _bare(weights)
    ep.league = "serie_a"
    ep.available_methods = ["xg", "ml", "player_xg"] + (["market"] if price else [])
    ep.market_odds = {"Inter vs Torino": dict(price, overround=4.0, source="test")} if price else {}
    ep.fixture_rows = _Rows(row)
    ep.xg_predictor = _Leg(None if xg is None else {**xg, "home_xg": 1.6, "away_xg": 0.9})
    ep.ml_classifier = _Leg(model)
    ep.player_xg_predictor = _Leg(
        {**LINEUP, "home_lineup_xg": 1.5, "away_lineup_xg": 1.0, "lineup_source": "confirmed"}
    )
    ep.ou_predictor = _NoOverUnder()
    ep.formation_db = None
    return ep


FIXTURE = {"home_team": "Inter", "away_team": "Torino", "date": "2026-12-13"}


def test_a_prediction_is_the_models_number_with_every_leg_beside_it():
    pred = _engine().predict(FIXTURE)
    assert pred["probabilities"] == {"home": 0.5, "draw": 0.27, "away": 0.23}
    assert pred["betting_probabilities"] == {"home": 0.5, "draw": 0.27, "away": 0.23}
    assert pred["predicted_outcome"] == "HOME" and pred["confidence"] == pytest.approx(0.5)
    assert pred["weights_applied"] == {"ml": 1.0} and pred["methods_used"] == ["ml"]
    assert pred["one_x_two_source"] == "model"
    legs = pred["component_predictions"]
    assert {"ml", "xg", "player_xg", "market"} <= set(legs) and "factor" not in legs
    # the price is beside the number, not in it
    assert pred["market_implied"]["home"] == 0.7
    assert pred["market_edge"] == pytest.approx(0.5 - 0.7)


def test_the_number_is_the_same_with_and_without_a_price():
    priced = _engine().predict(FIXTURE)
    unpriced = _engine(price=None).predict(FIXTURE)
    assert priced["probabilities"] == unpriced["probabilities"]
    assert "market_implied" not in unpriced and "market" not in unpriced["component_predictions"]


def test_a_fixture_is_scored_on_the_row_built_for_its_own_day():
    ep = _engine()
    ep.predict(FIXTURE)
    assert ep.fixture_rows.asked == [("Inter", "Torino", "2026-12-13")]


def test_a_fixture_with_no_row_has_no_prediction(caplog):
    """Until 2026-12-06 such a fixture was scored on a row put together from
    each club's last played match (8 of 126 inputs exact when it was measured)
    and served under the model's name. The line-up leg needs no row and still
    answers: it has no share, so it serves nothing by itself."""
    asked = []
    ep = _engine(row=False)
    for leg in (ep.ml_classifier, ep.xg_predictor):
        leg.predict = lambda *a, **k: asked.append(a) or dict(MODEL)
    with caplog.at_level("WARNING"):
        assert ep.predict(FIXTURE) is None
    assert asked == []                                  # no model is run on a row made up for it
    assert "No fixture row for Inter vs Torino" in caplog.text


def test_no_second_row_builder_is_left_in_the_engine():
    for name in ("FeatureBuilder", "_PipelineRow", "_inject_odds_into_features"):
        assert not hasattr(eng, name), name
    for name in ("feature_builder", "_inject_odds_into_features"):
        assert not hasattr(eng.EnsemblePredictor, name), name
    source = (ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()
    code = "\n".join(line.split("#")[0] for line in source.splitlines())
    for name in ("build_match_features", "_build_team_cache", "team_features", "last_feature_source",
                 "feature_source", "momentum_analysis"):
        assert name not in code, name


def test_the_stand_in_is_named_on_the_row():
    pred = _engine(model=None).predict(FIXTURE)
    assert pred["one_x_two_source"] == "stand_in"
    assert pred["weights_applied"] == {"xg": 1.0}
    assert pred["probabilities"] == {"home": 0.4, "draw": 0.3, "away": 0.3}


def test_with_neither_the_model_nor_the_stand_in_there_is_no_prediction():
    assert _engine(model=None, xg=None).predict(FIXTURE) is None


def test_the_confidence_class_is_the_picks_probability_in_bands():
    assert [eng.confidence_level(p) for p in (0.6, 0.58, 0.5, 0.41, 0.35, 0.3)] == [
        "VERY HIGH",
        "VERY HIGH",
        "HIGH",
        "MEDIUM-HIGH",
        "MEDIUM",
        "LOW",
    ]


# ----------------------------------------------------------- what is gone


def test_nothing_typed_is_left_to_serve_a_1x2():
    for name in (
        "FACTOR_LIFTS",
        "STACKING_BONUSES",
        "BASE_RATES",
        "factor_predict",
        "generate_prediction",
        "UnifiedPredictor",
        "run_predictions",
        "PredictionConfig",
        "ENSEMBLE_WEIGHTS",
        "FALLBACK_WEIGHTS",
    ):
        assert not hasattr(predict_unified, name), name
    for name in (
        "FALLBACK_WEIGHTS",
        "ENSEMBLE_WEIGHTS_WITH_DEEP",
        "ML_CACHE_FALLBACK_SCALE",
        "generate_prediction",
        "BASE_RATES",
        "FACTOR_LIFTS",
    ):
        assert not hasattr(eng, name), name
    for name in (
        "_get_factor_probabilities",
        "_base_effective_weights",
        "_method_confidence",
        "_load_optimized_weights",
    ):
        assert not hasattr(eng.EnsemblePredictor, name), name
    assert not (ROOT / "scripts" / "models" / "weight_optimizer.py").exists()


def test_a_label_carries_no_number():
    form = {"matchups": {"Inter vs Milan": {"factors": ["big_stadium", "home_favorite", "hot_away", "derby"]}}}
    # the weather file's own entry: `labels`, written by weather_integration.weather_labels
    weather = {"Inter vs Milan": {"temperature": 9.0, "precipitation": 8.0, "labels": ["rain"]}}
    out = predict_unified.identify_all_factors({"home_team": "Inter", "away_team": "Milan"}, form, weather)
    assert out["home_factors"] == ["big_stadium", "home_favorite"]
    assert out["away_factors"] == ["hot_away"]
    assert out["neutral_factors"] == ["derby", "rain"]
    assert (out["n_home_factors"], out["n_away_factors"]) == (2, 1)
    assert not [k for k in out if "lift" in k]
    assert "weather" not in out, "the labels' block carried the typed goal and win adjustments"
    bare = predict_unified.identify_all_factors({"home_team": "Inter", "away_team": "Milan"}, {}, {})
    assert bare["home_factors"] == bare["away_factors"] == bare["neutral_factors"] == []


def test_no_referee_is_named_before_a_match():
    """Nobody names the referee before a match (ESPN's officials list is empty
    until the whistle), so nothing may put one on a prediction. Until
    2026-12-06 a module of typed lists ("home-favouring" referees, "91.5%
    accuracy") stood ready to label a match from a file somebody was to type by
    hand, the engine asked it at every run, the prediction page promised
    "TBA: assigned closer to matchday", and the second league's script dealt
    its fixtures round a typed pool of names "so the detail page shows the
    referee section"."""
    assert not (ROOT / "scripts" / "prediction" / "referee_integration.py").exists()
    assert not (ROOT / "scraper" / "referee.py").exists()
    readers = [
        "scripts/prediction/ensemble_prediction_engine.py",
        "scripts/prediction/predict_unified.py",
        "scripts/prediction/generate_epl_supplementary.py",
        "scripts/pipeline/run_full_pipeline.py",
        "web/advisor.py",
        "web/templates/prediction_detail.html",
    ]
    for rel in readers:
        text = (ROOT / rel).read_text()
        for gone in ("referee_integration", "referee_bias", "analyze_referee_impact", "EPL_REFEREES"):
            assert gone not in text, f"{rel} names {gone}"
    app = (ROOT / "web" / "app.py").read_text()
    assert "referee_bias" not in app and "referees.json" not in app
    with pytest.raises(TypeError):  # the labels take no referee table
        predict_unified.identify_all_factors({"home_team": "Inter", "away_team": "Milan"}, {}, {}, {})


def test_no_run_falls_back_to_a_factor_only_prediction():
    engine_src = (ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()
    pipeline_src = (ROOT / "scripts" / "pipeline" / "run_full_pipeline.py").read_text()
    assert "use_ensemble" not in re.sub(r"self\.use_ensemble|clf\.use_ensemble", "", engine_src)
    assert "use_ensemble" not in pipeline_src
    assert "predict_unified import run_predictions" not in pipeline_src
    assert "weight_optimizer" not in pipeline_src


def test_a_run_with_no_model_writes_nothing(monkeypatch, tmp_path):
    written = []

    class _Dead:
        available_methods = ["market"]

        def __init__(self, league="serie_a"):
            pass

        def initialize(self):
            return False

    monkeypatch.setattr(eng, "EnsemblePredictor", _Dead)
    monkeypatch.setattr(eng, "atomic_write_json", lambda *a, **k: written.append(a), raising=False)
    assert eng.run_ensemble_predictions() == {}
    assert written == []


class _Alive:
    available_methods = ["ml"]

    def __init__(self, league="serie_a"):
        pass

    def initialize(self):
        return True


def test_a_break_in_the_calendar_is_an_empty_run_with_nothing_wrong(monkeypatch, caplog):
    """The horizon is ten days and the winter break thirteen: every morning
    and evening run of the break logged "No upcoming Serie A matches found!"
    as an ERROR, and a second one for the step that wrote nothing."""
    import logging

    from scripts.utils import match_timing

    written = []
    monkeypatch.setattr(eng, "EnsemblePredictor", _Alive)
    monkeypatch.setattr(eng, "_load_league_matches", lambda league: [])
    monkeypatch.setattr(eng, "atomic_write_json", lambda *a, **k: written.append(a), raising=False)

    monkeypatch.setattr(match_timing, "fixtures_due", lambda *a, **k: 0)
    with caplog.at_level(logging.INFO):
        assert eng.run_ensemble_predictions() == {"idle": eng.IDLE_NO_FIXTURE}
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "nothing to predict" in caplog.text and written == []


@pytest.mark.parametrize("due", [10, None])
def test_an_empty_fixture_list_outside_a_break_is_an_error(monkeypatch, caplog, due):
    """Ten fixtures inside the horizon and none loaded, or a calendar nobody
    can read (None is not 0): the run has nothing to say about a break."""
    import logging

    from scripts.utils import match_timing

    monkeypatch.setattr(eng, "EnsemblePredictor", _Alive)
    monkeypatch.setattr(eng, "_load_league_matches", lambda league: [])
    monkeypatch.setattr(match_timing, "fixtures_due", lambda *a, **k: due)
    with caplog.at_level(logging.INFO):
        assert eng.run_ensemble_predictions() == {}
    assert [r.levelno for r in caplog.records if r.levelno >= logging.WARNING] == [logging.ERROR]


# ------------------------------------------------- where a leg earns a share


def test_the_ledger_mixes_the_legs_the_engine_mixes_and_grades_the_price_beside_them():
    assert tuple(cl.MIX) == tuple(eng.MIX_LEGS)
    assert cl.DEFAULT_WEIGHTS == eng.ENSEMBLE_WEIGHTS
    assert set(cl.GRADED) == set(cl.MIX) | {"market"}


def test_the_engine_ignores_a_weights_file_from_the_old_blend(monkeypatch, tmp_path):
    monkeypatch.setattr(eng, "DATA_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    path = tmp_path / "models" / "ensemble_weights.json"
    load = eng.EnsemblePredictor._load_ledger_weights

    assert load() is None
    old = {"factor": 0.05, "xg": 0.15, "ml": 0.5, "player_xg": 0.05, "market": 0.25}
    path.write_text(json.dumps({"weights": old}))
    assert load() is None
    good = {"ml": 0.85, "xg": 0.15, "player_xg": 0.0}
    path.write_text(json.dumps({"weights": good, "n_settled": 140}))
    assert load() == good
    path.write_text(json.dumps({"weights": {"ml": 1.2, "xg": -0.2, "player_xg": 0.0}}))
    assert load() is None
    path.write_text(json.dumps({"weights": {"ml": 0.5, "xg": 0.2, "player_xg": 0.1}}))
    assert load() is None


def test_the_advisor_quotes_the_number_on_the_page(monkeypatch):
    import web.advisor as advisor

    row = {
        "match": "Inter vs Torino",
        "home_team": "Inter",
        "away_team": "Torino",
        "predicted_outcome": "HOME",
        "probabilities": {"home": 0.5, "draw": 0.27, "away": 0.23},
        "market_implied": {"home": 0.7, "draw": 0.18, "away": 0.12},
        "component_predictions": {"ml": MODEL, "xg": XG, "player_xg": LINEUP, "market": PRICE},
    }
    monkeypatch.setattr(
        advisor,
        "load_json_safe",
        lambda path, *a, **k: {"predictions": [row]} if str(path).endswith("predictions.json") else {},
    )
    out = json.loads(advisor._tool_get_match_prediction({"home_team": "Inter", "away_team": "Torino"}))
    assert (out["home_win_probability"], out["draw_probability"], out["away_win_probability"]) == (0.5, 0.27, 0.23)
    assert "50.0%" in out["_note"] and out["market_implied"]["home"] == 0.7
    # whose number it is: this row does not say "model", so the advisor does not either
    assert "standing in" in out["_note"] and "They are the 1X2 model's" not in out["_note"]
    row["one_x_two_source"] = "model"
    out = json.loads(advisor._tool_get_match_prediction({"home_team": "Inter", "away_team": "Torino"}))
    assert "They are the 1X2 model's" in out["_note"] and out["one_x_two_source"] == "model"


# ------------------------------------------------ what the health report says


def _predictions_on_file(monkeypatch, tmp_path, rows, no_row=None):
    from scripts.pipeline import health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    (tmp_path / "upcoming").mkdir()
    if rows is not None:
        (tmp_path / "upcoming" / "predictions.json").write_text(
            json.dumps({"predictions": rows, "no_row": list(no_row or [])}))
    return hc


def _served(home, away, source="model", xg=(1.5, 1.1)):
    served = {"home_team": home, "away_team": away, "one_x_two_source": source}
    if xg is not None:
        served["home_xg"], served["away_xg"] = xg
    return served


def test_the_health_check_is_quiet_when_every_fixture_has_the_models_1x2(monkeypatch, tmp_path):
    hc = _predictions_on_file(monkeypatch, tmp_path, [_served("Inter", "Torino"), _served("Milan", "Parma")])
    verdict = hc.check_served_1x2()
    assert verdict["status"] == "OK" and verdict["stand_in"] == [] and verdict["no_row"] == []


def test_the_health_check_names_a_fixture_the_stand_in_answered_for(monkeypatch, tmp_path):
    rows = [_served("Inter", "Torino", source="stand_in"), _served("Milan", "Parma")]
    verdict = _predictions_on_file(monkeypatch, tmp_path, rows).check_served_1x2()
    assert verdict["status"] == "WARNING" and verdict["stand_in"] == ["Inter vs Torino"]
    assert "Inter vs Torino" in verdict["detail"] and "1 of 2" in verdict["detail"]


def test_the_health_check_names_a_fixture_the_run_had_no_row_for(monkeypatch, tmp_path):
    """Such a fixture has no prediction: it is in no row of the file, only in
    the header the run wrote. Without the check it is simply not on a page."""
    rows = [_served("Inter", "Torino")]
    verdict = _predictions_on_file(monkeypatch, tmp_path, rows, no_row=["Milan vs Parma"]).check_served_1x2()
    assert verdict["status"] == "WARNING" and verdict["no_row"] == ["Milan vs Parma"]
    assert verdict["stand_in"] == [] and "Milan vs Parma" in verdict["detail"]


def test_a_file_written_before_the_header_named_them_reads_as_none_missing(monkeypatch, tmp_path):
    hc = _predictions_on_file(monkeypatch, tmp_path, None)
    (tmp_path / "upcoming" / "predictions.json").write_text(json.dumps({"predictions": [_served("Inter", "Torino")]}))
    verdict = hc.check_served_1x2()
    assert verdict["status"] == "OK" and verdict["no_row"] == []


def test_a_prediction_that_does_not_say_what_served_it_is_not_taken_for_the_models(monkeypatch, tmp_path):
    rows = [{"home_team": "Inter", "away_team": "Torino"}]
    verdict = _predictions_on_file(monkeypatch, tmp_path, rows).check_served_1x2()
    assert verdict["status"] == "WARNING"
    assert verdict["stand_in"] == ["Inter vs Torino"] and verdict["no_row"] == []


def test_the_health_check_names_a_fixture_the_xg_models_gave_nothing_for(monkeypatch, tmp_path):
    """The goal row's split, the goal-timing rows and the score-range markets
    are made from the xG models' two numbers. A row without them shows none of
    those, and until the check read the field nothing said so."""
    rows = [_served("Inter", "Torino"), _served("Milan", "Parma", xg=None), _served("Roma", "Lecce", xg=(1.4, None))]
    verdict = _predictions_on_file(monkeypatch, tmp_path, rows).check_served_1x2()
    assert verdict["status"] == "WARNING" and verdict["no_xg"] == ["Milan vs Parma", "Roma vs Lecce"]
    assert verdict["stand_in"] == [] and verdict["no_row"] == []
    assert "2 of 3" in verdict["detail"] and "Milan vs Parma" in verdict["detail"]


def test_the_health_check_tells_no_file_from_a_file_it_cannot_read(monkeypatch, tmp_path):
    hc = _predictions_on_file(monkeypatch, tmp_path, None)
    assert hc.check_served_1x2()["status"] == "OK"
    (tmp_path / "upcoming" / "predictions.json").write_text("{half a file")
    verdict = hc.check_served_1x2()
    assert verdict["status"] == "WARNING" and "could not be read" in verdict["detail"]


def test_a_row_the_xg_models_gave_nothing_for_holds_no_expected_goals():
    """``home_xg`` on a prediction row is the xG models' number or nothing. With
    no number from them the row used to carry the line-up leg's under the same
    name, or else ``-ln(P(draw)) * 1.95`` split by the served 1X2: a typed
    formula that the goal row's split, the goal-timing simulator and the
    score-range markets then read as the regressors' output."""
    import inspect

    from scripts.prediction import ensemble_prediction_engine as engine

    assert engine.served_expected_goals({"xg_details": {"home_xg": 2.1854, "away_xg": 0.7440}}) == {
        "home_xg": 2.19, "away_xg": 0.74, "expected_goals": 2.93}
    nothing = {"home_xg": None, "away_xg": None, "expected_goals": None}
    assert engine.served_expected_goals({"player_xg_details": {"home_lineup_xg": 1.5, "away_lineup_xg": 1.0}}) == nothing
    assert engine.served_expected_goals({"xg_details": {"home_xg": 1.2}}) == nothing
    assert engine.served_expected_goals({}) == nothing and engine.served_expected_goals(None) == nothing

    run = inspect.getsource(engine.run_ensemble_predictions)
    assert "served_expected_goals(" in run
    assert "1.95" not in run and "home_lineup_xg" not in run and "math.log" not in run
