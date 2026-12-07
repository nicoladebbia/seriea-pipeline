#!/usr/bin/env python3
"""Ensemble Prediction System Tests

Validates that:
1. All three prediction methods work independently
2. xG models produce realistic goal expectations
3. ML classifier integrates properly
4. Ensemble combines predictions correctly

These run the real engine over the models and the fixture rows on disk; a
checkout with neither skips them. A fixture is scored on the row the feature
build made for it and on nothing else, so every match used here is one of the
rows on file (``_fixtures_on_file``): until 2026-12-06 the tests named a match
by hand and the engine put a row together for it from each club's last one.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DATA_DIR

# every EnsemblePredictor built here writes as it loads, and each predict() appends to the ledger
pytestmark = [
    pytest.mark.usefixtures("engine_artifacts_in_tmp"),
    pytest.mark.skipif(
        not (DATA_DIR / "features" / "features_serie_a.parquet").exists()
        or not (DATA_DIR / "models" / "universal" / "catboost_no_odds.cbm").exists(),
        reason="no feature frame or trained models on disk",
    ),
]


class Results:
    """What a check in this file reports. A failed one fails the test: until
    2026-12-05 it was printed and counted, and the test passed."""

    def add_pass(self, test_name: str, details: str = "") -> None:
        print(f"  [PASS] {test_name}" + (f": {details}" if details else ""))

    def add_fail(self, test_name: str, error: str = "") -> None:
        pytest.fail(f"{test_name}: {error}")


results = Results()


def _fixtures_on_file() -> list[dict]:
    """The fixtures the feature build has a row for, as the engine is handed them."""
    import pandas as pd

    path = DATA_DIR / "features" / "upcoming_features_serie_a.parquet"
    if not path.exists():
        pytest.skip("no fixture rows on file")
    rows = pd.read_parquet(path, columns=["home_team", "away_team", "match_date"])
    if rows.empty:
        pytest.skip("the fixture rows file holds no fixture (a break in the calendar)")
    days = pd.to_datetime(rows["match_date"]).dt.strftime("%Y-%m-%d")
    return [
        {"home_team": str(home), "away_team": str(away), "date": str(day)}
        for home, away, day in zip(rows["home_team"], rows["away_team"], days)
    ]


def test_xg_predictor_loads():
    """Test that xG predictor can load models."""
    print("\n=== Testing xG Predictor ===")

    try:
        from scripts.prediction.ensemble_prediction_engine import XGPredictor

        predictor = XGPredictor()
        loaded = predictor.load_models()

        if loaded:
            results.add_pass("xG models load successfully")
            results.add_pass("xG home model exists", f"Model: {predictor.home_model is not None}")
            results.add_pass("xG away model exists", f"Model: {predictor.away_model is not None}")
        else:
            results.add_fail("xG models load", "Models not found - run train_xg_based.py")

    except Exception as e:
        results.add_fail("xG predictor import", str(e)[:80])


def test_xg_poisson_conversion():
    """The xG legs' 1X2 is the plain Poisson of the two numbers (``ml.poisson``):
    the engine's own copy, with a typed draw table on top, is gone."""
    from ml.poisson import poisson_win_prob

    probs = poisson_win_prob(1.5, 1.0)
    assert probs["H"] > probs["A"], "home xG 1.5 v away 1.0 should favour home"
    assert abs(probs["H"] + probs["D"] + probs["A"] - 1.0) < 0.001

    equal = poisson_win_prob(1.5, 1.5)
    assert abs(equal["H"] - equal["A"]) < 1e-9
    assert equal["D"] > 0.20


def test_ml_classifier_loads():
    """Test that ML classifier loads properly."""
    print("\n=== Testing ML Classifier ===")

    try:
        from scripts.prediction.ensemble_prediction_engine import MLClassifier

        classifier = MLClassifier()
        loaded = classifier.load_model()

        if loaded:
            results.add_pass("ML classifier loads successfully")
            results.add_pass(f"Feature names loaded: {len(classifier.feature_names)}",
                           f"Features: {classifier.feature_names[:5]}...")
        else:
            results.add_fail("ML classifier load", "Model not found - run training")

    except Exception as e:
        results.add_fail("ML classifier import", str(e)[:80])


def test_the_fixture_rows_load_and_hold_a_row_for_every_fixture_on_file():
    from scripts.prediction.ensemble_prediction_engine import FixtureRows

    fixtures = _fixtures_on_file()
    rows = FixtureRows()
    assert rows.load()
    for fixture in fixtures:
        row = rows.row_for(fixture["home_team"], fixture["away_team"], fixture["date"])
        assert row is not None and len(row) == 1, fixture
        assert len(row.columns) > 500 and {"home_elo", "away_elo"} <= set(row.columns)
        assert 1000 < row["home_elo"].iloc[0] < 2200


def test_ensemble_predictor():
    """Test ensemble predictor combines all methods."""
    print("\n=== Testing Ensemble Predictor ===")

    try:
        from scripts.prediction.ensemble_prediction_engine import EnsemblePredictor, ENSEMBLE_WEIGHTS

        ensemble = EnsemblePredictor()
        initialized = ensemble.initialize()

        if initialized:
            results.add_pass("Ensemble initialized",
                           f"Methods: {ensemble.available_methods}")

            # Check weights
            total_weight = sum(ENSEMBLE_WEIGHTS.values())
            if abs(total_weight - 1.0) < 0.001:
                results.add_pass("Ensemble weights sum to 1", f"Total: {total_weight}")
            else:
                results.add_fail("Ensemble weights", f"Sum: {total_weight}")

            # Test prediction
            test_match = _fixtures_on_file()[0]
            pred = ensemble.predict(test_match, include_components=True)

            if pred:
                results.add_pass("Ensemble prediction generated")

                # Check probabilities
                probs = pred["probabilities"]
                total_prob = probs["home"] + probs["draw"] + probs["away"]
                if abs(total_prob - 1.0) < 0.01:
                    results.add_pass("Probabilities sum to 1",
                                   f"H={probs['home']:.1%} D={probs['draw']:.1%} A={probs['away']:.1%}")
                else:
                    results.add_fail("Probability sum", f"Total: {total_prob}")

                # Check component predictions exist
                components = pred.get("component_predictions", {})
                if "factor" in components:
                    results.add_fail("Factor leg", "the typed factor leg is back among the components")
                if "xg" in components:
                    results.add_pass("xG component included",
                                   f"H={components['xg']['prob_H']:.1%}")
                if "ml" in components:
                    results.add_pass("ML component included",
                                   f"H={components['ml']['prob_H']:.1%}")

            else:
                results.add_fail("Ensemble prediction", "No prediction returned")

        else:
            results.add_fail("Ensemble initialization", "Failed to initialize")

    except Exception as e:
        results.add_fail("Ensemble predictor test", str(e)[:80])


def test_xg_predictions_realistic():
    """The regressors' two numbers on every fixture row on file are goals a
    Serie A side can expect, and not the same number for every match."""
    from scripts.prediction.ensemble_prediction_engine import FixtureRows, XGPredictor

    fixtures = _fixtures_on_file()
    predictor = XGPredictor()
    if not predictor.load_models():
        pytest.skip("no xG models on disk")
    rows = FixtureRows()
    assert rows.load()

    numbers = []
    for fixture in fixtures:
        result = predictor.predict(rows.row_for(fixture["home_team"], fixture["away_team"], fixture["date"]))
        assert result, fixture
        for side in ("home_xg", "away_xg"):
            assert 0.2 <= result[side] <= 4.0, (fixture, side, result[side])
        assert abs(result["prob_H"] + result["prob_D"] + result["prob_A"] - 1.0) < 0.001
        numbers.append((round(result["home_xg"], 3), round(result["away_xg"], 3)))
    if len(fixtures) >= 4:
        assert len(set(numbers)) > 1, "every fixture got the same expected goals"


def test_the_served_1x2_is_the_models_component():
    """With the real models loaded: the number on the row is the 1X2 model's
    own (through the class bias its walk-forward measured), to the rounding."""
    from config.settings import DATA_DIR, MODELS_DIR
    from scripts.prediction.ensemble_prediction_engine import EnsemblePredictor

    if not (MODELS_DIR / "universal" / "catboost_no_odds.cbm").exists():
        pytest.skip("no 1X2 model on disk")
    if not (DATA_DIR / "features" / "features_serie_a.parquet").exists():
        pytest.skip("no feature frame on disk")
    ensemble = EnsemblePredictor()
    assert ensemble.initialize()
    assert "ml" in ensemble.available_methods, "the 1X2 model is on disk and did not load"

    scored = 0
    for fixture in _fixtures_on_file()[:3]:
        home, away = fixture["home_team"], fixture["away_team"]
        pred = ensemble.predict(fixture, include_components=True)
        assert pred is not None, f"{home} v {away}: no prediction"
        model = pred["component_predictions"]["ml"]
        assert pred["weights_applied"] == {"ml": 1.0} and pred["one_x_two_source"] == "model"
        for side, key in (("home", "prob_H"), ("draw", "prob_D"), ("away", "prob_A")):
            assert pred["probabilities"][side] == pytest.approx(model[key], abs=0.0006)
            assert pred["betting_probabilities"][side] == pytest.approx(model[key], abs=0.0001)
        scored += 1
    assert scored >= 1
