"""The 1X2 model is served through the correction its walk-forward measured, or raw.

Until 2026-12-05 the engine served it through three isotonic curves fitted on
one season: a step function whose bottom step was exactly 0 (an away win at
0.000 in three of that week's sixteen fixtures) and a log-loss of 1.386 against
1.001 raw on 1,274 walk-forward matches. The release gate scored the raw model,
so the number on the page was one nobody had measured.
"""

from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from ml.calibration import (
    CLASS_BIAS_MIN_FIT,
    apply_class_bias,
    class_bias_walk_forward,
    fit_class_bias,
    served_class_bias,
)

TILT = [0.0, 0.55, 0.30]  # what class weighting does to a model: draws and away wins over-stated


def _folds(n_folds: int, n: int, tilt: list[float], seed: int = 0, market: bool = False) -> list[dict]:
    """Matches whose true probabilities are known; the 'model' says them tilted."""
    rng = np.random.default_rng(seed)
    folds = []
    for _ in range(n_folds):
        true = rng.dirichlet([4.5, 2.8, 3.2], size=n)
        y = np.array([rng.choice(3, p=p) for p in true])
        fold = {"y": y, "proba": apply_class_bias(true, tilt)}
        if market:
            price = true.copy()
            price[::5] = np.nan  # one match in five has no price
            fold["market"] = price
        folds.append(fold)
    return folds


# ---------------------------------------------------------------------------
# the correction itself
# ---------------------------------------------------------------------------


def test_a_zero_bias_hands_back_the_probabilities_and_any_bias_a_distribution():
    proba = np.array([[0.5, 0.3, 0.2], [0.05, 0.15, 0.80]])
    assert np.allclose(apply_class_bias(proba, [0.0, 0.0, 0.0]), proba)

    moved = apply_class_bias(proba, [0.0, -0.55, -0.30])
    assert np.allclose(moved.sum(axis=1), 1.0)
    assert (moved[:, 1] < proba[:, 1]).all()  # the draw came down in every match
    assert (moved[:, 0] > proba[:, 0]).all()

    # one row in, one row out (what the engine passes)
    assert apply_class_bias(proba[0], [0.0, -0.55, -0.30]).shape == (3,)
    assert np.allclose(apply_class_bias(proba[0], [0.0, -0.55, -0.30]), moved[0])


def test_no_outcome_is_ever_served_at_zero_or_one():
    """The isotonic curves put an outcome at exactly 0 in 96 of 1,274 matches
    (it happened in 16). A constant on the log-probability cannot."""
    extreme = np.array([[0.999, 0.0005, 0.0005], [1.0, 0.0, 0.0], [0.02, 0.97, 0.01]])
    for bias in ([0.0, -0.55, -0.30], [0.0, 3.0, -3.0]):
        served = apply_class_bias(extreme, bias)
        assert ((served > 0) & (served < 1)).all()
        assert np.isfinite(served).all()


def test_the_fit_finds_the_tilt_that_was_put_in():
    fold = _folds(1, 6000, TILT, seed=1)[0]
    bias = fit_class_bias(fold["y"], fold["proba"])
    assert bias[0] == 0.0  # the home win is the reference
    assert bias[1] == pytest.approx(-TILT[1], abs=0.08)
    assert bias[2] == pytest.approx(-TILT[2], abs=0.08)

    honest = _folds(1, 6000, [0.0, 0.0, 0.0], seed=1)[0]
    assert np.allclose(fit_class_bias(honest["y"], honest["proba"]), 0.0, atol=0.08)


# ---------------------------------------------------------------------------
# does it ship
# ---------------------------------------------------------------------------


def test_a_tilted_model_ships_its_correction_scored_on_folds_it_was_not_fitted_on():
    folds = _folds(5, 320, TILT, seed=2, market=True)
    verdict = class_bias_walk_forward(folds)

    assert verdict["ships"] is True
    assert verdict["method"] == "class_bias"
    wf = verdict["walk_forward"]
    # the first fold has nothing before it: it is fitted on, never scored
    assert wf["n"] == 4 * 320 and wf["folds"] == 4
    assert wf["log_loss_served"] < wf["log_loss_raw"]
    assert wf["served_vs_raw_z"] <= -2.5
    # the shipped bias is the one fitted on every fold
    assert verdict["n_fit"] == 5 * 320
    assert verdict["bias"] == fit_class_bias(
        np.concatenate([f["y"] for f in folds]), np.vstack([f["proba"] for f in folds])
    )
    # the price is scored on the priced matches alone, and is not what ships it
    vs_market = wf["vs_market"]
    assert vs_market["n"] == int(4 * 320 * 0.8)
    assert vs_market["log_loss_market"] <= vs_market["log_loss_served"]


def test_a_model_that_says_what_happens_is_served_raw():
    """True negative on the same harness: no tilt in, nothing ships."""
    verdict = class_bias_walk_forward(_folds(5, 320, [0.0, 0.0, 0.0], seed=2))

    assert verdict["ships"] is False
    assert verdict["walk_forward"]["n"] == 4 * 320
    assert "raw model is served" in verdict["reason"]
    assert served_class_bias({"calibration": verdict}) is None


def test_a_real_tilt_on_too_few_scored_matches_ships_nothing():
    short = _folds(1, 800, TILT, seed=3) + _folds(1, CLASS_BIAS_MIN_FIT - 1, TILT, seed=4)
    verdict = class_bias_walk_forward(short)

    assert verdict["walk_forward"]["n"] == CLASS_BIAS_MIN_FIT - 1
    # the z alone would have shipped it: the count is what refuses
    assert verdict["walk_forward"]["served_vs_raw_z"] <= -2.5
    assert verdict["ships"] is False
    assert "under the" in verdict["reason"]

    # one match more and the same tilt is a verdict
    enough = _folds(1, 800, TILT, seed=3) + _folds(1, CLASS_BIAS_MIN_FIT, TILT, seed=4)
    assert class_bias_walk_forward(enough)["ships"] is True


def test_no_fold_with_enough_before_it_is_said_not_scored_as_zero():
    one_fold = class_bias_walk_forward(_folds(1, 400, TILT))
    assert one_fold["ships"] is False and one_fold["bias"] is None
    assert "walk_forward" not in one_fold
    assert "nothing to measure" in one_fold["reason"]

    thin = class_bias_walk_forward(_folds(3, 60, TILT))  # 60, then 120 before each fold
    assert thin["ships"] is False and "walk_forward" not in thin
    assert class_bias_walk_forward([])["ships"] is False


# ---------------------------------------------------------------------------
# what the engine reads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        {"calibration": None},  # a retrain that did not measure one
        {"calibration": {"method": "class_bias", "bias": [0.0, -0.5, -0.3], "ships": False}},
        {"calibration": {"method": "isotonic", "bias": [0.0, -0.5, -0.3], "ships": True}},
        {"calibration": {"method": "class_bias", "bias": None, "ships": True}},
        {"calibration": {"method": "class_bias", "bias": [0.0, -0.5], "ships": True}},
    ],
)
def test_only_a_shipped_class_bias_is_served(metadata):
    assert served_class_bias(metadata) is None


def test_a_shipped_bias_is_handed_to_the_engine_as_it_was_written():
    block = {"method": "class_bias", "bias": [0.0, -0.5538, -0.315], "ships": True}
    assert served_class_bias({"calibration": block}) == [0.0, -0.5538, -0.315]


def _toy_model():
    from catboost import CatBoostClassifier

    rng = np.random.default_rng(7)
    X = pd.DataFrame({"driver": rng.normal(0, 1, 300), "noise": rng.normal(0, 1, 300)})
    y = np.where(X.driver > 0.5, 0, np.where(X.driver < -0.5, 2, 1))
    model = CatBoostClassifier(
        iterations=30, depth=3, verbose=0, loss_function="MultiClass", random_seed=1, allow_writing_files=False
    )
    model.fit(X, y)
    return model, X


def _engine_with_model_on_disk(monkeypatch, tmp_path, calibration):
    """A real model file and metadata in a temp models folder; the engine's own loader reads them."""
    import scripts.prediction.ensemble_prediction_engine as eng

    model, X = _toy_model()
    folder = tmp_path / "universal"
    folder.mkdir()
    model.save_model(str(folder / "catboost_no_odds.cbm"))
    metadata = {"feature_names": list(X.columns)}
    if calibration != "absent":
        metadata["calibration"] = calibration
    (folder / "catboost_no_odds_metadata.json").write_text(json.dumps(metadata))
    # a curve file left by an earlier retrain: nothing may read it
    (folder / "lean_calibrators.pkl").write_bytes(b"not a pickle")

    monkeypatch.setattr(eng, "MODELS_DIR", tmp_path)
    clf = eng.MLClassifier()
    assert clf.load_model() is True
    monkeypatch.setattr(clf, "_check_drift", lambda X: None)
    return clf, model, X


def test_the_engine_serves_the_model_through_the_bias_its_metadata_ships(monkeypatch, tmp_path):
    bias = [0.0, -0.5538, -0.315]
    clf, model, X = _engine_with_model_on_disk(
        monkeypatch, tmp_path, {"method": "class_bias", "bias": bias, "ships": True}
    )
    assert clf._class_bias == bias

    row = X.iloc[[3]]
    raw = model.predict_proba(row)[0]
    served = clf.predict(row)
    expected = apply_class_bias(raw, bias)

    assert [served["prob_H"], served["prob_D"], served["prob_A"]] == pytest.approx(list(expected))
    assert served["prob_D"] < raw[1]  # true positive: the row really moved
    assert sum(served.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "calibration",
    ["absent", None, {"method": "class_bias", "bias": [0.0, -0.5538, -0.315], "ships": False}],
)
def test_with_no_shipped_correction_the_engine_serves_the_raw_model(monkeypatch, tmp_path, calibration):
    clf, model, X = _engine_with_model_on_disk(monkeypatch, tmp_path, calibration)
    assert clf._class_bias is None

    row = X.iloc[[3]]
    raw = model.predict_proba(row)[0]
    served = clf.predict(row)
    assert [served["prob_H"], served["prob_D"], served["prob_A"]] == pytest.approx(list(raw))


def test_metadata_the_engine_cannot_read_means_raw_and_says_so(monkeypatch, tmp_path, caplog):
    import scripts.prediction.ensemble_prediction_engine as eng

    model, X = _toy_model()
    folder = tmp_path / "universal"
    folder.mkdir()
    model.save_model(str(folder / "catboost_no_odds.cbm"))
    (folder / "catboost_no_odds_metadata.json").write_text("{ not json")
    monkeypatch.setattr(eng, "MODELS_DIR", tmp_path)

    clf = eng.MLClassifier()
    with caplog.at_level("WARNING"):
        assert clf.load_model() is True
    assert clf._class_bias is None
    assert any("served raw" in r.getMessage() for r in caplog.records)


def test_the_curve_file_has_no_reader_or_writer_left():
    import scripts.models.retrain_no_odds_catboost as trainer
    import scripts.prediction.ensemble_prediction_engine as eng

    assert "lean_calibrators" not in inspect.getsource(eng)
    assert "isotonic" not in inspect.getsource(eng.MLClassifier).lower()
    assert not hasattr(trainer, "fit_isotonic_calibrators")
    # the trainer only removes a file an earlier retrain left behind
    assert inspect.getsource(trainer).count("lean_calibrators") == 1
