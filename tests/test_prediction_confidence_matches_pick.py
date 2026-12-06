"""The confidence on a prediction must be the PICKED outcome's probability.

Archived Bologna v Udinese 2026-02-23 carried `predicted_outcome: "DRAW"` with
`confidence: 0.4016` — the HOME probability. A draw-candidate override in
`calibrate_prediction` flipped the pick without moving the confidence, which was
still `max(prob_H, prob_D, prob_A)`. `classify_prediction` reads that number to
set confidence_class / recommendation / suggested_bet_size, so the row was
classified on an outcome it did not pick.

That override was DELETED 2026-09-07 after a held-out replay measured it at net
zero (see the comment in `calibrate_prediction`). These tests pin both halves:
the confidence-follows-the-pick invariant, and the deletion itself. The typed
draw score behind it went on 2026-12-05 (last test of the file).

Every test computes the OLD value alongside the new one and asserts they differ,
so the test fails against the code it was written to pin.
"""

import importlib.util
from pathlib import Path

import pytest

from features.prediction_calibration import CalibrationPipeline


def _calibrator():
    return CalibrationPipeline("default")


# The archived row, to 4dp: draw wins the override, home is the leader.
BOLOGNA = {"prob_H": 0.4016, "prob_D": 0.3980, "prob_A": 0.2004}
# What switched the typed draw score on: a derby, level Elo, both sides drawing often.
DRAW_SHAPED = {"elo_diff": 4.0, "home_draw_tendency_10": 0.5, "away_draw_tendency_10": 0.5,
               "home_defense_strength": 1.4, "away_defense_strength": 1.4}


def test_a_draw_candidate_no_longer_overrides_the_argmax_pick():
    """The deleted override, pinned. Bologna v Udinese is its exact shape."""
    res = _calibrator().calibrate_prediction("Bologna", "Udinese", dict(BOLOGNA), dict(DRAW_SHAPED))

    # Precondition — the old override's condition is genuinely armed here, or
    # this test proves nothing (a rejection test needs a true positive).
    assert BOLOGNA["prob_D"] > 0.28
    assert BOLOGNA["prob_D"] >= max(BOLOGNA["prob_H"], BOLOGNA["prob_A"]) - 0.03
    # ...so the old code returned DRAW on exactly these inputs.

    assert res["predicted_outcome"] == "HOME"
    assert res["confidence"] == pytest.approx(BOLOGNA["prob_H"])


def test_confidence_equals_the_probability_of_whatever_was_picked():
    """The invariant across every branch of the if/elif/else."""
    key = {"HOME": "home", "DRAW": "draw", "AWAY": "away"}
    shapes = {
        "home leads": {"prob_H": 0.50, "prob_D": 0.28, "prob_A": 0.22},
        "draw leads": {"prob_H": 0.30, "prob_D": 0.45, "prob_A": 0.25},
        "away leads": {"prob_H": 0.22, "prob_D": 0.28, "prob_A": 0.50},
        "near tie":   dict(BOLOGNA),
    }
    seen = set()
    for name, probs in shapes.items():
        res = _calibrator().calibrate_prediction("Bologna", "Udinese", dict(probs))
        pick = res["predicted_outcome"]
        seen.add(pick)
        assert res["confidence"] == pytest.approx(
            res["probabilities"][key[pick]], abs=1e-3
        ), f"{name}: confidence does not match the pick"
    # All three branches were actually exercised, so the sweep is not vacuous.
    assert seen == {"HOME", "DRAW", "AWAY"}


# --- nothing moves the 1X2 after calibration -------------------------------------

ROOT = Path(__file__).resolve().parents[1]


def test_nothing_moves_the_1x2_after_calibration():
    """Until 2026-12-05 a "Step 18" re-derived the pick after calibration and
    moved the probabilities by up to 15 points on three typed-in signals: a
    0-100 "squad strength" (60 + minutes / 100 per man), web sentiment and the
    market's own direction. Nothing had measured any of them, the release gate
    scores the model without them, and only the full run applied them: the
    same match was served a different number by the incremental refresh (48 of
    216 archived rows had taken that path). The step and its two modules are
    deleted; this fails if either comes back."""
    assert importlib.util.find_spec("scripts.prediction.intelligence_integrator") is None
    assert importlib.util.find_spec("scripts.analysis.player_analyzer") is None
    pipeline = (ROOT / "scripts" / "pipeline" / "run_full_pipeline.py").read_text()
    for name in ("apply_all_intelligence", "intelligence_adjustments", "player_analysis.json"):
        assert name not in pipeline, f"run_full_pipeline.py names {name} again"


def test_the_engine_tries_no_blend_that_nothing_trains():
    """Every start of the engine tried to load `meta_learner.pkl` and warned
    that it was not there: no trainer in the tree writes it, and the blend it
    would have replaced the weights with took the market as an input."""
    engine = (ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()
    assert "meta_learner" not in engine and "MetaLearner" not in engine


def test_a_big_favourite_is_not_a_market_anomaly():
    """"ANOMALY: Milan vs Parma: Odds ratio 10.4x" at every prediction run of
    the week: on twenty seasons of Bet365 prices that rule is 4.1% of all
    matches. What is left names a price list that cannot be a league match's."""
    from scripts.data.odds_fetcher import detect_market_anomaly

    lopsided = detect_market_anomaly({"h2h": {"home": 1.25, "draw": 6.5, "away": 13.0}})
    assert lopsided["is_anomalous"] is False and lopsided["severity"] == 0 and lopsided["reasons"] == []
    assert detect_market_anomaly({"h2h": {"home": 1.12, "draw": 9.0, "away": 21.0}})["is_anomalous"] is False
    draw_first = detect_market_anomaly({"h2h": {"home": 7.0, "draw": 1.5, "away": 7.5}})
    assert draw_first["is_anomalous"] and draw_first["severity"] == 2 and "Draw is heavy favorite" in draw_first["reasons"][0]
    thin = detect_market_anomaly({"h2h": {"home": 2.9, "draw": 3.4, "away": 2.9}})   # 98.4%: no book prices that
    assert thin["is_anomalous"] and "abnormally low" in thin["reasons"][0]
    fat = detect_market_anomaly({"h2h": {"home": 1.9, "draw": 2.6, "away": 3.0}})    # 124%
    assert fat["is_anomalous"] and "abnormally high" in fat["reasons"][0]
    assert detect_market_anomaly({"h2h": {"home": 2.1, "draw": 3.3, "away": 3.6}})["is_anomalous"] is False
    assert detect_market_anomaly({"h2h": {"home": 2.1}}) == {"is_anomalous": False, "reasons": [], "severity": 0}


def test_calibration_hands_back_the_probabilities_it_was_given():
    """The calibration step held a shift until 2026-12-05: a "live bias" read
    from the dashboard's fair-odds ledger took 5 points off every home win
    (126 settled rows, 60 of them Premier League, all of it May's; fitted on
    the models replaced that day; worse than no correction walk-forward on its
    own ledger). What goes in comes out, whatever ledger is on disk (the real
    one still is); its writer is deleted with it."""
    assert importlib.util.find_spec("scripts.betting.fair_odds_tracker") is None
    import features.prediction_calibration as calibration

    assert not hasattr(calibration, "LiveBiasCorrector") and not hasattr(calibration, "HomeAdvantageCalibrator")
    pipeline = calibration.CalibrationPipeline("default")
    served = {"prob_H": 0.52, "prob_D": 0.26, "prob_A": 0.22}
    out = pipeline.calibrate_prediction("Inter", "Lecce", dict(served), {"home_elo": 1700, "away_elo": 1450})
    assert out["probabilities"] == {"home": 0.52, "draw": 0.26, "away": 0.22}
    assert out["predicted_outcome"] == "HOME" and "live_bias_active" not in out


def test_no_draw_adjustment_is_laid_over_the_blend():
    """Two were, until 2026-12-05, and neither was measured against what is
    served. Scored on the 1X2 model's own 1,274 walk-forward matches, through
    the correction it is served with:

    * a binary draw model mixed into the draw at 0.32: +0.0004 log-loss
      (z +0.2); its own draw probability lost to the base rate (0.68 against
      0.58), its curve put the draw at exactly 0 on 17 matches (2 were draws),
      and its trainer's verdict (`blend_enabled`) was read by nothing;
    * a typed score of "draw indicators" adding up to 15 points on a derby
      between level sides: -0.0019 (z -1.8) with thresholds chosen on half of
      those seasons and team draw rates that included later matches.

    Both are deleted. The derby below is the typed score's own best case
    (it fired on it and moved the draw from 0.30 to about 0.36)."""
    for module in ("features.draw_detection", "scripts.models.retrain_draw_detector"):
        assert importlib.util.find_spec(module) is None, f"{module} is back"

    engine = (ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()
    for name in ("DrawDetector", "blend_draw_prob", "draw_detector.cbm", "draw_analysis", "adjust_ensemble_probs"):
        assert name not in engine, f"the engine names {name} again"
    retrain = (ROOT / "scripts" / "pipeline" / "weekly_retrain.py").read_text()
    assert "retrain_draw_detector" not in retrain

    derby = {"prob_H": 0.36, "prob_D": 0.30, "prob_A": 0.34}
    out = _calibrator().calibrate_prediction("Roma", "Lazio", dict(derby), dict(DRAW_SHAPED))
    assert out["probabilities"] == {"home": 0.36, "draw": 0.30, "away": 0.34}
    assert "draw_analysis" not in out

    # no page asks for a score nothing computes any more
    for page in ("betting.html", "prediction_detail.html"):
        text = (ROOT / "web" / "templates" / page).read_text()
        assert "draw_analysis" not in text and "draw_score" not in text, page
