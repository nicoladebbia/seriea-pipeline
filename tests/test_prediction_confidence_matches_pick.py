"""The confidence on a prediction must be the PICKED outcome's probability.

Archived Bologna v Udinese 2026-02-23 carried `predicted_outcome: "DRAW"` with
`confidence: 0.4016`, the HOME probability. A draw-candidate override flipped
the pick without moving the confidence, which was still the largest of the
three, and the row was classified on an outcome it did not pick.

That override was DELETED 2026-09-07 after a held-out replay measured it at net
zero. The typed draw score behind it went on 2026-12-05, and the "calibration
pipeline" that held both went the same day: the pick is the engine's `pick_of`.
These tests pin the confidence-follows-the-pick invariant, the deletions, and
that nothing between the model and the page moves a probability.
"""

import importlib.util
from pathlib import Path

import pytest

from scripts.prediction.ensemble_prediction_engine import pick_of

# The archived row, to 4dp: the draw is inside 3 points of the leader, home leads.
BOLOGNA = {"prob_H": 0.4016, "prob_D": 0.3980, "prob_A": 0.2004}


def test_a_draw_candidate_no_longer_overrides_the_argmax_pick():
    """The deleted override, pinned. Bologna v Udinese is its exact shape."""
    # Precondition: the old override's condition is armed here, or this test
    # proves nothing (a rejection test needs a true positive) ...
    assert BOLOGNA["prob_D"] > 0.28
    assert BOLOGNA["prob_D"] >= max(BOLOGNA["prob_H"], BOLOGNA["prob_A"]) - 0.03
    # ... so the old code returned DRAW on exactly these inputs.
    assert pick_of(dict(BOLOGNA)) == ("HOME", pytest.approx(BOLOGNA["prob_H"]))


def test_confidence_equals_the_probability_of_whatever_was_picked():
    """The invariant across every branch of the if/elif/else."""
    key = {"HOME": "prob_H", "DRAW": "prob_D", "AWAY": "prob_A"}
    shapes = {
        "home leads": {"prob_H": 0.50, "prob_D": 0.28, "prob_A": 0.22},
        "draw leads": {"prob_H": 0.30, "prob_D": 0.45, "prob_A": 0.25},
        "away leads": {"prob_H": 0.22, "prob_D": 0.28, "prob_A": 0.50},
        "near tie": dict(BOLOGNA),
        "home and away level": {"prob_H": 0.40, "prob_D": 0.20, "prob_A": 0.40},
        "away and draw level": {"prob_H": 0.20, "prob_D": 0.40, "prob_A": 0.40},
    }
    seen = set()
    for name, probs in shapes.items():
        pick, confidence = pick_of(dict(probs))
        seen.add(pick)
        assert confidence == probs[key[pick]], f"{name}: confidence does not match the pick"
        assert confidence == max(probs.values()), f"{name}: the pick is not a most probable outcome"
    # All three branches were actually exercised, so the sweep is not vacuous.
    assert seen == {"HOME", "DRAW", "AWAY"}
    # a tie goes home before away before draw
    assert pick_of(shapes["home and away level"])[0] == "HOME"
    assert pick_of(shapes["away and draw level"])[0] == "AWAY"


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


def test_no_running_correction_waits_behind_a_switch():
    """A "correction layer" sat in the engine behind ENABLE_CORRECTION_LAYER:
    an exponential average of the last errors per (pick, confidence band),
    added back onto the served 1X2. It was switched off in August after it
    served 14 of 20 fixtures at 0.98 / 0.01 / 0.01, and it went on being fed:
    every prediction run appended to a ledger and every settlement updated the
    averages from it. Walk-forward on the model's own 1,274 out-of-fold
    matches, served through the class bias, it loses at every setting tried
    (as shipped +0.0377 log-loss, z +4.0; the mildest +0.0136, z +2.1). The
    module, its switch, its ledger writer and its updater are deleted, and so
    is the formation adjustment that stood beside it under `if False`."""
    assert importlib.util.find_spec("ml.correction_layer") is None
    engine = (ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()
    for name in ("correction_layer", "CORRECTION_LAYER", "append_to_ledger", "correction_deltas",
                 "formation_adjustment", "if False"):
        assert name not in engine, f"the engine names {name} again"
    for path in ("scripts/pipeline/scheduler.py", "ml/training.py"):
        source = (ROOT / path).read_text()
        assert "correction_layer" not in source and "CorrectionLayer" not in source, path


def test_no_lesson_waits_in_shadow():
    """A "lessons" system stood beside the correction layer: after every run a
    writer turned the settled predictions and the betting record into typed
    corrections (a team's xG moved by its mean error, a confidence band's top
    probability shifted by half its miss, every 1X2 probability pulled toward
    one third because the 1X2 BETS had lost money), and the engine applied
    them "in shadow": never served since April, computed at every run, two
    fields on every prediction row and a rewrite of lessons.json to count the
    applications. The two on file on 2026-12-05 were the market kind, from 23
    and 5 bets, with 19 of 20 applications used and none graded. Nothing could
    promote one, and a correction laid over the served number is the design
    the correction layer was measured on (worse at every setting) and the
    rules above already refuse: a signal goes into the model's frame and
    through its gate. Deleted with what fed it and what it fed."""
    for module in ("scripts.pipeline.lesson_writer", "scripts.pipeline.learning_loop"):
        assert importlib.util.find_spec(module) is None, module
    engine = (ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()
    for name in ("_apply_lessons", "_load_lessons", "lessons_applied", "lessons_shadow", "lessons.json"):
        assert name not in engine, f"the engine names {name} again"

    from scripts.analysis.feedback_analyzer import ARCHIVED_FIELDS

    assert not [field for field in ARCHIVED_FIELDS if "lesson" in field]
    pipeline = (ROOT / "scripts" / "pipeline" / "run_full_pipeline.py").read_text()
    assert "learning_loop" not in pipeline and "lesson" not in pipeline


def test_no_stake_multiplier_is_typed_from_three_bets_and_no_report_recounts_the_journal():
    """The same job wrote three more files after every run. A stake multiplier
    per market from as few as three bets (BTTS x0.5 on 5, O/U 3.5 x0.5 on 4):
    its reader in the betting engine was a function nobody called. A "drift
    report": a two-sample test of the last two seasons against the twenty
    before on every numeric column, 624 of 942 "drifted" at every run and red
    on the system page above 50. And a second count of the journal for the
    analytics page (won and lost only: 188 settled beside the ledger's 191)."""
    betting = (ROOT / "scripts" / "betting" / "betting_unified.py").read_text()
    assert "market_adjustments" not in betting and "market_multipliers" not in betting
    app = (ROOT / "web" / "app.py").read_text()
    for name in ("market_adjustments", "drift_report", "prediction_audit", "roi_report", "lessons.json"):
        assert name not in app, f"web/app.py reads {name} again"
    for page in ("system.html", "analytics.html"):
        template = (ROOT / "web" / "templates" / page).read_text()
        assert "drift_report" not in template and "roi_report" not in template, page


def test_one_path_releases_a_model():
    """`run_full_pipeline.py --challenger` retrained the xG and 1X2 models and
    copied them over the served ones when a "high-confidence accuracy" beat
    the one in `extended_model_metadata.json` by half a point. No trainer has
    written that file since the rebuild, so the incumbent's number was 0 and
    any candidate won by its whole accuracy: a release with no gate, one flag
    away. The weekly retrain's gates are the only way a model is replaced."""
    assert importlib.util.find_spec("scripts.models.model_challenger") is None
    pipeline = (ROOT / "scripts" / "pipeline" / "run_full_pipeline.py").read_text()
    assert "challenger" not in pipeline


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
    own ledger). The step is gone with its writer: the engine picks from the
    probabilities it combined and hands the same ones on."""
    assert importlib.util.find_spec("scripts.betting.fair_odds_tracker") is None
    assert importlib.util.find_spec("features.prediction_calibration") is None
    engine_src = (ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()
    assert "calibrate_prediction" not in engine_src and "CalibrationPipeline" not in engine_src
    served = {"prob_H": 0.52, "prob_D": 0.26, "prob_A": 0.22}
    before = dict(served)
    assert pick_of(served) == ("HOME", 0.52)
    assert served == before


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
    before = dict(derby)
    assert pick_of(derby) == ("HOME", 0.36)
    assert derby == before

    # no page asks for a score nothing computes any more
    for page in ("betting.html", "prediction_detail.html"):
        text = (ROOT / "web" / "templates" / page).read_text()
        assert "draw_analysis" not in text and "draw_score" not in text, page
