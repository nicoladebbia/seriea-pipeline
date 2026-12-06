"""The goal rows served beside the O/U models (``goal_predictions.json``).

Over 1.5 / 2.5 are the trained classifiers' numbers; the total and the lines
with no model of their own are the Poisson that gives the 2.5 model's
probability; with no promoted model there is no ladder at all.
"""
from __future__ import annotations

import json
import logging

import pytest

import scripts.models.over_under_model as oum
from ml.poisson import calculate_over_probability

# --- the ledger-deployed weight (fail-soft) ---------------------------------


def test_load_blend_weights_reads_deployed_override(tmp_path):
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"weights": {"2.5": 0.8, "1.5": "0.55"}, "fitted_at": "x"}))
    assert oum.load_blend_weights(p) == {"2.5": 0.8, "1.5": 0.55}


def test_load_blend_weights_ignores_out_of_range_and_garbage(tmp_path):
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"weights": {"2.5": 1.4, "1.5": "abc", "3.5": 0.0}}))
    assert oum.load_blend_weights(p) == {"3.5": 0.0}


def test_load_blend_weights_missing_or_corrupt_is_empty(tmp_path):
    assert oum.load_blend_weights(tmp_path / "nope.json") == {}
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    assert oum.load_blend_weights(p) == {}


# --- the row ----------------------------------------------------------------


def test_a_row_nobody_modelled_is_empty_not_zero():
    gp = oum.GoalPrediction(match="A vs B", home_team="A", away_team="B", date="2026-09-10")
    assert gp.ou_ml == {} and gp.ou_poisson == {} and gp.ou_blend_weight == {}
    assert gp.expected_total_goals is None and gp.total_from_line is None
    assert [getattr(gp, oum._attr(line)) for line in oum.LADDER_LINES] == [None] * 5
    assert oum.DEFAULT_ML_BLEND_WEIGHT == 1.0


@pytest.mark.parametrize("line", [0.5, 1.5, 2.5, 3.5, 4.5])
@pytest.mark.parametrize("mean", [0.4, 1.7, 2.6, 3.9, 6.5])
def test_the_poisson_mean_is_the_one_that_gives_the_probability(line, mean):
    p = calculate_over_probability(line, mean)
    assert oum.poisson_mean_for(p, line) == pytest.approx(mean, abs=1e-6)


def test_a_probability_no_match_has_is_answered_with_the_end_of_the_range():
    lo, hi = oum.MEAN_BOUNDS
    assert oum.poisson_mean_for(0.0, 2.5) == lo
    assert oum.poisson_mean_for(1.0, 2.5) == hi


def test_the_modelled_lines_are_served_as_the_models_say():
    """Frosinone v Inter, 2026-12-05: the typed total said 3.92 goals and Over
    2.5 at 75% beside the model's 54%. The row is the model's now."""
    gp = oum.predict_goals("Frosinone", "Inter", "2026-12-05", home_xg=1.38, away_xg=1.91,
                           ml_over={1.5: 0.7927, 2.5: 0.5424})
    assert gp.over_1_5 == 0.793 and gp.over_2_5 == 0.542
    assert gp.ou_ml == {"1.5": 0.7927, "2.5": 0.5424}
    assert gp.ou_blend_weight == {"1.5": 1.0, "2.5": 1.0}
    # the second leg is the Poisson of the xG models' own total, kept for the ledger
    assert gp.ou_poisson["2.5"] == round(float(calculate_over_probability(2.5, 1.38 + 1.91)), 4)


def test_the_total_and_the_other_lines_are_one_poisson_read_from_the_2_5_model():
    gp = oum.predict_goals("Frosinone", "Inter", "2026-12-05", home_xg=1.38, away_xg=1.91,
                           ml_over={1.5: 0.7927, 2.5: 0.5424})
    assert gp.total_from_line == "2.5"
    mean = oum.poisson_mean_for(0.542, 2.5)
    assert gp.expected_total_goals == round(mean, 2)
    for line in (0.5, 3.5, 4.5):
        assert getattr(gp, oum._attr(line)) == round(float(calculate_over_probability(line, mean)), 3)
    # the two sides share that total in the ratio of the xG models' numbers
    assert gp.expected_home_goals == round(mean * 1.38 / 3.29, 2)
    assert gp.expected_away_goals == round(mean * 1.91 / 3.29, 2)
    assert gp.expected_home_goals + gp.expected_away_goals == pytest.approx(gp.expected_total_goals, abs=0.011)


@pytest.mark.parametrize("ml_over", [
    {1.5: 0.7927, 2.5: 0.5424},
    {1.5: 0.93, 2.5: 0.31},      # the two models far apart
    {1.5: 0.52, 2.5: 0.50},      # and nearly on top of each other
    {2.5: 0.70},
    {1.5: 0.60},
])
def test_the_ladder_never_rises_with_the_line(ml_over):
    gp = oum.predict_goals("A", "B", "2026-12-05", home_xg=1.2, away_xg=1.1, ml_over=ml_over)
    ladder = [getattr(gp, oum._attr(line)) for line in oum.LADDER_LINES]
    assert None not in ladder
    assert all(a >= b for a, b in zip(ladder, ladder[1:])), ladder


def test_with_the_1_5_model_alone_the_ladder_is_read_from_it():
    gp = oum.predict_goals("A", "B", "2026-12-05", home_xg=1.2, away_xg=1.1, ml_over={1.5: 0.76})
    assert gp.total_from_line == "1.5" and gp.over_1_5 == 0.76
    assert "2.5" not in gp.ou_ml          # Over 2.5 is on the row, and nothing calls it a model's
    mean = oum.poisson_mean_for(0.76, 1.5)
    assert gp.over_2_5 == round(float(calculate_over_probability(2.5, mean)), 3)


def test_with_no_promoted_model_there_is_no_ladder_and_no_total():
    gp = oum.predict_goals("A", "B", "2026-12-05", home_xg=1.38, away_xg=1.91, ml_over=None)
    assert [getattr(gp, oum._attr(line)) for line in oum.LADDER_LINES] == [None] * 5
    assert gp.expected_total_goals is None and gp.total_from_line is None
    assert gp.ou_ml == {} and gp.ou_poisson == {}
    # the xG models' own numbers, and nobody adds them up
    assert (gp.expected_home_goals, gp.expected_away_goals) == (1.38, 1.91)


def test_with_no_xg_numbers_the_model_still_serves_its_lines_and_nothing_is_split():
    gp = oum.predict_goals("A", "B", "2026-12-05", home_xg=None, away_xg=0.0, ml_over={2.5: 0.55})
    assert gp.over_2_5 == 0.55 and gp.expected_total_goals is not None
    assert gp.expected_home_goals is None and gp.expected_away_goals is None
    assert gp.ou_poisson == {} and gp.ou_blend_weight == {"2.5": 1.0}


def test_a_deployed_weight_still_blends_the_two_legs():
    gp = oum.predict_goals("Frosinone", "Inter", "2026-12-05", home_xg=1.38, away_xg=1.91,
                           ml_over={1.5: 0.7927, 2.5: 0.5424}, blend_weights={"2.5": 0.5})
    assert gp.ou_blend_weight == {"1.5": 1.0, "2.5": 0.5}
    poisson_leg = float(calculate_over_probability(2.5, 1.38 + 1.91))
    assert gp.over_2_5 == round(0.5 * 0.5424 + 0.5 * poisson_leg, 3)
    assert gp.over_1_5 == 0.793
    # the total follows the SERVED Over 2.5, not the classifier's leg
    assert gp.expected_total_goals == round(oum.poisson_mean_for(gp.over_2_5, 2.5), 2)


def test_two_models_that_contradict_each_other_are_named_and_left_alone(caplog):
    with caplog.at_level(logging.WARNING, logger=oum.log.name):
        gp = oum.predict_goals("A", "B", "2026-12-05", home_xg=1.2, away_xg=1.1, ml_over={1.5: 0.55, 2.5: 0.61})
    assert (gp.over_1_5, gp.over_2_5) == (0.55, 0.61)
    assert "A vs B" in caplog.text and "contradict" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=oum.log.name):
        oum.predict_goals("A", "B", "2026-12-05", home_xg=1.2, away_xg=1.1, ml_over={1.5: 0.75, 2.5: 0.5})
    assert caplog.text == ""


def test_no_typed_table_stands_behind_a_goal_row():
    """The module served a total from a team-strength table and stacked
    modifiers ("big stadium" +0.05 goals, "derby" -0.20), and wrote a second
    list of recommended bets. Measured worse than the base rate on every line;
    none of it may come back."""
    for name in ("GOAL_FACTORS", "TEAM_STRENGTHS", "calculate_expected_goals", "get_team_strength",
                 "derive_team_strengths", "calculate_over_under_value", "OverUnderBet", "load_totals_odds",
                 "load_form_data"):
        assert not hasattr(oum, name), name
    fields = set(oum.GoalPrediction.__dataclass_fields__)
    assert not fields & {"factors", "confidence", "confidence_rank", "home_attack_strength"}


# --- from predictions.json to the file --------------------------------------


def test_ml_probs_from_predictions_reads_the_classifier_leg_and_skips_rows_without_it():
    rows = [
        {"match": "Inter vs Udinese",
         "component_predictions": {"over_under_ml": {"1.5": 0.7873, "2.5": "0.5823"}}},
        {"match": "Lecce vs Monza", "component_predictions": {}},
        {"match": "Genoa vs Frosinone"},
        {"component_predictions": {"over_under_ml": {"2.5": 0.5}}},        # no match key
    ]
    assert oum.ml_probs_from_predictions(rows) == {
        "Inter vs Udinese": {1.5: 0.7873, 2.5: 0.5823},
    }
    assert oum.ml_probs_from_predictions([]) == {}
    assert oum.ml_probs_from_predictions(None) == {}


def _served(tmp_path, monkeypatch, rows):
    """Run the real refresh on ``rows`` with every path in tmp; the file's rows."""
    (tmp_path / "upcoming").mkdir()
    src = tmp_path / "upcoming" / "predictions.json"
    src.write_text(json.dumps({"predictions": rows}))
    monkeypatch.setattr(oum, "DATA_DIR", tmp_path)
    monkeypatch.setattr(oum, "OU_BLEND_WEIGHTS", tmp_path / "models" / "ou_blend_weights.json")
    monkeypatch.setattr(oum, "load_predictions", lambda: rows)
    n = oum.refresh_from_predictions(src)
    out = tmp_path / "upcoming" / "goal_predictions.json"
    return n, (json.loads(out.read_text()) if out.exists() else None)


def test_the_refresh_writes_one_row_per_fixture_from_the_prediction_file(tmp_path, monkeypatch):
    n, payload = _served(tmp_path, monkeypatch, [
        {"match": "Inter vs Udinese", "date": "2026-12-13", "home_xg": 1.9, "away_xg": 0.8,
         "component_predictions": {"over_under_ml": {"1.5": 0.8, "2.5": 0.6}}},
        {"match": "Lecce vs Monza", "date": "2026-12-14", "home_xg": 1.1, "away_xg": 1.0},
        {"match": "not a fixture"},
    ])
    assert n == 2
    by_match = {r["match"]: r for r in payload["predictions"]}
    inter = by_match["Inter vs Udinese"]
    assert (inter["over_1_5"], inter["over_2_5"], inter["total_from_line"]) == (0.8, 0.6, "2.5")
    assert inter["ou_ml"] == {"1.5": 0.8, "2.5": 0.6} and inter["league"] == "serie_a"
    lecce = by_match["Lecce vs Monza"]
    assert lecce["over_2_5"] is None and lecce["expected_total_goals"] is None and lecce["ou_ml"] == {}
    assert (lecce["expected_home_goals"], lecce["expected_away_goals"]) == (1.1, 1.0)
    # the file holds what the row holds and no field of the deleted table
    assert not {"factors", "confidence", "home_attack_strength"} & set(inter)


def test_the_refresh_writes_nothing_when_there_is_nothing_to_serve(tmp_path, monkeypatch):
    n, payload = _served(tmp_path, monkeypatch, [])
    assert n == 0 and payload is None


def test_a_week_with_no_promoted_model_says_so(tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=oum.log.name):
        n, payload = _served(tmp_path, monkeypatch, [
            {"match": "Lecce vs Monza", "date": "2026-12-14", "home_xg": 1.1, "away_xg": 1.0}])
    assert n == 1 and payload["predictions"][0]["total_from_line"] is None
    assert "carries no ladder" in caplog.text
