"""Feedback analysis: every archived prediction joined to its result on the match table."""
from __future__ import annotations

import json

import pandas as pd

import scripts.analysis.feedback_analyzer as fa


def test_analyzer_joins_archive_against_matches_parquet(monkeypatch, tmp_path):
    monkeypatch.setattr(fa, "ARCHIVE_PATH", tmp_path / "arch.json")
    monkeypatch.setattr(fa, "MATCHES_PATH", tmp_path / "matches.parquet")
    (tmp_path / "arch.json").write_text(json.dumps({
        "Genoa vs Como_2026-09-04": {
            "match": "Genoa vs Como", "home_team": "Genoa", "away_team": "Como",
            "date": "2026-09-04", "predicted_outcome": "AWAY",
            "probabilities": {"home": 0.23, "draw": 0.28, "away": 0.49},
            "component_predictions": {"ml": {"prob_H": 0.23, "prob_D": 0.3,
                                             "prob_A": 0.47}}},
        # EPL row must be excluded by the default serie_a filter
        "Hull vs Aston Villa_2026-09-05": {
            "match": "Hull vs Aston Villa", "home_team": "Hull",
            "away_team": "Aston Villa", "date": "2026-09-05",
            "predicted_outcome": "HOME", "probabilities": {}},
        # unplayed match must not join
        "Inter vs Udinese_2026-09-14": {
            "match": "Inter vs Udinese", "home_team": "Inter",
            "away_team": "Udinese", "date": "2026-09-14",
            "predicted_outcome": "HOME", "probabilities": {}},
    }))
    pd.DataFrame([
        {"match_date": "2026-09-04", "home_team": "Genoa", "away_team": "Como",
         "home_score": 1, "away_score": 4, "result": "A", "league": "serie_a"},
        {"match_date": "2026-09-05", "home_team": "Hull",
         "away_team": "Aston Villa", "home_score": 0, "away_score": 2,
         "result": "A", "league": "premier_league"},
    ]).to_parquet(tmp_path / "matches.parquet")

    rows = fa.match_predictions_to_results()
    assert len(rows) == 1
    assert rows[0]["actual_outcome"] == "AWAY"
    assert rows[0]["league"] == "serie_a"
    assert rows[0]["total_goals"] == 5
    both = fa.match_predictions_to_results(league=None)
    assert {r["league"] for r in both} == {"serie_a", "premier_league"}


def test_analyzer_one_day_date_drift_still_joins(monkeypatch, tmp_path):
    monkeypatch.setattr(fa, "ARCHIVE_PATH", tmp_path / "arch.json")
    monkeypatch.setattr(fa, "MATCHES_PATH", tmp_path / "matches.parquet")
    (tmp_path / "arch.json").write_text(json.dumps({
        "k": {"match": "Roma vs Lazio", "home_team": "Roma", "away_team": "Lazio",
              "date": "2026-09-04", "predicted_outcome": "HOME",
              "probabilities": {}}}))
    pd.DataFrame([{"match_date": "2026-09-05", "home_team": "Roma",
                   "away_team": "Lazio", "home_score": 2, "away_score": 0,
                   "result": "H", "league": "serie_a"}]
                 ).to_parquet(tmp_path / "matches.parquet")
    rows = fa.match_predictions_to_results()
    assert len(rows) == 1 and rows[0]["actual_outcome"] == "HOME"


def test_a_settled_prediction_with_no_expected_goals_is_graded_and_left_out_of_the_xg_error(monkeypatch, tmp_path):
    """The engine writes ``home_xg`` / ``away_xg`` as None when the xG models
    gave nothing for a match. The xG block compared that with 0 and raised, so
    the first such row to be settled would have stopped the whole report from
    being written again (the pipeline step catches and prints). The row is
    made by the engine's own function."""
    from scripts.prediction.ensemble_prediction_engine import served_expected_goals

    monkeypatch.setattr(fa, "ARCHIVE_PATH", tmp_path / "arch.json")
    monkeypatch.setattr(fa, "MATCHES_PATH", tmp_path / "matches.parquet")
    no_xg = served_expected_goals(None)
    with_xg = served_expected_goals({"xg_details": {"home_xg": 1.84, "away_xg": 0.9}})
    assert no_xg["home_xg"] is None and with_xg["home_xg"] == 1.84
    (tmp_path / "arch.json").write_text(json.dumps({
        "a": {"match": "Roma vs Lazio", "home_team": "Roma", "away_team": "Lazio", "date": "2026-09-05",
              "predicted_outcome": "HOME", "probabilities": {}, **no_xg},
        "b": {"match": "Genoa vs Como", "home_team": "Genoa", "away_team": "Como", "date": "2026-09-05",
              "predicted_outcome": "HOME", "probabilities": {}, **with_xg},
    }))
    pd.DataFrame([
        {"match_date": "2026-09-05", "home_team": "Roma", "away_team": "Lazio",
         "home_score": 2, "away_score": 0, "result": "H", "league": "serie_a"},
        {"match_date": "2026-09-05", "home_team": "Genoa", "away_team": "Como",
         "home_score": 1, "away_score": 1, "result": "D", "league": "serie_a"},
    ]).to_parquet(tmp_path / "matches.parquet")

    rows = fa.match_predictions_to_results()
    assert len(rows) == 2
    assert {r["match"]: r["home_xg"] for r in rows} == {"Roma vs Lazio": None, "Genoa vs Como": 1.84}
    xg = fa.compute_xg_accuracy(rows)
    assert xg["n_matches"] == 1 and xg["home_mean_error"] == 0.84 and xg["away_mean_error"] == -0.1
    assert fa.compute_xg_accuracy([r for r in rows if r["home_xg"] is None]) == {"status": "no_xg_data"}
