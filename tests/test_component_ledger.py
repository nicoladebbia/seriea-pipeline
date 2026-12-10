"""Component ledger: ex-ante freeze, grading math, rot alarm, gated refit."""
from __future__ import annotations

import json
import math

import pandas as pd

import scripts.prediction.component_ledger as cl


def _patch(monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(cl, "PREDICTIONS", tmp_path / "preds.json")
    monkeypatch.setattr(cl, "MATCHES", tmp_path / "matches.parquet")
    monkeypatch.setattr(cl, "WEIGHTS_OVERRIDE", tmp_path / "weights.json")
    monkeypatch.setattr(cl, "_nt", lambda s: s)


def _pred_row(home="Genoa", away="Como", date="2026-09-10", ph=0.5):
    return {"league": "serie_a", "home_team": home, "away_team": away,
            "date": date,
            "component_predictions": {
                "ml": {"prob_H": ph, "prob_D": 0.3, "prob_A": round(0.7 - ph, 4)},
                "market": {"prob_H": 0.4, "prob_D": 0.3, "prob_A": 0.3},
            },
            "weights_applied": {"ml": 0.6, "market": 0.4},
            "betting_probabilities": {"home": 0.45, "draw": 0.3, "away": 0.25}}


def test_snapshot_upserts_pre_kickoff_then_freezes(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    kick = 2_000_000.0
    monkeypatch.setattr(cl, "_kickoff_by_pair",
                        lambda: {("Genoa", "Como"): kick})
    cl.PREDICTIONS.write_text(json.dumps({"predictions": [_pred_row(ph=0.5)]}))
    assert cl.snapshot(now_ts=kick - 7200)["stored"] == 1
    # refresh pre-kickoff: the newer forecast wins
    cl.PREDICTIONS.write_text(json.dumps({"predictions": [_pred_row(ph=0.55)]}))
    assert cl.snapshot(now_ts=kick - 600)["stored"] == 1
    # post-kickoff: freeze once, then refuse
    cl.PREDICTIONS.write_text(json.dumps({"predictions": [_pred_row(ph=0.99)]}))
    assert cl.snapshot(now_ts=kick + 60)["frozen"] == 1
    assert cl.snapshot(now_ts=kick + 120)["skipped"] == 1
    led = json.loads(cl.LEDGER.read_text())
    row = led["matches"]["2026-09-10_Genoa_Como"]
    assert row["components"]["ml"]["prob_H"] == 0.55   # last PRE-kickoff value
    assert row["frozen_at"]


def test_snapshot_refuses_post_hoc_row_with_unknown_kickoff(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    monkeypatch.setattr(cl, "_kickoff_by_pair", lambda: {})
    cl.PREDICTIONS.write_text(json.dumps(
        {"predictions": [_pred_row(date="2000-01-01")]}))
    out = cl.snapshot(now_ts=3_000_000.0)
    assert out["stored"] == 0                      # ex-ante or nothing


def test_settle_grades_each_component(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    led = {"matches": {"2026-09-10_Genoa_Como": {
        "date": "2026-09-10", "home": "Genoa", "away": "Como",
        "kickoff_ts": 1.0, "frozen_at": "x", "settled_at": None,
        "components": {"ml": {"prob_H": 0.5, "prob_D": 0.3, "prob_A": 0.2}},
        "ensemble": {"home": 0.5, "draw": 0.3, "away": 0.2},
    }}, "alarm_state": {}}
    cl.LEDGER.write_text(json.dumps(led))
    pd.DataFrame([{"match_date": "2026-09-10", "home_team": "Genoa",
                   "away_team": "Como", "result": "H", "league": "serie_a"}]
                 ).to_parquet(cl.MATCHES)
    assert cl.settle() == 1
    g = json.loads(cl.LEDGER.read_text())["matches"][
        "2026-09-10_Genoa_Como"]["grades"]["ml"]
    assert g["brier"] == round(0.25 + 0.09 + 0.04, 4)
    assert g["log_loss"] == round(-math.log(0.5), 4)
    assert g["correct"] == 1


def _settled_ledger(n, good="market", bad="ml"):
    """n settled rows where `good` nails the outcome and every other leg is noise."""
    matches = {}
    for i in range(n):
        out = "HDA"[i % 3]
        probs_good = {"prob_H": 0.1, "prob_D": 0.1, "prob_A": 0.1}
        probs_good["prob_" + out] = 0.8
        comps = {name: {"prob_H": 0.34, "prob_D": 0.33, "prob_A": 0.33}
                 for name in {bad, "ml", "xg", "player_xg", "market"}}
        comps[good] = probs_good
        matches[f"2026-01-{i:02d}_H{i}_A{i}"] = {
            "date": f"2026-01-{i % 28 + 1:02d}", "home": f"H{i}", "away": f"A{i}",
            "settled_at": "x", "outcome": out, "components": comps,
            "grades": {name: cl._grade(p, out) for name, p in comps.items()},
        }
    return {"matches": matches, "alarm_state": {}}


def test_refit_below_floor_is_report_only(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    cl.LEDGER.write_text(json.dumps(_settled_ledger(30)))
    rep = cl.refit_weights()
    assert rep["status"] == "below-floor"
    assert not cl.WEIGHTS_OVERRIDE.exists()


def test_refit_gives_a_share_to_the_leg_that_earned_it(monkeypatch, tmp_path):
    """The model alone is what is in use; the xG leg nails every outcome here."""
    _patch(monkeypatch, tmp_path)
    cl.LEDGER.write_text(json.dumps(_settled_ledger(150, good="xg", bad="ml")))
    rep = cl.refit_weights()
    assert rep["status"] == "deployed"
    assert rep["weights_current"] == cl.DEFAULT_WEIGHTS
    w = json.loads(cl.WEIGHTS_OVERRIDE.read_text())["weights"]
    assert set(w) == set(cl.MIX)
    assert w["xg"] > 0.2                       # weight moved TOWARD the good leg
    assert w["ml"] < 0.8                       # and away from the noise leg
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert rep["holdout_ll_new"] < rep["holdout_ll_current"]
    assert rep["holdout_z"] >= cl.REFIT_Z


def test_the_price_being_the_best_forecast_gives_it_no_share(monkeypatch, tmp_path):
    """It is graded beside the legs and is the bar they are held to, not an
    ingredient: until 2026-12-05 a refit moved the served number toward it."""
    _patch(monkeypatch, tmp_path)
    cl.LEDGER.write_text(json.dumps(_settled_ledger(150, good="market", bad="ml")))
    rep = cl.refit_weights()
    assert rep["status"] == "gated-fail"
    assert "market" not in rep["weights_fitted"] and "factor" not in rep["weights_fitted"]
    assert rep["weights_fitted"] == cl.DEFAULT_WEIGHTS
    assert not cl.WEIGHTS_OVERRIDE.exists()


def test_a_row_frozen_with_the_old_legs_still_counts(monkeypatch, tmp_path):
    """Rows frozen before 2026-12-05 hold a factor leg; the refit reads the mix legs."""
    _patch(monkeypatch, tmp_path)
    led = _settled_ledger(150, good="xg", bad="ml")
    for row in led["matches"].values():
        row["components"]["factor"] = {"prob_H": 0.34, "prob_D": 0.33, "prob_A": 0.33}
    cl.LEDGER.write_text(json.dumps(led))
    assert cl.refit_weights()["n"] == 150


def test_a_snapshot_keeps_the_legs_that_are_graded_and_no_other(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    monkeypatch.setattr(cl, "_kickoff_by_pair", lambda: {("Genoa", "Como"): 2_000_000.0})
    row = _pred_row()
    row["component_predictions"]["xg"] = {"prob_H": 0.4, "prob_D": 0.3, "prob_A": 0.3}
    row["component_predictions"]["factor"] = {"prob_H": 0.6, "prob_D": 0.2, "prob_A": 0.2}
    row["component_predictions"]["xg_details"] = {"home_xg": 1.4, "away_xg": 1.1}
    cl.PREDICTIONS.write_text(json.dumps({"predictions": [row]}))
    assert cl.snapshot(now_ts=1_000_000.0)["stored"] == 1
    kept = json.loads(cl.LEDGER.read_text())["matches"]["2026-09-10_Genoa_Como"]["components"]
    assert set(kept) == {"ml", "xg", "market"}


def test_rot_alarm_fires_once_and_clears(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    led = _settled_ledger(60, good="market", bad="ml")
    # degrade ml's RECENT window only: last 20 rows get max-wrong grades
    keys = sorted(led["matches"], key=lambda k: (led["matches"][k]["date"], k))
    for k in keys[-cl.ROLL_RECENT:]:
        led["matches"][k]["grades"]["ml"] = {"brier": 2.0, "log_loss": 6.0,
                                             "correct": 0}
    cl.LEDGER.write_text(json.dumps(led))
    first = cl.rot_alarm()
    assert first and "ml" in first
    assert cl.rot_alarm() is None              # change-gated: no repeat

def test_drift_alarm_fires_on_skewed_upcoming_row_and_clears(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    led = {"matches": {"2026-09-10_Genoa_Como": {
        "date": "2026-09-10", "home": "Genoa", "away": "Como",
        "settled_at": None,
        "ml_drift": {"n_out": 20, "n_checked": 126, "out": ["home_elo", "away_elo"]},
    }}, "alarm_state": {}}
    cl.LEDGER.write_text(json.dumps(led))
    first = cl.drift_alarm()
    assert first and "Genoa" in first and "20/126" in first
    assert cl.drift_alarm() is None            # change-gated: no repeat
    led["matches"]["2026-09-10_Genoa_Como"]["ml_drift"]["n_out"] = 0
    led["alarm_state"] = {"ml_drift": "degraded"}
    cl.LEDGER.write_text(json.dumps(led))
    assert cl.drift_alarm() is None            # clears silently
    assert json.loads(cl.LEDGER.read_text())["alarm_state"]["ml_drift"] == "ok"


def _toy_classifier(tmp_path):
    """MLClassifier wrapping a tiny CatBoost where feature 'driver' decides."""
    import numpy as np
    from catboost import CatBoostClassifier

    import scripts.prediction.ensemble_prediction_engine as eng
    rng = np.random.default_rng(7)
    X = pd.DataFrame({"driver": rng.normal(0, 1, 300),
                      "noise_a": rng.normal(0, 1, 300),
                      "noise_b": rng.normal(0, 1, 300)})
    y = np.where(X.driver > 0.5, 0, np.where(X.driver < -0.5, 2, 1))
    model = CatBoostClassifier(iterations=30, depth=3, verbose=0,
                               loss_function="MultiClass", random_seed=1)
    model.fit(X, y)
    clf = eng.MLClassifier()
    clf.model = model
    clf.loaded = True
    clf.use_ensemble = False
    clf.feature_names = list(X.columns)
    return clf, X


def test_explain_last_names_the_real_driver(tmp_path):
    clf, X = _toy_classifier(tmp_path)
    clf._last_X = X.iloc[[0]]
    exp = clf.explain_last()
    assert exp is not None
    assert exp["class"] in ("H", "D", "A")
    assert exp["drivers"][0]["feature"] == "driver"   # top |SHAP| = true cause
    assert abs(exp["drivers"][0]["shap"]) > 0


def test_check_drift_counts_out_of_band_features(tmp_path):
    clf, X = _toy_classifier(tmp_path)
    clf._train_quantiles_cache = {"driver": [-2.0, 2.0], "noise_a": [-2.0, 2.0],
                                  "noise_b": [-2.0, 2.0]}
    inside = pd.DataFrame([{"driver": 0.1, "noise_a": 0.2, "noise_b": -0.3}])
    assert clf._check_drift(inside) == {"n_out": 0, "n_checked": 3, "out": []}
    skewed = pd.DataFrame([{"driver": 9.9, "noise_a": -8.0, "noise_b": 0.0}])
    d = clf._check_drift(skewed)
    assert d["n_out"] == 2 and set(d["out"]) == {"driver", "noise_a"}


# ---------------------------------------------------------------------------
# O/U leg — the probability the bets are actually priced on
# ---------------------------------------------------------------------------

def _patch_ou(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    monkeypatch.setattr(cl, "GOAL_PREDICTIONS", tmp_path / "goal_preds.json")
    monkeypatch.setattr(cl, "OU_WEIGHTS_OVERRIDE", tmp_path / "ou_weights.json")


def _goal_row(home="Genoa", away="Como", ml25=0.6, po25=0.5, w=0.65):
    served = round(w * ml25 + (1 - w) * po25, 3)
    return {"match": f"{home} vs {away}", "date": "2026-09-10",
            "over_1_5": 0.77, "over_2_5": served,
            "ou_ml": {"2.5": ml25}, "ou_poisson": {"2.5": po25},
            "ou_blend_weight": {"2.5": w}}


def test_snapshot_attaches_ou_legs_and_settle_grades_them_against_total_goals(
        monkeypatch, tmp_path):
    _patch_ou(monkeypatch, tmp_path)
    kick = 2_000_000.0
    monkeypatch.setattr(cl, "_kickoff_by_pair", lambda: {("Genoa", "Como"): kick})
    cl.PREDICTIONS.write_text(json.dumps({"predictions": [_pred_row()]}))
    cl.GOAL_PREDICTIONS.write_text(json.dumps({"predictions": [_goal_row()]}))
    assert cl.snapshot(now_ts=kick - 600)["stored"] == 1
    row = json.loads(cl.LEDGER.read_text())["matches"]["2026-09-10_Genoa_Como"]
    assert row["ou"] == {"2.5": {"ml": 0.6, "poisson": 0.5, "served": 0.565, "w": 0.65}}
    assert "1.5" not in row["ou"]                       # no ML leg for 1.5 → not graded

    pd.DataFrame([{"match_date": "2026-09-10", "home_team": "Genoa", "away_team": "Como",
                   "result": "H", "league": "serie_a", "home_score": 2, "away_score": 1}]
                 ).to_parquet(cl.MATCHES)
    assert cl.settle() == 1
    row = json.loads(cl.LEDGER.read_text())["matches"]["2026-09-10_Genoa_Como"]
    assert row["total_goals"] == 3                      # 3 > 2.5 → over
    g = row["ou_grades"]["2.5"]
    assert g["ml"] == {"brier": round(0.4 ** 2, 4), "log_loss": round(-math.log(0.6), 4),
                       "correct": 1}
    assert g["poisson"]["correct"] == 1 and g["served"]["brier"] == round((1 - 0.565) ** 2, 4)
    assert "ou" in cl.summary() and cl.summary()["ou"]["2.5"]["ml"]["n"] == 1


def test_settle_without_score_columns_grades_1x2_and_leaves_ou_ungraded(monkeypatch, tmp_path):
    _patch_ou(monkeypatch, tmp_path)
    kick = 2_000_000.0
    monkeypatch.setattr(cl, "_kickoff_by_pair", lambda: {("Genoa", "Como"): kick})
    cl.PREDICTIONS.write_text(json.dumps({"predictions": [_pred_row()]}))
    cl.GOAL_PREDICTIONS.write_text(json.dumps({"predictions": [_goal_row()]}))
    cl.snapshot(now_ts=kick - 600)
    pd.DataFrame([{"match_date": "2026-09-10", "home_team": "Genoa", "away_team": "Como",
                   "result": "H", "league": "serie_a"}]).to_parquet(cl.MATCHES)
    assert cl.settle() == 1
    row = json.loads(cl.LEDGER.read_text())["matches"]["2026-09-10_Genoa_Como"]
    assert row["grades"]["ml"]["correct"] == 1 and row.get("ou_grades") is None


def _seed_ou_ledger(path, n, ml_good_until=None, seed=0):
    """n settled rows; the ML leg is informative up to ml_good_until (default
    all rows), Poisson is noise. Returns the ledger dict written."""
    import random
    from datetime import date, timedelta
    rng = random.Random(seed)  # noqa: S311 — test fixture, not crypto
    matches = {}
    for i in range(n):
        d = (date(2026, 1, 1) + timedelta(days=i)).isoformat()
        over = rng.random() < 0.5
        good = ml_good_until is None or i < ml_good_until
        ml = (0.8 if over else 0.2) if good else (0.2 if over else 0.8)
        po = 0.5 + rng.uniform(-0.05, 0.05)
        matches[f"{d}_A{i}_B{i}"] = {
            "date": d, "home": f"A{i}", "away": f"B{i}", "settled_at": "x",
            "outcome": "H", "components": {}, "grades": {},
            "ou": {"2.5": {"ml": ml, "poisson": round(po, 3), "served": 0.5, "w": 0.65}},
            "total_goals": 3 if over else 2,
        }
    led = {"matches": matches, "alarm_state": {}}
    path.write_text(json.dumps(led))
    return led


def test_refit_ou_blend_below_floor_is_report_only(monkeypatch, tmp_path):
    _patch_ou(monkeypatch, tmp_path)
    _seed_ou_ledger(cl.LEDGER, cl.OU_REFIT_N - 1)
    rep = cl.refit_ou_blend()
    assert rep["status"] == "below-floor" and rep["lines"]["2.5"]["n"] == cl.OU_REFIT_N - 1
    assert not cl.OU_WEIGHTS_OVERRIDE.exists()


def test_refit_ou_blend_deploys_toward_the_informative_leg(monkeypatch, tmp_path):
    _patch_ou(monkeypatch, tmp_path)
    _seed_ou_ledger(cl.LEDGER, 100)                     # ML informative throughout
    rep = cl.refit_ou_blend(current={"2.5": 0.3})       # a deployed weight that leans on noise
    r = rep["lines"]["2.5"]
    assert rep["status"] == "deployed" and r["fitted_raw"] > 0.3
    assert 0.3 < r["fitted"] <= 0.3 + 0.5 * (1.0 - 0.3) + 1e-9      # shrunk halfway
    assert r["holdout_ll_new"] < r["holdout_ll_current"]
    assert r["holdout_z"] >= cl.REFIT_Z
    w = json.loads(cl.OU_WEIGHTS_OVERRIDE.read_text())["weights"]
    assert w["2.5"] == r["fitted"] and "1.5" not in w   # 1.5 had no rows → untouched


def test_the_served_weight_is_the_trained_model_until_a_refit_earns_otherwise(monkeypatch, tmp_path):
    """Default 1.0 in both modules; with the model leg informative the fit asks
    for nothing else, so nothing is deployed."""
    from scripts.models import over_under_model as oum

    assert cl.OU_DEFAULT_ML_WEIGHT == oum.DEFAULT_ML_BLEND_WEIGHT == 1.0
    _patch_ou(monkeypatch, tmp_path)
    _seed_ou_ledger(cl.LEDGER, 100)
    rep = cl.refit_ou_blend()
    r = rep["lines"]["2.5"]
    assert r["current"] == 1.0 and r["fitted"] == 1.0
    assert rep["status"] == "gated-fail" and not cl.OU_WEIGHTS_OVERRIDE.exists()


def test_refit_ou_blend_refuses_when_the_holdout_disagrees(monkeypatch, tmp_path):
    _patch_ou(monkeypatch, tmp_path)
    # ML informative on the older 80 rows, anti-informative on the newest 20
    # (the holdout): the train fit WANTS to move toward ML, the gate must refuse.
    _seed_ou_ledger(cl.LEDGER, 100, ml_good_until=80)
    rep = cl.refit_ou_blend(current={"2.5": 0.3})
    r = rep["lines"]["2.5"]
    assert r["fitted"] != r["current"]                  # true positive: it would have moved
    assert rep["status"] == "gated-fail" and r["status"] == "gated-fail"
    assert r["holdout_ll_new"] >= r["holdout_ll_current"]
    assert not cl.OU_WEIGHTS_OVERRIDE.exists()


def test_a_better_mean_on_the_holdout_is_not_enough_to_deploy(monkeypatch, tmp_path):
    """Ledgers with no signal in either leg: whichever weight the older rows
    prefer is a hair better or worse on the newest twenty by chance. Measured
    on 400 of them: "lower mean log-loss" deployed a new weight on 48.5%, a
    paired z of REFIT_Z on 0.8%."""
    import random
    from datetime import date, timedelta

    _patch_ou(monkeypatch, tmp_path)
    ledgers, better_mean, deployed = 150, 0, 0
    for seed in range(ledgers):
        rng = random.Random(seed)  # noqa: S311 - test fixture
        matches = {}
        for i in range(100):
            d = (date(2026, 1, 1) + timedelta(days=i)).isoformat()
            over = rng.random() < 0.5
            matches[f"{d}_A{i}_B{i}"] = {
                "date": d, "home": f"A{i}", "away": f"B{i}", "settled_at": "x",
                "outcome": "H", "components": {}, "grades": {},
                "ou": {"2.5": {"ml": round(0.5 + rng.uniform(-0.08, 0.08), 3),
                               "poisson": round(0.5 + rng.uniform(-0.08, 0.08), 3),
                               "served": 0.5, "w": 0.5}},
                "total_goals": 3 if over else 2,
            }
        cl.LEDGER.write_text(json.dumps({"matches": matches, "alarm_state": {}}))
        cl.OU_WEIGHTS_OVERRIDE.unlink(missing_ok=True)
        r = cl.refit_ou_blend(current={"2.5": 0.5})["lines"]["2.5"]
        better_mean += r["fitted"] != r["current"] and r["holdout_ll_new"] < r["holdout_ll_current"]
        deployed += r["status"] == "deployed"
        assert (r["status"] == "deployed") == (r["fitted"] != r["current"] and r["holdout_z"] >= cl.REFIT_Z)
    assert better_mean > 0.35 * ledgers      # what the old rule would have deployed
    assert deployed <= 0.03 * ledgers


def test_run_reports_ou_blend_status(monkeypatch, tmp_path):
    _patch_ou(monkeypatch, tmp_path)
    monkeypatch.setattr(cl, "_kickoff_by_pair", lambda: {})
    cl.PREDICTIONS.write_text(json.dumps({"predictions": []}))
    assert "ou_blend=below-floor" in cl.run(now_ts=1.0)
