"""The xG regressors are released through a gate, and served through what was measured.

Until 2026-12-05 the regressors' trainer was one of seven modes of
``train_unified.py`` and released whatever it had fitted when the process
exited 0; the engine then took two typed constants off its output (0.09 home,
0.04 away) and inflated the draw with a typed table. ``scripts.models.train_xg``
scores the candidate walk-forward, holds it unless it beats the training
seasons' average and is not measurably worse than the regressors on file, and
measures the goal shift on its own out-of-fold predictions; the engine applies
that shift only while it ships.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.models.train_xg as txg
from ml.calibration import (
    GOAL_SHIFT_MIN_FIT,
    apply_goal_shift,
    goal_shift_walk_forward,
    poisson_deviance,
    served_goal_shift,
)
from ml.evaluation import MIN_GATE_TEST_MATCHES
from ml.poisson import poisson_win_prob

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEASONS = [f"{y}-{y + 1}" for y in range(2018, 2026)]
PER_SEASON = 260


def _frame(seed: int = 7, informative: bool = True) -> pd.DataFrame:
    """Eight seasons of matches whose goals follow two strength columns (or nothing)."""
    rng = np.random.default_rng(seed)
    n = len(SEASONS) * PER_SEASON
    strength_home, strength_away = rng.normal(size=n), rng.normal(size=n)
    signal = 1.0 if informative else 0.0
    home_mean = np.exp(0.35 + signal * (0.45 * strength_home - 0.30 * strength_away))
    away_mean = np.exp(0.15 + signal * (0.45 * strength_away - 0.30 * strength_home))
    season = np.repeat(SEASONS, PER_SEASON)
    return pd.DataFrame({
        "match_id": [f"m{i}" for i in range(n)],
        "season": season,
        "match_date": pd.date_range("2018-08-01", periods=n, freq="8h"),
        "strength_home": strength_home,
        "strength_away": strength_away,
        "noise": rng.normal(size=n),
        "home_score": rng.poisson(home_mean).astype(float),
        "away_score": rng.poisson(away_mean).astype(float),
    })


def _data(df: pd.DataFrame) -> dict:
    features = ["strength_home", "strength_away", "noise"]
    return {"df": df, "X": df[features], "features": features,
            "splits": txg.time_series_split(df, n_splits=4, min_train=3)}


FAST = txg.XGConfig(iterations=120, learning_rate=0.1, depth=3, early_stopping=30, n_cv_splits=4, min_train_seasons=3)


@pytest.fixture(scope="module")
def good() -> dict:
    """One real walk-forward and final fit on the informative frame."""
    data = _data(_frame())
    return {"data": data, "oof": txg.walk_forward(data, FAST), "final": txg.fit_final(data, FAST)}


@pytest.fixture(scope="module")
def blind() -> dict:
    data = _data(_frame(informative=False))
    return {"data": data, "oof": txg.walk_forward(data, FAST), "final": txg.fit_final(data, FAST)}


# ---------------------------------------------------------------------------
# The walk-forward and the gate
# ---------------------------------------------------------------------------

def test_every_fold_is_predicted_by_a_fit_on_the_seasons_before_it(good):
    oof = good["oof"]
    assert list(oof["season"].unique()) == SEASONS[-4:]
    assert (oof.groupby("season")["n_test"].first() == PER_SEASON).all()
    # the average it must beat is the TRAINING seasons', so it moves from fold to fold
    assert oof.groupby("season")["naive_home"].first().nunique() == 4
    assert oof["match_id"].is_unique


def test_regressors_that_read_the_match_pass_the_gate(good):
    rejections, info = txg.evaluate_gate(good["oof"], None, good["final"])
    assert rejections == [] and info["passed"] is True
    assert info["baseline"]["skill"] >= txg.GATE_MIN_SKILL and info["baseline"]["vs_naive_z"] >= txg.GATE_MIN_Z
    assert info["vs_incumbent"]["compared"] is False


def test_regressors_no_better_than_the_seasons_average_are_held(blind):
    rejections, info = txg.evaluate_gate(blind["oof"], None, blind["final"])
    assert info["passed"] is False
    assert any("skill over the training seasons' average" in r for r in rejections)


def test_a_fold_of_a_season_just_started_does_not_decide_a_release(good):
    """Only folds of MIN_GATE_TEST_MATCHES vote; with none, nothing is released."""
    oof = good["oof"].copy()
    oof["n_test"] = MIN_GATE_TEST_MATCHES - 1
    rejections, info = txg.evaluate_gate(oof, None, good["final"])
    assert info["baseline"] is None
    assert any(f"no walk-forward fold has {MIN_GATE_TEST_MATCHES} matches" in r for r in rejections)


def test_a_candidate_worse_than_the_regressors_on_file_on_the_same_matches_is_held(good, blind):
    """The incumbent's out-of-fold predictions are on file; the comparison is paired."""
    incumbent = good["oof"][["match_id", "pred_home", "pred_away"]]
    candidate = good["oof"].copy()
    candidate["pred_home"] = blind["oof"]["pred_home"].to_numpy()  # same matches, predictions that read nothing
    candidate["pred_away"] = blind["oof"]["pred_away"].to_numpy()
    rejections, info = txg.evaluate_gate(candidate, incumbent, good["final"])
    assert info["vs_incumbent"]["compared"] is True and info["vs_incumbent"]["candidate_vs_incumbent_z"] >= txg.INCUMBENT_WORSE_Z
    assert any("worse than the regressors on file" in r for r in rejections)


def test_a_candidate_level_with_the_regressors_on_file_ships(good):
    incumbent = good["oof"][["match_id", "pred_home", "pred_away"]]
    rejections, info = txg.evaluate_gate(good["oof"], incumbent, good["final"])
    assert rejections == []
    assert info["vs_incumbent"]["compared"] is True and info["vs_incumbent"]["n"] == len(good["oof"])


def test_too_few_shared_matches_is_no_comparison_not_a_pass_by_default(good):
    incumbent = good["oof"][["match_id", "pred_home", "pred_away"]].head(MIN_GATE_TEST_MATCHES - 1)
    _, info = txg.evaluate_gate(good["oof"], incumbent, good["final"])
    assert info["vs_incumbent"]["compared"] is False and info["vs_incumbent"]["n"] == MIN_GATE_TEST_MATCHES - 1


@pytest.mark.parametrize("field,value,words", [
    ("trees_home", txg.MIN_FINAL_TREES - 1, "the final home fit stopped at"),
    ("spread_away", 0.01, "the final away fit says nearly the same for every match"),
])
def test_a_final_fit_that_is_not_a_model_is_held(good, field, value, words):
    """The draw detector of 2026-08-25 shipped with one tree and one answer."""
    final = dict(good["final"], **{field: value})
    rejections, _ = txg.evaluate_gate(good["oof"], None, final)
    assert any(words in r for r in rejections)


# ---------------------------------------------------------------------------
# Release: all of it or none of it
# ---------------------------------------------------------------------------

def _train(monkeypatch, tmp_path, frame, **kwargs):
    monkeypatch.setattr(txg, "prepare", lambda cfg: _data(frame))
    return txg.train_xg(model_dir=tmp_path, cfg=FAST, **kwargs)


def test_a_passing_candidate_is_released_with_its_metadata_and_its_out_of_fold_predictions(monkeypatch, tmp_path):
    report = _train(monkeypatch, tmp_path, _frame())
    assert report["promoted"] is True and report["held"] is False
    assert sorted(p.name for p in tmp_path.iterdir()) == ["xg_away.cbm", "xg_home.cbm", "xg_metadata.json", "xg_oof.parquet"]
    meta = json.loads((tmp_path / "xg_metadata.json").read_text())
    assert meta["gate"]["passed"] is True and meta["feature_names"] == ["strength_home", "strength_away", "noise"]
    assert meta["calibration"]["method"] == "goal_shift" and meta["trained_through"]
    assert len(pd.read_parquet(tmp_path / "xg_oof.parquet")) == 4 * PER_SEASON

    from catboost import CatBoostRegressor

    model = CatBoostRegressor()
    model.load_model(str(tmp_path / "xg_home.cbm"))
    assert list(model.feature_names_) == meta["feature_names"]

    # the next candidate is compared with these on the same matches
    again = _train(monkeypatch, tmp_path, _frame())
    assert again["gate"]["vs_incumbent"]["compared"] is True and again["promoted"] is True


def test_the_out_of_fold_file_is_read_only_beside_the_regressors_that_wrote_it(monkeypatch, tmp_path, caplog):
    """The file is stamped with its release. Regressors put back from a
    hand-named copy (a rollback that removes nothing) stand beside the newer
    ones' file: it is not theirs, and the next candidate is not compared with
    a model that is not on file."""
    _train(monkeypatch, tmp_path, _frame())
    meta = json.loads((tmp_path / "xg_metadata.json").read_text())
    kept = pd.read_parquet(tmp_path / "xg_oof.parquet")
    assert set(kept["trained_at"]) == {meta["trained_at"]}
    own = txg.load_incumbent_oof(tmp_path)
    assert own is not None and list(own.columns) == ["match_id", "pred_home", "pred_away"] and len(own) == len(kept)

    (tmp_path / "xg_metadata.json").write_text(json.dumps(dict(meta, trained_at="2026-11-01T09:00:00+00:00")))
    with caplog.at_level("WARNING"):
        assert txg.load_incumbent_oof(tmp_path) is None
    assert "not of the regressors in use" in caplog.text and meta["trained_at"] in caplog.text
    held_against = _train(monkeypatch, tmp_path, _frame(), dry_run=True)
    assert held_against["gate"]["vs_incumbent"]["compared"] is False

    # a file with no stamp (written before 2026-12-06) is nobody's
    (tmp_path / "xg_metadata.json").write_text(json.dumps(meta))
    kept.drop(columns="trained_at").to_parquet(tmp_path / "xg_oof.parquet")
    assert txg.load_incumbent_oof(tmp_path) is None
    # ... and neither is one beside a metadata that does not say when it was trained
    kept.to_parquet(tmp_path / "xg_oof.parquet")
    assert txg.load_incumbent_oof(tmp_path) is not None
    (tmp_path / "xg_metadata.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "trained_at"}))
    assert txg.load_incumbent_oof(tmp_path) is None


def test_a_held_candidate_changes_nothing_on_disk(monkeypatch, tmp_path):
    for name in ("xg_home.cbm", "xg_away.cbm"):
        (tmp_path / name).write_bytes(b"the regressors in use")
    report = _train(monkeypatch, tmp_path, _frame(informative=False))
    assert report["promoted"] is False and report["held"] is True and "skill" in report["reason"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["xg_away.cbm", "xg_home.cbm"]
    assert (tmp_path / "xg_home.cbm").read_bytes() == b"the regressors in use"


def test_a_dry_run_gates_and_writes_nothing(monkeypatch, tmp_path):
    report = _train(monkeypatch, tmp_path, _frame(), dry_run=True)
    assert report["promoted"] is False and report["held"] is False and report["gate"]["passed"] is True
    assert list(tmp_path.iterdir()) == []


def test_a_release_that_fails_half_way_leaves_the_old_pair(monkeypatch, tmp_path, good):
    """Both models are staged beside their place and renamed last."""
    for name in ("xg_home.cbm", "xg_away.cbm"):
        (tmp_path / name).write_bytes(b"old")

    def refuse(path, data, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(txg, "atomic_write_json", refuse)
    with pytest.raises(OSError):
        txg.release(good["final"], {"model": "xg_regressors", "trained_at": "2026-12-06T10:00:00+00:00"}, good["oof"], tmp_path)
    assert (tmp_path / "xg_home.cbm").read_bytes() == b"old" and (tmp_path / "xg_away.cbm").read_bytes() == b"old"
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_the_models_are_moved_into_place_before_what_describes_them(monkeypatch, tmp_path, good):
    """The out-of-fold file and the metadata went into place BEFORE the models:
    a crash in between left the old regressors beside the new ones' corrections
    and beside out-of-fold predictions the next gate would have scored its
    candidate against, of a model that was never released."""
    for name in ("xg_home.cbm", "xg_away.cbm", "xg_oof.parquet", "xg_metadata.json"):
        (tmp_path / name).write_bytes(b"old")
    moved = []
    real_replace = txg.os.replace

    released = ("xg_home.cbm", "xg_away.cbm", "xg_oof.parquet", "xg_metadata.json")

    def replace(src, dest):
        if Path(dest).name not in released:
            return real_replace(src, dest)   # a writer staging its own file beside its place
        # every file of the release is already written when the first one moves
        assert len([q for q in tmp_path.iterdir() if q.name not in released]) == 4 - len(moved)
        moved.append(Path(dest).name)
        if len(moved) == 3:
            raise OSError("killed between the models and their metadata")
        real_replace(src, dest)

    monkeypatch.setattr(txg.os, "replace", replace)
    with pytest.raises(OSError):
        txg.release(good["final"], {"model": "xg_regressors", "trained_at": "2026-12-06T10:00:00+00:00"}, good["oof"], tmp_path)
    assert moved[:2] == ["xg_home.cbm", "xg_away.cbm"] and moved[2] in ("xg_oof.parquet", "xg_metadata.json")
    # the pair is the new one, whole; what describes it is still the old set, whole
    assert (tmp_path / "xg_home.cbm").read_bytes() != b"old" and (tmp_path / "xg_away.cbm").read_bytes() != b"old"
    assert (tmp_path / "xg_oof.parquet").read_bytes() == b"old" and (tmp_path / "xg_metadata.json").read_bytes() == b"old"
    assert sorted(q.name for q in tmp_path.iterdir()) == ["xg_away.cbm", "xg_home.cbm", "xg_metadata.json", "xg_oof.parquet"]


def test_no_feature_frame_is_said_not_swallowed(monkeypatch, tmp_path):
    monkeypatch.setattr(txg, "DATA_DIR", tmp_path)
    with pytest.raises(txg.XGTrainingUnusable, match="no feature frame"):
        txg.load_frame()


# ---------------------------------------------------------------------------
# The goal shift: measured walk-forward, served only while it ships
# ---------------------------------------------------------------------------

def _folds(bias_home: float, bias_away: float, n_folds: int = 5, n: int = 380, seed: int = 3) -> list[dict]:
    rng = np.random.default_rng(seed)
    folds = []
    for _ in range(n_folds):
        mean_home, mean_away = rng.uniform(0.8, 2.2, n), rng.uniform(0.6, 1.8, n)
        folds.append({"pred_home": mean_home + bias_home, "pred_away": mean_away + bias_away,
                      "home_goals": rng.poisson(mean_home).astype(float), "away_goals": rng.poisson(mean_away).astype(float)})
    return folds


def test_a_large_lasting_bias_ships_and_is_fitted_on_every_fold():
    out = goal_shift_walk_forward(_folds(0.45, 0.35))
    assert out["ships"] is True and out["walk_forward"]["served_vs_raw_z"] <= -2.5
    assert out["shift"][0] == pytest.approx(0.45, abs=0.06) and out["shift"][1] == pytest.approx(0.35, abs=0.06)
    # scored on the folds that have earlier folds behind them: the first is never scored
    assert out["walk_forward"]["n"] == 4 * 380 and out["n_fit"] == 5 * 380


def test_no_bias_ships_nothing():
    out = goal_shift_walk_forward(_folds(0.0, 0.0))
    assert out["ships"] is False and "served as they are" in out["reason"]
    assert served_goal_shift({"calibration": out}) == (0.0, 0.0)


def test_a_shift_is_not_judged_on_a_season_just_started():
    out = goal_shift_walk_forward(_folds(0.45, 0.35, n_folds=2, n=GOAL_SHIFT_MIN_FIT - 20))
    assert out["ships"] is False and "walk_forward" not in out
    assert goal_shift_walk_forward([])["ships"] is False


def test_the_engine_reads_the_shift_only_while_it_ships():
    block = {"method": "goal_shift", "shift": [0.14, 0.06], "ships": True}
    assert served_goal_shift({"calibration": block}) == (0.14, 0.06)
    assert served_goal_shift({"calibration": dict(block, ships=False)}) == (0.0, 0.0)
    assert served_goal_shift({"calibration": dict(block, method="class_bias")}) == (0.0, 0.0)
    assert served_goal_shift({}) == (0.0, 0.0) and served_goal_shift(None) == (0.0, 0.0)


def test_the_shift_is_the_engines_arithmetic():
    assert apply_goal_shift(5.0, 0.0) == 4.0 and apply_goal_shift(0.1, 0.0) == 0.3
    assert apply_goal_shift(0.35, 0.2) == 0.3, "never under the floor"
    assert apply_goal_shift(1.5, 0.14) == pytest.approx(1.36)
    assert poisson_deviance([0, 2], [1.0, 2.0]) == pytest.approx([2.0, 0.0])


# ---------------------------------------------------------------------------
# What the engine serves
# ---------------------------------------------------------------------------

class _Says:
    def __init__(self, value: float):
        self.value = value

    def predict(self, X):
        return np.array([self.value])


def _predictor(monkeypatch, home: float, away: float, shift=(0.0, 0.0)):
    from scripts.prediction.ensemble_prediction_engine import XGPredictor

    predictor = XGPredictor()
    predictor.home_model, predictor.away_model = _Says(home), _Says(away)
    predictor.loaded, predictor._goal_shift = True, shift
    monkeypatch.setattr(predictor, "_prepare_features", lambda features: features)
    return predictor


def test_the_engine_serves_the_regressors_as_they_are_and_the_plain_poisson(monkeypatch):
    out = _predictor(monkeypatch, 1.62, 1.08).predict(pd.DataFrame({"x": [0.0]}))
    assert out["home_xg"] == pytest.approx(1.62) and out["away_xg"] == pytest.approx(1.08)
    plain = poisson_win_prob(1.62, 1.08)
    assert (out["prob_H"], out["prob_D"], out["prob_A"]) == pytest.approx((plain["H"], plain["D"], plain["A"]))


def test_the_engine_applies_a_shift_that_ships(monkeypatch):
    out = _predictor(monkeypatch, 1.62, 1.08, shift=(0.14, 0.06)).predict(pd.DataFrame({"x": [0.0]}))
    assert out["home_xg"] == pytest.approx(1.48) and out["away_xg"] == pytest.approx(1.02)


def test_the_engine_loads_the_shift_from_the_trainers_file(monkeypatch, tmp_path):
    import scripts.prediction.ensemble_prediction_engine as engine

    report = _train(monkeypatch, tmp_path / "universal", _frame())
    assert report["promoted"]
    monkeypatch.setattr(engine, "MODELS_DIR", tmp_path)
    meta_path = tmp_path / "universal" / "xg_metadata.json"

    predictor = engine.XGPredictor()
    assert predictor.load_models() is True
    assert predictor.feature_names == ["strength_home", "strength_away", "noise"]
    assert predictor._goal_shift == served_goal_shift(json.loads(meta_path.read_text()))

    meta = json.loads(meta_path.read_text())
    meta["calibration"] = {"method": "goal_shift", "shift": [0.2, 0.1], "ships": True}
    meta_path.write_text(json.dumps(meta))
    shipped = engine.XGPredictor()
    assert shipped.load_models() is True and shipped._goal_shift == (0.2, 0.1)

    meta_path.unlink()  # regressors released before the file existed: served as they are
    bare = engine.XGPredictor()
    assert bare.load_models() is True and bare._goal_shift == (0.0, 0.0)


def test_no_typed_correction_stands_behind_the_regressors():
    source = (PROJECT_ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()
    for typed in ("home_xg - 0.09", "away_xg - 0.04", "draw_inflate", "xg_home_extended", "def _poisson_win_prob"):
        assert typed not in source, typed
