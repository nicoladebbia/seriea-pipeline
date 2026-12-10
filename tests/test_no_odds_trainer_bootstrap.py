"""The 1X2 trainer: tree count chosen on the newest training rows, and a feature
list it can select by itself when no deployed model exists."""

import json

import numpy as np
import pandas as pd

import scripts.models.retrain_no_odds_catboost as rn

PARAMS = {"iterations": 300, "depth": 3, "learning_rate": 0.1, "loss_function": "MultiClass",
          "random_seed": 1, "verbose": False, "thread_count": 1}


def _rows(n: int, signal: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    score = signal * X["f0"] + rng.normal(size=n)
    y = pd.Series(np.digitize(score, [-0.5, 0.5]))        # 0 / 1 / 2
    return X, y


def test_tree_count_is_chosen_on_the_newest_rows_then_all_rows_are_fitted():
    """Pure noise: the tail says stop almost immediately, so the floor is what ships —
    not the 300 trees the old loop would have fitted regardless."""
    X, y = _rows(1200, signal=0.0)
    model, trees = rn.fit_with_tail_stopping(X, y, np.ones(len(y)), PARAMS)
    assert trees == model.tree_count_
    assert rn.MIN_TREES <= trees < 150
    # a real signal earns more trees than noise does
    Xs, ys = _rows(1200, signal=2.5, seed=1)
    _, trees_signal = rn.fit_with_tail_stopping(Xs, ys, None, PARAMS)
    assert trees_signal > trees


def test_a_fold_too_small_to_spare_a_tail_fits_the_full_count():
    X, y = _rows(180, signal=1.0)
    model, trees = rn.fit_with_tail_stopping(X, y, None, {**PARAMS, "iterations": 60})
    assert trees == model.tree_count_ == 60


def test_feature_list_comes_from_the_deployed_metadata_when_there_is_one(tmp_path, monkeypatch):
    monkeypatch.setattr(rn, "MODELS_DIR", tmp_path)
    (tmp_path / "universal").mkdir()
    (tmp_path / "universal" / "catboost_no_odds_metadata.json").write_text(
        json.dumps({"feature_names": ["elo_diff", "home_form_points_5"]}))
    monkeypatch.setattr(rn, "bootstrap_feature_set", lambda: (_ for _ in ()).throw(AssertionError("not needed")))
    assert rn.load_current_feature_set() == (["elo_diff", "home_form_points_5"], "deployed")


def test_no_deployed_model_means_the_list_is_selected_not_an_error(tmp_path, monkeypatch):
    """An empty models folder used to raise FileNotFoundError, and the only other
    route to a first model took every numeric column, post-match stats included."""
    monkeypatch.setattr(rn, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(rn, "bootstrap_feature_set", lambda: ["elo_diff"])
    assert rn.load_current_feature_set() == (["elo_diff"], "bootstrap")
    # and --reselect-features ignores a list that IS deployed
    (tmp_path / "universal").mkdir()
    (tmp_path / "universal" / "catboost_no_odds_metadata.json").write_text(json.dumps({"feature_names": ["x"]}))
    assert rn.load_current_feature_set(reselect=True) == (["elo_diff"], "bootstrap")


def test_a_deployed_input_a_served_fixture_cannot_carry_is_not_fitted_again(tmp_path, monkeypatch):
    """The weekly retrain reuses the deployed list, and only a selection from
    the frame asked what a fixture is served: the xG and O/U trainers dropped a
    column the served replay had named, this one went on fitting it."""
    import features.build as fb
    from ml import feature_selection as fs

    monkeypatch.setattr(rn, "MODELS_DIR", tmp_path)
    (tmp_path / "universal").mkdir()
    deployed = tmp_path / "universal" / "catboost_no_odds_metadata.json"
    deployed.write_text(json.dumps({"feature_names": ["elo_diff", "home_ppg_pace"]}))
    monkeypatch.setattr(rn, "bootstrap_feature_set", lambda: ["elo_diff", "home_form_points_5"])
    assert rn.load_current_feature_set() == (["elo_diff", "home_ppg_pace"], "deployed")  # no replay on file

    frame = tmp_path / "features_serie_a.parquet"
    frame.write_bytes(b"the frame the replay was taken on")
    monkeypatch.setattr(fs, "SERVED_REPLAY_FRAME", frame)
    fs.SERVED_REPLAY_PATH.parent.mkdir(parents=True, exist_ok=True)
    fs.SERVED_REPLAY_PATH.write_text(json.dumps({
        "built_by": fb.feature_code_signature(), "frame": fs.frame_identity(frame), "differs": {"home_ppg_pace": 5}}))
    assert rn.load_current_feature_set() == (["elo_diff", "home_form_points_5"], "bootstrap")

    # a price or a referee column in a list of before the rule: the same
    fs.SERVED_REPLAY_PATH.unlink()
    deployed.write_text(json.dumps({"feature_names": ["elo_diff", "ref_avg_yellows"]}))
    assert rn.load_current_feature_set()[1] == "bootstrap"
