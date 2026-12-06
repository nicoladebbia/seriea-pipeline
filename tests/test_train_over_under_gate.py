"""O/U trainer promotion gate: a candidate that loses to the incumbent on the
shared holdout must NOT overwrite ou_*_catboost_latest.cbm.

Before this gate the trainer logged three quality checks and saved regardless
(both live O/U models shipped 2026-09-01 failing their calibration gate)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import scripts.models.train_over_under as tou

# ---------------------------------------------------------------------------
# decide_promotion — pure decision logic
# ---------------------------------------------------------------------------

def _m(ll, cal=0.02, brier=0.2):
    return {"log_loss": ll, "brier": brier, "calibration_gap": cal, "n": 500}


def test_no_incumbent_promotes_when_candidate_beats_naive():
    ok, reason = tou.decide_promotion(_m(0.60), None, naive_ll=0.69)
    assert ok and "no scorable incumbent" in reason


def test_no_incumbent_still_refuses_a_candidate_that_loses_to_naive():
    ok, reason = tou.decide_promotion(_m(0.70), None, naive_ll=0.69)
    assert not ok and "naive" in reason


def test_better_candidate_promotes():
    ok, reason = tou.decide_promotion(_m(0.60), _m(0.62), naive_ll=0.69)
    assert ok and "better" in reason


def test_worse_candidate_beyond_tolerance_is_refused():
    ok, reason = tou.decide_promotion(_m(0.63), _m(0.62), naive_ll=0.69)
    assert not ok and "worse than incumbent" in reason


def test_within_tolerance_promotes():
    ok, reason = tou.decide_promotion(_m(0.622), _m(0.620), naive_ll=0.69)
    assert ok and "within tolerance" in reason


def test_calibration_regression_beyond_tolerance_is_refused():
    # log-loss fine, calibration gap +0.03 worse than the incumbent
    ok, reason = tou.decide_promotion(_m(0.60, cal=0.06), _m(0.61, cal=0.03),
                                      naive_ll=0.69)
    assert not ok and "calibration" in reason


def test_gate_is_relative_not_a_fixed_bar():
    # Both fail the old fixed 0.03 calibration bar; the candidate is still
    # promotable because it is no worse than what production already runs.
    # (5b1e111: a fixed bar the incumbent itself fails froze prod 130 days.)
    ok, _ = tou.decide_promotion(_m(0.60, cal=0.055), _m(0.61, cal=0.055),
                                 naive_ll=0.69)
    assert ok


# ---------------------------------------------------------------------------
# file effects — tiny real CatBoost models on synthetic data
# ---------------------------------------------------------------------------

@pytest.fixture
def toy():
    from catboost import CatBoostClassifier
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 3)), columns=["f1", "f2", "f3"])
    y = pd.Series((X["f1"] + 0.3 * rng.normal(size=120) > 0).astype(int))

    def fit(seed=0):
        m = CatBoostClassifier(iterations=8, depth=2, verbose=0, random_seed=seed)
        m.fit(X, y)
        return m
    return X, y, fit


def _write_latest(out_dir, line_str, model, feats):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_dir / f"ou_{line_str}_catboost_latest.cbm"))
    (out_dir / f"ou_{line_str}_catboost_metadata.json").write_text(
        json.dumps({"line": 2.5, "feature_names": feats}))


def test_refused_candidate_leaves_latest_untouched(tmp_path, toy):
    X, y, fit = toy
    incumbent = fit(seed=1)
    _write_latest(tmp_path, "2_5", incumbent, list(X.columns))
    before = (tmp_path / "ou_2_5_catboost_latest.cbm").read_bytes()

    paths = tou.persist_model(tmp_path, "2_5", fit(seed=2), {"line": 2.5},
                              promoted=False)

    assert (tmp_path / "ou_2_5_catboost_latest.cbm").read_bytes() == before
    assert (tmp_path / "candidate" / "ou_2_5_catboost_candidate.cbm").exists()
    assert paths["model"].endswith("candidate.cbm")
    # the live loader globs ou_*_catboost_metadata.json in the top dir only:
    # nothing new must appear there
    assert sorted(p.name for p in tmp_path.glob("ou_*_catboost_metadata.json")) == \
        ["ou_2_5_catboost_metadata.json"]


def test_promoted_candidate_replaces_latest_and_archives_incumbent(tmp_path, toy):
    X, y, fit = toy
    incumbent = fit(seed=1)
    _write_latest(tmp_path, "2_5", incumbent, list(X.columns))
    before = (tmp_path / "ou_2_5_catboost_latest.cbm").read_bytes()

    tou.persist_model(tmp_path, "2_5", fit(seed=2), {"line": 2.5, "tag": "new"},
                      promoted=True)

    after = (tmp_path / "ou_2_5_catboost_latest.cbm").read_bytes()
    assert after != before
    assert (tmp_path / "prev" / "ou_2_5_catboost_prev.cbm").read_bytes() == before
    meta = json.loads((tmp_path / "ou_2_5_catboost_metadata.json").read_text())
    assert meta["tag"] == "new"


def _oof(n=6):
    return pd.DataFrame({"match_id": [f"2025-01-{i + 1:02d}_A_B" for i in range(n)], "season": ["2024-2025"] * n,
                         "p_over": [0.4 + 0.02 * i for i in range(n)], "over": [i % 2 for i in range(n)]})


def test_the_out_of_fold_probabilities_travel_with_the_model_they_measure(tmp_path, toy):
    """Released: beside _latest, stamped with that training. The reader hands
    back the four columns and nothing of another training."""
    X, y, fit = toy
    meta = {"line": 2.5, "feature_names": list(X.columns), "trained_at": "T1"}
    tou.persist_model(tmp_path, "2_5", fit(seed=1), meta, promoted=True, oof=_oof())

    back = tou.read_oof(2.5, tmp_path)
    assert list(back.columns) == ["match_id", "season", "p_over", "over"]
    pd.testing.assert_frame_equal(back, _oof())
    assert tou.read_oof(1.5, tmp_path) is None                       # no such model

    # a candidate the gate refuses: its probabilities go to candidate/, the incumbent's stay
    tou.persist_model(tmp_path, "2_5", fit(seed=2), {**meta, "trained_at": "T2"}, promoted=False, oof=_oof(4))
    assert len(tou.read_oof(2.5, tmp_path)) == 6
    assert len(pd.read_parquet(tmp_path / "candidate" / "ou_2_5_oof.parquet")) == 4
    assert set(pd.read_parquet(tmp_path / "candidate" / "ou_2_5_oof.parquet")["trained_at"]) == {"T2"}

    # ... and one that is released replaces both
    tou.persist_model(tmp_path, "2_5", fit(seed=3), {**meta, "trained_at": "T3"}, promoted=True, oof=_oof(5))
    assert len(tou.read_oof(2.5, tmp_path)) == 5


def test_out_of_fold_probabilities_of_another_training_are_not_read(tmp_path, toy):
    """A model put back by hand, a metadata file rewritten, a release with no
    walk-forward rows: the file on disk is not about the model in use."""
    X, y, fit = toy
    meta = {"line": 2.5, "feature_names": list(X.columns), "trained_at": "T1"}
    tou.persist_model(tmp_path, "2_5", fit(seed=1), meta, promoted=True, oof=_oof())
    assert tou.read_oof(2.5, tmp_path) is not None

    meta_path = tmp_path / "ou_2_5_catboost_metadata.json"
    meta_path.write_text(json.dumps({**meta, "trained_at": "T0"}))
    assert tou.read_oof(2.5, tmp_path) is None
    meta_path.write_text(json.dumps({k: v for k, v in meta.items() if k != "trained_at"}))
    assert tou.read_oof(2.5, tmp_path) is None                       # a model nobody can date
    meta_path.write_text(json.dumps(meta))
    assert tou.read_oof(2.5, tmp_path) is not None

    # released with no walk-forward rows: the file of the model before is removed, not left to be refused
    tou.persist_model(tmp_path, "2_5", fit(seed=2), {**meta, "trained_at": "T2"}, promoted=True, oof=None)
    assert not tou.oof_path(tmp_path, "2_5").exists() and tou.read_oof(2.5, tmp_path) is None


def test_the_out_of_fold_rows_are_the_training_rows_in_order():
    """A match no fold tested has no row; every other row keeps its own match,
    season, probability and outcome, whatever index the four series carry."""
    ids = pd.Series(["m0", "m1", "m2", "m3"], index=[10, 11, 12, 13])     # the loader's index, not 0..n-1
    seasons = pd.Series(["s1", "s1", "s2", "s2"])
    oof = pd.Series([np.nan, np.nan, 0.61, 0.37])                         # the first season is only trained on
    y = pd.Series([1, 0, 1, 0])
    frame = tou.oof_by_match(ids, seasons, oof, y)
    assert frame.to_dict("records") == [
        {"match_id": "m2", "season": "s2", "p_over": 0.61, "over": 1},
        {"match_id": "m3", "season": "s2", "p_over": 0.37, "over": 0},
    ]


def test_score_incumbent_returns_metrics_on_the_given_holdout(tmp_path, toy):
    X, y, fit = toy
    _write_latest(tmp_path, "2_5", fit(seed=1), list(X.columns))
    m = tou.score_incumbent(tmp_path, "2_5", X.iloc[80:], y.iloc[80:])
    assert m is not None
    assert set(m) >= {"log_loss", "brier", "calibration_gap", "n"}
    assert m["n"] == 40 and 0 < m["log_loss"] < 2


def test_score_incumbent_is_none_when_missing_or_unscorable(tmp_path, toy):
    X, y, fit = toy
    assert tou.score_incumbent(tmp_path, "2_5", X, y) is None          # no files
    _write_latest(tmp_path, "2_5", fit(seed=1), ["f1", "f2", "f3", "ghost"])
    assert tou.score_incumbent(tmp_path, "2_5", X, y) is None          # needs a feature we lack


def test_a_dry_run_never_promotes_but_says_what_it_would_have_done():
    """--dry-run previews the gate: _latest untouched, verdict kept in the reason."""
    promoted, reason = tou.dry_run_decision(True, "better than incumbent by 0.0081")
    assert promoted is False
    assert reason.startswith("DRY RUN — would PROMOTE:")
    promoted, reason = tou.dry_run_decision(False, "worse than incumbent")
    assert promoted is False
    assert "would HOLD" in reason


# ---------------------------------------------------------------------------
# The walk-forward: a fold is predicted from inputs its test season had no say in
# ---------------------------------------------------------------------------

SEASONS = [f"{year}-{year + 1}" for year in range(2017, 2026)]   # nine seasons: four test folds
PER_SEASON = 200                                                 # the splitter drops a smaller test fold


def _season_frame() -> tuple[pd.DataFrame, pd.Series]:
    """`early` tells the target apart in the seasons to 2021-22 only, `late`
    from 2022-23 on only; `twin` is a copy of `late` from 2022-23 on and noise
    before."""
    rng = np.random.default_rng(3)
    n = len(SEASONS) * PER_SEASON
    season = np.repeat(SEASONS, PER_SEASON)
    y = rng.integers(0, 2, size=n)
    old = season <= "2021-2022"
    signal = y + 0.3 * rng.normal(size=n)
    late = np.where(old, rng.normal(size=n), signal)
    X = pd.DataFrame({
        "_season": season,
        "early": np.where(old, signal, rng.normal(size=n)),
        "late": late,
        "twin": np.where(old, rng.normal(size=n), late),
        "noise": rng.normal(size=n),
    })
    return X, pd.Series(y)


FEATURES = ["early", "late", "twin", "noise"]


def _folds():
    return [(SEASONS[:5 + k], [SEASONS[5 + k]]) for k in range(4)]


def test_an_importance_fit_reads_its_folds_training_seasons_only(monkeypatch):
    import xgboost

    real = xgboost.XGBClassifier
    monkeypatch.setattr(xgboost, "XGBClassifier", lambda **kw: real(**{**kw, "n_estimators": 40}))
    X, y = _season_frame()
    fits = tou.fold_importances(X, y, FEATURES)
    assert [seasons for seasons, _ in fits] == [train for train, _ in _folds()]
    first, last = fits[0][1], fits[-1][1]
    # trained to 2021-22: `late` is noise there; trained to 2024-25 it is most of the signal
    assert first["early"] > 0.6 and first["late"] < 0.2
    assert last["late"] + last["twin"] > last["early"] * 0.5 and last["late"] > first["late"]


def test_a_fold_is_predicted_from_inputs_chosen_on_its_own_training_seasons():
    """One list was used for every fold, chosen on the average over all the
    importance fits; the last fit trains on the test seasons of the folds
    before it."""
    X, _ = _season_frame()
    old_only = {"early": 0.9, "late": 0.0, "twin": 0.0, "noise": 0.1}
    new_only = {"early": 0.0, "late": 0.6, "twin": 0.4, "noise": 0.0}
    fits = [(train, old_only if k == 0 else new_only) for k, (train, _) in enumerate(_folds())]

    one_list, _ = tou.select_from(fits, FEATURES, top_k=1)
    assert one_list == ["late"]                      # what 2022-23 used to be predicted from

    by_fold = tou.selection_by_fold(X, fits, FEATURES, top_k=1, corr_threshold=0.70)
    assert list(by_fold) == [(season,) for season in SEASONS[5:]]
    assert by_fold[("2022-2023",)] == ["early"]      # only the fit trained to 2021-22 has a say
    assert by_fold[("2023-2024",)] == ["early"]      # two fits: 0.45 against 0.30
    assert by_fold[("2025-2026",)] == ["late"]       # four fits: 0.225 against 0.45

    # pruning reads the fold's training rows: `twin` copies `late` from 2022-23
    # on, which the fold tested on 2022-23 cannot know (r 0.04 in its training
    # seasons, 0.26 in those of the fold tested on 2025-26, 0.30 on the frame)
    both = tou.selection_by_fold(X, fits, ["late", "twin"], top_k=2, corr_threshold=0.12)
    assert sorted(both[("2022-2023",)]) == ["late", "twin"]
    assert both[("2025-2026",)] == ["late"]

    # a fold with no fit on its own training seasons has no list, and says so
    with pytest.raises(ValueError, match="2022-2023"):
        tou.selection_by_fold(X, fits[1:], FEATURES, top_k=1)


def test_the_walk_forward_fits_each_fold_on_its_own_list(monkeypatch):
    import catboost

    fitted, scored = [], []

    class Pool:
        def __init__(self, data, label=None):
            self.data = data

    class Model:
        def __init__(self, **params):
            pass

        def fit(self, train_pool, eval_set=None):
            fitted.append(list(train_pool.data.columns))
            assert list(eval_set.data.columns) == fitted[-1]

        def predict_proba(self, frame):
            scored.append(list(frame.columns))
            return np.column_stack([np.full(len(frame), 0.5), np.full(len(frame), 0.5)])

    monkeypatch.setattr(catboost, "CatBoostClassifier", Model)
    monkeypatch.setattr(catboost, "Pool", Pool)
    X, y = _season_frame()
    by_fold = {("2022-2023",): ["early"], ("2023-2024",): ["early", "noise"],
               ("2024-2025",): ["late"], ("2025-2026",): ["late", "twin"]}

    cv = tou.walk_forward_cv_binary(X, y, ["noise"], n_splits=5, selected_by_fold=by_fold)
    assert fitted == scored == list(by_fold.values())      # the one list is not read
    assert [f["n_features"] for f in cv["fold_metrics"]] == [1, 2, 1, 2]
    assert cv["n_total"] == 4 * PER_SEASON and int(cv.pop("_oof").notna().sum()) == 4 * PER_SEASON

    fitted.clear()
    tou.walk_forward_cv_binary(X, y, ["noise"], n_splits=5)
    assert fitted == [["noise"]] * 4                       # asked for by leaving the lists out

    # a gap is not a request for the one list
    del by_fold[("2024-2025",)]
    with pytest.raises(KeyError):
        tou.walk_forward_cv_binary(X, y, ["noise"], n_splits=5, selected_by_fold=by_fold)


def test_the_trainer_does_not_search_its_parameters_on_the_folds_it_reports():
    """An Optuna search chose the parameters by the walk-forward's log-loss on
    the test folds; the trainer then reported that walk-forward to the market
    benchmark. Off on the scheduled path, one flag away."""
    import inspect

    assert not hasattr(tou, "optuna_tune_binary")
    assert "n_tune_trials" not in inspect.signature(tou.train_over_under).parameters
    assert "cb_params" not in inspect.signature(tou.walk_forward_cv_binary).parameters
    source = inspect.getsource(tou)
    assert "import optuna" not in source and "--n-tune-trials" not in source.split('"""', 2)[2]
    # ... and the walk-forward of a real run is the per-fold one
    assert "selected_by_fold=by_fold" in inspect.getsource(tou.train_over_under)
