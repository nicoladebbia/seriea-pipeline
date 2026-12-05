"""Train O/U binary classifiers for goal line markets.

Trains a CatBoost binary classifier on over_2_5 = (home_score + away_score >= 3).
Uses walk-forward CV, Optuna hyperparameter tuning, binary-specific feature
selection, and correlation pruning.

Usage:
    python -m scripts.models.train_over_under
    python -m scripts.models.train_over_under --lines 1.5 2.5 3.5
    python -m scripts.models.train_over_under --top-k 60
    python -m scripts.models.train_over_under --n-tune-trials 30
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from config.settings import MODELS_DIR, atomic_write_json
from ml.config import META_COLS, ValidationConfig
from ml.data import DataLoader, TimeSeriesSplitter
from ml.feature_selection import correlation_pruning, exclude_odds
from storage.paths import features_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

OUTPUT_DIR = MODELS_DIR / "universal" / "over_under"

# Goal lines to train classifiers for
DEFAULT_LINES = [2.5]


def _build_binary_target(
    df: pd.DataFrame, mask: pd.Series, line: float,
) -> pd.Series:
    """Build binary target: 1 if total goals >= line, else 0."""
    total_goals = (
        df.loc[mask, "home_score"].values + df.loc[mask, "away_score"].values
    )
    # Reset index to align with X from get_universal_dataset() which also resets
    return pd.Series((total_goals >= line).astype(int)).reset_index(drop=True)


def binary_importance_selection(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: List[str],
    top_k: int = 60,
) -> Tuple[List[str], Dict[str, float]]:
    """XGBClassifier-based feature importance for binary target.

    Can't reuse importance_based_selection() from ml/feature_selection.py because
    it uses y.map(LABEL_MAP) which maps H/D/A to ints. Binary target is already int.

    Uses walk-forward averaged importance to avoid lookahead bias:
    train on seasons[:i], compute importances, average across all folds.
    """
    from xgboost import XGBClassifier

    splitter = TimeSeriesSplitter(ValidationConfig())
    splits = splitter.generate_splits(X["_season"])
    importance_accum: Dict[str, List[float]] = {f: [] for f in feature_names}

    for train_seasons, _ in splits:
        train_mask = X["_season"].isin(train_seasons)
        X_tr = X[train_mask][feature_names]
        y_tr = y[train_mask]

        model = XGBClassifier(
            objective="binary:logistic",
            max_depth=5,
            learning_rate=0.03,
            n_estimators=1500,
            subsample=0.75,
            colsample_bytree=0.6,
            eval_metric="logloss",
            verbosity=0,
            random_state=42,
        )
        model.fit(X_tr, y_tr, verbose=False)
        for feat, score in zip(feature_names, model.feature_importances_):
            importance_accum[feat].append(score)

    avg = {f: float(np.mean(s)) for f, s in importance_accum.items()}
    selected = sorted(avg, key=lambda f: -avg[f])[:top_k]
    log.info("Binary importance: selected %d / %d features", len(selected), len(feature_names))
    return selected, avg


def walk_forward_cv_binary(
    X: pd.DataFrame,
    y: pd.Series,
    selected: List[str],
    n_splits: int = 5,
    cb_params: Dict = None,
) -> Dict:
    """Walk-forward CV for binary O/U classifier.

    Args:
        cb_params: Optional CatBoost hyperparameters. If None, uses defaults.

    Returns dict with overall metrics + per-fold breakdown.
    """
    from catboost import CatBoostClassifier, Pool

    splitter = TimeSeriesSplitter(ValidationConfig())
    splits = splitter.generate_splits(X["_season"])
    # Take last n_splits folds
    splits = splits[-n_splits:]

    # Default params — can be overridden by Optuna
    default_params = {
        "iterations": 2000,
        "learning_rate": 0.02,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "min_data_in_leaf": 20,
        "loss_function": "Logloss",
        "early_stopping_rounds": 150,
        "verbose": 0,
        "random_seed": 42,
    }
    if cb_params:
        default_params.update(cb_params)

    all_probs = []
    all_true = []
    all_naive = []
    fold_metrics = []
    # out-of-fold probability per row (NaN where a row was never a test row):
    # what market_benchmark scores against the prices of the day
    oof = pd.Series(np.nan, index=X.index, dtype="float64")

    for fold_idx, (train_seasons, test_seasons) in enumerate(splits):
        train_mask = X["_season"].isin(train_seasons)
        test_mask = X["_season"].isin(test_seasons)

        X_train = X[train_mask][selected]
        y_train = y[train_mask]
        X_test = X[test_mask][selected]
        y_test = y[test_mask]

        if len(X_test) == 0:
            continue

        # Split training into 85/15 for early stopping
        n_train = int(len(X_train) * 0.85)
        X_tr, X_val = X_train.iloc[:n_train], X_train.iloc[n_train:]
        y_tr, y_val = y_train.iloc[:n_train], y_train.iloc[n_train:]

        model = CatBoostClassifier(**default_params)

        train_pool = Pool(X_tr, label=y_tr)
        val_pool = Pool(X_val, label=y_val)
        model.fit(train_pool, eval_set=val_pool)

        proba = model.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)
        oof.loc[X_test.index] = proba
        # the base rate a forecaster with no model would have used: the TRAINING
        # seasons' rate, not the test season's own
        naive_p = float(np.clip(y_train.mean(), 1e-6, 1 - 1e-6))
        fold_naive_ll = float(log_loss(y_test, np.full(len(y_test), naive_p), labels=[0, 1]))

        fold_ll = log_loss(y_test, proba)
        fold_brier = brier_score_loss(y_test, proba)
        fold_acc = (preds == y_test.values).mean()

        # Calibration gap: mean |predicted - actual| per decile bin
        cal_gap = _calibration_gap(y_test.values, proba)

        test_label = test_seasons[0] if len(test_seasons) == 1 else f"{test_seasons[0]}-{test_seasons[-1]}"
        fold_metrics.append({
            "fold": fold_idx + 1,
            "test": test_label,
            "n_test": len(y_test),
            "base_rate": float(y_test.mean()),
            "log_loss": round(fold_ll, 4),
            "naive_log_loss": round(fold_naive_ll, 4),
            "brier": round(fold_brier, 4),
            "accuracy": round(fold_acc, 4),
            "calibration_gap": round(cal_gap, 4),
        })

        all_probs.extend(proba.tolist())
        all_true.extend(y_test.values.tolist())
        all_naive.extend([naive_p] * len(y_test))

        log.info(
            "  Fold %d [%s]: n=%d base=%.2f ll=%.4f brier=%.4f acc=%.3f cal_gap=%.3f",
            fold_idx + 1, test_label, len(y_test), y_test.mean(),
            fold_ll, fold_brier, fold_acc, cal_gap,
        )

    all_probs = np.array(all_probs)
    all_true = np.array(all_true)

    naive_ll = float(log_loss(all_true, np.array(all_naive), labels=[0, 1])) if len(all_true) else float("nan")
    model_ll = float(log_loss(all_true, all_probs))
    # the same comparison match by match: a lower mean is a claim, its z says
    # whether the rows can tell the two apart (2026-12-04: both lines "beat"
    # the base rate, by 0.0008 at z 0.3 and 0.0035 at z 0.8)
    _, naive_z = _paired(_row_log_loss(np.array(all_naive), all_true), _row_log_loss(all_probs, all_true))
    naive_brier = float(brier_score_loss(all_true, np.array(all_naive))) if len(all_true) else float("nan")
    overall = {
        "overall_log_loss": round(model_ll, 4),
        # same rows, always predicting each fold's training base rate
        "overall_naive_log_loss": round(naive_ll, 4),
        "overall_naive_brier": round(naive_brier, 4),
        "skill_vs_naive": round(1.0 - model_ll / naive_ll, 4) if naive_ll and naive_ll == naive_ll else None,
        # positive = the model has the lower log-loss
        "vs_naive_z": round(float(naive_z), 2),
        "overall_brier": round(float(brier_score_loss(all_true, all_probs)), 4),
        "overall_accuracy": round(float(((all_probs >= 0.5).astype(int) == all_true).mean()), 4),
        "overall_calibration_gap": round(float(_calibration_gap(all_true, all_probs)), 4),
        "n_total": len(all_true),
        "base_rate": round(float(all_true.mean()), 4),
        "fold_metrics": fold_metrics,
        # not a metric: the caller pops it before the report is written
        "_oof": oof,
    }
    return overall


def optuna_tune_binary(
    X: pd.DataFrame,
    y: pd.Series,
    selected: List[str],
    n_trials: int = 30,
    n_splits: int = 5,
) -> Dict:
    """Optuna hyperparameter optimization for binary O/U classifier.

    Searches over CatBoost hyperparameters using walk-forward CV log-loss
    as the objective. Returns the best params dict.

    Why Optuna matters here: the fixed-param model gets log-loss 0.692, just
    barely failing the 0.69 quality gate. Tuning depth, learning rate, and
    regularization can close that 0.2% gap.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 10.0, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 50, step=5),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
            "random_strength": trial.suggest_float("random_strength", 0.1, 3.0),
            "iterations": 2500,
            "loss_function": "Logloss",
            "early_stopping_rounds": 150,
            "verbose": 0,
            "random_seed": 42,
        }
        cv = walk_forward_cv_binary(X, y, selected, n_splits=n_splits, cb_params=params)
        return cv["overall_log_loss"]

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    best.update({
        "iterations": 2500,
        "loss_function": "Logloss",
        "early_stopping_rounds": 150,
        "verbose": 0,
        "random_seed": 42,
    })

    log.info("Optuna best trial: log-loss=%.4f", study.best_value)
    log.info("Best params: %s", {k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in study.best_params.items()})

    return best, study.best_value


def _calibration_gap(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> float:
    """Mean absolute calibration error across bins."""
    bins = np.linspace(0, 1, n_bins + 1)
    gaps = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_pred >= lo) & (y_pred < hi)
        if mask.sum() >= 5:
            gaps.append(abs(y_true[mask].mean() - y_pred[mask].mean()))
    return float(np.mean(gaps)) if gaps else 0.0


# =============================================================================
# MARKET BENCHMARK
# =============================================================================
# "Better than the base rate" is not the bar a betting model has to clear: the
# price on offer is. Measured 2026-12-04 on Serie A 2019-27 (n = 2,788): always
# predicting the base rate scores log-loss 0.6920 on over 2.5, the de-vigged
# pre-match market average 0.6803, the closing average 0.6782. A model at 0.690
# "beats naive" and is still 0.010 worse than the price it bets against, so
# every "edge" it reports is its own error. This block scores the out-of-fold
# probabilities against that price and says so in the metadata.
#
# Columns of the feature frame, per line: (over, under) for the pre-match market
# average, the best price on offer and the closing average. football-data.co.uk
# publishes the 2.5 line only, so no other line can be scored from history.
MARKET_PRICES: Dict[float, Dict[str, Tuple[str, str]]] = {
    2.5: {
        "avg": ("odds_Avg_gt_2.5", "odds_Avg_lt_2.5"),
        "best": ("odds_Max_gt_2.5", "odds_Max_lt_2.5"),
        "close": ("odds_AvgC_gt_2.5", "odds_AvgC_lt_2.5"),
    },
}
MARKET_MIN_ROWS = 400            # fewer priced out-of-fold rows than this: no verdict
MARKET_BLEND_MIN_ROWS = 300      # earlier rows needed before a blend weight is fitted
MARKET_Z_BAR = 2.0               # paired z the blend needs to be called better than the market
MARKET_EDGE_PP = (2.0, 3.5, 5.0, 7.0)   # model minus market, percentage points, for the stake sweep


def _two_way_prob(over: pd.Series, under: pd.Series) -> pd.Series:
    """De-vigged P(over) from a two-way price; NaN where either price is unusable."""
    o = pd.to_numeric(over, errors="coerce")
    u = pd.to_numeric(under, errors="coerce")
    ok = (o > 1.0) & (u > 1.0)
    inv_o, inv_u = 1.0 / o.where(ok), 1.0 / u.where(ok)
    return inv_o / (inv_o + inv_u)


def _row_log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _paired(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """(mean of a - b, its z). Positive = b has the lower loss."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(d) < 2 or float(d.std(ddof=1)) == 0.0:
        return (float(d.mean()) if len(d) else 0.0), 0.0
    return float(d.mean()), float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend_with_market(p_model: np.ndarray, p_market: np.ndarray, w: float) -> np.ndarray:
    """Logit-space blend: w = 0 is the market, w = 1 is the model."""
    z = (1.0 - w) * _logit(p_market) + w * _logit(p_model)
    return 1.0 / (1.0 + np.exp(-z))


def fit_blend_weight(p_model: np.ndarray, p_market: np.ndarray, y: np.ndarray) -> float:
    """The w in [0, 1] that minimises the log-loss of blend_with_market on these rows."""
    grid = np.linspace(0.0, 1.0, 41)
    losses = [float(_row_log_loss(blend_with_market(p_model, p_market, w), y).mean()) for w in grid]
    return float(grid[int(np.argmin(losses))])


def market_benchmark(
    prices: pd.DataFrame, oof: pd.Series, y: pd.Series, seasons: pd.Series, line: float,
) -> Dict:
    """Score out-of-fold probabilities against the pre-match market for one line.

    ``prices`` carries the frame's price columns on the same index as ``oof``,
    ``y`` and ``seasons``. Returns a dict that always has ``verdict``:

    - ``no_prices``: the frame has no price history for the line (every line
      but 2.5).
    - ``insufficient``: fewer than MARKET_MIN_ROWS priced out-of-fold rows.
    - ``beats_market``: the model, shrunk toward the market by a weight fitted
      on EARLIER seasons only, has a lower log-loss than the market alone on the
      seasons it was applied to, with paired z >= MARKET_Z_BAR.
    - ``no_edge``: anything else. The model may still beat the base rate; it
      does not beat the price, so a gap between the two is not value.

    ``stake_sweep`` is the flat-stake record of betting Over whenever the model
    is at least N points above the market, at the best price on offer, with the
    mean move of the closing average toward the bet (``close_move_pp``).
    """
    cols = MARKET_PRICES.get(float(line))
    if not cols or any(c not in prices.columns for c in cols["avg"]):
        return {"line": float(line), "verdict": "no_prices",
                "note": "the feature frame carries no price history for this line"}
    p_mkt = _two_way_prob(prices[cols["avg"][0]], prices[cols["avg"][1]])
    rows = oof.notna() & p_mkt.notna()
    n = int(rows.sum())
    out: Dict = {"line": float(line), "n": n, "price": "pre-match market average, de-vigged"}
    if n < MARKET_MIN_ROWS:
        out.update(verdict="insufficient", note=f"{n} priced out-of-fold rows, {MARKET_MIN_ROWS} needed")
        return out
    pm, pk = oof[rows].to_numpy(dtype=float), p_mkt[rows].to_numpy(dtype=float)
    yy, ss = y[rows].to_numpy(dtype=float), seasons[rows].astype(str).to_numpy()
    loss_model, loss_mkt = _row_log_loss(pm, yy), _row_log_loss(pk, yy)
    delta, z = _paired(loss_mkt, loss_model)
    out.update(
        model_log_loss=round(float(loss_model.mean()), 4),
        market_log_loss=round(float(loss_mkt.mean()), 4),
        model_vs_market=round(delta, 4),            # positive = model better
        model_vs_market_z=round(z, 2),
    )

    # the model shrunk toward the market, weight fitted on earlier seasons only
    blend_loss, blend_mkt, weights = [], [], {}
    for season in sorted(set(ss)):
        before, here = ss < season, ss == season
        if int(before.sum()) < MARKET_BLEND_MIN_ROWS:
            continue
        w = fit_blend_weight(pm[before], pk[before], yy[before])
        weights[season] = round(w, 3)
        blend_loss.append(_row_log_loss(blend_with_market(pm[here], pk[here], w), yy[here]))
        blend_mkt.append(loss_mkt[here])
    out["blend_weight_latest"] = round(fit_blend_weight(pm, pk, yy), 3)
    out["blend_weight_by_season"] = weights
    if blend_loss:
        bl, bm = np.concatenate(blend_loss), np.concatenate(blend_mkt)
        b_delta, b_z = _paired(bm, bl)
        out.update(blend_n=int(len(bl)), blend_log_loss=round(float(bl.mean()), 4),
                   blend_vs_market=round(b_delta, 4), blend_vs_market_z=round(b_z, 2))
    else:
        b_delta, b_z = 0.0, 0.0
        out.update(blend_n=0, blend_vs_market=None, blend_vs_market_z=None)

    # flat stake on Over whenever the model is N points above the market
    best_over = pd.to_numeric(prices.get(cols["best"][0]), errors="coerce")[rows].to_numpy(dtype=float) \
        if cols["best"][0] in prices.columns else np.full(n, np.nan)
    p_close = _two_way_prob(prices[cols["close"][0]], prices[cols["close"][1]])[rows].to_numpy(dtype=float) \
        if all(c in prices.columns for c in cols["close"]) else np.full(n, np.nan)
    sweep = []
    for pp in MARKET_EDGE_PP:
        pick = (pm - pk >= pp / 100.0) & (best_over > 1.0)
        k = int(pick.sum())
        row: Dict = {"edge_pp": pp, "bets": k}
        if k >= 2:
            pnl = np.where(yy[pick] == 1, best_over[pick] - 1.0, -1.0)
            sd = float(pnl.std(ddof=1))
            row.update(roi=round(float(pnl.mean()), 4),
                       z=round(float(pnl.mean() / (sd / np.sqrt(k))), 2) if sd > 0 else 0.0)
            move = (p_close - pk)[pick]
            move = move[~np.isnan(move)]
            if len(move):
                row["close_move_pp"] = round(float(100.0 * move.mean()), 2)
        sweep.append(row)
    out["stake_sweep"] = sweep
    out["verdict"] = "beats_market" if (b_delta > 0 and b_z >= MARKET_Z_BAR) else "no_edge"
    return out


# =============================================================================
# PROMOTION GATE
# =============================================================================
# A candidate is judged against the model production actually runs, on the
# same time-ordered holdout tail — never against a fixed bar the incumbent
# itself fails (a fixed bar froze the 1X2 model for 130 days, 5b1e111).
# Before this gate the trainer logged its quality checks and saved regardless:
# both live O/U models shipped 2026-09-01 failing their calibration gate.

PROMOTION_LL_TOLERANCE = 0.005    # candidate may be this much worse on holdout log-loss
PROMOTION_CAL_TOLERANCE = 0.01    # ... and this much worse on holdout calibration gap
PROMOTION_BETTER_MARGIN = 0.002   # gains below this read "within tolerance", not "better"


def holdout_metrics(y_true, proba) -> Dict[str, float]:
    """Binary log-loss / Brier / calibration gap of one model on one holdout."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "calibration_gap": round(_calibration_gap(y, p), 4),
        "n": int(len(y)),
    }


def score_incumbent(
    out_dir: Path, line_str: str, X_val: pd.DataFrame, y_val,
) -> Optional[Dict[str, float]]:
    """Score the LIVE model on the candidate's holdout with its own feature list.

    None when there is no live model, or it needs a feature the current frame
    does not carry (then it cannot be compared fairly and the candidate wins
    by default — logged, never silent).
    """
    out_dir = Path(out_dir)
    model_path = out_dir / f"ou_{line_str}_catboost_latest.cbm"
    meta_path = out_dir / f"ou_{line_str}_catboost_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        return None
    try:
        from catboost import CatBoostClassifier
        feats = json.loads(meta_path.read_text()).get("feature_names") or []
        missing = [f for f in feats if f not in X_val.columns]
        if not feats or missing:
            log.warning(
                "Incumbent O/U %s unscorable: %d of %d features missing from the "
                "current frame (%s)", line_str, len(missing), len(feats), missing[:5],
            )
            return None
        model = CatBoostClassifier()
        model.load_model(str(model_path))
        proba = model.predict_proba(X_val[feats])[:, 1]
        return holdout_metrics(y_val, proba)
    except Exception as e:  # noqa: BLE001 — any failure means "cannot compare"
        log.warning("Incumbent O/U %s unscorable: %s", line_str, e)
        return None


def decide_promotion(
    candidate: Dict[str, float],
    incumbent: Optional[Dict[str, float]],
    naive_ll: float,
    ll_tol: float = PROMOTION_LL_TOLERANCE,
    cal_tol: float = PROMOTION_CAL_TOLERANCE,
) -> Tuple[bool, str]:
    """(promote?, reason). Both metric dicts come from holdout_metrics() on the
    SAME holdout; naive_ll is the log-loss of predicting the training base rate."""
    c_ll = float(candidate["log_loss"])
    if c_ll >= naive_ll:
        return False, (f"candidate holdout log-loss {c_ll:.4f} does not beat "
                       f"naive {naive_ll:.4f}")
    if incumbent is None:
        return True, (f"no scorable incumbent; candidate beats naive "
                      f"({c_ll:.4f} < {naive_ll:.4f})")
    d_ll = c_ll - float(incumbent["log_loss"])
    d_cal = float(candidate["calibration_gap"]) - float(incumbent["calibration_gap"])
    if d_ll > ll_tol:
        return False, (f"worse than incumbent by {d_ll:+.4f} log-loss "
                       f"(tolerance {ll_tol})")
    if d_cal > cal_tol:
        return False, (f"calibration gap worse than incumbent by {d_cal:+.4f} "
                       f"(tolerance {cal_tol})")
    if d_ll < -PROMOTION_BETTER_MARGIN:
        return True, (f"better than incumbent by {abs(d_ll):.4f} log-loss "
                      f"(cal gap {d_cal:+.4f})")
    return True, (f"within tolerance of incumbent (log-loss {d_ll:+.4f}, "
                  f"cal gap {d_cal:+.4f})")


def persist_model(
    out_dir: Path, line_str: str, model, meta: Dict, promoted: bool,
) -> Dict[str, str]:
    """Promoted: archive the incumbent to prev/ (retain 1) and overwrite _latest.
    Refused: write to candidate/ and leave _latest untouched.

    Only the top-level ou_*_catboost_metadata.json files are live — the engine
    globs that directory non-recursively — so prev/ and candidate/ are inert.
    """
    out_dir = Path(out_dir)
    if promoted:
        latest = out_dir / f"ou_{line_str}_catboost_latest.cbm"
        latest_meta = out_dir / f"ou_{line_str}_catboost_metadata.json"
        prev_dir = out_dir / "prev"
        prev_dir.mkdir(parents=True, exist_ok=True)
        if latest.exists():
            shutil.copy2(latest, prev_dir / f"ou_{line_str}_catboost_prev.cbm")
        if latest_meta.exists():
            shutil.copy2(latest_meta, prev_dir / f"ou_{line_str}_catboost_prev_metadata.json")
        _write_pair(model, meta, latest, latest_meta)
        return {"model": str(latest), "metadata": str(latest_meta)}
    cand_dir = out_dir / "candidate"
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand = cand_dir / f"ou_{line_str}_catboost_candidate.cbm"
    cand_meta = cand_dir / f"ou_{line_str}_catboost_candidate_metadata.json"
    _write_pair(model, meta, cand, cand_meta)
    return {"model": str(cand), "metadata": str(cand_meta)}


def _write_pair(model, meta: Dict, model_path: Path, meta_path: Path) -> None:
    """Model + metadata via tmp files, then two renames — the engine pairs
    _latest.cbm with its metadata's feature list, so a crash between the two
    writes must never leave a new model next to stale metadata."""
    tmp_model = model_path.with_suffix(".cbm.tmp")
    model.save_model(str(tmp_model))
    tmp_model.replace(model_path)
    atomic_write_json(meta_path, meta, indent=2, default=str)


def dry_run_decision(promoted: bool, reason: str) -> Tuple[bool, str]:
    """A dry run never promotes: the candidate goes to candidate/, _latest is untouched.

    The reason keeps the decision the gate WOULD have made, so a preview run reads
    the same as a real one in the log and in retrain_history.
    """
    return False, f"DRY RUN — would {'PROMOTE' if promoted else 'HOLD'}: {reason}"


def train_over_under(
    lines: List[float] = None,
    top_k: int = 60,
    corr_threshold: float = 0.70,
    n_tune_trials: int = 0,
    dry_run: bool = False,
) -> Dict:
    """Train O/U binary classifiers and return report.

    Steps:
    1. Load features, exclude odds columns
    2. Build binary target from home_score + away_score
    3. Select top_k features by walk-forward binary importance
    4. Prune correlated features
    4b. (Optional) Optuna hyperparameter tuning
    5. Walk-forward CV with CatBoost binary classifier
    6. Train final model (time-ordered 85/15, early-stop on the newest 15%)
    7. Promotion gate: candidate vs incumbent on that same holdout tail;
       refused candidates go to candidate/, _latest is never overwritten

    Args:
        n_tune_trials: Number of Optuna trials. 0 = skip tuning, use defaults.
        dry_run: Train and run the gate, but write only to candidate/ — _latest
            is never touched. The report says what the gate WOULD have done.
    """
    if lines is None:
        lines = DEFAULT_LINES

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Load data and exclude odds ---
    fp = str(features_path())
    loader = DataLoader(fp)
    X, _, feature_names = loader.get_universal_dataset()
    log.info("Loaded %d rows, %d features", len(X), len(feature_names))

    X_no_odds, feats_no_odds = exclude_odds(X, feature_names)
    log.info("After excluding odds: %d features", len(feats_no_odds))

    # Build mask aligned with X (must match get_universal_dataset's filtering)
    from ml.config import CLASS_LABELS, RESULT_COL, ValidationConfig, SEASON_COL
    _val_cfg = ValidationConfig()
    raw_mask = loader.df[RESULT_COL].isin(CLASS_LABELS)
    if _val_cfg.min_train_season:
        raw_mask = raw_mask & (loader.df[SEASON_COL] >= _val_cfg.min_train_season)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "variant": "over_under",
        "n_features_original": len(feature_names),
        "n_features_after_odds_exclusion": len(feats_no_odds),
        "lines": {},
    }

    for line in lines:
        log.info("=" * 60)
        log.info("TRAINING O/U %.1f CLASSIFIER", line)
        log.info("=" * 60)

        # --- Step 2: Build binary target ---
        y_binary = _build_binary_target(loader.df, raw_mask, line)
        base_rate = y_binary.mean()
        log.info("Target over_%.1f: base rate = %.3f (%d / %d)", line, base_rate, y_binary.sum(), len(y_binary))

        # Naive baseline: predict base_rate for everything
        naive_brier = base_rate * (1 - base_rate)
        naive_ll = -base_rate * np.log(base_rate + 1e-10) - (1 - base_rate) * np.log(1 - base_rate + 1e-10)
        log.info("Naive baselines: brier=%.4f, log_loss=%.4f", naive_brier, naive_ll)

        # --- Step 3: Feature selection ---
        log.info("Running walk-forward binary importance selection (top_k=%d)...", top_k)
        selected, importance = binary_importance_selection(
            X_no_odds, y_binary, feats_no_odds, top_k=top_k,
        )
        log.info("Selected %d features by importance", len(selected))

        # --- Step 4: Correlation pruning ---
        selected = correlation_pruning(
            X_no_odds, selected, importance, threshold=corr_threshold,
        )
        log.info("After correlation pruning: %d features", len(selected))

        # --- Step 4b (optional): Optuna hyperparameter tuning ---
        best_params = None
        if n_tune_trials > 0:
            log.info("Running Optuna tuning (%d trials)...", n_tune_trials)
            best_params, best_ll = optuna_tune_binary(
                X_no_odds, y_binary, selected,
                n_trials=n_tune_trials, n_splits=5,
            )
            log.info("Optuna best log-loss: %.4f", best_ll)

        # --- Step 5: Walk-forward CV (with tuned or default params) ---
        log.info("Running walk-forward CV%s...", " (tuned params)" if best_params else "")
        cv_results = walk_forward_cv_binary(
            X_no_odds, y_binary, selected, n_splits=5,
            cb_params=best_params,
        )
        oof = cv_results.pop("_oof")

        # Quality gate checks
        # The log-loss bar is the naive forecast ON THE SAME ROWS (each fold's
        # training base rate). It was the constant 0.693 until 2026-12-04, the
        # naive score of a 50/50 event: the 1.5 line (base rate 0.76, naive
        # 0.579) passed it at 0.582 while losing to its own base rate.
        cv_naive_ll = cv_results["overall_naive_log_loss"]
        ll_pass = cv_results["overall_log_loss"] < cv_naive_ll
        brier_pass = cv_results["overall_brier"] < naive_brier
        cal_pass = cv_results["overall_calibration_gap"] < 0.03

        # --- Step 5b: the market, where the frame has its prices ---
        price_cols = [c for pair in MARKET_PRICES.get(float(line), {}).values() for c in pair]
        prices = loader.df.loc[raw_mask, [c for c in price_cols if c in loader.df.columns]].reset_index(drop=True)
        benchmark = market_benchmark(prices, oof, y_binary, X_no_odds["_season"], line)
        if benchmark["verdict"] in ("beats_market", "no_edge"):
            log.info(
                "MARKET O/U %.1f (n=%d): model ll %.4f vs market %.4f (%+.4f, z %+.2f); "
                "blend w=%.2f vs market %s (z %s) -> %s",
                line, benchmark["n"], benchmark["model_log_loss"], benchmark["market_log_loss"],
                benchmark["model_vs_market"], benchmark["model_vs_market_z"], benchmark["blend_weight_latest"],
                benchmark.get("blend_vs_market"), benchmark.get("blend_vs_market_z"),
                benchmark["verdict"].upper().replace("_", " "),
            )
        else:
            log.info("MARKET O/U %.1f: %s (%s)", line, benchmark["verdict"], benchmark.get("note", ""))

        log.info("Quality gates:")
        log.info("  Log-loss  %.4f < %.4f  %s  (naive on the same rows)",
                 cv_results["overall_log_loss"], cv_naive_ll, "PASS" if ll_pass else "FAIL")
        log.info("  Brier     %.4f < %.4f  %s", cv_results["overall_brier"], naive_brier, "PASS" if brier_pass else "FAIL")
        log.info("  Cal gap   %.4f < 0.03    %s", cv_results["overall_calibration_gap"], "PASS" if cal_pass else "FAIL")

        # --- Step 6: Train final model on all data ---
        log.info("Training final model on all data...")
        from catboost import CatBoostClassifier, Pool

        # Use last 15% of data as eval set for early stopping
        n_total = len(X_no_odds)
        n_train = int(n_total * 0.85)
        X_final_train = X_no_odds.iloc[:n_train][selected]
        y_final_train = y_binary.iloc[:n_train]
        X_final_val = X_no_odds.iloc[n_train:][selected]
        y_final_val = y_binary.iloc[n_train:]

        # Use tuned params or defaults for final model
        final_params = {
            "iterations": 2500,
            "learning_rate": 0.02,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "min_data_in_leaf": 20,
            "loss_function": "Logloss",
            "early_stopping_rounds": 150,
            "verbose": 0,
            "random_seed": 42,
        }
        if best_params:
            final_params.update(best_params)

        final_model = CatBoostClassifier(**final_params)

        train_pool = Pool(X_final_train, label=y_final_train)
        val_pool = Pool(X_final_val, label=y_final_val)
        final_model.fit(train_pool, eval_set=val_pool)

        # Candidate on the holdout tail (rows are date-ordered, so this is the
        # newest 15% — the same slice the incumbent is scored on below)
        eval_proba = final_model.predict_proba(X_final_val)[:, 1]
        cand_holdout = holdout_metrics(y_final_val, eval_proba)
        eval_ll, eval_brier = cand_holdout["log_loss"], cand_holdout["brier"]
        train_base = float(y_final_train.mean())
        naive_holdout_ll = float(log_loss(
            y_final_val, np.full(len(y_final_val), train_base), labels=[0, 1],
        ))
        X_holdout_full = X_no_odds.iloc[n_train:]
        holdout_dates = None
        if "_match_date" in X_holdout_full.columns:
            d = pd.to_datetime(X_holdout_full["_match_date"], errors="coerce")
            holdout_dates = [str(d.min())[:10], str(d.max())[:10]]
        log.info(
            "Final model holdout (n=%d, %s): ll=%.4f brier=%.4f cal_gap=%.4f | naive ll=%.4f",
            cand_holdout["n"], "→".join(holdout_dates) if holdout_dates else "?",
            eval_ll, eval_brier, cand_holdout["calibration_gap"], naive_holdout_ll,
        )

        # --- Step 7: Promotion gate vs the incumbent on the same holdout ---
        line_str = str(line).replace(".", "_")
        incumbent = score_incumbent(OUTPUT_DIR, line_str, X_holdout_full, y_final_val)
        if incumbent:
            log.info(
                "Incumbent holdout: ll=%.4f brier=%.4f cal_gap=%.4f",
                incumbent["log_loss"], incumbent["brier"], incumbent["calibration_gap"],
            )
        promoted, reason = decide_promotion(cand_holdout, incumbent, naive_holdout_ll)
        would_promote = promoted
        if dry_run:
            promoted, reason = dry_run_decision(promoted, reason)
        log.info(
            "PROMOTION O/U %.1f: %s — %s",
            line, "PROMOTED" if promoted else "REFUSED (latest untouched)", reason,
        )
        promotion = {
            "promoted": promoted,
            "reason": reason,
            "decided_at": datetime.now(timezone.utc).isoformat(),
            "holdout": {
                "n": cand_holdout["n"],
                "dates": holdout_dates,
                "candidate": cand_holdout,
                "incumbent": incumbent,
                "naive_log_loss": round(naive_holdout_ll, 4),
            },
        }
        if dry_run:
            promotion["dry_run"] = True
            promotion["would_promote"] = would_promote

        # Save metadata
        meta = {
            "line": line,
            "feature_names": selected,
            "n_features": len(selected),
            "base_rate": round(base_rate, 4),
            "cv_metrics": cv_results,
            "eval_metrics": {
                "log_loss": round(eval_ll, 4),
                "brier": round(eval_brier, 4),
                "calibration_gap": cand_holdout["calibration_gap"],
            },
            "quality_gates": {
                "log_loss_pass": bool(ll_pass),
                "brier_pass": bool(brier_pass),
                "calibration_pass": bool(cal_pass),
            },
            "promotion": promotion,
            "market_benchmark": benchmark,
            "tuned_params": {k: round(v, 4) if isinstance(v, float) else v
                            for k, v in (best_params or {}).items()
                            if k not in ("verbose", "random_seed", "loss_function")},
            "n_tune_trials": n_tune_trials,
            "top_20_features": sorted(importance.items(), key=lambda x: -x[1])[:20],
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_training_rows": n_total,
        }
        paths = persist_model(OUTPUT_DIR, line_str, final_model, meta, promoted)
        log.info("Saved model to %s (metadata %s)", paths["model"], paths["metadata"])

        report["lines"][str(line)] = {
            "n_features_selected": len(selected),
            "selected_features": selected,
            "base_rate": round(base_rate, 4),
            "cv_metrics": cv_results,
            "quality_gates_passed": bool(ll_pass and brier_pass and cal_pass),
            "tuned": n_tune_trials > 0,
            "promoted": promoted,
            "would_promote": would_promote,
            "dry_run": dry_run,
            "promotion_reason": reason,
            "holdout": promotion["holdout"],
            "market_benchmark": benchmark,
            "paths": paths,
        }

    # --- Print summary ---
    print("\n" + "=" * 70)
    print("O/U CLASSIFIER TRAINING COMPLETE")
    print("=" * 70)
    for line in lines:
        info = report["lines"][str(line)]
        cv = info["cv_metrics"]
        print(f"\nLine {line} (base rate: {info['base_rate']:.3f}):")
        print(f"  Features selected: {info['n_features_selected']}")
        print(f"  Walk-forward CV:")
        print(f"    Log-loss:    {cv['overall_log_loss']:.4f}")
        print(f"    Brier:       {cv['overall_brier']:.4f}")
        print(f"    Accuracy:    {cv['overall_accuracy']:.4f}")
        print(f"    Cal gap:     {cv['overall_calibration_gap']:.4f}")
        print(f"    Naive:       {cv['overall_naive_log_loss']:.4f}  (base rate, same rows)")
        print(f"  Quality gates: {'ALL PASS' if info['quality_gates_passed'] else 'SOME FAILED'}")
        mb = info["market_benchmark"]
        if mb["verdict"] in ("beats_market", "no_edge"):
            print(f"  Market:        {mb['verdict'].upper().replace('_', ' ')} — model {mb['model_log_loss']:.4f} vs "
                  f"market {mb['market_log_loss']:.4f} on {mb['n']} priced matches; "
                  f"blend weight {mb['blend_weight_latest']:.2f}")
        else:
            print(f"  Market:        {mb['verdict']} ({mb.get('note', '')})")
        print(f"  Promotion:     {'PROMOTED' if info['promoted'] else 'REFUSED — latest untouched'}")
        print(f"                 {info['promotion_reason']}")

        print(f"\n  Top 10 features:")
        for feat, score in sorted(importance.items(), key=lambda x: -x[1])[:10]:
            print(f"    {score:8.4f}  {feat}")

    # Save overall report
    report_path = OUTPUT_DIR / "training_report.json"
    atomic_write_json(report_path, report, indent=2, default=str)
    log.info("Report saved to %s", report_path)
    print("=" * 70)

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train O/U binary classifier")
    parser.add_argument(
        "--lines", type=float, nargs="+", default=DEFAULT_LINES,
        help="Goal lines to train classifiers for (default: 2.5)",
    )
    parser.add_argument("--top-k", type=int, default=60, help="Number of features to select")
    parser.add_argument("--corr-threshold", type=float, default=0.70, help="Correlation pruning threshold")
    parser.add_argument("--n-tune-trials", type=int, default=0, help="Optuna tuning trials (0=skip)")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Train and gate, but write only to candidate/ — never touch _latest",
    )
    args = parser.parse_args()

    report = train_over_under(
        lines=args.lines,
        top_k=args.top_k,
        corr_threshold=args.corr_threshold,
        n_tune_trials=args.n_tune_trials,
        dry_run=args.dry_run,
    )
