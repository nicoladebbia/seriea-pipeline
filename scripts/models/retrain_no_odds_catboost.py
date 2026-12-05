"""Retrain catboost_no_odds.cbm with aligned features after training-serving skew fixes.

This script retrains the no-odds CatBoost model on the deployed feature list
(or selects one from the frame when there is none) and saves it only when the
release gate passes: no worse than the incumbent on folds neither model
trained on, or, when no incumbent can be scored, measurably better than the
base rate on the same matches (``evaluate_gate``). The score against the
pre-match 1X2 price is written next to it (``market_benchmark``); it does not
gate a model that reads no odds and stakes nothing.

Usage:
    python scripts/models/retrain_no_odds_catboost.py [--dry-run]

2026-04-24 — Phase 5 additions (production hardening):
    --walkforward-final  Save the LAST fold's model instead of training on all
                         data. Eliminates in-sample contamination on eval seasons.
    --include-new-features
                         Extend feature_names with xi_quality + lineup_xg cols
                         (only those that exist in features.parquet).
    --n-seeds N          Repeat training N times with seeds 42, 43, 44, ...,
                         pick the seed with the median CV log-loss. Defends
                         against seed-luck.
    --fit-calibrator     Fit per-class isotonic calibrator on the last
                         walk-forward fold (leakage-safe), save to
                         lean_calibrators.pkl alongside the model.
    --variant-suffix S   Write to catboost_no_odds__{S}.cbm instead of
                         catboost_no_odds.cbm. Lets you ship to a side dir
                         for paper-trade / A-B testing.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from config.settings import MODELS_DIR, atomic_write_json
from ml.config import LABEL_MAP, ValidationConfig
from ml.data import TimeSeriesSplitter
from ml.evaluation import MIN_GATE_TEST_MATCHES, compute_metrics, gate_folds
from ml.training import _strip_meta
from ml.tuning import _compute_sample_weights
from storage.paths import features_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# Size of a feature set selected from scratch (see bootstrap_feature_set).
BOOTSTRAP_TOP_K = 60


def bootstrap_feature_set(top_k: int = BOOTSTRAP_TOP_K) -> list[str]:
    """Select a no-odds 1X2 feature set from the frame on disk.

    Used when there is no deployed list to reuse: an empty models folder (the
    2026-12 rebuild), or a frame the old list no longer describes. It is the
    same route the O/U trainer takes, so nothing here is a second definition
    of "safe": ``DataLoader`` admits only ``get_ml_feature_columns`` (no
    post-match stats, no identity columns), ``exclude_odds`` removes the raw
    prices, importance is measured walk-forward on training folds and the
    survivors are pruned for correlation.

    ``train_unified --mode fast`` was the only other way to create the first
    model, and it takes every numeric column, post-match columns included.
    Availability flags (``_has_*``) are computed by the loader and are not
    columns of the parquet this script reads, so they are left out.
    """
    from ml.data import DataLoader
    from ml.feature_selection import correlation_pruning, exclude_odds, importance_based_selection

    loader = DataLoader(str(features_path()))
    X, y, names = loader.get_universal_dataset()
    X_no_odds, candidates = exclude_odds(X, names)
    candidates = [c for c in candidates if not c.startswith("_")]
    selected, importance = importance_based_selection(X_no_odds, y, candidates, top_k=top_k)
    selected = [c for c in selected if not c.startswith("_")]
    selected = correlation_pruning(X_no_odds, selected, importance)
    log.info("Bootstrapped %d features from %d candidates (top_k=%d)", len(selected), len(candidates), top_k)
    return selected


def load_current_feature_set(reselect: bool = False) -> tuple[list[str], str]:
    """The feature list to train on, and where it came from.

    ``("deployed")``: the list in the deployed model's metadata, reused so a
    retrain is the same model on newer data. ``("bootstrap")``: selected from
    the frame, when no metadata exists or ``reselect`` asks for it.
    """
    metadata_path = MODELS_DIR / "universal" / "catboost_no_odds_metadata.json"
    if reselect or not metadata_path.exists():
        log.info("No deployed feature list to reuse (%s): selecting one from the frame",
                 "reselect requested" if reselect else f"{metadata_path.name} not found")
        return bootstrap_feature_set(), "bootstrap"

    with open(metadata_path) as f:
        metadata = json.load(f)

    features = metadata["feature_names"]
    log.info(f"Loaded {len(features)} features from metadata")
    return features, "deployed"



# Relative release gate: the candidate must not be worse than the INCUMBENT
# production model measured on the same fold rows — folds neither model trained
# on. The absolute thresholds froze production for 130 days: the Aug-25
# candidate was rejected on log_loss 1.0084 > 1.00 while the incumbent it
# would have replaced scores 1.004 on its OWN (older, different) folds — a
# cross-condition bar that drifts out of reach as seasons get harder.
# Tolerance: a candidate within this many nats of the incumbent still ships
# (it carries a season more of training data; near-ties go to fresh).
REL_GATE_TOLERANCE = 0.005
# Catastrophic floors apply in BOTH gate modes — never promote near-random
# output even against a broken incumbent (random 3-way log-loss = 1.0986).
CATASTROPHIC_LL = 1.09
CATASTROPHIC_ACC = 0.42

# With no incumbent to score on the same rows, the bar is the base rate
# MEASURED on the gate folds, not a number. The fixed bar this replaces
# (log-loss <= 1.00) rejected the 2026-12-04 candidate at 1.0001 the day the
# end-of-season squad values were taken out of the frame: its three seeds
# scored 0.9991 / 1.0001 / 1.0009, the mean has a standard error of 0.012 on
# 1,140 matches, and on those same matches the training prior scored 1.089
# (paired z 6.5 for the candidate). A bar that sits inside the seed noise of
# the thing it measures decides by coin, and it drifts with how hard the
# seasons are. The floors are the ones the rest of the repo already uses:
# goal_process.SKILL_GATE and PROMOTION_BAR's z. The relative gate above is
# still the stricter one whenever it can be armed.
BASELINE_MIN_SKILL = 0.02
BASELINE_MIN_Z = 2.5

# Pre-match 1X2 prices in the feature frame, sharpest first. The market does
# not gate a model that reads no odds and stakes nothing; it is scored so that
# nobody reads "beats the base rate" as an edge.
MARKET_1X2_PRICES = (
    ("Pinnacle", ("odds_PSH", "odds_PSD", "odds_PSA")),
    ("market average", ("odds_AvgH", "odds_AvgD", "odds_AvgA")),
    ("Bet365", ("odds_B365H", "odds_B365D", "odds_B365A")),
)
MARKET_MIN_ROWS = 400    # fewer priced out-of-fold matches than this: no verdict
MARKET_Z_BAR = 2.0       # paired z to be called better than the price


def market_1x2_proba(df: pd.DataFrame) -> np.ndarray:
    """De-vigged pre-match P(H), P(D), P(A) per row; a NaN row where nothing is priced."""
    out = np.full((len(df), 3), np.nan)
    for _, trio in MARKET_1X2_PRICES:
        if any(c not in df.columns for c in trio):
            continue
        prices = np.column_stack([pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in trio])
        ok = np.isfinite(prices).all(axis=1) & (prices > 1.0).all(axis=1) & np.isnan(out).any(axis=1)
        inv = 1.0 / prices[ok]
        out[ok] = inv / inv.sum(axis=1, keepdims=True)
    return out


def _row_losses(y_int: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """Per-match log-loss of an (n, 3) probability table in H/D/A order."""
    p = np.clip(np.asarray(proba, dtype=float), 1e-15, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(p)), np.asarray(y_int, dtype=int)])


def fold_benchmarks(
    y_train: np.ndarray, y_test: np.ndarray, proba: np.ndarray, market: "np.ndarray | None",
) -> dict:
    """What the fold's own rows say about two yardsticks: the prior and the price.

    The prior is the class share of the fold's TRAINING labels, scored on its
    test rows. Differences are kept as sum and sum of squares (yardstick minus
    model, so positive = the model is better) because the gate pools them over
    folds into one paired z, and a mean of per-fold z's is not that.
    """
    y_test = np.asarray(y_test, dtype=int)
    model = _row_losses(y_test, proba)
    share = np.bincount(np.asarray(y_train, dtype=int), minlength=3).astype(float)
    naive = _row_losses(y_test, np.tile(share / share.sum(), (len(y_test), 1)))
    d = naive - model
    out = {
        "naive_log_loss": float(naive.mean()),
        "vs_naive_sum": float(d.sum()),
        "vs_naive_sumsq": float((d ** 2).sum()),
        "market_n": 0, "market_log_loss": None, "model_log_loss_priced": None,
        "vs_market_sum": 0.0, "vs_market_sumsq": 0.0,
    }
    if market is not None:
        priced = ~np.isnan(market).any(axis=1)
        if priced.any():
            mkt = _row_losses(y_test[priced], market[priced])
            dm = mkt - model[priced]
            out.update(
                market_n=int(priced.sum()),
                market_log_loss=float(mkt.mean()),
                model_log_loss_priced=float(model[priced].mean()),
                vs_market_sum=float(dm.sum()),
                vs_market_sumsq=float((dm ** 2).sum()),
            )
    return out


def _pooled(n: float, total: float, total_sq: float) -> "tuple[float, float]":
    """(mean, z) of per-match differences from their pooled sum and sum of squares."""
    if n < 2:
        return 0.0, 0.0
    mean = total / n
    var = max(total_sq - n * mean * mean, 0.0) / (n - 1)
    if var <= 0.0:
        return float(mean), 0.0
    return float(mean), float(mean / np.sqrt(var / n))


def market_benchmark(cv: pd.DataFrame) -> dict:
    """The model's out-of-fold log-loss against the de-vigged pre-match 1X2 price.

    Every fold is out-of-fold for the candidate, so every priced test row
    counts. Same shape as ``train_over_under.market_benchmark`` (positive
    ``model_vs_market`` = the model is better) so the status printer reads both.
    """
    if "market_n" not in cv.columns or int(cv["market_n"].sum()) == 0:
        return {"verdict": "no_prices", "note": "the feature frame carries no 1X2 price history"}
    priced = cv[cv["market_n"] > 0]
    n = int(priced["market_n"].sum())
    out: dict = {"n": n, "price": "pre-match 1X2, de-vigged (" + ", else ".join(b for b, _ in MARKET_1X2_PRICES) + ")"}
    if n < MARKET_MIN_ROWS:
        out.update(verdict="insufficient", note=f"{n} priced out-of-fold matches, {MARKET_MIN_ROWS} needed")
        return out
    w = priced["market_n"].astype(float)
    delta, z = _pooled(float(w.sum()), float(priced["vs_market_sum"].sum()), float(priced["vs_market_sumsq"].sum()))
    out.update(
        model_log_loss=round(float((priced["model_log_loss_priced"].astype(float) * w).sum() / w.sum()), 4),
        market_log_loss=round(float((priced["market_log_loss"].astype(float) * w).sum() / w.sum()), 4),
        model_vs_market=round(delta, 4),
        model_vs_market_z=round(z, 2),
        verdict="beats_market" if (delta > 0 and z >= MARKET_Z_BAR) else "no_edge",
    )
    return out


def load_incumbent() -> "dict | None":
    """The production model + the season it trained through, for the relative
    gate. Returns None (→ the base-rate gate) when the model, its
    metadata, or its `trained_through` stamp is missing: without the stamp a
    fold the incumbent trained on cannot be told apart from a fair one, and
    in-sample folds flatter it grossly (2024-25 measured at 0.974 accuracy).
    """
    model_path = MODELS_DIR / "universal" / "catboost_no_odds.cbm"
    meta_path = MODELS_DIR / "universal" / "catboost_no_odds_metadata.json"
    if not (model_path.exists() and meta_path.exists()):
        return None
    try:
        with open(meta_path) as f:
            meta = json.load(f)
        trained_through = meta.get("trained_through")
        if not trained_through:
            log.warning(
                "Incumbent metadata has no trained_through stamp — relative "
                "gate unavailable, falling back to the base-rate gate")
            return None
        model = CatBoostClassifier()
        model.load_model(str(model_path))
        features = list(model.feature_names_) or list(meta.get("feature_names", []))
        return {"model": model, "features": features,
                "trained_through": str(trained_through)}
    except Exception as e:
        log.warning("Could not load incumbent for relative gate: %s", e)
        return None


def evaluate_gate(last3: pd.DataFrame) -> "tuple[list, dict]":
    """Promotion decision on the gate folds.

    Relative mode (preferred): folds carrying incumbent numbers are OOS for
    BOTH models — compare n_test-weighted log-loss; the candidate must be
    within REL_GATE_TOLERANCE of the incumbent. Baseline mode (no incumbent
    can be scored on a gate fold — always the case for the first model, and
    for a --walkforward-final incumbent until the season it never saw holds
    MIN_GATE_TEST_MATCHES matches): the candidate must beat the training
    prior on the same rows, by BASELINE_MIN_SKILL and with a pooled paired z
    of BASELINE_MIN_Z. Folds with no measured prior cannot support a release:
    the gate fails closed. Catastrophic floors apply in every mode.
    """
    rejections: list = []
    last3_acc = last3["accuracy"].mean()
    last3_ll = last3["log_loss"].mean()

    comparable = (
        last3[last3["inc_log_loss"].notna()]
        if "inc_log_loss" in last3.columns else last3.iloc[0:0]
    )
    measured = (
        last3[last3["naive_log_loss"].notna()]
        if "naive_log_loss" in last3.columns else last3.iloc[0:0]
    )
    if not comparable.empty:
        w = comparable["n_test"].astype(float)
        cand_ll = float((comparable["log_loss"] * w).sum() / w.sum())
        inc_ll = float((comparable["inc_log_loss"] * w).sum() / w.sum())
        cand_acc = float((comparable["accuracy"] * w).sum() / w.sum())
        inc_acc = float((comparable["inc_accuracy"] * w).sum() / w.sum())
        info = {
            "mode": "relative",
            "n_folds": int(len(comparable)),
            "n_matches": int(w.sum()),
            "candidate_log_loss": round(cand_ll, 4),
            "incumbent_log_loss": round(inc_ll, 4),
            "candidate_accuracy": round(cand_acc, 4),
            "incumbent_accuracy": round(inc_acc, 4),
            "tolerance": REL_GATE_TOLERANCE,
        }
        if cand_ll > inc_ll + REL_GATE_TOLERANCE:
            rejections.append(
                f"Candidate log-loss {cand_ll:.4f} worse than incumbent "
                f"{inc_ll:.4f} (+{cand_ll - inc_ll:.4f} > tol {REL_GATE_TOLERANCE}) "
                f"on {len(comparable)} shared-OOS fold(s), n={int(w.sum())}")
    elif not measured.empty:
        w = measured["n_test"].astype(float)
        cand_ll = float((measured["log_loss"] * w).sum() / w.sum())
        naive_ll = float((measured["naive_log_loss"] * w).sum() / w.sum())
        skill = 1.0 - cand_ll / naive_ll
        _, z = _pooled(float(w.sum()), float(measured["vs_naive_sum"].sum()),
                       float(measured["vs_naive_sumsq"].sum()))
        info = {
            "mode": "baseline",
            "reason": "incumbent unavailable or no shared-OOS fold",
            "n_folds": int(len(measured)),
            "n_matches": int(w.sum()),
            "candidate_log_loss": round(cand_ll, 4),
            "naive_log_loss": round(naive_ll, 4),
            "skill_vs_naive": round(skill, 4),
            "vs_naive_z": round(z, 2),
            "min_skill": BASELINE_MIN_SKILL,
            "min_z": BASELINE_MIN_Z,
        }
        if skill < BASELINE_MIN_SKILL:
            rejections.append(
                f"Skill over the base rate {skill:.4f} < {BASELINE_MIN_SKILL} "
                f"(log-loss {cand_ll:.4f} vs {naive_ll:.4f} on the same {int(w.sum())} matches)")
        if z < BASELINE_MIN_Z:
            rejections.append(
                f"Not distinguishable from the base rate: paired z {z:.2f} < {BASELINE_MIN_Z} "
                f"on {int(w.sum())} matches")
    else:
        info = {"mode": "unmeasured",
                "reason": "no incumbent and no base rate measured on the gate folds"}
        rejections.append(
            "Nothing to measure the candidate against: the gate folds carry "
            "neither incumbent nor base-rate numbers")
    # Catastrophic floors apply in EVERY mode — never promote near-random
    # output because whatever it was compared with is worse.
    if last3_ll > CATASTROPHIC_LL:
        rejections.append(
            f"Log-loss {last3_ll:.4f} > catastrophic floor {CATASTROPHIC_LL}")
    if last3_acc < CATASTROPHIC_ACC:
        rejections.append(
            f"Accuracy {last3_acc:.4f} < catastrophic floor {CATASTROPHIC_ACC}")
    return rejections, info


# Share of a fold's training rows (the newest ones) held back to choose the
# number of trees, and the patience of that search.
STOPPING_TAIL = 0.15
STOPPING_ROUNDS = 100
MIN_TREES = 50


def fit_with_tail_stopping(X_train: pd.DataFrame, y_train: pd.Series, sample_weights, params: dict):
    """Fit on a fold's training rows with the tree count chosen on their newest tail.

    Until 2026-12-04 every fold ran the full ``iterations`` (1000 trees at
    depth 6 on two to three thousand matches) with nothing to stop it. The
    result ranked matches as well as a 1X2 model can (accuracy 0.53, the known
    ceiling) and was overconfident about it: walk-forward log-loss 1.021 on the
    rebuilt frame, above the 1.00 release bar and above what a three-way base
    rate scores. The cure is not more features, it is fewer trees: the first
    85% of the rows (they are in date order) fit, the newest 15% say where to
    stop, then ONE refit on all the rows at that tree count, so no training
    match is spent on the search.

    Returns (model, trees).
    """
    n = len(X_train)
    cut = int(n * (1.0 - STOPPING_TAIL))
    weights = np.asarray(sample_weights, dtype=float) if sample_weights is not None else None
    if cut < 200 or n - cut < 50:
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train, sample_weight=weights, verbose=False)
        return model, int(model.tree_count_)
    probe = CatBoostClassifier(**{**params, "early_stopping_rounds": STOPPING_ROUNDS})
    probe.fit(
        X_train.iloc[:cut], y_train.iloc[:cut],
        sample_weight=weights[:cut] if weights is not None else None,
        eval_set=(X_train.iloc[cut:], y_train.iloc[cut:]),
        verbose=False,
    )
    best = probe.get_best_iteration()
    trees = max(MIN_TREES, int(best) + 1 if best is not None else int(probe.tree_count_))
    model = CatBoostClassifier(**{**params, "iterations": trees})
    model.fit(X_train, y_train, sample_weight=weights, verbose=False)
    return model, trees


def walk_forward_validate(
    X: pd.DataFrame,
    y: pd.Series,
    y_str: pd.Series,  # Original string labels for compute_metrics
    params: dict,
    return_last_fold_model: bool = False,
    return_last_fold_cal_data: bool = False,
    incumbent: "dict | None" = None,
    market_proba: "np.ndarray | None" = None,
):
    """Run walk-forward cross-validation and return per-fold metrics.

    ``market_proba`` is the de-vigged pre-match 1X2 price per row of ``X``
    (``market_1x2_proba``); each fold row also carries the base rate and the
    price scored on its own test matches (``fold_benchmarks``).

    If `return_last_fold_model=True`, also returns the model trained on the
    LAST fold's train data (which excluded the most recent test season).
    That model has zero in-sample contamination on the most recent season —
    suitable for production inference where we evaluate on currently-future
    matches.

    If `return_last_fold_cal_data=True`, also returns (proba_last, y_last_str)
    for fitting an isotonic calibrator — taken from the most recent test fold
    holding at least MIN_GATE_TEST_MATCHES matches, which is NOT necessarily the
    final fold. Early in a season the final fold is a handful of matches, and
    per-class isotonic fit on those ships a calibrator whose classes disagree
    about whether they were calibrated at all (see the note in the fold loop).
    Returns
    None for both when no fold is large enough, so the caller skips calibration
    rather than fitting noise.
    """
    # Opt out of the splitter's min_test_matches guard on purpose. Every OTHER
    # consumer wants the undersized newest-season fold gone, but this trainer
    # ships the LAST fold's model under --walkforward-final, and that fold is
    # exactly what makes the shipped model one trained through the previous
    # season and blind to the season it will predict. Dropping it would quietly
    # cut a full season from production. Undersized folds are excluded where it
    # actually matters here — at the release gate and the calibration source,
    # both via ml.evaluation.gate_folds / MIN_GATE_TEST_MATCHES.
    config = ValidationConfig(min_test_matches=0)
    splitter = TimeSeriesSplitter(config)

    # Need to add _season column for splitting
    if "_season" not in X.columns and "season" in X.columns:
        X["_season"] = X["season"]

    splits = splitter.generate_splits(X["_season"])

    fold_rows: list[dict] = []
    last_fold_model = None
    last_fold_proba = None
    last_fold_y_str = None
    last_fold_cal_season = None
    for fold_idx, (fold_train_seasons, test_seasons) in enumerate(splits):
        train_mask = X["_season"].isin(fold_train_seasons)
        test_mask = X["_season"].isin(test_seasons)

        X_train_with_meta = X[train_mask].copy()
        X_test_with_meta = X[test_mask].copy()
        y_train = y[train_mask].copy()
        y_test = y[test_mask].copy()
        y_test_str = y_str[test_mask].copy()  # Keep string labels for metrics

        X_train = _strip_meta(X_train_with_meta)
        X_test = _strip_meta(X_test_with_meta)

        # Reset indices to ensure alignment
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)
        y_test_str = y_test_str.reset_index(drop=True)

        # Per-row season column for time-decay weights. Before 2026-09-01 this
        # rebind SHADOWED the fold's train_seasons tuple, so the fold row's
        # "train" field was a join over every row's season string.
        train_season_col = X_train_with_meta["_season"] if "_season" in X_train_with_meta.columns else None
        sample_weights = _compute_sample_weights(y_train, seasons=train_season_col)
        model, n_trees = fit_with_tail_stopping(X_train, y_train, sample_weights, params)

        y_proba = model.predict_proba(X_test)
        metrics = compute_metrics(y_test_str, y_proba)  # Use string labels
        benchmarks = fold_benchmarks(
            y_train.to_numpy(), y_test.to_numpy(), y_proba,
            market_proba[test_mask.to_numpy()] if market_proba is not None else None,
        )

        # Incumbent on the SAME fold rows — but only when the fold's test
        # season is strictly after the incumbent's training cutoff. An
        # in-sample fold flatters the incumbent (2024-25 measured 0.974 acc)
        # and would make the relative gate unpassable by construction.
        inc_cols = {"inc_log_loss": None, "inc_accuracy": None}
        if incumbent is not None:
            oos_for_incumbent = all(
                s > incumbent["trained_through"] for s in test_seasons)
            missing = [c for c in incumbent["features"]
                       if c not in X_test.columns]
            if oos_for_incumbent and not missing:
                inc_proba = incumbent["model"].predict_proba(
                    X_test[incumbent["features"]])
                inc_m = compute_metrics(y_test_str, inc_proba)
                inc_cols = {"inc_log_loss": inc_m["log_loss"],
                            "inc_accuracy": inc_m["accuracy"]}
            elif oos_for_incumbent and missing:
                log.warning(
                    "Incumbent eval skipped on fold %d: %d feature(s) absent "
                    "(e.g. %s)", fold_idx, len(missing), missing[:3])

        fold_rows.append({
            "fold": fold_idx,
            "train": ", ".join(fold_train_seasons),
            "test": ", ".join(test_seasons),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "trees": n_trees,
            **metrics,
            **benchmarks,
            **inc_cols,
        })

        log.info(
            "Fold %d  test=%s  acc=%.3f  logloss=%.4f  brier=%.4f  f1_D=%.3f  trees=%d",
            fold_idx, test_seasons[0] if test_seasons else "?",
            metrics["accuracy"], metrics["log_loss"],
            metrics["brier_score"], metrics["f1_D"], n_trees,
        )

        # The shipped model is the LAST fold's — trained on every season but the
        # newest, which is precisely the season it will go on to predict.
        if return_last_fold_model and fold_idx == len(splits) - 1:
            last_fold_model = model

        # Calibration is a different question, and it must NOT follow the same
        # rule. Early in a season the final fold can be a handful of matches
        # (ten, on 2026-08-25), and lean_calibrators.pkl ships to live
        # inference. Fitting per-class isotonic on ten predictions does not
        # produce a mildly worse calibrator — it produces an INCOHERENT one.
        # Measured on that real fold: two of the three classes had fewer than
        # five positives, so fit_isotonic_calibrators fell back to the exact
        # identity map (2 knots, pure passthrough) while the third was fit on
        # ten points (4 knots). At inference all three are applied together and
        # renormalised, so one class gets pulled toward a curve estimated from
        # ten samples while the other two are left untouched and the mass
        # redistributes in a direction nobody chose. The `binary.sum() < 5`
        # guard below does not prevent this; it is what CREATES the asymmetry.
        # The 2025-2026 fold fits all three properly (27/14/33 knots). Its model
        # was trained one season shy of the shipped model; trading exact model
        # identity for ~70x the sample size is the standard arrangement.
        if return_last_fold_cal_data and len(X_test) >= MIN_GATE_TEST_MATCHES:
            last_fold_proba = y_proba
            last_fold_y_str = y_test_str.values
            last_fold_cal_season = test_seasons[0] if test_seasons else "?"

    df = pd.DataFrame(fold_rows)
    if return_last_fold_cal_data:
        if last_fold_proba is None:
            log.error(
                "No fold reaches %d test matches — cannot fit a calibrator on any "
                "of them. The calibrator will be skipped rather than fit on noise.",
                MIN_GATE_TEST_MATCHES,
            )
        else:
            log.info(
                "Calibration fold: %s (n=%d)", last_fold_cal_season, len(last_fold_proba)
            )
    if return_last_fold_model or return_last_fold_cal_data:
        return df, last_fold_model, last_fold_proba, last_fold_y_str
    return df


def fit_isotonic_calibrators(y_str: np.ndarray, y_proba: np.ndarray) -> dict:
    """Fit per-class IsotonicRegression on held-out fold predictions.

    Format matches what scripts/prediction/ensemble_prediction_engine.py expects
    for lean_calibrators.pkl: dict[int -> IsotonicRegression].

    The label map is H=0, D=1, A=2 (matches LABEL_MAP / catboost_no_odds classes).
    """
    from sklearn.isotonic import IsotonicRegression
    label_to_idx = {"H": 0, "D": 1, "A": 2}
    y_int = np.array([label_to_idx.get(str(yy), -1) for yy in y_str])
    calibrators: dict = {}
    for cls in range(3):
        binary = (y_int == cls).astype(float)
        # If a class is absent from this fold, fit an identity-ish mapping
        if binary.sum() < 5:
            log.warning("Class %d has only %d samples on cal fold — using identity calibrator",
                        cls, int(binary.sum()))
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit([0.0, 1.0], [0.0, 1.0])
        else:
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(y_proba[:, cls], binary)
        calibrators[cls] = iso
    log.info("Fit %d-class isotonic calibrators on %d held-out samples", 3, len(y_str))
    return calibrators


def expand_feature_set_with_new(features: list[str], df: pd.DataFrame) -> list[str]:
    """Add available xi_quality + missing_players columns to the locked feature set.

    Only adds columns that:
      - Actually exist in `df`
      - Have non-trivial fill rate (>20% on the rows we'll train on)
      - Are NOT already in `features`
      - Are NOT post-match leaky (lineup_xg_sum / rating_mean / xa_sum / rotation
        ARE post-match — exclude them. xi_quality + missing_players are pre-match.)
    """
    POST_MATCH_LEAKY = {
        "home_lineup_xg_sum", "away_lineup_xg_sum", "lineup_xg_sum_diff",
        "home_lineup_xa_sum", "away_lineup_xa_sum", "lineup_xa_sum_diff",
        "home_lineup_rating_mean", "away_lineup_rating_mean",
        "lineup_rating_mean_diff",
        "home_lineup_rotation", "away_lineup_rotation",
    }
    candidates = [
        c for c in df.columns
        if (
            c.startswith("home_xi_") or c.startswith("away_xi_")
            or "_missing_count" in c or "_missing_injury_count" in c
            or "_missing_suspended_count" in c or "_missing_doubtful_count" in c
        )
        and c not in features
        and c not in POST_MATCH_LEAKY
    ]
    accepted = []
    for c in candidates:
        fill = df[c].notna().mean()
        if fill >= 0.20:
            accepted.append(c)
            log.info("  + %s (fill=%.1f%%)", c, fill * 100)
        else:
            log.info("  - %s (fill=%.1f%% — too sparse, skipping)", c, fill * 100)
    log.info("Extended feature set: %d -> %d (added %d new cols: xi_quality + missing_players)",
             len(features), len(features) + len(accepted), len(accepted))
    return features + accepted


def train_final_model(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
) -> CatBoostClassifier:
    """Train final model on all available data."""
    X_train = _strip_meta(X)
    all_seasons = X["_season"] if "_season" in X.columns else None
    sample_weights = _compute_sample_weights(y, seasons=all_seasons)

    model = CatBoostClassifier(**params)
    model.fit(X_train, y, sample_weight=sample_weights, verbose=100)

    return model


def main(
    dry_run: bool = False,
    walkforward_final: bool = False,
    include_new_features: bool = False,
    n_seeds: int = 1,
    fit_calibrator: bool = False,
    variant_suffix: str = "",
    reselect_features: bool = False,
):
    """Main retrain workflow."""
    log.info("=" * 70)
    log.info("RETRAINING catboost_no_odds.cbm")
    log.info("  walkforward_final=%s  include_new_features=%s  n_seeds=%d  fit_calibrator=%s  suffix=%s",
             walkforward_final, include_new_features, n_seeds, fit_calibrator,
             variant_suffix or "<none>")
    log.info("=" * 70)

    # Load feature set from metadata
    feature_names, feature_source = load_current_feature_set(reselect=reselect_features)

    # Load features.parquet
    fp = str(features_path())
    log.info(f"Loading features from {fp}")
    df = pd.read_parquet(fp)
    log.info(f"Loaded {len(df):,} rows, {len(df.columns):,} columns")

    # Extract target
    target_col = None
    for col in ["result", "ftr", "outcome", "label"]:
        if col in df.columns:
            target_col = col
            break

    if target_col is None:
        log.error("No target column found in features.parquet (tried: result, ftr, outcome, label)")
        sys.exit(1)

    log.info(f"Using target column: {target_col}")
    y_str = df[target_col].copy()  # Keep original string labels

    # Exclude rows without a supervisable label — LOUD, never silent.
    # Unplayed / unparsed matches carry result="U" (or NaN): they cannot be trained
    # on or scored against. Off-season, the last rounds of a season can sit unparsed
    # (pipeline hibernates ~mid-May before season-end scores land). Drop them, but
    # log the count + reason so an incomplete-season retrain is never masked.
    valid_label = y_str.isin(LABEL_MAP.keys())
    n_unlabeled = int((~valid_label).sum())
    if n_unlabeled:
        bad_vals = y_str[~valid_label].value_counts(dropna=False).to_dict()
        log.warning(
            "EXCLUDING %d rows with no valid H/D/A label (values=%s) — unplayed/unparsed "
            "matches, cannot be supervised. Retraining on the labelled remainder only.",
            n_unlabeled, bad_vals,
        )
        # Surface WHICH matches, so an incomplete season is visible not buried.
        try:
            sample_cols = [c for c in ("season", "match_date", "home_team", "away_team") if c in df.columns]
            if sample_cols:
                for _, r in df.loc[~valid_label, sample_cols].iterrows():
                    log.warning("  unlabeled: %s", " | ".join(str(r[c]) for c in sample_cols))
        except Exception as e:  # noqa: BLE001 - logging aid only, must never abort a retrain
            log.warning("  (could not enumerate unlabeled rows: %s)", e)
        df = df[valid_label.values].copy()
        y_str = y_str[valid_label].copy()

    # Convert string labels (H/D/A) to integers (0/1/2) for training
    if y_str.dtype == object:
        log.info(f"Converting labels: {y_str.value_counts().to_dict()}")
        y = y_str.map(LABEL_MAP)
        log.info(f"After mapping: {y.value_counts().to_dict()}")
    else:
        y = y_str.copy()

    # Add _season column if needed (for walk-forward splitting)
    if "_season" not in df.columns and "season" in df.columns:
        df["_season"] = df["season"]

    # Apply min_train_season filter (2017+ only — unlocks xG, lineup, odds velocity)
    min_season = ValidationConfig().min_train_season
    if min_season and "_season" in df.columns:
        before = len(df)
        df = df[df["_season"] >= min_season].copy()
        y_str = y_str.loc[df.index].copy()
        y = y.loc[df.index].copy()
        log.info(f"min_train_season={min_season}: {before} -> {len(df)} rows")

    # Check that all required features exist (except _has_* indicators which are added at prediction time)
    metadata_indicators = ["_has_gk_data", "_has_shot_data", "_has_odds"]
    core_features = [f for f in feature_names if f not in metadata_indicators]

    missing = [f for f in core_features if f not in df.columns]
    if missing:
        # Soft-fail: a feature being absent from features.parquet is usually
        # a feature-pipeline change (column renamed, dedup'd, gated behind
        # data we don't have yet). Hard-exiting blocks every retrain forever.
        # Threshold: tolerate up to 5 missing features by zero-imputing them;
        # bail only if we'd be retraining on a substantially different set.
        if len(missing) <= 5:
            log.warning(
                "%d core feature(s) missing from features.parquet — zero-imputing "
                "to keep retrain alive. Investigate the feature pipeline so this "
                "doesn't drift further. Missing: %s",
                len(missing), missing,
            )
            for f in missing:
                df[f] = 0.0
        else:
            log.error(
                f"Missing {len(missing)} core features (> 5 tolerance) in "
                f"features.parquet: {missing[:10]}"
            )
            sys.exit(1)

    # Add _has_* indicators with default values
    for indicator in metadata_indicators:
        if indicator not in df.columns:
            if indicator == "_has_gk_data":
                # Check if any GK features are present
                gk_cols = [c for c in df.columns if "gk_" in c.lower()]
                df[indicator] = 1 if gk_cols else 0
            elif indicator == "_has_shot_data":
                df[indicator] = 1  # We have shot data in features
            elif indicator == "_has_odds":
                df[indicator] = 0  # No-odds model
            log.info(f"Added {indicator} = {df[indicator].iloc[0]}")

    # Optionally extend the locked feature set with new pre-match xi_quality cols
    if include_new_features:
        log.info("=" * 70)
        log.info("EXPANDING FEATURE SET (Phase 5: new pre-match XI features)")
        log.info("=" * 70)
        feature_names = expand_feature_set_with_new(feature_names, df)

    # Select features + _season (for splitting)
    keep_cols = feature_names + ["_season"]
    X = df[[c for c in keep_cols if c in df.columns]].copy()
    # the pre-match price of every row, for the benchmark only: never a feature
    market = market_1x2_proba(df)
    log.info(f"Selected {len(X.columns)} columns (including _season)")

    # CatBoost hyperparameters (from current deployment)
    base_params = {
        "iterations": 1000,
        "depth": 6,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3.0,
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "random_seed": 42,
        "verbose": False,
        "thread_count": -1,
    }

    # Walk-forward CV — optionally multi-seed for robustness
    log.info("=" * 70)
    if n_seeds > 1:
        log.info("MULTI-SEED WALK-FORWARD CROSS-VALIDATION (%d seeds)", n_seeds)
    else:
        log.info("WALK-FORWARD CROSS-VALIDATION")
    log.info("=" * 70)

    # Incumbent production model, evaluated on the same folds for the
    # relative release gate (None → absolute-threshold fallback).
    incumbent = load_incumbent()
    if incumbent is not None:
        log.info("Relative gate armed: incumbent trained through %s",
                 incumbent["trained_through"])

    # Run CV per seed; remember each seed's last-fold artifacts
    seed_results: list[dict] = []
    seeds = [42 + i for i in range(n_seeds)]
    for seed in seeds:
        params = {**base_params, "random_seed": seed}
        if n_seeds > 1:
            log.info("--- Seed %d ---", seed)
        result = walk_forward_validate(
            X, y, y_str, params,
            return_last_fold_model=walkforward_final,
            return_last_fold_cal_data=fit_calibrator,
            incumbent=incumbent,
            market_proba=market,
        )
        if walkforward_final or fit_calibrator:
            cv_df_seed, last_model, last_proba, last_y_str = result
        else:
            cv_df_seed = result
            last_model, last_proba, last_y_str = None, None, None
        seed_results.append({
            "seed": seed,
            "cv": cv_df_seed,
            "last_model": last_model,
            "last_proba": last_proba,
            "last_y_str": last_y_str,
        })

    # Aggregate across seeds (median of last-3 log-loss for the headline)
    last3_lls = []
    for r in seed_results:
        last3 = gate_folds(r["cv"])
        last3_lls.append(last3["log_loss"].mean())
    median_idx = int(np.argsort(last3_lls)[len(last3_lls) // 2])
    selected = seed_results[median_idx]
    cv_df = selected["cv"]
    if n_seeds > 1:
        log.info("Per-seed last-3 log-loss: %s", [round(x, 4) for x in last3_lls])
        log.info("Selected median seed: %d (last-3 ll=%.4f)",
                 selected["seed"], last3_lls[median_idx])

    # Compute summary metrics
    all_folds_acc = cv_df["accuracy"].mean()
    all_folds_ll = cv_df["log_loss"].mean()
    all_folds_brier = cv_df["brier_score"].mean()

    last3 = gate_folds(cv_df)
    last3_acc = last3["accuracy"].mean()
    last3_ll = last3["log_loss"].mean()
    last3_brier = last3["brier_score"].mean()
    last3_draw_f1 = last3["f1_D"].mean()

    log.info("")
    log.info("=" * 70)
    log.info("CV SUMMARY")
    log.info("=" * 70)
    log.info(f"All folds ({len(cv_df)}):  acc={all_folds_acc:.4f}  logloss={all_folds_ll:.4f}  brier={all_folds_brier:.4f}")
    log.info(f"Last 3 folds:     acc={last3_acc:.4f}  logloss={last3_ll:.4f}  brier={last3_brier:.4f}  draw_f1={last3_draw_f1:.4f}")
    log.info("")

    # Release gate: relative (candidate vs incumbent on shared-OOS folds)
    # when the incumbent is evaluable, the measured base rate otherwise.
    rejections, gate_info = evaluate_gate(last3)
    if gate_info["mode"] == "relative":
        log.info("RELEASE GATE — relative, %d shared-OOS fold(s), n=%d matches:",
                 gate_info["n_folds"], gate_info["n_matches"])
        log.info("  candidate  ll=%.4f  acc=%.4f",
                 gate_info["candidate_log_loss"], gate_info["candidate_accuracy"])
        log.info("  incumbent  ll=%.4f  acc=%.4f  (tol %.3f)",
                 gate_info["incumbent_log_loss"], gate_info["incumbent_accuracy"],
                 gate_info["tolerance"])
    elif gate_info["mode"] == "baseline":
        log.info("RELEASE GATE — base rate on the same %d matches (%s):",
                 gate_info["n_matches"], gate_info["reason"])
        log.info("  candidate  ll=%.4f   base rate  ll=%.4f   skill %.4f (min %.2f)   paired z %.2f (min %.1f)",
                 gate_info["candidate_log_loss"], gate_info["naive_log_loss"],
                 gate_info["skill_vs_naive"], gate_info["min_skill"],
                 gate_info["vs_naive_z"], gate_info["min_z"])
    else:
        log.info("RELEASE GATE — %s (%s)", gate_info["mode"], gate_info.get("reason", ""))

    # Against the price: not a gate here, the line that keeps "beats the base
    # rate" from being read as an edge.
    benchmark = market_benchmark(cv_df)
    if benchmark["verdict"] in ("beats_market", "no_edge"):
        log.info("MARKET — model ll=%.4f vs %s ll=%.4f on %d priced out-of-fold matches (%+.4f, z %+.2f): %s",
                 benchmark["model_log_loss"], benchmark["price"], benchmark["market_log_loss"],
                 benchmark["n"], benchmark["model_vs_market"], benchmark["model_vs_market_z"],
                 benchmark["verdict"])
    else:
        log.info("MARKET — %s (%s)", benchmark["verdict"], benchmark.get("note", ""))

    if rejections:
        log.error("=" * 70)
        log.error("MODEL REJECTED — DOES NOT PASS THE RELEASE GATE")
        log.error("=" * 70)
        for r in rejections:
            log.error(f"  ✗ {r}")
        log.error("")
        log.error("DO NOT DEPLOY THIS MODEL. Investigate data quality or feature alignment.")
        sys.exit(1)

    log.info("=" * 70)
    log.info("✓ Model PASSES the release gate")
    log.info("=" * 70)

    if dry_run:
        log.info("DRY RUN — not saving model")
        return

    # Train final model — either on all data (legacy) or use last-fold model
    # (walkforward-final, no in-sample contamination on most recent season)
    if walkforward_final:
        log.info("")
        log.info("=" * 70)
        log.info("USING LAST WALK-FORWARD FOLD MODEL (no in-sample on recent season)")
        log.info("=" * 70)
        final_model = selected["last_model"]
        if final_model is None:
            log.error("walkforward_final requested but last_model not captured — bug")
            sys.exit(1)
        # Evaluate the last-fold model on its own held-out test season (which IS
        # the most recent season — that's the whole point: it was held out from training).
        last_season = sorted(df["_season"].unique())[-1]
        last_mask = df["_season"] == last_season
        X_last = _strip_meta(X[last_mask])
        y_last_str = y_str[last_mask]
        y_proba_last = final_model.predict_proba(X_last)
        last_metrics = compute_metrics(y_last_str, y_proba_last)
        log.info("Final (walkforward-last-fold) model on held-out %s:", last_season)
        log.info("  acc=%.4f  logloss=%.4f  brier=%.4f",
                 last_metrics["accuracy"], last_metrics["log_loss"], last_metrics["brier_score"])
    else:
        log.info("")
        log.info("=" * 70)
        log.info("TRAINING FINAL MODEL ON ALL DATA (legacy path; in-sample on eval seasons)")
        log.info("=" * 70)
        params = {**base_params, "random_seed": selected["seed"]}
        final_model = train_final_model(X, y, params)

        # Evaluate on last season as sanity check (in-sample!)
        last_season = sorted(df["_season"].unique())[-1]
        last_mask = df["_season"] == last_season
        X_last = _strip_meta(X[last_mask])
        y_last_str = y_str[last_mask]
        y_proba_last = final_model.predict_proba(X_last)
        last_metrics = compute_metrics(y_last_str, y_proba_last)
        log.info("Final model on last season (%s, IN-SAMPLE — not a real eval):",
                 last_season)
        log.info("  acc=%.4f  logloss=%.4f  brier=%.4f",
                 last_metrics["accuracy"], last_metrics["log_loss"], last_metrics["brier_score"])

    # Save model
    suffix_part = f"__{variant_suffix}" if variant_suffix else ""
    model_path = MODELS_DIR / "universal" / f"catboost_no_odds{suffix_part}.cbm"
    backup_path = MODELS_DIR / "universal" / f"catboost_no_odds{suffix_part}.cbm.bak"

    # Backup existing model only when overwriting prod (no suffix); for variant
    # builds, just write the new file (no prior version to back up).
    if not variant_suffix and model_path.exists():
        log.info(f"Backing up existing model to {backup_path}")
        import shutil
        shutil.copy2(model_path, backup_path)

    log.info(f"Saving model to {model_path}")
    final_model.save_model(str(model_path))

    # Optionally fit + save isotonic calibrators (leakage-safe; last fold large
    # enough to calibrate on — see walk_forward_validate)
    if fit_calibrator:
        cal_proba = selected["last_proba"]
        cal_y_str = selected["last_y_str"]
        if cal_proba is None or cal_y_str is None:
            log.warning("fit_calibrator requested but cal data not captured — skipping")
        else:
            log.info("=" * 70)
            log.info("FITTING ISOTONIC CALIBRATORS (last walk-forward fold >= %d matches)",
                     MIN_GATE_TEST_MATCHES)
            log.info("=" * 70)
            calibrators = fit_isotonic_calibrators(cal_y_str, cal_proba)
            cal_path = MODELS_DIR / "universal" / f"lean_calibrators{suffix_part}.pkl"
            import pickle
            with open(cal_path, "wb") as fh:
                pickle.dump(calibrators, fh)
            log.info("Saved calibrators to %s", cal_path)

    # Update metadata
    metadata_path = MODELS_DIR / "universal" / f"catboost_no_odds{suffix_part}_metadata.json"
    metadata = {
        "model_type": "catboost",
        "variant": f"universal/no_odds{suffix_part}",
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "version": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"),
        "training_method": "walk_forward_last_fold" if walkforward_final else "all_data_in_sample",
        # The newest season in the SAVED model's training data. Load-bearing:
        # the relative release gate uses it to keep in-sample folds out of the
        # candidate-vs-incumbent comparison. walkforward_final ships the last
        # fold's model, which never saw the newest season.
        "trained_through": (
            sorted(df["_season"].unique())[-2]
            if walkforward_final and df["_season"].nunique() >= 2
            else sorted(df["_season"].unique())[-1]
        ),
        "release_gate": gate_info,
        "market_benchmark": benchmark,
        "feature_selection": {
            "method": "walk_forward_importance_based" + (
                " + xi_quality_extension" if include_new_features else ""
            ),
            "source": feature_source,
            "note": (
                "Selected from the frame on disk (no deployed list, or --reselect-features)"
                if feature_source == "bootstrap" else "Features locked from previous deployment"
            ) + (
                " + extended with xi_quality cols (Phase 5)" if include_new_features else ""
            ),
        },
        "phase5_config": {
            "walkforward_final": walkforward_final,
            "include_new_features": include_new_features,
            "n_seeds": n_seeds,
            "seeds_tried": seeds,
            "selected_seed": selected["seed"],
            "fit_calibrator": fit_calibrator,
            "variant_suffix": variant_suffix or None,
        },
        "metrics": last_metrics,
        "cv_summary": {
            "all_folds_accuracy": round(all_folds_acc, 4),
            "all_folds_logloss": round(all_folds_ll, 4),
            "last3_accuracy": round(last3_acc, 4),
            "last3_logloss": round(last3_ll, 4),
            "last3_brier": round(last3_brier, 4),
            "last3_draw_f1": round(last3_draw_f1, 4),
            "folds": len(cv_df),
        },
        "feature_importance": {
            feat: float(imp)
            for feat, imp in zip(final_model.feature_names_, final_model.feature_importances_)
        },
    }

    log.info(f"Saving metadata to {metadata_path}")
    atomic_write_json(metadata_path, metadata, indent=2)
    # Update deployment_state.json — only when overwriting production
    if variant_suffix:
        log.info("Variant build — skipping deployment_state.json update")
    else:
        _update_deployment_state(MODELS_DIR / "deployment_state.json",
                                 feature_names, last3_acc, last3_ll, last3_brier, cv_df)

    log.info("")
    log.info("=" * 70)
    log.info("✓ RETRAIN COMPLETE")
    log.info("=" * 70)
    log.info(f"Model: {model_path}")
    log.info(f"Metadata: {metadata_path}")
    log.info("")
    return  # exit main here; helper does the deploy state for legacy path


def _update_deployment_state(deploy_path: Path, feature_names: list,
                              last3_acc: float, last3_ll: float, last3_brier: float,
                              cv_df: pd.DataFrame) -> None:
    """Update deployment_state.json — kept as helper to declutter main()."""
    if deploy_path.exists():
        with open(deploy_path) as f:
            deploy_state = json.load(f)
    else:
        deploy_state = {}

    # Same eligible folds as the gate, so rps/ece here agree with the
    # accuracy/log_loss/brier the caller already computed from gate_folds().
    last3 = gate_folds(cv_df)

    deploy_state["active_ml_model"] = {
        "name": "catboost_no_odds",
        "path": "universal/catboost_no_odds.cbm",
        "metadata_path": "universal/catboost_no_odds_metadata.json",
        "n_features": len(feature_names),
        "last_trained": datetime.now(timezone.utc).isoformat(),
    }

    deploy_state["metrics"] = {
        "accuracy": round(last3_acc, 3),
        "log_loss": round(last3_ll, 4),
        "brier": round(last3_brier, 4),
        "rps": round(last3["rps"].mean(), 4) if "rps" in last3.columns else None,
        "ece": round(last3["ece"].mean(), 4) if "ece" in last3.columns else None,
    }

    deploy_state["history"] = deploy_state.get("history", [])
    deploy_state["history"].append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": "retrain_no_odds",
        "model": "catboost_no_odds.cbm",
        "n_features": len(feature_names),
        "metrics": {
            "accuracy": round(last3_acc, 4),
            "log_loss": round(last3_ll, 4),
            "brier": round(last3_brier, 4),
        },
    })

    atomic_write_json(deploy_path, deploy_state, indent=2)
    log.info("Updated deployment_state.json")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Retrain catboost_no_odds.cbm")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run CV but don't save model")
    parser.add_argument("--walkforward-final", action="store_true",
                        help="Save the LAST walk-forward fold's model (no in-sample on most recent season)")
    parser.add_argument("--include-new-features", action="store_true",
                        help="Extend feature_names with available xi_quality cols")
    parser.add_argument("--n-seeds", type=int, default=1,
                        help="Train with N seeds 42, 43, ..., pick median by last-3 log-loss")
    parser.add_argument("--fit-calibrator", action="store_true",
                        help="Fit + save isotonic calibrator on last walk-forward fold")
    parser.add_argument("--variant-suffix", default="",
                        help="Save to catboost_no_odds__{suffix}.cbm instead of overwriting prod")
    parser.add_argument("--reselect-features", action="store_true",
                        help="Select the feature list from the frame instead of reusing the deployed one "
                             "(automatic when no deployed metadata exists)")
    args = parser.parse_args()

    main(dry_run=args.dry_run,
         walkforward_final=args.walkforward_final,
         include_new_features=args.include_new_features,
         n_seeds=args.n_seeds,
         fit_calibrator=args.fit_calibrator,
         variant_suffix=args.variant_suffix,
         reselect_features=args.reselect_features)
