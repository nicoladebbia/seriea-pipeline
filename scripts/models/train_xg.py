#!/usr/bin/env python3
"""The xG regressors (xg_home.cbm / xg_away.cbm): walk-forward, a release gate, then the fit.

Two CatBoost regressors on the feature frame: the goals the home side and the
away side are expected to score. The engine's ``XGPredictor`` reads them for
the home/away split on the pages and in the goal row, for the ``xg`` leg kept
under ``component_predictions`` (graded, no share of the served 1X2), for the
1X2 stand-in when no 1X2 model is on file, and for the goal-process
simulator's split. They never read a price.

Until 2026-12-05 this file was ``train_unified.py``: seven training modes, of
which the matchweek retrain used one (``xg_only``). The other six wrote model
files with no gate: ``fast`` wrote ``catboost_no_odds.cbm``, the served 1X2
model's own file, with no validation at all; ``hybrid`` (what ``scheduler
--mode retrain`` ran) replaced the regressors and a classifier nothing loads.
And the one mode in use released whatever it had fitted when the process
exited 0. Now:

  1. walk-forward: the last seasons, each predicted by a fit on the seasons
     before it, every out-of-fold prediction kept;
  2. the gate (``evaluate_gate``): better than the average of the training
     seasons on the same matches (Poisson deviance: skill >= GATE_MIN_SKILL,
     paired z >= GATE_MIN_Z, on folds of at least MIN_GATE_TEST_MATCHES); not
     measurably worse than the regressors on file on the matches both have
     out-of-fold predictions for; a final fit that has trees and predictions
     that vary;
  3. only then are the two files replaced, together, with their metadata
     (``xg_metadata.json``) and their out-of-fold predictions
     (``xg_oof.parquet``, what the next candidate is compared with).

A held candidate changes nothing on disk. ``train_xg`` returns the verdict; it
raises only when it could not train at all.

Usage:
    python -m scripts.models.train_xg            # train, gate, release
    python -m scripts.models.train_xg --dry-run  # train and gate, write nothing
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.settings import DATA_DIR, MODELS_DIR, atomic_write_json, atomic_write_parquet, unique_tmp_path
from features.build import get_ml_feature_columns
from ml.calibration import _paired, apply_goal_shift, goal_shift_walk_forward, poisson_deviance
from ml.data import _is_odds_feature, impute_by_name
from ml.evaluation import MIN_GATE_TEST_MATCHES
from ml.feature_selection import (
    correlation_pruning,
    importance_based_selection,
    replay_named_columns,
    unserved_columns,
)
from ml.poisson import poisson_1x2_vec
from scripts.utils.match_timing import now_utc

log = logging.getLogger(__name__)

MODEL_FILES = {"home": "xg_home.cbm", "away": "xg_away.cbm"}
METADATA_FILE = "xg_metadata.json"
OOF_FILE = "xg_oof.parquet"
TARGETS = {"home": "home_score", "away": "away_score"}

# The floors every other release in the repo uses (the 1X2 base-rate gate,
# goal_process.SKILL_GATE, PROMOTION_BAR's z).
GATE_MIN_SKILL = 0.02
GATE_MIN_Z = 2.5
# Against the regressors on file: the candidate is held when it is worse on the
# same matches by more than chance explains. A candidate that is level ships
# (it has a matchweek more of training data).
INCUMBENT_WORSE_Z = 2.5
# A final fit that stopped at a handful of trees, or says the same number for
# every match, is not a model (the draw detector of 2026-08-25 shipped with one
# tree and P(draw) = 0.26 on every row).
MIN_FINAL_TREES = 20
MIN_PREDICTION_SPREAD = 0.05  # goals; the walk-forward predictions spread by ~0.4

# Columns filled only once a match has been played.
POST_MATCH_EXACT = {
    "home_shots_on_target",
    "away_shots_on_target",
    "home_shots_on_target_count",
    "away_shots_on_target_count",
    "home_shots_on_target_total",
    "away_shots_on_target_total",
    "home_total_shots",
    "away_total_shots",
    "home_crosses",
    "away_crosses",
    "home_red_cards",
    "away_red_cards",
    "home_saves_count",
    "away_saves_count",
    "home_saves",
    "away_saves",
    "home_corners",
    "away_corners",
    "home_offsides",
    "away_offsides",
    "home_touches",
    "away_touches",
    "home_dribbles",
    "away_dribbles",
    "home_tackles",
    "away_tackles",
    "home_interceptions",
    "away_interceptions",
    "home_fouls",
    "away_fouls",
    "home_clearances",
    "away_clearances",
    "home_blocks",
    "away_blocks",
    "home_possession",
    "away_possession",
    "home_passing_accuracy",
    "away_passing_accuracy",
    "attendance",
    "home_xg",
    "away_xg",
    "home_cards",
    "away_cards",
}


@dataclass(frozen=True)
class XGConfig:
    """The regressors' settings (what ``train_unified --mode xg_only`` ran with)."""

    top_k_features: int = 150  # importance-ranked inputs kept
    corr_threshold: float = 0.85  # of two inputs correlated above this, one is dropped
    nan_threshold: float = 0.80  # an input blank on more rows than this is not used
    n_cv_splits: int = 5  # walk-forward folds: the last N seasons
    min_train_seasons: int = 5  # seasons before the first fold
    train_val_ratio: float = 0.85  # of a fold's training rows, the share fitted on (the rest stops the fit)
    final_train_ratio: float = 0.90  # the same split for the final fit
    iterations: int = 1500
    learning_rate: float = 0.02
    depth: int = 6
    l2_leaf_reg: float = 3.0
    min_data_in_leaf: int = 20
    early_stopping: int = 150
    random_seed: int = 42


class XGTrainingUnusable(RuntimeError):
    """The frame cannot train the regressors (no file, no played rows, no fold)."""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_frame() -> pd.DataFrame:
    """The played rows of the feature frame, oldest first."""
    path = DATA_DIR / "features" / "features.parquet"
    if not path.exists():
        raise XGTrainingUnusable(f"no feature frame at {path}")
    df = pd.read_parquet(path).dropna(subset=["home_score", "away_score"])
    if df.empty:
        raise XGTrainingUnusable(f"{path} holds no played match")
    df = df.sort_values("match_date", kind="stable").reset_index(drop=True)
    log.info("Loaded %d played matches, %d columns", len(df), len(df.columns))
    return df


def discover_features(df: pd.DataFrame, nan_threshold: float = 0.80) -> list[str]:
    """Numeric inputs known before kickoff that a served fixture row carries: no
    post-match count, no price, no referee column."""
    ml_cols = get_ml_feature_columns(df)
    numeric = [c for c in ml_cols if df[c].dtype in ("float64", "float32", "int64", "int32", "int8", "uint8")]
    pre_match = [c for c in numeric if c not in POST_MATCH_EXACT]
    dropped = set(unserved_columns(pre_match))
    replayed = sorted(dropped & set(replay_named_columns()))
    if replayed:
        log.warning("Not a candidate input, served as one value and trained on another (the served replay): %s",
                    ", ".join(replayed))
    pre_match = [c for c in pre_match if c not in dropped and not _is_odds_feature(c)]
    blank_share = df[pre_match].isna().mean()
    usable = [c for c in pre_match if blank_share[c] < nan_threshold]
    log.info(
        "Inputs: %d ML-safe -> %d numeric -> %d served before kickoff -> %d usable (<%.0f%% blank)",
        len(ml_cols),
        len(numeric),
        len(pre_match),
        len(usable),
        nan_threshold * 100,
    )
    return usable


def time_series_split(df: pd.DataFrame, n_splits: int = 5, min_train: int = 5) -> list[tuple[pd.Index, pd.Index]]:
    """Walk-forward splits by season: each of the last ``n_splits`` seasons is
    tested on a fit of every season before it."""
    seasons = sorted(df["season"].unique())
    splits = []
    for i in range(min_train, len(seasons)):
        train_idx = df[df["season"].isin(seasons[:i])].index
        test_idx = df[df["season"] == seasons[i]].index
        if len(test_idx) > 0:
            splits.append((train_idx, test_idx))
    return splits[-n_splits:] if len(splits) > n_splits else splits


def prepare(cfg: XGConfig) -> dict[str, Any]:
    """Frame, selected inputs and folds. The inputs are chosen on the FIRST
    fold's training seasons only: chosen on the whole frame, the test seasons
    would have had a say in what they are predicted from."""
    df = load_frame()
    df["result"] = np.where(
        df["home_score"] > df["away_score"], "H", np.where(df["home_score"] < df["away_score"], "A", "D")
    )
    candidates = discover_features(df, nan_threshold=cfg.nan_threshold)
    df = impute_by_name(df, candidates)

    splits = time_series_split(df, n_splits=cfg.n_cv_splits, min_train=cfg.min_train_seasons)
    if not splits:
        raise XGTrainingUnusable(
            f"{df['season'].nunique()} season(s) in the frame: no season has {cfg.min_train_seasons} before it"
        )
    first_train = df.loc[splits[0][0]].copy()
    if "_season" not in first_train.columns:
        first_train["_season"] = first_train["season"]
    selected, importance = importance_based_selection(
        first_train,
        first_train["result"],
        candidates,
        top_k=cfg.top_k_features,
    )
    selected = correlation_pruning(first_train, selected, importance, threshold=cfg.corr_threshold)
    log.info(
        "Input selection on the first fold (%d matches): %d -> %d", len(first_train), len(candidates), len(selected)
    )
    return {"df": df, "X": df[selected].fillna(0), "features": selected, "splits": splits}


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------


def _fit(cfg: XGConfig, X_fit: pd.DataFrame, y_fit: pd.Series, X_stop: pd.DataFrame, y_stop: pd.Series):
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(
        iterations=cfg.iterations,
        learning_rate=cfg.learning_rate,
        depth=cfg.depth,
        l2_leaf_reg=cfg.l2_leaf_reg,
        min_data_in_leaf=cfg.min_data_in_leaf,
        early_stopping_rounds=cfg.early_stopping,
        verbose=0,
        random_seed=cfg.random_seed,
    )
    model.fit(X_fit, y_fit, eval_set=(X_stop, y_stop), verbose=False)
    return model


def walk_forward(data: dict[str, Any], cfg: XGConfig) -> pd.DataFrame:
    """One row per out-of-fold match: what the regressors said, what the average
    of the training seasons said, and what was scored."""
    df, X = data["df"], data["X"]
    parts = []
    for train_idx, test_idx in data["splits"]:
        X_train, X_test = X.loc[train_idx], X.loc[test_idx]
        n_fit = int(len(X_train) * cfg.train_val_ratio)
        fold = pd.DataFrame(
            {
                "match_id": df.loc[test_idx, "match_id"].astype(str).to_numpy(),
                "season": df.loc[test_idx, "season"].to_numpy(),
                "match_date": df.loc[test_idx, "match_date"].to_numpy(),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
            }
        )
        for side, target in TARGETS.items():
            y_train = df.loc[train_idx, target]
            model = _fit(cfg, X_train.iloc[:n_fit], y_train.iloc[:n_fit], X_train.iloc[n_fit:], y_train.iloc[n_fit:])
            fold[f"pred_{side}"] = model.predict(X_test)
            fold[f"naive_{side}"] = float(y_train.mean())
            fold[f"{side}_goals"] = df.loc[test_idx, target].to_numpy(dtype=float)
            fold[f"trees_{side}"] = int(model.tree_count_)
        log.info(
            "  fold %s: fitted on %d, tested on %d (trees %d / %d)",
            fold["season"].iloc[0],
            len(train_idx),
            len(test_idx),
            fold["trees_home"].iloc[0],
            fold["trees_away"].iloc[0],
        )
        parts.append(fold)
    return pd.concat(parts, ignore_index=True)


def match_deviance(frame: pd.DataFrame, home: str = "pred_home", away: str = "pred_away") -> np.ndarray:
    """Per match: the Poisson deviance of both sides' goals under the two
    predictions, clipped as the engine clips them."""
    return poisson_deviance(frame["home_goals"], apply_goal_shift(frame[home], 0.0)) + poisson_deviance(
        frame["away_goals"], apply_goal_shift(frame[away], 0.0)
    )


def _scores(frame: pd.DataFrame) -> dict[str, Any]:
    model, naive = match_deviance(frame), match_deviance(frame, "naive_home", "naive_away")
    diff, z = _paired(model - naive)
    return {
        "n": int(len(frame)),
        "deviance": round(float(model.mean()), 4),
        "naive_deviance": round(float(naive.mean()), 4),
        "skill": round(float(1.0 - model.mean() / naive.mean()), 4),
        "vs_naive": round(diff, 4),
        "vs_naive_z": None if z is None else round(-z, 2),  # positive = better than the average
    }


def walk_forward_summary(oof: pd.DataFrame) -> dict[str, Any]:
    """The walk-forward as numbers: per fold, pooled, the mean error, and the
    1X2 log-loss of the plain Poisson of the two predictions (what the stand-in
    and the graded ``xg`` leg are made of)."""
    folds = []
    for season, fold in oof.groupby("season", sort=True):
        folds.append(
            {
                "season": season,
                "n_train": int(fold["n_train"].iloc[0]),
                "trees_home": int(fold["trees_home"].iloc[0]),
                "trees_away": int(fold["trees_away"].iloc[0]),
                **_scores(fold),
            }
        )
    outcome = np.where(oof["home_goals"] > oof["away_goals"], 0, np.where(oof["home_goals"] == oof["away_goals"], 1, 2))
    proba = poisson_1x2_vec(apply_goal_shift(oof["pred_home"], 0.0), apply_goal_shift(oof["pred_away"], 0.0))
    one_x_two = -np.log(np.clip(proba[np.arange(len(outcome)), outcome], 1e-15, 1.0))
    return {
        **_scores(oof),
        "folds": folds,
        "mean_error_home": round(float((oof["pred_home"] - oof["home_goals"]).mean()), 4),
        "mean_error_away": round(float((oof["pred_away"] - oof["away_goals"]).mean()), 4),
        "one_x_two_log_loss": round(float(one_x_two.mean()), 4),
    }


def fit_final(data: dict[str, Any], cfg: XGConfig) -> dict[str, Any]:
    """The models that would be released: fitted on the oldest
    ``final_train_ratio`` of the rows, stopped on the newest."""
    df, X = data["df"], data["X"]
    n_fit = int(len(X) * cfg.final_train_ratio)
    out: dict[str, Any] = {"models": {}, "stop_rows": int(len(X) - n_fit)}
    for side, target in TARGETS.items():
        y = df[target]
        model = _fit(cfg, X.iloc[:n_fit], y.iloc[:n_fit], X.iloc[n_fit:], y.iloc[n_fit:])
        said = model.predict(X.iloc[n_fit:])
        out["models"][side] = model
        out[f"trees_{side}"] = int(model.tree_count_)
        out[f"spread_{side}"] = round(float(np.std(said)), 4)
    return out


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def load_incumbent_oof(model_dir: Path) -> pd.DataFrame | None:
    """The out-of-fold predictions OF the regressors on file, or None (no
    regressors, regressors released before the file existed, or a file of
    another training).

    The file carries the ``trained_at`` of the release that wrote it and is
    handed back only when the metadata on file says the same. Until 2026-12-06
    it carried no stamp and was believed whenever the model files existed: a
    rollback to a hand-named folder (which removes nothing) put older
    regressors beside the newer ones' out-of-fold numbers, and both readers
    took them for the restored models' own: the next release gate compared its
    candidate with a model not on file, and the goal-timing gate simulated one
    set of regressors under the stamp of another.
    """
    path = model_dir / OOF_FILE
    if not path.exists() or not all((model_dir / name).exists() for name in MODEL_FILES.values()):
        return None
    try:
        frame = pd.read_parquet(path)
        frame = frame[["match_id", "pred_home", "pred_away", *(["trained_at"] if "trained_at" in frame.columns else [])]]
        in_use = json.loads((model_dir / METADATA_FILE).read_text()).get("trained_at")
    except (OSError, ValueError, KeyError, AttributeError) as e:
        log.warning(
            "The out-of-fold predictions on file could not be read (%s): the candidate is not compared with the incumbent",
            e,
        )
        return None
    stamps = set(frame["trained_at"].dropna().astype(str)) if "trained_at" in frame.columns else set()
    if not in_use or stamps != {str(in_use)}:
        log.warning(
            "The out-of-fold predictions on file are not of the regressors in use (file: %s; regressors: %s): not used",
            ", ".join(sorted(stamps)) or "no stamp",
            in_use or "no stamp",
        )
        return None
    return frame[["match_id", "pred_home", "pred_away"]].assign(match_id=frame["match_id"].astype(str))


def evaluate_gate(
    oof: pd.DataFrame, incumbent_oof: pd.DataFrame | None, final: dict[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    """(reasons the candidate is held, what was measured). No reason = release."""
    rejections: list[str] = []
    info: dict[str, Any] = {"min_skill": GATE_MIN_SKILL, "min_z": GATE_MIN_Z}

    gate_rows = oof[oof["n_test"] >= MIN_GATE_TEST_MATCHES]
    if gate_rows.empty:
        info["baseline"] = None
        rejections.append(f"no walk-forward fold has {MIN_GATE_TEST_MATCHES} matches: nothing to release a model on")
    else:
        base = _scores(gate_rows)
        info["baseline"] = {**base, "folds": int(gate_rows["season"].nunique())}
        if base["skill"] < GATE_MIN_SKILL:
            rejections.append(
                f"skill over the training seasons' average {base['skill']:.4f} < {GATE_MIN_SKILL} "
                f"(deviance {base['deviance']:.4f} v {base['naive_deviance']:.4f} on the same {base['n']} matches)"
            )
        if base["vs_naive_z"] is None or base["vs_naive_z"] < GATE_MIN_Z:
            rejections.append(
                f"not told apart from the training seasons' average: paired z {base['vs_naive_z']} < {GATE_MIN_Z} "
                f"on {base['n']} matches"
            )

    if incumbent_oof is None:
        info["vs_incumbent"] = {
            "compared": False,
            "note": "no out-of-fold predictions on file for the regressors in use",
        }
    else:
        shared = oof.merge(incumbent_oof, on="match_id", suffixes=("", "_inc"))
        if len(shared) < MIN_GATE_TEST_MATCHES:
            info["vs_incumbent"] = {
                "compared": False,
                "n": int(len(shared)),
                "note": f"under {MIN_GATE_TEST_MATCHES} matches with both predictions",
            }
        else:
            candidate = match_deviance(shared)
            incumbent = match_deviance(shared, "pred_home_inc", "pred_away_inc")
            diff, z = _paired(candidate - incumbent)
            info["vs_incumbent"] = {
                "compared": True,
                "n": int(len(shared)),
                "candidate_deviance": round(float(candidate.mean()), 4),
                "incumbent_deviance": round(float(incumbent.mean()), 4),
                "candidate_vs_incumbent": round(diff, 4),
                "candidate_vs_incumbent_z": None if z is None else round(z, 2),  # positive = candidate worse
                "held_at_z": INCUMBENT_WORSE_Z,
            }
            if z is not None and z >= INCUMBENT_WORSE_Z:
                rejections.append(
                    f"worse than the regressors on file on the same {len(shared)} out-of-fold matches "
                    f"(deviance {candidate.mean():.4f} v {incumbent.mean():.4f}, paired z {z:+.2f})"
                )

    info["final_fit"] = {k: v for k, v in final.items() if k != "models"}
    for side in TARGETS:
        if final[f"trees_{side}"] < MIN_FINAL_TREES:
            rejections.append(f"the final {side} fit stopped at {final[f'trees_{side}']} trees (< {MIN_FINAL_TREES})")
        if final[f"spread_{side}"] < MIN_PREDICTION_SPREAD:
            rejections.append(
                f"the final {side} fit says nearly the same for every match "
                f"(spread {final[f'spread_{side}']:.3f} goals < {MIN_PREDICTION_SPREAD})"
            )
    info["passed"] = not rejections
    info["rejections"] = list(rejections)
    return rejections, info


# ---------------------------------------------------------------------------
# Release
# ---------------------------------------------------------------------------


def release(final: dict[str, Any], metadata: dict[str, Any], oof: pd.DataFrame, model_dir: Path) -> None:
    """Both regressors, their out-of-fold predictions and their metadata.

    Every file is written beside its place first; then the four are renamed
    into place one after the other, the two models first. A crash before the
    renames leaves the old set. Until 2026-12-06 the out-of-fold file and the
    metadata were moved into place BEFORE the models: a crash in between left
    the old regressors beside the new ones' corrections and beside out-of-fold
    predictions the next gate would have scored its candidate against, of a
    model that was never released."""
    model_dir.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[Path, Path]] = []
    try:
        for side, name in MODEL_FILES.items():
            tmp = unique_tmp_path(model_dir / name)
            staged.append((tmp, model_dir / name))
            final["models"][side].save_model(str(tmp), format="cbm")
        tmp = unique_tmp_path(model_dir / OOF_FILE)
        staged.append((tmp, model_dir / OOF_FILE))
        # stamped with the release it belongs to: load_incumbent_oof hands the
        # file back only beside the metadata that says the same
        atomic_write_parquet(tmp, oof.assign(trained_at=str(metadata["trained_at"])), index=False)
        tmp = unique_tmp_path(model_dir / METADATA_FILE)
        staged.append((tmp, model_dir / METADATA_FILE))
        atomic_write_json(tmp, metadata, indent=2)
        for tmp, dest in staged:
            os.replace(tmp, dest)
    finally:
        for tmp, _ in staged:
            if tmp.exists():
                tmp.unlink()


def train_xg(dry_run: bool = False, model_dir: Path | None = None, cfg: XGConfig | None = None) -> dict[str, Any]:
    """Train, gate and (unless held or ``dry_run``) release the xG regressors.

    Returns ``{"model": "xg", "promoted", "held", "reason", "gate",
    "walk_forward", "calibration"}``. ``held`` is the gate's refusal: the files
    on disk are untouched and ``reason`` says why.
    """
    cfg = cfg or XGConfig()
    model_dir = Path(model_dir) if model_dir else MODELS_DIR / "universal"

    data = prepare(cfg)
    log.info("Walk-forward over %d folds, %d inputs", len(data["splits"]), len(data["features"]))
    oof = walk_forward(data, cfg)
    summary = walk_forward_summary(oof)
    log.info(
        "Walk-forward: deviance %.4f v the seasons' average %.4f on %d matches (skill %+.4f, z %s); mean error home %+.3f, away %+.3f",
        summary["deviance"],
        summary["naive_deviance"],
        summary["n"],
        summary["skill"],
        summary["vs_naive_z"],
        summary["mean_error_home"],
        summary["mean_error_away"],
    )

    final = fit_final(data, cfg)
    rejections, gate = evaluate_gate(oof, load_incumbent_oof(model_dir), final)

    calibration = goal_shift_walk_forward(
        [
            {
                "pred_home": fold["pred_home"].to_numpy(),
                "pred_away": fold["pred_away"].to_numpy(),
                "home_goals": fold["home_goals"].to_numpy(),
                "away_goals": fold["away_goals"].to_numpy(),
            }
            for _, fold in oof.groupby("season", sort=True)
        ]
    )
    log.info("Goal shift %s: %s", calibration["shift"], calibration["reason"])

    report: dict[str, Any] = {
        "model": "xg",
        "promoted": False,
        "held": bool(rejections),
        "dry_run": dry_run,
        "gate": gate,
        "walk_forward": summary,
        "calibration": calibration,
        "timestamp": now_utc().isoformat(),
    }
    if rejections:
        report["reason"] = "; ".join(rejections)
        log.error("xG regressors HELD by the release gate: the files on disk are untouched")
        for line in rejections:
            log.error("  - %s", line)
        return report

    versus = gate["vs_incumbent"]
    report["reason"] = (
        f"skill {gate['baseline']['skill']:+.4f} over the training seasons' average (z {gate['baseline']['vs_naive_z']})"
        + (
            f"; level with the regressors on file (z {versus['candidate_vs_incumbent_z']})"
            if versus.get("compared")
            else ""
        )
    )
    if dry_run:
        log.info("DRY RUN: the gate passes (%s); nothing written", report["reason"])
        return report

    df = data["df"]
    metadata = {
        "model": "xg_regressors",
        "trained_at": report["timestamp"],
        "trained_through": str(pd.Timestamp(df["match_date"].max()).date()),
        "n_matches": int(len(df)),
        "feature_names": data["features"],
        "n_features": len(data["features"]),
        "config": asdict(cfg),
        "walk_forward": summary,
        "gate": gate,
        "calibration": calibration,
    }
    release(final, metadata, oof, model_dir)
    report["promoted"] = True
    log.info("xG regressors released to %s (%s)", model_dir, report["reason"])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train, gate and release the xG regressors")
    parser.add_argument("--dry-run", action="store_true", help="train and gate; write nothing")
    parser.add_argument("--model-dir", default=None, help="write the models here instead of data/models/universal")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    report = train_xg(dry_run=args.dry_run, model_dir=Path(args.model_dir) if args.model_dir else None)
    print(json.dumps({k: report[k] for k in ("promoted", "held", "reason")}, indent=2))
    return 0  # a held candidate is a verdict, not a failure


if __name__ == "__main__":
    sys.exit(main())
