#!/usr/bin/env python3
"""Automated model retraining triggered by matchweek completion.

Runs after the last match of each Serie A matchweek is played and settled.
Auto-detects: quick retrain normally, full Optuna retrain on last week of month.

Modes:
  (default)   Auto: quick or full based on calendar
  --quick     Force quick retrain (~15-20 min)
  --full      Force full Optuna retrain (~2-3 hours)
  --check     Just check if a matchweek completed — don't retrain
  --dry-run   Train + compare, but promote nothing and stamp no state.
              NOT read-only: it still rebuilds features_*.parquet and trains
              real models, so it costs the same time as the real run. What it
              guarantees is that production models and the retrain gate are
              left exactly as they were.

Safety:
  - Archives current models before promoting new ones
  - Compares new vs old on walk-forward CV log_loss
  - Only promotes if new model's log_loss is within tolerance
  - Tracks metrics history for trend analysis
  - Sends macOS notification on success/failure

Usage:
    python -m scripts.pipeline.weekly_retrain              # Auto (triggered by settlement)
    python -m scripts.pipeline.weekly_retrain --check      # Check if matchweek done
    python -m scripts.pipeline.weekly_retrain --quick      # Force quick retrain
    python -m scripts.pipeline.weekly_retrain --full       # Force full retrain
    python -m scripts.pipeline.weekly_retrain --dry-run    # Compare only, don't promote
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.utils.match_timing import now_local, now_utc

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import MODELS_DIR, atomic_write_json, latest_season_with_results
from ml.evaluation import MIN_GATE_TEST_MATCHES
from storage.paths import features_path

log = logging.getLogger("weekly_retrain")

DATA_DIR = PROJECT_ROOT / "data"
PARSED_DIR = DATA_DIR / "parsed"
METRICS_HISTORY = DATA_DIR / "models" / "retrain_history.jsonl"
RETRAIN_STATE = DATA_DIR / "models" / "retrain_state.json"
ARCHIVE_DIR = MODELS_DIR / "universal" / "archive"

MATCHES_PER_MATCHWEEK = 10  # Serie A: 20 teams = 10 matches per round


# ---------------------------------------------------------------------------
# Matchweek completion detection
# ---------------------------------------------------------------------------

def _load_retrain_state() -> dict:
    """Load state tracking which matchweek we last retrained on."""
    if RETRAIN_STATE.exists():
        try:
            with open(RETRAIN_STATE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_retrain_state(state: dict):
    """Save retrain state."""
    RETRAIN_STATE.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(RETRAIN_STATE, state, indent=2)


def _last_retrained_for_season(state: dict, season: str) -> int:
    """Matchweeks already retrained *within this season*.

    The raw counter is meaningless across a season boundary. It keeps climbing
    (it stood at 67 on 2026-05-25) while ``completed_matchweeks`` restarts at 1
    every August, so comparing them directly leaves ``needs_retrain`` false for
    an entire season — silently, exit 0, logging "already retrained". A Serie A
    season never reaches 67, so nothing would have re-opened it.

    ``get_matchweek_status`` already derives the season rather than writing it
    down, for exactly this reason; the persisted state simply never got the same
    treatment. State written before this field existed carries no season, which
    by definition means it belongs to an earlier one.
    """
    if state.get("last_retrained_season") != season:
        return 0
    return int(state.get("last_retrained_matchweek", 0))


def get_matchweek_status() -> dict:
    """Check current matchweek completion status.

    Uses total match count to determine completed matchweeks, because
    Serie A rescheduled/postponed matches can get assigned to different
    matchweek numbers by the parser (e.g. MW 27 may show only 2 matches
    while its postponed games appear under MW 28/29).

    290 total matches = 29 complete matchweeks (10 matches each, 20 teams).

    Returns dict with:
        completed_matchweeks: int — how many full matchweeks are done
        total_matches: int — matches played this season
        last_match_date: str — date of most recent match
        last_retrained_matchweek: int — what we already retrained on
        needs_retrain: bool — new matchweek complete AND not yet retrained
    """
    try:
        import pandas as pd
        matches_path = PARSED_DIR / "matches.parquet"
        if not matches_path.exists():
            return {"error": "matches.parquet not found"}

        df = pd.read_parquet(matches_path)
        # The season to retrain on is the latest one with PLAYED matches, not the
        # calendar season: between the August rollover and matchweek 1 the
        # calendar season has no results, and a hardcoded season keeps happily
        # retraining on a finished one while reporting success. Both look
        # identical from outside, which is why this is derived, not written down.
        season = latest_season_with_results(df)
        if season is None:
            return {"error": "no played matches in matches.parquet"}
        current_season = df[df["season"] == season]
        if current_season.empty:
            return {"error": f"No {season} season data"}

        # Total matches with scores = reliable matchweek count
        has_score = current_season["home_score"].notna()
        total_matches = int(has_score.sum())
        completed_mws = total_matches // MATCHES_PER_MATCHWEEK
        remainder = total_matches % MATCHES_PER_MATCHWEEK

        last_date = str(current_season["match_date"].max())[:10]
        days_since_last = (now_utc() - pd.Timestamp(last_date, tz='UTC')).days

        # Check if we already retrained for this matchweek count
        state = _load_retrain_state()
        last_retrained_mw = _last_retrained_for_season(state, season)

        needs_retrain = completed_mws > last_retrained_mw

        return {
            "season": season,
            "completed_matchweeks": completed_mws,
            "current_matchweek": completed_mws,  # alias for display
            "total_matches": total_matches,
            "matches_in_progress": remainder,
            "last_match_date": last_date,
            "days_since_last_match": days_since_last,
            "last_retrained_matchweek": last_retrained_mw,
            "needs_retrain": needs_retrain,
        }

    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _notify(message: str, title: str = "Serie A Retrain"):
    """Send notification via all configured channels (macOS + Telegram)."""
    from scripts.pipeline.notify import notify as _unified_notify

    # Infer level from title keywords
    title_lower = title.lower()
    if "fail" in title_lower or "reject" in title_lower:
        level = "error"
    elif "success" in title_lower:
        level = "success"
    elif "skip" in title_lower:
        level = "warning"
    else:
        level = "info"

    _unified_notify(message, title=title, level=level)


def _refresh_predictions():
    """Re-run predictions for upcoming matches using the freshly trained model.

    This is critical: after retraining, the predictions for the next matchweek
    must be regenerated so they use the new model, not the old one.
    """
    log.info("Refreshing predictions with new model...")
    try:
        from scripts.prediction.ensemble_prediction_engine import run_ensemble_predictions
        result = run_ensemble_predictions(use_ensemble=True)
        n = result.get("n_predictions", 0)
        log.info("Predictions refreshed: %d matches predicted with new model", n)
        return True
    except Exception as e:
        log.error("Prediction refresh failed: %s", e)
        # Non-fatal — the morning pipeline run will catch this
        return False


def _refresh_goal_predictions() -> bool:
    """Regenerate goal_predictions.json — the file scan_ou_market prices.

    The engine refresh above rewrites predictions.json only; goal_predictions.json
    is pipeline Step 19's output. Without this, a promoted O/U classifier serves
    the betting layer only after the next morning pipeline.
    """
    try:
        from scripts.models.over_under_model import refresh_from_predictions
        n = refresh_from_predictions()
        log.info("goal_predictions.json refreshed: %d matches", n)
        return True
    except Exception as e:
        log.error("goal_predictions refresh failed: %s", e)
        return False


def _load_current_cv_metrics() -> dict | None:
    """Load CV results from current production ensemble."""
    cv_path = MODELS_DIR / "universal" / "ensemble" / "cv_results.json"
    if not cv_path.exists():
        return None
    try:
        with open(cv_path) as f:
            folds = json.load(f)
        if not folds:
            return None

        # Recompute the baseline on the CURRENT measurement basis. This number
        # is about to be subtracted from a freshly-trained one, and a stored
        # file can predate the min_test_matches guard — in which case it still
        # contains a fold of a dozen matches from the start of a season, while
        # the new run no longer generates one. Averaging the two differently
        # reports a change of basis as a change of model quality: on the real
        # 2026-08-25 Serie A folds that phantom is 0.9756 -> 0.9640, a 0.0116
        # "improvement" nobody earned (debugging.md #9). Folds carry n_test, so
        # the honest fix is to drop the same folds the trainers now drop rather
        # than to warn about the mismatch. Legacy files without n_test are read
        # as-is; there is nothing better to do with them.
        usable = [f for f in folds if f.get("n_test", MIN_GATE_TEST_MATCHES) >= MIN_GATE_TEST_MATCHES]
        if not usable:
            log.warning(
                "Every stored CV fold is under %d test matches — using them all as "
                "the promotion baseline, which cannot support a comparison.",
                MIN_GATE_TEST_MATCHES,
            )
            usable = folds
        elif len(usable) != len(folds):
            log.info(
                "Promotion baseline: ignoring %d stored fold(s) under %d test "
                "matches so the comparison shares the new run's basis.",
                len(folds) - len(usable), MIN_GATE_TEST_MATCHES,
            )

        keys = ["ensemble_accuracy", "ensemble_log_loss", "ensemble_brier",
                "ensemble_rps", "ensemble_ece", "ensemble_kelly_roi"]
        avgs = {}
        for k in keys:
            vals = [f[k] for f in usable if k in f]
            avgs[k] = sum(vals) / len(vals) if vals else None
        return avgs
    except Exception as e:
        log.warning("Failed to load current CV metrics: %s", e)
        return None


def _load_tuned_params() -> dict | None:
    """Load previously tuned hyperparameters from training report."""
    report_path = MODELS_DIR / "universal" / "training_report.json"
    if not report_path.exists():
        return None
    try:
        with open(report_path) as f:
            report = json.load(f)
        return report.get("tuned_params")
    except Exception:
        return None


def _load_selected_features() -> list[str] | None:
    """Load previously selected feature names from training report."""
    report_path = MODELS_DIR / "universal" / "training_report.json"
    if not report_path.exists():
        return None
    try:
        with open(report_path) as f:
            report = json.load(f)
        return report.get("selected_features")
    except Exception:
        return None


def _archive_current_models():
    """Copy current production models to timestamped archive."""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    ts = now_local().strftime("%Y%m%dT%H%M%S")
    archive_path = ARCHIVE_DIR / ts

    src = MODELS_DIR / "universal"
    if not src.exists():
        log.warning("No current models to archive")
        return None

    # Copy model files (not the archive dir itself)
    archive_path.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name == "archive" or item.name == "challenger":
            continue
        if item.is_file():
            shutil.copy2(item, archive_path / item.name)
        elif item.is_dir() and item.name == "ensemble":
            shutil.copytree(item, archive_path / "ensemble", dirs_exist_ok=True)

    log.info("Archived current models to %s", archive_path)

    # Keep only the most recent archive (last known-good rollback model).
    # If a retrain goes bad, fix features and retrain — don't preserve old
    # artifacts as crutches.
    archives = sorted(ARCHIVE_DIR.iterdir())
    while len(archives) > 1:
        old = archives.pop(0)
        if old.is_dir():
            shutil.rmtree(old)
            log.info("Removed old archive: %s", old.name)

    return archive_path


def _append_metrics_history(entry: dict):
    """Append a retrain result to the JSONL history."""
    METRICS_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_HISTORY, "a") as f:
        f.write(json.dumps(entry) + "\n")


def _retrain_ou_classifiers(dry_run: bool = False) -> dict:
    """Retrain the O/U binary classifiers for the active lines (1.5, 2.5).

    These are the models behind the ONLY enabled betting markets (O/U Over,
    Alt O/U) and they are self-gated: the trainer scores each candidate against
    the incumbent on a shared holdout, sends a refused candidate to
    over_under/candidate/ and never overwrites _latest on a loss. So this runs
    with the other auxiliary models, NOT inside the ensemble's promote branch —
    until 2026-09-05 an ensemble held "within tolerance" froze the money model
    along with it, and a promoted ensemble refreshed predictions BEFORE the O/U
    retrain had even run.

    Returns the auxiliary-model contract: ``{"model": "over_under", "promoted":
    <any line promoted>, "lines": {line: "promoted" | "held" | "would_promote" |
    "would_hold"}}`` plus ``"error"`` on failure. A dry run trains and gates but
    writes only to candidate/.
    """
    labels = {
        "promoted": "PROMOTED",
        "held": "HELD (latest untouched)",
        "would_promote": "DRY RUN — would promote",
        "would_hold": "DRY RUN — would hold",
    }
    result: dict = {"model": "over_under", "promoted": False, "lines": {}}
    try:
        from scripts.models.train_over_under import train_over_under
        log.info("Retraining O/U classifiers (lines 1.5, 2.5)%s...",
                 " [DRY RUN]" if dry_run else "")
        report = train_over_under(lines=[1.5, 2.5], top_k=60, n_tune_trials=0,
                                  dry_run=dry_run)
        for line, info in report.get("lines", {}).items():
            cv = info.get("cv_metrics", {})
            promoted = bool(info.get("promoted"))
            if dry_run:
                verdict = "would_promote" if info.get("would_promote") else "would_hold"
            else:
                verdict = "promoted" if promoted else "held"
            result["lines"][line] = verdict
            result["promoted"] = result["promoted"] or promoted
            log.info(
                "  O/U %s: %s — %s | CV acc=%.3f brier=%.4f ll=%.4f",
                line, labels[verdict], info.get("promotion_reason", "?"),
                cv.get("overall_accuracy", 0),
                cv.get("overall_brier", 0),
                cv.get("overall_log_loss", 0),
            )
            entry = {
                "model": f"ou_{line}",
                "mode": f"ou_{line}",          # shown in `seriea ml retrain-history`
                "timestamp": report.get("timestamp"),
                "promoted": promoted,
                "reason": info.get("promotion_reason"),
                "comparison": info.get("promotion_reason"),
                "holdout": info.get("holdout"),
                "cv_log_loss": cv.get("overall_log_loss"),
                "cv_calibration_gap": cv.get("overall_calibration_gap"),
            }
            if dry_run:
                entry["dry_run"] = True
            _append_metrics_history(entry)
    except Exception as e:
        log.error("O/U classifier retrain failed: %s", e)
        result["error"] = str(e)
    return result


# ---------------------------------------------------------------------------
# Auxiliary model retraining (catboost_no_odds + xG regressors)
# ---------------------------------------------------------------------------

def retrain_no_odds(dry_run: bool = False) -> dict:
    """Retrain catboost_no_odds.cbm using the existing feature set.

    This is the PRIMARY production model (60.5% ensemble weight).
    Uses the dedicated retrain script which validates against rejection thresholds.
    """
    result = {"model": "catboost_no_odds", "promoted": False}
    log.info("Retraining catboost_no_odds...")

    try:
        cmd = [
            sys.executable, "-m", "scripts.models.retrain_no_odds_catboost",
            "--walkforward-final",
            "--n-seeds", "3",
            "--fit-calibrator",
        ]
        if dry_run:
            cmd.append("--dry-run")

        proc = subprocess.run(
            cmd, cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=2400,
        )
        result["returncode"] = proc.returncode
        if proc.returncode == 0:
            result["promoted"] = True
            log.info("catboost_no_odds retrained successfully")
        else:
            log.warning("catboost_no_odds retrain failed: %s", proc.stderr[-500:] if proc.stderr else "unknown")
            result["error"] = proc.stderr[-300:] if proc.stderr else "exit code non-zero"

    except subprocess.TimeoutExpired:
        log.error("catboost_no_odds retrain timed out (40 min)")
        result["error"] = "timeout"
    except Exception as e:
        log.error("catboost_no_odds retrain error: %s", e)
        result["error"] = str(e)

    return result


def retrain_draw_detector(dry_run: bool = False) -> dict:
    """Retrain draw_detector.cbm + calibrator + ablation test."""
    result = {"model": "draw_detector", "promoted": False}
    log.info("Retraining draw detector...")

    try:
        cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "models" / "retrain_draw_detector.py")]
        if dry_run:
            cmd.append("--dry-run")

        proc = subprocess.run(
            cmd, cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=600,
        )
        result["returncode"] = proc.returncode
        if proc.returncode == 0:
            result["promoted"] = True
            log.info("draw_detector retrained successfully")
        else:
            log.warning("draw_detector retrain issue: %s", proc.stderr[-500:] if proc.stderr else "unknown")
            result["error"] = proc.stderr[-300:] if proc.stderr else "exit code non-zero"

    except subprocess.TimeoutExpired:
        log.error("draw_detector retrain timed out (10 min)")
        result["error"] = "timeout"
    except Exception as e:
        log.error("draw_detector retrain error: %s", e)
        result["error"] = str(e)

    return result


def retrain_xg_models(dry_run: bool = False) -> dict:
    """Retrain xg_home.cbm and xg_away.cbm (xG regressors for Poisson predictions).

    Uses train_unified.py in xg_only mode.
    """
    result = {"model": "xg_home/xg_away", "promoted": False}
    log.info("Retraining xG models (xg_home + xg_away)...")

    try:
        # --exclude-odds: the regressors fed the bookmaker's 1X2 prices until
        # 2026-12-05 (odds_B365H/D/A among their 137 inputs). An upcoming fixture
        # has no price in the feature row until the odds are fetched, so the leg
        # answered ~1.1 v ~1.3 for every match (Inter at home to Torino: 28% to
        # win); and with the price it only restated the market leg. Walk-forward
        # accuracy without them is unchanged (54.5%).
        cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "models" / "train_unified.py"),
               "--mode", "xg_only", "--exclude-odds"]
        if dry_run:
            cmd.append("--dry-run")

        proc = subprocess.run(
            cmd, cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=600,
        )
        result["returncode"] = proc.returncode
        if proc.returncode == 0:
            result["promoted"] = True
            log.info("xG models retrained successfully")
        else:
            log.warning("xG retrain failed: %s", proc.stderr[-500:] if proc.stderr else "unknown")
            result["error"] = proc.stderr[-300:] if proc.stderr else "exit code non-zero"

    except subprocess.TimeoutExpired:
        log.error("xG retrain timed out (10 min)")
        result["error"] = "timeout"
    except Exception as e:
        log.error("xG retrain error: %s", e)
        result["error"] = str(e)

    return result


# ---------------------------------------------------------------------------
# Feature rebuild
# ---------------------------------------------------------------------------

def rebuild_features() -> bool:
    """Rebuild features.parquet from latest parsed data."""
    log.info("Rebuilding features...")
    t0 = time.time()
    try:
        from features.build import build_features
        build_features()
        elapsed = time.time() - t0
        log.info("Features rebuilt in %.1f seconds", elapsed)
        return True
    except Exception as e:
        log.error("Feature rebuild failed: %s", e)
        return False


# ---------------------------------------------------------------------------
# Quick retrain: reuse hyperparams + features, retrain + ensemble
# ---------------------------------------------------------------------------

def quick_retrain(dry_run: bool = False) -> dict:
    """Retrain models with existing hyperparams and feature set.

    Steps:
        1. Rebuild features.parquet
        2. Load tuned hyperparams and selected features from last train_optimized
        3. Train universal models with those params
        4. Rebuild ensemble with walk-forward CV
        5. Compare new vs current CV metrics
        6. Promote if not worse (log_loss within tolerance)
    """
    result = {
        "mode": "quick",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "promoted": False,
    }

    # Step 1: Rebuild features
    if not rebuild_features():
        result["error"] = "Feature rebuild failed"
        _notify("Feature rebuild failed", "Retrain FAILED")
        _append_metrics_history(result)
        return result

    # Step 2: Load existing params and features
    tuned_params = _load_tuned_params()
    selected_features = _load_selected_features()

    if not tuned_params:
        log.warning("No tuned params found — falling back to full retrain")
        return full_retrain(dry_run=dry_run)

    if not selected_features:
        log.warning("No selected features found — falling back to full retrain")
        return full_retrain(dry_run=dry_run)

    log.info("Using %d tuned features and existing hyperparams", len(selected_features))

    # Step 3: Load current metrics for comparison
    current_metrics = _load_current_cv_metrics()
    if current_metrics:
        log.info(
            "Current model: acc=%.4f  ll=%.4f  brier=%.4f",
            current_metrics.get("ensemble_accuracy", 0),
            current_metrics.get("ensemble_log_loss", 0),
            current_metrics.get("ensemble_brier", 0),
        )
    result["current_metrics"] = current_metrics

    # Step 4: Train + ensemble with existing params
    log.info("Training models with existing hyperparams...")
    t0 = time.time()

    try:
        from ml.data import DataLoader
        from ml.ensemble import WeightedAverageEnsemble, evaluate_ensemble_cv
        from ml.training import train_universal

        # Load data (respects min_train_season=2017-2018 from ValidationConfig)
        log.info("Loading data...")
        fp = str(features_path())
        loader = DataLoader(fp)
        X, y, _ = loader.get_universal_dataset()

        # Filter to selected features + meta
        keep = [c for c in selected_features if c in X.columns]
        meta = [c for c in X.columns if c.startswith("_")]
        X = X[keep + [c for c in meta if c not in keep]]
        log.info("Data: %d rows, %d features", len(X), len(keep))

        # Train individual models with tuned params + selected features
        train_results = train_universal(
            validate=True,
            params=tuned_params,
            feature_names_override=keep,
        )

        # Build ensemble on the same filtered dataset
        log.info("Building ensemble...")
        ens = WeightedAverageEnsemble(model_configs=tuned_params)
        ens.fit(X, y, feature_names=keep)

        # Evaluate ensemble
        cv_results = evaluate_ensemble_cv(
            X, y, keep, model_configs=tuned_params,
        )

        elapsed = time.time() - t0
        log.info("Training completed in %.1f seconds", elapsed)
        result["training_time_seconds"] = round(elapsed, 1)

    except Exception as e:
        log.error("Training failed: %s", e)
        result["error"] = str(e)
        _notify(f"Training failed: {e}", "Retrain FAILED")
        _append_metrics_history(result)
        return result

    # Step 5: Extract new metrics
    if isinstance(cv_results, pd.DataFrame) and not cv_results.empty:
        new_metrics = {
            "ensemble_accuracy": cv_results["ensemble_accuracy"].mean(),
            "ensemble_log_loss": cv_results["ensemble_log_loss"].mean(),
            "ensemble_brier": cv_results["ensemble_brier"].mean(),
        }
        for k in ["ensemble_rps", "ensemble_ece", "ensemble_kelly_roi"]:
            if k in cv_results.columns:
                new_metrics[k] = cv_results[k].mean()
    else:
        new_metrics = {}
        log.warning("No CV results from ensemble evaluation")

    result["new_metrics"] = new_metrics
    log.info(
        "New model: acc=%.4f  ll=%.4f  brier=%.4f",
        new_metrics.get("ensemble_accuracy", 0),
        new_metrics.get("ensemble_log_loss", 0),
        new_metrics.get("ensemble_brier", 0),
    )

    # Step 6: Compare and decide
    TOLERANCE = 0.02  # Allow up to 0.02 worse log_loss
    promote = True
    reason = "no current model to compare"

    if current_metrics and new_metrics:
        old_ll = current_metrics.get("ensemble_log_loss", 999)
        new_ll = new_metrics.get("ensemble_log_loss", 999)
        diff = new_ll - old_ll

        if diff > TOLERANCE:
            promote = False
            reason = f"new model worse by {diff:.4f} log_loss (tolerance: {TOLERANCE})"
        elif diff < -0.005:
            reason = f"new model BETTER by {abs(diff):.4f} log_loss"
        else:
            reason = f"new model within tolerance (diff: {diff:+.4f})"

    result["comparison"] = reason
    log.info("Decision: %s", reason)

    if dry_run:
        log.info("DRY RUN — skipping promotion")
        result["promoted"] = False
        result["dry_run"] = True
        _append_metrics_history(result)
        return result

    if promote:
        log.info("Promoting new models...")
        archive_path = _archive_current_models()
        result["archive_path"] = str(archive_path) if archive_path else None

        # Save ensemble (overwrites _latest files)
        try:
            ens.save("universal")

            # Save CV results
            cv_path = MODELS_DIR / "universal" / "ensemble" / "cv_results.json"
            if isinstance(cv_results, pd.DataFrame):
                cv_results.to_json(cv_path, orient="records", indent=2)

            result["promoted"] = True

            # The O/U classifiers and the prediction refresh are NOT here: the
            # caller runs them after every retrain step, promoted or not
            # (_retrain_auxiliary_models / _refresh_after_retrain).
            log.info("Quick retrain complete. LL: %.4f (%s)", new_metrics.get('ensemble_log_loss', 0), reason)
            try:
                from scripts.pipeline.notify import notify_retrain
                notify_retrain(
                    mode="quick",
                    matchweek=result.get("matchweek", 0),
                    promoted=True,
                    old_ll=current_metrics.get("ensemble_log_loss", 0) if current_metrics else 0,
                    new_ll=new_metrics.get("ensemble_log_loss", 0),
                    reason=reason,
                )
            except Exception:
                _notify("Quick retrain complete. Ensemble promoted.", "Retrain SUCCESS")

        except Exception as e:
            log.error("Model promotion failed: %s", e)
            result["error"] = f"Promotion failed: {e}"
            _notify(f"Promotion failed: {e}", "Retrain FAILED")
    else:
        # Partially true here, unlike in full_retrain, and worth being precise
        # about: ens.save("universal") above IS withheld, so the ensemble stays
        # as it was. But train_universal already overwrote
        # universal/{catboost,lightgbm,xgboost}_latest.* before this gate ran.
        # On the scheduled path auto_retrain archives universal/ beforehand, so
        # rollback() can restore them; invoked directly, there is no archive.
        log.warning(
            "NOT promoting the ensemble — %s. The individual universal/*_latest "
            "models were already overwritten during training; rollback() restores "
            "them from the pre-retrain archive.",
            reason,
        )
        _notify(f"Retrain skipped: {reason}", "Retrain SKIPPED")

    _append_metrics_history(result)
    return result


# ---------------------------------------------------------------------------
# Full retrain: Optuna + feature selection + ensemble
# ---------------------------------------------------------------------------

def full_retrain(dry_run: bool = False) -> dict:
    """Full optimized retrain with Optuna tuning and feature re-selection.

    NOT a deployment gate, despite the shape of the code below. train_optimized()
    writes each league's models to *_latest as it goes (ml/training.py ->
    save_model -> ml/persistence.py:43), so by the time the comparison runs the
    new models are ALREADY SERVING. A failed comparison skips the O/U retrain and
    the prediction refresh and warns; it cannot un-deploy anything. Archival is
    done by the caller (the dispatcher), not here.

    The comparison also covers only the LAST league in ACTIVE_LEAGUES — see the
    caveat at the new_metrics read below.
    """
    result = {
        "mode": "full",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "promoted": False,
    }

    # Rebuild features first
    if not rebuild_features():
        result["error"] = "Feature rebuild failed"
        _notify("Feature rebuild failed", "Full Retrain FAILED")
        _append_metrics_history(result)
        return result

    # Load current metrics for comparison
    current_metrics = _load_current_cv_metrics()
    result["current_metrics"] = current_metrics

    log.info("Starting full optimized training (this will take 2-3 hours)...")
    t0 = time.time()

    try:
        # Train both leagues with all improvements (exclude_odds, per-league)
        from config.leagues import ACTIVE_LEAGUES
        from ml.training import train_optimized
        trained: list[str] = []
        for _league in ACTIVE_LEAGUES:
            log.info("Training %s...", _league)
            try:
                train_optimized(league=_league, exclude_odds=True)
                trained.append(_league)
                log.info("%s training complete", _league)
            except Exception as _le:
                log.error("%s training failed: %s — continuing with other leagues", _league, _le)

        elapsed = time.time() - t0
        log.info("Full training completed in %.1f seconds (%.1f min)", elapsed, elapsed / 60)
        result["training_time_seconds"] = round(elapsed, 1)

    except Exception as e:
        log.error("Full training failed: %s", e)
        result["error"] = str(e)
        _notify(f"Full retrain failed: {e}", "Full Retrain FAILED")
        _append_metrics_history(result)
        return result

    # Extract new metrics from CV results.
    #
    # CAVEAT, load-bearing: evaluate_ensemble_cv writes to a single hardcoded path
    # (ml/ensemble.py:675 -> MODELS_DIR / "universal" / "ensemble"), so each league
    # in the loop above OVERWRITES the previous league's cv_results.json. Both the
    # current_metrics read (before the loop) and this one therefore describe
    # whichever league ran LAST — not the two leagues together, and not
    # necessarily Serie A, which is the production earner. Name the league in the
    # log so nobody reads these numbers as Serie A's.
    new_metrics = _load_current_cv_metrics()  # train_optimized saves these
    result["new_metrics"] = new_metrics
    metrics_league = trained[-1] if trained else "unknown"
    result["metrics_league"] = metrics_league

    if new_metrics:
        log.info(
            "New model [%s only]: acc=%.4f  ll=%.4f  brier=%.4f",
            metrics_league,
            new_metrics.get("ensemble_accuracy", 0),
            new_metrics.get("ensemble_log_loss", 0),
            new_metrics.get("ensemble_brier", 0),
        )
        if len(trained) > 1:
            log.warning(
                "%d leagues were retrained (%s) but only %s is measured above — "
                "the other leagues' CV results were overwritten before they could "
                "be read.",
                len(trained), ", ".join(trained), metrics_league,
            )

    # Compare — full retrain always promotes unless catastrophically worse
    TOLERANCE = 0.05  # More lenient for full retrain (new features/params)
    promote = True
    reason = "full retrain — promoting by default"

    if current_metrics and new_metrics:
        old_ll = current_metrics.get("ensemble_log_loss", 999)
        new_ll = new_metrics.get("ensemble_log_loss", 999)
        diff = new_ll - old_ll

        if diff > TOLERANCE:
            promote = False
            reason = f"catastrophically worse: +{diff:.4f} log_loss"
        elif diff < -0.005:
            reason = f"improved by {abs(diff):.4f} log_loss"
        else:
            reason = f"within tolerance ({diff:+.4f})"

    result["comparison"] = reason

    if dry_run:
        log.info("DRY RUN — skipping promotion")
        result["dry_run"] = True
        _append_metrics_history(result)
        return result

    if promote:
        # train_optimized already saves models to _latest
        result["promoted"] = True

        # The O/U classifiers and the prediction refresh are NOT here: the
        # caller runs them after every retrain step, promoted or not
        # (_retrain_auxiliary_models / _refresh_after_retrain).
        msg = (
            f"Full retrain complete. "
            f"LL: {new_metrics.get('ensemble_log_loss', 0):.4f} "
            f"({reason})."
        )
        log.info(msg)
        _notify(msg, "Full Retrain SUCCESS")
    else:
        # Not a rejection. train_optimized already wrote every league's models to
        # *_latest above, so nothing here un-deploys them; the O/U classifiers
        # and the prediction refresh run in the caller regardless of this
        # decision. Reporting this as "REJECTED" told a human the bad model had
        # been held back when it was already serving.
        log.error(
            "Comparison FAILED for %s (%s) — but the new models are ALREADY LIVE "
            "at *_latest: train_optimized saves before this check runs. Roll back "
            "manually if the new model must not serve.",
            metrics_league, reason,
        )
        result["models_live_despite_failed_comparison"] = True
        _notify(
            f"Full retrain comparison FAILED ({reason}). Models are ALREADY LIVE "
            f"— manual rollback required.",
            "Full Retrain — LIVE BUT UNVALIDATED",
        )

    # Save new features and params
    # train_results was assigned earlier in quick_retrain but full_retrain has its
    # own training path; pull the feature count from selected_features when available.
    try:
        sel = _load_selected_features() or []
        result["n_features"] = len(sel) if sel else None
    except Exception:
        result["n_features"] = None
    _append_metrics_history(result)
    return result


# ---------------------------------------------------------------------------
# Rollback
# ---------------------------------------------------------------------------

def rollback(version: str | None = None) -> bool:
    """Restore models from archive.

    If version is None, restores the most recent archive.
    """
    if not ARCHIVE_DIR.exists():
        log.error("No archive directory found")
        return False

    archives = sorted(ARCHIVE_DIR.iterdir())
    if not archives:
        log.error("No archives available")
        return False

    if version:
        target = ARCHIVE_DIR / version
        if not target.exists():
            log.error("Archive %s not found", version)
            return False
    else:
        target = archives[-1]

    dest = MODELS_DIR / "universal"
    log.info("Rolling back to archive: %s", target.name)

    # Copy archived files back
    for item in target.iterdir():
        dest_item = dest / item.name
        if item.is_file():
            shutil.copy2(item, dest_item)
        elif item.is_dir():
            if dest_item.exists():
                shutil.rmtree(dest_item)
            shutil.copytree(item, dest_item)

    log.info("Rollback complete from %s", target.name)
    _notify(f"Rolled back to {target.name}", "Model Rollback")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _is_last_week_of_month() -> bool:
    """Check if today is in the last 7 days of the month."""
    import calendar
    today = now_utc()
    _, last_day = calendar.monthrange(today.year, today.month)
    return today.day > last_day - 7
# ---------------------------------------------------------------------------
# Everything that runs AFTER the ensemble decision, promoted or not
# ---------------------------------------------------------------------------

def _retrain_auxiliary_models(dry_run: bool = False) -> dict:
    """Retrain every model that is NOT gated by the ensemble comparison.

    catboost_no_odds (the ML leg), the xG regressors, the draw detector and the
    O/U classifiers behind the only enabled betting markets. Each carries its
    own promotion gate, so none of them waits on the 1X2 decision.
    """
    log.info("Retraining auxiliary models (catboost_no_odds + xG + draw detector + O/U)...")
    aux = {
        "no_odds": retrain_no_odds(dry_run=dry_run),
        "xg": retrain_xg_models(dry_run=dry_run),
        "draw_detector": retrain_draw_detector(dry_run=dry_run),
        "over_under": _retrain_ou_classifiers(dry_run=dry_run),
    }
    ok = sum(1 for r in aux.values() if r.get("promoted"))
    fail = sum(1 for r in aux.values() if r.get("error"))
    log.info("Auxiliary models: %d promoted, %d failed", ok, fail)
    return aux


def _refresh_after_retrain(result: dict, dry_run: bool = False) -> list:
    """Re-run predictions ONCE, after every retrain step, if anything new is serving.

    The refresh used to live inside the ensemble's promote branch — before
    catboost_no_odds and the O/U classifiers had been retrained, so the slate it
    produced was made with the models that were about to be replaced, and an O/U
    promotion under a held ensemble never reached goal_predictions.json until
    the next morning pipeline (the engine writes predictions.json only, so the
    O/U file is regenerated here too). Returns the models that triggered it.
    """
    if dry_run:
        return []
    changed = ["ensemble"] if result.get("promoted") else []
    changed += [name for name, r in result.get("auxiliary_models", {}).items()
                if r.get("promoted")]
    if not changed:
        log.info("Nothing promoted — predictions not refreshed")
        return []
    log.info("Refreshing predictions after promotion of: %s", ", ".join(changed))
    if not _refresh_predictions():
        result["predictions_refresh_failed"] = True
        return []
    _refresh_goal_predictions()
    result["predictions_refreshed_for"] = changed
    return changed



def auto_retrain(dry_run: bool = False, force: bool = False) -> dict:
    """Smart retrain triggered by matchweek completion.

    1. Checks if a matchweek just completed (all 10 matches played)
    2. If yes and not already retrained for this matchweek → retrain
    3. Quick retrain normally, full Optuna on last week of month

    Called by the nightly settlement job or the periodic health monitor.
    """
    status = get_matchweek_status()

    if "error" in status:
        log.error("Can't check matchweek: %s", status["error"])
        return {"error": status["error"], "mode": "auto"}

    log.info(
        "Completed matchweeks: %d (%d matches, %d in progress), last_retrained=MW%d",
        status["completed_matchweeks"],
        status["total_matches"],
        status["matches_in_progress"],
        status["last_retrained_matchweek"],
    )

    if not status["needs_retrain"] and not force:
        if status["completed_matchweeks"] <= status["last_retrained_matchweek"]:
            reason = f"already retrained for MW {status['completed_matchweeks']}"
        else:
            reason = f"MW {status['completed_matchweeks'] + 1} in progress ({status['matches_in_progress']}/{MATCHES_PER_MATCHWEEK})"
        log.info("No retrain needed — %s", reason)
        return {
            "mode": "auto",
            "action": "skipped",
            "reason": "matchweek not complete or already retrained",
            "matchweek_status": status,
        }

    mw = status["current_matchweek"]
    log.info("Matchweek %d complete — triggering retrain", mw)

    # Send matchweek summary (all bets + results + P&L)
    try:
        from scripts.pipeline.notify import notify_matchweek_summary
        notify_matchweek_summary(matchweek=mw)
        log.info("Matchweek %d summary sent", mw)
    except Exception as e:
        log.debug("Matchweek summary failed: %s", e)

    _notify(f"MW {mw} complete. Starting retrain...", "Retrain Triggered")

    # Archive current models before retraining
    _archive_current_models()

    # Choose mode: full on last week of month, quick otherwise
    if _is_last_week_of_month():
        log.info("Last week of the month — running FULL retrain with Optuna")
        result = full_retrain(dry_run=dry_run)
    else:
        log.info("Normal matchweek — running QUICK retrain")
        result = quick_retrain(dry_run=dry_run)

    # The auxiliary models (catboost_no_odds, xG, draw detector, O/U classifiers)
    # are production models with their own gates — they retrain whether or not
    # the ensemble was promoted. Then ONE prediction refresh, after everything.
    result["auxiliary_models"] = _retrain_auxiliary_models(dry_run=dry_run)
    _refresh_after_retrain(result, dry_run=dry_run)

    # Record that we retrained for this matchweek.
    #
    # NOT `or dry_run`. A dry run deliberately returns promoted=False and
    # promotes nothing — but it used to stamp the state anyway, so previewing
    # with --dry-run silently CLOSED the gate and the real Tuesday retrain then
    # logged "already retrained" and did nothing. A simulation must never mutate
    # the state that gates the real run. (Sibling of the season-rollover bug:
    # both let a write nobody intended suppress the job forever.)
    if result.get("promoted") and not dry_run:
        state = _load_retrain_state()
        state["last_retrained_matchweek"] = mw
        state["last_retrained_season"] = status.get("season")
        state["last_retrained_at"] = datetime.now(timezone.utc).isoformat()
        state["last_mode"] = result.get("mode", "auto")
        _save_retrain_state(state)

    result["matchweek"] = mw
    return result


def forced_retrain(mode: str, dry_run: bool = False) -> dict:
    """A manual `--quick` / `--full` retrain: the whole sequence, not just the ensemble.

    Shared by `weekly_retrain --quick/--full` and `cli.py ml retrain --quick/--full`.
    The CLI used to call quick_retrain()/full_retrain() directly, which was fine
    while those ran the O/U retrain and the prediction refresh inside their
    promote branch; once that moved out to the caller (2026-09-05) a direct call
    silently skipped both. One entry point, so the two cannot diverge again.
    """
    if mode not in ("quick", "full"):
        raise ValueError(f"mode must be 'quick' or 'full', got {mode!r}")
    _archive_current_models()
    result = full_retrain(dry_run=dry_run) if mode == "full" else quick_retrain(dry_run=dry_run)
    # Auxiliary models (incl. the O/U classifiers) retrain regardless of the
    # ensemble decision, then one prediction refresh after everything.
    result["auxiliary_models"] = _retrain_auxiliary_models(dry_run=dry_run)
    _refresh_after_retrain(result, dry_run=dry_run)
    # A forced retrain has to close the gate too. auto_retrain stamps the
    # state, but this path bypasses it entirely — so before the season fix
    # a manual --quick left needs_retrain true and the scheduled job simply
    # ran again. That was invisible while the gate was stuck shut.
    if result.get("promoted") and not dry_run:
        _status = get_matchweek_status()
        if "error" not in _status:
            _state = _load_retrain_state()
            _state["last_retrained_matchweek"] = _status["current_matchweek"]
            _state["last_retrained_season"] = _status.get("season")
            _state["last_retrained_at"] = datetime.now(timezone.utc).isoformat()
            _state["last_mode"] = result.get("mode", "forced")
            _save_retrain_state(_state)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Automated model retraining triggered by matchweek completion"
    )
    parser.add_argument("--full", action="store_true",
                        help="Force full Optuna retrain (2-3 hours)")
    parser.add_argument("--quick", action="store_true",
                        help="Force quick retrain (~15-20 min)")
    parser.add_argument("--check", action="store_true",
                        help="Just check matchweek status, don't retrain")
    parser.add_argument("--force", action="store_true",
                        help="Force retrain even if matchweek not complete")
    parser.add_argument("--dry-run", action="store_true",
                        help="Train + compare; promote nothing, stamp no state. "
                             "Still rebuilds features and trains — not read-only.")
    parser.add_argument("--rollback", nargs="?", const="latest", metavar="VERSION",
                        help="Rollback to archived model version")
    parser.add_argument("--history", action="store_true",
                        help="Show retrain history")
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(PROJECT_ROOT / "logs" / "retrain.log"),
        ],
    )

    if args.rollback:
        version = None if args.rollback == "latest" else args.rollback
        success = rollback(version)
        sys.exit(0 if success else 1)

    if args.history:
        if not METRICS_HISTORY.exists():
            print("No retrain history yet.")
            sys.exit(0)
        print(f"{'Date':<22} {'Mode':<8} {'MW':<5} {'Promoted':<10} {'LL Old':<10} {'LL New':<10} {'Reason'}")
        print("-" * 90)
        with open(METRICS_HISTORY) as f:
            for line in f:
                entry = json.loads(line)
                ts = entry.get("timestamp", "?")[:19]
                mode = entry.get("mode", "?")
                mw = str(entry.get("matchweek", "?"))
                promoted = "YES" if entry.get("promoted") else "NO"
                old_ll = entry.get("current_metrics") or {}
                new_ll = entry.get("new_metrics") or {}
                old = f"{old_ll.get('ensemble_log_loss', 0):.4f}" if old_ll else "N/A"
                new = f"{new_ll.get('ensemble_log_loss', 0):.4f}" if new_ll else "N/A"
                reason = entry.get("comparison", entry.get("error", "?"))[:30]
                print(f"{ts:<22} {mode:<8} {mw:<5} {promoted:<10} {old:<10} {new:<10} {reason}")
        sys.exit(0)

    if args.check:
        status = get_matchweek_status()
        if "error" in status:
            print(f"Error: {status['error']}")
            sys.exit(1)
        print(f"Completed matchweeks: {status['completed_matchweeks']} ({status['total_matches']} matches)")
        if status["matches_in_progress"]:
            print(f"MW {status['completed_matchweeks'] + 1} in progress: {status['matches_in_progress']}/{MATCHES_PER_MATCHWEEK} played")
        print(f"Last match: {status['last_match_date']} ({status['days_since_last_match']}d ago)")
        print(f"Last retrained: MW {status['last_retrained_matchweek']}")
        print(f"Needs retrain: {'YES' if status['needs_retrain'] else 'NO'}")
        sys.exit(0)

    # For forced quick/full, archive first then run directly
    if args.full or args.quick:
        result = forced_retrain("full" if args.full else "quick", dry_run=args.dry_run)
    else:
        # Auto mode: check matchweek completion, then quick or full based on calendar
        result = auto_retrain(dry_run=args.dry_run, force=args.force)
        if result.get("action") == "skipped":
            print(f"Skipped: {result.get('reason', 'matchweek not complete')}")
            sys.exit(0)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"RETRAIN RESULT: {'PROMOTED' if result.get('promoted') else 'NOT PROMOTED'}")
    print(f"Mode: {result.get('mode')}")
    print(f"Reason: {result.get('comparison', result.get('error', '?'))}")
    if result.get("training_time_seconds"):
        print(f"Training time: {result['training_time_seconds']:.0f}s ({result['training_time_seconds']/60:.1f}m)")
    if result.get("new_metrics"):
        m = result["new_metrics"]
        print(f"New metrics: acc={m.get('ensemble_accuracy', 0):.4f}  ll={m.get('ensemble_log_loss', 0):.4f}")
    ou = (result.get("auxiliary_models") or {}).get("over_under") or {}
    if ou:
        ou_lines = ", ".join(f"{k} {v}" for k, v in ou.get("lines", {}).items())
        print(f"O/U classifiers: {ou_lines or ou.get('error', '?')}")
    if result.get("predictions_refreshed_for"):
        print(f"Predictions refreshed for: {', '.join(result['predictions_refreshed_for'])}")
    print(f"{'=' * 60}")

    # Hard teardown: the in-process ensemble training (train_universal) spins up
    # joblib/catboost worker pools whose atexit join can hang the interpreter after
    # main() returns — a wedged launchd job (runbook 8b defect #3). Everything durable
    # (state, metrics history, model .cbm files) is already persisted in-body before
    # this point, and no atexit handler is registered in the retrain modules, so a hard
    # exit here skips nothing essential. os._exit bypasses the pool-join teardown while
    # preserving the exit code, so a failed/not-promoted retrain still reports 1.
    exit_code = 0 if result.get("promoted") or result.get("dry_run") else 1
    sys.stdout.flush()
    sys.stderr.flush()
    logging.shutdown()
    os._exit(exit_code)


if __name__ == "__main__":
    # Need pandas for evaluate_ensemble_cv return type check
    import pandas as pd
    main()
