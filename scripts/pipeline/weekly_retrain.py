#!/usr/bin/env python3
"""The matchweek retrain: the three served models, each through its own gate.

Runs Tuesday 04:00 (launchd ``matchweek-retrain``) and does nothing until a
matchweek has completed since the last retrain. Then: rebuild the feature
frame, build a played day again as fixtures on it (a column a fixture is
served differently is no trainer's candidate input: ``_replay_the_frame``),
keep a copy of the models on file, and retrain

  1X2   catboost_no_odds    scripts.models.retrain_no_odds_catboost
  xG    xg_home / xg_away   scripts.models.train_xg
  O/U   ou_1_5 / ou_2_5     scripts.models.train_over_under

Each trainer scores its candidate walk-forward and replaces the model on file
only when its own gate passes; a candidate that is HELD is a verdict, not a
failure. The predictions are refreshed once, after all three, when anything
was released. The matchweek is recorded as retrained when every trainer ran
to a verdict; a trainer that crashed leaves it open for the next run.

Until 2026-12-05 the job first trained a three-model blend (XGBoost, LightGBM,
CatBoost; an Optuna search of 2-3 hours whenever no tuned parameters were on
file, which was always since the rebuild) that nothing has loaded since the
served 1X2 became the gated model alone, called the three models above
"auxiliary", and recorded the matchweek as retrained only when that blend was
"promoted".

Modes:
  (default)   retrain if a matchweek has completed since the last one
  --force     retrain now, whatever the matchweek
  --check     say whether a retrain is due; train nothing
  --dry-run   rebuild the frame, train and gate; release nothing and leave
              the matchweek open. NOT read-only: the frame is rebuilt, the
              replay of it is kept, the O/U trainer writes its candidate
              folder and the retrain log gets its lines, marked "dry run".
              As slow as a real run.
  --rollback [VERSION]   put back the copy kept before the last retrain
  --history   the retrain log
"""

from __future__ import annotations

import argparse
import json
import logging
import re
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

log = logging.getLogger("weekly_retrain")

DATA_DIR = PROJECT_ROOT / "data"
PARSED_DIR = DATA_DIR / "parsed"
METRICS_HISTORY = DATA_DIR / "models" / "retrain_history.jsonl"
RETRAIN_STATE = DATA_DIR / "models" / "retrain_state.json"
ARCHIVE_DIR = MODELS_DIR / "universal" / "archive"
# The copies this job makes are named by their timestamp alone. Anything else in
# the folder was put there by hand (the models kept when a model was deleted,
# the snapshots taken before a data change) and is never pruned or restored
# from by default.
_OWN_ARCHIVE = re.compile(r"^\d{8}T\d{6}$")
ARCHIVE_KEEP = 3
# The 1X2 trainer's exit code for "the gate held the candidate" (its own
# EXIT_HELD): a verdict. Any other non-zero code is a crash.
NO_ODDS_EXIT_HELD = 3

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


def _predictions_follow() -> dict:
    """Bring the fixture rows and both prediction files up to the frame this
    job rebuilt and the models it released (or put back).

    ``run_full_pipeline.predictions_follow_the_frame`` is the one path: keyed
    on the files, so the settlement job does the same within five minutes if
    this call cannot. Until 2026-12-06 the retrain ran the engine itself: on
    the fixture rows of before the frame it had just rebuilt, logging a count
    it read from a key the engine does not return ("0 matches predicted with
    new model" over thirteen), and counting an engine that wrote nothing as a
    refresh, after which the goals file was made again from the old numbers.
    """
    try:
        from scripts.pipeline.run_full_pipeline import predictions_follow_the_frame

        return predictions_follow_the_frame()
    except Exception as e:  # noqa: BLE001 - reported on the result; the settlement job asks again within minutes
        log.error("Predictions could not follow the models: %s", e, exc_info=True)
        return {"error": f"{type(e).__name__}: {e}"}


def _own_archives() -> list[Path]:
    """The copies this job made, oldest first."""
    if not ARCHIVE_DIR.exists():
        return []
    return sorted(d for d in ARCHIVE_DIR.iterdir() if d.is_dir() and _OWN_ARCHIVE.match(d.name))


def _archive_current_models():
    """Copy the models on file to a timestamped folder; keep the last ARCHIVE_KEEP.

    Only this job's own copies are pruned. The old loop kept "the most recent
    archive" by sorting every folder name and deleting all but the last: with
    the hand-named folders that live beside them (``draw_detector_removed_...``
    sorts after any timestamp) it would have deleted the copy it had just made
    and every snapshot but one.
    """
    src = MODELS_DIR / "universal"
    if not src.exists():
        log.warning("No models on file to keep a copy of")
        return None
    archive_path = ARCHIVE_DIR / now_local().strftime("%Y%m%dT%H%M%S")
    archive_path.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file():
            shutil.copy2(item, archive_path / item.name)
        elif item.is_dir() and item.name == "over_under":
            # the live pair and their metadata; not the trainer's own prev/ and candidate/
            (archive_path / "over_under").mkdir(exist_ok=True)
            for f in item.iterdir():
                if f.is_file():
                    shutil.copy2(f, archive_path / "over_under" / f.name)
    log.info("Kept a copy of the models on file in %s", archive_path)

    for old in _own_archives()[:-ARCHIVE_KEEP]:
        shutil.rmtree(old)
        log.info("Removed old copy: %s", old.name)
    return archive_path


def _append_metrics_history(entry: dict):
    """Append a retrain result to the JSONL history."""
    METRICS_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_HISTORY, "a") as f:
        f.write(json.dumps(entry) + "\n")


def _retrain_ou_classifiers(dry_run: bool = False) -> dict:
    """Retrain the O/U binary classifiers for the active lines (1.5, 2.5).

    These are the models behind the ONLY enabled betting market (O/U Over,
    lines 1.5 and 2.5) and they are self-gated: the trainer scores each candidate against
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
        report = train_over_under(lines=[1.5, 2.5], top_k=60, dry_run=dry_run)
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
# The 1X2 model and the xG regressors
# ---------------------------------------------------------------------------

def _gate_lines(stderr: str) -> str:
    """The reasons the 1X2 trainer logged for holding its candidate."""
    reasons = [line.split("\u2717", 1)[1].strip() for line in (stderr or "").splitlines() if "\u2717" in line]
    return "; ".join(reasons) or "held by the release gate"


def retrain_no_odds(dry_run: bool = False) -> dict:
    """Retrain catboost_no_odds.cbm, the served 1X2 model, through its release gate.

    A subprocess (three seeds, up to 40 minutes). Exit 0: the candidate passed
    and was released (or, in a dry run, would have been). Exit
    NO_ODDS_EXIT_HELD: the gate held it and the model on file stands. Anything
    else is a crash and is reported as ``error``.
    """
    result: dict = {"model": "catboost_no_odds", "promoted": False}
    log.info("Retraining the 1X2 model (catboost_no_odds)...")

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
            result["promoted"] = not dry_run
            result["reason"] = "passed the release gate"
            if dry_run:
                result["would_promote"] = True
            log.info("1X2 model: %s", "DRY RUN, would be released" if dry_run else "released")
        elif proc.returncode == NO_ODDS_EXIT_HELD:
            result["held"] = True
            result["reason"] = _gate_lines(proc.stderr)
            log.warning("1X2 model HELD by its gate (the model on file stands): %s", result["reason"])
        else:
            log.error("1X2 retrain failed (exit %d): %s", proc.returncode, proc.stderr[-500:] if proc.stderr else "no output")
            result["error"] = proc.stderr[-300:] if proc.stderr else f"exit code {proc.returncode}"

    except subprocess.TimeoutExpired:
        log.error("1X2 retrain timed out (40 min)")
        result["error"] = "timeout"
    except Exception as e:  # noqa: BLE001 - recorded as this model's error; the other models still retrain
        log.error("1X2 retrain error: %s", e)
        result["error"] = f"{type(e).__name__}: {e}"

    _append_metrics_history({
        "model": "catboost_no_odds", "mode": "1x2", "timestamp": datetime.now(timezone.utc).isoformat(),
        "promoted": result["promoted"], "held": bool(result.get("held")),
        "comparison": result.get("reason"), "error": result.get("error"), "dry_run": dry_run,
    })
    return result


def retrain_xg_models(dry_run: bool = False) -> dict:
    """Retrain xg_home.cbm / xg_away.cbm through their release gate (scripts.models.train_xg)."""
    result: dict = {"model": "xg_home/xg_away", "promoted": False}
    log.info("Retraining the xG regressors%s...", " [DRY RUN]" if dry_run else "")
    try:
        from scripts.models.train_xg import train_xg

        report = train_xg(dry_run=dry_run)
    except Exception as e:  # noqa: BLE001 - recorded as this model's error; the other models still retrain
        log.error("xG retrain error: %s", e, exc_info=True)
        result["error"] = f"{type(e).__name__}: {e}"
        report = None
    if report is not None:
        result["promoted"] = bool(report["promoted"])
        result["reason"] = report["reason"]
        if report["held"]:
            result["held"] = True
        elif dry_run:
            result["would_promote"] = True
    _append_metrics_history({
        "model": "xg", "mode": "xg", "timestamp": datetime.now(timezone.utc).isoformat(),
        "promoted": result["promoted"], "held": bool(result.get("held")),
        "comparison": result.get("reason"), "error": result.get("error"), "dry_run": dry_run,
        "gate": (report or {}).get("gate"),
    })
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


def _replay_the_frame() -> dict:
    """Replay the last played day as fixtures on the frame just rebuilt, so
    that no trainer selects a column a fixture is served differently.

    ``health_check.check_served_replay`` keeps what it finds in the file
    ``ml.feature_selection.unserved_columns`` reads; taken here the trainers
    read a replay of the frame they are about to fit. The retrain of
    2026-12-06 ran before any such replay existed and selected the points pace
    for O/U 2.5 and both xG regressors while every fixture of a round already
    begun was served it a matchweek out.

    ``gap`` says why no replay of THIS frame is on file afterwards ("" when
    there is one): the replay raised, found no played day to replay, or met a
    frame its own build could not sign. ``run_retrain`` trains nothing then.
    The first version logged it and went on, "the trainers' own gates still
    stand": a gate scores a model on the training frame and cannot see a
    column a fixture is served differently, which is the one thing the replay
    is for.
    """
    from ml.feature_selection import replay_gap

    try:
        from scripts.pipeline.health_check import check_served_replay

        replay = check_served_replay()
    except Exception as e:  # noqa: BLE001 - reported; run_retrain holds on the gap
        log.error("The served replay could not run: %s", e, exc_info=True)
        replay = {"status": "WARNING", "detail": f"could not run: {type(e).__name__}: {e}", "differs": {}}
    replay["gap"] = replay_gap()
    (log.warning if replay.get("status") == "WARNING" or replay["gap"] else log.info)(
        "Served replay: %s%s", replay.get("detail"), f" [{replay['gap']}]" if replay["gap"] else "")
    return replay


# ---------------------------------------------------------------------------
# Rollback
# ---------------------------------------------------------------------------

def rollback(version: str | None = None) -> bool:
    """Put a kept copy of the models back.

    With no ``version``: the newest copy THIS JOB made (timestamp-named). A
    hand-named folder is restored only when asked for by name: the newest
    folder by name used to be taken, which among the hand-named ones is the
    draw detector deleted on 2026-12-05.
    """
    if version:
        target = ARCHIVE_DIR / version
        if not target.is_dir():
            log.error("No kept copy called %s in %s", version, ARCHIVE_DIR)
            return False
    else:
        own = _own_archives()
        if not own:
            log.error("No copy kept by a retrain in %s", ARCHIVE_DIR)
            return False
        target = own[-1]

    dest = MODELS_DIR / "universal"
    log.info("Rolling back to the copy kept in %s", target.name)
    # What is on file now is kept first, under a name no retrain prunes or
    # restores by itself: the rollback removes files, and can be undone.
    replaced = ARCHIVE_DIR / f"{now_local().strftime('%Y%m%dT%H%M%S')}_before_rollback"
    for folder in (dest, dest / "over_under"):
        for f in (sorted(folder.iterdir()) if folder.is_dir() else []):
            if f.is_file():
                (replaced / f.relative_to(dest)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, replaced / f.relative_to(dest))
    # shutil.copy, not copy2: a file put back is a release as of now. With its
    # old date kept, the predictions made by the model it replaces look newer
    # than it and nothing makes them again.
    for item in target.iterdir():
        dest_item = dest / item.name
        if item.is_file():
            shutil.copy(item, dest_item)
        elif item.is_dir():
            dest_item.mkdir(parents=True, exist_ok=True)
            for f in item.iterdir():
                if f.is_file():
                    shutil.copy(f, dest_item / f.name)
    # ... and a file the copy does not hold was not there when it was made:
    # it goes. Left in place, the out-of-fold predictions of regressors
    # released after the copy stood beside the regressors of before it, and
    # the next xG gate scored its candidate against a model no longer on file.
    # The same two levels the copy is made of (_archive_current_models), and
    # only for a copy this job made: a hand-named folder may hold three files
    # of one deleted model, and says nothing about the rest.
    removed = []
    whole = bool(_OWN_ARCHIVE.match(target.name))
    for folder, kept in ((dest, target), (dest / "over_under", target / "over_under")):
        if not whole or not kept.is_dir():
            continue   # a copy with no such folder says nothing about it
        for f in (sorted(folder.iterdir()) if folder.is_dir() else []):
            if f.is_file() and not (kept / f.name).exists():
                f.unlink()
                removed.append(str(f.relative_to(dest)))
    if removed:
        log.info("Removed %d file(s) the copy does not hold (kept in %s): %s", len(removed), replaced.name, ", ".join(removed))

    log.info("Rollback complete from %s", target.name)
    served = _predictions_follow()
    if served.get("error") or served.get("waiting"):
        log.warning("Predictions not made again on the restored models yet: %s", served.get("error") or served.get("waiting"))
    else:
        log.info("Predictions made again on the restored models: %d", served.get("predictions", 0))
    # The simulator's gate is of the models that were on file a moment ago.
    taken, said = _goal_timing_gate_again()
    (log.info if taken else log.warning)("Goal-timing gate on the restored models: %s", said)
    _notify(f"Rolled back to {target.name}", "Model Rollback")
    return True


# ---------------------------------------------------------------------------
# The retrain
# ---------------------------------------------------------------------------

def retrain_models(dry_run: bool = False) -> dict:
    """The three served models, each through its own gate. Per model:
    ``promoted``, or ``held`` with the gate's ``reason``, or ``error``."""
    log.info("Retraining the served models (1X2, xG, O/U)...")
    models = {
        "no_odds": retrain_no_odds(dry_run=dry_run),
        "xg": retrain_xg_models(dry_run=dry_run),
        "over_under": _retrain_ou_classifiers(dry_run=dry_run),
    }
    # Each model's own verdict: the count this replaced said "3 released" on
    # the morning O/U 1.5 was held (a model group with one line promoted).
    log.info("Served models: %s", verdict_line({"models": models}))
    return models


def _refresh_after_retrain(result: dict, dry_run: bool = False) -> list:
    """Make the predictions again ONCE, after every trainer, if a new model is serving.

    Returns the models whose release was followed by new predictions.
    ``result["served"]`` is what the follow did; ``predictions_refresh_failed``
    when it left the predictions behind (it says why, and waits before it is
    tried on the same files again). A break in the calendar is not a failure:
    there is no fixture to predict.
    """
    if dry_run:
        return []
    changed = [name for name, r in result.get("models", {}).items() if r.get("promoted")]
    if not changed:
        log.info("Nothing released: predictions not refreshed")
        return []
    log.info("Refreshing predictions after the release of: %s", ", ".join(changed))
    served = _predictions_follow()
    result["served"] = served
    left_behind = served.get("error") or served.get("waiting")
    if left_behind:
        result["predictions_refresh_failed"] = True
        log.warning("Predictions not refreshed after the release: %s", left_behind)
        return []
    if not served.get("predictions"):
        log.info("No prediction to make again (%s)", served.get("idle") or "none on file is behind")
        return []
    log.info(
        "Predictions refreshed on the new models: %d (1X2), %d (goals), from %d rebuilt fixture rows",
        served["predictions"], served.get("goal_predictions", 0),
        sum((served.get("upcoming_features_built") or {}).values()),
    )
    result["predictions_refreshed_for"] = changed
    return changed


def _take_goal_timing_gate() -> dict:
    """The goal-timing simulator's gate on the models now in use."""
    from scripts.models import goal_process

    return goal_process.backtest()


def _goal_timing_gate_again() -> tuple[bool, str]:
    """Take the simulator's gate on the models now on file: (taken, what it
    said). A gate that cannot be taken is said, never raised: the models stand
    whatever the simulator's rows are worth."""
    try:
        gate = _take_goal_timing_gate()
    except Exception as e:  # noqa: BLE001 - said in the result and the log; the caller's work stands
        return False, f"could not be taken: {type(e).__name__}: {e}"
    if gate.get("unmeasured"):
        return False, f"not measured: {gate['unmeasured']}"
    verdicts = gate.get("gate") or {}
    return True, (f"{sum(1 for v in verdicts.values() if v.get('passed'))} of {len(verdicts)} markets pass "
                  f"on {gate.get('n_matches')} matches")


def _gates_follow_the_release(result: dict, dry_run: bool = False) -> None:
    """A gate that is OF a released model is taken again.

    The goal-timing simulator's rows are built from the xG regressors and the
    O/U lines in use, and its gate file names the models it was taken on: after
    either is released the file measures a row nobody is served, and every
    simulator row is shown unmeasured (``goal_process.gate_state``) until the
    gate is taken on the new ones. About two minutes. A gate that cannot be
    taken is said and is not a failed retrain. ``rollback`` takes it too: a
    model put back is a release.
    """
    if dry_run:
        return
    released = [name for name in ("xg", "over_under") if ((result.get("models") or {}).get(name) or {}).get("promoted")]
    if not released:
        return
    taken, said = _goal_timing_gate_again()
    result["goal_timing_gate"] = said
    if taken:
        log.info("Goal-timing gate taken again after the release of %s: %s", ", ".join(released), said)
    else:
        log.warning("Goal-timing gate %s", said)


def run_retrain(dry_run: bool = False) -> dict:
    """Rebuild the frame, keep a copy of the models, retrain the three, refresh.

    ``completed`` is True when every trainer ran to a verdict (released or
    held). ``promoted`` is True when at least one model was released.

    A dry run is a verdict on the frame a real run would train on, so it
    builds that frame and takes its replay like a real one: both files say
    what is true of the data either way. It releases no model, keeps no copy,
    makes no prediction again, takes no gate again and stamps no matchweek;
    its O/U candidates stay under over_under/candidate/ (which no loader
    reads) and its lines in the retrain log are marked ``dry_run``.
    """
    result: dict = {
        "mode": "matchweek",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "promoted": False,
        "completed": False,
    }
    t0 = time.time()
    if not rebuild_features():
        result["error"] = "feature rebuild failed"
        _notify("The feature rebuild failed: no model was retrained.", "Retrain FAILED")
        _append_metrics_history(result)
        return result
    replay = _replay_the_frame()
    result["served_replay"] = {"status": replay.get("status"), "detail": replay.get("detail"),
                               "left_out": sorted(replay.get("differs") or {}), "gap": replay.get("gap") or ""}
    if replay.get("gap"):
        # Held, not failed over: nothing on file says which columns of this
        # frame a fixture is served differently, so no trainer selects from it.
        # The models in use stay; the matchweek is still owed its retrain.
        result["error"] = (f"no replay of the rebuilt frame ({replay['gap']}; the replay said: {replay.get('detail')}): "
                           "no model was retrained, the ones in use stay")
        log.error("Retrain held: %s", result["error"])
        _append_metrics_history(result)
        return result
    if not dry_run:
        archive_path = _archive_current_models()
        result["archive_path"] = str(archive_path) if archive_path else None

    result["models"] = retrain_models(dry_run=dry_run)
    errors = {name: r["error"] for name, r in result["models"].items() if r.get("error")}
    result["promoted"] = any(r.get("promoted") for r in result["models"].values())
    result["completed"] = not errors
    if errors:
        result["error"] = "; ".join(f"{name}: {err}" for name, err in errors.items())
    _refresh_after_retrain(result, dry_run=dry_run)
    _gates_follow_the_release(result, dry_run=dry_run)
    result["training_time_seconds"] = round(time.time() - t0, 1)
    _append_metrics_history({k: v for k, v in result.items() if k != "models"} | {
        "comparison": verdict_line(result),
    })
    return result


def verdict_line(result: dict) -> str:
    """One line for the history and the summary: each model's verdict."""
    names = {"no_odds": "1X2", "xg": "xG", "over_under": "O/U"}
    parts = []
    for key, label in names.items():
        r = (result.get("models") or {}).get(key)
        if r is None:
            continue
        if r.get("error"):
            verdict = "FAILED"
        elif key == "over_under" and r.get("lines"):
            verdict = ", ".join(f"{line} {v}" for line, v in r["lines"].items())
        elif r.get("promoted"):
            verdict = "released"
        elif r.get("would_promote"):
            verdict = "would be released"
        elif r.get("held"):
            verdict = "held"
        else:
            verdict = "unchanged"
        parts.append(f"{label} {verdict}")
    return "; ".join(parts) or result.get("error", "nothing trained")


def _stamp_retrained(status: dict, result: dict) -> None:
    state = _load_retrain_state()
    state["last_retrained_matchweek"] = status["current_matchweek"]
    state["last_retrained_season"] = status.get("season")
    state["last_retrained_at"] = datetime.now(timezone.utc).isoformat()
    state["last_mode"] = result.get("mode", "matchweek")
    state["last_verdict"] = verdict_line(result)
    _save_retrain_state(state)


def auto_retrain(dry_run: bool = False, force: bool = False) -> dict:
    """Retrain when a matchweek has completed since the last retrain (or ``force``).

    The matchweek is recorded as retrained when every trainer ran to a verdict:
    a held candidate is a completed retrain (the next one is due when the next
    matchweek is), a crashed trainer is not (the next run tries again). A dry
    run records nothing: it used to stamp the state, so previewing with
    --dry-run closed the gate and the real Tuesday retrain then logged "already
    retrained" and did nothing.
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
        log.info("No retrain needed: %s", reason)
        return {
            "mode": "auto",
            "action": "skipped",
            "reason": "matchweek not complete or already retrained",
            "matchweek_status": status,
        }

    mw = status["current_matchweek"]
    log.info("Matchweek %d complete: retraining", mw)

    # The matchweek's bets, results and P&L, before the models move. Not on a
    # dry run: a preview sent the week's card again, to the same chat.
    if not dry_run:
        try:
            from scripts.pipeline.notify import notify_matchweek_summary
            notify_matchweek_summary(matchweek=mw)
            log.info("Matchweek %d summary sent", mw)
        except Exception as e:  # noqa: BLE001 - a card that cannot be sent never stops a retrain
            log.debug("Matchweek summary failed: %s", e)

    result = run_retrain(dry_run=dry_run)
    result["matchweek"] = mw

    if result.get("completed") and not dry_run:
        _stamp_retrained(status, result)

    try:
        from scripts.pipeline.notify import notify_retrain
        notify_retrain(matchweek=mw, models=result.get("models") or {}, error=result.get("error"), dry_run=dry_run)
    except Exception as e:  # noqa: BLE001 - a card that cannot be sent never fails a retrain
        log.debug("Retrain card failed: %s", e)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_history() -> None:
    """The retrain log: one line per trainer verdict and per run."""
    if not METRICS_HISTORY.exists():
        print("No retrain history yet.")
        return
    print(f"{'Date':<22} {'Model':<10} {'Released':<10} Verdict")
    print("-" * 90)
    with open(METRICS_HISTORY) as f:
        for line in f:
            entry = json.loads(line)
            ts = (entry.get("timestamp") or "?")[:19]
            model = str(entry.get("mode") or entry.get("model") or "?")
            released = "YES" if entry.get("promoted") else ("dry run" if entry.get("dry_run") else "NO")
            verdict = str(entry.get("comparison") or entry.get("reason") or entry.get("error") or "?")
            print(f"{ts:<22} {model:<10} {released:<10} {verdict[:110]}")


def main():
    parser = argparse.ArgumentParser(
        description="The matchweek retrain: the three served models, each through its own gate"
    )
    parser.add_argument("--check", action="store_true",
                        help="Say whether a retrain is due; train nothing")
    parser.add_argument("--force", action="store_true",
                        help="Retrain now, whatever the matchweek")
    parser.add_argument("--dry-run", action="store_true",
                        help="Train and gate; release nothing, leave the matchweek open. Not read-only: "
                             "the frame is rebuilt and replayed (served_replay.json is of the new frame), the "
                             "O/U candidates are kept under over_under/candidate/ and the retrain log gets "
                             "lines marked 'dry run'.")
    parser.add_argument("--rollback", nargs="?", const="latest", metavar="VERSION",
                        help="Put back the copy of the models kept before the last retrain")
    parser.add_argument("--history", action="store_true",
                        help="Show the retrain log")
    args = parser.parse_args()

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
        sys.exit(0 if rollback(version) else 1)

    if args.history:
        print_history()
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

    result = auto_retrain(dry_run=args.dry_run, force=args.force)
    if result.get("action") == "skipped":
        print(f"Skipped: {result.get('reason', 'matchweek not complete')}")
        sys.exit(0)

    print(f"\n{'=' * 60}")
    print(f"RETRAIN: {verdict_line(result)}")
    for name, r in (result.get("models") or {}).items():
        why = r.get("error") or r.get("reason")
        if why:
            print(f"  {name}: {why}")
    if result.get("training_time_seconds"):
        print(f"Time: {result['training_time_seconds'] / 60:.1f} min")
    if result.get("predictions_refreshed_for"):
        print(f"Predictions refreshed for: {', '.join(result['predictions_refreshed_for'])}")
    print(f"{'=' * 60}")

    # The job fails only when a trainer could not reach a verdict (or the
    # matchweek could not be read): a held candidate is the gate working.
    sys.exit(0 if result.get("completed") else 1)


if __name__ == "__main__":
    main()
