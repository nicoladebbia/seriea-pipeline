#!/usr/bin/env python3
"""FEEDBACK ANALYZER - the prediction archive and its grader

archive_predictions() keeps, per match, the forecast it was served with at
kickoff (predictions_archive.json); the prediction engine calls it right
after it writes predictions.json. The rest reads that archive against
matches.parquet: per-method Brier scores, factor effectiveness, xG accuracy.

Outputs: data/feedback/analysis.json

Run standalone: python3 -m scripts.feedback_analyzer
"""

import json
import logging
from datetime import UTC, datetime, timedelta

from scripts.utils.match_timing import now_utc
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.settings import DATA_DIR, atomic_write_json
from scripts.utils.json_utils import load_json_safe

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

ARCHIVE_PATH = DATA_DIR / "upcoming" / "predictions_archive.json"
PREDICTIONS_PATH = DATA_DIR / "upcoming" / "predictions.json"
MATCHES_PATH = DATA_DIR / "parsed" / "matches.parquet"
FEEDBACK_DIR = DATA_DIR / "feedback"
ANALYSIS_PATH = FEEDBACK_DIR / "analysis.json"


class _NumpySafeEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        try:
            import numpy as np
            if isinstance(obj, (np.bool_, np.generic)):
                return obj.item()
            if isinstance(obj, np.ndarray):
                return obj.tolist()
        except ImportError:
            pass
        return super().default(obj)


# What the archive keeps of a prediction row, with the value written when the
# row does not carry the key. The readers below treat these as "not recorded"
# (an empty dict has no pick). Expected goals are None when the xG models gave
# nothing for the match (the engine writes the key either way since
# 2026-12-06); rows archived before that hold 0 for the same thing.
ARCHIVED_FIELDS: dict = {
    "match": "", "home_team": "", "away_team": "", "commence_time": None,
    "predicted_outcome": "", "confidence_level": "", "confidence": 0,
    "home_xg": None, "away_xg": None, "probabilities": {},
    # the number the betting layer reads; the same as `probabilities` since
    # 2026-12-05 (nothing is laid over the model), kept for the older rows
    "betting_probabilities": {},
    "one_x_two_source": None, "feature_source": None,
    "component_predictions": {}, "methods_used": [], "weights_applied": {},
    "home_factors": [], "away_factors": [], "neutral_factors": [], "n_factors": 0,
    "lineup_source": "",
}
# A Serie A pair meets once at each ground in a season: an archived row for
# the same pair within this many days of a fixture still to play is that
# fixture under its old date (a kickoff moved after it was archived).
MOVED_FIXTURE_DAYS = 30


def _kickoff_of(pred: dict) -> datetime | None:
    raw = pred.get("commence_time")
    if not raw:
        return None
    try:
        ko = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return ko if ko.tzinfo else ko.replace(tzinfo=UTC)


def _day(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value or "")[:10]).replace(tzinfo=UTC)
    except ValueError:
        return None


def _when(value) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def _made_at(payload, from_file: bool, now: datetime) -> datetime:
    """When a predictions file was made: its own ``generated_at``; for a file
    on disk that does not say, when it was last written; else now."""
    made = _when(payload.get("generated_at")) if isinstance(payload, dict) else None
    if made is None and from_file:
        try:
            made = datetime.fromtimestamp(PREDICTIONS_PATH.stat().st_mtime, tz=UTC)
        except OSError:
            made = None
    return made or now


def archive_predictions(now: datetime | None = None, served: dict | None = None) -> int:
    """Keep the forecast each match was SERVED WITH AT KICKOFF. Returns rows written.

    Called by the prediction engine right after it writes predictions.json
    (``served`` is that payload; with none the file on disk is read). A
    match's row is replaced by every forecast MADE before its kickoff and by
    none made from kickoff on: what the grader reads is the last number
    anybody could have acted on, and never one made with the match under way.

    The clock is the file's own ``generated_at``, not the time of this call.
    For half a day on 2026-12-05 the rule was "replace until kickoff" with the
    call's time as the clock, and the call sat BEFORE each run's write: the
    archive held the file of the run before the last. Saturday evening's file
    says 60%, Sunday's 07:00 run archives it and writes 65%, the T-30 run
    writes 70% on the confirmed line-ups and archives nothing (it never
    called), the next run after kickoff finds the match started: 60% in the
    archive, stamped 07:00, beside 70% in the component ledger, which reads
    the current file at every tick. Archiving after the write, keyed on when
    the forecast was made, cannot miss a writer or take a late file.

    Until 2026-12-05 the FIRST forecast ever archived for a match was kept
    and every later one dropped. Predictions look two rounds ahead, so the
    Track Record, the calibration check and the learning loop graded the
    number of up to two weeks before the match, built before the round in
    between had been played; and on the day the served 1X2 became the gated
    model alone, all sixteen fixtures on file stayed archived as the typed
    blend of that morning (Inter v Torino 66% in the archive, 84% served).

    ``made_at`` is when the forecast was made, ``archived_at`` when it was
    copied here, ``first_archived_at`` when this match first got a row. A row
    on file made at the same time or later is left alone, so a second call
    on the same file writes nothing.

    A row with no kickoff time: one dated before the day the forecast was
    made is never taken, one already on file is left as it is (nothing says
    whether the match has started), a new one is added. A fixture whose date
    moved keeps one row.
    """
    now = now or now_utc()
    from_file = served is None
    preds = load_json_safe(PREDICTIONS_PATH, default=[]) if from_file else served
    predictions = preds if isinstance(preds, list) else (preds or {}).get("predictions", [])
    if not predictions:
        return 0
    made = _made_at(preds, from_file, now)

    archive = load_json_safe(ARCHIVE_PATH, default={})
    if not isinstance(archive, dict):
        archive = {}

    written = 0
    for pred in predictions:
        if not isinstance(pred, dict):
            continue
        match = pred.get("match", "")
        match_date = str(pred.get("date") or "")[:10]
        if not match:
            continue
        key = f"{match}_{match_date}" if match_date else match
        kickoff = _kickoff_of(pred)
        on_file = archive.get(key)
        day = _day(match_date)
        pair = (pred.get("home_team"), pred.get("away_team"))
        if kickoff is None:
            if on_file is not None or (day is not None and day.date() < made.date()):
                continue
        elif made >= kickoff:
            continue
        else:
            if isinstance(on_file, dict):
                # a row written before rows carried `made_at` was copied from the
                # file that was current at its `archived_at`: a file made at or
                # before that moment is that same file
                on_file_made = _when(on_file.get("made_at")) or _when(on_file.get("archived_at"))
                if on_file_made is not None and on_file_made >= made:
                    continue
            if day is not None and all(pair):
                # Made before this kickoff, so any other row of this pair near it
                # is this fixture under the date it had before it was moved: one
                # match, one row, or the grader's +-3 day join counts it twice.
                for other_key, other in list(archive.items()):
                    if other_key == key or not isinstance(other, dict):
                        continue
                    if (other.get("home_team"), other.get("away_team")) != pair:
                        continue
                    other_day = _day(other.get("date"))
                    if other_day is not None and abs(other_day - day) <= timedelta(days=MOVED_FIXTURE_DAYS):
                        on_file = on_file or other
                        del archive[other_key]

        stamp = now.isoformat()
        row = {field: pred.get(field, absent) for field, absent in ARCHIVED_FIELDS.items()}
        row["date"] = match_date
        row["made_at"] = made.isoformat()
        row["archived_at"] = stamp
        row["first_archived_at"] = (on_file or {}).get("first_archived_at") or (on_file or {}).get("archived_at") or stamp
        archive[key] = row
        written += 1

    if written:
        atomic_write_json(ARCHIVE_PATH, archive, indent=2, default=str)
        log.info("Archived %d forecasts made %s, before their kickoff (%d on file)",
                 written, made.strftime("%Y-%m-%d %H:%M"), len(archive))
    return written


# What the grader reads from the match table. The grade is the SCORE: a row
# is played when it has both, and who won is read off them. `result` is not
# in this list on purpose (see read_grading_table).
GRADER_COLUMNS = ("match_date", "home_team", "away_team", "home_score", "away_score", "league")


class GradingUnavailable(RuntimeError):
    """The match table cannot be graded against: absent, unreadable, or
    without a column the grader reads. Not the same thing as "nothing has
    been played yet", and never reported as that."""


def read_grading_table():
    """The played rows of the match table, or GradingUnavailable saying why not.

    Twice a table the grader could not use was reported as an empty record.
    2026-09-07: 141 played rows had a score and no ``result``; the grader
    filtered on ``result.notna()`` and dropped them. 2026-12-05: the table
    rebuilt from the ESPN record had no ``result`` column at all; the read
    failed inside ``except Exception: return []`` and Track Record, Analytics
    and the learning loop all said "no archived prediction joined a result"
    over a table of 8,112 played matches. So the grader no longer reads
    ``result`` (it never used the value, only the filter) and a table it
    cannot read is an exception its callers name, not an empty list."""
    import pandas as pd
    import pyarrow.parquet as pq

    if not MATCHES_PATH.exists():
        raise GradingUnavailable(f"{MATCHES_PATH.name} is missing")
    try:
        have = set(pq.read_schema(MATCHES_PATH).names)
    except Exception as e:  # noqa: BLE001 - any unreadable file is the same answer
        raise GradingUnavailable(f"{MATCHES_PATH.name} cannot be read: {e}") from e
    missing = [c for c in GRADER_COLUMNS if c not in have]
    if missing:
        raise GradingUnavailable(f"{MATCHES_PATH.name} has no {', '.join(missing)} column")
    m = pd.read_parquet(MATCHES_PATH, columns=list(GRADER_COLUMNS))
    return m[m["home_score"].notna() & m["away_score"].notna()]


def match_predictions_to_results(league: str | None = "serie_a"):
    """Join archive entries with settled results from matches.parquet.

    History: this joined against data/upcoming/results.json, which is a FETCH
    SNAPSHOT (last ~1 completed match, overwritten every fetch) — so the
    analyzer graded 2 matches ever and every downstream gate sat in
    cold_start forever. matches.parquet holds every settled result.

    An archive entry is the last forecast MADE before its match kicked off
    (`archive_predictions`; `made_at` on the row), so grades are ex-ante and
    of the number served at kickoff. Rows archived before 2026-12-05 are the
    FIRST forecast ever made for their match (first-write-wins until then;
    verified 2026-09-05: 0 of 216 archived after their match date).

    Join key: (date, normalized home, normalized away), with a ±3-day
    fallback. Measured 2026-09-07 over the whole archive: 185 entries land on
    the exact day, 10 at ±1, 4 at ±2 — Serie A moves kickoffs after a
    prediction is archived, and a ±1 window left those 4 permanently ungraded.
    ±3 is safe because a Serie A ordered pair (home, away) plays once a season:
    across the archive, ZERO entries have more than one candidate for the same
    pair even within ±30 days. Each row is tagged with its league;
    `league` filters (default serie_a, the production earner) — pass None
    for all leagues.

    Returns [] when nothing is archived or nothing archived has been played.
    Raises GradingUnavailable when the match table cannot be graded against.
    """
    archive = load_json_safe(ARCHIVE_PATH)
    if not archive or not isinstance(archive, dict):
        return []
    from datetime import timedelta

    import pandas as pd

    from config.team_names import normalize_team
    m = read_grading_table()

    def _nt(name):
        return normalize_team(name or "") or (name or "")

    results_map = {}
    for r in m.itertuples():
        results_map[(str(r.match_date)[:10], _nt(r.home_team), _nt(r.away_team))] = r

    matched = []
    for _key, pred in archive.items():
        if not isinstance(pred, dict):
            continue
        h, a = _nt(pred.get("home_team")), _nt(pred.get("away_team"))
        d = str(pred.get("date") or "")[:10]
        if not h or not a or not d:
            continue
        row = results_map.get((d, h, a))
        if row is None:
            try:
                day = pd.Timestamp(d)
                # Nearest-first, so the closest kickoff wins if a future
                # archive ever does hold two candidates.
                for shift in (-1, 1, -2, 2, -3, 3):
                    row = results_map.get(
                        (str(day + timedelta(days=shift))[:10], h, a))
                    if row is not None:
                        break
            except (ValueError, TypeError):
                row = None
        if row is None:
            continue
        if league is not None and row.league != league:
            continue

        home_score, away_score = int(row.home_score), int(row.away_score)
        if home_score > away_score:
            actual = "HOME"
        elif away_score > home_score:
            actual = "AWAY"
        else:
            actual = "DRAW"

        matched.append({
            "archive_key": _key,
            "match": pred.get("match", f"{h} vs {a}"),
            "league": row.league,
            "predicted_outcome": pred.get("predicted_outcome", ""),
            "confidence": pred.get("confidence", 0),
            "confidence_level": pred.get("confidence_level", ""),
            "probabilities": pred.get("probabilities", {}),
            "actual_outcome": actual,
            "home_score": home_score,
            "away_score": away_score,
            "total_goals": home_score + away_score,
            "home_xg": pred.get("home_xg"),
            "away_xg": pred.get("away_xg"),
            "component_predictions": pred.get("component_predictions", {}),
            "methods_used": pred.get("methods_used", []),
            "weights_applied": pred.get("weights_applied", {}),
            "home_factors": pred.get("home_factors", []),
            "away_factors": pred.get("away_factors", []),
            "neutral_factors": pred.get("neutral_factors", []),
            "n_factors": pred.get("n_factors", 0),
            "lineup_source": pred.get("lineup_source", ""),
            "date": pred.get("date", ""),
        })

    return matched


def brier_score(probs: dict, actual: str) -> float:
    """Compute Brier score for a single prediction.

    Lower is better. Perfect = 0.0, worst = 2.0.
    """
    actual_vec = {"HOME": 0.0, "DRAW": 0.0, "AWAY": 0.0}
    actual_vec[actual] = 1.0

    score = 0.0
    for outcome in ["HOME", "DRAW", "AWAY"]:
        pred_key = outcome.lower()
        # Handle both "home"/"draw"/"away" and "prob_H"/"prob_D"/"prob_A" formats
        p = probs.get(pred_key, probs.get(f"prob_{outcome[0]}", 0))
        score += (p - actual_vec[outcome]) ** 2

    return score


def compute_overall_metrics(matched: list) -> dict:
    """Compute mean Brier score, accuracy with CIs overall and by confidence level."""
    if not matched:
        return {"status": "no_data", "n_settled": 0}

    from ml.statistical_validation import (
        accuracy_with_ci, binomial_test, format_accuracy_claim,
        BASE_RATE_HOME_WIN, BASE_RATE_RANDOM, MIN_SAMPLES_REPORT,
    )

    total_brier = 0.0
    correct = 0
    by_confidence = {}

    for m in matched:
        probs = m.get("probabilities", {})
        actual = m["actual_outcome"]
        bs = brier_score(probs, actual)
        total_brier += bs

        is_correct = m["predicted_outcome"].upper() == actual
        if is_correct:
            correct += 1

        level = m.get("confidence_level", "UNKNOWN")
        if level not in by_confidence:
            by_confidence[level] = {"total": 0, "correct": 0, "brier_sum": 0.0}
        by_confidence[level]["total"] += 1
        if is_correct:
            by_confidence[level]["correct"] += 1
        by_confidence[level]["brier_sum"] += bs

    n = len(matched)

    # Overall accuracy with CI and significance
    overall_ci = accuracy_with_ci(correct, n)
    sig_vs_random = binomial_test(correct, n, BASE_RATE_RANDOM)
    sig_vs_home = binomial_test(correct, n, BASE_RATE_HOME_WIN)

    confidence_breakdown = {}
    for level, data in by_confidence.items():
        level_ci = accuracy_with_ci(data["correct"], data["total"])
        entry = {
            "total": data["total"],
            "correct": data["correct"],
            "accuracy": level_ci["accuracy"],
            "ci_lo": level_ci["ci_lo"],
            "ci_hi": level_ci["ci_hi"],
            "reliability": level_ci["reliability"],
            "mean_brier": round(data["brier_sum"] / data["total"], 4) if data["total"] > 0 else 0,
        }
        if data["total"] < MIN_SAMPLES_REPORT:
            entry["warning"] = f"Below minimum sample size ({data['total']}/{MIN_SAMPLES_REPORT})"
        confidence_breakdown[level] = entry

    return {
        "n_settled": n,
        "mean_brier": round(total_brier / n, 4),
        "accuracy": overall_ci["accuracy"],
        "accuracy_ci_lo": overall_ci["ci_lo"],
        "accuracy_ci_hi": overall_ci["ci_hi"],
        "reliability": overall_ci["reliability"],
        "correct": correct,
        "sig_vs_random_p": sig_vs_random["p_value"],
        "sig_vs_always_home_p": sig_vs_home["p_value"],
        "formatted_claim": format_accuracy_claim(
            "Overall", correct, n, BASE_RATE_HOME_WIN,
        ),
        "by_confidence": confidence_breakdown,
    }


def compute_method_brier_scores(matched: list) -> dict:
    """Compute per-method Brier score from component_predictions."""
    method_scores = {}

    for m in matched:
        components = m.get("component_predictions", {})
        actual = m["actual_outcome"]

        for method, probs in components.items():
            # Skip non-prediction entries (e.g. xg_details, player_xg_details)
            if not isinstance(probs, dict):
                continue
            if "prob_H" not in probs and "home" not in probs:
                continue

            if method not in method_scores:
                method_scores[method] = {"brier_sum": 0.0, "count": 0}

            # Normalize key format
            norm_probs = {}
            if "prob_H" in probs:
                norm_probs = {
                    "home": probs["prob_H"],
                    "draw": probs["prob_D"],
                    "away": probs["prob_A"],
                }
            else:
                norm_probs = probs

            bs = brier_score(norm_probs, actual)
            method_scores[method]["brier_sum"] += bs
            method_scores[method]["count"] += 1

    result = {}
    for method, data in method_scores.items():
        if data["count"] > 0:
            result[method] = {
                "mean_brier": round(data["brier_sum"] / data["count"], 4),
                "n_predictions": data["count"],
            }

    # Rank by Brier (lower is better)
    if result:
        ranked = sorted(result.items(), key=lambda x: x[1]["mean_brier"])
        for rank, (method, _) in enumerate(ranked, 1):
            result[method]["rank"] = rank

    return result


def compute_factor_effectiveness(matched: list) -> dict:
    """Per-factor accuracy with CIs, significance tests, and FDR correction."""
    from ml.statistical_validation import (
        validate_multiple_claims, MIN_SAMPLES_REPORT,
        BASE_RATE_HOME_WIN, BASE_RATE_AWAY_WIN,
    )

    factor_stats = {}

    for m in matched:
        actual = m["actual_outcome"]
        home_factors = m.get("home_factors", [])
        away_factors = m.get("away_factors", [])

        for f in home_factors:
            if f not in factor_stats:
                factor_stats[f] = {"applied": 0, "correct": 0, "type": "home"}
            factor_stats[f]["applied"] += 1
            if actual == "HOME":
                factor_stats[f]["correct"] += 1

        for f in away_factors:
            if f not in factor_stats:
                factor_stats[f] = {"applied": 0, "correct": 0, "type": "away"}
            factor_stats[f]["applied"] += 1
            if actual == "AWAY":
                factor_stats[f]["correct"] += 1

    # Build claims for batch validation with FDR correction
    claims = []
    claim_keys = []
    for factor, data in factor_stats.items():
        if data["applied"] > 0:
            relevant_base = BASE_RATE_HOME_WIN if data["type"] == "home" else BASE_RATE_AWAY_WIN
            claims.append({
                "successes": data["correct"],
                "trials": data["applied"],
                "base_rate": relevant_base,
                "label": factor,
            })
            claim_keys.append(factor)

    # Validate all claims with FDR correction for multiple comparisons
    validated = validate_multiple_claims(claims) if claims else []

    result = {}
    for i, v in enumerate(validated):
        factor = claim_keys[i]
        data = factor_stats[factor]
        entry = {
            "applied": data["applied"],
            "correct": data["correct"],
            "accuracy": v["accuracy"],
            "ci_lo": v["ci_lo"],
            "ci_hi": v["ci_hi"],
            "reliability": v["reliability"],
            "base_rate": v["base_rate"],
            "lift": v["lift"],
            "lift_ci_lo": v["lift_ci_lo"],
            "lift_ci_hi": v["lift_ci_hi"],
            "p_value": v["p_value"],
            "significant": v["significant"],
            "fdr_significant": v["fdr_significant"],
            "type": data["type"],
        }
        if data["applied"] < MIN_SAMPLES_REPORT:
            entry["warning"] = f"Below minimum sample size ({data['applied']}/{MIN_SAMPLES_REPORT})"
        result[factor] = entry

    return result


def compute_xg_accuracy(matched: list) -> dict:
    """Mean xG prediction error, home/away bias detection.

    A match the xG models gave nothing for carries None (0 on rows archived
    before 2026-12-06) and is left out: the engine writes the key either way,
    and the first settled row of that kind raised here on ``None > 0``, inside
    the pipeline step's ``except``: the report on file would have stopped
    being rewritten, with no error anywhere a person looks.
    """
    if not matched:
        return {"status": "no_data"}

    home_errors = []
    away_errors = []

    for m in matched:
        pred_home_xg = m.get("home_xg") or 0
        pred_away_xg = m.get("away_xg") or 0
        actual_home = m.get("home_score", 0)
        actual_away = m.get("away_score", 0)

        if pred_home_xg > 0:
            home_errors.append(pred_home_xg - actual_home)
        if pred_away_xg > 0:
            away_errors.append(pred_away_xg - actual_away)

    if not home_errors:
        return {"status": "no_xg_data"}

    mean_home_err = sum(home_errors) / len(home_errors)
    mean_away_err = sum(away_errors) / len(away_errors) if away_errors else 0
    mae_home = sum(abs(e) for e in home_errors) / len(home_errors)
    mae_away = sum(abs(e) for e in away_errors) / len(away_errors) if away_errors else 0

    # Bias: positive = overestimate, negative = underestimate
    home_bias = "overestimates" if mean_home_err > 0.15 else ("underestimates" if mean_home_err < -0.15 else "neutral")
    away_bias = "overestimates" if mean_away_err > 0.15 else ("underestimates" if mean_away_err < -0.15 else "neutral")

    return {
        "n_matches": len(home_errors),
        "home_mae": round(mae_home, 3),
        "away_mae": round(mae_away, 3),
        "home_mean_error": round(mean_home_err, 3),
        "away_mean_error": round(mean_away_err, 3),
        "home_bias": home_bias,
        "away_bias": away_bias,
    }


def compute_factor_count_accuracy(matched: list) -> dict:
    """Accuracy breakdown by number of home factors, with CIs."""
    from ml.statistical_validation import accuracy_with_ci, MIN_SAMPLES_REPORT

    by_count = {}

    for m in matched:
        n = m.get("n_factors", 0)
        actual = m["actual_outcome"]
        predicted = m.get("predicted_outcome", "").upper()

        if n not in by_count:
            by_count[n] = {"total": 0, "correct": 0}
        by_count[n]["total"] += 1
        if predicted == actual:
            by_count[n]["correct"] += 1

    result = {}
    for n, data in sorted(by_count.items()):
        ci = accuracy_with_ci(data["correct"], data["total"])
        entry = {
            "total": data["total"],
            "correct": data["correct"],
            "accuracy": ci["accuracy"],
            "ci_lo": ci["ci_lo"],
            "ci_hi": ci["ci_hi"],
            "reliability": ci["reliability"],
        }
        if data["total"] < MIN_SAMPLES_REPORT:
            entry["warning"] = f"Below minimum sample size ({data['total']}/{MIN_SAMPLES_REPORT})"
        result[str(n)] = entry

    return result


def run_feedback_analysis() -> dict:
    """Orchestrate full feedback analysis. Saves to data/feedback/analysis.json."""
    log.info("Starting feedback analysis...")

    matched = match_predictions_to_results()
    log.info("Matched %d predictions to settled results", len(matched))

    overall = compute_overall_metrics(matched)
    method_brier = compute_method_brier_scores(matched)
    factors = compute_factor_effectiveness(matched)
    xg_accuracy = compute_xg_accuracy(matched)
    factor_count = compute_factor_count_accuracy(matched)

    analysis = {
        "generated_at": now_utc().isoformat(),
        "n_settled": len(matched),
        "overall": overall,
        "method_brier_scores": method_brier,
        "factor_effectiveness": factors,
        "factor_count_accuracy": factor_count,
        "xg_accuracy": xg_accuracy,
        "matched_predictions": [
            {
                "match": m["match"],
                "predicted": m["predicted_outcome"],
                "actual": m["actual_outcome"],
                "correct": m["predicted_outcome"].upper() == m["actual_outcome"],
                "confidence": m["confidence"],
                "date": m.get("date", ""),
            }
            for m in matched
        ],
    }

    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ANALYSIS_PATH, analysis, indent=2, cls=_NumpySafeEncoder)
    log.info("Feedback analysis saved to %s", ANALYSIS_PATH)
    log.info("  Settled: %d, Accuracy: %.1f%%, Mean Brier: %.4f",
             overall.get("n_settled", 0),
             overall.get("accuracy", 0) * 100,
             overall.get("mean_brier", 0))

    if method_brier:
        best = min(method_brier.items(), key=lambda x: x[1]["mean_brier"])
        log.info("  Best method: %s (Brier: %.4f)", best[0], best[1]["mean_brier"])

    return analysis


if __name__ == "__main__":
    analysis = run_feedback_analysis()
    print(json.dumps(analysis, indent=2, cls=_NumpySafeEncoder))
