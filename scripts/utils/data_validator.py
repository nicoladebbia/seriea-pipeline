"""Post-pipeline data validator — catches data integrity issues before they reach users.

Run automatically after every pipeline execution. Checks:
  1. League consistency (predictions ↔ odds same league)
  2. Team name coverage (all predictions have matching odds)
  3. Probability integrity (sum to 1.0, range [0,1])
  4. Odds sanity (> 1.0, < 100)
  5. File staleness (critical files not too old)
  6. Field completeness (required fields present)
  7. Cross-file coverage (supplementary data covers all predictions)

Usage:
    from scripts.utils.data_validator import validate_pipeline_output
    issues = validate_pipeline_output()
    # issues = {"critical": [...], "warning": [...], "info": [...]}
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from scripts.utils.json_utils import load_json_safe
from scripts.utils.match_timing import now_utc

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_BASE = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _BASE / "data"
UPCOMING_DIR = DATA_DIR / "upcoming"

# Maximum age in hours before data is considered stale. The per-league files
# (predictions*, odds_full*) are added for the ACTIVE leagues by
# `_freshness_limits()`; an inactive league's leftovers are not checked at all.
PER_LEAGUE_FRESHNESS = {"predictions": 24, "odds_full": 12}
FRESHNESS_LIMITS = {
    "odds_movement.json": 12,
    "current_form.json": 48,
    "standings.json": 48,
    "market_intelligence.json": 24,
    "lineup_predictions.json": 48,
    "weather.json": 48,
    "bookmaker_analysis.json": 24,
}

# Required fields per prediction entry
REQUIRED_PREDICTION_FIELDS = [
    "home_team", "away_team", "predicted_outcome",
    "probabilities", "confidence", "date",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_match_keys(data: Any) -> set[str]:
    """Extract match keys from various JSON formats."""
    keys = set()
    if isinstance(data, dict):
        if "matches" in data:
            m = data["matches"]
            if isinstance(m, dict):
                keys = set(m.keys())
            elif isinstance(m, list):
                for item in m:
                    if isinstance(item, dict):
                        mk = item.get("match", "")
                        if not mk:
                            h = item.get("home_team", "")
                            a = item.get("away_team", "")
                            if h and a:
                                mk = f"{h} vs {a}"
                        if mk:
                            keys.add(mk)
        elif "predictions" in data:
            for item in data["predictions"]:
                if isinstance(item, dict):
                    mk = item.get("match", "")
                    if mk:
                        keys.add(mk)
        elif "matchups" in data:
            keys = set(data["matchups"].keys())
        else:
            for k in data:
                if isinstance(k, str) and " vs " in k:
                    keys.add(k)
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                mk = item.get("match", "")
                if not mk:
                    h = item.get("home_team", "")
                    a = item.get("away_team", "")
                    if h and a:
                        mk = f"{h} vs {a}"
                if mk:
                    keys.add(mk)
    return keys


def _league_files(stem: str) -> list[str]:
    """`<stem>.json` for Serie A plus a `_<league>` sibling per other ACTIVE league."""
    from config.leagues import active_league_files

    return active_league_files(stem)


def _freshness_limits() -> dict[str, int]:
    """FRESHNESS_LIMITS plus the per-league files of the ACTIVE leagues."""
    limits = {
        fname: hours
        for stem, hours in PER_LEAGUE_FRESHNESS.items()
        for fname in _league_files(stem)
    }
    limits.update(FRESHNESS_LIMITS)
    return limits


def _classify_league(match_keys: set[str]) -> dict[str, set[str]]:
    """Classify match keys into leagues using team name registry."""
    try:
        from config.team_names import PREMIER_LEAGUE_NAMES, SERIE_A_NAMES
        sa_canon = set(SERIE_A_NAMES.values())
        epl_canon = set(PREMIER_LEAGUE_NAMES.values())
    except ImportError:
        return {"unknown": match_keys}

    # Every league the registry below can recognise, active or not: naming an
    # inactive league IS the finding ("odds_full.json is premier_league"), and
    # keying this on ACTIVE_LEAGUES alone raised KeyError on its first EPL key.
    result: dict[str, set[str]] = {"serie_a": set(), "premier_league": set(), "unknown": set()}
    for mk in match_keys:
        parts = mk.split(" vs ")
        if len(parts) != 2:
            result["unknown"].add(mk)
            continue
        h, a = parts
        if h in sa_canon or a in sa_canon:
            result["serie_a"].add(mk)
        elif h in epl_canon or a in epl_canon:
            result["premier_league"].add(mk)
        else:
            result["unknown"].add(mk)
    return result


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------

def _check_league_consistency(issues: dict[str, list]) -> None:
    """Check that odds_full.json matches the same league as predictions.json.

    Only the league: how many of the predicted matches the odds file prices is
    `_check_cross_coverage`'s question, held to what the source lists. A second
    count here ("Only 6/16 prediction matches found") was a WARNING on every
    keyless run, over the round the free file does not price."""
    preds = load_json_safe(UPCOMING_DIR / "predictions.json")
    odds = load_json_safe(UPCOMING_DIR / "odds_full.json")

    pred_keys = _extract_match_keys(preds)
    odds_keys = _extract_match_keys(odds)

    if not pred_keys or not odds_keys:
        return

    overlap = pred_keys & odds_keys
    if not overlap:
        pred_leagues = _classify_league(pred_keys)
        odds_leagues = _classify_league(odds_keys)
        pred_main = max(pred_leagues, key=lambda k: len(pred_leagues[k]))
        odds_main = max(odds_leagues, key=lambda k: len(odds_leagues[k]))
        if pred_main != odds_main:
            issues["critical"].append(
                f"LEAGUE MISMATCH: predictions.json is {pred_main} "
                f"but odds_full.json is {odds_main}. Zero match overlap."
            )
        else:
            issues["warning"].append(
                f"predictions.json and odds_full.json have 0 overlapping match keys "
                f"despite both being {pred_main}. Check team name normalization."
            )


def _check_probability_integrity(issues: dict[str, list]) -> None:
    """Check all predictions have valid probabilities."""
    for fname in _league_files("predictions"):
        data = load_json_safe(UPCOMING_DIR / fname)
        if not data:
            continue
        preds = data.get("predictions", data) if isinstance(data, dict) else data
        if not isinstance(preds, list):
            continue

        for p in preds:
            mk = p.get("match", "?")
            probs = p.get("probabilities", {})
            h = probs.get("home", 0)
            d = probs.get("draw", 0)
            a = probs.get("away", 0)
            s = h + d + a

            if abs(s - 1.0) > 0.02:
                issues["critical"].append(f"{fname}: {mk} probability sum = {s:.4f}")

            for label, val in [("home", h), ("draw", d), ("away", a)]:
                if val < 0 or val > 1:
                    issues["critical"].append(f"{fname}: {mk} invalid {label} prob = {val}")


def _check_odds_sanity(issues: dict[str, list]) -> None:
    """Check odds are in valid range."""
    for fname in _league_files("odds_full"):
        data = load_json_safe(UPCOMING_DIR / fname)
        matches = data.get("matches", {}) if isinstance(data, dict) else {}
        if not isinstance(matches, dict):
            continue

        for mk, m in matches.items():
            h2h = m.get("h2h", {})
            if not isinstance(h2h, dict):
                continue
            for label in ["home", "draw", "away"]:
                val = h2h.get(label)
                if val is not None:
                    if val < 1.0:
                        issues["critical"].append(f"{fname}: {mk} odds.{label} = {val} (below 1.0)")
                    elif val > 100:
                        issues["warning"].append(f"{fname}: {mk} odds.{label} = {val} (>100, suspicious)")


def _keyless_odds_age(fname: str, now: datetime, max_age_h: int) -> tuple[str, str] | None:
    """``(level, line)`` for an odds file priced from the free fixtures file;
    None for any other file, which is aged by the clock.

    A price is as fresh as its source can make it. football-data.co.uk
    publishes its fixtures file twice a week; between two of them the odds file
    cannot change, and the keyless refresh rightly leaves it alone. Aged by the
    clock it was "odds_full.json: 14.3h old (limit 12h)", CRITICAL, on every
    run from the second morning on (2026-12-05, twice before noon), over prices
    that were the newest in existence and that nobody can bet at anyway. What
    can go stale is the ASKING: the site not asked for ``max_age_h`` hours, or a
    newer file published than the one the odds on disk came from."""
    from scripts.data.fd_fixture_odds import SOURCE, source_state
    from scripts.utils.match_timing import to_utc

    data = load_json_safe(UPCOMING_DIR / fname)
    if not isinstance(data, dict) or data.get("source") != SOURCE:
        return None
    priced = to_utc(data.get("priced_at")) if data.get("priced_at") else None
    if priced is None:
        return None  # undated prices are aged by the clock: unknown fails closed
    sampled_h = (now - priced).total_seconds() / 3600
    state = source_state()
    asked = to_utc(state["asked_at"]) if state else None
    if asked is None:
        return "warning", (f"{fname}: prices sampled {sampled_h:.0f}h ago by {SOURCE}, and there is no record that "
                           f"the site has been asked for a newer file")
    asked_h = (now - asked).total_seconds() / 3600
    if asked_h > max_age_h:
        return "warning", (f"{fname}: {SOURCE} was last asked for prices {asked_h:.1f}h ago (limit {max_age_h}h); "
                           f"the ones on disk were sampled {sampled_h:.0f}h ago")
    published = to_utc(state["last_modified"]) if state and state.get("last_modified") else None
    if published is not None and published > priced:
        return "warning", (f"{fname}: {SOURCE} published prices at {published:%Y-%m-%d %H:%M} UTC and the ones on "
                           f"disk are from {priced:%Y-%m-%d %H:%M} UTC")
    return "info", (f"{fname}: prices sampled {sampled_h:.0f}h ago by {SOURCE}, the newest it has published "
                    f"(asked {asked_h:.1f}h ago); paper prices")


def odds_file_age(fname: str = "odds_full.json", now: datetime | None = None) -> dict | None:
    """How the odds file's age reads, by the rule ``_check_staleness`` applies;
    None when there is no file. ``{"fresh", "note", "last_updated", "rule"}``:
    ``rule`` is "source" for a file aged by the asking (the free fixtures
    file's prices) and "clock" for one aged by its date.

    One rule for the validator and the pages: the system page aged the file by
    a 4h clock of its own and said "1 source stale" on every keyless day,
    beside a validator that had stopped saying so (see _keyless_odds_age)."""
    now = now or now_utc()
    fpath = UPCOMING_DIR / fname
    if not fpath.exists():
        return None
    limit = _freshness_limits().get(fname, 12)
    mtime = datetime.fromtimestamp(fpath.stat().st_mtime, tz=UTC)
    keyless = _keyless_odds_age(fname, now, limit)
    if keyless is not None:
        return {"fresh": keyless[0] == "info", "note": keyless[1], "last_updated": mtime.isoformat(),
                "rule": "source"}
    age_h = (now - mtime).total_seconds() / 3600
    return {"fresh": age_h <= limit, "note": f"{fname}: {age_h:.1f}h old (limit {limit}h)",
            "last_updated": mtime.isoformat(), "rule": "clock"}


def _check_staleness(issues: dict[str, list]) -> None:
    """Check critical files are not too old."""
    now = now_utc()
    for fname, max_age_h in _freshness_limits().items():
        fpath = UPCOMING_DIR / fname
        if not fpath.exists():
            if fname in ("predictions.json", "odds_full.json"):
                issues["critical"].append(f"{fname}: FILE MISSING")
            continue

        if fname.startswith("odds_full"):
            keyless = _keyless_odds_age(fname, now, max_age_h)
            if keyless is not None:
                issues[keyless[0]].append(keyless[1])
                continue

        mtime = datetime.fromtimestamp(fpath.stat().st_mtime, tz=UTC)
        age_h = (now - mtime).total_seconds() / 3600
        if age_h > max_age_h:
            level = "critical" if fname in ("predictions.json", "odds_full.json") else "warning"
            issues[level].append(f"{fname}: {age_h:.1f}h old (limit {max_age_h}h)")


def _check_field_completeness(issues: dict[str, list]) -> None:
    """Check predictions have all required fields."""
    for fname in _league_files("predictions"):
        data = load_json_safe(UPCOMING_DIR / fname)
        if not data:
            continue
        preds = data.get("predictions", data) if isinstance(data, dict) else data
        if not isinstance(preds, list):
            continue

        for p in preds:
            mk = p.get("match", p.get("home_team", "?"))
            for field in REQUIRED_PREDICTION_FIELDS:
                if not p.get(field):
                    issues["warning"].append(f"{fname}: {mk} missing field '{field}'")


def _priced_through(odds: Any) -> str | None:
    """The day of the last kickoff the odds file prices (YYYY-MM-DD), None when it prices nothing dated."""
    matches = odds.get("matches") if isinstance(odds, dict) else None
    if not isinstance(matches, dict):
        return None
    days = [str(m.get("commence_time") or "")[:10] for m in matches.values() if isinstance(m, dict)]
    days = [d for d in days if len(d) == 10]
    return max(days) if days else None


def _prediction_days(preds: Any) -> dict[str, str]:
    """match -> the day it is played, "" when the prediction carries no date."""
    rows = preds.get("predictions", preds) if isinstance(preds, dict) else preds
    return {
        p["match"]: str(p.get("date") or "")[:10]
        for p in (rows if isinstance(rows, list) else [])
        if isinstance(p, dict) and p.get("match")
    }


def _check_cross_coverage(issues: dict[str, list]) -> None:
    """Check supplementary files cover all prediction matches — per league.

    Odds files are per-league; comparing a mixed predictions file against the
    Serie A odds file alone is how the Aug-24 league-contamination bug showed
    up as a permanent (and misread) "missing 18/32" warning. Each prediction
    file is checked against ITS league's odds file.

    A price can only be missing where the source publishes one. The predictions
    look ten days ahead (two rounds); football-data's free file lists the next
    round only, and a book lists a round about a week out. Counting the second
    round as "missing" made this a standing CRITICAL on every keyless run
    (2026-12-04: "missing 10/19", every one of the ten a week away, all nine
    matches of the weekend priced). So the odds file is held to the matches up
    to the last day it prices, and to anything played today or tomorrow whatever
    it prices. An undated prediction is expected to be priced (fail closed), and
    so is everything when the file prices nothing dated.
    """
    league_pairs = list(zip(_league_files("predictions"), _league_files("odds_full")))
    supplementary = {
        "weather.json": "info",
        "current_form.json": "warning",
        "market_intelligence.json": "info",
    }
    soon = (now_utc() + timedelta(days=1)).strftime("%Y-%m-%d")

    for pred_fname, odds_fname in league_pairs:
        preds = load_json_safe(UPCOMING_DIR / pred_fname)
        pred_keys = _extract_match_keys(preds)
        if not pred_keys:
            continue

        checks = {odds_fname: "critical"}
        if pred_fname == "predictions.json":
            checks.update(supplementary)  # supplementary files are SA-shaped

        for fname, level in checks.items():
            data = load_json_safe(UPCOMING_DIR / fname)
            file_keys = _extract_match_keys(data)
            missing = pred_keys - file_keys
            expected = pred_keys
            if fname == odds_fname:
                through, days = _priced_through(data), _prediction_days(preds)
                later = {k for k in missing if through and days.get(k, "") > max(through, soon)}
                if later:
                    missing, expected = missing - later, pred_keys - later
                    issues["info"].append(
                        f"{fname}: {len(later)} {pred_fname} matches are played after {through}, "
                        f"the last day the source prices"
                    )
            if missing and len(missing) > len(expected) * 0.25:
                issues[level].append(
                    f"{fname}: missing {len(missing)}/{len(expected)} "
                    f"{pred_fname} matches"
                )
            elif missing and fname == odds_fname:
                issues["warning"].append(
                    f"{fname}: no price for {', '.join(sorted(missing))} "
                    f"({len(missing)}/{len(expected)} {pred_fname} matches the source should list)"
                )


def _check_odds_league_tag(issues: dict[str, list]) -> None:
    """Ensure odds files have explicit league tags to prevent future mix-ups."""
    for fname in _league_files("odds_full"):
        data = load_json_safe(UPCOMING_DIR / fname)
        if isinstance(data, dict) and data.get("matches"):
            league = data.get("league", "")
            if not league:
                issues["warning"].append(f"{fname}: no 'league' field — risk of cross-league contamination")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def validate_pipeline_output() -> dict[str, list[str]]:
    """Run all validators and return categorized issues.

    Returns:
        {"critical": [...], "warning": [...], "info": [...]}
    """
    issues: dict[str, list[str]] = {"critical": [], "warning": [], "info": []}

    _check_league_consistency(issues)
    _check_probability_integrity(issues)
    _check_odds_sanity(issues)
    _check_staleness(issues)
    _check_field_completeness(issues)
    _check_cross_coverage(issues)
    _check_odds_league_tag(issues)

    # Log results
    total = sum(len(v) for v in issues.values())
    if issues["critical"]:
        log.error("DATA VALIDATION: %d critical issues found!", len(issues["critical"]))
        for msg in issues["critical"]:
            log.error("  CRITICAL: %s", msg)
    if issues["warning"]:
        log.warning("DATA VALIDATION: %d warnings", len(issues["warning"]))
        for msg in issues["warning"]:
            log.warning("  WARNING: %s", msg)
    if issues["info"]:
        for msg in issues["info"]:
            log.info("  INFO: %s", msg)
    if total == 0:
        log.info("DATA VALIDATION: All checks passed ✓")

    return issues


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    issues = validate_pipeline_output()
    print(f"\nSummary: {len(issues['critical'])} critical, {len(issues['warning'])} warnings, {len(issues['info'])} info")
