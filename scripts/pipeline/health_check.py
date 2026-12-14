#!/usr/bin/env python3
"""PRODUCTION HEALTH CHECK — Quick system-wide status in one command.

Lightweight check that runs in seconds (no API calls, no heavy computation).
Designed for daily monitoring and CI integration.

Checks:
  1. Data freshness — features.parquet, odds, predictions, results
  2. Model freshness — are models stale?
  3. Betting performance — ROI, win rate, drift alerts from auto_settle
  4. System integrity — missing files, broken imports

Usage:
    python -m scripts.pipeline.health_check          # Full health check
    python -m scripts.pipeline.health_check --json   # Machine-readable output

Exit codes: 0=HEALTHY, 1=WARNING, 2=CRITICAL
"""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import DATA_DIR, MODELS_DIR, get_current_season
from scripts.utils.match_timing import now_utc

# ─── Staleness thresholds ───
MAX_FEATURES_AGE_DAYS = 7       # Features should be rebuilt weekly
MAX_MODEL_AGE_DAYS = 30         # Models should be retrained monthly
MIN_UNSEEN_MATCHES_FOR_STALE = 10   # ...but only if a matchweek of new
                                    # results exists that they never saw.
MAX_ODDS_AGE_HOURS = 48         # Odds should be fresh if matches upcoming
MAX_PREDICTIONS_AGE_HOURS = 48  # Predictions should be recent before matchday


def _file_age(path: Path) -> Tuple[float, str]:
    """Return (age_hours, human_readable_age) for a file, or (-1, 'missing')."""
    if not path.exists():
        return -1, "MISSING"
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    delta = now_utc() - mtime
    hours = delta.total_seconds() / 3600

    if hours < 1:
        return hours, f"{int(delta.total_seconds() / 60)}m ago"
    elif hours < 24:
        return hours, f"{hours:.1f}h ago"
    else:
        days = hours / 24
        return hours, f"{days:.1f}d ago"


def _iso_age_days(stamp: str) -> float | None:
    """Age in days of an ISO timestamp, or None if it cannot be read.

    Naive stamps are read as UTC. That is the convention the project's bug
    catalogue settled on after ``_iso_age_hours`` mixed naive and aware
    datetimes, raised TypeError, swallowed it and reported -1 — a staleness
    check that silently returns "fine" is worse than one that is absent.
    ``predictions_archive.json`` writes naive stamps, so this is the branch
    that actually runs; a few hours of local-vs-UTC skew is immaterial against
    a threshold measured in weeks.
    """
    if not stamp:
        return None
    try:
        dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return (datetime.now(UTC) - dt).total_seconds() / 86400


def _is_inactive_league(league: object) -> bool:
    """A registry league that is not in ACTIVE_LEAGUES.

    The checks that group a parquet by its own ``league`` column (feature
    regressions, mapping coverage, unresulted matches) skip these: the rows of a
    league nobody runs stop changing the day it is switched off, so whatever was
    wrong with them then would be reported unchanged on every cycle forever. An
    inactive league is absent from the report -- not green, not red.

    Anything that is NOT a registry key ("(none)", "_all", a label nobody
    recognises) is not inactive and keeps being reported: an unknown league in
    the data is a finding, not noise.
    """
    from config.leagues import ACTIVE_LEAGUES, LEAGUE_REGISTRY

    return league in LEAGUE_REGISTRY and league not in ACTIVE_LEAGUES


def _freshest_fixture_source() -> Path:
    """The newest file that can actually tell us about upcoming matches.

    ``upcoming/matches.json`` is the raw Odds API schedule, and it used to be the
    only thing this check looked at. That made the check lie once the Odds API
    key lapsed: it reported "fixtures stale" while the Sofascore season files —
    which predict_unified now loads first, and which refresh independently of
    the Odds API — were hours old. Being blind to upcoming matches is the
    condition worth alerting on, not one source of them being cold.
    """
    from config.leagues import active_league_files

    season = get_current_season().replace("-", "_")
    sofa = DATA_DIR / "external" / "sofascore"
    # Active leagues only: an inactive league's season file can be the newest
    # file on disk and would then vouch for fixtures nobody is predicting.
    candidates = [DATA_DIR / "upcoming" / "matches.json"] + [
        sofa / fname for fname in active_league_files(f"fixtures_{season}")
    ]
    existing = [c for c in candidates if c.exists()]
    if not existing:
        return candidates[0]
    return max(existing, key=lambda c: c.stat().st_mtime)


def check_data_freshness() -> Dict:
    """Check freshness of key data files."""
    checks = {}

    files = {
        "features.parquet": DATA_DIR / "features" / "features.parquet",
        "fixtures": _freshest_fixture_source(),
        "odds_data": DATA_DIR / "upcoming" / "odds_full.json",  # the file the engine prices from
        "predictions": DATA_DIR / "upcoming" / "predictions.json",
        "results": DATA_DIR / "upcoming" / "results.json",
        "unified_report": DATA_DIR / "upcoming" / "unified_bet_slip.json",  # live slip (key kept)
        "bet_journal": DATA_DIR / "betting" / "bet_journal.json",
    }

    for name, path in files.items():
        age_hours, age_str = _file_age(path)
        status = "OK"
        note = None

        if age_hours < 0:
            status = "MISSING"
        elif name == "odds_data" and (keyless := _keyless_odds_verdict(path)) is not None:
            status, note = keyless
        elif name == "features.parquet" and age_hours > MAX_FEATURES_AGE_DAYS * 24:
            status = "STALE"
        elif name == "fixtures" and age_hours > 48:
            status = "STALE"  # Fixtures older than 48h = blind to upcoming matches
        elif name == "odds_data" and age_hours > MAX_ODDS_AGE_HOURS:
            status = "STALE"
        elif name == "predictions" and age_hours > MAX_PREDICTIONS_AGE_HOURS:
            status, note = _predictions_owed()

        checks[name] = {
            "path": str(path),
            "exists": path.exists(),
            "age": age_str,
            "age_hours": round(age_hours, 1),
            "status": status,
        }
        if note:
            checks[name]["note"] = note

    return checks


def _predictions_owed() -> Tuple[str, str | None]:
    """``(status, note)`` for a predictions file older than its limit.

    The engine writes no file when the calendar lists no fixture inside the
    serving horizon (``match_timing.fixtures_due`` is 0): 20 December to
    2 January leaves 54 such hours, the March internationals 90, and the file
    of the last round was called stale after 48. A break owes no prediction.
    A calendar that cannot be read (None) is not a break: stale, as before.
    """
    from scripts.utils import match_timing

    try:
        due = match_timing.fixtures_due()
    except Exception as e:  # noqa: BLE001 - a calendar this check cannot ask is not a break, and the line says why
        return "STALE", f"and the calendar could not be asked whether a fixture is due: {type(e).__name__}: {e}"
    if due == 0:
        return "OK", (f"no fixture inside the {match_timing.UPCOMING_HORIZON_DAYS}-day horizon: "
                      "no prediction is owed until one is")
    return "STALE", None


def _keyless_odds_verdict(path: Path) -> Tuple[str, str] | None:
    """``(status, note)`` for an odds file priced from the free fixtures file; None for any other.

    football-data.co.uk publishes its file twice a week and the keyless refresh
    rightly leaves the odds alone in between. This check aged the file by a
    clock of its own (48h): "Data file stale: odds_data (2.0d ago)" from every
    Sunday evening until Tuesday, beside a validator and a system page that
    said the prices were the newest there are. The rule is theirs
    (``data_validator.odds_file_age``): what goes stale is the asking. A paid
    feed's file keeps this check's clock.
    """
    from scripts.utils.data_validator import odds_file_age

    verdict = odds_file_age(path.name, now_utc())
    if not verdict or verdict.get("rule") != "source":
        return None
    return ("OK" if verdict["fresh"] else "STALE"), str(verdict["note"])


def _labeled_matches_since_model(models: Dict[str, Path]) -> Dict[str, int | None]:
    """How many matches with a RESULT postdate each monitored model's training run.

    Uses the model file's mtime as the training instant — the same signal the
    age check already trusts, and the only one available: six of the seven
    active models ship no ``saved_at`` metadata. Zero means the model has seen
    everything there is to learn from, however old the file is. Returns
    ``None`` per model when the count cannot be established, so the caller
    fails loud rather than silently reporting OK.

    Two granularity traps, both handled by comparing whole DAYS:

    * ``match_date`` is date-only (every row is midnight), so comparing it
      against a mid-afternoon timestamp counts same-day matches as already
      seen. Truncating the model side too makes "strictly later day" the test.
    * ``datetime.fromtimestamp(mtime)`` is naive-LOCAL, while the parquet dates
      are naive-UTC. On this machine (EDT) that shifted the training instant
      four hours early — enough to flip a whole day of fixtures into "unseen".
      This is the ``_iso_age_hours`` naive/aware bug in the project's own bug
      catalogue; convert with an explicit ``timezone.utc`` and keep BOTH sides
      naive-UTC. Do not make one of them aware without doing the other.

    ``models`` is name -> file, the same mapping the caller reports on: the
    O/U models live in a subfolder, so a scan of one directory misses the
    models that place bets.
    """
    import pandas as pd  # local, matching this module's lazy-import convention

    out: Dict[str, int | None] = {}
    matches_path = DATA_DIR / "parsed" / "matches.parquet"
    if not matches_path.exists():
        return out
    try:
        m = pd.read_parquet(matches_path, columns=["match_date", "home_score"])
        played = m[m["home_score"].notna()].copy()
        played["match_date"] = pd.to_datetime(
            played["match_date"], errors="coerce"
        ).dt.normalize()
        played = played.dropna(subset=["match_date"])
    except (OSError, ValueError, KeyError):
        # No logger in this module by design — it is a CLI that prints its
        # report. Returning the empty mapping is how the failure is surfaced:
        # every model then reads None, which the caller turns into STALE, so an
        # unreadable parquet fails loud instead of passing silently as healthy.
        return out

    for name, path in models.items():
        try:
            trained_on = pd.Timestamp(
                datetime.fromtimestamp(path.stat().st_mtime, UTC)
                .replace(tzinfo=None)
            ).normalize()
        except OSError:
            continue
        out[name] = int((played["match_date"] > trained_on).sum())
    return out


def _active_models() -> Dict[str, Path]:
    """The models the 2026-12 rebuild trains and serving loads
    (weekly_retrain._retrain_auxiliary_models). The O/U pair comes first: they
    are the only models behind a bet. The pre-rebuild list also named
    catboost_latest / lightgbm_latest / xgboost_latest, which nothing trains or
    loads any more: three CRITICALs on every cycle."""
    universal_dir = MODELS_DIR / "universal"
    return {
        "ou_1_5": universal_dir / "over_under" / "ou_1_5_catboost_latest.cbm",
        "ou_2_5": universal_dir / "over_under" / "ou_2_5_catboost_latest.cbm",
        "catboost_no_odds": universal_dir / "catboost_no_odds.cbm",
        "xg_home": universal_dir / "xg_home.cbm",
        "xg_away": universal_dir / "xg_away.cbm",
    }


def check_model_freshness() -> Dict:
    """Check model files exist and aren't stale.

    Only checks ACTIVE production models (not archived checkpoints or experiments).
    Stale artifacts live in data/models/archive/ and are not monitored.
    """
    checks = {}
    active_models = _active_models()
    unseen = _labeled_matches_since_model(active_models)

    for name, path in active_models.items():
        age_hours, age_str = _file_age(path)
        status = "OK"

        if age_hours < 0:
            status = "MISSING"
        elif age_hours > MAX_MODEL_AGE_DAYS * 24:
            # Calendar age alone is NOT staleness. A model goes stale because
            # labeled matches exist that it never trained on — not because the
            # off-season is long. Blind calendar age fired on all seven models
            # for the whole of June/July and drowned the three real signals in
            # the issues list, which is how a monitor stops being read.
            n = unseen.get(name)
            if n is None:
                status = "STALE"          # can't measure — fail loud, not quiet
            elif n >= MIN_UNSEEN_MATCHES_FOR_STALE:
                status = "STALE"

        entry = {
            "exists": path.exists(),
            "age": age_str,
            "status": status,
        }
        if unseen.get(name) is not None:
            entry["unseen_matches"] = unseen[name]
        checks[name] = entry

    return checks


def check_betting_health() -> Dict:
    """Check betting system health from journal stats and drift alerts."""
    result = {"status": "OK", "details": {}}

    # Journal stats — ledger.get_metrics() is the one computation
    try:
        from scripts.betting.ledger import get_metrics
        m = get_metrics(include_alerts=False)
        result["details"]["journal"] = {
            "total_bets": m["record"]["settled_n"] + m["bankroll"]["pending_n"],
            "pending": m["bankroll"]["pending_n"],
            "settled": m["record"]["settled_n"],
            "roi_pct": m["roi"]["all_time_pct"],
            "total_profit": m["roi"]["all_time_profit"],
            "clv_avg_pct": m["clv"]["avg_pct"],
        }
    except Exception as e:
        result["details"]["journal"] = {"error": str(e)}
        m = None

    # Drift alerts from auto_settle
    drift_file = DATA_DIR / "betting" / "drift_alerts.json"
    if drift_file.exists():
        try:
            with open(drift_file) as f:
                drift_data = json.load(f)
            result["details"]["drift"] = {
                "checked_at": drift_data.get("checked_at", "?"),
                "has_critical": drift_data.get("has_critical", False),
                "has_warning": drift_data.get("has_warning", False),
                "alerts": [
                    {"level": a["level"], "message": a["message"]}
                    for a in drift_data.get("alerts", [])
                    if a["level"] in ("CRITICAL", "WARNING")
                ],
            }
            if drift_data.get("has_critical"):
                result["status"] = "CRITICAL"
            elif drift_data.get("has_warning"):
                result["status"] = "WARNING"
        except Exception:
            pass

    # Bankroll — from the same payload
    if m is not None:
        result["details"]["bankroll"] = {
            "current": m["bankroll"]["current"],
            "initial": m["bankroll"]["initial"],
        }

    return result


def check_system_integrity() -> Dict:
    """Check critical imports and file system state."""
    checks = {}

    # Check critical imports
    imports_ok = True
    for module_name in [
        "catboost",
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
    ]:
        try:
            __import__(module_name)
            checks[module_name] = "OK"
        except ImportError:
            checks[module_name] = "MISSING"
            imports_ok = False

    # Check config
    try:
        from config.settings import DATA_DIR
        checks["config"] = "OK"
    except Exception as e:
        checks["config"] = f"ERROR: {e}"

    # Check features.parquet has expected columns
    features_path = DATA_DIR / "features" / "features.parquet"
    if features_path.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(features_path, columns=["match_date", "home_team", "away_team"])
            checks["features_readable"] = f"OK ({len(df)} rows)"
        except Exception as e:
            checks["features_readable"] = f"ERROR: {e}"

    return {"imports_ok": imports_ok, "checks": checks}


def check_model_metadata_consistency() -> Dict:
    """Verify that deployed models match their metadata files.

    Catches KB#19: deployment state uncertainty where model feature counts
    disagree between the model, metadata, and training report.
    """
    result = {"status": "OK", "checks": []}
    universal_dir = MODELS_DIR / "universal"

    # Check catboost_no_odds consistency
    no_odds_model = universal_dir / "catboost_no_odds.cbm"
    no_odds_meta = universal_dir / "catboost_no_odds_metadata.json"
    if no_odds_model.exists() and no_odds_meta.exists():
        try:
            import json

            from catboost import CatBoostClassifier
            model = CatBoostClassifier()
            model.load_model(str(no_odds_model))
            model_n_features = len(model.feature_names_)

            with open(no_odds_meta) as f:
                meta = json.load(f)
            meta_n_features = meta.get("n_features", -1)

            if model_n_features != meta_n_features:
                result["status"] = "WARNING"
                result["checks"].append({
                    "model": "catboost_no_odds",
                    "issue": f"Model has {model_n_features} features but metadata says {meta_n_features}",
                })
            else:
                result["checks"].append({
                    "model": "catboost_no_odds",
                    "status": "OK",
                    "n_features": model_n_features,
                })
        except Exception as e:
            result["checks"].append({
                "model": "catboost_no_odds",
                "issue": f"Could not verify: {e}",
            })

    # Check ensemble consistency
    ensemble_meta = universal_dir / "ensemble" / "ensemble_metadata.json"
    if ensemble_meta.exists():
        try:
            import json
            with open(ensemble_meta) as f:
                meta = json.load(f)
            ens_n_features = len(meta.get("feature_names", []))
            result["checks"].append({
                "model": "ensemble",
                "status": "OK",
                "n_features": ens_n_features,
            })
        except Exception as e:
            result["checks"].append({
                "model": "ensemble",
                "issue": f"Could not verify: {e}",
            })

    # Check deployment_state.json exists and has active_ml_model
    deploy_path = MODELS_DIR / "deployment_state.json"
    if deploy_path.exists():
        try:
            import json
            with open(deploy_path) as f:
                state = json.load(f)
            if "active_ml_model" not in state:
                result["checks"].append({
                    "model": "deployment_state",
                    "issue": "No active_ml_model field — run retrain to populate",
                })
        except Exception:
            pass

    return result


def check_data_quality() -> Dict:
    """Validate content quality of key data files (NaN rates, row counts, schema)."""
    checks = {}

    # Check features.parquet
    features_path = DATA_DIR / "features" / "features.parquet"
    if features_path.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(features_path)
            row_count = len(df)

            # Known-sparse column families: computing a NaN rate over the full
            # history is misleading for them. Pruned 2026-12-05 to the families
            # the frame still carries: the FBref / Sofascore rollups listed here
            # before (adv_roll5, tagg_roll5, gk_roll5, fh, squad rotation, key
            # players, cards / corners rolls) left with their steps.
            SPARSE_PREFIXES = (
                # xG-share-by-zone rollups (open-play, penalty, counter, set-piece):
                # only populated for matches with shot coordinates (2013-14 on).
                "home_xg_share_", "away_xg_share_",
                "home_xg_conceded_share_", "away_xg_conceded_share_",
            )
            dense_cols = [c for c in df.columns if not c.startswith(SPARSE_PREFIXES)]
            nan_rate = float(df[dense_cols].isna().mean().mean()) if dense_cols else 0.0

            status = "OK"
            issues = []

            if row_count < 100:
                status = "WARNING"
                issues.append(f"Low row count: {row_count}")
            if nan_rate > 0.5:
                status = "WARNING"
                issues.append(f"High avg NaN rate: {nan_rate:.1%}")

            # Per-column sparse detection.
            #
            # ">90% NaN all-time" is NOT a fault on its own, and warning on it
            # is what made this check permanent yellow: measured 2026-09-07, all
            # 25 flagged columns were the Sofascore match-stat family, 100%
            # filled for Serie A in BOTH the current and previous season and 0%
            # for the EPL in both (EPL ground truth never carried them). Nine
            # seasons of history dilute that to 2.5%, so a healthy, complete,
            # unchanged column read as broken every single cycle.
            #
            # The fault this check exists to catch is the one CLAUDE.md names as
            # the enrichment-bug detector: a column FILLED HISTORICALLY that goes
            # EMPTY in the season being played (config.SEASONS lag, a frozen
            # derived cache, a hash-vs-canonical key break). So compare each
            # league against ITS OWN previous season and warn only on that.
            #
            # Per league, because this parquet is the SA+EPL union: a Serie
            # A-only family averages ~48% across the mixed current season, which
            # any single threshold decides by coin flip. Per-league, the same
            # family is an unambiguous 1.00 / 0.00.
            REGRESSION_WAS = 0.50   # filled in at least half of last season's rows
            REGRESSION_NOW = 0.10   # ...and effectively absent this season
            col_nan = df[dense_cols].isna().mean()
            sparse_cols = col_nan[col_nan > 0.90].sort_values(ascending=False)

            regressed: list[str] = []       # "col (league)" for the message
            regressed_cols: set[str] = set()  # exact names, never prefix-matched
            seasons = sorted(df["season"].dropna().unique()) if "season" in df.columns else []
            if len(sparse_cols) and len(seasons) >= 2:
                cur_s, prev_s = seasons[-1], seasons[-2]
                # One "league" when the frame is single-league; the real column
                # when it is the union. Either way each group is compared to
                # itself, never to the other league.
                lg = df["league"] if "league" in df.columns else pd.Series("_all", index=df.index)
                cur_mask, prev_mask = df["season"] == cur_s, df["season"] == prev_s
                # Masks hoisted out of the column loop, and each test slices a
                # single Series -- df[mask] would copy all ~1,500 columns once
                # per (column, league) pair.
                windows = []
                for league in lg.dropna().unique():
                    if _is_inactive_league(league):
                        continue
                    in_lg = lg == league
                    prev_i, cur_i = in_lg & prev_mask, in_lg & cur_mask
                    if int(prev_i.sum()) < 20 or int(cur_i.sum()) < 5:
                        continue  # too few rows to tell a gap from a young season
                    windows.append((league, prev_i, cur_i))
                for col in sparse_cols.index:
                    for league, prev_i, cur_i in windows:
                        if (df.loc[prev_i, col].notna().mean() >= REGRESSION_WAS
                                and df.loc[cur_i, col].notna().mean() < REGRESSION_NOW):
                            regressed.append(f"{col} ({league})")
                            regressed_cols.add(col)
                            break
            historical: list[str] = [c for c in sparse_cols.index if c not in regressed_cols]

            if regressed:
                if status == "OK":
                    status = "WARNING"
                issues.append(
                    f"{len(regressed)} column(s) filled last season and empty this "
                    f"season: {', '.join(regressed[:5])}"
                    f"{'...' if len(regressed) > 5 else ''}"
                )

            required = ["home_team", "away_team"]
            missing = [c for c in required if c not in df.columns]
            if missing:
                status = "CRITICAL"
                issues.append(f"Missing columns: {missing}")

            checks["features_quality"] = {
                "status": status,
                "rows": row_count,
                "columns": len(df.columns),
                "nan_rate": round(nan_rate, 3),
                "max_col_nan_rate": round(float(col_nan.max()), 3) if len(col_nan) else 0,
                "sparse_columns": len(sparse_cols),
                "sparse_columns_regressed": len(regressed),
                # Context, deliberately not an issue: >90% NaN across full
                # history while still filled wherever the source carries it.
                "sparse_columns_historical": len(historical),
                # False when the frame has <2 seasons: "did this stop being
                # filled" is unanswerable then, and the aggregator only surfaces
                # issues from WARNING/CRITICAL checks, so it is said here.
                "sparse_columns_evaluated": len(seasons) >= 2,
                "sparse_columns_historical_sample": historical[:5],
                "issues": issues,
            }
        except Exception as e:
            checks["features_quality"] = {"status": "ERROR", "error": str(e)}
    else:
        checks["features_quality"] = {"status": "MISSING"}

    # Feature id-keying guard (2026-07-17): every per-league feature row must be
    # keyed by a canonical matches.parquet id. A re-minted Sofascore numeric id
    # (see DATA_CATALOG features row 2) breaks the join back to matches.parquet
    # AND silently empties the 64 shot features — features/shot_level_xg.py joins
    # canonical-only (_map_to_canonical), so a numeric-keyed row receives ZERO
    # shot columns, not partial NaN. Classify by membership in matches.parquet
    # (ground truth), NEVER by id shape: an FBref hash can be all-digits, so a
    # .isdigit() test would false-positive.
    try:
        import pandas as pd

        from config.leagues import ACTIVE_LEAGUES
        matches_path = DATA_DIR / "parsed" / "matches.parquet"
        if matches_path.exists():
            mdf = pd.read_parquet(matches_path, columns=["match_id", "league", "season"])
            cur = str(mdf["season"].dropna().astype(str).max())  # self-updating; no hardcoded season
            per_league = {}
            keying_issues = []
            levels = []
            for league in ACTIVE_LEAGUES:
                fpath = DATA_DIR / "features" / f"features_{league}.parquet"
                if not fpath.exists():
                    continue
                fdf = pd.read_parquet(fpath, columns=["match_id", "season"])
                canon = set(
                    mdf.loc[(mdf["league"] == league) & (mdf["season"] == cur), "match_id"].astype(str)
                )
                feats = set(fdf.loc[fdf["season"] == cur, "match_id"].astype(str))
                orphans = feats - canon
                per_league[league] = {"feature_rows": len(feats), "orphan_ids": len(orphans)}
                if orphans:
                    # >1 full matchweek (10) mis-keyed = systemic revert of the
                    # derived layer, not the documented transient new-match window
                    # (a match added from Sofascore before its weekly FBref report
                    # lands; self-heals at the Monday backfill).
                    lvl = "CRITICAL" if len(orphans) > 10 else "WARNING"
                    levels.append(lvl)
                    note = (
                        "systemic re-mint — derived layer reverted to Sofascore keys; "
                        "64 shot features silently empty for these rows"
                        if lvl == "CRITICAL"
                        else "likely transient new-match window before the weekly FBref backfill"
                    )
                    keying_issues.append(
                        f"{league}: {len(orphans)}/{len(feats)} current-season feature match_id(s) "
                        f"absent from matches.parquet — {note}: {', '.join(sorted(orphans)[:3])}"
                    )
            checks["feature_id_keying"] = {
                "status": "CRITICAL" if "CRITICAL" in levels else ("WARNING" if levels else "OK"),
                "current_season": cur,
                "per_league": per_league,
                "issues": keying_issues,
            }
    except Exception as e:
        checks["feature_id_keying"] = {"status": "ERROR", "error": str(e)}

    # Check predictions probability sums
    preds_path = DATA_DIR / "upcoming" / "predictions.json"
    if preds_path.exists():
        try:
            with open(preds_path) as f:
                preds = json.load(f)
            bad_sums = 0
            total = 0
            pred_list = preds.get("predictions", []) if isinstance(preds, dict) else preds
            for p in pred_list:
                if isinstance(p, dict):
                    # Support multiple formats: flat keys, nested "probabilities" dict
                    probs = p.get("probabilities", {}) if isinstance(p.get("probabilities"), dict) else {}
                    h = probs.get("home") or p.get("prob_home") or p.get("prob_H")
                    d = probs.get("draw") or p.get("prob_draw") or p.get("prob_D")
                    a = probs.get("away") or p.get("prob_away") or p.get("prob_A")
                    if h is not None and d is not None and a is not None:
                        total += 1
                        s = float(h) + float(d) + float(a)
                        if abs(s - 1.0) > 0.05:
                            bad_sums += 1
            checks["prediction_probs"] = {
                "status": "WARNING" if bad_sums > 0 else "OK",
                "total": total,
                "bad_probability_sums": bad_sums,
            }
        except Exception as e:
            checks["prediction_probs"] = {"status": "ERROR", "error": str(e)}

    # Predictions against prices is the validator's question
    # (data_validator._check_cross_coverage, read at every pipeline run). A
    # second version lived here: the slate against odds.json name by name, every
    # prediction expected to be priced, two rounds ahead, when the free file
    # prices one. It said WARNING on every keyless run ("missing odds for 10")
    # and nobody saw it, because it carried no `issues` list. Deleted 2026-12-05.

    return checks


def _mapping_coverage(mapping_path: Path, index_path: Path) -> Dict:
    """Finished matches of the ESPN record that the id mapping does not hold.

    The record's tables are keyed on ESPN's event id, the features on the
    canonical match id, and ``match_id_mapping.parquet`` is the only join
    (``sofascore_id`` = the event id). A match missing from it has shots,
    incidents and half-time stats on disk that every reader inner-joins away,
    with no error anywhere.

    The check that stood here until 2026-12-05 warned only when NO row had an
    id. That day the file held ids for 2,281 of the record's 6,209 matches
    (it predated the archive's extension back to 2010-11) and the check said
    OK, while 64 shot-quality columns were blank before 2020-21.
    """
    if not mapping_path.exists():
        return {"status": "MISSING", "issues": ["match_id_mapping.parquet missing"]}
    try:
        import pandas as pd

        mapping = pd.read_parquet(mapping_path)
        mapped = set(mapping["sofascore_id"].dropna().astype(str)) if "sofascore_id" in mapping.columns else set()
        out: Dict = {"status": "OK", "issues": [], "rows": int(len(mapping)), "with_event_id": len(mapped)}
        if not index_path.exists():
            if not mapped:
                out["status"] = "WARNING"
                out["issues"].append("no row of match_id_mapping.parquet carries an event id: no shot, "
                                     "incident or half-time stat reaches a feature")
            return out
        index = pd.read_parquet(index_path, columns=["event_id", "season"])
        stranded = index[~index["event_id"].astype(str).isin(mapped)]
        out["record_matches"] = int(len(index))
        out["stranded"] = int(len(stranded))
        if len(stranded):
            seasons = sorted(stranded["season"].astype(str).unique())
            span = seasons[0] if len(seasons) == 1 else f"{seasons[0]} to {seasons[-1]}"
            out["status"] = "WARNING"
            out["issues"].append(
                f"{len(stranded)} of {len(index)} matches of the ESPN record ({span}) are not in "
                "match_id_mapping.parquet: their shots, incidents and half-time stats reach no feature "
                "(python -m scripts.data.build_espn_record rebuilds it and says why a match has no row)"
            )
        return out
    except Exception as e:  # noqa: BLE001 - a health check reports, it never raises
        return {"status": "ERROR", "error": str(e), "issues": []}


def check_silent_failures() -> Dict:
    """Assert against the silent-failure classes found in the 2026-05-31 data-layer
    diagnostic — failures that left every other health check GREEN while the
    pipeline rotted. Each assertion here corresponds to a real failure observed:

      - mapping sofascore_id 0 per league   -> EPL features silently dropped
      - odds-gate timestamp unparseable      -> tz bug, swallowed, wake-storm burn
      - past-dated matches with null result  -> results pipeline silently stalled
      - predictions not varying across slate  -> model fell back to constants

    Severity rule (avoid alert fatigue): CRITICAL only for "the pipeline is
    lying about working" (dead model / swallowed-error timestamp). Coverage and
    staleness are WARNING (real but recoverable).
    """
    checks: Dict = {}

    # --- 1. Every match of the record reaches the features (the join is sofascore_id) ---
    checks["mapping_coverage"] = _mapping_coverage(
        DATA_DIR / "parsed" / "match_id_mapping.parquet", DATA_DIR / "external" / "espn" / "matches.parquet"
    )

    # --- 2. Odds-gate timestamp must PARSE and COMPARE (the swallowed tz bug) ---
    # The tz regression made needs_odds_refresh() raise TypeError internally,
    # get caught, and silently always-refresh. Assert the freshness math actually
    # works rather than throwing — a populated timestamp must not render "unknown".
    state_path = DATA_DIR / "pipeline_state.json"
    if state_path.exists():
        try:
            from scripts.pipeline.pipeline_state import get_state_summary, needs_odds_refresh
            with open(state_path) as f:
                state = json.load(f)
            summary = get_state_summary(state)
            issues = []
            status = "OK"
            # A populated last_odds_fetch that summarizes to "unknown" == a parse/tz crash.
            if state.get("last_odds_fetch") and summary.get("last_odds_fetch") == "unknown":
                status = "CRITICAL"
                issues.append(
                    "last_odds_fetch is populated but un-summarizable — timestamp parse/tz "
                    "comparison is crashing (the swallowed bug that burns Odds API credits)"
                )
            # Exercise the gate itself; a raised+swallowed error would surface as a crash here.
            _ = needs_odds_refresh(state)
            checks["odds_gate_timestamp"] = {"status": status, "issues": issues}
        except Exception as e:
            checks["odds_gate_timestamp"] = {
                "status": "CRITICAL",
                "issues": [f"odds-gate freshness math raised {type(e).__name__}: {e}"],
            }

    # --- 3. Results staleness, season-aware (past-dated match with no result) ---
    # Calendar-age alarms fire every off-season; instead assert on the
    # unambiguous signal: a match whose date is in the past but has no score.
    matches_path = DATA_DIR / "parsed" / "matches.parquet"
    if matches_path.exists():
        try:
            import pandas as pd
            m = pd.read_parquet(matches_path)
            # match_date is a naive date (midnight); the clock is aware. Compare
            # naive-UTC to naive-UTC, and give a match its own day plus the
            # overnight ingest before calling it unresulted.
            m["match_date"] = pd.to_datetime(m["match_date"], errors="coerce", utc=True).dt.tz_localize(None)
            now = pd.Timestamp(now_utc().replace(tzinfo=None)) - pd.Timedelta(36, unit="h")
            issues = []
            status = "OK"
            detail = {}
            leagues = m["league"].unique() if "league" in m.columns else ["(none)"]
            for lg in leagues:
                if _is_inactive_league(lg):
                    continue
                sub = m[m["league"] == lg] if "league" in m.columns else m
                past_no_result = sub[
                    (sub["match_date"] < now) & (sub["home_score"].isna())
                ]
                n = int(len(past_no_result))
                detail[f"{lg}_past_unresulted"] = n
                if n > 0:
                    status = "WARNING"
                    issues.append(
                        f"{lg}: {n} past-dated matches with no result — results pipeline stalled "
                        f"(latest missing: {past_no_result['match_date'].max().date() if n else '-'})"
                    )
            checks["results_staleness"] = {"status": status, "issues": issues, **detail}
        except Exception as e:
            checks["results_staleness"] = {"status": "ERROR", "error": str(e), "issues": []}

    # --- 4. Predictions must VARY (constant fallback = dead model) ---
    # prediction_probs already checks sums==1; a constant 0.33/0.33/0.33 fallback
    # passes that. Assert dispersion across the slate instead.
    preds_path = DATA_DIR / "upcoming" / "predictions.json"
    if preds_path.exists():
        try:
            import statistics
            with open(preds_path) as f:
                preds = json.load(f)
            pred_list = preds.get("predictions", []) if isinstance(preds, dict) else preds
            home_probs = []
            for p in pred_list:
                if isinstance(p, dict):
                    probs = p.get("probabilities", {}) if isinstance(p.get("probabilities"), dict) else {}
                    h = probs.get("home") or p.get("prob_home") or p.get("prob_H")
                    if h is not None:
                        home_probs.append(float(h))
            issues = []
            status = "OK"
            stdev = round(statistics.pstdev(home_probs), 4) if len(home_probs) > 1 else None
            # Need at least 3 matches to judge dispersion; below that it's not conclusive.
            if len(home_probs) >= 3 and stdev is not None and stdev < 0.01:
                status = "CRITICAL"
                issues.append(
                    f"predictions show ~no variance across {len(home_probs)} matches "
                    f"(home-prob stdev {stdev}) — model likely fell back to constants"
                )
            checks["predictions_vary"] = {
                "status": status, "issues": issues,
                "n": len(home_probs), "home_prob_stdev": stdev,
            }
        except Exception as e:
            checks["predictions_vary"] = {"status": "ERROR", "error": str(e), "issues": []}

    return checks


CALIB_BINS = 10
CALIB_MIN_BIN = 5


def _confidence_ece(probs: list, hits: list) -> Tuple[float, int]:
    """10-bin confidence-ECE on the argmax class; bins under CALIB_MIN_BIN skipped.

    Module level so the null floor below can be pinned against it in a test —
    the two implement the same binning and must not drift apart.
    """
    n = len(probs)
    total, bins_used = 0.0, 0
    for b in range(CALIB_BINS):
        sel = [i for i, q in enumerate(probs) if int(min(q, 0.999) * CALIB_BINS) == b]
        if len(sel) < CALIB_MIN_BIN:
            continue
        bins_used += 1
        conf = sum(probs[i] for i in sel) / len(sel)
        acc_ = sum(hits[i] for i in sel) / len(sel)
        total += abs(conf - acc_) * len(sel) / n
    return total, bins_used


def _calibration_null_floor(
    probs: list, sims: int = 2000, seed: int = 20260825
) -> Tuple[float, float, float]:
    """The ECE this estimator returns for a PERFECTLY calibrated model at this n.

    ECE sums |conf - acc|, so per-bin sampling noise always ADDS and never
    cancels: the estimator is biased upward, badly at small n. Measured
    2026-08-25 at n=100 with the live confidence distribution, a perfect model
    scores a median ECE of 0.079 — so the old fixed 0.06 WARNING fired on 76%
    of perfectly calibrated models and the 0.10 CRITICAL on 25%. Comparing
    against a fixed constant was measuring the window size, not the model.

    Drawing each outcome as Bernoulli(conf) IS a perfectly calibrated model by
    construction, so the resulting spread is exactly the floor at this n and
    this confidence distribution. Reusing the observed `probs` keeps the bin
    structure identical between null and observation.

    Seeded on purpose: an unattended monitor must not flap between runs on
    identical data.

    Returns (median, p90, p99).
    """
    import numpy as np

    p_arr = np.asarray(probs, dtype=float)
    n = p_arr.size
    bin_of = (np.minimum(p_arr, 0.999) * CALIB_BINS).astype(int)
    rng = np.random.default_rng(seed)
    # (sims, n) of perfectly-calibrated outcomes.
    draws = rng.random((sims, n)) < p_arr
    total = np.zeros(sims, dtype=float)
    for b in range(CALIB_BINS):
        sel = np.flatnonzero(bin_of == b)
        if sel.size < CALIB_MIN_BIN:
            continue
        conf = float(p_arr[sel].mean())
        acc = draws[:, sel].mean(axis=1)
        total += np.abs(conf - acc) * sel.size / n
    return (
        float(np.median(total)),
        float(np.percentile(total, 90)),
        float(np.percentile(total, 99)),
    )


def check_calibration_drift() -> Dict:
    """Rolling live-calibration check on archived pre-kickoff 1X2 predictions.

    Computes 10-bin confidence-ECE over the most recent CALIB_WINDOW archived
    predictions that joined to a real result (same leak-free join the Track
    Record page uses: archived_at < kickoff snapshots only). A model can stay
    accurate while its probabilities drift — this catches the drift between
    retrains.

    Thresholds are NOT constants. ECE is biased upward at small n, so the
    observation is compared against the floor a perfectly calibrated model
    produces at this same n and confidence distribution (see
    _calibration_null_floor): above the null p90 = WARNING, above the null p99
    = CRITICAL. Fewer than CALIB_MIN_N graded predictions = SKIP, and so does a
    window whose newest entry is over CALIB_MAX_AGE_DAYS old — an ECE computed
    entirely on last season is not live drift no matter how it is thresholded.

    Grades the archived ``betting_probabilities`` (the number the betting
    layer reads), else the displayed ``probabilities``. The two are the same
    number since 2026-12-05 (the served 1X2 is the model's, nothing laid over
    it); on older archive rows the display carried a draw boost and a
    temperature (ECE ~0.11 by design) and is labelled when it is all a row
    has. display_ece is reported informationally either way.
    """
    CALIB_WINDOW = 100
    CALIB_MIN_N = 60
    # Gates the NEWEST graded entry, not the oldest: a 100-match window always
    # spans ~2.5 months of fixtures, but its newest entry going stale means the
    # archive stopped joining to results (off-season, or a broken pipeline).
    # Longest in-season gap is an international break, ~2 weeks.
    CALIB_MAX_AGE_DAYS = 30
    out: dict = {"status": "SKIP", "n": 0, "ece": None, "window": CALIB_WINDOW}
    try:
        import pandas as pd

        arch_path = DATA_DIR / "upcoming" / "predictions_archive.json"
        if not arch_path.exists():
            out["reason"] = "no predictions archive"
            return {"calibration_1x2": out}
        with open(arch_path) as f:
            arch = json.load(f)
        m = pd.read_parquet(
            DATA_DIR / "parsed" / "matches.parquet",
            columns=["match_date", "home_team", "away_team", "home_score", "away_score"],
        ).dropna(subset=["home_score", "away_score"])
        m["key"] = (m["home_team"] + " vs " + m["away_team"] + "_"
                    + pd.to_datetime(m["match_date"]).dt.strftime("%Y-%m-%d"))
        res = {r["key"]: (int(r["home_score"]), int(r["away_score"]))
               for _, r in m.iterrows()}

        def _money_probs(p: dict) -> tuple[dict | None, str]:
            bp = p.get("betting_probabilities") or {}
            if bp.get("home"):
                return bp, "betting_probabilities"
            disp = p.get("probabilities") or {}
            return (disp or None), "display"

        graded, graded_disp, layers = [], [], {}
        for k, p in (arch or {}).items():
            if k not in res:
                continue
            hs, as_ = res[k]
            act = "home" if hs > as_ else ("away" if as_ > hs else "draw")
            # the window is the latest forecasts: when each was MADE (rows from
            # before 2026-12-05 only say when they were copied to the archive)
            made = p.get("made_at") or p.get("archived_at", "")
            money, layer = _money_probs(p)
            if money:
                call = max(money, key=money.get)
                graded.append((made, float(money[call]), int(call == act)))
                layers[layer] = layers.get(layer, 0) + 1
            disp = p.get("probabilities") or {}
            if disp:
                dcall = max(disp, key=disp.get)
                graded_disp.append((made, float(disp[dcall]), int(dcall == act)))
        graded.sort()
        window = [(g[1], g[2]) for g in graded[-CALIB_WINDOW:]]
        out["n"] = len(window)
        out["layers"] = layers
        if len(window) < CALIB_MIN_N:
            out["reason"] = f"only {len(window)} graded predictions (< {CALIB_MIN_N})"
            return {"calibration_1x2": out}

        # How old is the freshest thing in this window? Without this the check
        # reported a May number as live drift every 30 minutes all summer.
        age_days = _iso_age_days(graded[-1][0])
        out["newest_graded_age_days"] = (
            round(age_days, 1) if age_days is not None else None
        )
        if age_days is not None and age_days > CALIB_MAX_AGE_DAYS:
            out["reason"] = (
                f"newest graded prediction is {age_days:.0f}d old "
                f"(> {CALIB_MAX_AGE_DAYS}d) — no recent calibration to measure"
            )
            return {"calibration_1x2": out}

        probs = [w[0] for w in window]
        hits = [w[1] for w in window]
        ece, bins_used = _confidence_ece(probs, hits)
        out["ece"] = round(ece, 4)
        out["bins_used"] = bins_used

        null_med, null_p90, null_p99 = _calibration_null_floor(probs)
        out["null_ece_median"] = round(null_med, 4)
        out["null_ece_p90"] = round(null_p90, 4)
        out["null_ece_p99"] = round(null_p99, 4)
        out["ece_excess"] = round(ece - null_med, 4)

        graded_disp.sort()
        dwin = [(g[1], g[2]) for g in graded_disp[-CALIB_WINDOW:]]
        if len(dwin) >= CALIB_MIN_N:
            out["display_ece"] = round(  # informational only
                _confidence_ece([g[0] for g in dwin], [g[1] for g in dwin])[0], 4
            )
        out["status"] = ("CRITICAL" if ece > null_p99 else
                         "WARNING" if ece > null_p90 else "OK")
    except Exception as e:
        out["status"] = "SKIP"
        out["reason"] = f"check failed: {e}"
    return {"calibration_1x2": out}


LINEUP_PROBE_HOURS = 30.0      # a matchday is "near" when a Serie A kickoff is inside this
# a sheet is DUE when kickoff is this close: one definition, the fetcher's own
from scraper.lineup_fetcher import SHEET_DUE_MIN as LINEUP_DUE_MIN  # noqa: E402


def _upcoming_serie_a_kickoffs(now: datetime) -> List[Tuple[str, datetime]]:
    """[(match_key, kickoff_utc)] from odds_full.json, sorted."""
    out = []
    try:
        matches = json.loads((DATA_DIR / "upcoming" / "odds_full.json").read_text()).get("matches", {})
    except (OSError, ValueError):
        return out
    for mk, info in matches.items():
        ct = (info or {}).get("commence_time")
        if not ct:
            continue
        try:
            dt = datetime.fromisoformat(str(ct).replace("Z", "+00:00"))
        except ValueError:
            continue
        out.append((mk, dt if dt.tzinfo else dt.replace(tzinfo=UTC)))
    return sorted(out, key=lambda x: x[1])


def check_lineup_sources(now: datetime | None = None, probe=None) -> Dict:
    """Is the lineup chain alive BEFORE it is needed, and did it deliver when it was?

    2026-09-05: every source was dead for a whole matchday and the only trace was a
    log line. Two questions, both answered here every health cycle:
      (a) reachability — one free GET to ESPN's scoreboard (the key-free backup) when a
          Serie A kickoff is inside LINEUP_PROBE_HOURS; a failure is CRITICAL on a
          matchday because the chain's other links are known-dead on this network;
      (b) delivery — data/upcoming/lineup_chain_status.json (written by every fetch
          run): a match inside LINEUP_DUE_MIN of kickoff, or kicked off in the last
          3h, with no team sheet is CRITICAL and carries the chain's own reason.
    `probe` is injectable for tests; default is the real ESPN request."""
    now = now or datetime.now(UTC)
    kicks = _upcoming_serie_a_kickoffs(now)
    near = [(mk, dt) for mk, dt in kicks if -3 * 3600 <= (dt - now).total_seconds() <= LINEUP_PROBE_HOURS * 3600]
    out: Dict = {"status": "OK", "matchday_near": bool(near), "espn": None, "missing_sheets": [], "reason": None}
    if not near:
        return out
    # (a) reachability
    if probe is None:
        def probe():
            import requests
            r = requests.get("https://site.api.espn.com/apis/site/v2/sports/soccer/ita.1/scoreboard",
                             params={"dates": now.strftime("%Y%m%d")}, timeout=15)
            return r.status_code
    try:
        code = probe()
    except Exception as e:  # noqa: BLE001 - a probe failure IS the finding
        code = f"error: {str(e)[:80]}"
    out["espn"] = code
    if code != 200:
        out["status"] = "CRITICAL"
        out["reason"] = f"ESPN scoreboard -> {code} with a Serie A kickoff inside {LINEUP_PROBE_HOURS:.0f}h"
    # (b) delivery
    try:
        rep = json.loads((DATA_DIR / "upcoming" / "lineup_chain_status.json").read_text())
    except (OSError, ValueError):
        rep = {}
    from scraper.lineup_fetcher import fresh_sheets

    # the sheets on file, not the last run's alone: a later run for another
    # kickoff does not return this match's sheet again
    sheets = set(fresh_sheets(DATA_DIR / "upcoming" / "confirmed_lineups.json", now))
    sheets |= set(rep.get("confirmed") or [])
    due = [mk for mk, dt in near if (dt - now).total_seconds() <= LINEUP_DUE_MIN * 60 and mk not in sheets]
    if due:
        out["missing_sheets"] = due
        out["status"] = "CRITICAL"
        if rep.get("reason"):
            why = rep["reason"]
        elif rep.get("checked_at"):
            why = f"the last fetch run, {str(rep['checked_at'])[:16]}Z, had sheets for other matches only"
        else:
            why = "no fetch run on file"
        out["reason"] = (out["reason"] + " · " if out["reason"] else "") + \
            f"no team sheet for {', '.join(due)} ({why})"
    return out


STATS_GRACE_HOURS = 14.0   # the evening (20:00) and morning (08:00) runs both get a chance


def _serie_a_fixtures_kicked_off(now: datetime, min_age_s: float, max_age_s: float,
                                 with_id: bool = False) -> List[Tuple]:
    """[(date, home, away)] of Serie A fixtures whose kickoff lies between
    `min_age_s` and `max_age_s` ago, from the cached fixture file (known weeks
    ahead, so no check built on it depends on Sofascore being up). Canceled /
    postponed fixtures keep their original timestamp forever and are excluded."""
    from scripts.utils.match_timing import _sofascore_fixture_files
    fx_path = next(p for p, lg in _sofascore_fixture_files() if lg == "serie_a")
    raw = json.loads(fx_path.read_text())
    fixtures = raw if isinstance(raw, list) else next(v for v in raw.values() if isinstance(v, list))
    out = []
    for f in fixtures:
        ts = f.get("startTimestamp")
        if not ts:
            continue
        ko = datetime.fromtimestamp(int(ts), tz=UTC)
        if (f.get("status") or {}).get("type") in ("canceled", "postponed"):
            continue
        if min_age_s <= (now - ko).total_seconds() <= max_age_s:
            item = (ko.strftime("%Y-%m-%d"), (f.get("homeTeam") or {}).get("name"), (f.get("awayTeam") or {}).get("name"))
            out.append(item + (f.get("id"),) if with_id else item)
    return out


PICKS_JOURNAL_GRACE_MIN = 30.0   # the T-30 run is the last chance to journal a pick


def check_picks_journal_activity(now: datetime | None = None) -> Dict:
    """Did the T-30 path paper-journal anything for the Serie A matches that
    kicked off in the last 24h? The T-30 run is a child process
    (`run_full_pipeline --pre-kickoff`, stdout captured by the scheduler), so
    a pick engine that raises, or one that never ran, is invisible unless
    something reads the outcome; on 2026-09-05 Roma–Atalanta journaled
    nothing and only a by-hand log read said why. WARNING, never CRITICAL: a
    slate where no angle beats its price is legal, just rare with 40+ priced
    rows a match."""
    now = now or datetime.now(UTC)
    try:
        due = _serie_a_fixtures_kicked_off(now, PICKS_JOURNAL_GRACE_MIN * 60, 24 * 3600)
    except (OSError, ValueError, StopIteration) as e:
        return {"status": "WARNING", "detail": f"fixture file unreadable: {e}"}
    if not due:
        return {"status": "OK", "detail": "no Serie A kickoff in the last 24h"}
    try:
        bets = json.loads((DATA_DIR / "betting" / "picks_journal.json").read_text()).get("bets", {})
    except (OSError, ValueError):
        bets = {}
    dates = sorted({d for d, _, _ in due})
    n = sum(1 for b in bets.values() if str(b.get("date") or "")[:10] in dates)
    if n == 0:
        return {"status": "WARNING", "dates": dates, "n_matches": len(due),
                "detail": f"{len(due)} Serie A match(es) kicked off on {', '.join(dates)} and the T-30 path "
                          "journaled no paper pick — grep logs/pipeline.log for 'Pick engine' / 'Picks:' "
                          "around T-30 (the child's output is captured, not in the monitor log)"}
    return {"status": "OK", "dates": dates, "n_matches": len(due), "n_journaled": n,
            "detail": f"{n} paper pick(s) journaled for {len(due)} Serie A match(es) on {', '.join(dates)}"}


PRICED_ROWS_PENDING_H = 38.0        # a two-hour match that finished 36 hours ago
PRICED_ROWS_LOOKBACK_DAYS = 14.0    # an old fixture nobody can grade is not said for ever


def check_priced_rows(now: datetime | None = None) -> Dict:
    """Is the priced-row record (scripts/betting/priced_rows.py) being kept
    and graded? Its two writers run inside other jobs (the T-30 child process
    records, the settlement job grades), each behind a guard that logs and goes
    on, so a step that raises or never runs shows nowhere else. WARNING when:
    the table cannot be read (nothing is recorded or graded until it is moved
    aside); a Serie A match kicked off in the last 24h with per-event prices on
    file and no row recorded for it; player rows of a match that finished 36h
    ago can be graded from the player table and are still pending."""
    from scripts.betting import priced_rows

    now = now or datetime.now(UTC)
    table, problem = priced_rows.read_table()
    if problem:
        return {"status": "WARNING", "unreadable": problem,
                "detail": f"the priced-row table cannot be read ({problem}): no row is recorded or graded until "
                          f"{priced_rows.PRICED_ROWS_PATH.name} is moved aside"}
    try:
        unrecorded = sorted(
            e["match"] for e in priced_rows.events_priced_on_file()
            if 0 <= (now - e["kickoff"]).total_seconds() <= 24 * 3600
            and not priced_rows.holds_fixture(table, e["match"], e["kickoff"]))
        overdue = priced_rows.overdue_player_rows(table, now, older_than_h=PRICED_ROWS_PENDING_H,
                                                  newer_than_days=PRICED_ROWS_LOOKBACK_DAYS)
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so (run_health_check reads ERROR)
        return {"status": "ERROR", "error": f"{type(e).__name__}: {e}"}
    said = []
    if unrecorded:
        said.append(f"{len(unrecorded)} Serie A match(es) kicked off with per-event prices on file and no priced row "
                    f"recorded ({'; '.join(unrecorded)}): grep logs/pipeline.log for 'Priced row' around T-30")
    if overdue["gradable"]:
        said.append(f"{overdue['gradable']} player row(s) of {len(overdue['matches'])} match(es) that finished more "
                    f"than 36h ago can be graded and are still pending ({'; '.join(overdue['matches'])}): the "
                    "settlement job's priced-row step is not running (grep logs for 'Priced rows')")
    n_rows = 0 if table is None else int(len(table))
    out = {"n_rows": n_rows, "unrecorded": unrecorded, "overdue_gradable": overdue["gradable"],
           "overdue_waiting": overdue["waiting"]}
    if said:
        return {"status": "WARNING", **out, "detail": "; ".join(said)}
    return {"status": "OK", **out,
            "detail": f"{n_rows} priced rows on file; every fixture with prices was recorded and nothing gradable "
                      "is overdue"}


def check_match_record_completeness(now: datetime | None = None) -> Dict:
    """Does every Serie A match finished more than STATS_GRACE_HOURS ago (last
    7 days) have incident rows AND team stats on its ground-truth row? Under
    the Sofascore API challenge both endpoints answer nothing, the ingest
    writes a score-only row, the detector then sees the match as done, and
    nothing retries: nine of 21 finished 2026-27 matches had no incidents and
    six rows no possession before 2026-09-05. matchday_updater.heal_from_espn
    fills both from ESPN on every run; this check says when it did not.
    WARNING: the goal-process timeline, card counts and rolling shot/corner
    features are model inputs, not money inputs."""
    now = now or datetime.now(UTC)
    try:
        import pandas as pd

        from config.team_names import normalize_team
        played = _serie_a_fixtures_kicked_off(now, STATS_GRACE_HOURS * 3600, 7 * 86400, with_id=True)
        if not played:
            return {"status": "OK", "detail": "no Serie A match past the stats grace in the last 7 days"}
        inc_path = DATA_DIR / "external" / "sofascore" / "match_incidents.parquet"
        with_incidents: set = set()
        if inc_path.exists():
            with_incidents = set(pd.read_parquet(inc_path, columns=["match_id"])["match_id"].unique())
        gt_path = DATA_DIR / "parsed" / "matches.parquet"
        gt = pd.read_parquet(gt_path, columns=["match_date", "home_team", "away_team", "league",
                                                "home_score", "home_possession"]) if gt_path.exists() else pd.DataFrame()
        rows = {}
        if len(gt):
            gt = gt[gt["league"] == "serie_a"]
            dates = gt["match_date"].astype(str).str[:10]
            for d, h, a, sc, poss in zip(dates, gt["home_team"], gt["away_team"], gt["home_score"], gt["home_possession"]):
                rows[(d, h, a)] = (sc, poss)
        gaps = []
        for d, h, a, fid in played:
            key = (d, normalize_team(h or ""), normalize_team(a or ""))
            what = []
            if fid not in with_incidents:
                what.append("no incidents")
            row = rows.get(key)
            if row is None or pd.isna(row[0]):
                what.append("no ground-truth row")
            elif pd.isna(row[1]):
                what.append("no team stats")
            if what:
                gaps.append(f"{key[1]}-{key[2]} {d} ({', '.join(what)})")
        if gaps:
            return {"status": "WARNING", "count": len(gaps), "matches": gaps,
                    "detail": f"{len(gaps)} of {len(played)} finished match(es) incomplete: "
                              f"{'; '.join(gaps[:4])}{' ...' if len(gaps) > 4 else ''} "
                              f"— run matchday_updater --heal-espn (Sofascore challenged?)"}
        return {"status": "OK", "detail": f"{len(played)}/{len(played)} finished matches have incidents and team stats"}
    except Exception as e:  # noqa: BLE001
        return {"status": "WARNING", "detail": f"match record check failed: {e}"}



def check_live_loop(status: dict | None = None, window_open: bool | None = None) -> dict:
    """The live loop process (com.seriea-pipeline.live-loop, KeepAlive) must
    always have a fresh heartbeat in data/monitoring/live_loop_status.json.
    Dead outside the arming window = WARNING (launchd should have restarted
    it); dead while a kickoff is inside the window = CRITICAL (no goal pings,
    no live odds, and the /live page would say "idle" for a match on the pitch)."""
    from scripts.data.live_monitor import LIVE_LOOP_STALE_SEC, live_window_open, read_live_loop_status
    st = status if status is not None else read_live_loop_status()
    if st.get("alive"):
        return {"status": "OK", "detail": f"live loop alive (pid {st.get('pid')}, "
                                         f"{'polling' if st.get('active') else 'idle'}, "
                                         f"heartbeat {st.get('heartbeat_age_s')}s ago)"}
    age = st.get("heartbeat_age_s")
    why = ("live loop has never written a heartbeat" if age is None
           else f"live loop heartbeat {age}s old (stale after {LIVE_LOOP_STALE_SEC}s)")
    near = window_open if window_open is not None else live_window_open()
    if near:
        return {"status": "CRITICAL", "detail": why + " while a kickoff is inside the arming window — "
                                                "no goal pings, no live odds; check com.seriea-pipeline.live-loop"}
    return {"status": "WARNING", "detail": why + " (KeepAlive should have restarted it: "
                                                 "launchctl list | grep live-loop)"}


LIVE_ENGINE_SILENT_S = 30  # the engine rewrites a followed match's file at least once a second
LIVE_ENGINE_UNFOLLOWED_S = 300  # armed this long with no file written: the engine follows nothing


def check_live_engine(now: float | None = None, loop: dict | None = None, state_dir=None) -> dict:
    """The in-play engine (``scripts/data/live_engine.py``) runs inside the
    live loop while it is armed and writes one file per followed match. Its
    feed errors went only to the log; the page shows its last file. Named
    here: an armed loop with no file written for LIVE_ENGINE_UNFOLLOWED_S (no
    match found on ESPN's scoreboard, or the engine did not start), a match
    still on whose file stopped moving, and a match on the pitch the engine
    gives no number for (no baseline, every score feed quiet)."""
    import json as _json
    import time as _time

    from scripts.data import live_engine
    from scripts.data.live_monitor import read_live_loop_status

    now = _time.time() if now is None else now
    st = loop if loop is not None else read_live_loop_status()
    folder = state_dir if state_dir is not None else live_engine.STATE_DIR
    armed = bool(st.get("alive") and st.get("active"))
    files = sorted(folder.glob("*.json")) if folder.exists() else []
    recent = [f for f in files if now - f.stat().st_mtime < 6 * 3600]
    problems = []
    for f in recent:
        try:
            d = _json.loads(f.read_text())
        except (OSError, ValueError):
            problems.append(f"{f.name} cannot be read")
            continue
        if d.get("fair_status") == "over":
            continue
        age = now - f.stat().st_mtime
        name = f"{d.get('home')} v {d.get('away')}"
        if armed and age > LIVE_ENGINE_SILENT_S:
            problems.append(f"{name}: the engine's file is {age:.0f}s old with the live loop armed (the engine stopped)")
        elif not armed:
            continue
        elif d.get("fair_status") in ("no_baseline", "stale"):
            problems.append(f"{name}: no live number ({d.get('fair_status')}: {d.get('fair_note')})")
    newest = max((f.stat().st_mtime for f in files), default=None)
    # the loop arms at T-5 and the engine follows a match from T-10: a file is written within seconds of arming
    if armed and (newest is None or now - newest > LIVE_ENGINE_UNFOLLOWED_S):
        problems.append("the live loop is armed and the in-play engine has written no match for 5 minutes")
    if problems:
        return {"status": "WARNING", "detail": "; ".join(problems)}
    return {"status": "OK", "detail": f"{len(recent)} match file(s) of the last 6h" + (", armed" if armed else "")}


SERVICE_SILENT_MAX_S = 15 * 60     # a service says which code it runs about once a minute
SERVICE_BEHIND_MAX_H = 3.0         # longer than a matchday's live window: it never found an idle minute
SERVICE_UNCOMMITTED_MAX_H = 24.0   # a change left uncommitted this long is not work in hand, it was forgotten


def check_services_run_the_code_on_disk(now: float | None = None) -> Dict:
    """The processes launchd keeps alive (dashboard, live loop, Telegram bot)
    run the code they were started with; a scheduled job reads it at every run.

    Each says about once a minute which of its modules changed on disk since
    it began (``scripts.utils.service_code``) and ends itself, to be started
    again, at the first minute with nothing in hand. So "behind" is normally a
    state of a minute. This names the cases where it is not: a service behind
    for SERVICE_BEHIND_MAX_H, one started by hand (nobody restarts it), one
    that stays up because the code on disk does not import (a new process
    could not start on it) or because a restart cured nothing, one waiting for
    a change to be committed for SERVICE_UNCOMMITTED_MAX_H (work in hand is
    not restarted onto; a change nobody committed for a day was forgotten),
    and one that has stopped saying anything (not running, stuck, or started
    before it could say). Until 2026-12-06 nothing looked: the live loop asked Sofascore
    for a day after the fix that stopped it was on disk.
    """
    import time as _time

    from scripts.utils import service_code

    now = _time.time() if now is None else now
    problems, waiting = [], []
    for name, what in service_code.SERVICES.items():
        restart = f"launchctl kickstart -k gui/$(id -u)/{service_code.JOB_PREFIX}{name}"
        state = service_code.read_state(name)
        if state is None:
            problems.append(f"{what} has never said which code it runs (not running, or started before it could say: {restart})")
            continue
        try:
            silent = now - float(state.get("checked_at") or 0.0)
            since = float(state.get("behind_since") or now)
        except (TypeError, ValueError):
            problems.append(f"{what}: what it last said about its code cannot be read")
            continue
        if silent > SERVICE_SILENT_MAX_S:
            problems.append(f"{what} last said which code it runs {silent / 60:.0f} min ago "
                            f"(pid {state.get('pid')}): not running, or stuck")
            continue
        behind = [str(f) for f in (state.get("behind") or [])]
        if not behind:
            continue
        files = service_code.named(behind)
        hours = max(0.0, now - since) / 3600
        if not state.get("restarts_by_itself"):
            problems.append(f"{what} (pid {state.get('pid')}) runs code older than the disk ({files}) "
                            "and was started by hand: restart it")
        elif isinstance(state.get("import_error"), dict):
            problems.append(f"{what} (pid {state.get('pid')}) runs code older than the disk ({files}) and stays up on "
                            f"it: the code on disk does not import ({state['import_error'].get('error')}). "
                            "It tries again when the files change")
        elif state.get("not_cured"):
            problems.append(f"{what} (pid {state.get('pid')}) ended itself for {files} and is behind the same files "
                            "after the restart: it does not end again. Is the file there, and the Mac's clock right?")
        elif state.get("uncommitted"):
            pending = service_code.named([str(f) for f in state["uncommitted"]])
            if hours > SERVICE_UNCOMMITTED_MAX_H:
                problems.append(f"{what} (pid {state.get('pid')}) has run code older than the disk for {hours:.0f}h: "
                                f"{pending} holds a change that is not committed. It restarts by itself once it is "
                                f"(or: {restart})")
            else:
                waiting.append(f"{what} is behind the disk and restarts once {pending} is committed")
        elif hours > SERVICE_BEHIND_MAX_H:
            problems.append(f"{what} (pid {state.get('pid')}) has run code older than the disk for {hours:.1f}h "
                            f"({files}) and found no idle minute to restart in: {restart}")
        else:
            waiting.append(f"{what} is behind the disk ({files}) and restarts at its first idle minute")
    if problems:
        return {"status": "WARNING", "detail": "; ".join(problems), "waiting": waiting}
    return {"status": "OK", "waiting": waiting,
            "detail": "; ".join(waiting) or f"{len(service_code.SERVICES)} services run the code on disk"}


CODE_SYNC_HELD_MAX_H = 3.0         # a session's work in hand is hours; longer and a push is simply not arriving
CODE_SYNC_FETCH_MAX_H = 6.0        # one failed fetch is a network blip; six hours of them is a login or a remote
CODE_SYNC_SILENT_MAX_MIN = 30      # the job starts every five minutes
REMOTE_CONTROL_SILENT_MAX_MIN = 30  # so does the Remote Control keeper


def check_remote_control(now: datetime | None = None, state_path: Path | None = None) -> Dict:
    """Is the Claude session a person drives from another place still there?

    ``scripts.pipeline.remote_control`` (launchd job ``remote-control``, every
    five minutes) keeps a ``claude remote-control`` session of this project up
    in tmux and starts it again after a reboot. With the owner an ocean away
    that session is how the code on this machine is worked on, and nothing
    else says when it is gone: a session that has to be started again cycle
    after cycle (Claude signed out), no tmux, or a keeper that has stopped
    running. A machine where the keeper never ran (the job is not installed:
    `check_launchd_plists` says that) and one where it is switched off are OK.
    """
    from scripts.pipeline import remote_control

    now = now or datetime.now(UTC)
    held = remote_control.read_state(state_path)
    if not held:
        return {"status": "OK", "detail": "the keeper has not run on this machine", "state": None}
    state, detail = str(held.get("state")), str(held.get("detail") or "")
    look = remote_control.look_hint()  # the keeper's own tmux server, not the default one
    try:
        checked = datetime.fromisoformat(str(held.get("checked_at")))
        if checked.tzinfo is None:
            checked = checked.replace(tzinfo=UTC)
        silent_min = (now - checked).total_seconds() / 60
    except ValueError:
        silent_min = None
    if silent_min is None or silent_min > REMOTE_CONTROL_SILENT_MAX_MIN:
        ago = "an unreadable time" if silent_min is None else f"{silent_min:.0f} min"
        return {"status": "WARNING", "state": state,
                "detail": f"the keeper last looked {ago} ago (it runs every five minutes); the session was "
                          f"'{state}' then. `python scripts/utils/install_launchd.py --status` says whether the "
                          f"job is loaded. {look}"}
    if state in (remote_control.UP, remote_control.STARTED, remote_control.OFF):
        return {"status": "OK", "detail": detail, "state": state}
    if state == remote_control.NO_TMUX or look in detail:  # nothing to attach to without tmux
        return {"status": "WARNING", "detail": detail, "state": state}
    return {"status": "WARNING", "detail": f"{detail}. {look}", "state": state}


def check_code_sync(now: datetime | None = None, state_path: Path | None = None,
                    plist: Path | None = None, lock_path: Path | None = None) -> Dict:
    """Does a push to GitHub reach this machine?

    ``scripts.pipeline.code_sync`` (launchd job ``code-sync``, every five
    minutes) fetches ``origin/main``, tests the new commit in a worktree of
    its own and fast-forwards this checkout only when the suite passed here.
    Its two cards say "live" and "not applied"; everything in between is said
    here and nowhere else: a push that has waited CODE_SYNC_HELD_MAX_H behind
    a checkout on another branch or with work in hand, a ``main`` that
    diverged from the remote's (nothing is forced: a person decides), a
    commit that failed its tests (for as long as it is what ``origin/main``
    offers), a fetch that has failed for CODE_SYNC_FETCH_MAX_H, a commit that
    passed and could not be applied, packages left in the environment by a
    commit that is not running, a merge nobody could confirm, and a job that
    has completed no cycle for CODE_SYNC_SILENT_MAX_MIN.

    A cycle with a suite to run is silent for minutes. Whether one is running
    is asked of its lock (``code_sync.cycle_running``), never guessed from a
    clock: a marker with nobody holding the lock is a cycle that was killed.
    Each problem is a line of its own in the report (``problems``): two joined
    into one sentence changed the report's key for both when either ended.

    A machine the job is not installed on (no plist in ~/Library/LaunchAgents:
    the laptop the code is written on) has nothing to report.
    """
    from scripts.pipeline import code_sync

    now = now or now_utc()
    plist = Path(plist) if plist else (Path.home() / "Library" / "LaunchAgents"
                                       / f"com.seriea-pipeline.{code_sync.JOB}.plist")
    try:
        installed_at = datetime.fromtimestamp(plist.stat().st_mtime, tz=UTC)
    except FileNotFoundError:
        return {"status": "OK", "installed": False,
                "detail": "the code-sync job is not installed on this machine: a push to GitHub is not brought "
                          "here by itself"}
    except OSError as e:
        return {"status": "WARNING", "installed": None,
                "detail": f"{plist.name} could not be looked at ({type(e).__name__}: {e})"}

    def out(status: str, detail: str, **more) -> Dict:
        return {"status": status, "detail": detail, "installed": True, **more}

    def ago(since: datetime) -> str:
        minutes = max(0.0, (now - since).total_seconds() / 60)
        return f"{minutes:.0f} min" if minutes < 120 else f"{minutes / 60:.1f}h"

    logs = "logs/launchd-code-sync-err.log"
    try:
        state = code_sync.read_state(state_path)
    except code_sync.StateUnreadable as e:
        return out("WARNING", f"what the last cycle found cannot be read: {e}")
    if state is None:
        if now - installed_at <= timedelta(minutes=CODE_SYNC_SILENT_MAX_MIN):
            return out("OK", f"installed {ago(installed_at)} ago, no cycle completed yet")
        return out("WARNING", f"the job is installed and has never completed a cycle (see {logs})")

    def marker(of: dict) -> dict | None:
        return of.get("in_progress") if isinstance(of.get("in_progress"), dict) else None

    running = marker(state)
    if running and not code_sync.cycle_running(lock_path):
        # nobody holds the lock. A cycle that ended between the read and the question has
        # written its verdict by now; a marker that is still there is of a cycle that died.
        try:
            state = code_sync.read_state(state_path) or state
        except code_sync.StateUnreadable as e:
            return out("WARNING", f"what the last cycle found cannot be read: {e}")
        running = marker(state)
        if running:
            began = code_sync.parse_time(running.get("since"))
            step = str(running.get("step") or "testing")
            left = (" Production's packages may be part old and part new: "
                    "`uv pip install --python .venv/bin/python -e \".[dev,ai]\"` makes them whole"
                    if step.startswith("installing") else "")
            return out("WARNING", f"the cycle on {code_sync.short(running.get('sha'))} that began "
                                  f"{ago(began) + ' ago' if began else 'at a time not kept'} ended without a verdict "
                                  f"while {step}: killed, or it crashed (see {logs}).{left}",
                       verdict=str(state.get("verdict") or ""))
    verdict = str(state.get("verdict") or "")
    last = code_sync.parse_time(state.get("last_cycle_at"))
    if running:
        began = code_sync.parse_time(running.get("since"))
        step = str(running.get("step") or "testing")
        doing = f"{step}: {code_sync.short(running.get('sha'))}, for {ago(began) if began else 'a time not kept'}"
        if began and (now - began).total_seconds() > code_sync.CYCLE_MAX_S:
            return out("WARNING", f"a cycle is still running, longer than every limit of its steps together "
                                  f"({doing}; see {logs})", verdict=verdict)
        return out("OK", doing, verdict="testing")
    if last is None or now - last > timedelta(minutes=CODE_SYNC_SILENT_MAX_MIN):
        when = f"for {ago(last)}" if last else "that its state file dates"
        return out("WARNING", f"the job has completed no cycle {when} (it starts every five minutes; see {logs})",
                   verdict=verdict)

    problems, notes = [], []
    reason = str(state.get("reason") or "no reason kept")
    failed = state.get("failed") if isinstance(state.get("failed"), dict) else None
    if failed:
        tests = [str(t) for t in failed.get("failing_tests") or []]
        if failed.get("timed_out"):
            why = "its tests did not finish in time"
        elif tests:
            why = f"it failed {tests[0]}" + (f" and {len(tests) - 1} more" if len(tests) > 1 else "")
        else:
            why = "its tests did not pass (no failing test was named: see output_tail in the state file)"
        problems.append(f"the last push ({code_sync.short(failed.get('sha'))}, \"{failed.get('subject')}\") was not "
                        f"applied: {why}. This machine keeps running "
                        f"{code_sync.short(state.get('head')) or 'the version before it'}; push a fix, or "
                        "`python -m scripts.pipeline.code_sync --retry` when the failure was this machine's")

    def waited(key: str) -> float:
        since = code_sync.parse_time(state.get(key))
        return (now - since).total_seconds() / 3600 if since else 0.0

    if verdict == code_sync.HELD:
        hours = waited("held_since")
        if hours > CODE_SYNC_HELD_MAX_H:
            problems.append(f"a push has waited {hours:.1f}h: {reason}")
        else:
            notes.append(f"a push is waiting: {reason}")
    elif verdict == code_sync.DIVERGED:
        problems.append(f"{reason} (diverged for {waited('diverged_since'):.1f}h: a person decides which side stands)")
    elif verdict == code_sync.FETCH_ERROR:
        hours = waited("fetch_error_since")
        if hours > CODE_SYNC_FETCH_MAX_H:
            problems.append(f"GitHub could not be asked for {hours:.1f}h: {reason}")
        else:
            notes.append(f"the last fetch failed ({reason})")
    elif verdict == code_sync.ERROR:
        if waited("error_since") * 60 > CODE_SYNC_SILENT_MAX_MIN:
            problems.append(f"git could not be asked about this checkout for {waited('error_since'):.1f}h: {reason}")
        else:
            notes.append(f"git could not be asked ({reason})")
    elif verdict in (code_sync.MERGE_FAILED, code_sync.INSTALL_FAILED, code_sync.TEST_ERROR):
        problems.append(f"{reason}. Tried again every {code_sync.RETRY_AFTER_MIN} min")
    elif verdict == code_sync.MOVED:
        notes.append(reason)
    elif verdict == code_sync.AHEAD:
        notes.append(reason)
    elif verdict not in (code_sync.UP_TO_DATE, code_sync.LIVE, code_sync.TESTS_FAILED):
        problems.append(f"the state file holds a verdict this check does not know ({verdict or 'none'})")

    left = state.get("packages_left") if isinstance(state.get("packages_left"), dict) else None
    if left and left.get("in_part"):
        problems.append(f"the environment may hold packages of {code_sync.short(left.get('sha'))}, a commit that is "
                        f"not running: {left.get('why')}. The next push that lands replaces them; until then "
                        "`uv pip install --python .venv/bin/python -e \".[dev,ai]\"` puts back what this checkout "
                        "asks for, and `python -m scripts.pipeline.code_sync --retry` forgets this")
    elif left:
        problems.append(f"the environment holds the packages of {code_sync.short(left.get('sha'))}, a commit that is "
                        f"not running: they were installed for it and could not be put back ({left.get('why')}). "
                        "Once put right, `python -m scripts.pipeline.code_sync --retry` forgets this")
    undone = state.get("unfinished") if isinstance(state.get("unfinished"), dict) else None
    if undone:
        # no cycle is running, and the last one could not say what the one before it did
        problems.append(f"the cycle that was applying {code_sync.short(undone.get('sha'))} ended before it said "
                        "whether the merge landed, and git has not answered since: this machine may be running "
                        "that commit with no record and no card. The first cycle that can ask git says which")
    live = state.get("live") if isinstance(state.get("live"), dict) else None
    if live and live.get("note"):
        problems.append(f"{code_sync.short(live.get('new'))} is live, and {live.get('note')}: "
                        "`uv pip install --python .venv/bin/python --no-deps -e .` makes it, then "
                        "`python -m scripts.pipeline.code_sync --retry` forgets this")

    if problems:
        return out("WARNING", "; ".join(problems), verdict=verdict, problems=problems)
    return out("OK", "; ".join(notes) or f"this machine runs origin/main ({code_sync.short(state.get('head'))}), "
                                         f"asked {ago(last)} ago", verdict=verdict)


def _launchctl_read(argv):
    """Run one read-only launchctl query. A launchctl that cannot be run is a
    failed query (exit 127), which the caller reads as "could not ask"."""
    import subprocess

    try:
        return subprocess.run(list(argv), capture_output=True, text=True, timeout=10, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as e:
        return subprocess.CompletedProcess(list(argv), 127, "", f"{type(e).__name__}: {e}")


def check_launchd_plists(repo_dir: Path | None = None, installed_dir: Path | None = None,
                         launchctl_output: str | None = "", machine=None) -> Dict:
    """Installed launchd jobs vs the templates in config/launchd/, RENDERED for this machine.

    The plists are the pipeline's entry points. The vendored files are templates
    (``__PYTHON__`` / ``__REPO__``), so "identical to the repo" is no longer a byte
    comparison with the file in config/launchd/: every template is rendered for
    this machine by ``scripts.utils.install_launchd`` — the same code that
    installs it — and the installed copy must equal THAT, be XML (not a bare
    array: CLAUDE.md, "All launchd plists look stripped"), and be loaded. A
    retired job that is still installed or loaded is named too, and a job's
    last exit must be 0 / running.

    Loaded state is read per label from ``gui/<uid>`` (``launchctl print``), the
    domain the installer loads into — not ``launchctl list``, which answers for
    the caller's own session and shows none of these jobs over SSH.
    launchctl_output="" means "ask launchd here"; a string is a listing the
    caller already has (``pid<TAB>last exit<TAB>label`` per loaded job); None
    means launchd could not be asked (fail closed: WARNING, never a silent OK).
    """
    import os

    from scripts.utils import install_launchd as il

    repo_dir = Path(repo_dir) if repo_dir else il.TEMPLATE_DIR
    installed_dir = Path(installed_dir) if installed_dir else Path.home() / "Library" / "LaunchAgents"
    # .installed(): the interpreter the last install recorded, so a --python
    # install is not drift and a hand-edited interpreter is.
    machine = machine or il.Machine.installed()
    problems: list[str] = []
    templates = il.template_paths(repo_dir)
    if not templates:
        return {"status": "WARNING", "detail": f"no vendored plists under {repo_dir}", "problems": []}
    if launchctl_output == "":
        labels = [t.stem for t in templates] + [il.full_label(n) for n in il.RETIRED_JOBS]
        listing = il.launchctl_listing(_launchctl_read, os.getuid(), labels)
    else:
        listing = il.parse_listing(launchctl_output)
    for template in templates:
        short = il.short_name(template.stem)
        try:
            st = il.job_status(template, machine, installed_dir, listing)
        except il.TemplateError as e:
            problems.append(f"{short}: template unusable ({e})")
            continue
        if not st.installed:
            problems.append(f"{short}: not installed")
        elif st.stripped:
            problems.append(f"{short}: stripped (not XML)")
        elif not st.matches:
            problems.append(f"{short}: differs from the rendered template")
        elif st.loaded is False:
            problems.append(f"{short}: installed but not loaded")
    for label in il.retired_still_installed(installed_dir, listing):
        problems.append(f"{il.short_name(label)}: retired job still installed or loaded")
    if listing is None:
        problems.append("launchctl could not be asked which jobs are loaded")
    else:
        for label, (pid, status) in listing.items():
            short = il.short_name(label)
            # health-monitor exits 1 to encode WARNING (by design, see its log);
            # -9 / -15 are a running or restarted job.
            if short == "health-monitor" or pid != "-":
                continue
            if status not in ("0", "-", "-9", "-15"):
                problems.append(f"{short}: last exit {status}")
    if problems:
        return {"status": "WARNING", "detail": "; ".join(problems), "problems": problems,
                "fix": "python scripts/utils/install_launchd.py   (--status to inspect, --dry-run to preview)"}
    return {"status": "OK", "problems": [],
            "detail": f"{len(templates)} jobs installed, loaded and identical to the rendered config/launchd templates"}

REFEREE_SOURCE_SILENT_DAYS = 21  # three matchweeks with no referee named anywhere = the source stopped


def check_referee_coverage(now: datetime | None = None) -> Dict:
    """Does every Serie A match finished more than STATS_GRACE_HOURS ago carry a
    referee in matches.parquet? From 2026-08-23 to 2026-09-05 every row of the
    season had "" (the Sofascore fixture list names no referee, worldfootball
    had not published the season) and no check looked. ESPN fills it after the
    match (matchday_updater backfill_referees).

    A gap is a WARNING while the source still names referees: some matches
    named and others not is an ingest that missed. When the source has named
    NONE for REFEREE_SOURCE_SILENT_DAYS (ESPN stopped in October 2026) it is a
    watch, stated in the detail and not alarmed on: no model trains on a ref_*
    column any more (ml.feature_selection.unserved_columns), and a warning that
    cannot clear trains its reader to skip the list it sits in."""
    now = now or datetime.now(UTC)
    try:
        played = _serie_a_fixtures_kicked_off(now, STATS_GRACE_HOURS * 3600, 7 * 86400)
    except (OSError, ValueError, StopIteration) as e:
        return {"status": "WARNING", "detail": f"fixture file unreadable: {e}"}
    if not played:
        return {"status": "OK", "detail": "no Serie A match finished in the last 7 days past the grace window"}
    try:
        import pandas as pd

        from config.team_names import normalize_team
        gt = pd.read_parquet(DATA_DIR / "parsed" / "matches.parquet",
                             columns=["match_date", "home_team", "away_team", "referee", "league"])
    except Exception as e:  # noqa: BLE001
        return {"status": "WARNING", "detail": f"matches.parquet unreadable: {e}"}
    gt = gt[gt["league"] == "serie_a"]
    named = {(str(d)[:10], h, a) for d, h, a, r in zip(gt["match_date"], gt["home_team"], gt["away_team"], gt["referee"])
             if isinstance(r, str) and r.strip()}
    missing = [f"{h} vs {a} ({d})" for d, h, a in played
               if (d, normalize_team(h or ""), normalize_team(a or "")) not in named]
    last_named = max((d for d, _h, _a in named), default="")
    if missing and len(missing) == len(played):
        try:
            silent_days = (now.date() - datetime.strptime(last_named, "%Y-%m-%d").date()).days if last_named else None
        except ValueError:
            silent_days = None
        if silent_days is None or silent_days >= REFEREE_SOURCE_SILENT_DAYS:
            since = f"since {last_named}" if last_named else "for any Serie A match on record"
            return {"status": "OK", "watch": True, "missing": missing,
                    "detail": f"watch, not gating: the match record's source has named no Serie A referee {since} "
                              f"({len(missing)} recent match(es) unnamed). Training excludes ref_* columns; "
                              "a model still reading one is named by the served-input check."}
    if missing:
        return {"status": "WARNING", "missing": missing,
                "detail": f"{len(missing)} of {len(played)} finished Serie A match(es) have no referee in "
                          f"matches.parquet: {', '.join(missing[:4])} — ref_* features are NaN for them; "
                          "run matchday_updater --backfill-referees (ESPN)"}
    return {"status": "OK", "detail": f"referee known for all {len(played)} Serie A match(es) finished >{STATS_GRACE_HOURS:.0f}h ago"}


def check_player_stats_coverage(now: datetime | None = None) -> Dict:
    """Did the player stats land for every Serie A match that finished more
    than STATS_GRACE_HOURS ago? Player-prop paper picks grade from
    player_match_stats.parquet; when the ingest fails silently the record that
    gates real stakes never accrues. Fixture kickoffs come from the cached
    fixture file (known weeks ahead), so this check does not itself depend on
    the source being up."""
    now = now or datetime.now(UTC)
    try:
        played = _serie_a_fixtures_kicked_off(now, STATS_GRACE_HOURS * 3600, 7 * 86400)
    except (OSError, ValueError, StopIteration) as e:
        return {"status": "WARNING", "detail": f"fixture file unreadable: {e}"}
    if not played:
        return {"status": "OK", "detail": "no Serie A match finished in the last 7 days past the grace window"}
    pms = DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet"
    try:
        import pandas as pd
        try:
            df = pd.read_parquet(pms, columns=["match_id", "source"])
        except (KeyError, ValueError):  # older file: no source column
            df = pd.read_parquet(pms, columns=["match_id"]).assign(source=None)
    except Exception as e:  # noqa: BLE001
        return {"status": "CRITICAL", "detail": f"player_match_stats unreadable: {e}"}
    # Per MATCH, not per date (until 2026-09-06 one ingested match on a three-match
    # day made the other two look covered). A stand-in row (from
    # match_record_chain) grades props, so it counts — and is named. The record
    # itself is ESPN since the 2026-12 rebuild (espn_record.SOURCE): until
    # 2026-12-05 every match of the week was named here as a stand-in "replaced
    # when Sofascore answers", a WARNING that could never clear.
    from scripts.data.espn_record import SOURCE as RECORD_SOURCE

    record_sources = {"sofascore", RECORD_SOURCE}

    def _match_source(s) -> str:
        named = set(s.dropna().astype(str))
        if s.isna().any() or "sofascore" in named:
            return "sofascore"
        return RECORD_SOURCE if RECORD_SOURCE in named else str(s.iloc[0])

    src_by_match = df.groupby(df["match_id"].astype(str))["source"].agg(_match_source)
    played_ids = _serie_a_fixtures_kicked_off(now, STATS_GRACE_HOURS * 3600, 7 * 86400, with_id=True)
    missing = [f"{d} {h} v {a}" for d, h, a, mid in played_ids if str(mid) not in src_by_match.index]
    stand_ins = [f"{d} {h} v {a} ({src_by_match[str(mid)]})" for d, h, a, mid in played_ids
                 if str(mid) in src_by_match.index and src_by_match[str(mid)] not in record_sources]
    if missing:
        return {"status": "CRITICAL", "missing": missing, "stand_ins": stand_ins,
                "detail": f"{len(missing)} finished Serie A match(es) with no player stats on disk ({'; '.join(missing)}) — "
                          "player-prop picks cannot be graded; the match record did not take them "
                          "(python -m scripts.data.build_espn_record --refresh prints why)"}
    if stand_ins:
        return {"status": "WARNING", "stand_ins": stand_ins,
                "detail": f"player stats present for every finished Serie A match; {len(stand_ins)} from a stand-in "
                          f"source, replaced when the match record lands: {'; '.join(stand_ins)}"}
    return {"status": "OK", "detail": f"player stats cover every Serie A match finished >{STATS_GRACE_HOURS:.0f}h ago"}


def check_disk_space() -> Dict:
    """Check available disk space on the project partition."""
    import shutil
    try:
        stat = shutil.disk_usage(str(DATA_DIR))
        free_gb = stat.free / 1e9
        free_pct = (stat.free / stat.total) * 100
        # Absolute floors, not a bare percentage: on a ~1 TB drive "18.2%
        # free" is 168 GB — nothing is low, yet the pct threshold warned on
        # every health cycle. The pipeline's daily growth is well under a
        # GB, so 30/10 GB give weeks of runway.
        status = "OK"
        if free_gb < 10:
            status = "CRITICAL"
        elif free_gb < 30:
            status = "WARNING"
        return {
            "status": status,
            "free_gb": round(free_gb, 1),
            "total_gb": round(stat.total / 1e9, 1),
            "free_pct": round(free_pct, 1),
        }
    except Exception as e:
        return {"status": "ERROR", "error": str(e)}


def check_log_sizes() -> Dict:
    """Check for oversized log files that could fill disk."""
    LOG_DIR = Path(__file__).parent.parent.parent / "logs"
    MAX_SIZE_MB = 100
    result = {"status": "OK", "large_logs": [], "total_mb": 0}
    if not LOG_DIR.exists():
        return result
    try:
        total = 0
        for log_file in LOG_DIR.glob("*.log*"):
            size_mb = log_file.stat().st_size / (1024 * 1024)
            total += size_mb
            if size_mb > MAX_SIZE_MB:
                result["large_logs"].append({
                    "file": log_file.name,
                    "size_mb": round(size_mb, 1),
                })
        result["total_mb"] = round(total, 1)
        if result["large_logs"]:
            result["status"] = "WARNING"
    except Exception as e:
        result["status"] = "ERROR"
        result["error"] = str(e)
    return result


def check_feature_model_alignment() -> Dict:
    """Verify features.parquet columns align with deployed model expectations."""
    result = {"status": "OK", "issues": []}
    features_path = DATA_DIR / "features" / "features.parquet"

    if not features_path.exists():
        return {"status": "MISSING", "issues": ["features.parquet not found"]}

    # Check multiple metadata locations (different model naming conventions)
    meta_candidates = [
        MODELS_DIR / "universal" / "catboost_no_odds_metadata.json",
        MODELS_DIR / "universal" / "ensemble" / "ensemble_metadata.json",
    ]

    try:
        import pyarrow.parquet as pq
        feature_cols = set(pq.ParquetFile(features_path).schema.names)
        result["data_columns"] = len(feature_cols)

        for meta_path in meta_candidates:
            if not meta_path.exists():
                continue
            with open(meta_path) as f:
                meta = json.load(f)
            model_features = set(meta.get("feature_names", meta.get("features", [])))
            if not model_features:
                continue

            model_name = meta_path.stem.replace("_metadata", "")
            missing_in_data = model_features - feature_cols
            # Lineup-dependent features cannot be produced at runtime without
            # confirmed lineups (xi_quality plugin). CatBoost handles NaN; this
            # is expected, not critical. Downgrade to WARNING when the only
            # missing features are from this allowlist.
            _LINEUP_OPTIONAL = {
                "home_xi_minutes_continuity", "away_xi_minutes_continuity",
                "home_xi_avg_minutes", "away_xi_avg_minutes",
                "home_xi_quality_score", "away_xi_quality_score",
            }
            if missing_in_data:
                if missing_in_data <= _LINEUP_OPTIONAL:
                    # Only optional lineup features missing — informational.
                    if result["status"] == "OK":
                        result["status"] = "OK"  # don't downgrade
                    result["issues"].append(
                        f"{model_name}: {len(missing_in_data)} optional "
                        f"lineup-dependent features unavailable (expected): "
                        f"{', '.join(sorted(missing_in_data)[:5])}"
                    )
                else:
                    result["status"] = "CRITICAL"
                    result["issues"].append(
                        f"{model_name}: {len(missing_in_data)} features missing in data: "
                        f"{', '.join(sorted(missing_in_data)[:5])}"
                    )
            result[f"{model_name}_features"] = len(model_features)

    except Exception as e:
        result["status"] = "ERROR"
        result["issues"].append(str(e))
    return result


SERVED_INPUT_TRAIN_FILL = 0.5   # "filled in training": at least half of the recent played rows
SERVED_INPUT_SEASONS = 2        # recent played seasons the training fill is read from
SERVED_CONSTANT_MIN_ROWS = 8    # fewer served fixtures than this cannot show "always the same value"
SERVED_CONSTANT_RARE = 0.05     # ...and the value must be this rare among the played rows


def check_served_inputs(models: Dict[str, Path] | None = None, feature_names=None) -> Dict:
    """Does any model read an input the served fixture rows never carry?

    The models are served ``upcoming_features_<league>.parquet`` (the feature
    pipeline run on unplayed matches). An input filled on played rows and
    empty on every served row is a model reading a value it will not see
    again: found three times in the 2026-12 rebuild (shot families, the xG
    regressors reading prices, a draw detector on 100 odds columns fed zeros),
    each time by hand. Per model: the inputs whose fill is 0 on the served rows
    and >= SERVED_INPUT_TRAIN_FILL on the newest played seasons, and the inputs
    the served file lacks while the training frame has them. An input in
    neither file is computed by the engine at prediction time and is not this
    check's business. ``feature_names(path) -> list`` reads a model's own list
    (the .cbm, not a metadata file that can drift from it).

    The same thing in disguise: an input that is one value on every served row
    while that value is rare among the played rows. ``market_elo_disagreement``
    was 0.0 on all 19 fixtures (no price: market minus Elo of itself) and never
    0.0 in training; a filled column passes a fill-rate check.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    served_path = DATA_DIR / "features" / "upcoming_features_serie_a.parquet"
    train_path = DATA_DIR / "features" / "features_serie_a.parquet"
    if not served_path.exists() or not train_path.exists():
        return {"status": "OK", "detail": "no served fixture rows to compare (file not built yet)", "models": {}}
    if feature_names is None:
        def feature_names(path: Path) -> list:
            from catboost import CatBoost
            model = CatBoost()
            model.load_model(str(path))
            return list(model.feature_names_)
    try:
        served_cols = set(pq.read_schema(served_path).names)
        train_cols = set(pq.read_schema(train_path).names)
        lists = {}
        for name, path in (models or _active_models()).items():
            if path.exists():
                lists[name] = feature_names(path)
        wanted = sorted({f for names in lists.values() for f in names})
        served = pd.read_parquet(served_path, columns=[c for c in wanted if c in served_cols])
        if served.empty:
            return {"status": "OK", "detail": "no upcoming fixture is being served", "models": {}}
        train = pd.read_parquet(train_path, columns=["season", "match_date"] + [c for c in wanted if c in train_cols])
        newest = sorted(train["season"].dropna().unique())[-SERVED_INPUT_SEASONS:]
        recent = train[train["season"].isin(newest)]
        train_fill = recent.notna().mean()
        served_fill = served.notna().mean()
        frozen = set()
        if len(served) >= SERVED_CONSTANT_MIN_ROWS:
            for col in served.columns:
                values = served[col].dropna().unique()
                if len(values) != 1 or served[col].isna().any() or col not in recent.columns:
                    continue
                played = recent[col].dropna()
                if not len(played) or float((played == values[0]).mean()) >= SERVED_CONSTANT_RARE:
                    continue
                # a league-level input (league_avg_goals) is one value per
                # matchday by construction: the same on every played row of a date
                per_day = recent.groupby("match_date")[col].agg(["nunique", "size"])
                per_day = per_day[per_day["size"] >= 3]
                if len(per_day) and float((per_day["nunique"] <= 1).mean()) >= 0.9:
                    continue
                frozen.add(col)
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"served-input check failed: {type(e).__name__}: {e}", "models": {}}
    per_model: Dict[str, List[str]] = {}
    for name, names in lists.items():
        blank = [
            f for f in names
            if f in frozen or (
                f in train_cols and float(train_fill.get(f, 0.0)) >= SERVED_INPUT_TRAIN_FILL
                and (f not in served_cols or float(served_fill.get(f, 0.0)) == 0.0))
        ]
        if blank:
            per_model[name] = blank
    if per_model:
        parts = [f"{name}: {len(cols)} ({', '.join(cols[:4])}{' ...' if len(cols) > 4 else ''})"
                 for name, cols in per_model.items()]
        return {"status": "WARNING", "models": per_model,
                "detail": "model inputs filled in training and blank (or one fixed value) on every served fixture — "
                          + "; ".join(parts)
                          + " — fill them for fixtures or retrain without them (ml.feature_selection.unserved_columns)"}
    return {"status": "OK", "models": {},
            "detail": f"every input of {len(lists)} model(s) that is filled in training is carried by the served fixtures"}


SERVED_TRAINED_MIN_MATCHES = 5     # fewer played matches with a same-day served row: nothing to say yet
SERVED_TRAINED_SHARE = 0.2         # an input that differs on at least this share of them is named
SERVED_TRAINED_FORECAST = ("weather_",)   # served from a forecast, trained on the measured day: differs by design
SERVED_TRAINED_BLIND_DAYS = 21     # this long with played matches on file and none comparable: said


# A frame of earlier feature code is built again by the settlement job's follow
# (run_full_pipeline._frame_follows_its_code) within minutes of the change, and
# again FOLLOW_RETRY_MIN after a build that failed. Past this many hours since
# the code last changed, nothing is rebuilding it.
FRAME_BEHIND_CODE_MAX_H = 3.0


def _feature_code_age_hours() -> float:
    """Hours since a module under features/ was last written. The bytes, not
    the signature: a comment moves it, which only makes the wait longer.
    Infinite when it cannot be read: not knowing is no reason to stay quiet."""
    try:
        import features

        root = Path(features.__file__).resolve().parent
        changed = max(p.stat().st_mtime for p in root.rglob("*.py"))
    except (OSError, ValueError, TypeError):
        return float("inf")
    return max(0.0, (now_utc().timestamp() - changed) / 3600.0)


def _frame_of_earlier_code(built_by: str | None, what_waits: str) -> Dict:
    """Verdict for a check that needs a frame today's feature code built and
    found one it did not: OK while the rebuild is due, WARNING once it is late.

    Both checks that wait for the frame (the served replay, served-vs-trained)
    said OK here for as long as it lasted, and "the daily run builds it again":
    no scheduled run did (2026-12-06), so after a change under features/ they
    were silent until the next result was ingested, two weeks in a winter break.
    """
    from features.build import feature_code_signature

    whose = "earlier feature code" if built_by else "code nobody signed"
    said = (f"the frame on file was built by {whose} ({built_by or 'no signature'}, "
            f"today's is {feature_code_signature()})")
    hours = _feature_code_age_hours()
    if hours < FRAME_BEHIND_CODE_MAX_H:
        return {"status": "OK",
                "detail": f"{said}: {what_waits} once the settlement job has built it again (within minutes)"}
    late = "an unknown time" if hours == float("inf") else f"{hours:.0f}h"
    return {"status": "WARNING",
            "detail": f"{said} and the feature code last changed {late} ago: {what_waits} only on a frame of "
                      "today's code, and the settlement job's follow has not built one "
                      "(`served.frame_error` in its log; `python cli.py features` builds it by hand)"}


def _served_trained_blind_days(compared: bool) -> float:
    """Days since ``check_served_vs_trained`` last had enough comparable
    matches; 0 when it has them now (``compared``), or on the first call.

    Kept in data/monitoring/served_vs_trained.json: ``compared_at``, the last
    run that compared, or failing that ``blind_since``, the first run that
    could not. A state that cannot be written counts as today."""
    from config.settings import atomic_write_json
    from scripts.utils.json_utils import load_json_safe

    path = DATA_DIR / "monitoring" / "served_vs_trained.json"
    now = now_utc()
    state = load_json_safe(path) or {}
    if compared:
        state = {"compared_at": now.isoformat(timespec="seconds")}
    elif not (state.get("compared_at") or state.get("blind_since")):
        state = {"blind_since": now.isoformat(timespec="seconds")}
    else:
        try:
            since = datetime.fromisoformat(state.get("compared_at") or state["blind_since"])
        except ValueError:
            since = now
        return max(0.0, (now - since).total_seconds() / 86400.0)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, state)
    except OSError:
        pass
    return 0.0


def check_served_vs_trained(models: Dict[str, Path] | None = None, feature_names=None) -> Dict:
    """Was each played match shown to the models as the row it is now trained on?

    ``features.build.archive_served_rows`` keeps the last row every fixture was
    served as. Once the match is in the training frame the two rows are put
    side by side, model input by model input: a value that differs is an input
    that means one thing in training and another when a bet is priced. Found
    by hand four times on 2026-12-04, by rebuilding two played matchweeks as
    fixtures: ``capacity_ratio`` (the match's own attendance in training, 0.0
    on every fixture, in both O/U models), a league table that read results of
    the match's own day, a training frame one merge older than the code that
    serves, and an engine replacing the frame's Elo and head-to-head with its
    own. A fill-rate check sees none of them: every one was a filled column.

    Only rows built on the same results are compared: a row served before an
    earlier result had landed (a build the evening before, an ingest ESPN
    refused) legitimately lacks it, and would name the league table as skew.
    ``known_results`` on the served row is the number of played matches dated
    before the match's day when the row was built; the frame gives the same
    count now. Rows that knew fewer are counted as ``served_early``, rows
    archived before the count existed as ``uncounted``; neither is compared.
    Nor is a row built by earlier feature code (``built_by`` is not today's
    ``features.build.feature_code_signature``; ``earlier_code``): such a row
    differs wherever the code was since fixed and went on naming the fixed
    input for the 45 days it is kept. The frame is held to the same signature
    (``frame_built_by``); the signature is of what the code does, not of its
    bytes, so a comment or a formatter pass leaves every row comparable. What
    is left: a row is never built again once its match is played, so changes
    under features/ that come faster than rounds are played leave nothing to
    compare. SERVED_TRAINED_BLIND_DAYS with SERVED_TRAINED_MIN_MATCHES played
    matches on file and none compared is a WARNING (``blind_days``), whatever
    left them out: earlier code, rows that did not follow the results, both.
    Inputs that differ on SERVED_TRAINED_SHARE of at least
    SERVED_TRAINED_MIN_MATCHES matches are named per model.

    Fixture rows being served with no archive beside them, or an archive older
    than the served file, is a WARNING: the comparison is not being fed.
    """
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    served_path = DATA_DIR / "features" / "served_rows_serie_a.parquet"
    upcoming_path = DATA_DIR / "features" / "upcoming_features_serie_a.parquet"
    train_path = DATA_DIR / "features" / "features_serie_a.parquet"
    if not train_path.exists() or not (served_path.exists() or upcoming_path.exists()):
        return {"status": "OK", "detail": "no fixture rows built yet, nothing served to compare",
                "models": {}, "matches": 0}
    try:
        last_served = pd.to_datetime(
            pd.read_parquet(upcoming_path, columns=["built_at"])["built_at"], utc=True).max() if upcoming_path.exists() else None
        last_kept = pd.to_datetime(
            pd.read_parquet(served_path, columns=["built_at"])["built_at"], utc=True).max() if served_path.exists() else None
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"served-vs-trained check failed: {type(e).__name__}: {e}",
                "models": {}, "matches": 0}
    if last_served is not None and (last_kept is None or last_kept < last_served):
        return {"status": "WARNING", "models": {}, "matches": 0,
                "detail": "fixture rows are being served but not kept for comparison "
                          f"(served {last_served:%Y-%m-%d %H:%M}Z, kept "
                          f"{'never' if last_kept is None else format(last_kept, '%Y-%m-%d %H:%M') + 'Z'}) — "
                          "features.build.archive_served_rows is failing; see the build log"}
    if feature_names is None:
        def feature_names(path: Path) -> list:
            from catboost import CatBoost
            model = CatBoost()
            model.load_model(str(path))
            return list(model.feature_names_)
    try:
        lists = {name: feature_names(path) for name, path in (models or _active_models()).items() if path.exists()}
        wanted = sorted({f for names in lists.values() for f in names
                         if not f.startswith(SERVED_TRAINED_FORECAST)})
        served_cols = set(pq.read_schema(served_path).names)
        train_cols = set(pq.read_schema(train_path).names)
        shared = [c for c in wanted if c in served_cols and c in train_cols]
        from features.build import feature_code_signature, frame_built_by, results_known_before

        frame_code = frame_built_by(train_path)
        if frame_code != feature_code_signature():
            # the other side of the comparison: a training row of earlier code
            # differs from a served row of today's wherever the code changed
            return {**_frame_of_earlier_code(frame_code, "its rows are compared with the served ones"),
                    "models": {}, "matches": 0, "blind_days": _served_trained_blind_days(compared=False)}
        counted, signed = "known_results" in served_cols, "built_by" in served_cols
        served = pd.read_parquet(
            served_path, columns=["match_id", "match_date", *(["known_results"] if counted else []),
                                  *(["built_by"] if signed else []), *shared])
        train = pd.read_parquet(train_path, columns=["match_id", "match_date", "home_score", *shared])
        train = train[train["home_score"].notna()].drop_duplicates("match_id").set_index("match_id")
        served = served[served["match_id"].isin(train.index)].drop_duplicates("match_id", keep="last")
        todays = (served["built_by"] == feature_code_signature()).to_numpy() if signed else np.zeros(len(served), dtype=bool)
        earlier_code = int((~todays).sum())
        served = served[todays]
        knew = pd.to_numeric(served["known_results"], errors="coerce") if counted else pd.Series(np.nan, index=served.index)
        knows = results_known_before(served["match_date"], train["match_date"])
        same = (knew == knows).to_numpy()
        uncounted, served_early = int(knew.isna().sum()), int((knew.notna() & ~same).sum())
        served = served[same].set_index("match_id")
        n = len(served)
        left_out = (f"{served_early} served before an earlier result had landed, {uncounted} kept before results "
                    f"were counted, {earlier_code} built by earlier feature code")
        blind_days = _served_trained_blind_days(compared=n >= SERVED_TRAINED_MIN_MATCHES)
        if n < SERVED_TRAINED_MIN_MATCHES:
            few = {"models": {}, "matches": n, "served_early": served_early, "uncounted": uncounted,
                   "earlier_code": earlier_code, "blind_days": blind_days}
            detail = (f"{n} played match(es) served on the results they are trained on, "
                      f"{SERVED_TRAINED_MIN_MATCHES} needed ({left_out}; not compared)")
            on_file = n + served_early + uncounted + earlier_code
            if blind_days >= SERVED_TRAINED_BLIND_DAYS and on_file >= SERVED_TRAINED_MIN_MATCHES:
                # Played matches on file and none comparable, for weeks: "OK, not compared" said so
                # to nobody. Whatever left them out: the first version asked for five rows of
                # EARLIER CODE, so rows that never followed the results (or three of each kind)
                # stayed quiet. Fewer than five played matches on file is a break in the calendar.
                why = max((
                    (earlier_code, "the feature code has changed faster than rounds are played (a row is "
                                   "never built again once its match is played)"),
                    (served_early, "the fixture rows are not following the results (each was last built "
                                   "before an earlier result had landed; `served.error` in the settlement job's log)"),
                    (uncounted, "the rows on file were kept before results were counted"),
                    (n, "too few of them were served on the results they are trained on"),
                ), key=lambda kind: kind[0])[1]   # the first of a tie: the order above
                return {"status": "WARNING", **few,
                        "detail": f"no played match has been compared with its training row for {blind_days:.0f} days: "
                                  + detail + f" — {why}; the replay covers inputs built from the results table only"}
            return {"status": "OK", **few, "detail": detail}
        trained = train.reindex(served.index)
        differs: Dict[str, int] = {}
        for col in shared:
            a = pd.to_numeric(served[col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(trained[col], errors="coerce").to_numpy(dtype=float)
            same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-6, atol=1e-9)
            if (~same).sum() >= max(1, int(np.ceil(SERVED_TRAINED_SHARE * n))):
                differs[col] = int((~same).sum())
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"served-vs-trained check failed: {type(e).__name__}: {e}",
                "models": {}, "matches": 0}
    per_model = {name: sorted((f for f in names if f in differs), key=lambda f: -differs[f])
                 for name, names in lists.items()}
    per_model = {name: cols for name, cols in per_model.items() if cols}
    if per_model:
        parts = [f"{name}: {len(cols)} ({', '.join(f'{c} {differs[c]}/{n}' for c in cols[:4])}"
                 f"{' ...' if len(cols) > 4 else ''})" for name, cols in per_model.items()]
        return {"status": "WARNING", "models": per_model, "matches": n, "served_early": served_early,
                "uncounted": uncounted, "earlier_code": earlier_code, "differs": differs,
                "detail": f"model inputs served as one value and trained on another, on {n} played matches — "
                          + "; ".join(parts)
                          + " — the input reads something the fixture row cannot know, or the two rows are built differently"}
    return {"status": "OK", "models": {}, "matches": n, "served_early": served_early, "uncounted": uncounted,
            "earlier_code": earlier_code,
            "detail": f"{n} played matches were served the rows they are trained on ({len(shared)} inputs of "
                      f"{len(lists)} model(s); {left_out}; not compared)"}


def _measure_engine_row_parity() -> Dict:
    """Every served fixture through the real predictors, next to the trainers' own rows.

    Engine side: ``FixtureRows.row_for`` (the row ``EnsemblePredictor.predict``
    hands every model) and each predictor's ``_prepare_features`` (the matrix
    its model is actually fed). Trainer side:
    the pipeline rows appended to the training frame and run through the
    function that built each model's training matrix. Writes nothing.
    """
    import numpy as np
    import pandas as pd

    from features.build import get_ml_feature_columns
    from ml import data as mld
    from scripts.prediction import ensemble_prediction_engine as eng

    served = pd.read_parquet(DATA_DIR / "features" / "upcoming_features_serie_a.parquet")
    n = len(served)
    if not n:
        return {"fixtures": 0, "models": {}}
    frame = pd.read_parquet(DATA_DIR / "features" / "features_serie_a.parquet")
    both = pd.concat([frame, served.drop(columns=["built_at"], errors="ignore")], ignore_index=True)

    on_file = eng.FixtureRows(league="serie_a")
    if not on_file.load():
        raise RuntimeError("the engine could not read the fixture rows")
    rows = []
    for fixture in served.itertuples():
        row = on_file.row_for(fixture.home_team, fixture.away_team, fixture.match_date)
        if row is None:
            raise RuntimeError(f"the engine finds no row for {fixture.home_team} v {fixture.away_team}")
        rows.append(row)

    fed: Dict[str, Tuple[list, list]] = {}       # model -> (its inputs, the matrix it is fed per fixture)
    over_under = eng.OverUnderPredictor()
    over_under.load_models()
    for line in sorted(over_under.models):
        names = list(over_under.feature_names[line])
        fed[f"ou_{str(line).replace('.', '_')}"] = (names, [over_under._prepare_features(r, line) for r in rows])
    classifier = eng.MLClassifier()
    if classifier.load_model():
        fed["catboost_no_odds"] = (list(classifier.feature_names), [classifier._prepare_features(r) for r in rows])
    xg = eng.XGPredictor()
    if xg.load_models():
        fed["xg"] = (list(xg.feature_names), [xg._prepare_features(r) for r in rows])

    def tail(df: "pd.DataFrame", names: list) -> "pd.DataFrame":
        return df.tail(n).reset_index(drop=True).reindex(columns=names)

    loader_inputs = [c for name in fed if name.startswith(("ou_", "catboost")) for c in fed[name][0]]
    mld._add_availability_flags(both, get_ml_feature_columns(both))
    by_loader = mld._smart_impute(both, [c for c in dict.fromkeys(loader_inputs) if c in both.columns])
    trained: Dict[str, "pd.DataFrame"] = {}
    for name, (names, _) in fed.items():
        if name == "xg":
            present = [c for c in names if c in both.columns]
            trained[name] = tail(mld.impute_by_name(both, present), names).fillna(0)
        else:
            trained[name] = tail(by_loader, names)

    models: Dict[str, Dict] = {}
    for name, (names, matrices) in fed.items():
        engine_side = np.vstack([m[names].to_numpy(dtype=float) for m in matrices])
        trainer_side = trained[name].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        same = (np.isnan(engine_side) & np.isnan(trainer_side)) | np.isclose(engine_side, trainer_side,
                                                                              rtol=1e-6, atol=1e-9)
        off = (~same).sum(axis=0)
        models[name] = {"inputs": len(names), "differ": {c: int(k) for c, k in zip(names, off) if k}}
    return {"fixtures": n, "models": models}


def check_engine_row_parity(measure=None) -> Dict:
    """Is each model fed, on every served fixture, the inputs its own trainer would build?

    ``check_served_vs_trained`` compares the pipeline's fixture row with the
    training row once the match is played. This is the other half: what the
    engine does to that row on the way to the models. Three of the four skews
    found by hand on 2026-12-04 lived there: the engine putting its own Elo,
    head-to-head and form over the pipeline's; a blank served as the frame's
    median, as 0.0 or as 30,000 where the trainer had written something else.
    The code that did the first is deleted (2026-12-06: the engine reads the
    row and adds nothing to it); how a blank is filled is still each
    predictor's, and is what this measures.

    The measurement runs every fixture through the real predictors (about half
    a minute), so it is taken once per build: its result is kept in
    data/monitoring/engine_row_parity.json under the signature of the served
    file, the frame, the models and the code, and re-taken when
    any of them changes. A measurement that fails is a WARNING and is not kept.
    """
    import hashlib

    from config.settings import atomic_write_json
    from scripts.utils.json_utils import load_json_safe

    served = DATA_DIR / "features" / "upcoming_features_serie_a.parquet"
    frame = DATA_DIR / "features" / "features_serie_a.parquet"
    if not served.exists() or not frame.exists():
        return {"status": "OK", "detail": "no fixture rows built yet", "models": {}, "fixtures": 0}
    root = Path(__file__).resolve().parents[2]
    watched = [served, frame, *_active_models().values(),
               root / "scripts" / "prediction" / "ensemble_prediction_engine.py", root / "ml" / "data.py"]
    stamps = [f"{path}:{path.stat().st_mtime_ns}:{path.stat().st_size}" if path.exists() else f"{path}:absent"
              for path in watched]
    key = hashlib.md5("|".join(stamps).encode()).hexdigest()
    state_path = DATA_DIR / "monitoring" / "engine_row_parity.json"
    state = load_json_safe(state_path) or {}
    if state.get("key") != key:
        try:
            measured = (measure or _measure_engine_row_parity)()
        except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
            return {"status": "WARNING", "detail": f"engine-row check failed: {type(e).__name__}: {e}",
                    "models": {}, "fixtures": 0}
        state = {"key": key, "measured_at": now_utc().isoformat(timespec="seconds"), **measured}
        state_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(state_path, state)
    n = int(state.get("fixtures") or 0)
    differ = {name: m["differ"] for name, m in (state.get("models") or {}).items() if m.get("differ")}
    if differ:
        parts = [f"{name}: {len(cols)} ({', '.join(f'{c} {k}/{n}' for c, k in list(cols.items())[:4])}"
                 f"{' ...' if len(cols) > 4 else ''})" for name, cols in differ.items()]
        return {"status": "WARNING", "models": differ, "fixtures": n,
                "detail": f"models fed something other than their trainer's row, on {n} served fixtures — "
                          + "; ".join(parts) + " — a predictor filled a blank otherwise than its trainer does"}
    return {"status": "OK", "models": {}, "fixtures": n,
            "detail": f"{len(state.get('models') or {})} model(s) are fed their trainers' rows on {n} served fixtures"}


SERVED_REPLAY_NAMED = 6   # how many differing columns the report names in full
SERVED_REPLAY_WINDOW_DAYS = 8   # the replayed day is the busiest of this many days up to the last played one


def columns_built_differently(served, trained, columns: list) -> Dict[str, int]:
    """{column: rows it differs on} between two frames of the same matches in
    the same order: the fixture build and the training frame.

    A column the fixture rows do not have at all differs on every row. Two
    blanks are the same value, a blank beside a number is not; numbers are the
    same within float noise (rtol 1e-6); a value that is not a number is a
    blank on its side."""
    import numpy as np
    import pandas as pd

    differs: Dict[str, int] = {}
    for col in columns:
        if col not in served.columns:
            differs[col] = len(trained)
            continue
        a = pd.to_numeric(served[col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(trained[col], errors="coerce").to_numpy(dtype=float)
        same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-6, atol=1e-9)
        if not same.all():
            differs[col] = int((~same).sum())
    return differs


def _calendar_matchweeks(day) -> Dict[Tuple[str, str], int]:
    """{(home, away): the calendar's matchweek} for the fixtures of ``day``.

    A fixture is served on the calendar's own count
    (``match_timing._load_sofascore_fixtures``), so a replay must be too: until
    2026-12-06 it handed the pipeline no matchweek, every replayed fixture took
    the fallback (the home side's n-th match in the played table), and "no
    column differs" said nothing about the number production serves. {} when
    the calendar cannot say (another season's day): the fallback, as served."""
    from scripts.utils.match_timing import _load_sofascore_fixtures

    start = datetime.combine(day.date(), datetime.min.time(), tzinfo=UTC) - timedelta(hours=6)
    rows = _load_sofascore_fixtures(start, horizon_days=2)
    return {(r["home_team"], r["away_team"]): r["matchweek"] for r in rows
            if r.get("league") == "serie_a" and r.get("matchweek")}


def _replay_played_day(day=None) -> Dict:
    """The played matches of one day built again as fixtures, on the results
    dated before that day, next to the rows the frame trains on.

    ``day``: default the last day with a played match. Every numeric ML-safe
    column is compared (a model may select any of them at its next retrain).
    Returns ``day``, ``matches`` (compared), ``columns`` (compared) and
    ``differs`` {column: matches it differs on}. A day the frame does not hold
    yet compares nothing (``matches`` 0).
    """
    import pandas as pd

    from features.build import _load_historical_matches, build_upcoming_features, get_ml_feature_columns
    from ml import feature_selection

    played = _load_historical_matches("serie_a")
    played = played[played["home_score"].notna()]
    days = pd.to_datetime(played["match_date"]).dt.normalize()
    day = pd.Timestamp(day).normalize() if day is not None else days.max()
    todays = played[days == day]
    out: Dict = {"day": str(day.date()), "matches": 0, "columns": 0, "differs": {}}
    if todays.empty:
        return out
    frame = pd.read_parquet(feature_selection.SERVED_REPLAY_FRAME)
    trained = frame[frame["home_score"].notna()].drop_duplicates("match_id").set_index("match_id")
    fixtures = todays[["home_team", "away_team", "match_date", "season"]].copy()
    weeks = _calendar_matchweeks(day)
    fixtures["matchweek"] = [weeks.get(pair) for pair in zip(fixtures["home_team"], fixtures["away_team"])]
    out["calendar_matchweeks"] = int(fixtures["matchweek"].notna().sum())
    served = build_upcoming_features(fixtures, league="serie_a", historical=played[days < day])
    served = served.drop_duplicates("match_id").set_index("match_id")
    both = [m for m in served.index if m in trained.index]
    if not both:
        return out
    columns = [c for c in get_ml_feature_columns(frame) if pd.api.types.is_numeric_dtype(frame[c])]
    differs = columns_built_differently(served.loc[both], trained.loc[both], columns)
    out.update(matches=len(both), columns=len(columns), differs=differs)
    return out


def _day_to_replay() -> str | None:
    """Which played day the replay builds again: the one with the most matches
    among the SERVED_REPLAY_WINDOW_DAYS up to the last played day, the earlier
    of two that tie. None with no played match on file.

    Not simply the last one. The more matches, the more clubs and situations;
    a day inside a round is the one a fixture of "the round after the last one
    played" is wrong on (the round's first day is right by accident); and a day
    with results AFTER it is the only kind on which a training value that
    reads a later result differs from the fixture's (on the last played day
    there is no later result to read).
    """
    import pandas as pd

    path = DATA_DIR / "parsed" / "matches.parquet"
    if not path.exists():
        return None
    table = pd.read_parquet(path, columns=["match_date", "home_score"])
    days = pd.to_datetime(table.loc[table["home_score"].notna(), "match_date"]).dt.normalize()
    if days.empty:
        return None
    recent = days[days >= days.max() - timedelta(days=SERVED_REPLAY_WINDOW_DAYS - 1)]
    counts = recent.value_counts()
    return str(counts[counts == counts.max()].index.min().date())


def check_served_replay(measure=None, feature_names=None) -> Dict:
    """Does the fixture pipeline build a match the way the training frame holds it?

    ``check_served_vs_trained`` answers with the rows that WERE served, once
    their matches are played: real, and days late. This check asks now: a
    recent played day (``_day_to_replay``: the busiest of the last eight) is
    built again as fixtures on the results dated before it
    (``_replay_played_day``, the 2026-12-04 exercise done by the machine) and
    every ML-safe column is put next to the training row. It cannot see an
    input that leaks through a table other than the results (the kept served
    rows can); it does see every way the two builds differ, on the day the
    code or the frame changes, before a model selects the column.

    Found the day it was written: a fixture of a round already begun was
    served a matchweek too high (points / 15 where the frame trains on points
    / 14), and that morning's retrain had selected the points pace for O/U 2.5
    and both xG regressors.

    About 45 seconds, so it is kept in data/monitoring/served_replay.json and
    taken again when the played day, the feature code or the frame changes.
    Only on a frame today's code built (``features.build.frame_built_by``):
    fixture rows of today's code beside a frame of the code before differ
    wherever the code was changed, and the first version took that replay and
    filed every fixed column under today's signature. The trainers read the
    same file: a column named here is not a candidate input
    (``ml.feature_selection.unserved_columns``, which counts a replay only of
    the frame on file), and the matchweek retrain takes the replay on the frame
    it has just rebuilt. Each replayed fixture carries the calendar's matchweek,
    as a served one does (``calendar_matchweeks`` in the file says how many).
    """
    from config.settings import atomic_write_json
    from features.build import feature_code_signature, frame_built_by, runs_the_code_on_disk
    from ml import feature_selection
    from scripts.utils.json_utils import load_json_safe

    frame = feature_selection.SERVED_REPLAY_FRAME        # the frame the trainers fit: one definition
    try:
        day = _day_to_replay()
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"served-replay check failed: {type(e).__name__}: {e}", "differs": {}}
    if day is None or not frame.exists():
        return {"status": "OK", "detail": "no played match or no frame on file yet", "differs": {}}
    signature = feature_code_signature()
    if not runs_the_code_on_disk():
        # a dashboard started before an edit: its replay would be the old code's, kept under the old signature
        return {"status": "OK", "differs": {}, "matches": 0,
                "detail": "this process loaded the feature code before it was last changed: nothing replayed here"}
    built_by = frame_built_by(frame)
    if built_by != signature:
        # Fixture rows of today's code beside a frame the code of before built
        # differ wherever the code was changed: every fixed column would be
        # named, under today's signature, and the trainers read the list.
        return {**_frame_of_earlier_code(built_by, "a played day is replayed on it"), "differs": {}, "matches": 0}
    identity = feature_selection.frame_identity(frame)
    key = f"{signature}:{day}:{identity[0]}:{identity[1]}"
    state_path = feature_selection.SERVED_REPLAY_PATH   # the file the trainers read: one definition
    state = load_json_safe(state_path) or {}
    if state.get("key") != key:
        try:
            measured = (measure or _replay_played_day)(day)
        except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
            return {"status": "WARNING", "detail": f"served-replay check failed: {type(e).__name__}: {e}", "differs": {}}
        if not measured.get("matches"):
            # the frame is a build behind the match table: asked again next time, nothing kept
            return {"status": "OK", "differs": {}, "matches": 0,
                    "detail": f"the frame does not hold the matches of {day} yet: nothing replayed"}
        state = {"key": key, "built_by": signature, "frame": identity,
                 "measured_at": now_utc().isoformat(timespec="seconds"), **measured}
        state_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(state_path, state)
    differs: Dict[str, int] = dict(state.get("differs") or {})
    n, compared = int(state.get("matches") or 0), int(state.get("columns") or 0)
    if not differs:
        return {"status": "OK", "differs": {}, "matches": n, "day": state.get("day"),
                "detail": f"{n} match(es) of {state.get('day')} built again as fixtures: all {compared} model-eligible "
                          "columns are the training frame's"}
    if feature_names is None:
        def feature_names(path: Path) -> list:
            from catboost import CatBoost
            model = CatBoost()
            model.load_model(str(path))
            return list(model.feature_names_)
    reading: Dict[str, list] = {}
    for name, path in _active_models().items():
        try:
            cols = [c for c in feature_names(path) if c in differs] if path.exists() else []
        except Exception:  # noqa: BLE001 - the columns are named either way; which model reads them is a detail
            cols = []
        if cols:
            reading[name] = cols
    named = sorted(differs, key=lambda c: (-differs[c], c))
    detail = (f"{len(differs)} of {compared} model-eligible columns are built differently for a fixture than in the "
              f"training frame, on {n} match(es) of {state.get('day')} built again as fixtures: "
              + ", ".join(f"{c} {differs[c]}/{n}" for c in named[:SERVED_REPLAY_NAMED])
              + (" ..." if len(named) > SERVED_REPLAY_NAMED else ""))
    if reading:
        detail += " — read by " + "; ".join(f"{name} ({', '.join(cols[:4])}{' ...' if len(cols) > 4 else ''})"
                                            for name, cols in reading.items())
    else:
        detail += " — no model on file reads one; none can be selected at the next retrain"
    return {"status": "WARNING", "differs": differs, "matches": n, "day": state.get("day"), "models": reading,
            "detail": detail}


def _season_clubs() -> set[str]:
    """This season's Serie A clubs as the calendar and the match table name
    them; empty when neither holds the season (``match_timing.clubs_of_season``)."""
    from scripts.utils.match_timing import clubs_of_season

    return clubs_of_season()


def check_stadiums_on_file() -> Dict:
    """Does every club of the season, and every club with a fixture coming,
    have a ground in the stadium table?

    ``features.venue`` builds travel distance, altitude difference and stadium
    capacity from a table kept by hand. A club it does not hold gets blanks
    (and got 0.0 km until 2026-12-04: 23 clubs, 35% of all Serie A rows read
    "the away side did not travel"). The table needs a line the day a club is
    promoted; this names the club instead of waiting for someone to notice.

    The season's clubs are asked as well as the fixture rows' (2026-12-06):
    the rows look ten days ahead, so a promoted club was named ten days before
    its first match. The calendar names it the day it is listed, in the first
    days of August.
    """
    served_path = DATA_DIR / "features" / "upcoming_features_serie_a.parquet"
    try:
        import pandas as pd

        from features.venue import clubs_without_a_stadium

        season = sorted(_season_clubs())
        if not season and not served_path.exists():
            return {"status": "OK", "detail": "no fixture rows built yet", "clubs": []}
        asked = pd.DataFrame({"home_team": season, "away_team": season}, dtype=object)
        if served_path.exists():
            asked = pd.concat([asked, pd.read_parquet(served_path, columns=["home_team", "away_team"])])
        clubs = clubs_without_a_stadium(asked)
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"stadium check failed: {type(e).__name__}: {e}", "clubs": []}
    if clubs:
        return {"status": "WARNING", "clubs": clubs,
                "detail": f"no stadium on file for {', '.join(clubs)}: travel distance, altitude and capacity are "
                          "blank on their fixtures (add the ground to features.venue.SERIE_A_STADIUMS)"}
    return {"status": "OK", "clubs": [], "detail": "every club of the season has its ground on file"}


def check_transfermarkt_ids_on_file() -> Dict:
    """Does every club of the season have its Transfermarkt id?

    The injury list, the squad values and the transfers are asked of
    Transfermarkt by a club id from a table kept by hand
    (``scraper.transfermarkt.SERIE_A_TEAMS_TM``). A club that is not in it is
    asked for nowhere: nobody of its squad is left out of a predicted eleven
    for injury and its squad has no value. In 2026-27 three promoted clubs
    went without for months, and the only trace was a WARNING in the injury
    fetch's own log.
    """
    try:
        from scraper.transfermarkt import SERIE_A_TEAMS_TM

        season = _season_clubs()
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"Transfermarkt id check failed: {type(e).__name__}: {e}", "clubs": []}
    if not season:
        return {"status": "OK", "clubs": [], "detail": "the season's clubs are not on file yet"}
    clubs = sorted(season - set(SERIE_A_TEAMS_TM))
    if clubs:
        return {"status": "WARNING", "clubs": clubs,
                "detail": f"no Transfermarkt id on file for {', '.join(clubs)}: no injury list, squad values or "
                          "transfers are fetched for them (add the club to scraper.transfermarkt.SERIE_A_TEAMS_TM)"}
    return {"status": "OK", "clubs": [], "detail": "every club of the season has its Transfermarkt id on file"}


CLUB_CALENDAR_MAX_AGE_DAYS = 3  # the matchday ingest lists the season's calendars again once a day


def check_club_calendars() -> Dict:
    """Is every club's all-competition calendar on file: listed lately for the
    clubs with a fixture coming, and present for every season the models train on?

    The cup columns (European and Coppa Italia matches in the last 7 / 14 days,
    total congestion including cups) are counted from ESPN's club calendars.
    Until 2026-12-05 only the current season's had ever been fetched, so every
    earlier row said "no cup match": real when served, zero when trained, in
    the 1X2 model and O/U 1.5. A club whose calendar is not
    on file is blank now; this says when that is happening, and when a calendar
    has stopped being listed (a cup match played since is then not counted).
    """
    served_path = DATA_DIR / "features" / "upcoming_features_serie_a.parquet"
    if not served_path.exists():
        return {"status": "OK", "detail": "no fixture rows built yet", "clubs": []}
    try:
        import pandas as pd

        from config.settings import get_current_season
        from features.european_congestion import load_calendars
        from ml.config import ValidationConfig
        from scripts.utils.match_timing import to_utc

        calendars = load_calendars(DATA_DIR / "parsed" / "club_calendars.json")
        served = pd.read_parquet(served_path, columns=["home_team", "away_team"])
        coming = sorted({str(club) for side in ("home_team", "away_team") for club in served[side].dropna()})
        season = get_current_season()
        listed = calendars.get(season, {})
        absent = [club for club in coming if club not in listed]
        old = []
        for club in coming:
            if club in listed:
                when = to_utc(listed[club])
                if when is None or (now_utc() - when).total_seconds() > CLUB_CALENDAR_MAX_AGE_DAYS * 86400:
                    old.append(club)
        first = ValidationConfig().min_train_season
        played = pd.read_parquet(DATA_DIR / "parsed" / "matches.parquet", columns=["season", "home_team", "away_team"])
        played = played[played["season"].astype(str) >= first]
        gaps: dict[str, int] = {}
        for past, rows in played.groupby(played["season"].astype(str)):
            if past == season:
                continue  # the clubs with a fixture coming are named above
            clubs = set(rows["home_team"]) | set(rows["away_team"])
            missing = len(clubs - set(calendars.get(str(past), {})))
            if missing:
                gaps[str(past)] = missing
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"club calendar check failed: {type(e).__name__}: {e}", "clubs": []}
    problems = []
    if not calendars:
        problems.append("no list of club calendars on file: the cup congestion columns are not built "
                        "(python -m scripts.data.build_espn_record --refresh writes it)")
    else:
        if absent:
            problems.append(f"no {season} calendar on file for {', '.join(absent)}: their cup columns are blank")
        if old:
            problems.append(f"the calendar of {', '.join(old)} was last listed more than {CLUB_CALENDAR_MAX_AGE_DAYS} "
                            "days ago: a cup match played since is not counted")
        if gaps:
            problems.append("no calendar for " + ", ".join(f"{n} club(s) of {s}" for s, n in sorted(gaps.items()))
                            + f": the cup columns are blank there in training (python -m scraper.espn_archive "
                              f"--schedules --from {min(gaps)})")
    if problems:
        return {"status": "WARNING", "clubs": absent + old, "seasons": gaps, "detail": "; ".join(problems)}
    return {"status": "OK", "clubs": [], "seasons": {},
            "detail": f"every club's calendar is on file from {first} on, and listed in the last "
                      f"{CLUB_CALENDAR_MAX_AGE_DAYS} days for the {len(coming)} clubs with a fixture coming"}


MANAGER_HISTORY_MAX_AGE_DAYS = 3  # the transfer-refresh job confirms it twice a day


def check_managers_on_file() -> Dict:
    """Is somebody on file as managing every club with a fixture coming, from a
    history that is still being checked against its source?

    The manager columns (time in charge, new-manager flags, the two managers'
    record against each other) come from who was in charge on the day, read
    from the dated history the transfer-refresh job keeps. Until 2026-12-05
    that was a table typed into ``config/managers.py``: three promoted clubs
    had no line and none of the nine changes of 2026 was in it, so 12 of 20
    clubs were served and trained under the wrong man with nothing saying so.
    This names a club nobody manages on its match day, a history that is not
    on disk, and one that has stopped being confirmed against its source (with
    what the last refresh could not settle).
    """
    served_path = DATA_DIR / "features" / "upcoming_features_serie_a.parquet"
    if not served_path.exists():
        return {"status": "OK", "detail": "no fixture rows built yet", "clubs": []}
    try:
        import pandas as pd

        from config.managers import (
            clubs_without_a_manager,
            manager_history_file,
            manager_history_status,
            manager_open_ends,
        )
        from scripts.utils.match_timing import to_utc

        clubs = clubs_without_a_manager(pd.read_parquet(served_path, columns=["home_team", "away_team", "match_date"]))
        on_disk = manager_history_file().exists()
        last_run = manager_history_status()
        confirmed_at = to_utc(last_run.get("confirmed_at"))
        age_days = (now_utc() - confirmed_at).total_seconds() / 86400 if confirmed_at else None
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"manager check failed: {type(e).__name__}: {e}", "clubs": []}
    # what the last refresh could not settle, in its own words
    open_ends = manager_open_ends(last_run)
    if last_run.get("error"):
        open_ends.append(str(last_run["error"]))
    why = f" (last refresh: {'; '.join(open_ends)})" if open_ends else ""
    problems = []
    if not on_disk:
        problems.append("no manager history on disk: every manager column is blank "
                        "(python -m scripts.data.refresh_transfers builds it)")
    else:
        if clubs:
            problems.append(f"nobody on file as managing {', '.join(clubs)} on their match day: their manager "
                            "columns are blank")
        if age_days is None:
            problems.append(f"the manager history has never been confirmed against Transfermarkt{why}")
        elif age_days > MANAGER_HISTORY_MAX_AGE_DAYS:
            problems.append(f"the manager history was last confirmed against Transfermarkt {age_days:.0f} days ago: "
                            f"a change since then is not in the frame{why}")
    if problems:
        return {"status": "WARNING", "clubs": clubs, "history_age_days": age_days, "detail": "; ".join(problems)}
    return {"status": "OK", "clubs": [], "history_age_days": age_days,
            "detail": "every club with a fixture coming has its manager on file, from a history confirmed "
                      f"{age_days * 24:.0f}h ago"}


def check_served_1x2() -> Dict:
    """Is every 1X2 on file the gated model's, and does every fixture the
    run was given have one?

    The served 1X2 is the 1X2 model alone. With no model on file, or one that
    could not be loaded, the xG models' Poisson stands in
    (``one_x_two_source`` "stand_in"): until 2026-12-05 nothing read that, and
    a model file that failed to load meant sixteen stand-in numbers under a
    header that said "gated model". And a fixture the feature build made no
    row for has no prediction at all: the run lists it under ``no_row`` in
    the file's header (until 2026-12-06 it was scored on a row put together
    from each club's last played match, which no model was trained on).
    check_engine_row_parity cannot name such a fixture, it walks the rows.
    """
    path = DATA_DIR / "upcoming" / "predictions.json"
    if not path.exists():
        return {"status": "OK", "detail": "no predictions on file", "stand_in": [], "no_row": [], "no_xg": []}
    try:
        on_file = json.loads(path.read_text())
        rows = on_file.get("predictions") or []
        no_row = sorted(str(name) for name in (on_file.get("no_row") or []))
    except (OSError, ValueError, AttributeError, TypeError) as e:
        return {"status": "WARNING", "detail": f"predictions.json could not be read: {type(e).__name__}: {e}",
                "stand_in": [], "no_row": [], "no_xg": []}

    def _name(row: dict) -> str:
        return f"{row.get('home_team')} vs {row.get('away_team')}"

    rows = [r for r in rows if isinstance(r, dict)]
    stand_in = sorted(_name(r) for r in rows if r.get("one_x_two_source") != "model")
    # The xG models' two numbers: the goal row's split, the goal-timing rows and
    # the score-range markets are made from them, and a row without them shows
    # none of those (a typed stand-in filled the fields until 2026-12-06).
    no_xg = sorted(_name(r) for r in rows if r.get("home_xg") is None or r.get("away_xg") is None)
    problems = []
    if stand_in:
        problems.append(f"{len(stand_in)} of {len(rows)} 1X2 on file are not the gated model's "
                        f"({', '.join(stand_in[:4])}{' ...' if len(stand_in) > 4 else ''}): the model is not on file "
                        "or could not be loaded, and the xG models' Poisson stands in")
    if no_row:
        problems.append(f"{len(no_row)} fixture(s) have no prediction ({', '.join(no_row[:4])}"
                        f"{' ...' if len(no_row) > 4 else ''}): the feature build made no row for them "
                        "(upcoming_features_serie_a.parquet), and a fixture is scored on its own row or not at all")
    if no_xg:
        problems.append(f"{len(no_xg)} of {len(rows)} fixtures have no expected goals from the xG models "
                        f"({', '.join(no_xg[:4])}{' ...' if len(no_xg) > 4 else ''}): the regressors are not on file "
                        "or could not be run, and nothing stands in for them")
    if problems:
        return {"status": "WARNING", "detail": "; ".join(problems), "stand_in": stand_in, "no_row": no_row,
                "no_xg": no_xg}
    return {"status": "OK", "stand_in": [], "no_row": [], "no_xg": [],
            "detail": f"all {len(rows)} 1X2 on file are the gated model's, and every fixture of the run has one"}


def check_served_follow() -> Dict:
    """Did the last try to bring a served file up to its sources leave it behind?

    ``run_full_pipeline.predictions_follow_the_frame`` (with the settlement
    job, every five minutes) builds the training frame again for its code, the
    fixture rows for the frame and the calendar, and the predictions for the
    rows and the models. A step that leaves its file behind (the build raised,
    or wrote nothing) is kept in data/pipeline/served_follow_state.json until
    the file is brought up, and tried again after FOLLOW_RETRY_MIN.

    Until 2026-12-06 that file was the retry clock's alone, and the failure a
    log line. With an engine that scores a fixture on its own row or not at
    all, it is the one place that says "the rows cannot be built": the run
    that can score no fixture writes no predictions.json, the last one stays
    on disk, and every check that reads it finds a healthy file.
    """
    path = DATA_DIR / "pipeline" / "served_follow_state.json"
    if not path.exists():
        return {"status": "OK", "detail": "no rebuild has left a served file behind", "behind": {}}
    try:
        state = json.loads(path.read_text())
        if not isinstance(state, dict):
            raise ValueError(f"holds a {type(state).__name__}, not the steps left behind")
    except (OSError, ValueError) as e:
        return {"status": "WARNING", "behind": {},
                "detail": f"served_follow_state.json could not be read: {type(e).__name__}: {e}"}
    names = {"frame": "the training frame", "rows": "the fixture rows", "predictions": "the predictions"}
    behind = {step: entry for step, entry in state.items() if step in names and isinstance(entry, dict)}
    if not behind:
        return {"status": "OK", "detail": "no rebuild has left a served file behind", "behind": {}}
    parts = []
    for step, entry in behind.items():
        tried = str(entry.get("tried_at") or "")[:16].replace("T", " ")
        parts.append(f"{names[step]}: {entry.get('why') or 'no reason kept'}"
                     f" (last tried {tried + ' UTC' if tried else 'at a time not kept'})")
    return {"status": "WARNING", "behind": behind,
            "detail": "the last rebuild left a served file behind its sources, and it is tried again every "
                      "half hour — " + "; ".join(parts)}


def check_goal_timing_gate() -> Dict:
    """Does the goal-timing simulator's gate speak for the rows being served?

    The simulator's rows (Vince o quasi, first half, first team to score, ...)
    are tier A where ``data/models/goal_process/backtest.json`` says the served
    row passed its walk-forward. That file is OF the models the row is built
    from (the xG regressors, the O/U lines in use): after one of them is
    released again it measures a row nobody is served, and every simulator row
    is shown with no tier until the gate is taken again. The matchweek retrain
    takes it after a release and the weekly job every Monday; a trainer run by
    hand, or a model released before its out-of-fold file was kept, is what
    this names.
    """
    try:
        from scripts.models import goal_process as gp
        state = gp.gate_state()
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"the gate could not be read: {type(e).__name__}: {e}"}
    if state["status"] == "ok":
        return {"status": "OK", "detail": f"{state['detail']}, taken {str(state.get('taken_at') or '?')[:10]}"}
    retake = "take it again: python -m scripts.models.goal_process --backtest"
    said = {
        "no_file": "no gate on file: every goal-timing row is shown unmeasured",
        "unreadable": state["detail"],
        "unmeasured": f"the served row could not be scored ({state['detail']}): every goal-timing row is shown unmeasured",
        "other_models": f"{state['detail']}: every goal-timing row is shown unmeasured",
    }[state["status"]]
    return {"status": "WARNING", "detail": f"{said}; {retake}", "gate_status": state["status"]}


def check_player_model() -> Dict:
    """Is a player model in use, and is the gate on file the gate of that fit?

    Every player prop (shots, fouls, a goal, a card) is priced by the model the
    weekly job fits on the match record, and carries a tier only from the gate
    measured with that fit. With no model, one fitted on other inputs, or a gate
    of another fit, the pages say nothing wrong: a player row is quietly his
    position's base rate, or a number shown unmeasured. This is where that is said.
    """
    try:
        from scripts.betting import player_predictions as floors
        state = floors.model_state()
    except Exception as e:  # noqa: BLE001 - a check that cannot run says so, it does not pass
        return {"status": "WARNING", "detail": f"the player model could not be read: {type(e).__name__}: {e}"}
    return {"status": "OK" if state["status"] == "ok" else "WARNING", "detail": state["detail"],
            "model_status": state["status"]}


COUNT_TOTALS_GATE_MAX_AGE_DAYS = 14  # the weekly job takes it every Monday; two missed Mondays is a job not running


def check_count_totals_gate(now: datetime | None = None) -> Dict:
    """Is the corners / cards gate on file and recent?

    A corners or cards over / under row is on the match page only while
    ``data/models/count_totals/backtest.json`` says its line passed its
    walk-forward. With no file nothing is shown; a file the weekly job has not
    taken again for two weeks is a verdict on a record that has moved on.
    """
    from scripts.prediction import count_totals as ct
    path = ct.BACKTEST_PATH
    if not path.exists():
        return {"status": "WARNING", "detail": "no corners / cards gate on file: no such row is shown; "
                                               "take it: python -m scripts.prediction.count_totals"}
    try:
        data = json.loads(path.read_text())
        gate = data["gate"]
        taken = datetime.fromisoformat(str(data["generated_at"]))
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {"status": "WARNING", "detail": f"the corners / cards gate cannot be read ({type(e).__name__}): "
                                               "no such row is shown"}
    now = now or datetime.now(UTC)
    if taken.tzinfo is None:
        taken = taken.replace(tzinfo=UTC)
    age = (now - taken).total_seconds() / 86400
    passed = sum(1 for g in gate.values() if isinstance(g, dict) and g.get("passed"))
    detail = f"{passed} of {len(gate)} lines pass, taken {age:.0f} day(s) ago"
    if age > COUNT_TOTALS_GATE_MAX_AGE_DAYS:
        return {"status": "WARNING", "detail": f"{detail}: the weekly job has not taken it again "
                                               f"for over {COUNT_TOTALS_GATE_MAX_AGE_DAYS} days"}
    return {"status": "OK", "detail": detail}


GRADE_GRACE_HOURS = 36  # the match's own day plus the overnight ingest; the archive dates a match, it does not time it


def check_predictions_graded(now: datetime | None = None) -> Dict:
    """Has every prediction archived for a match that should have been played
    by now been graded?

    The grader's empty list used to mean three things: nothing archived,
    nothing played yet, and a match table it could not read. From the 2026-12
    rebuild until 2026-12-05 it was the third (the rebuilt table had no
    ``result`` column, the read failed inside a broad ``except``), and Track
    Record, Analytics, the learning loop and calibration drift all reported an
    empty record over 8,112 played matches. The grader raises now; this is the
    standing question about what the reader is shown.

    CRITICAL: the match table cannot be graded against (the grader's reason).
    WARNING: a prediction archived for a match dated more than
    GRADE_GRACE_HOURS ago has no grade, named. A postponed fixture is the
    benign case and still worth its line: the archive holds a prediction for a
    day the match was not played on, and nothing else will ever say so."""

    now = now or now_utc()
    out: Dict = {"status": "OK", "archived": 0, "graded": 0, "ungraded": [], "detail": ""}
    try:
        from scripts.analysis import feedback_analyzer as fa
        from scripts.utils.json_utils import load_json_safe

        archive = load_json_safe(fa.ARCHIVE_PATH)
        if not archive or not isinstance(archive, dict):
            out["detail"] = "no prediction archived yet"
            return out
        entries = {key: entry for key, entry in archive.items() if isinstance(entry, dict)}
        out["archived"] = len(entries)
        try:
            graded = fa.match_predictions_to_results(league=None)
        except fa.GradingUnavailable as exc:
            out["status"] = "CRITICAL"
            out["detail"] = f"no prediction can be graded: {exc}"
            return out
        done = {row.get("archive_key") for row in graded}
        out["graded"] = len(done)
        cutoff = (now - timedelta(hours=GRADE_GRACE_HOURS)).date().isoformat()
        late = sorted(
            (str(entry.get("date"))[:10], entry.get("match") or f"{entry.get('home_team')} vs {entry.get('away_team')}")
            for key, entry in entries.items()
            if key not in done and str(entry.get("date") or "")[:10] and str(entry.get("date"))[:10] < cutoff
        )
        if late:
            out["status"] = "WARNING"
            out["ungraded"] = [f"{match} ({day})" for day, match in late]
            shown = ", ".join(out["ungraded"][-5:])
            more = f" and {len(late) - 5} older" if len(late) > 5 else ""
            out["detail"] = (f"{len(late)} archived prediction(s) for a match dated before {cutoff} have no grade: "
                             f"{shown}{more} (postponed, or the match never reached the table)")
        else:
            waiting = len(entries) - len(done)
            out["detail"] = f"{len(done)} of {len(entries)} archived prediction(s) graded, {waiting} not played yet"
        return out
    except Exception as exc:  # noqa: BLE001
        out["status"] = "UNKNOWN"
        out["detail"] = f"{type(exc).__name__}: {exc}"
        return out


LINEUP_PREDICTIONS_MAX_AGE_H = 26  # the morning and the evening run each rewrite the file
LINEUP_GATE_MAX_AGE_DAYS = 10  # the weekly job re-takes the backtest
CUP_SHEET_MAX_LAG_H = 36  # a cup tie's team sheet is fetched by the next matchday ingest
# the match clock asks the press's page every two hours with a kickoff ahead (hourly on its eve), the two daily
# runs whenever; a page up and empty between two rounds has not answered (gazzetta_probabili.fetch_live)
PRESS_MAX_AGE_H = 14
PRESS_FIXTURE_DAYS = 3  # the page is rewritten for a round in the days before it
# From a round's last kickoff until the paper writes the next one the page is up with no line-ups in it
# (seen 2026-12-07, two hours after the round's last match). Asked and answered that way, it is the paper
# with nothing to say yet, and it is said as a problem only this near a fixture: every capture on file
# from inside two days of a round's first kickoff holds line-ups (53 of them on 2026-12-07; how many days
# before a round the page is written, the archive's captures do not say).
PRESS_EMPTY_FIXTURE_DAYS = 1


def _cup_sheets_behind(now: datetime) -> list[str]:
    """What is wrong with the team sheets outside the league that the line-up
    predictor reads (who played the cup tie before a league match, who the
    club fielded in its pre-season): no table, or a tie played with no sheet."""
    from config.settings import get_current_season
    from scraper import espn_archive as ea
    from scripts.prediction import lineup_predictor as lp

    if not lp.CUP_LINEUPS_PATH.exists():
        return [
            "no table of the team sheets outside the league on file (cup_lineups.parquet): who played a cup tie "
            "or a pre-season friendly is not read (python -m scripts.data.build_espn_record)"
        ]
    season = get_current_season()
    late = []
    for event_id, event in ea.cup_events([season]).items():
        kickoff = event.get("kickoff")
        if not event.get("completed") or kickoff is None:
            continue
        if (now - kickoff).total_seconds() / 3600 > CUP_SHEET_MAX_LAG_H and not ea.cup_summary_path(
            season, event_id
        ).exists():
            late.append(event_id)
    if late:
        return [
            f"{len(late)} match(es) outside the league played more than {CUP_SHEET_MAX_LAG_H}h ago with no team "
            f"sheet on file (ESPN event {', '.join(sorted(late)[:3])}): who was rested for them is not read "
            "(python -m scraper.espn_archive --cups)"
        ]
    return []


def _press_behind(now: datetime, coming: list[dict]) -> tuple[list[str], Dict]:
    """Is the press's probable line-ups page being read while something served
    depends on it? Nothing does until the backtest says so (``press.ships``,
    ``press.out_rule``): then a fixture inside ``PRESS_FIXTURE_DAYS`` with the
    page not read for ``PRESS_MAX_AGE_H`` is said, with the last attempt's
    outcome. "Read" is the last time it gave line-ups the parser could read
    (``answered_at``): a page whose layout changed is fetched every two hours
    and has not answered since. A page that is up with no line-ups in it
    (``no_lineups``, the paper between two rounds) is said only with a fixture
    inside ``PRESS_EMPTY_FIXTURE_DAYS``, and only while the page is still being
    asked: a reader that stopped asking is behind whatever it last saw."""
    from scraper import gazzetta_probabili as gz
    from scripts.prediction import lineup_predictor as lp
    from scripts.utils.match_timing import to_utc

    gate = lp.read_press_gate()
    info: Dict = {"in_the_model": gate["ships"], "out_rule": gate["out_rule"]}
    if not (gate["ships"] or gate["out_rule"]):
        return [], info
    state = gz.live_state()
    answered = to_utc(state.get("answered_at")) if state.get("answered_at") else None
    age_h = (now - answered).total_seconds() / 3600 if answered is not None else None
    info["read_hours_ago"] = round(age_h, 1) if age_h is not None else None
    days = [(fx["day"].date() - now.date()).days for fx in coming]
    soon = any(0 <= d <= PRESS_FIXTURE_DAYS for d in days)
    outcome = state.get("outcome") or "none"
    asked = to_utc(state.get("asked_at")) if state.get("asked_at") else None
    being_asked = asked is not None and (now - asked).total_seconds() <= PRESS_MAX_AGE_H * 3600
    info["page_empty"] = outcome == "no_lineups"
    between_rounds = (
        outcome == "no_lineups" and being_asked and not any(0 <= d <= PRESS_EMPTY_FIXTURE_DAYS for d in days)
    )
    if soon and (age_h is None or age_h > PRESS_MAX_AGE_H) and not between_rounds:
        when = f"{age_h:.0f}h ago" if age_h is not None else "never"
        if outcome == "unparsed":
            outcome = "unparsed, the page holds line-ups the parser cannot read: has its layout changed?"
        elif outcome == "no_lineups":
            outcome = "no_lineups, the page is up with no line-ups in it"
        return [
            f"the press's probable line-ups were last read {when} (limit {PRESS_MAX_AGE_H}h, last attempt: "
            f"{outcome}) with a fixture inside {PRESS_FIXTURE_DAYS} days: the predicted "
            "elevens do not have the page's latest eleven or its list of unavailable players"
        ], info
    return [], info


def check_lineup_predictions(now: datetime | None = None) -> Dict:
    """Does every club with a fixture coming have a predicted eleven on file,
    written lately, with a start probability a backtest stands behind?

    The pages, the Telegram cards and the player-prop engine read
    ``lineup_predictions.json``. From the 2026-12 rebuild until 2026-12-05 the
    file was not written at all (the predictor read one Sofascore JSON per
    match) and nothing said so: a missing file is "no line-up data" on a page
    and the last eleven in the prop engine. WARNING, each with its reason:

    - fixtures are coming and the file is absent, unreadable or older than
      ``LINEUP_PREDICTIONS_MAX_AGE_H``;
    - a club's next fixture has no eleven of eleven (named);
    - the predictor's backtest is not on file, did not pass, or was last taken
      more than ``LINEUP_GATE_MAX_AGE_DAYS`` ago: without a passed gate the
      eleven is listed with no start probability and priced as starters;
    - the team sheets outside the league are not on file, or a cup tie was
      played with no sheet fetched (``_cup_sheets_behind``);
    - the press's page is an input of what is served and has not been read
      lately with a fixture close (``_press_behind``).
    """
    now = now or now_utc()
    out: Dict = {"status": "OK", "clubs": [], "detail": ""}
    try:
        from scripts.prediction import lineup_predictor as lp
        from scripts.utils.json_utils import load_json_safe
        from scripts.utils.match_timing import to_utc

        today = now.date().isoformat()
        coming = [fx for fx in lp._fixtures(lp.FIXTURES_PATH) if fx["day"].strftime("%Y-%m-%d") >= today]
        if not coming:
            out["detail"] = "no fixture coming"
            return out
        problems: list[str] = []

        doc = load_json_safe(lp.OUT_PATH)
        matches = doc.get("matches") if isinstance(doc, dict) else None
        written = to_utc(doc.get("generated_at")) if isinstance(doc, dict) else None
        if not isinstance(matches, dict) or written is None:
            problems.append(
                f"no predicted line-ups on file for {len(coming)} fixture(s) coming: the pages show none and a "
                "player is priced on his club's last eleven (python -m scripts.prediction.lineup_predictor)"
            )
        else:
            age_h = (now - written).total_seconds() / 3600
            out["age_hours"] = round(age_h, 1)
            if age_h > LINEUP_PREDICTIONS_MAX_AGE_H:
                problems.append(
                    f"the predicted line-ups were last written {age_h:.0f}h ago (limit "
                    f"{LINEUP_PREDICTIONS_MAX_AGE_H}h): matches played and players listed out since are not in them"
                )
            seen: set[str] = set()
            for fx in coming:
                entry = matches.get(fx["match"])
                for side in ("home", "away"):
                    club = fx[f"{side}_team"]
                    if club in seen:
                        continue
                    seen.add(club)
                    if entry is None and fx["day"].strftime("%Y-%m-%d") == today:
                        continue  # match day: played and never predicted cannot be told from here, the sheet rules
                    eleven = ((entry or {}).get(f"{side}_lineup") or {}).get("predicted_xi") or []
                    if len(eleven) != 11:
                        out["clubs"].append(club)
            out["clubs"].sort()
            if out["clubs"]:
                problems.append(
                    f"no predicted eleven for {', '.join(out['clubs'])} in their next fixture "
                    "(no match in the record, or fewer than eleven men to pick from)"
                )

        gate_doc = load_json_safe(lp.BACKTEST_PATH)
        gate = lp.read_gate().get(lp.NEXT, {})
        taken = to_utc(gate_doc.get("generated_at")) if isinstance(gate_doc, dict) else None
        out["gate"] = {"passed": bool(gate.get("passed")), "skill": gate.get("skill"), "z": gate.get("z")}
        if taken is None:
            problems.append(
                "the line-up predictor has no backtest on file: no start probability is written and a predicted "
                "starter is priced as a starter (python -m scripts.prediction.lineup_predictor --validate)"
            )
        elif not gate.get("passed"):
            problems.append(
                f"the line-up predictor did not pass its backtest (skill {gate.get('skill')} against the last "
                f"eleven, z {gate.get('z')}): no start probability is written"
            )
        elif (now - taken).total_seconds() / 86400 > LINEUP_GATE_MAX_AGE_DAYS:
            problems.append(
                f"the line-up predictor's backtest was last taken {(now - taken).total_seconds() / 86400:.0f} days "
                "ago: the weekly job's lineup_gate step is not re-taking it"
            )

        # The injury list is a day's list, and the predictor drops one older than
        # its limit: then nobody is left out of an eleven for injury, silently.
        _injury_file, injuries_taken = lp.newest_injury_list()
        if injuries_taken is None:
            problems.append(
                "no injury list on file: nobody is left out of a predicted eleven for injury "
                "(the day's list is taken by the first pipeline run of the day, scraper.injuries)"
            )
        else:
            list_age = (now.date() - injuries_taken.date()).days
            out["injury_list_age_days"] = list_age
            if list_age > lp.INJURY_MAX_AGE_DAYS:
                problems.append(
                    f"the injury list on file was taken {list_age} days ago (limit {lp.INJURY_MAX_AGE_DAYS}): "
                    "nobody is left out of a predicted eleven for injury"
                )

        # the two sources beside the league's own sheets
        problems.extend(_cup_sheets_behind(now))
        press_problems, out["press"] = _press_behind(now, coming)
        problems.extend(press_problems)

        if problems:
            out["status"] = "WARNING"
            out["detail"] = "; ".join(problems)
        else:
            out["detail"] = (
                f"{len(coming)} fixture(s) coming, an eleven for every club's next one, written "
                f"{out.get('age_hours', 0):.0f}h ago"
            )
        return out
    except Exception as exc:  # noqa: BLE001
        out["status"] = "UNKNOWN"
        out["detail"] = f"{type(exc).__name__}: {exc}"
        return out


def _sub_check_issues(group: str, checks: Dict) -> list[tuple[str, str]]:
    """Every sub-check that has something to say, said.

    The report used to read a sub-check's `issues` list and nothing else, so a
    WARNING that carried none was dropped (probabilities that do not sum to
    one; predictions against odds, on every keyless run) and so was a
    sub-check that raised inside itself (ERROR). The first says what it holds;
    the second says it did not run."""
    said: list[tuple[str, str]] = []
    for name, data in checks.items():
        if not isinstance(data, dict):
            continue
        status = data.get("status")
        if status in ("WARNING", "CRITICAL"):
            lines = data.get("issues") or [
                ", ".join(f"{key}={value}" for key, value in data.items() if key not in ("status", "issues"))[:300]
                or "no detail given"
            ]
            said.extend((status, f"{group} ({name}): {line}") for line in lines)
        elif status in ("ERROR", "UNKNOWN"):
            why = data.get("error") or data.get("detail") or "no reason given"
            said.append(("WARNING", f"{group} ({name}): the check could not run: {why}"))
    return said


def run_health_check() -> Dict:
    """Run all health checks and return unified result."""
    result = {
        "timestamp": now_utc().isoformat(),
        "overall_status": "HEALTHY",
        "data_freshness": check_data_freshness(),
        "data_quality": check_data_quality(),
        "silent_failures": check_silent_failures(),
        "disk_space": check_disk_space(),
        "lineup_sources": check_lineup_sources(),
        "player_stats_coverage": check_player_stats_coverage(),
        "picks_journal_activity": check_picks_journal_activity(),
        "priced_rows": check_priced_rows(),
        "referee_coverage": check_referee_coverage(),
        "launchd_plists": check_launchd_plists(),
        "live_loop": check_live_loop(),
        "live_engine": check_live_engine(),
        "services_code": check_services_run_the_code_on_disk(),
        "code_sync": check_code_sync(),
        "remote_control": check_remote_control(),
        "match_record_completeness": check_match_record_completeness(),
        "log_sizes": check_log_sizes(),
        "feature_model_alignment": check_feature_model_alignment(),
        "served_inputs": check_served_inputs(),
        "served_vs_trained": check_served_vs_trained(),
        "engine_row_parity": check_engine_row_parity(),
        "served_replay": check_served_replay(),
        "stadiums_on_file": check_stadiums_on_file(),
        "transfermarkt_ids": check_transfermarkt_ids_on_file(),
        "managers_on_file": check_managers_on_file(),
        "club_calendars": check_club_calendars(),
        "predictions_graded": check_predictions_graded(),
        "served_1x2": check_served_1x2(),
        "served_follow": check_served_follow(),
        "goal_timing_gate": check_goal_timing_gate(),
        "count_totals_gate": check_count_totals_gate(),
        "player_model": check_player_model(),
        "model_freshness": check_model_freshness(),
        "model_consistency": check_model_metadata_consistency(),
        "calibration_drift": check_calibration_drift(),
        "betting_health": check_betting_health(),
        "lineup_predictions": check_lineup_predictions(),
        "system_integrity": check_system_integrity(),
        "issues": [],
    }

    # Determine overall status
    issues = []

    # Data issues
    for name, check in result["data_freshness"].items():
        if check["status"] == "MISSING":
            issues.append(("WARNING", f"Data file missing: {name}"))
        elif check["status"] == "STALE":
            issues.append(("WARNING", f"Data file stale: {name} ({check.get('note') or check['age']})"))

    # Model issues
    for name, check in result["model_freshness"].items():
        if check["status"] == "MISSING":
            issues.append(("CRITICAL", f"Model missing: {name}"))
        elif check["status"] == "STALE":
            issues.append(("WARNING", f"Model stale: {name} ({check['age']})"))

    # Model consistency issues (KB#19)
    consistency = result.get("model_consistency", {})
    if consistency.get("status") == "WARNING":
        for check in consistency.get("checks", []):
            if "issue" in check:
                issues.append(("WARNING", f"Model metadata mismatch: {check['issue']}"))

    # Betting issues
    betting_status = result["betting_health"].get("status", "OK")
    if betting_status == "CRITICAL":
        drift_alerts = result["betting_health"]["details"].get("drift", {}).get("alerts", [])
        for a in drift_alerts:
            issues.append(("CRITICAL", a["message"]))
    elif betting_status == "WARNING":
        drift_alerts = result["betting_health"]["details"].get("drift", {}).get("alerts", [])
        for a in drift_alerts:
            issues.append(("WARNING", a["message"]))

    # Predicted line-ups: the file the pages and the prop engine read
    lineups = result.get("lineup_predictions", {})
    if lineups.get("status") == "WARNING":
        issues.append(("WARNING", f"Predicted line-ups: {lineups.get('detail')}"))

    # Live calibration drift (rolling ECE on archived 1X2 predictions)
    calib = result.get("calibration_drift", {}).get("calibration_1x2", {})
    if calib.get("status") in ("WARNING", "CRITICAL"):
        # Quote the null floor, not a constant: an ECE of 0.09 is alarming at
        # n=800 and unremarkable at n=100, and the alert text is where that
        # distinction was previously lost.
        issues.append((calib["status"],
                       f"1X2 calibration drift: rolling-{calib.get('n')} ECE "
                       f"{calib.get('ece')} vs perfectly-calibrated floor "
                       f"p90 {calib.get('null_ece_p90')} / "
                       f"p99 {calib.get('null_ece_p99')} "
                       f"({calib.get('newest_graded_age_days')}d old)"))

    # System issues
    if not result["system_integrity"].get("imports_ok", True):
        issues.append(("CRITICAL", "Missing critical Python packages"))

    # Disk space issues
    lu = result.get("lineup_sources", {})
    if lu.get("status") == "CRITICAL":
        issues.append(("CRITICAL", f"Lineup chain: {lu.get('reason')}"))
    ps = result.get("player_stats_coverage", {})
    if ps.get("status") in ("CRITICAL", "WARNING"):
        issues.append((ps["status"], f"Player stats: {ps.get('detail')}"))
    pj = result.get("picks_journal_activity", {})
    if pj.get("status") == "WARNING":
        issues.append(("WARNING", f"Picks journal: {pj.get('detail')}"))
    pr = result.get("priced_rows", {})
    if pr.get("status") == "WARNING":
        issues.append(("WARNING", f"Priced rows: {pr.get('detail')}"))
    rc = result.get("referee_coverage", {})
    if rc.get("status") == "WARNING":
        issues.append(("WARNING", f"Referees: {rc.get('detail')}"))
    mr = result.get("match_record_completeness", {})
    if mr.get("status") == "WARNING":
        issues.append(("WARNING", f"Match record: {mr.get('detail')}"))
    # Both were computed and never read: a job that is not installed, or a
    # dead live loop, left the overall status HEALTHY.
    jobs = result.get("launchd_plists", {})
    if jobs.get("status") == "WARNING":
        fix = f" — fix: {jobs['fix']}" if jobs.get("fix") else ""
        issues.append(("WARNING", f"Scheduled jobs: {jobs.get('detail')}{fix}"))
    loop = result.get("live_loop", {})
    if loop.get("status") in ("WARNING", "CRITICAL"):
        issues.append((loop["status"], f"Live loop: {loop.get('detail')}"))
    engine = result.get("live_engine", {})
    if engine.get("status") in ("WARNING", "CRITICAL"):
        issues.append(("WARNING", f"In-play engine: {engine.get('detail')}"))
    services = result.get("services_code", {})
    if services.get("status") == "WARNING":
        issues.append(("WARNING", f"Always-on processes: {services.get('detail')}"))
    remote = result.get("remote_control", {})
    if remote.get("status") == "WARNING":
        issues.append(("WARNING", f"Remote Control session: {remote.get('detail')}"))
    sync = result.get("code_sync", {})
    if sync.get("status") == "WARNING":
        for problem in sync.get("problems") or [sync.get("detail")]:
            issues.append(("WARNING", f"Code sync: {problem}"))

    disk = result.get("disk_space", {})
    if disk.get("status") == "CRITICAL":
        issues.append(("CRITICAL", f"Disk space critically low: {disk.get('free_pct', 0):.1f}% free ({disk.get('free_gb', 0)} GB)"))
    elif disk.get("status") == "WARNING":
        issues.append(("WARNING", f"Disk space low: {disk.get('free_pct', 0):.1f}% free"))

    # Log size issues
    logs = result.get("log_sizes", {})
    if logs.get("status") == "WARNING":
        for lg in logs.get("large_logs", []):
            issues.append(("WARNING", f"Large log file: {lg['file']} ({lg['size_mb']} MB)"))

    # Feature-model alignment issues. Optional lineup-dependent features
    # missing is expected (handled at predict time as NaN); demote to INFO.
    alignment = result.get("feature_model_alignment", {})
    align_status = alignment.get("status", "OK")
    for iss in alignment.get("issues", []):
        if "optional lineup-dependent" in iss:
            issues.append(("INFO", f"Feature note: {iss}"))
        elif align_status == "CRITICAL":
            issues.append(("CRITICAL", f"Feature-model mismatch: {iss}"))
        else:
            issues.append(("WARNING", f"Feature-model mismatch: {iss}"))

    si = result.get("served_inputs", {})
    if si.get("status") == "WARNING":
        issues.append(("WARNING", f"Served inputs: {si.get('detail')}"))

    st = result.get("served_vs_trained", {})
    if st.get("status") == "WARNING":
        issues.append(("WARNING", f"Served vs trained: {st.get('detail')}"))

    parity = result.get("engine_row_parity", {})
    if parity.get("status") == "WARNING":
        issues.append(("WARNING", f"Engine row: {parity.get('detail')}"))

    replay = result.get("served_replay", {})
    if replay.get("status") == "WARNING":
        issues.append(("WARNING", f"Served replay: {replay.get('detail')}"))

    grounds = result.get("stadiums_on_file", {})
    if grounds.get("status") == "WARNING":
        issues.append(("WARNING", f"Stadiums: {grounds.get('detail')}"))

    tm_ids = result.get("transfermarkt_ids", {})
    if tm_ids.get("status") == "WARNING":
        issues.append(("WARNING", f"Transfermarkt ids: {tm_ids.get('detail')}"))

    grading = result.get("predictions_graded", {})
    if grading.get("status") in ("WARNING", "CRITICAL"):
        issues.append((grading["status"], f"Prediction grading: {grading.get('detail')}"))

    served_1x2 = result.get("served_1x2", {})
    if served_1x2.get("status") == "WARNING":
        issues.append(("WARNING", f"Served 1X2: {served_1x2.get('detail')}"))

    served_follow = result.get("served_follow", {})
    if served_follow.get("status") == "WARNING":
        issues.append(("WARNING", f"Served files: {served_follow.get('detail')}"))

    timing_gate = result.get("goal_timing_gate", {})
    if timing_gate.get("status") == "WARNING":
        issues.append(("WARNING", f"Goal-timing gate: {timing_gate.get('detail')}"))

    counts_gate = result.get("count_totals_gate", {})
    if counts_gate.get("status") == "WARNING":
        issues.append(("WARNING", f"Corners / cards gate: {counts_gate.get('detail')}"))

    props_model = result.get("player_model", {})
    if props_model.get("status") == "WARNING":
        issues.append(("WARNING", f"Player model: {props_model.get('detail')}"))

    crew = result.get("managers_on_file", {})
    if crew.get("status") == "WARNING":
        issues.append(("WARNING", f"Managers: {crew.get('detail')}"))

    calendars = result.get("club_calendars", {})
    if calendars.get("status") == "WARNING":
        issues.append(("WARNING", f"Club calendars: {calendars.get('detail')}"))

    # Data quality issues, and the silent-failure classes the 2026-05-31
    # diagnostic found (things that left every other check GREEN while the
    # pipeline rotted).
    issues.extend(_sub_check_issues("Data quality", result.get("data_quality", {})))
    issues.extend(_sub_check_issues("Silent failure", result.get("silent_failures", {})))

    # A check that did not run is not a check that passed. One that raised
    # inside itself came back ERROR / UNKNOWN and nothing here read it.
    for name, check in result.items():
        if not isinstance(check, dict) or check.get("status") not in ("ERROR", "UNKNOWN"):
            continue
        if name == "feature_model_alignment" and check.get("issues"):
            continue  # said above, as a mismatch line
        why = check.get("error") or check.get("detail") or check.get("reason") or "no reason given"
        issues.append(("WARNING", f"Health check {name} could not run: {why}"))

    result["issues"] = issues

    # Overall status
    if any(level == "CRITICAL" for level, _ in issues):
        result["overall_status"] = "CRITICAL"
    elif any(level == "WARNING" for level, _ in issues):
        result["overall_status"] = "WARNING"

    # NOTE: Notifications are NOT sent here — callers (monitor.py, CLI) are
    # responsible for deciding when/how to alert. This prevents duplicate
    # notifications when run_health_check() is called from monitor.py which
    # has its own notification logic with deduplication.

    return result


def print_health_check(result: Dict):
    """Print formatted health check to console."""
    status = result["overall_status"]
    status_icon = {"HEALTHY": "[OK]", "WARNING": "[!!]", "CRITICAL": "[XX]"}.get(status, "[??]")

    print()
    print("=" * 60)
    print(f"  SYSTEM HEALTH CHECK  {status_icon} {status}")
    print(f"  {result['timestamp'][:19]}")
    print("=" * 60)

    # Data freshness
    print("\n  DATA FRESHNESS:")
    for name, check in result["data_freshness"].items():
        icon = "[OK]" if check["status"] == "OK" else "[!!]" if check["status"] == "STALE" else "[XX]"
        print(f"    {icon} {name:<22} {check['age']:>12}")

    # Models
    print("\n  MODELS:")
    for name, check in result["model_freshness"].items():
        icon = "[OK]" if check["status"] == "OK" else "[!!]" if check["status"] == "STALE" else "[XX]"
        print(f"    {icon} {name:<22} {check['age']:>12}")

    # Betting
    print("\n  BETTING:")
    journal = result["betting_health"].get("details", {}).get("journal", {})
    if journal and not journal.get("error"):
        print(f"    Bets: {journal.get('total_bets', 0)} total "
              f"({journal.get('pending', 0)} pending, {journal.get('settled', 0)} settled)")
        print(f"    ROI:  {journal.get('roi_pct', 0):+.1f}%  |  "
              f"P&L: ${journal.get('total_profit', 0):+,.2f}")
        clv = journal.get("clv_avg_pct", 0)
        if clv:
            print(f"    CLV:  {clv:+.1f}%")
    bankroll = result["betting_health"].get("details", {}).get("bankroll", {})
    if bankroll:
        current = bankroll.get("current", 0)
        initial = bankroll.get("initial", 0)
        growth = ((current / initial) - 1) * 100 if initial > 0 else 0
        print(f"    Bank: ${current:,.2f} (${initial:,.2f} initial, {growth:+.1f}%)")

    # System
    print("\n  SYSTEM:")
    integrity = result["system_integrity"]
    for pkg, status in integrity.get("checks", {}).items():
        if status == "OK" or status.startswith("OK"):
            continue  # Only show issues
        print(f"    [!!] {pkg}: {status}")
    if all(s == "OK" or s.startswith("OK") for s in integrity.get("checks", {}).values()):
        print(f"    [OK] All packages and configs verified")

    # Issues summary
    issues = result.get("issues", [])
    if issues:
        print(f"\n  ISSUES ({len(issues)}):")
        for level, msg in issues:
            icon = "[!!]" if level == "WARNING" else "[XX]"
            print(f"    {icon} {msg}")
    else:
        print(f"\n  No issues detected")

    print()
    print("=" * 60)


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Production health check")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    result = run_health_check()

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print_health_check(result)

    # Send notification for critical issues when run standalone (not via monitor)
    critical = [i for i in result.get("issues", []) if i[0] == "CRITICAL"]
    if critical:
        try:
            from scripts.pipeline.notify import notify
            notify("\n".join(i[1] for i in critical),
                   title="Health Check: CRITICAL", level="error", category="alert")
        except Exception:
            pass

    # Exit codes
    if result["overall_status"] == "CRITICAL":
        sys.exit(2)
    elif result["overall_status"] == "WARNING":
        sys.exit(1)
    sys.exit(0)
