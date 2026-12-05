#!/usr/bin/env python3
"""Automated health monitor — runs every 30 min via launchd.

Combines the existing health_check with live API validation and staleness
detection so broken keys / stalled pipelines are caught within the hour
instead of after 16 days.

Checks:
  1. All existing health_check checks (data freshness, models, betting, system)
  2. Odds API key alive? (GET /v4/sports/ — costs 0 requests)
  3. Gemini + Groq API keys alive? (minimal ping requests)
  3. Perplexity API key alive? (tiny chat completion)
  4. Last successful pipeline run age (from pipeline_state.json)
  5. Last successful odds fetch age (from api_usage.json)
  6. Pending bets past match time (placed_bets.json entries > 3h old)

Outputs:
  - data/monitoring/health_status.json  (always written)
  - logs/monitor.log                    (always appended)
  - macOS notification                  (on CRITICAL only)

Usage:
    python -m scripts.pipeline.monitor          # Run all checks
    python -m scripts.pipeline.monitor --json   # Machine-readable output
    python -m scripts.pipeline.monitor --quiet  # Only output on failure

Exit codes: 0=HEALTHY, 1=WARNING, 2=CRITICAL
"""

import json
import logging
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.settings import DATA_DIR, PROJECT_ROOT, atomic_write_json, in_test_process
from scripts.pipeline.health_check import run_health_check
from scripts.utils.json_utils import load_json_safe
from scripts.utils.match_timing import now_local, now_utc

# ─── Paths ───
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "monitor.log"
STATUS_FILE = DATA_DIR / "monitoring" / "health_status.json"

# ─── Thresholds ───
MAX_PIPELINE_RUN_AGE_HOURS = 36      # Pipeline should run at least daily
MAX_ODDS_FETCH_AGE_HOURS = 24        # Odds fetched at least once per day
# football-data.co.uk refreshes fixtures.csv on Tuesdays and Fridays: the longest
# gap between two files is Friday to Tuesday, four days, plus half a day of slack.
FREE_FILE_MAX_AGE_HOURS = 4 * 24 + 12
PENDING_BET_STALE_HOURS = 3          # Bets older than 3h should be settled

# ─── Logging ───
log = logging.getLogger("monitor")
log.setLevel(logging.INFO)
log.propagate = False

if not log.handlers:
    # No file in a test process: importing the monitor must not open the live log.
    if not in_test_process():
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        _file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        _file_handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s"
        ))
        log.addHandler(_file_handler)

    _console_handler = logging.StreamHandler()
    _console_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s"
    ))
    log.addHandler(_console_handler)


# ─── Helpers ───

def _load_env_key(name: str) -> str:
    """Load an API key from environment or .env file.

    Delegates to scripts.pipeline.notify._load_env_key.
    """
    from scripts.pipeline.notify import _load_env_key as _impl

    return _impl(name)


def _iso_age_hours(iso_str: str) -> float:
    """Return hours since an ISO timestamp, or -1 if unparseable.

    Handles both timezone-aware and timezone-naive ISO strings — naive ones
    are treated as UTC, which is consistent with how the rest of the project
    writes timestamps.
    """
    if not iso_str:
        return -1
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        # Normalize: if naive, assume UTC; if aware, keep as is
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return (datetime.now(UTC) - dt).total_seconds() / 3600
    except (ValueError, TypeError):
        return -1


# ─── Check functions ───

def check_odds_api_key() -> Dict:
    """Validate the Odds API key with a zero-cost /v4/sports/ call."""
    import urllib.error
    import urllib.request

    key = _load_env_key("ODDS_API_KEY")
    if not key:
        # A WARNING with its consequence, not CRITICAL: running without a key is
        # a mode the system is built for (odds_fetcher prices the slate from the
        # free football-data.co.uk file), and a permanent CRITICAL hides the next
        # real one. A key that is SET and refused stays CRITICAL below.
        return {"status": "WARNING", "keyless": True,
                "detail": ("ODDS_API_KEY not set: prices come from football-data.co.uk's free file "
                           "(refreshed Tue/Fri, no 1.5 line), which nobody can bet at, so every bet is "
                           "PAPER and no market can earn real stakes until a key is in .env")}

    url = f"https://api.the-odds-api.com/v4/sports/?apiKey={key}"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                remaining = resp.headers.get("x-requests-remaining", "?")
                try:
                    remaining_int = int(remaining)
                except (TypeError, ValueError):
                    remaining_int = None
                from config.settings import ODDS_API_MONTHLY_CREDITS, ODDS_API_SOFT_STOP
                if remaining_int is not None and remaining_int <= 0:
                    status = "CRITICAL"
                    detail = (f"Odds API quota EXHAUSTED ({remaining} of "
                              f"{ODDS_API_MONTHLY_CREDITS} credits remaining)")
                elif remaining_int is not None and remaining_int < ODDS_API_SOFT_STOP:
                    status = "WARNING"
                    detail = (f"Odds API quota low ({remaining} of {ODDS_API_MONTHLY_CREDITS} credits "
                              f"remaining, soft stop {ODDS_API_SOFT_STOP}: only the T-30 and closing "
                              f"captures still run)")
                else:
                    status = "OK"
                    detail = f"Key valid, {remaining} of {ODDS_API_MONTHLY_CREDITS} credits remaining"
                return {
                    "status": status,
                    "detail": detail,
                    "requests_remaining": remaining,
                }
            return {"status": "WARNING", "detail": f"HTTP {resp.status}"}
    except urllib.error.HTTPError as e:
        if e.code == 401:
            return {"status": "CRITICAL", "detail": "Odds API key INVALID (401)"}
        return {"status": "WARNING", "detail": f"HTTP {e.code}: {e.reason}"}
    except Exception as e:
        return {"status": "WARNING", "detail": f"Connection failed: {e}"}


def check_gemini_api_key() -> Dict:
    """Validate the Google Gemini API key with a minimal request."""
    key = _load_env_key("GOOGLE_GEMINI_KEY")
    if not key:
        # optional and unset is a state, not something to act on every 30 minutes
        return {"status": "OK", "detail": "GOOGLE_GEMINI_KEY not set (optional: AI match reasoning is off)"}

    try:
        from google import genai
        client = genai.Client(api_key=key)
        from google.genai import types as genai_types
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents="Say OK.",
            config=genai_types.GenerateContentConfig(
                max_output_tokens=10,
                thinking_config=genai_types.ThinkingConfig(thinking_budget=0),
            ),
        )
        if response.text is not None:
            return {"status": "OK", "detail": "Gemini key valid"}
        return {"status": "WARNING", "detail": "Gemini returned empty response"}
    except Exception as e:
        err = str(e)
        if "401" in err or "403" in err or "INVALID" in err.upper() or "API_KEY" in err.upper():
            return {"status": "CRITICAL", "detail": f"Gemini key INVALID: {err[:80]}"}
        if "429" in err:
            return {"status": "OK", "detail": "Gemini key valid (rate limited)"}
        # Google-side availability, not our key. A 503 UNAVAILABLE / "model is
        # overloaded" means Google authenticated us and then declined to serve --
        # exactly as much proof the key works as a 429. Reporting it as WARNING
        # pinned a permanent yellow banner on /analytics for a condition nobody
        # here can act on, which is the failure mode the weekly-refresh fix
        # (efac03d) named: a step that cannot succeed must be a watch, not a gate.
        upper = err.upper()
        if any(code in err for code in ("500", "502", "503", "504")) or \
                "UNAVAILABLE" in upper or "OVERLOADED" in upper:
            return {"status": "OK", "detail": f"Gemini key valid (service busy: {err[:60]})"}
        return {"status": "WARNING", "detail": f"Gemini check failed: {err[:80]}"}


def _sentiment_enabled() -> bool:
    return os.environ.get("RUN_SENTIMENT", "").lower() in ("1", "true", "yes")


def check_groq_api_key() -> Dict:
    """Validate the Groq API key with a minimal request.

    Gated on RUN_SENTIMENT: sentiment has been default-OFF since 2026-05-06
    and nothing else calls Groq, so a key problem for a disabled feature must
    not page — it was the channel's only CRITICAL on go-live morning, over a
    feature that cannot run. Flipping RUN_SENTIMENT=1 re-arms the probe.
    """
    if not _sentiment_enabled():
        return {"status": "OK",
                "detail": "sentiment disabled (RUN_SENTIMENT unset) — key not probed"}
    key = _load_env_key("GROQ_API_KEY")
    if not key:
        return {"status": "WARNING", "detail": "GROQ_API_KEY not set (optional)"}

    try:
        from groq import Groq
        client = Groq(api_key=key)
        # List models rather than completing against a named one. The old probe
        # hardcoded llama-3.3-70b-versatile, which Groq decommissioned — the
        # check then reported a 404 every 30 minutes about a PERFECTLY VALID
        # key, because it was asking a question that rots. A key is valid if the
        # provider will talk to it; that is what this asks. It also costs no
        # tokens, which matters for a check on a 30-minute timer.
        models = getattr(client.models.list(), "data", None) or []
        if models:
            return {"status": "OK", "detail": f"Groq key valid ({len(models)} models)"}
        return {"status": "WARNING", "detail": "Groq key valid but no models listed"}
    except Exception as e:
        err = str(e)
        if "401" in err or "403" in err:
            return {"status": "CRITICAL", "detail": f"Groq key INVALID: {err[:80]}"}
        if "429" in err:
            return {"status": "OK", "detail": "Groq key valid (rate limited)"}
        return {"status": "WARNING", "detail": f"Groq check failed: {err[:80]}"}


def check_pipeline_staleness() -> Dict:
    """Check when the pipeline last ran successfully."""
    state = load_json_safe(DATA_DIR / "pipeline_state.json")

    last_run = state.get("last_run")
    age = _iso_age_hours(last_run)

    if age < 0:
        return {"status": "WARNING", "detail": "No pipeline run recorded", "last_run": None}

    if age > MAX_PIPELINE_RUN_AGE_HOURS:
        return {
            "status": "CRITICAL",
            "detail": f"Last pipeline run {age:.1f}h ago (threshold: {MAX_PIPELINE_RUN_AGE_HOURS}h)",
            "last_run": last_run,
            "age_hours": round(age, 1),
        }

    return {
        "status": "OK",
        "detail": f"Last run {age:.1f}h ago",
        "last_run": last_run,
        "age_hours": round(age, 1),
    }


def _lean_odds_not_due() -> str | None:
    """Why no odds fetch is owed right now on the lean Odds API profile, or None
    when one is owed (always None on the full profile, which fetches every day).

    Lean buys odds only on a morning run with a kickoff inside
    LEAN_DASHBOARD_LOOKAHEAD_HOURS — of a league it buys prices for
    (odds_fetcher.buys_prices_for: active AND bet) — then at T-30 and at the close. A quiet
    midweek is days without a fetch BY DESIGN, so the once-a-day threshold
    would sit in the health channel as a permanent false alarm. A fetch is owed
    from the first morning run that had the next kickoff inside the lookahead.
    A calendar that cannot name the next kickoff is "unknown", and unknown
    falls through to the threshold (fail closed).
    """
    try:
        from config.settings import DAILY_RUN_HOURS, LEAN_DASHBOARD_LOOKAHEAD_HOURS
        from scripts.data.odds_fetcher import buys_prices_for, is_lean
        from scripts.utils.match_timing import _load_sofascore_fixtures, to_utc
    except ImportError as e:
        log.warning("lean odds-due check unavailable: %s", e)
        return None
    if not is_lean():
        return None
    try:
        fixtures = _load_sofascore_fixtures(now_utc(), horizon_days=None)
    except (OSError, ValueError, TypeError, KeyError) as e:
        log.warning("lean odds-due check: fixture calendar unreadable: %s", e)
        return None
    # An active league whose betting is gated has kickoffs and no fetch owed.
    bought = {league: buys_prices_for(league) for league in {str(f.get("league") or "") for f in fixtures}}
    kickoffs = [to_utc(f.get("commence_time")) for f in fixtures if bought[str(f.get("league") or "")]]
    upcoming = [k for k in kickoffs if k is not None]
    if not upcoming:
        return None
    next_kickoff = min(upcoming)
    local_now = now_local()
    last_morning = local_now.replace(hour=DAILY_RUN_HOURS["morning"], minute=0, second=0, microsecond=0)
    if last_morning > local_now:
        last_morning -= timedelta(days=1)
    if next_kickoff - last_morning <= timedelta(hours=LEAN_DASHBOARD_LOOKAHEAD_HOURS):
        return None
    return (f"lean Odds API profile: no fetch is owed — the next kickoff ({next_kickoff:%Y-%m-%d %H:%M} UTC) was "
            f"more than {LEAN_DASHBOARD_LOOKAHEAD_HOURS}h away at the last morning run")


def check_odds_fetch_staleness() -> Dict:
    """Check when odds were last fetched, using both pipeline_state and api_usage."""
    state = load_json_safe(DATA_DIR / "pipeline_state.json")
    usage = load_json_safe(DATA_DIR / "api_usage.json")

    # Best source: pipeline_state.last_odds_fetch
    last_fetch = state.get("last_odds_fetch")
    age = _iso_age_hours(last_fetch)

    # Fallback: most recent date in api_usage daily_calls
    if age < 0 and usage.get("daily_calls"):
        try:
            latest_day = max(usage["daily_calls"].keys())
            # Approximate: end of that day
            last_fetch = f"{latest_day}T23:59:59"
            age = _iso_age_hours(last_fetch)
        except Exception:
            pass

    if age < 0:
        return {"status": "WARNING", "detail": "No odds fetch recorded", "last_fetch": None}

    # Without a key the prices are the free file's and `last_odds_fetch` is the
    # moment the SITE sampled them: held to the site's cadence, not to "once a
    # day" (a warning every Saturday-to-Monday that nothing here can clear).
    # With a key set, the free file as last source means the API is failing,
    # and the daily threshold below says so.
    from scripts.data.fd_fixture_odds import SOURCE as _FREE_FILE
    if state.get("last_odds_source") == _FREE_FILE and not _load_env_key("ODDS_API_KEY"):
        stale = age > FREE_FILE_MAX_AGE_HOURS
        return {
            "status": "WARNING" if stale else "OK",
            "detail": (f"No Odds API key: prices are {_FREE_FILE}'s free file, sampled {age:.1f}h ago "
                       + (f"(older than its Tue/Fri refresh allows: threshold {FREE_FILE_MAX_AGE_HOURS}h)"
                          if stale else "(the site refreshes it Tue/Fri; paper only)")),
            "last_fetch": last_fetch,
            "age_hours": round(age, 1),
        }

    if age > MAX_ODDS_FETCH_AGE_HOURS:
        not_due = _lean_odds_not_due()
        if not_due:
            return {
                "status": "OK",
                "detail": f"Last fetch {age:.1f}h ago; {not_due}",
                "last_fetch": last_fetch,
                "age_hours": round(age, 1),
            }
        return {
            "status": "WARNING",
            "detail": f"Last odds fetch {age:.1f}h ago (threshold: {MAX_ODDS_FETCH_AGE_HOURS}h)",
            "last_fetch": last_fetch,
            "age_hours": round(age, 1),
        }

    return {
        "status": "OK",
        "detail": f"Last fetch {age:.1f}h ago",
        "last_fetch": last_fetch,
        "age_hours": round(age, 1),
    }


def check_pending_bets() -> Dict:
    """Check for placed bets whose matches should have finished (>3h past kickoff).

    Uses bet_journal.json (source of truth for bet status) instead of
    placed_bets.json (which is a CLV tracking log that persists after settlement).
    """
    # Use journal for actual pending status
    journal = load_json_safe(DATA_DIR / "betting" / "bet_journal.json")
    journal_bets = journal.get("bets", {})
    bets = [v for v in journal_bets.values() if v.get("status") == "pending"]

    if not bets:
        return {"status": "OK", "detail": "No placed bets to check", "stale_count": 0}

    now = now_local()
    stale = []

    for bet in bets:
        match_date_str = bet.get("date", "")
        if not match_date_str:
            continue
        try:
            # Match dates are YYYY-MM-DD; assume ~21:00 kickoff (Serie A evening,
            # local time). .astimezone() on the naive result attaches the system
            # local tz without shifting the wall-clock value, so it compares
            # safely against now_local().
            match_dt = datetime.strptime(match_date_str, "%Y-%m-%d").replace(hour=21, minute=0).astimezone()
            hours_since = (now - match_dt).total_seconds() / 3600
            if hours_since > PENDING_BET_STALE_HOURS:
                stale.append({
                    "match": bet.get("match", "?"),
                    "date": match_date_str,
                    "hours_since": round(hours_since, 1),
                })
        except (ValueError, TypeError):
            continue

    if stale:
        return {
            "status": "WARNING",
            "detail": f"{len(stale)} bet(s) past settlement window",
            "stale_count": len(stale),
            "stale_bets": stale[:10],  # Cap output
        }

    return {"status": "OK", "detail": "All placed bets within settlement window", "stale_count": 0}



def check_ledger_invariants() -> Dict:
    """Ensure journal ↔ bankroll ↔ history agree. Drift = CRITICAL alert.

    Detects silently-broken state from any code path that bypassed the ledger:
    - direct writes to history.json/bankroll.json
    - a new `void` (vs 'voided') status appearing
    - superseded bets leaking into history
    - settlement-cache bug recurrence (pre-2026 dates)
    """
    try:
        from scripts.betting import ledger
    except Exception as e:
        return {"status": "WARNING", "detail": f"ledger import failed: {e}"}
    try:
        r = ledger.verify_invariants()
    except Exception as e:
        return {"status": "WARNING", "detail": f"verify_invariants crashed: {e}"}
    if r["ok"]:
        return {
            "status": "OK",
            "detail": (
                f"Journal ↔ caches agree "
                f"(balance €{r['journal']['current_balance']:.2f}, "
                f"{r['journal']['settled_count']} settled)"
            ),
            "violations": 0,
        }
    return {
        "status": "CRITICAL",
        "detail": f"Ledger drift detected: {len(r['violations'])} violation(s)",
        "violations": r["violations"][:5],  # cap for payload size
    }


# ─── Notification ───

from scripts.pipeline.notify import notify as _unified_notify


def _fanta_health(hb: Dict | None, hb_age: float, prob_age: float,
                  indisp_age: float, days_to_kick: float | None) -> Dict:
    """Pure decision core (testable). Tracker liveness always matters; feed
    staleness only when a round is actually coming — off-season the pages
    legitimately freeze, and the fantacalcio caches serve stale-forever on
    fetch failure BY DESIGN, so this check is the only alarm they get."""
    if hb is None:
        return {"status": "WARNING", "detail": "No fanta-tracker heartbeat yet"}
    if hb_age < 0 or hb_age > 30:
        return {"status": "CRITICAL",
                "detail": f"fanta-tracker silent {hb_age:.0f}h (runs 4x/day)"}
    if not hb.get("ok", False):
        return {"status": "CRITICAL",
                "detail": f"fanta-tracker last run crashed: {str(hb.get('error'))[:120]}"}
    if hb_age > 16:
        return {"status": "WARNING",
                "detail": f"fanta-tracker last ran {hb_age:.0f}h ago"}
    issues = []
    if days_to_kick is not None and days_to_kick <= 10:
        for label, age in (("probabili", prob_age), ("indisponibili", indisp_age)):
            if age < 0:
                issues.append(f"{label} never fetched")
            elif age > 30:
                issues.append(f"{label} {age:.0f}h stale")
    if issues:
        return {"status": "WARNING",
                "detail": "feeds stale pre-round: " + ", ".join(issues)}
    if hb.get("error"):
        return {"status": "WARNING",
                "detail": f"tracker ran but: {str(hb['error'])[:120]}"}
    return {"status": "OK",
            "detail": f"tracker {hb_age:.1f}h ago, feeds fresh"}


def check_fantacalcio_health() -> Dict:
    """Fantacalcio ops: tracker heartbeat + probabili/indisponibili feed ages,
    gated on whether a round is imminent (xi_advice.first_kickoff)."""
    base = DATA_DIR / "fantacalcio"
    hb = load_json_safe(base / "tracker_heartbeat.json") or None
    hb_age = _iso_age_hours((hb or {}).get("ran_at", ""))
    prob_age = _iso_age_hours(
        (load_json_safe(base / "probabili.json") or {}).get("fetched_at", ""))
    indisp_age = _iso_age_hours(
        (load_json_safe(base / "indisponibili.json") or {}).get("fetched_at", ""))
    days_to_kick = None
    try:
        import time
        fk = (load_json_safe(base / "xi_advice.json") or {}).get("first_kickoff")
        if fk:
            days_to_kick = (float(fk) - time.time()) / 86400.0
            if days_to_kick < -0.5:   # advice still on a played round
                days_to_kick = None
    except (TypeError, ValueError):
        days_to_kick = None
    return _fanta_health(hb, hb_age, prob_age, indisp_age, days_to_kick)


def check_lineup_sources_summary() -> Dict:
    """Named row for the lineup chain (probe + delivery), so the OK state is
    visible in health_status.json and not only its CRITICAL. The verdict itself
    lives in health_check.check_lineup_sources (also propagated via run_health_check)."""
    from scripts.pipeline.health_check import check_lineup_sources
    r = check_lineup_sources()
    if not r.get("matchday_near"):
        return {"status": "OK", "detail": "no Serie A kickoff inside 30h — not probed"}
    if r["status"] == "CRITICAL":
        return {"status": "CRITICAL", "detail": r.get("reason") or "lineup chain failing"}
    return {"status": "OK", "detail": f"ESPN {r.get('espn')}, no sheet due yet"
            if not r.get("missing_sheets") else "ESPN ok, sheets present"}


def check_player_stats_coverage_row() -> Dict:
    from scripts.pipeline.health_check import check_player_stats_coverage
    r = check_player_stats_coverage()
    return {"status": r["status"], "detail": r.get("detail", "")}


def check_picks_journal_activity_row() -> Dict:
    from scripts.pipeline.health_check import check_picks_journal_activity
    r = check_picks_journal_activity()
    return {"status": r["status"], "detail": r.get("detail", "")}


def check_referee_coverage_row() -> Dict:
    from scripts.pipeline.health_check import check_referee_coverage
    r = check_referee_coverage()
    return {"status": r["status"], "detail": r.get("detail", "")}


def check_match_record_completeness_row() -> Dict:
    from scripts.pipeline.health_check import check_match_record_completeness
    r = check_match_record_completeness()
    return {"status": r["status"], "detail": r.get("detail", "")}


def check_state_backup() -> Dict:
    """Off-disk state backup freshness (bet journal, fantacalcio state). The
    backup job is daily; >50h means two misses."""
    hb = load_json_safe(DATA_DIR / "monitoring" / "state_backup.json")
    if not hb:
        return {"status": "WARNING",
                "detail": "No state backup has ever run (bet journal unprotected)"}
    age = _iso_age_hours(hb.get("ran_at", ""))
    if age < 0 or age > 50:
        return {"status": "WARNING",
                "detail": f"Last state backup {age:.0f}h ago (daily job)"}
    return {"status": "OK",
            "detail": f"backup {age:.0f}h ago -> {hb.get('dest', '?')}"}


def send_macos_notification(title: str, message: str):
    """Send notification via all configured channels (macOS + Telegram)."""
    _unified_notify(message, title=title, level="critical", category="alert")


# ─── Main monitor ───

def check_api_usage() -> tuple[Dict, list]:
    """Web-search API usage against its limits, and the issues it raises.

    Only sentiment spends these limits, and sentiment is off unless
    RUN_SENTIMENT is set (the gate of the Groq key probe). While it is off the
    tracker is not opened: importing its module with no key logged a WARNING
    about a feature that cannot run, on every 30-minute cycle.
    """
    if not _sentiment_enabled():
        log.info("  API usage: not checked, sentiment disabled (RUN_SENTIMENT unset)")
        return {}, []
    issues: list = []
    try:
        from scripts.prediction.sentiment_analyzer import _usage_tracker
        usage = _usage_tracker.get_status()
    except Exception as e:
        log.debug(f"API usage check skipped: {e}")
        return {}, []
    for provider, info in usage.items():
        pct = info.get("pct_used", 0)
        remaining = info.get("remaining", 0)
        period = info.get("period", "?")
        if pct >= 95:
            issues.append(("CRITICAL",
                f"[api_usage] {provider} {period} limit EXHAUSTED: "
                f"{info['used']}/{info['limit']} ({pct}%) — sentiment will use fallback"))
        elif pct >= 80:
            issues.append(("WARNING",
                f"[api_usage] {provider} {period} usage high: "
                f"{info['used']}/{info['limit']} ({pct}%), {remaining} remaining"))
        log.info(f"  {provider}: {info['used']}/{info['limit']} {period} ({pct}% used)")
    return usage, issues


def run_monitor() -> Dict:
    """Run all monitoring checks and return unified result."""
    log.info("=" * 50)
    log.info("MONITOR RUN STARTED")
    log.info("=" * 50)

    result = {
        "timestamp": now_utc().isoformat(),
        "overall_status": "HEALTHY",
        "checks": {},
        "issues": [],
    }

    # 1. Run existing health_check
    try:
        hc = run_health_check()
        # Build a one-line summary for the dashboard from the issue list, so
        # the entry isn't shown as an empty WARNING.
        issues_list = hc.get("issues", [])
        summary_msgs = [m for lvl, m in issues_list if lvl in ("WARNING", "CRITICAL")]
        detail = (
            "; ".join(m[:80] for m in summary_msgs[:3])
            if summary_msgs else "all data-quality checks passed"
        )
        result["checks"]["health_check"] = {
            "status": hc["overall_status"],
            "detail": detail,
            "issues": issues_list,
        }
        # Propagate issues — but skip INFO-level (they're not real problems)
        for level, msg in issues_list:
            if level in ("WARNING", "CRITICAL"):
                result["issues"].append((level, f"[health_check] {msg}"))
    except Exception as e:
        log.error(f"health_check failed: {e}")
        result["checks"]["health_check"] = {"status": "ERROR", "detail": str(e)}
        result["issues"].append(("CRITICAL", f"health_check threw exception: {e}"))

    # 2. Odds API key
    log.info("Checking Odds API key...")
    odds_api = check_odds_api_key()
    result["checks"]["odds_api_key"] = odds_api
    if odds_api["status"] == "CRITICAL":
        result["issues"].append(("CRITICAL", f"[odds_api] {odds_api['detail']}"))
    elif odds_api["status"] == "WARNING":
        result["issues"].append(("WARNING", f"[odds_api] {odds_api['detail']}"))
    log.info(f"  Odds API: {odds_api['status']} — {odds_api['detail']}")

    # 3. Web Search API keys (Gemini primary, Groq fallback)
    log.info("Checking Gemini API key...")
    gemini = check_gemini_api_key()
    result["checks"]["gemini_api_key"] = gemini
    if gemini["status"] == "CRITICAL":
        result["issues"].append(("CRITICAL", f"[gemini] {gemini['detail']}"))
    elif gemini["status"] == "WARNING":
        result["issues"].append(("WARNING", f"[gemini] {gemini['detail']}"))
    log.info(f"  Gemini: {gemini['status']} — {gemini['detail']}")

    log.info("Checking Groq API key...")
    groq_check = check_groq_api_key()
    result["checks"]["groq_api_key"] = groq_check
    if groq_check["status"] == "CRITICAL":
        result["issues"].append(("CRITICAL", f"[groq] {groq_check['detail']}"))
    elif groq_check["status"] == "WARNING":
        result["issues"].append(("WARNING", f"[groq] {groq_check['detail']}"))
    log.info(f"  Groq: {groq_check['status']} — {groq_check['detail']}")

    # 3b. API usage limits (sentiment only; not looked at while it is off)
    log.info("Checking API usage limits...")
    usage, usage_issues = check_api_usage()
    if usage:
        result["checks"]["api_usage"] = usage
    result["issues"].extend(usage_issues)

    # 4. Pipeline staleness
    log.info("Checking pipeline staleness...")
    pipeline = check_pipeline_staleness()
    result["checks"]["pipeline_staleness"] = pipeline
    if pipeline["status"] in ("CRITICAL", "WARNING"):
        result["issues"].append((pipeline["status"], f"[pipeline] {pipeline['detail']}"))
    log.info(f"  Pipeline: {pipeline['status']} — {pipeline['detail']}")

    # 5. Odds fetch staleness
    log.info("Checking odds fetch staleness...")
    odds_fetch = check_odds_fetch_staleness()
    result["checks"]["odds_fetch_staleness"] = odds_fetch
    if odds_fetch["status"] in ("CRITICAL", "WARNING"):
        result["issues"].append((odds_fetch["status"], f"[odds_fetch] {odds_fetch['detail']}"))
    log.info(f"  Odds fetch: {odds_fetch['status']} — {odds_fetch['detail']}")

    # 6. Pending bets
    log.info("Checking pending bets...")
    pending = check_pending_bets()
    result["checks"]["pending_bets"] = pending
    if pending["status"] in ("CRITICAL", "WARNING"):
        result["issues"].append((pending["status"], f"[pending_bets] {pending['detail']}"))
    log.info(f"  Pending bets: {pending['status']} — {pending['detail']}")

    # 7. Ledger invariants — journal ↔ bankroll.json ↔ history.json agreement
    log.info("Checking ledger invariants...")
    inv = check_ledger_invariants()
    result["checks"]["ledger_invariants"] = inv
    if inv["status"] in ("CRITICAL", "WARNING"):
        result["issues"].append((inv["status"], f"[ledger] {inv['detail']}"))
        for v in inv.get("violations", []):
            result["issues"].append(("WARNING", f"[ledger] {v}"))
    log.info(f"  Ledger: {inv['status']} — {inv['detail']}")

    # 8. Fantacalcio ops (tracker liveness + feed staleness) + state backup
    log.info("Checking fantacalcio ops + state backup...")
    for name, chk in (("fantacalcio", check_fantacalcio_health),
                      ("state_backup", check_state_backup),
                      ("lineup_sources", check_lineup_sources_summary),
                      ("player_stats_coverage", check_player_stats_coverage_row),
                      ("picks_journal_activity", check_picks_journal_activity_row),
                      ("referee_coverage", check_referee_coverage_row),
                      ("match_record_completeness", check_match_record_completeness_row)):
        try:
            res = chk()
        except Exception as e:
            res = {"status": "WARNING", "detail": f"check failed: {e}"}
        result["checks"][name] = res
        if res["status"] in ("CRITICAL", "WARNING"):
            result["issues"].append((res["status"], f"[{name}] {res['detail']}"))
        log.info(f"  {name}: {res['status']} — {res['detail']}")

    # ─── Auto-recovery: if pipeline stale >12h, try to run it ───
    if pipeline.get("status") == "CRITICAL":
        age = pipeline.get("age_hours", 0)
        if age > 12:
            _recovery_dedup = DATA_DIR / ".pipeline_recovery_dedup.json"
            should_recover = True
            try:
                if _recovery_dedup.exists():
                    rd = load_json_safe(_recovery_dedup)
                    last_attempt = rd.get("last_attempt", "")
                    if last_attempt:
                        hours_since = _iso_age_hours(last_attempt)
                        if hours_since < 6:  # Don't retry more than once per 6 hours
                            should_recover = False
            except Exception:
                pass

            if should_recover:
                log.info("AUTO-RECOVERY: Pipeline stale >12h — triggering emergency run")
                try:
                    import subprocess
                    cmd = [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts" / "pipeline" / "run_full_pipeline.py"),
                        "--quick",
                    ]
                    proc = subprocess.Popen(
                        cmd, cwd=str(PROJECT_ROOT),
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    log.info(f"Emergency pipeline started (PID {proc.pid})")
                    result["auto_recovery"] = {"triggered": True, "pid": proc.pid}

                    # Write dedup AFTER Popen succeeds — if Popen fails, we can
                    # retry on the next monitor cycle instead of being blocked for 6h
                    _recovery_dedup.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write_json(_recovery_dedup, {"last_attempt": now_utc().isoformat()})

                    _unified_notify(
                        f"Pipeline was stale ({age:.0f}h). Auto-recovery triggered.",
                        title="Auto-Recovery: Pipeline Restart",
                        level="warning", category="alert",
                    )
                except Exception as e:
                    log.error(f"Auto-recovery failed: {e}")
                    result["auto_recovery"] = {"triggered": False, "error": str(e)}

    # ─── Determine overall status ───
    if any(level == "CRITICAL" for level, _ in result["issues"]):
        result["overall_status"] = "CRITICAL"
    elif any(level == "WARNING" for level, _ in result["issues"]):
        result["overall_status"] = "WARNING"

    # ─── Persist status ───
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(STATUS_FILE, result, indent=2, default=str)

    # NOTE (2026-04-24): The old "Serie A Pipeline CRITICAL" macOS alert path
    # was removed. It duplicated the far-better `notify_health_state_change`
    # card (fires with proper issue-key dedup + flap suppression) and was
    # causing redundant noise. State-change alerts are now handled exclusively
    # by notify_health_state_change() below.

    log.info(f"Overall: {result['overall_status']} ({len(result['issues'])} issues)")
    log.info(f"Status written to {STATUS_FILE}")
    log.info("")

    # Fire state-change alert (silent on first-run and on no-change)
    try:
        from scripts.pipeline.notify import notify_health_state_change
        notify_health_state_change(result)
    except Exception as e:
        log.debug(f"Health state-change notify skipped: {e}")

    return result


def print_monitor_result(result: Dict):
    """Print formatted monitor result to console."""
    status = result["overall_status"]
    icon = {"HEALTHY": "[OK]", "WARNING": "[!!]", "CRITICAL": "[XX]"}.get(status, "[??]")

    print()
    print("=" * 60)
    print(f"  MONITOR STATUS  {icon} {status}")
    print(f"  {result['timestamp'][:19]}")
    print("=" * 60)

    for name, check in result["checks"].items():
        if "status" not in check:
            continue  # a raw table (api_usage: one row per provider), not a check: its issues are listed below
        check_status = check.get("status", "?")
        detail = check.get("detail", "")
        check_icon = {"OK": "[OK]", "HEALTHY": "[OK]", "WARNING": "[!!]", "CRITICAL": "[XX]"}.get(
            check_status, "[??]"
        )
        label = name.replace("_", " ").title()
        print(f"  {check_icon} {label:<28} {detail}")

    issues = result.get("issues", [])
    if issues:
        print(f"\n  ISSUES ({len(issues)}):")
        for level, msg in issues:
            issue_icon = "[!!]" if level == "WARNING" else "[XX]"
            print(f"    {issue_icon} {msg}")
    else:
        print(f"\n  No issues detected")

    print()
    print("=" * 60)


# ─── CLI ───

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Automated health monitor")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument("--quiet", action="store_true", help="Only output on failure")
    args = parser.parse_args()

    result = run_monitor()

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    elif args.quiet:
        if result["overall_status"] != "HEALTHY":
            print_monitor_result(result)
    else:
        print_monitor_result(result)

    # Exit codes
    if result["overall_status"] == "CRITICAL":
        sys.exit(2)
    elif result["overall_status"] == "WARNING":
        sys.exit(1)
    sys.exit(0)
