#!/usr/bin/env python3
"""ADVANCED MULTI-MARKET ODDS FETCHER - Phase 1 Implementation

Fetches REAL betting odds from actual bookmakers using The Odds API.
Supports multiple markets: 1X2, Over/Under, Point Spreads (Handicaps)

Features:
- Multi-market fetching (h2h, totals, spreads)
- Smart caching to reduce API calls
- Rate limiting and budget stops derived from the configured plan
- Data validation and cleaning
- Usage monitoring and tracking
- Error handling with retry logic

API: The Odds API (https://the-odds-api.com/)
- Plan size: config/settings.py ODDS_API_MONTHLY_CREDITS (env override; the free
  plan by default). Stops, daily guide, pacing and the stage profile derive from it.
- Covers Serie A and all major leagues
"""

import gzip
import hashlib
import json
import logging
import math
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple
from zoneinfo import ZoneInfo

from scripts.utils.match_timing import now_local, now_utc, to_utc

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import settings as _plan
from config.settings import DATA_DIR, atomic_write_json

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent.parent / ".env")
except ImportError:
    pass  # dotenv not required if env vars set externally

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

API_BASE_URL = "https://api.the-odds-api.com/v4"
SERIE_A_KEY = "soccer_italy_serie_a"
REGIONS = _plan.ODDS_API_REGIONS  # EU only — Nicola bets on CISL (Italian books), which mirror EU pricing.
# The Odds API charges credits = (# regions) × (# markets). Keeping regions=1
# collapses the per-call cost to (# markets). Do NOT expand without a quota plan.

# League key mapping for The Odds API
ODDS_API_LEAGUE_KEYS: Dict[str, str] = {
    "serie_a": "soccer_italy_serie_a",
    "premier_league": "soccer_epl",
    "la_liga": "soccer_spain_la_liga",
    "bundesliga": "soccer_germany_bundesliga",
    "ligue_1": "soccer_france_ligue_one",
}


def _resolve_sport_key(league: str = "serie_a") -> str:
    """Resolve a league identifier to an Odds API sport key."""
    key = ODDS_API_LEAGUE_KEYS.get(league)
    if not key:
        raise ValueError(
            f"Unknown league '{league}'. Valid: {', '.join(ODDS_API_LEAGUE_KEYS)}"
        )
    return key
ODDS_FORMAT = "decimal"

# Markets to fetch (core = always available, extra = available closer to kickoff)
MARKETS = {
    "h2h": "1X2 Match Winner",
    "totals": "Over/Under Goals",
    "spreads": "Point Spread/Handicap",
}

EXTRA_MARKETS = {
    # btts and draw_no_bet require per-event endpoint (not bulk /odds/)
    # Fetching them here returns 422 "Invalid market". Skip to avoid
    # wasted API calls. BTTS model calculates its own probabilities.
}

# Per-event markets (only available via /events/{id}/odds endpoint)
PER_EVENT_MARKETS = {
    "btts": "Both Teams To Score",
    "double_chance": "Double Chance",
    "team_totals": "Team Totals",
    "alternate_totals": "Alternate Totals",
    "draw_no_bet": "Draw No Bet",
    "alternate_spreads": "Alternate Spreads",
}

# Cache settings
CACHE_DIR = DATA_DIR / "cache"
CACHE_DURATION_MINUTES = 60  # Per-event extras (btts, alt_totals, etc.) don't move
# enough pre-kickoff to justify a 10-min refresh; this is layer 1 of the wake-storm
# fix in CLAUDE.md ("Daily Odds API spend spikes after Mac wake/launchctl reload"),
# where a duplicate pipeline run re-fetched identical extras 30-40 min apart.
# Layer 2 (use_cache=True on the non-critical run_full_pipeline callers) shipped;
# this line was stashed and lost, so the catalogue claimed a fix that was not live.
# SAFE for closing lines: fetch_tagged_snapshot() passes use_cache=False, and the
# cache is gated on use_cache — NOT on critical — so T-5min snapshots never read it.

# Rate limiting — the plan is ONE setting (config/settings.py ODDS_API_MONTHLY_CREDITS);
# every number below derives from it. Monthly quota is the binding constraint, not daily.
MONTHLY_LIMIT = _plan.ODDS_API_MONTHLY_CREDITS
DAILY_LIMIT = _plan.ODDS_API_DAILY_GUIDE  # belt-and-braces guide; never blocks the money path
CALLS_PER_MINUTE = 10   # Conservative rate limit

# Circuit-breaker floors, checked against the API's own x-requests-remaining header.
# A call must LEAVE its tier's floor intact (remaining - cost >= floor):
#   routine (dashboard, sweeps, props)  -> SOFT_STOP_REMAINING
#   commit  (the T-30 price capture)    -> HARD_STOP_REMAINING
#   critical (the closing capture)      -> 0: the last thing the allowance starves
SOFT_STOP_REMAINING = _plan.ODDS_API_SOFT_STOP
HARD_STOP_REMAINING = _plan.ODDS_API_HARD_STOP

# Stage profile, "lean" or "full": derived from the plan size unless ODDS_API_PROFILE
# names one. Lean spends only on the money path (one dashboard call a day, the T-30
# capture and the closing capture per kickoff slot); everything else is off.
ODDS_PROFILE = _plan.ODDS_API_PROFILE
LEAN_BULK_MARKETS = _plan.LEAN_BULK_MARKETS
LEAN_EVENT_MARKET = _plan.LEAN_EVENT_MARKET
LEAN_STATE_FILE = DATA_DIR / "cache" / "odds_lean_state.json"

# Usage tracking file
USAGE_FILE = DATA_DIR / "api_usage.json"

# Team name normalization — uses the central system (400+ mappings, all leagues)
# =============================================================================
# API KEY MANAGEMENT
# =============================================================================
from config.api_keys import get_odds_api_key
from config.team_names import normalize_team as _central_normalize_team
from features.venue import ground_label

API_KEY = get_odds_api_key()


_KEY_WARNED = False


def check_api_key() -> bool:
    """Check if API key is configured. A missing key is said once per process,
    at INFO: running without one is a supported state (the free fixtures file
    prices the slate on paper), and the standing WARNING about it is the
    health monitor's (monitor.check_odds_api_key, shown on /system and pushed
    once). Most jobs are a new process every few minutes: at WARNING this
    line was in the logs 44 times an evening, saying nothing new."""
    global _KEY_WARNED
    if not API_KEY:
        if not _KEY_WARNED:
            log.info("ODDS_API_KEY not set: no Odds API calls this run (free key at https://the-odds-api.com/)")
            _KEY_WARNED = True
        return False
    return True


# =============================================================================
# USAGE TRACKING & RATE LIMITING
# =============================================================================

def _load_usage() -> Dict:
    """Load API usage tracking data."""
    if USAGE_FILE.exists():
        try:
            with open(USAGE_FILE) as f:
                return json.load(f)
        except Exception as e:
            log.warning(f"Failed to load API usage tracking data: {e}")

    return {
        "total_calls": 0,            # Kept for back-compat; now counts real credits, not requests
        "request_count": 0,          # NEW: distinct HTTP requests (separate from credit cost)
        "daily_calls": {},           # Daily REAL credits (delta-derived)
        "monthly_calls": {},         # Monthly REAL credits (delta-derived)
        "undercount_events": 0,      # Times header-delta disagreed with caller's estimate
        "last_call": None,
        "remaining_credits": None,
        "history": []
    }


def _save_usage(usage: Dict):
    """Save API usage tracking data."""
    USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(USAGE_FILE, usage, indent=2, default=str)


def track_api_call(
    credits_remaining: int | None = None,
    estimated_cost: int = 1,
    endpoint: str = "",
    billed: int | None = None,
    api_used: int | None = None,
) -> int:
    """Track an API call using the API's own header as source of truth.

    `billed` is the `x-requests-last` header ("the usage cost of the last API
    call"). When the response carries it, it IS the cost: the remaining-credits
    delta below also counts whatever another process spent in between.

    The Odds API bills `(# regions) × (# markets)` per request, so a naive
    `credits_used=1` undercounts by up to ~24×. This function computes the
    TRUE cost from the delta between the previous and current `x-requests-remaining`
    header values. The caller's `estimated_cost` is only used as a sanity check
    and as a fallback for the very first call (when no previous value exists).

    Args:
        credits_remaining: Value of `x-requests-remaining` header from the response.
            Required — if None, we can't derive true cost.
        estimated_cost: Caller's guess (regions × markets) for sanity-check logging.
        endpoint: Short label for the history entry ("h2h", "per_event_btts", etc.).

    Returns:
        The real credits consumed by this call (delta from header).
    """
    usage = _load_usage()

    today = now_local().strftime("%Y-%m-%d")
    month = now_local().strftime("%Y-%m")

    prev_remaining = usage.get("remaining_credits")

    if billed is not None:
        real_cost = billed
        if billed > estimated_cost:
            usage["undercount_events"] = usage.get("undercount_events", 0) + 1
            log.warning(
                "track_api_call: billed %d but caller estimated %d on %s (undercount events: %d)",
                billed, estimated_cost, endpoint, usage["undercount_events"],
            )
    elif credits_remaining is None:
        # Header wasn't present or wasn't parsed — fall back to estimate.
        real_cost = estimated_cost
        log.warning(
            "track_api_call: no x-requests-remaining header; falling back to estimate=%d",
            estimated_cost,
        )
    elif prev_remaining is None:
        # First call in this usage file — can't compute a delta yet. Use estimate.
        real_cost = estimated_cost
    else:
        delta = prev_remaining - credits_remaining
        if delta < 0:
            # Quota reset (new month) — don't record a negative delta.
            real_cost = estimated_cost
            log.info(
                "track_api_call: remaining went UP (%d → %d) — likely monthly reset",
                prev_remaining, credits_remaining,
            )
        else:
            real_cost = delta
            if delta > estimated_cost:
                # True undercount: the API billed MORE than the caller estimated.
                # (delta < estimate is a harmless overestimate — do not count it.)
                usage["undercount_events"] = usage.get("undercount_events", 0) + 1
                log.warning(
                    "track_api_call: header delta=%d but caller estimated=%d on %s "
                    "(undercount events: %d)",
                    delta, estimated_cost, endpoint,
                    usage["undercount_events"],
                )

    usage["total_calls"] += real_cost
    usage["request_count"] = usage.get("request_count", 0) + 1
    usage["daily_calls"][today] = usage["daily_calls"].get(today, 0) + real_cost
    usage["monthly_calls"][month] = usage["monthly_calls"].get(month, 0) + real_cost
    usage["last_call"] = now_utc().isoformat()

    if credits_remaining is not None:
        usage["remaining_credits"] = credits_remaining
        usage["remaining_at"] = usage["last_call"]
    if api_used is not None:
        # `x-requests-used`: the API's own count since the allowance last reset.
        usage["api_used"] = api_used
        usage["api_used_at"] = usage["last_call"]

    usage["history"].append({
        "timestamp": now_utc().isoformat(),
        "endpoint": endpoint,
        "credits_used": real_cost,
        "estimated": estimated_cost,
        "remaining": credits_remaining,
    })
    usage["history"] = usage["history"][-200:]  # Keep a bit more for debugging

    _save_usage(usage)
    return real_cost


def _known_remaining(usage: Dict) -> int | None:
    """The last `x-requests-remaining` the API reported, or None when it is not
    known for THIS month. The allowance resets on the first of the month (UTC),
    so a figure read last month says nothing about this one: a month that ended
    at the hard stop would otherwise keep every stop tripped until some call
    happened to get through. The first response of the new month re-learns it.
    """
    remaining = usage.get("remaining_credits")
    if remaining is None:
        return None
    # `remaining_at` is when the figure was read. Files written before it existed
    # only have `last_call`, which a response without the header moves too.
    last = to_utc(usage.get("remaining_at") or usage.get("last_call"))
    now = now_utc()
    if last is not None and (last.year, last.month) != (now.year, now.month):
        return None
    return remaining


def _month_used(usage: Dict) -> int:
    """Credits used this month. The API's own `x-requests-used` when it was read
    this (UTC) month: it resets with the allowance, counts every client of the
    key, and follows a change of plan the day it happens. Until this month's
    first response, what this tracker added up itself. The tracker's sum alone
    is wrong in the month a plan is switched: it still holds the old plan's
    spend, so the page showed "3,000 of 500" and pacing held the morning call
    back for the rest of the month."""
    api_used = usage.get("api_used")
    read_at = to_utc(usage.get("api_used_at"))
    now = now_utc()
    if api_used is not None and read_at is not None and (read_at.year, read_at.month) == (now.year, now.month):
        return int(api_used)
    return int(usage.get("monthly_calls", {}).get(now_local().strftime("%Y-%m"), 0))


def check_quota_budget(critical: bool = False, commit: bool = False, cost: int = 0) -> Tuple[bool, str]:
    """Circuit breaker against The Odds API monthly quota.

    Uses the authoritative `remaining_credits` value from the last API response.
    A call is allowed when it leaves its tier's floor intact
    (`remaining - cost >= floor`):
      - routine  (default): floor SOFT_STOP_REMAINING — dashboard calls, sweeps, props
      - commit=True:        floor HARD_STOP_REMAINING — the T-30 price capture. The hard
                            floor is one closing capture, so a commit can never spend
                            the close of the slot it just priced.
      - critical=True:      floor 0 — the closing capture. It runs while the allowance
                            can pay for it, so it is the last thing ever starved.
      - remaining is None (never called yet this month): allow, we'll learn on first response

    Until 2026-12 the hard stop blocked critical calls too, and the floors were
    absolute numbers of the paid plan.

    Args:
        critical: True for the closing-line capture on a slot about to kick off.
        commit: True for the T-30 capture the bet commit is priced on.
        cost: credits this call is expected to bill (markets x regions).

    Returns:
        (allowed, human-readable reason).
    """
    remaining = _known_remaining(_load_usage())

    if remaining is None:
        return True, "OK (no prior remaining value; first call of the cycle)"

    if critical:
        if remaining >= cost:
            return True, f"OK ({remaining} credits remaining, closing capture)"
        return False, (
            f"OUT OF CREDITS: {remaining} remaining, this closing call costs {cost}. "
            f"Nothing can be fetched until the monthly reset."
        )

    floor = HARD_STOP_REMAINING if commit else SOFT_STOP_REMAINING
    if remaining - cost >= floor:
        return True, f"OK ({remaining} credits remaining)"

    if commit or remaining < HARD_STOP_REMAINING:
        return False, (
            f"HARD STOP: {remaining} credits remaining; a call costing {cost} must leave "
            f"{HARD_STOP_REMAINING} for the closing capture. Only closing captures run "
            f"until the monthly reset."
        )
    return False, (
        f"SOFT STOP: {remaining} credits remaining; a routine call costing {cost} must leave "
        f"{SOFT_STOP_REMAINING}. Only the T-30 and closing captures run until the monthly reset."
    )


# Priority hierarchy for pacing-based throttling.
# Lower number = higher importance (kept longer when budget tightens).
# Stages drop only when actual pacing exceeds the per-priority drop threshold.
PRIORITY_CRITICAL    = 1   # T-5m closing line — never drops (critical=True)
PRIORITY_EXTRAS      = 2   # T-6h / T-3h with extra markets — drops at 95% pacing
PRIORITY_T24H        = 4   # T-24h h2h snapshot — drops at 80% pacing
PRIORITY_T72H        = 5   # T-72h opening line — drops at 70% pacing
PRIORITY_BACKFILL    = 6   # Historical backfill — drops at 60% pacing
PRIORITY_DASHBOARD   = 7   # Lean profile's once-a-day bulk call — tolerance: one round's spend

# Drop threshold per priority. Stage is allowed iff (used/budget) <= (time_elapsed/days_in_month) + tolerance,
# where tolerance is per-priority. Higher tolerance = stage allowed to run further over expected pacing.
# Critical (1) has no threshold — bypasses controller entirely.
PRIORITY_TOLERANCE = {
    PRIORITY_EXTRAS:    0.02,   # allow 2% over time-expected pacing — small slack to absorb burst
    PRIORITY_T24H:     -0.05,   # cut if pacing > time - 5%
    PRIORITY_T72H:     -0.10,
    PRIORITY_BACKFILL: -0.20,
}


def check_budget_pacing(priority: int = PRIORITY_EXTRAS, critical: bool = False) -> Tuple[bool, str]:
    """Adaptive controller: lands monthly spend at MONTHLY_LIMIT regardless of league count.

    Logic:
      pacing_ratio = (credits_used_this_month) / MONTHLY_LIMIT
      time_ratio   = (day_of_month) / days_in_month
      slack        = time_ratio - pacing_ratio
      slack > 0  → under-spending vs schedule (allow everything)
      slack < 0  → over-spending — drop priorities from the bottom up

    Each non-critical priority gets its own tolerance. Higher-priority stages
    survive longer over-pacing. Critical stages always pass.

    Self-balancing: as ACTIVE_LEAGUES grows from 2→3→5, the per-stage cost rises,
    pacing tightens earlier in the month, low-priority stages drop sooner — total
    spend converges to MONTHLY_LIMIT.
    """
    if critical:
        return True, "OK (critical=True bypasses pacing controller)"

    # Hard quota first — if circuit breaker says no, no pacing math saves us.
    ok, msg = check_quota_budget(critical=False)
    if not ok:
        return False, msg

    usage = _load_usage()
    now = now_local()
    month_used = _month_used(usage)

    # Compute pacing
    import calendar as _cal
    days_in_month = _cal.monthrange(now.year, now.month)[1]
    time_ratio = now.day / days_in_month
    pacing_ratio = month_used / MONTHLY_LIMIT if MONTHLY_LIMIT > 0 else 0.0
    slack = time_ratio - pacing_ratio

    # Tolerance for this priority. The lean dashboard call may run while the month
    # is at most one round's spend ahead of the calendar: lean spend arrives in
    # matchweek lumps, so "ahead by a round" is the normal state the day after one.
    if priority == PRIORITY_DASHBOARD:
        tol = _plan.LEAN_ROUND_CREDITS_MAX / MONTHLY_LIMIT if MONTHLY_LIMIT > 0 else 0.0
    else:
        tol = PRIORITY_TOLERANCE.get(priority, 0.0)

    if slack >= -tol:
        return True, (
            f"OK pacing={pacing_ratio:.1%} time={time_ratio:.1%} slack={slack:+.1%} "
            f"priority={priority} tol={tol:+.1%}"
        )

    return False, (
        f"PACING DROP: priority={priority}, pacing={pacing_ratio:.1%} ahead of "
        f"time={time_ratio:.1%} (slack={slack:+.1%}, tol={tol:+.1%}). "
        f"Spent {month_used:,} of {MONTHLY_LIMIT:,} this month."
    )


def check_rate_limit(critical: bool = False, commit: bool = False, cost: int = 0) -> Tuple[bool, str]:
    """Check per-minute rate limit + daily cap + quota circuit breaker.

    Daily cap is a belt-and-braces guard; the real enforcement is the monthly
    quota checked via `check_quota_budget`. It never blocks the money path
    (commit / critical): those are bounded by the floors alone.
    """
    # 1) Hard quota circuit breaker first — if we're out, no math can save us.
    ok, msg = check_quota_budget(critical=critical, commit=commit, cost=cost)
    if not ok:
        return False, msg

    usage = _load_usage()
    today = now_local().strftime("%Y-%m-%d")
    daily_used = usage["daily_calls"].get(today, 0)

    # 2) Daily guard (only matters if circuit breaker didn't already trip)
    if daily_used >= DAILY_LIMIT and not (critical or commit):
        return False, f"Daily limit reached ({daily_used}/{DAILY_LIMIT})"

    # 3) Per-minute courtesy throttle
    if usage["last_call"]:
        last_call = to_utc(usage["last_call"])
        seconds_since = (now_utc() - last_call).total_seconds() if last_call else 0
        if seconds_since < (60 / CALLS_PER_MINUTE):
            wait_time = (60 / CALLS_PER_MINUTE) - seconds_since
            time.sleep(wait_time)

    return True, f"OK ({daily_used}/{DAILY_LIMIT} today)"


def get_usage_summary() -> Dict:
    """Get API usage summary."""
    usage = _load_usage()
    today = now_local().strftime("%Y-%m-%d")

    monthly_used = _month_used(usage)
    api_remaining = _known_remaining(usage)  # None until this month's first response

    # Monthly reset = first day of next month, 00:00 UTC (Odds API convention)
    now = now_utc()
    if now.month == 12:
        reset = datetime(now.year + 1, 1, 1, tzinfo=UTC)
    else:
        reset = datetime(now.year, now.month + 1, 1, tzinfo=UTC)
    days_to_reset = max(0, (reset - now).days)

    if api_remaining is None:
        status = "unknown"
    elif api_remaining < HARD_STOP_REMAINING:
        status = "hard_stop"
    elif api_remaining < SOFT_STOP_REMAINING:
        status = "soft_stop"
    else:
        status = "ok"

    return {
        "daily_used": usage["daily_calls"].get(today, 0),
        "daily_limit": DAILY_LIMIT,
        "daily_remaining": DAILY_LIMIT - usage["daily_calls"].get(today, 0),
        "monthly_used": monthly_used,
        "monthly_limit": MONTHLY_LIMIT,  # the configured plan (settings.ODDS_API_MONTHLY_CREDITS)
        "monthly_remaining_tracked": MONTHLY_LIMIT - monthly_used,
        "profile": ODDS_PROFILE,
        "soft_stop": SOFT_STOP_REMAINING,
        "hard_stop": HARD_STOP_REMAINING,
        "status": status,
        "api_remaining": api_remaining,  # Authoritative if present
        # Running sum of every credit this tracker recorded, never reset: the one
        # figure a before/after delta may be taken from (monthly_used changes
        # source — own sum to the API's count — on a month's first response).
        "credits_tracked": usage.get("total_calls", 0),
        "request_count": usage.get("request_count", 0),
        "undercount_events": usage.get("undercount_events", 0),  # lifetime, debugging only
        # Recent TRUE undercounts (billed more than estimated) from the rolling
        # 200-entry history — this is what the dashboard badge should show, not
        # the lifetime counter, which never resets and goes stale.
        "undercount_recent": sum(
            1 for h in usage.get("history", [])
            if (h.get("credits_used") or 0) > (h.get("estimated") or 0)
        ),
        "last_call": usage.get("last_call"),
        "reset_at": reset.isoformat(),
        "days_to_reset": days_to_reset,
    }


# =============================================================================
# STAGE PROFILE (lean / full) AND HONEST COSTS
# =============================================================================

def is_lean() -> bool:
    """True on the lean stage profile. The ONE place every module asks, so a
    paid plan (or a test) flips a single name: odds_fetcher.ODDS_PROFILE."""
    return ODDS_PROFILE == "lean"


def lean_blocks(what: str) -> bool:
    """True, with one INFO line, when the lean profile has `what` switched off.
    A switched-off path returns before ANY request, the free listings included."""
    if not is_lean():
        return False
    log.info("%s: off on the lean Odds API profile (plan: %d credits/month) — no request made",
             what, MONTHLY_LIMIT)
    return True


def buys_prices_for(league: str) -> bool:
    """True when a credit may be spent on `league`: it is in
    config.leagues.ACTIVE_LEAGUES and — on the lean profile — real money is bet
    on it (betting_unified._league_betting_enabled, the engine's own gate, read
    and not re-implemented). The lean allowance is the money path's: a gated
    league's prices decide and measure no bet, and its closing captures would run
    on the critical tier, below the floor a Serie A commit has to leave."""
    from config.leagues import ACTIVE_LEAGUES
    if league not in ACTIVE_LEAGUES:
        return False
    if not is_lean():
        return True
    try:
        from scripts.betting.betting_unified import _league_betting_enabled
        return bool(_league_betting_enabled(league))
    except Exception as e:  # noqa: BLE001 - asked inside the scheduler tick, see below
        # The engine's gate could not be read (betting_unified failed to import,
        # or the gate raised). The tick that asks also owns lineups, the T-30
        # launch and settlement, so the answer is the engine's documented
        # default — Serie A on, every other league gated — and never a raise.
        log.warning("buys_prices_for(%s): the betting gate could not be read (%s: %s) — assuming its "
                    "default, only serie_a is bet", league, type(e).__name__, e)
        return league == "serie_a"


def _league_is_active(league: str, what: str) -> bool:
    """buys_prices_for, with one INFO line when the answer is no: no request is
    made for a league the system is not running or not betting."""
    if buys_prices_for(league):
        return True
    log.info("%s: no request made for %s — not in ACTIVE_LEAGUES, or betting is gated for it and the "
             "lean Odds API profile spends only where money is bet", what, league)
    return False


def _bulk_cost(markets_csv: str) -> int:
    """What the bulk /odds endpoint bills: markets SPECIFIED x regions."""
    return len([m for m in markets_csv.split(",") if m]) * len(REGIONS.split(","))


def _int_header(response, name: str) -> int | None:
    raw = response.headers.get(name)
    if not isinstance(raw, (str, int)):
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _track_response(response, estimated_cost: int, endpoint: str) -> Tuple[int, int | None]:
    """Record one API response from its own headers: `x-requests-last` is the
    cost the API billed for it, `x-requests-remaining` the allowance left.
    Returns (credits billed, remaining)."""
    remaining = _int_header(response, "x-requests-remaining")
    real_cost = track_api_call(
        credits_remaining=remaining,
        estimated_cost=estimated_cost,
        endpoint=endpoint,
        billed=_int_header(response, "x-requests-last"),
        api_used=_int_header(response, "x-requests-used"),
    )
    return real_cost, remaining


# /scores bills 2 with daysFrom, else 1 (the live loop asks with daysFrom=1).
LIVE_SCORES_COST = 2


def action_cost_estimates() -> Dict[str, int]:
    """Credits each on-demand action can bill on the configured profile, built
    from the market lists the fetchers actually request (markets x regions). The
    web app prints these next to its buttons; a number typed into a template is
    how "Odds Snapshot ~12 credits" stayed on a button that makes no request."""
    if not API_KEY:
        # no key, no request: /system printed "Full Pipeline: up to 2 credits"
        # beside "500 credits left" on a machine that had neither
        return dict.fromkeys(("snapshot", "settle", "live_poll", "extra_markets", "smart_refresh", "pipeline"), 0)
    n_regions = len(REGIONS.split(","))
    bulk = len(MARKETS) * n_regions
    sweep = len(PER_EVENT_MARKETS) * n_regions * _plan.SERIE_A_MATCHES_PER_ROUND
    if is_lean():
        return {
            "snapshot": 0,        # local re-read of the saved odds
            "settle": 0,          # results come from ESPN
            "live_poll": 0,       # ESPN scores, no in-play prices on lean
            "extra_markets": 0,   # refused
            "smart_refresh": 0,   # serves the odds on disk
            "pipeline": _bulk_cost(",".join(LEAN_BULK_MARKETS)),  # at most one call a day
        }
    return {
        "snapshot": 0,
        "settle": 0,
        "live_poll": LIVE_SCORES_COST + bulk,   # per league with a match in play
        "extra_markets": sweep,
        "smart_refresh": bulk + sweep,          # only when the odds are stale
        "pipeline": bulk + sweep,               # cache permitting
    }


# =============================================================================
# CACHING SYSTEM
# =============================================================================

def _get_cache_key(market: str, sport_key: str = SERIE_A_KEY) -> str:
    """Generate cache key for a market."""
    return hashlib.md5(f"{sport_key}_{market}_{REGIONS}".encode()).hexdigest()[:12]


def _get_cache_path(market: str, sport_key: str = SERIE_A_KEY) -> Path:
    """Get cache file path for a market."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"odds_{market.replace(',', '+')}_{_get_cache_key(market, sport_key)}.json"


def _is_cache_valid(cache_path: Path) -> bool:
    """Check if cache is still valid."""
    if not cache_path.exists():
        return False

    try:
        with open(cache_path) as f:
            cache = json.load(f)

        cached_time = to_utc(cache.get("cached_at")) or datetime(2000, 1, 1, tzinfo=UTC)
        age_minutes = (now_utc() - cached_time).total_seconds() / 60

        return age_minutes < CACHE_DURATION_MINUTES
    except Exception:
        return False


def _load_from_cache(market: str, sport_key: str = SERIE_A_KEY) -> List[Dict] | None:
    """Load data from cache if valid."""
    cache_path = _get_cache_path(market, sport_key)

    if not _is_cache_valid(cache_path):
        return None

    try:
        with open(cache_path) as f:
            cache = json.load(f)
        log.info(f"Using cached data for {market} (age: {cache.get('age_minutes', '?')} min)")
        return cache.get("data", [])
    except Exception:
        return None


def _save_to_cache(market: str, data: List[Dict], sport_key: str = SERIE_A_KEY):
    """Save data to cache."""
    cache_path = _get_cache_path(market, sport_key)

    cache = {
        "cached_at": now_utc().isoformat(),
        "market": market,
        "data": data
    }

    atomic_write_json(cache_path, cache, indent=None)


def _prices_read_at(markets, league: str = "serie_a") -> datetime | None:
    """When the prices behind `markets` were read from the API: the oldest
    `cached_at` among their market caches. fetch_market_odds and the extras
    sweep stamp the cache on every paid response and serve it for
    CACHE_DURATION_MINUTES, so this is the read time whether the call just paid
    or was answered from the cache. None when a cache cannot say.

    The saved files carry it as `fetched_at`. Stamped with the time of the SAVE,
    a run served from the cache re-dated prices up to an hour old as new: the
    odds clock on the dashboard restarted, and the CLV capture stored a bet's
    own entry price as a later close, sharp-book tag and all.
    """
    sport_key = _resolve_sport_key(league)
    stamps = []
    for market in markets:
        try:
            cached_at = to_utc(json.loads(_get_cache_path(market, sport_key).read_text()).get("cached_at"))
        except (OSError, ValueError, AttributeError):
            return None
        if cached_at is None:
            return None
        stamps.append(cached_at)
    return min(stamps) if stamps else None


def clear_cache():
    """Clear all cached data."""
    if CACHE_DIR.exists():
        for cache_file in CACHE_DIR.glob("odds_*.json"):
            cache_file.unlink()
        log.info("Cache cleared")


# =============================================================================
# DATA VALIDATION
# =============================================================================

def validate_odds(odds: float) -> bool:
    """Validate that odds are reasonable."""
    return 1.01 <= odds <= 100.0


def validate_match_data(match: Dict) -> Tuple[bool, List[str]]:
    """Validate match data completeness and correctness."""
    errors = []

    if not match.get("home_team"):
        errors.append("Missing home team")
    if not match.get("away_team"):
        errors.append("Missing away team")
    if not match.get("commence_time"):
        errors.append("Missing commence time")

    # Validate h2h odds if present
    if match.get("h2h"):
        h2h = match["h2h"]
        for key in ["home", "draw", "away"]:
            if key in h2h and not validate_odds(h2h[key]):
                errors.append(f"Invalid {key} odds: {h2h.get(key)}")

    # Validate totals if present
    if match.get("totals"):
        for total in match["totals"]:
            if not validate_odds(total.get("over", 0)):
                errors.append(f"Invalid over odds: {total.get('over')}")
            if not validate_odds(total.get("under", 0)):
                errors.append(f"Invalid under odds: {total.get('under')}")

    return len(errors) == 0, errors


def detect_market_anomaly(match: Dict) -> Dict:
    """Detect anomalous market structures that suggest non-standard matches.

    Flags matches where the odds pattern is unusual for a standard Serie A
    league match (e.g., Coppa Italia second legs, or corrupted data).

    A lopsided match is not one. Two rules said so until 2026-12-05 ("longest
    price over shortest above 10" at severity 2, "one outcome above 80%"):
    measured on 8,102 Serie A matches with a Bet365 price the first is 335 of
    them (4.1%, every big favourite at home to a promoted side) and the second
    138, against 7 with the draw above 55% and none with the overround out of
    range. Every prediction run of such a week logged "ANOMALY: Milan vs
    Parma".

    Returns dict with 'is_anomalous', 'reasons', 'severity'.
    """
    reasons = []
    severity = 0  # 0=normal, 1=warning, 2=reject

    h2h = match.get("h2h", {})
    home_odds = h2h.get("home", 0)
    draw_odds = h2h.get("draw", 0)
    away_odds = h2h.get("away", 0)

    if not (home_odds and draw_odds and away_odds):
        return {"is_anomalous": False, "reasons": [], "severity": 0}

    # Convert to implied probabilities (with vig)
    total = (1/home_odds + 1/draw_odds + 1/away_odds) if all([home_odds, draw_odds, away_odds]) else 0
    if total <= 0:
        return {"is_anomalous": True, "reasons": ["Cannot compute overround"], "severity": 2}

    home_imp = (1/home_odds) / total
    draw_imp = (1/draw_odds) / total
    away_imp = (1/away_odds) / total
    overround = (total - 1) * 100

    # 1. Draw is heavy favorite (>55%) — very unusual for a league match
    if draw_imp > 0.55:
        reasons.append(f"Draw is heavy favorite ({draw_imp:.0%}) — possible cup 2nd leg or special market")
        severity = max(severity, 2)

    # 2. Extreme overround (>20% or <1%) suggests non-standard market
    if overround > 20:
        reasons.append(f"Overround {overround:.1f}% is abnormally high")
        severity = max(severity, 1)
    elif overround < 1:
        reasons.append(f"Overround {overround:.1f}% is abnormally low")
        severity = max(severity, 1)

    return {
        "is_anomalous": len(reasons) > 0,
        "reasons": reasons,
        "severity": severity,
        "implied_probs": {"home": round(home_imp, 3), "draw": round(draw_imp, 3), "away": round(away_imp, 3)},
        "overround": round(overround, 1),
    }


# =============================================================================
# API FETCHING
# =============================================================================

def normalize_team(name: str) -> str:
    """Normalize team name using the central mapping system."""
    return _central_normalize_team(name)


def fetch_market_odds(market: str, use_cache: bool = True, league: str = "serie_a",
                      critical: bool = False, commit: bool = False) -> List[Dict]:
    """Fetch bulk odds in ONE request, billed (markets specified) x (regions).

    Args:
        market: 'h2h', 'totals' or 'spreads' — or a comma-separated list
                ("h2h,totals") to take several markets in a single request.
        use_cache: Whether to use cached data if available
        league: League identifier (default: "serie_a").
                Valid values: serie_a, premier_league, la_liga, bundesliga, ligue_1
        critical / commit: the caller's budget tier (see check_quota_budget).
                Until 2026-12 this function always asked as a routine call, so a
                critical closing snapshot was refused here at the soft stop.

    Returns:
        List of match data with odds
    """
    sport_key = _resolve_sport_key(league)

    if not _league_is_active(league, f"bulk odds [{market}]"):
        return []

    if not check_api_key():
        return []

    if not HAS_REQUESTS:
        log.error("requests library required: pip install requests")
        return []

    # Check cache first
    if use_cache:
        cached = _load_from_cache(market, sport_key)
        if cached:
            return cached

    # Check rate limit
    est_cost = _bulk_cost(market)
    ok, msg = check_rate_limit(critical=critical, commit=commit, cost=est_cost)
    if not ok:
        log.error(f"Rate limit: {msg}")
        return []

    url = f"{API_BASE_URL}/sports/{sport_key}/odds/"
    params = {
        "apiKey": API_KEY,
        "regions": REGIONS,
        "markets": market,
        "oddsFormat": ODDS_FORMAT,
    }

    try:
        log.info(f"Fetching {MARKETS.get(market, market)} odds...")
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()

        data = response.json()

        # Track usage — cost is (# regions) × (# markets in this call)
        real_cost, remaining = _track_response(response, est_cost, f"bulk_{market}_{sport_key}")

        log.info(
            f"Fetched {len(data)} events | Cost: {real_cost} credits | "
            f"Remaining: {remaining if remaining is not None else '?'}"
        )

        # Cache the result
        _save_to_cache(market, data, sport_key)

        return data

    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 401:
            log.error(
                "QUOTA EXHAUSTED or API key invalid (HTTP 401). "
                "The Odds API auto-disables keys when the monthly quota is reached. "
                "Check https://the-odds-api.com/account/ — reset at start of next month."
            )
        elif e.response.status_code == 429:
            log.error("Rate limit exceeded (HTTP 429) — backing off")
        elif e.response.status_code == 422:
            log.error(f"Invalid market: {market}")
        else:
            log.error(f"HTTP error: {e}")
        return []
    except Exception as e:
        log.error(f"Failed to fetch odds: {e}")
        return []


def fetch_all_markets(use_cache: bool = True, league: str = "serie_a") -> Dict[str, List[Dict]]:
    """Fetch odds for all supported markets.

    Args:
        use_cache: Whether to use cached data if available
        league: League identifier (default: "serie_a")

    Returns:
        Dict mapping market name to list of match data
    """
    all_data = {}

    for market in MARKETS.keys():
        data = fetch_market_odds(market, use_cache=use_cache, league=league)
        if data:
            all_data[market] = data
        time.sleep(0.5)  # Small delay between calls

    return all_data


def _parse_event_markets(data: Dict, home: str, away: str, commence: str) -> Dict:
    """One per-event response as {home_team, away_team, commence_time,
    <market key>: [{bookmaker, outcomes: [{name, price, point}]}]} — the raw
    shape process_extra_markets reads."""
    match_markets: Dict = {
        "home_team": home,
        "away_team": away,
        "commence_time": commence,
    }
    for bm in data.get("bookmakers", []):
        bookie_name = bm.get("title", "Unknown")
        for mkt in bm.get("markets", []):
            mkt_key = mkt.get("key", "")
            match_markets.setdefault(mkt_key, []).append({
                "bookmaker": bookie_name,
                "outcomes": [
                    {"name": o.get("name", ""), "price": o.get("price", 0), "point": o.get("point")}
                    for o in mkt.get("outcomes", [])
                ],
            })
    return match_markets


def fetch_extra_markets_per_event(use_cache: bool = True, league: str = "serie_a") -> Dict[str, Dict]:
    """Fetch additional markets (btts, double_chance, team_totals, etc.) via
    the per-event endpoint which supports more markets than the bulk /odds endpoint.

    Args:
        use_cache: Whether to use cached data if available
        league: League identifier (default: "serie_a")

    Returns:
        Dict keyed by normalized "Home vs Away" with market odds per match.
    """
    sport_key = _resolve_sport_key(league)

    if lean_blocks("extra-markets sweep") or not _league_is_active(league, "extra-markets sweep"):
        return {}
    if not check_api_key():
        return {}
    if not HAS_REQUESTS:
        log.error("requests library required: pip install requests")
        return {}

    # Check cache
    cache_key = "extra_markets_per_event"
    if use_cache:
        cached = _load_from_cache(cache_key, sport_key)
        if cached:
            log.info(f"Using cached extra markets ({len(cached)} matches)")
            return cached

    # Step 1: Get event list
    ok, msg = check_rate_limit()
    if not ok:
        log.error(f"Rate limit: {msg}")
        return {}

    events_url = f"{API_BASE_URL}/sports/{sport_key}/events"
    try:
        resp = requests.get(events_url, params={"apiKey": API_KEY}, timeout=30)
        resp.raise_for_status()
        events = resp.json()
        # /events listing is billed 0 credits by The Odds API
        remaining_hdr = resp.headers.get("x-requests-remaining")
        remaining = int(remaining_hdr) if remaining_hdr is not None else None
        track_api_call(credits_remaining=remaining, estimated_cost=0,
                       endpoint=f"events_list_{sport_key}")
        log.info(f"Found {len(events)} upcoming events for extra markets")
    except Exception as e:
        log.error(f"Failed to fetch events list: {e}")
        return {}

    if not events:
        return {}

    # Step 2: For each event, fetch all per-event markets in one call
    markets_csv = ",".join(PER_EVENT_MARKETS.keys())
    all_extra = {}

    for event in events:
        event_id = event.get("id", "")
        home_raw = event.get("home_team", "")
        away_raw = event.get("away_team", "")
        home = normalize_team(home_raw)
        away = normalize_team(away_raw)
        match_key = f"{home} vs {away}"
        commence = event.get("commence_time", "")

        ok, msg = check_rate_limit()
        if not ok:
            log.warning(f"Rate limit hit after {len(all_extra)} events: {msg}")
            break

        try:
            url = f"{API_BASE_URL}/sports/{sport_key}/events/{event_id}/odds"
            resp = requests.get(url, params={
                "apiKey": API_KEY,
                "regions": REGIONS,
                "markets": markets_csv,
                "oddsFormat": ODDS_FORMAT,
            }, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            # Per-event endpoint is billed (# regions) × (# markets RETURNED):
            # the request names len(PER_EVENT_MARKETS) keys, so that is the ceiling.
            est_cost = len(REGIONS.split(",")) * len(markets_csv.split(","))
            _, remaining = _track_response(resp, est_cost, f"per_event_{sport_key}")
        except Exception as e:
            log.warning(f"Failed to fetch extra markets for {match_key}: {e}")
            time.sleep(0.3)
            continue

        all_extra[match_key] = _parse_event_markets(data, home, away, commence)
        time.sleep(0.3)  # Rate limit courtesy

    log.info(f"Fetched extra markets for {len(all_extra)} events "
             f"[credits remaining: {remaining if events else '?'}]")

    # Cache results
    _save_to_cache(cache_key, all_extra, sport_key)

    return all_extra


SCORER_ODDS_FILE = Path(__file__).resolve().parents[2] / "data" / "fantacalcio" / "scorer_odds_raw.json"
SCORER_REFRESH_MIN = 45.0   # a per-event fetch younger than this is not repeated


def fetch_anytime_scorer_odds(hours_ahead: float = 1.25,
                              league: str = "serie_a") -> dict:
    """Fanta T-60 fetch: player_goal_scorer_anytime for events kicking off
    within `hours_ahead`. Probe-verified 2026-09-03: region eu carries the
    market (2 books, 41-45 players, FULL names in outcome `description`,
    name="Yes", decimal price), billed 1 credit per event (1 region x 1
    market). Budget ceiling: 10 SA events/round x 1 credit — negligible;
    the free /events listing gates everything else.

    Merge-writes data/fantacalcio/scorer_odds_raw.json keyed by event id;
    an event fetched < SCORER_REFRESH_MIN ago is skipped, so the scheduler
    can call this every cycle for free. All timestamps UTC ISO (display
    layers render local time — America/New_York on this machine)."""
    sport_key = _resolve_sport_key(league)
    if lean_blocks("anytime-scorer props") or not _league_is_active(league, "anytime-scorer props"):
        return {}
    if not check_api_key() or not HAS_REQUESTS:
        return {}
    store: dict = {"events": {}}
    try:
        store = json.loads(SCORER_ODDS_FILE.read_text())
    except (OSError, ValueError):
        pass
    ok, msg = check_rate_limit()
    if not ok:
        log.error(f"Scorer props: rate limit: {msg}")
        return store
    try:
        resp = requests.get(f"{API_BASE_URL}/sports/{sport_key}/events",
                            params={"apiKey": API_KEY}, timeout=30)
        resp.raise_for_status()
        events = resp.json()
        remaining_hdr = resp.headers.get("x-requests-remaining")
        track_api_call(credits_remaining=int(remaining_hdr) if remaining_hdr
                       else None, estimated_cost=0,
                       endpoint=f"events_list_{sport_key}")
    except Exception as e:
        log.error(f"Scorer props: events list failed: {e}")
        return store
    now = datetime.now(timezone.utc)  # noqa: UP017 — module style
    due = _scorer_events_due(events, store, now, hours_ahead)
    for ev in due:
        eid = ev["id"]
        try:
            r = requests.get(
                f"{API_BASE_URL}/sports/{sport_key}/events/{eid}/odds",
                params={"apiKey": API_KEY, "regions": REGIONS,
                        "markets": "player_goal_scorer_anytime",
                        "oddsFormat": ODDS_FORMAT}, timeout=30)
            r.raise_for_status()
            data = r.json()
            _track_response(r, len(REGIONS.split(",")), f"scorer_props_{sport_key}")
        except Exception as e:
            log.warning(f"Scorer props fetch failed for {eid}: {e}")
            continue
        prices: dict = {}
        for bm in data.get("bookmakers", []):
            for mkt in bm.get("markets", []):
                if mkt.get("key") != "player_goal_scorer_anytime":
                    continue
                for o in mkt.get("outcomes", []):
                    if o.get("name") != "Yes" or not o.get("description"):
                        continue
                    prices.setdefault(o["description"], []).append(
                        float(o.get("price") or 0))
        store["events"][eid] = {
            "home": normalize_team(ev.get("home_team", "")),
            "away": normalize_team(ev.get("away_team", "")),
            "commence": ev.get("commence_time"),
            "fetched_at": now.isoformat(),
            "prices": prices,
        }
        log.info(f"Scorer props: {ev.get('home_team')} vs "
                 f"{ev.get('away_team')}: {len(prices)} players priced")
        time.sleep(0.3)
    if due:
        store["fetched_at"] = now.isoformat()
        SCORER_ODDS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SCORER_ODDS_FILE.write_text(
            json.dumps(store, indent=1, ensure_ascii=False))
    return store


def _scorer_events_due(events: list, store: dict, now, hours_ahead: float,
                       refresh_min: float = SCORER_REFRESH_MIN) -> list:
    """Pure selection: events kicking off within the window whose last fetch
    (if any) is older than `refresh_min` (default SCORER_REFRESH_MIN) and
    predates kickoff. Shared by the scorer fetch and fetch_pick_markets."""
    due = []
    for ev in events:
        try:
            ko = datetime.fromisoformat(
                ev["commence_time"].replace("Z", "+00:00"))
        except (KeyError, ValueError, AttributeError):
            continue
        if not (now - timedelta(minutes=15) <= ko
                <= now + timedelta(hours=hours_ahead)):
            continue
        prev = (store.get("events") or {}).get(ev.get("id"))
        if prev:
            try:
                age_min = (now - datetime.fromisoformat(
                    prev["fetched_at"])).total_seconds() / 60
                if age_min < refresh_min:
                    continue
            except (KeyError, ValueError):
                pass
        due.append(ev)
    return due


# ---- Pick markets: every per-event market the pick engine can price ----------
# Specimen-verified 2026-09-05 on Juventus vs AC Milan (region eu): every key
# below returned prices; alternate_team_totals / h2h_h2 / totals_h2 did NOT and
# are deliberately absent (a 422 on the whole request still costs credits).
# Billed 1 credit per market per event: len(PICK_EVENT_MARKETS) per event.
# Every key here has a consumer in picks.price_key_for_row. Dropped 2026-09-05
# (6 credits/event bought and never read): alternate_totals_corners / _cards
# (no served model), player_first/last_goal_scorer (no first-scorer model),
# player_to_receive_card / _red_card (no card column to grade against).
# team_totals / alternate_team_totals: probed eu+uk the same day, ZERO books.
PICK_EVENT_MARKETS = (
    "h2h_h1", "totals_h1", "btts_h1", "halftime_fulltime", "double_chance_h1",
    "correct_score",
    "player_goal_scorer_anytime", "player_shots_on_target", "player_shots", "player_assists",
)
# The lean (free-plan) list, bought for the events of a T-30 commit slot only,
# and only out of what the month's money path does not need
# (lean_pick_allowance). Every key has a consumer in picks.price_key_for_row.
# Chosen for what the paper record can use: the markets whose served row is
# measured (first-half result and double chance, HT/FT, a starter's shots and
# shots on target, the scorer) and the full-time markets the bulk request does
# not carry (both teams to score, draw no bet, the Asian handicap lines).
# Specimen 2026-12-09, Udinese v Frosinone, region eu: btts 5 books,
# alternate_spreads 3, draw_no_bet 3, three credits for the three markets.
LEAN_PICK_MARKETS = (
    "h2h_h1", "double_chance_h1", "halftime_fulltime",
    "btts", "draw_no_bet", "alternate_spreads",
    "player_goal_scorer_anytime", "player_shots_on_target", "player_shots",
)
# What a plan with room to spare buys of a fixture (lean_pick_plan): every market
# the pick engine can price, the free plan's list first. No key is added here
# that neither list holds: each has a consumer in picks.price_key_for_row and a
# specimen. Probed 2026-12-14 on Frosinone v Lazio four days out (1 credit):
# player_to_receive_card, player_assists and alternate_totals_cards returned
# nothing that early, alternate_totals_corners did (Pinnacle, total corners
# 8.5-11.5: lines our count model does not pass its gate on). The card prop
# joins the list once a capture near kickoff has given a specimen of it.
WIDE_PICK_MARKETS = tuple(dict.fromkeys(LEAN_PICK_MARKETS + PICK_EVENT_MARKETS))
# The captures a fixture can get, in the order a plan pays for them: the T-30
# commit slot (the price a paper pick is journaled at), the close (what the row
# is measured against: without it "closing price" is the T-30 price again), and
# one early look three hours out (what the pages show before the commit).
PICK_STAGES = ("commit", "closing", "early")
PICK_EARLY_HOURS = 3.5
# The early look is of fixtures still outside their commit slot, once each: a
# slot two hours on fires the stage again, and a fixture priced then would find
# its own commit capture refused as a repeat by the 45-minute gate.
PICK_EARLY_MIN_HOURS = 2.0
PICK_EARLY_REFRESH_MIN = 120.0
# A closing capture follows the commit capture by as little as one tick of the
# match clock: the 45-minute gate would call it a repeat.
PICK_CLOSING_REFRESH_MIN = 10.0
# An event stays in the store this long after its kickoff: a settlement reads a
# match's last price within days (the results feed lists it for three), every
# capture is archived as it is taken, and a file of one season's events would
# be 25 MB read at every match page.
PICK_STORE_KEEP_DAYS = 21
PICK_MARKETS_FILE = DATA_DIR / "upcoming" / "pick_markets_raw.json"
PICK_REFRESH_MIN = 45.0
PICK_SNAPSHOT_DIR = DATA_DIR / "odds_snapshots"


def _archive_pick_markets(store: dict, fetched_ids: list, now: datetime,
                          league: str, snapshot_dir: Path | None = None,
                          markets: tuple = PICK_EVENT_MARKETS) -> Path | None:
    """Append-only copy of the per-event prices fetched THIS cycle, next to the
    bulk snapshots (``pick_markets_<ts>.json.gz``). PICK_MARKETS_FILE is a
    merge-written cache that every refresh overwrites, so without this the
    price a player prop or first-half line carried at T-6h / T-3h / T-30 is
    gone the moment the next window pays; a paper record can then be settled
    but never replayed at a different timing or against a different rule.
    Gzipped: one cycle is ~70 KB per event raw."""
    events = {eid: store["events"][eid] for eid in fetched_ids if eid in store.get("events", {})}
    if not events:
        return None
    snapshot_dir = snapshot_dir or PICK_SNAPSHOT_DIR  # read at call time: a test points it elsewhere
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_dir / f"pick_markets_{now.strftime('%Y%m%d_%H%M%S')}.json.gz"
    payload = {"timestamp": now.isoformat(), "league": league,
               "markets": list(markets), "events": events}
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return path


def _month_fixtures_left(league: str, now: datetime) -> tuple[int, int] | None:
    """(fixtures, match days) of ``league`` the season calendar lists from now
    to the end of this UTC month (the allowance resets on the first, UTC), or
    None when no calendar of the league can be read."""
    from scripts.utils.match_timing import _load_sofascore_fixtures, _sofascore_fixture_files
    files = [(p, lg) for p, lg in _sofascore_fixture_files() if lg == league and p.exists()]
    if not files:
        return None
    rows = _load_sofascore_fixtures(now, files=files, horizon_days=None)
    this_month = [r for r in rows
                  if (ko := to_utc(r.get("commence_time"))) is not None and (ko.year, ko.month) == (now.year, now.month)]
    return len(this_month), len({r.get("date") for r in this_month})


# A fifth of the plan is never spent on pick markets: the margin the free-plan
# acceptance test (tests/test_odds_plan.py, a six-round month) holds the whole
# month to, for a re-fired T-30, a wake storm, a slot bigger than the calendar said.
LEAN_PICK_MARGIN_FRACTION = 0.2


def lean_pick_allowance(league: str = "serie_a", now: datetime | None = None) -> tuple[int | None, str]:
    """Credits the lean profile may spend on pick markets now, and why.

    What is left of the month's allowance once the money path of every fixture
    the calendar still lists this month is paid for: a T-30 and a closing
    capture per fixture (each priced as if its slot held it alone: an upper
    bound), the dashboard call on each of its match days, and the hard stop.
    The pacing controller is not asked: lean spend lands in matchweek lumps,
    so "ahead of the calendar" is the normal state the day after a round,
    while this reserve is exactly what the rest of the month still owes.
    None (buy nothing) when the remaining credits or the calendar are unknown:
    a reserve that cannot be counted is not a surplus.
    """
    now = now or now_utc()
    usage = _load_usage()
    remaining = _known_remaining(usage)
    if remaining is None:
        return None, "the credits left this month are not known yet (no response read this month)"
    left = _month_fixtures_left(league, now)
    if left is None:
        return None, f"no {league} calendar can be read, so the month's money path cannot be reserved"
    n_fix, n_days = left
    margin = math.ceil(LEAN_PICK_MARGIN_FRACTION * MONTHLY_LIMIT)
    reserve = (n_fix * 2 * _plan.lean_capture_cost(1) + n_days * _plan.lean_capture_cost(0)
               + HARD_STOP_REMAINING + margin)
    allowance = remaining - reserve
    return allowance, (f"{remaining} credits left, {reserve} reserved: the money path of {n_fix} fixture(s) "
                       f"on {n_days} day(s) still to play this month, the hard stop and a {margin}-credit margin")


def plan_pick_share(monthly_credits: int | None = None) -> int:
    """Credits a plan of this size has for each fixture's pick markets in the
    heaviest month it can meet: six rounds of ten, every fixture in a slot of
    its own (a commit and a closing capture each), a dashboard call every day,
    the hard stop and the margin all paid for first. Negative on the free plan:
    it buys pick markets only out of what a lighter month leaves over."""
    plan = MONTHLY_LIMIT if monthly_credits is None else monthly_credits
    fixtures = _plan.ROUNDS_PER_MONTH_MAX * _plan.SERIE_A_MATCHES_PER_ROUND
    money_path = fixtures * 2 * _plan.lean_capture_cost(1) + 31 * _plan.lean_capture_cost(0)
    spare = plan - math.ceil(LEAN_PICK_MARGIN_FRACTION * plan) - _plan.odds_api_hard_stop(plan) - money_path
    return spare // fixtures


def plan_pick_stages(monthly_credits: int | None = None) -> tuple[str, ...]:
    """The captures of a fixture's pick markets a plan of this size buys on the
    lean profile, of PICK_STAGES: the commit slot always (the lean list, while a
    credit is spare), then one more per wide capture its share affords."""
    wide = len(WIDE_PICK_MARKETS) * len(REGIONS.split(","))
    share = plan_pick_share(monthly_credits)
    return tuple(stage for stage, needs in zip(PICK_STAGES, (1, 2, 3), strict=True) if needs == 1 or share >= needs * wide)


def lean_pick_plan(league: str = "serie_a", now: datetime | None = None) -> dict:
    """What the lean profile buys of each fixture's pick markets, from the plan.

    A property of the plan's SIZE, not of the day (`plan_pick_share`): a step
    is taken only when every fixture of the heaviest month can have it, so the
    last round of a month is priced like the first and a quiet month does not
    change what a fixture gets. Under one wide capture a fixture it is the free
    plan's rule unchanged: the lean list at the commit slot. Then the wide list
    at the commit slot, then a closing capture, then an early one. The plan
    size is the only setting (ODDS_API_MONTHLY_CREDITS): nothing here names a
    plan. Every purchase is still held to what is spare today
    (`lean_pick_allowance`, event by event, in `fetch_pick_markets`).

    Returns ``markets``, ``captures`` (the stages bought, of PICK_STAGES),
    ``per_fixture``, ``allowance`` and ``why``; no captures when today's
    allowance cannot be counted."""
    allowance, why = lean_pick_allowance(league, now)
    share = plan_pick_share()
    plan = {"markets": LEAN_PICK_MARKETS, "captures": ("commit",), "allowance": allowance, "per_fixture": share,
            "why": why}
    if allowance is None:
        return {**plan, "captures": ()}
    if share < len(WIDE_PICK_MARKETS) * len(REGIONS.split(",")):
        return plan
    return {**plan, "markets": WIDE_PICK_MARKETS, "captures": plan_pick_stages()}


def fetch_pick_markets(hours_ahead: float = 6.5, league: str = "serie_a",
                       refresh_min: float = PICK_REFRESH_MIN, stage: str = "commit") -> dict:
    """Per-event odds for the pick engine (scripts/betting/picks.py): every
    market in PICK_EVENT_MARKETS for events kicking off within `hours_ahead`,
    RAW (bookmaker -> market -> outcomes, names verbatim) so the parser is
    testable against the saved specimen. Merge-writes PICK_MARKETS_FILE keyed
    by event id; an event fetched < `refresh_min` ago is skipped, so the T-6h,
    T-3h and every T-30 pre-kickoff cycle can call this and only the first of
    each window pays. Budget: one credit per market bought and region, per
    event (the full profile buys PICK_EVENT_MARKETS under
    check_budget_pacing(PRIORITY_EXTRAS), the lean one what `lean_pick_plan`
    says the plan affords, event by event out of `lean_pick_allowance`) —
    never critical.

    ``stage`` says which capture of a fixture this is (PICK_STAGES), and every
    stored event says which stage bought it (``stage``). On the lean profile
    the plan decides which stages are bought and with which list; "closing"
    prices the events of the closing slot again, "early" the ones up to
    PICK_EARLY_HOURS out. On the full profile the T-6h and T-3h odds stages
    and every pre-kickoff cycle are its captures, so "early" and "closing" buy
    nothing there.

    **A match that has kicked off is never bought, and an answer that comes
    back after its kickoff is not kept**: this store holds pre-match prices,
    and the one on file for a started match is the last one taken before it.
    ``fetched_at`` is when each answer came back."""
    if stage not in PICK_STAGES:
        raise ValueError(f"stage must be one of {PICK_STAGES}, not {stage!r}")
    sport_key = _resolve_sport_key(league)
    if not _league_is_active(league, "pick markets"):
        return {}
    lean = is_lean()
    markets: tuple = PICK_EVENT_MARKETS
    if not check_api_key() or not HAS_REQUESTS:
        return {}
    store: dict = {"events": {}}
    try:
        store = json.loads(PICK_MARKETS_FILE.read_text())
        store.setdefault("events", {})
    except (OSError, ValueError):
        pass
    if lean:
        plan = lean_pick_plan(league)
        if stage not in plan["captures"]:
            log.info("Pick markets (%s): not bought on this plan — %s", stage, plan["why"] if plan["allowance"] is None
                     else f"a {MONTHLY_LIMIT}-credit plan has {plan['per_fixture']} credits a fixture for them")
            return store
        markets = plan["markets"]
        if stage == "commit":
            # a slot's markets are bought at its T-30 commit capture, where a
            # pick is journaled. A run whose purchase fails prices on the newest
            # capture on file, dated as what it is: `price_is_takeable`
            # (PRICE_MAX_AGE_H) says whether that still counts.
            hours_ahead = min(hours_ahead, _plan.LEAN_COMMIT_SLOT_MINUTES / 60.0)
        elif stage == "early":
            hours_ahead = min(hours_ahead, PICK_EARLY_HOURS)
            refresh_min = max(refresh_min, PICK_EARLY_REFRESH_MIN)
        else:  # closing
            hours_ahead = _plan.LEAN_CLOSING_SLOT_MINUTES / 60.0
            refresh_min = min(refresh_min, PICK_CLOSING_REFRESH_MIN)
    elif stage != "commit":
        return store
    if lean:
        allowance, why = lean_pick_allowance(league)
        event_cost = len(markets) * len(REGIONS.split(","))
        if allowance is None or allowance < event_cost:
            log.info("Pick markets: not bought on the lean profile — %s (one event costs %d)",
                     why if allowance is None else f"{why}: {allowance} spare", event_cost)
            return store
    else:
        ok, msg = check_budget_pacing(PRIORITY_EXTRAS)
        if not ok:
            log.warning(f"Pick markets: budget pacing blocked the fetch: {msg}")
            return store
    try:
        resp = requests.get(f"{API_BASE_URL}/sports/{sport_key}/events",
                            params={"apiKey": API_KEY}, timeout=30)
        resp.raise_for_status()
        events = resp.json()
        remaining_hdr = resp.headers.get("x-requests-remaining")
        track_api_call(credits_remaining=int(remaining_hdr) if remaining_hdr
                       else None, estimated_cost=0,
                       endpoint=f"events_list_{sport_key}")
    except Exception as e:
        log.error(f"Pick markets: events list failed: {e}")
        return store
    now = datetime.now(timezone.utc)  # noqa: UP017 — module style
    # the selector is the scorer fetch's too and lets a kickoff up to 15 minutes
    # past through: here a match that has started is not bought
    kickoffs = {ev.get("id"): to_utc(ev.get("commence_time")) for ev in events}

    def to_buy(ko: datetime | None) -> bool:
        if ko is None:
            return False
        return ko - now >= timedelta(hours=PICK_EARLY_MIN_HOURS) if stage == "early" else ko > now

    due = [ev for ev in _scorer_events_due(events, store, now, hours_ahead, refresh_min) if to_buy(kickoffs.get(ev.get("id")))]
    markets_csv = ",".join(markets)
    fetched_ids: list = []
    for ev in due:
        eid = ev["id"]
        if datetime.now(timezone.utc) >= kickoffs[eid]:  # noqa: UP017 — module style
            continue  # it kicked off while the events before it were being asked
        if lean:
            allowance, why = lean_pick_allowance(league)
            if allowance is None or allowance < event_cost:
                log.info("Pick markets: stopped before %s vs %s — %s", ev.get("home_team"), ev.get("away_team"),
                         why if allowance is None else f"{why}: {allowance} spare, one event costs {event_cost}")
                break
        ok, msg = check_rate_limit()
        if not ok:
            log.warning(f"Pick markets: rate limit after {eid}: {msg}")
            break
        try:
            r = requests.get(
                f"{API_BASE_URL}/sports/{sport_key}/events/{eid}/odds",
                params={"apiKey": API_KEY, "regions": REGIONS,
                        "markets": markets_csv, "oddsFormat": ODDS_FORMAT},
                timeout=30)
            r.raise_for_status()
            data = r.json()
            _track_response(r, len(markets) * len(REGIONS.split(",")),
                            f"pick_markets_{sport_key}")
        except Exception as e:
            log.warning(f"Pick markets fetch failed for {eid}: {e}")
            continue
        answered = datetime.now(timezone.utc)  # noqa: UP017 — module style
        if answered >= kickoffs[eid]:
            log.warning("Pick markets: %s vs %s answered after its kickoff — not kept (the price on file is the "
                        "last one taken before it)", ev.get("home_team"), ev.get("away_team"))
            continue
        store["events"][eid] = {
            "home": normalize_team(ev.get("home_team", "")),
            "away": normalize_team(ev.get("away_team", "")),
            "home_raw": ev.get("home_team", ""),
            "away_raw": ev.get("away_team", ""),
            "commence": ev.get("commence_time"),
            "fetched_at": answered.isoformat(),
            "stage": stage,
            "bookmakers": [
                {"title": bm.get("title", "Unknown"),
                 "markets": [{"key": m.get("key"),
                              "outcomes": [{"name": o.get("name"),
                                            "description": o.get("description"),
                                            "point": o.get("point"),
                                            "price": o.get("price")}
                                           for o in m.get("outcomes", [])]}
                             for m in bm.get("markets", [])]}
                for bm in data.get("bookmakers", [])],
        }
        fetched_ids.append(eid)
        n_mk = len({m["key"] for bm in store["events"][eid]["bookmakers"]
                    for m in bm["markets"]})
        log.info(f"Pick markets: {ev.get('home_team')} vs {ev.get('away_team')}: "
                 f"{n_mk} markets priced")
        time.sleep(0.3)
    if due:
        long_ago = now - timedelta(days=PICK_STORE_KEEP_DAYS)
        store["events"] = {eid: kept for eid, kept in store["events"].items()
                           if (played := to_utc(kept.get("commence"))) is None or played >= long_ago}
        store["fetched_at"] = now.isoformat()
        store["league"] = league
        PICK_MARKETS_FILE.parent.mkdir(parents=True, exist_ok=True)
        PICK_MARKETS_FILE.write_text(
            json.dumps(store, indent=1, ensure_ascii=False))
        try:
            _archive_pick_markets(store, fetched_ids, now, league, markets=markets)
        except OSError as e:  # the cache write is the load-bearing one
            log.warning(f"Pick markets: snapshot archive failed: {e}")
    return store


def process_extra_markets(raw_extra: Dict[str, Dict]) -> Dict[str, Dict]:
    """Process per-event extra markets into a clean odds structure.

    Returns:
        Dict keyed by "Home vs Away" with processed odds for each market.
    """
    processed = {}

    for match_key, mdata in raw_extra.items():
        home = mdata.get("home_team", "")
        away = mdata.get("away_team", "")
        result = {
            "home_team": home,
            "away_team": away,
            "commence_time": mdata.get("commence_time", ""),
        }

        # --- BTTS ---
        btts_entries = mdata.get("btts", [])
        if btts_entries:
            yes_prices, no_prices = [], []
            for bm in btts_entries:
                for o in bm.get("outcomes", []):
                    if o["name"].lower() == "yes":
                        yes_prices.append(o["price"])
                    elif o["name"].lower() == "no":
                        no_prices.append(o["price"])
            if yes_prices:
                result["btts"] = {
                    "yes": round(sum(yes_prices) / len(yes_prices), 2),
                    "no": round(sum(no_prices) / len(no_prices), 2) if no_prices else 0,
                    "best_yes": round(max(yes_prices), 2),
                    "best_no": round(max(no_prices), 2) if no_prices else 0,
                    "bookmakers_count": len(yes_prices),
                }

        # --- Double Chance ---
        dc_entries = mdata.get("double_chance", [])
        if dc_entries:
            # Normalize API names ("AC Milan or Draw") → standard keys ("1X", "X2", "12")
            dc_odds = {"1X": [], "X2": [], "12": []}
            dc_bookmakers = {"1X": [], "X2": [], "12": []}
            home_lower = home.lower()
            away_lower = away.lower()
            for bm in dc_entries:
                bookie_name = bm.get("bookmaker", "Unknown")
                for o in bm.get("outcomes", []):
                    raw_name = o.get("name", "")
                    price = o.get("price", 0)
                    if price <= 1:
                        continue
                    name_lower = raw_name.lower()
                    has_home = home_lower in name_lower
                    has_away = away_lower in name_lower
                    has_draw = "draw" in name_lower
                    # Classify: "Home or Draw" = 1X, "Away or Draw" = X2, "Home or Away" = 12
                    if has_home and has_draw and not has_away:
                        dc_odds["1X"].append(price)
                        dc_bookmakers["1X"].append({"bookmaker": bookie_name, "odds": price})
                    elif has_away and has_draw and not has_home:
                        dc_odds["X2"].append(price)
                        dc_bookmakers["X2"].append({"bookmaker": bookie_name, "odds": price})
                    elif has_home and has_away and not has_draw:
                        dc_odds["12"].append(price)
                        dc_bookmakers["12"].append({"bookmaker": bookie_name, "odds": price})
            
            dc_result = {}
            for sel_key in ["1X", "X2", "12"]:
                prices = dc_odds[sel_key]
                if prices:
                    dc_result[sel_key] = {
                        "avg": round(sum(prices) / len(prices), 2),
                        "best": round(max(prices), 2),
                        "bookmakers_count": len(prices),
                        "all_bookmakers": dc_bookmakers[sel_key],
                    }
            if dc_result:
                result["double_chance"] = dc_result

        # --- Team Totals ---
        tt_entries = mdata.get("team_totals", [])
        if tt_entries:
            # Outcomes like "Over" with point=0.5, team indicated by name prefix
            tt = {"home": {}, "away": {}}
            for bm in tt_entries:
                for o in bm.get("outcomes", []):
                    name = o.get("name", "")  # e.g., "Over", "Under"
                    point = o.get("point")
                    price = o.get("price", 0)
                    if point is None:
                        continue
                    # The Odds API splits by description: first set = home, second = away
                    # But typically outcomes alternate: home Over, home Under, away Over, away Under
                    # We key by (name, point) and group
                    line_key = f"{name}_{point}"
                    tt["home"].setdefault(line_key, []).append(price)

            # The team_totals market has outcomes like:
            # "Over" point=0.5 (for home), "Under" point=0.5 (for home),
            # "Over" point=0.5 (for away), "Under" point=0.5 (for away)
            # Since ordering may vary, store all outcomes raw
            result["team_totals_raw"] = tt_entries

        # --- Alternate Totals ---
        at_entries = mdata.get("alternate_totals", [])
        if at_entries:
            # Group by line (point)
            lines = {}  # {0.5: {"over": [prices], "under": [prices]}, ...}
            # Per line, per book: the sharp price has to survive aggregation or the
            # closing line for O/U 1.5 — the market this system actually bets — can
            # never be compared against the SAME book at entry, and the incumbent
            # stake ladder's line-movement leg has nothing to read.
            books = {}  # {0.5: {"Pinnacle": {"over": p, "under": p}}, ...}
            for bm in at_entries:
                book = bm.get("bookmaker") or bm.get("title") or bm.get("key")
                for o in bm.get("outcomes", []):
                    name = o.get("name", "").lower()  # "Over" or "Under"
                    point = o.get("point")
                    price = o.get("price", 0)
                    if point is None or price <= 1:
                        continue
                    lines.setdefault(point, {}).setdefault(name, []).append(price)
                    if book and name in ("over", "under"):
                        books.setdefault(point, {}).setdefault(book, {})[name] = price

            result["alternate_totals"] = {}
            for line, sides in sorted(lines.items()):
                over_prices = sides.get("over", [])
                under_prices = sides.get("under", [])
                entry = {}
                if over_prices:
                    entry["over"] = round(sum(over_prices) / len(over_prices), 2)
                    entry["best_over"] = round(max(over_prices), 2)
                if under_prices:
                    entry["under"] = round(sum(under_prices) / len(under_prices), 2)
                    entry["best_under"] = round(max(under_prices), 2)
                entry["bookmakers_count"] = max(len(over_prices), len(under_prices))
                per_book = books.get(line, {})
                if per_book:
                    entry["all_bookmakers"] = [
                        {"bookmaker": name, **prices} for name, prices in sorted(per_book.items())
                    ]
                result["alternate_totals"][str(line)] = entry

        # --- Draw No Bet ---
        dnb_entries = mdata.get("draw_no_bet", [])
        if dnb_entries:
            home_prices, away_prices = [], []
            for bm in dnb_entries:
                for o in bm.get("outcomes", []):
                    norm = normalize_team(o.get("name", ""))
                    if norm == home:
                        home_prices.append(o["price"])
                    elif norm == away:
                        away_prices.append(o["price"])
            if home_prices:
                result["draw_no_bet"] = {
                    "home": round(sum(home_prices) / len(home_prices), 2),
                    "away": round(sum(away_prices) / len(away_prices), 2) if away_prices else 0,
                    "best_home": round(max(home_prices), 2),
                    "best_away": round(max(away_prices), 2) if away_prices else 0,
                    "bookmakers_count": len(home_prices),
                }

        # --- Alternate Spreads ---
        as_entries = mdata.get("alternate_spreads", [])
        if as_entries:
            spreads = {}  # {-0.5: {"home": [prices], "away": [prices]}, ...}
            for bm in as_entries:
                for o in bm.get("outcomes", []):
                    name = o.get("name", "")
                    point = o.get("point")
                    price = o.get("price", 0)
                    if point is None or price <= 1:
                        continue
                    norm = normalize_team(name)
                    side = "home" if norm == home else "away" if norm == away else None
                    if side:
                        spreads.setdefault(point, {}).setdefault(side, []).append(price)

            result["alternate_spreads"] = {}
            for line, sides in sorted(spreads.items()):
                entry = {"line": line}
                for side in ("home", "away"):
                    prices = sides.get(side, [])
                    if prices:
                        entry[side] = round(sum(prices) / len(prices), 2)
                        entry[f"best_{side}"] = round(max(prices), 2)
                entry["bookmakers_count"] = max(
                    len(sides.get("home", [])), len(sides.get("away", []))
                )
                result["alternate_spreads"][str(line)] = entry

        processed[match_key] = result

    return processed


def save_extra_markets(extra_data: Dict[str, Dict], league: str = "serie_a", merge: bool = False,
                       markets: List[str] | None = None, drop: set | None = None,
                       read_at: datetime | None = None) -> Path:
    """Save processed extra markets to JSON.

    `read_at` is when the prices were read from the API, when that is not now (a
    sweep answered from the cache, see _prices_read_at): `fetched_at` is the age
    of the prices, not of the file.

    merge=True is the lean slot capture. It prices ONE kickoff slot, so a row
    already on file is kept only when all of this holds: it is not in this
    capture, it is not in `drop` (the slot's own events: one whose request
    failed must not keep an older line for the engine to price and the CLV
    capture to close on), it has not kicked off, and it was itself bought inside
    the cache window (the `captured` stamps written here). A row with no stamp
    comes from the full profile's sweep and is days old by the first lean T-30.
    """
    output_dir = DATA_DIR / "upcoming"
    output_dir.mkdir(parents=True, exist_ok=True)
    _suffix = f"_{league}" if league != "serie_a" else ""
    output_path = output_dir / f"odds_extra_markets{_suffix}.json"
    now = now_utc()

    captured: Dict[str, str] = {}
    if merge:
        try:
            on_file = json.loads(output_path.read_text())
        except (OSError, ValueError):
            on_file = {}
        if not isinstance(on_file, dict):
            on_file = {}
        stamps = on_file.get("captured") or {}
        fresh_for = timedelta(minutes=CACHE_DURATION_MINUTES)
        kept = {}
        for key, row in (on_file.get("matches") or {}).items():
            if key in extra_data or key in (drop or ()) or not isinstance(row, dict):
                continue
            kickoff = to_utc(row.get("commence_time"))
            taken = to_utc(stamps.get(key))
            if kickoff is not None and kickoff > now and taken is not None and now - taken < fresh_for:
                kept[key] = row
                captured[key] = stamps[key]
        captured.update({key: now.isoformat() for key in extra_data})
        extra_data = {**kept, **extra_data}

    payload = {
        "fetched_at": (read_at or now).isoformat(),
        "source": "the-odds-api.com (per-event endpoint)",
        "markets": list(markets) if markets is not None else list(PER_EVENT_MARKETS.keys()),
        "match_count": len(extra_data),
        "matches": extra_data,
    }
    if merge:
        payload["captured"] = captured  # match -> when its lines were bought
    atomic_write_json(output_path, payload, indent=2)

    log.info(f"Saved extra markets for {len(extra_data)} matches to {output_path}")
    return output_path


# =============================================================================
# DATA PROCESSING
# =============================================================================

def process_h2h_odds(raw_data: List[Dict]) -> Dict[str, Dict]:
    """Process 1X2 (head-to-head) odds."""
    processed = {}

    for event in raw_data:
        home_team = normalize_team(event.get("home_team", ""))
        away_team = normalize_team(event.get("away_team", ""))

        if not home_team or not away_team:
            continue

        match_key = f"{home_team} vs {away_team}"
        commence_time = event.get("commence_time", "")

        bookmaker_odds = []
        best_home, best_draw, best_away = 0, 0, 0

        for bookmaker in event.get("bookmakers", []):
            bookie_name = bookmaker.get("title", "Unknown")

            for market in bookmaker.get("markets", []):
                if market.get("key") != "h2h":
                    continue

                odds = {"bookmaker": bookie_name, "home": 0, "draw": 0, "away": 0}

                for outcome in market.get("outcomes", []):
                    name = outcome.get("name", "")
                    price = outcome.get("price", 0)

                    normalized_name = normalize_team(name)

                    if normalized_name == home_team:
                        odds["home"] = price
                        best_home = max(best_home, price)
                    elif normalized_name == away_team:
                        odds["away"] = price
                        best_away = max(best_away, price)
                    elif name.lower() == "draw":
                        odds["draw"] = price
                        best_draw = max(best_draw, price)

                if odds["home"] > 0:
                    bookmaker_odds.append(odds)

        if not bookmaker_odds:
            continue

        avg_home = sum(o["home"] for o in bookmaker_odds) / len(bookmaker_odds)
        avg_draw = sum(o["draw"] for o in bookmaker_odds) / len(bookmaker_odds)
        avg_away = sum(o["away"] for o in bookmaker_odds) / len(bookmaker_odds)

        processed[match_key] = {
            "home_team": home_team,
            "away_team": away_team,
            "commence_time": commence_time,
            "home": round(avg_home, 2),
            "draw": round(avg_draw, 2),
            "away": round(avg_away, 2),
            "best_home": round(best_home, 2),
            "best_draw": round(best_draw, 2),
            "best_away": round(best_away, 2),
            "bookmakers_count": len(bookmaker_odds),
            "all_bookmakers": bookmaker_odds,
        }

    return processed


def process_totals_odds(raw_data: List[Dict]) -> Dict[str, Dict]:
    """Process Over/Under (totals) odds."""
    processed = {}

    for event in raw_data:
        home_team = normalize_team(event.get("home_team", ""))
        away_team = normalize_team(event.get("away_team", ""))

        if not home_team or not away_team:
            continue

        match_key = f"{home_team} vs {away_team}"
        commence_time = event.get("commence_time", "")

        # Collect totals by line (2.5, 3.5, etc.)
        totals_by_line = {}
        # Per-bookmaker entries for each line
        totals_bookmaker_entries = {}

        for bookmaker in event.get("bookmakers", []):
            bookie_name = bookmaker.get("title", "Unknown")

            for market in bookmaker.get("markets", []):
                if market.get("key") != "totals":
                    continue

                # Collect per-bookmaker over/under per line
                bookie_line_data = {}

                for outcome in market.get("outcomes", []):
                    point = outcome.get("point", 0)
                    name = outcome.get("name", "").lower()
                    price = outcome.get("price", 0)

                    if point not in totals_by_line:
                        totals_by_line[point] = {"over": [], "under": [], "bookmakers": []}

                    if name == "over":
                        totals_by_line[point]["over"].append(price)
                        bookie_line_data.setdefault(point, {})["over"] = price
                    elif name == "under":
                        totals_by_line[point]["under"].append(price)
                        bookie_line_data.setdefault(point, {})["under"] = price

                    if bookie_name not in totals_by_line[point]["bookmakers"]:
                        totals_by_line[point]["bookmakers"].append(bookie_name)

                # Store per-bookmaker entry
                for line, prices in bookie_line_data.items():
                    if "over" in prices and "under" in prices:
                        totals_bookmaker_entries.setdefault(line, []).append({
                            "bookmaker": bookie_name,
                            "over": prices["over"],
                            "under": prices["under"],
                        })

        if not totals_by_line:
            continue

        # Calculate averages and best odds for each line
        totals = []
        for line, data in sorted(totals_by_line.items()):
            if data["over"] and data["under"]:
                entry = {
                    "line": line,
                    "over": round(sum(data["over"]) / len(data["over"]), 2),
                    "under": round(sum(data["under"]) / len(data["under"]), 2),
                    "best_over": round(max(data["over"]), 2),
                    "best_under": round(max(data["under"]), 2),
                    "bookmakers_count": len(data["bookmakers"]),
                }
                if line in totals_bookmaker_entries:
                    entry["all_bookmakers"] = totals_bookmaker_entries[line]
                totals.append(entry)

        processed[match_key] = {
            "home_team": home_team,
            "away_team": away_team,
            "commence_time": commence_time,
            "totals": totals
        }

    return processed


def process_spreads_odds(raw_data: List[Dict]) -> Dict[str, Dict]:
    """Process Point Spread/Handicap odds."""
    processed = {}

    for event in raw_data:
        home_team = normalize_team(event.get("home_team", ""))
        away_team = normalize_team(event.get("away_team", ""))

        if not home_team or not away_team:
            continue

        match_key = f"{home_team} vs {away_team}"
        commence_time = event.get("commence_time", "")

        # Collect spreads by line
        spreads_by_line = {}
        spreads_bookmaker_entries = {}

        for bookmaker in event.get("bookmakers", []):
            bookie_name = bookmaker.get("title", "Unknown")

            for market in bookmaker.get("markets", []):
                if market.get("key") != "spreads":
                    continue

                bookie_spread_data = {}

                for outcome in market.get("outcomes", []):
                    point = outcome.get("point", 0)
                    name = outcome.get("name", "")
                    price = outcome.get("price", 0)

                    normalized_name = normalize_team(name)

                    # Create unique key for this spread line
                    line_key = abs(point)
                    if line_key not in spreads_by_line:
                        spreads_by_line[line_key] = {
                            "home": [], "away": [],
                            "home_point": 0, "away_point": 0,
                            "bookmakers": []
                        }

                    if normalized_name == home_team:
                        spreads_by_line[line_key]["home"].append(price)
                        spreads_by_line[line_key]["home_point"] = point
                        bookie_spread_data.setdefault(line_key, {})["home"] = price
                        bookie_spread_data.setdefault(line_key, {})["home_point"] = point
                    elif normalized_name == away_team:
                        spreads_by_line[line_key]["away"].append(price)
                        spreads_by_line[line_key]["away_point"] = point
                        bookie_spread_data.setdefault(line_key, {})["away"] = price
                        bookie_spread_data.setdefault(line_key, {})["away_point"] = point

                    if bookie_name not in spreads_by_line[line_key]["bookmakers"]:
                        spreads_by_line[line_key]["bookmakers"].append(bookie_name)

                for lk, prices in bookie_spread_data.items():
                    if "home" in prices and "away" in prices:
                        spreads_bookmaker_entries.setdefault(lk, []).append({
                            "bookmaker": bookie_name,
                            "home": prices["home"],
                            "away": prices["away"],
                            "home_point": prices.get("home_point", 0),
                            "away_point": prices.get("away_point", 0),
                        })

        if not spreads_by_line:
            continue

        # Calculate averages
        spreads = []
        for line, data in sorted(spreads_by_line.items()):
            if data["home"] and data["away"]:
                entry = {
                    "line": line,
                    "home_handicap": data["home_point"],
                    "away_handicap": data["away_point"],
                    "home_odds": round(sum(data["home"]) / len(data["home"]), 2),
                    "away_odds": round(sum(data["away"]) / len(data["away"]), 2),
                    "best_home": round(max(data["home"]), 2),
                    "best_away": round(max(data["away"]), 2),
                    "bookmakers_count": len(data["bookmakers"]),
                }
                if line in spreads_bookmaker_entries:
                    entry["all_bookmakers"] = spreads_bookmaker_entries[line]
                spreads.append(entry)

        processed[match_key] = {
            "home_team": home_team,
            "away_team": away_team,
            "commence_time": commence_time,
            "spreads": spreads
        }

    return processed


def process_btts_odds(raw_data: List[Dict]) -> Dict[str, Dict]:
    """Process Both Teams To Score odds."""
    processed = {}

    for event in raw_data:
        home_team = normalize_team(event.get("home_team", ""))
        away_team = normalize_team(event.get("away_team", ""))

        if not home_team or not away_team:
            continue

        match_key = f"{home_team} vs {away_team}"
        commence_time = event.get("commence_time", "")

        yes_odds_list = []
        no_odds_list = []

        for bookmaker in event.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market.get("key") != "btts":
                    continue

                for outcome in market.get("outcomes", []):
                    name = outcome.get("name", "").lower()
                    price = outcome.get("price", 0)

                    if name == "yes":
                        yes_odds_list.append(price)
                    elif name == "no":
                        no_odds_list.append(price)

        if not yes_odds_list:
            continue

        processed[match_key] = {
            "home_team": home_team,
            "away_team": away_team,
            "commence_time": commence_time,
            "yes": round(sum(yes_odds_list) / len(yes_odds_list), 2),
            "no": round(sum(no_odds_list) / len(no_odds_list), 2) if no_odds_list else 0,
            "best_yes": round(max(yes_odds_list), 2),
            "best_no": round(max(no_odds_list), 2) if no_odds_list else 0,
            "bookmakers_count": len(yes_odds_list),
        }

    return processed


def process_dnb_odds(raw_data: List[Dict]) -> Dict[str, Dict]:
    """Process Draw No Bet odds."""
    processed = {}

    for event in raw_data:
        home_team = normalize_team(event.get("home_team", ""))
        away_team = normalize_team(event.get("away_team", ""))

        if not home_team or not away_team:
            continue

        match_key = f"{home_team} vs {away_team}"
        commence_time = event.get("commence_time", "")

        home_odds_list = []
        away_odds_list = []

        for bookmaker in event.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market.get("key") != "draw_no_bet":
                    continue

                for outcome in market.get("outcomes", []):
                    name = outcome.get("name", "")
                    price = outcome.get("price", 0)
                    normalized_name = normalize_team(name)

                    if normalized_name == home_team:
                        home_odds_list.append(price)
                    elif normalized_name == away_team:
                        away_odds_list.append(price)

        if not home_odds_list:
            continue

        processed[match_key] = {
            "home_team": home_team,
            "away_team": away_team,
            "commence_time": commence_time,
            "home": round(sum(home_odds_list) / len(home_odds_list), 2),
            "away": round(sum(away_odds_list) / len(away_odds_list), 2) if away_odds_list else 0,
            "best_home": round(max(home_odds_list), 2),
            "best_away": round(max(away_odds_list), 2) if away_odds_list else 0,
            "bookmakers_count": len(home_odds_list),
        }

    return processed


def process_all_markets(raw_data: Dict[str, List[Dict]]) -> Dict[str, Dict]:
    """Process all markets into unified match data."""
    unified = {}

    # Process h2h first to establish base matches
    if "h2h" in raw_data:
        h2h_data = process_h2h_odds(raw_data["h2h"])
        for match_key, data in h2h_data.items():
            unified[match_key] = {
                "home_team": data["home_team"],
                "away_team": data["away_team"],
                "commence_time": data["commence_time"],
                "h2h": {
                    "home": data["home"],
                    "draw": data["draw"],
                    "away": data["away"],
                    "best_home": data["best_home"],
                    "best_draw": data["best_draw"],
                    "best_away": data["best_away"],
                    "bookmakers_count": data["bookmakers_count"],
                    "all_bookmakers": data.get("all_bookmakers", []),
                },
                "totals": [],
                "spreads": []
            }

    # Add totals
    if "totals" in raw_data:
        totals_data = process_totals_odds(raw_data["totals"])
        for match_key, data in totals_data.items():
            if match_key in unified:
                unified[match_key]["totals"] = data["totals"]
            else:
                unified[match_key] = {
                    "home_team": data["home_team"],
                    "away_team": data["away_team"],
                    "commence_time": data["commence_time"],
                    "h2h": None,
                    "totals": data["totals"],
                    "spreads": []
                }

    # Add spreads
    if "spreads" in raw_data:
        spreads_data = process_spreads_odds(raw_data["spreads"])
        for match_key, data in spreads_data.items():
            if match_key in unified:
                unified[match_key]["spreads"] = data["spreads"]
            else:
                unified[match_key] = {
                    "home_team": data["home_team"],
                    "away_team": data["away_team"],
                    "commence_time": data["commence_time"],
                    "h2h": None,
                    "totals": [],
                    "spreads": data["spreads"]
                }

    # Add btts
    if "btts" in raw_data:
        btts_data = process_btts_odds(raw_data["btts"])
        for match_key, data in btts_data.items():
            if match_key in unified:
                unified[match_key]["btts"] = {
                    "yes": data["yes"],
                    "no": data["no"],
                    "best_yes": data["best_yes"],
                    "best_no": data["best_no"],
                    "bookmakers_count": data["bookmakers_count"],
                }
            else:
                unified[match_key] = {
                    "home_team": data["home_team"],
                    "away_team": data["away_team"],
                    "commence_time": data["commence_time"],
                    "h2h": None, "totals": [], "spreads": [],
                    "btts": {"yes": data["yes"], "no": data["no"],
                             "best_yes": data["best_yes"], "best_no": data["best_no"],
                             "bookmakers_count": data["bookmakers_count"]},
                }

    # Add draw_no_bet
    if "draw_no_bet" in raw_data:
        dnb_data = process_dnb_odds(raw_data["draw_no_bet"])
        for match_key, data in dnb_data.items():
            if match_key in unified:
                unified[match_key]["draw_no_bet"] = {
                    "home": data["home"],
                    "away": data["away"],
                    "best_home": data["best_home"],
                    "best_away": data["best_away"],
                    "bookmakers_count": data["bookmakers_count"],
                }
            else:
                unified[match_key] = {
                    "home_team": data["home_team"],
                    "away_team": data["away_team"],
                    "commence_time": data["commence_time"],
                    "h2h": None, "totals": [], "spreads": [],
                    "draw_no_bet": {"home": data["home"], "away": data["away"],
                                    "best_home": data["best_home"], "best_away": data["best_away"],
                                    "bookmakers_count": data["bookmakers_count"]},
                }

    return unified


# =============================================================================
# SAVING DATA
# =============================================================================

ODDS_API_SOURCE = "the-odds-api.com"


def save_odds(odds_data: Dict[str, Dict], league: str = "serie_a",
              read_at: datetime | None = None, *,
              source: str = ODDS_API_SOURCE, priced_at: str | None = None) -> Dict[str, Path]:
    """Save odds to multiple JSON files. Non-serie_a leagues use suffixed filenames.

    `read_at` is when the prices were read from the API, when that is not now (a
    run answered from the market cache, see _prices_read_at): odds_full's
    `fetched_at` is the age of the prices, not of the file.

    ``priced_at`` is when the SOURCE sampled these prices (UTC ISO). An API
    response is priced when it was read (the default); a price file is priced
    at its own timestamp, and "" says the source did not state one. It is
    written next to ``fetched_at`` and on every match row together with
    ``source``, because the betting engine reads a merge of these files and
    ages each price by it: a price it cannot date, or one older than the window
    a bet is taken in, is never a real-money price
    (betting_unified.price_is_takeable)."""
    from scripts.utils.match_timing import filter_prematch_only

    # Filter out live and completed matches before saving
    odds_data, num_filtered = filter_prematch_only(odds_data)
    if num_filtered:
        log.info(f"Excluded {num_filtered} live/completed match(es) from odds output")

    priced_at = (read_at or now_utc()).isoformat() if priced_at is None else priced_at
    for row in odds_data.values():
        if isinstance(row, dict):
            row["source"] = source
            row["priced_at"] = priced_at

    output_paths = {}

    # Ensure output directory exists
    output_dir = DATA_DIR / "upcoming"
    output_dir.mkdir(parents=True, exist_ok=True)

    # League-specific suffix for non-default leagues (prevents overwriting Serie A data)
    _suffix = f"_{league}" if league != "serie_a" else ""

    # Save simple 1X2 odds (backwards compatible)
    simple_odds = {}
    for match_key, data in odds_data.items():
        if data.get("h2h"):
            simple_odds[match_key] = {
                "home": data["h2h"]["home"],
                "draw": data["h2h"]["draw"],
                "away": data["h2h"]["away"],
            }

    odds_path = output_dir / f"odds{_suffix}.json"
    atomic_write_json(odds_path, simple_odds, indent=2)
    output_paths["h2h"] = odds_path

    # Save over/under odds
    totals_odds = {}
    for match_key, data in odds_data.items():
        if data.get("totals"):
            totals_odds[match_key] = {
                "home_team": data["home_team"],
                "away_team": data["away_team"],
                "totals": data["totals"]
            }

    if totals_odds:
        totals_path = output_dir / f"odds_totals{_suffix}.json"
        atomic_write_json(totals_path, totals_odds, indent=2)
        output_paths["totals"] = totals_path

    # Save spreads odds
    spreads_odds = {}
    for match_key, data in odds_data.items():
        if data.get("spreads"):
            spreads_odds[match_key] = {
                "home_team": data["home_team"],
                "away_team": data["away_team"],
                "spreads": data["spreads"]
            }

    spreads_path = output_dir / f"odds_spreads{_suffix}.json"
    if spreads_odds:
        atomic_write_json(spreads_path, spreads_odds, indent=2)
        output_paths["spreads"] = spreads_path
    elif is_lean() and spreads_path.exists():
        # The lean profile never asks for spreads: empty the file rather than
        # leave the last full fetch's lines standing as if they belonged to the
        # matches just saved. On the full profile a fetch without spreads is a
        # FAILED spreads request, and the last good file stays.
        atomic_write_json(spreads_path, {}, indent=2)

    # Save BTTS odds
    btts_odds = {}
    for match_key, data in odds_data.items():
        if data.get("btts"):
            btts_odds[match_key] = {
                "home_team": data["home_team"],
                "away_team": data["away_team"],
                **data["btts"]
            }

    if btts_odds:
        btts_path = output_dir / f"odds_btts{_suffix}.json"
        atomic_write_json(btts_path, btts_odds, indent=2)
        output_paths["btts"] = btts_path

    # Save Draw No Bet odds
    dnb_odds = {}
    for match_key, data in odds_data.items():
        if data.get("draw_no_bet"):
            dnb_odds[match_key] = {
                "home_team": data["home_team"],
                "away_team": data["away_team"],
                **data["draw_no_bet"]
            }

    if dnb_odds:
        dnb_path = output_dir / f"odds_dnb{_suffix}.json"
        atomic_write_json(dnb_path, dnb_odds, indent=2)
        output_paths["draw_no_bet"] = dnb_path

    # Save full unified data
    full_path = output_dir / f"odds_full{_suffix}.json"
    atomic_write_json(full_path, {
        "fetched_at": (read_at or now_utc()).isoformat(),
        "priced_at": priced_at,
        "source": source,
        "league": league,
        "markets": list(MARKETS.keys()) + list(EXTRA_MARKETS.keys()),
        "matches": odds_data
    }, indent=2)
    output_paths["full"] = full_path

    # Save per-bookmaker data (compact format for market intelligence)
    bookmaker_data = {}
    for match_key, data in odds_data.items():
        match_bookmakers = {}
        # H2H bookmakers
        h2h = data.get("h2h")
        if h2h and h2h.get("all_bookmakers"):
            match_bookmakers["h2h"] = h2h["all_bookmakers"]
        # Totals bookmakers (from the 2.5 line primarily)
        for total in data.get("totals", []):
            if total.get("all_bookmakers"):
                line_key = f"totals_{total['line']}"
                match_bookmakers[line_key] = total["all_bookmakers"]
        # Spreads bookmakers
        for spread in data.get("spreads", []):
            if spread.get("all_bookmakers"):
                line_key = f"spreads_{spread['line']}"
                match_bookmakers[line_key] = spread["all_bookmakers"]
        if match_bookmakers:
            bookmaker_data[match_key] = match_bookmakers

    if bookmaker_data:
        bookmaker_path = output_dir / f"odds_bookmakers{_suffix}.json"
        atomic_write_json(bookmaker_path, {
            "fetched_at": now_utc().isoformat(),
            "matches": bookmaker_data
        }, indent=2)
        output_paths["bookmakers"] = bookmaker_path

    log.info(f"Saved odds to {len(output_paths)} files")
    return output_paths


# =============================================================================
# MAIN FUNCTIONS
# =============================================================================

def _bump_last_odds_fetch(priced_at: str | None = None, source: str = ODDS_API_SOURCE) -> None:
    """Update pipeline_state so health-monitor sees a recent fetch.
    Without this, the staleness check perpetually warns even when fetches succeed.
    The freshness it records is the PRICE's (``priced_at``, default now), with
    the source that priced it: a twice-a-week file is not a fresh fetch."""
    try:
        state_path = DATA_DIR / "pipeline_state.json"
        state: Dict[str, object] = {}
        if state_path.exists():
            with open(state_path) as fh:
                state = json.load(fh) or {}
        state["last_odds_fetch"] = priced_at or now_utc().isoformat()
        state["last_odds_source"] = source
        atomic_write_json(state_path, state, indent=2)
    except Exception as e:
        log.debug(f"Failed to update last_odds_fetch state: {e}")


# -----------------------------------------------------------------------------
# LEAN PROFILE — the money path on a small plan
#
# Three requests shapes exist on lean, and nothing else reaches the API:
#   dashboard  fetch_and_save_odds        one bulk h2h+totals call a local day,
#                                         from the morning run, only with a
#                                         kickoff inside the lookahead
#   T-30       fetch_commit_odds          bulk + alternate_totals for the events
#                                         of the kickoff slot about to commit
#   closing    fetch_tagged_snapshot(critical=True)
#                                         the same capture just before kickoff
# A capture bills len(LEAN_BULK_MARKETS) + one credit per slot event (one region).
# -----------------------------------------------------------------------------

def _odds_full_path(league: str) -> Path:
    suffix = "" if league == "serie_a" else f"_{league}"
    return DATA_DIR / "upcoming" / f"odds_full{suffix}.json"


def _disk_odds(league: str = "serie_a") -> Dict[str, Dict]:
    """The matches of the last saved fetch that have not kicked off. No request."""
    try:
        cached = json.loads(_odds_full_path(league).read_text())
    except (OSError, ValueError):
        return {}
    matches = cached.get("matches", {}) if isinstance(cached, dict) else {}
    now = now_utc()
    out: Dict[str, Dict] = {}
    for key, row in (matches or {}).items():
        kickoff = to_utc(row.get("commence_time")) if isinstance(row, dict) else None
        if kickoff is not None and kickoff > now:
            out[key] = row
    return out


def _load_lean_state() -> Dict:
    try:
        data = json.loads(LEAN_STATE_FILE.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_lean_state(state: Dict) -> None:
    LEAN_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(LEAN_STATE_FILE, state, indent=2)


@contextmanager
def _lean_state_update():
    """Read-modify-write of the lean state file under an advisory lock; the
    state yielded is saved on a clean exit. The morning and evening jobs are
    both RunAtLoad, so a wake starts two pipelines in the same second: without
    the lock both find the day unclaimed and both buy the dashboard call, and a
    concurrent writer can drop the capture a re-fired T-30 relies on. Never
    nest it: flock is per open file, a second open in the same process blocks."""
    import fcntl
    LEAN_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LEAN_STATE_FILE.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            state = _load_lean_state()
            yield state
            _save_lean_state(state)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _set_bulk_day(league: str, day: str | None) -> None:
    """The local day of the last bulk fetch (the dashboard call's once-a-day latch)."""
    with _lean_state_update() as state:
        days = state.setdefault("bulk_day", {})
        if day is None:
            days.pop(league, None)
        else:
            days[league] = day


def _claim_bulk_day(league: str, day: str) -> bool:
    """Take the day's one dashboard call. False when another run already has it."""
    with _lean_state_update() as state:
        days = state.setdefault("bulk_day", {})
        if days.get(league) == day:
            return False
        days[league] = day
        return True


def _slot_from_free_sources(league: str, within_minutes: int,
                            disk: Dict[str, Dict]) -> Tuple[set, int] | None:
    """The matches ("Home vs Away") kicking off inside the window and how many
    events that is, from what costs nothing: the fixture calendar and the odds
    on disk, and — before the answer is allowed to be "none" — the API's own
    free /events listing, which knows a kickoff the other two have missed or
    have at the wrong hour. It answers two questions before a credit is spent:
    is there a slot at all, and what will its capture cost.

    The count is the larger of the calendar's and the disk's, not the size of
    their union: the calendar can spell a club differently from the API, and one
    fixture must not be paid for twice — while a fixture only one of the two
    knows must still be paid for.

    None when the calendar and the disk name no kickoff AND the listing could
    not be read: "no slot" would then be a guess.
    """
    now = now_utc()
    horizon = now + timedelta(minutes=within_minutes)
    calendar, on_disk = set(), set()
    try:
        from scripts.utils.match_timing import _load_sofascore_fixtures
        for fixture in _load_sofascore_fixtures(now):
            kickoff = to_utc(fixture.get("commence_time"))
            if fixture.get("league") == league and kickoff is not None and kickoff <= horizon:
                calendar.add(f"{fixture.get('home_team')} vs {fixture.get('away_team')}")
    except (OSError, ValueError, TypeError, KeyError) as e:
        log.warning("Lean odds: fixture calendar unreadable (%s)", e)
    for key, row in disk.items():
        kickoff = to_utc(row.get("commence_time"))
        if kickoff is not None and kickoff <= horizon:
            on_disk.add(key)
    if calendar or on_disk:
        return calendar | on_disk, max(len(calendar), len(on_disk))
    listing = _events_listing(league)
    if listing is None:
        return None
    listed = set()
    for event in listing:
        kickoff = to_utc(event.get("commence_time"))
        if kickoff is not None and now < kickoff <= horizon:
            listed.add(f"{normalize_team(event.get('home_team', ''))} vs "
                       f"{normalize_team(event.get('away_team', ''))}")
    return listed, len(listed)


def _next_kickoff(league: str, disk: Dict[str, Dict]) -> datetime | None:
    """The league's next kickoff from what costs nothing: the Sofascore fixture
    calendar and the odds on disk, and only when both are silent the free
    /events listing."""
    now = now_utc()
    kickoffs: List[datetime] = []
    try:
        from scripts.utils.match_timing import _load_sofascore_fixtures
        for fixture in _load_sofascore_fixtures(now):
            if fixture.get("league") == league:
                kickoff = to_utc(fixture.get("commence_time"))
                if kickoff is not None:
                    kickoffs.append(kickoff)
    except (OSError, ValueError, TypeError, KeyError) as e:
        log.warning("Lean odds: fixture calendar unreadable (%s)", e)
    for row in disk.values():
        kickoff = to_utc(row.get("commence_time"))
        if kickoff is not None:
            kickoffs.append(kickoff)
    if not kickoffs:
        for event in list_upcoming_events(league):
            kickoff = to_utc(event.get("commence_time"))
            if kickoff is not None:
                kickoffs.append(kickoff)
    ahead = [k for k in kickoffs if k > now]
    return min(ahead) if ahead else None


def _lean_bulk(league: str, *, critical: bool = False,
               commit: bool = False) -> Tuple[Dict[str, Dict], List[Dict], str | None]:
    """ONE bulk request for LEAN_BULK_MARKETS, processed and saved. Returns
    (unified odds, raw events, problem); problem is None when it landed."""
    markets_csv = ",".join(LEAN_BULK_MARKETS)
    ok, msg = check_quota_budget(critical=critical, commit=commit, cost=_bulk_cost(markets_csv))
    if not ok:
        return {}, [], msg
    raw = fetch_market_odds(markets_csv, use_cache=False, league=league, critical=critical, commit=commit)
    if not raw:
        return {}, [], ("the bulk odds request returned nothing (dead key, HTTP error, daily guide "
                        "or no listed event — see the log line above)")
    unified = process_all_markets({market: raw for market in LEAN_BULK_MARKETS})
    if not unified:
        return {}, raw, "the bulk odds response held no usable match"
    save_odds(unified, league=league)
    _bump_last_odds_fetch()
    _set_bulk_day(league, now_local().strftime("%Y-%m-%d"))
    return unified, raw, None


def _lean_dashboard_odds(league: str) -> Dict[str, Dict]:
    """fetch_and_save_odds on the lean profile (see its docstring)."""
    if not _league_is_active(league, "odds fetch"):
        return {}
    disk = _disk_odds(league)
    if not API_KEY:
        # Nothing can be bought: a standing state, reported by the health check.
        return _keyless_or_disk(league, disk)
    local_now = now_local()
    if _plan.daily_run_slot(local_now.hour) != "morning":
        log.info("Lean odds: the evening run buys no odds — %d upcoming matches from disk, no request", len(disk))
        return disk
    today = local_now.strftime("%Y-%m-%d")
    if (_load_lean_state().get("bulk_day") or {}).get(league) == today:
        log.info("Lean odds: already fetched today — %d upcoming matches from disk, no request", len(disk))
        return disk

    kickoff = _next_kickoff(league, disk)
    hours = _plan.LEAN_DASHBOARD_LOOKAHEAD_HOURS
    if kickoff is None or kickoff - now_utc() > timedelta(hours=hours):
        log.info("Lean odds: no %s kickoff within %dh (next: %s) — %d upcoming matches from disk, no request",
                 league, hours, kickoff.isoformat() if kickoff else "none known", len(disk))
        return disk

    ok, msg = check_budget_pacing(PRIORITY_DASHBOARD)
    if not ok:
        log.warning("Lean odds: dashboard call held back to protect the T-30 and closing captures — %s. "
                    "Serving %d upcoming matches from disk.", msg, len(disk))
        return disk

    # Claim the day BEFORE the request, under the state lock: the morning and
    # evening jobs are both RunAtLoad, so a wake starts two pipelines in the
    # same second.
    if not _claim_bulk_day(league, today):
        log.info("Lean odds: another run took today's call — %d upcoming matches from disk, no request", len(disk))
        return disk
    unified, _raw, problem = _lean_bulk(league)
    if problem:
        _set_bulk_day(league, None)
        log.warning("Lean odds: dashboard call did not land (%s) — serving the free fixtures file if it is newer, "
                    "else %d upcoming matches from disk", problem, len(disk))
        return _keyless_or_disk(league, disk)
    log.info("Lean odds: dashboard call landed — %d matches", len(unified))
    return unified


def capture_slot(league: str = "serie_a", *, within_minutes: int, purpose: str,
                 critical: bool = False, commit: bool = False) -> Tuple[Dict[str, Dict], str | None]:
    """The lean money-path capture. ONE bulk request for h2h + totals (the O/U
    2.5 line), then `alternate_totals` (the O/U 1.5 line) for the events kicking
    off within `within_minutes` — the kickoff slot the firing stage is about,
    and nothing else.

    Returns (unified odds, problem). `problem` is None when the bulk request
    landed; otherwise it is the reason there is no fresh price.

    After a capture every event of the slot has the line just bought or NO
    line: an event whose request failed or was refused loses whatever older
    line was on disk (see save_extra_markets), so neither the betting engine
    nor the closing-line capture can read a stale price as this capture's.
    """
    if not _league_is_active(league, f"{purpose} capture"):
        return {}, f"no prices are bought for {league} on this profile"
    if not check_api_key() or not HAS_REQUESTS:
        return {}, "no Odds API key (or the requests library is missing)"

    unified, raw, problem = _lean_bulk(league, critical=critical, commit=commit)
    if problem:
        log.warning("%s capture [%s]: no fresh prices — %s", purpose, league, problem)
        return {}, problem

    now = now_utc()
    horizon = now + timedelta(minutes=within_minutes)
    slot = []
    for event in raw:
        kickoff = to_utc(event.get("commence_time"))
        if kickoff is not None and now < kickoff <= horizon:
            slot.append(event)

    sport_key = _resolve_sport_key(league)
    event_cost = len(REGIONS.split(","))  # one market, billed only when a book returns it
    raw_extra: Dict[str, Dict] = {}
    for event in slot:
        home = normalize_team(event.get("home_team", ""))
        away = normalize_team(event.get("away_team", ""))
        match_key = f"{home} vs {away}"
        ok, msg = check_rate_limit(critical=critical, commit=commit, cost=event_cost)
        if not ok:
            log.warning("%s capture: %s for %s NOT fetched — %s", purpose, LEAN_EVENT_MARKET, match_key, msg)
            break
        try:
            resp = requests.get(
                f"{API_BASE_URL}/sports/{sport_key}/events/{event.get('id', '')}/odds",
                params={"apiKey": API_KEY, "regions": REGIONS,
                        "markets": LEAN_EVENT_MARKET, "oddsFormat": ODDS_FORMAT},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.HTTPError as e:
            status = getattr(e.response, "status_code", None)
            log.warning("%s capture: %s for %s failed — HTTP %s", purpose, LEAN_EVENT_MARKET, match_key, status)
            if status in (401, 429):
                break  # allowance gone or rate-limited: the next event would get the same answer
            continue
        except (requests.exceptions.RequestException, ValueError) as e:
            log.warning("%s capture: %s for %s failed — %s", purpose, LEAN_EVENT_MARKET, match_key, e)
            continue
        _track_response(resp, event_cost, f"slot_{LEAN_EVENT_MARKET}_{sport_key}")
        raw_extra[match_key] = _parse_event_markets(data, home, away, event.get("commence_time", ""))

    slot_keys = {
        f"{normalize_team(event.get('home_team', ''))} vs {normalize_team(event.get('away_team', ''))}"
        for event in slot
    }
    save_extra_markets(process_extra_markets(raw_extra) if raw_extra else {}, league=league, merge=True,
                       markets=[LEAN_EVENT_MARKET], drop=slot_keys)
    missed = sorted(slot_keys - set(raw_extra))
    if missed:
        log.warning("%s capture [%s]: %s NOT captured for %s — no line for them is left on disk, so nothing "
                    "is priced or closed on an older one", purpose, league, LEAN_EVENT_MARKET, ", ".join(missed))
    if not slot:
        log.warning("%s capture [%s]: the API lists no event kicking off within %d min — bulk prices only",
                    purpose, league, within_minutes)

    with _lean_state_update() as state:
        state.setdefault("capture", {})[league] = {
            "at": now.isoformat(), "purpose": purpose, "matches": sorted(raw_extra),
        }

    try:
        from scripts.data.odds_tracker import save_snapshot as save_ts_snapshot
        save_ts_snapshot()
    except Exception as e:  # noqa: BLE001 - the archive copy must not cost the capture
        log.warning("%s capture: tracker snapshot not saved: %s", purpose, e)

    log.info("%s capture [%s]: %d matches priced, %s for %d of %d slot event(s)",
             purpose, league, len(unified), LEAN_EVENT_MARKET, len(raw_extra), len(slot))
    return unified, None


def fetch_commit_odds(league: str = "serie_a") -> Tuple[Dict[str, Dict], str | None]:
    """The prices the T-30 run commits bets on. Returns (odds, problem).

    full profile: the multi-market fetch exactly as before; problem is None.

    lean profile: the slot capture (bulk h2h+totals, then alternate_totals for
    the events kicking off inside LEAN_COMMIT_SLOT_MINUTES). A capture younger
    than the cache window that already priced every event of the slot is reused,
    so a T-30 re-fired by a late team sheet pays once. When no capture can be
    made — the hard stop is holding the last credits for the closing line, the
    key is dead, the API is down — the odds on disk come back WITH the reason:
    they can be a day old, and a commit must not be priced on them.

    Settled before the first request, from what costs nothing:
      - no kickoff of the league inside the commit window (a T-30 fired for
        another league's match, or run by hand hours early): nothing is bought
        and ({}, None) comes back — no prices, so nothing to commit, and nothing
        went wrong;
      - no Odds API key on the machine: the free fixtures file when it is
        newer than the disk, else the disk, with problem None. Nothing can be
        bought, and that is a standing state the health check reports
        (monitor.check_odds_api_key), not this run failing; the engine moves
        every such price to PAPER (betting_unified.price_is_takeable), so the
        slate is still priced and nothing is real money;
      - a slot that cannot be ruled out (the calendar and the disk name no
        kickoff and the free listing could not be read): the disk comes back
        with the reason, like any capture that did not land;
      - the commit is bought whole or not at all: the allowance must cover the
        bulk call AND the slot's lines, or the bulk call would be paid for a
        slot whose O/U 1.5 lines are then refused one by one.
    """
    if not is_lean():
        return fetch_and_save_odds(use_cache=True, league=league), None

    disk = _disk_odds(league)
    if not _league_is_active(league, "T-30 capture"):
        return disk, f"no prices are bought for {league} on this profile"
    if not API_KEY:
        log.warning("T-30 capture [%s]: no Odds API key is configured — nothing bought. Priced from the free "
                    "fixtures file or the disk: every price is paper (price_is_takeable)", league)
        return _keyless_or_disk(league, disk), None
    now = now_utc()
    window = _plan.LEAN_COMMIT_SLOT_MINUTES
    found = _slot_from_free_sources(league, window, disk)
    if found is None:
        unknown = (f"no {league} kickoff is known inside the {window}-minute commit window and the free "
                   "/events listing could not be read, so a slot cannot be ruled out")
        log.warning("T-30 capture [%s]: %s", league, unknown)
        return disk, unknown
    slot, slot_size = found
    if not slot:
        log.info("T-30 capture [%s]: no kickoff inside the %d-minute commit window — nothing bought, "
                 "nothing to commit", league, window)
        return {}, None
    # The names the API itself lists, when a bulk fetch is on disk: the calendar
    # may spell a club differently, and one fixture must not be counted twice.
    due = {key for key in slot if key in disk} or slot
    last = (_load_lean_state().get("capture") or {}).get(league) or {}
    captured_at = to_utc(last.get("at"))
    if (captured_at is not None
            and now - captured_at < timedelta(minutes=CACHE_DURATION_MINUTES)
            and due <= set(last.get("matches") or [])):
        log.info("T-30 capture [%s]: reusing the %s capture of %s (%d slot event(s) already priced) — no request",
                 league, last.get("purpose", "?"), last.get("at"), len(due))
        return disk, None

    ok, msg = check_quota_budget(commit=True, cost=_plan.lean_capture_cost(slot_size))
    if not ok:
        log.warning("T-30 capture [%s]: not bought — %s", league, msg)
        return disk, msg
    unified, problem = capture_slot(league, within_minutes=window, purpose="T-30", commit=True)
    if problem:
        return disk, problem
    return unified, None


def _saved_odds_priced_at(league: str) -> datetime | None:
    """When the prices in the league's odds_full file were sampled; None when
    there is no readable file or it carries no timestamp."""
    _suffix = "" if league == "serie_a" else f"_{league}"
    path = DATA_DIR / "upcoming" / f"odds_full{_suffix}.json"
    try:
        with open(path) as fh:
            saved = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or not saved.get("matches"):
        return None
    return to_utc(saved.get("priced_at") or saved.get("fetched_at") or "")


def keyless_fixture_odds(league: str) -> Tuple[Dict[str, List[Dict]], str, str]:
    """``(raw events, priced_at, source)`` from the free football-data.co.uk
    fixtures file, for a run the Odds API gave nothing to (no key, quota stop,
    network).

    Empty when the file has nothing for the league, when the site did not date
    it, or when the prices already on disk are newer: a twice-a-week file must
    never overwrite a capture taken after it."""
    from scripts.data.fd_fixture_odds import SOURCE, fixture_odds_snapshot

    try:
        events, priced_at = fixture_odds_snapshot(league)
    except Exception as e:  # a free convenience source never fails the fetch
        log.warning("Keyless fixture odds failed: %s", e)
        return {}, "", SOURCE
    raw = {market: rows for market, rows in events.items() if rows}
    if not raw:
        return {}, "", SOURCE
    priced = to_utc(priced_at) if priced_at else None
    if priced is None:
        log.warning("%s fixtures file carries no date: its prices cannot be aged, not used", SOURCE)
        return {}, "", SOURCE
    saved = _saved_odds_priced_at(league)
    if saved is not None and saved >= priced:
        log.info("%s fixtures file (%s) is not newer than the odds on disk (%s): kept the disk copy",
                 SOURCE, priced.isoformat(), saved.isoformat())
        return {}, "", SOURCE
    log.warning("KEYLESS ODDS: the Odds API returned nothing; pricing from the %s fixtures file of %s "
                "(1X2 and O/U 2.5 only, sampled %.0fh ago: paper prices, never a real-money price)",
                SOURCE, priced.isoformat(), (now_utc() - priced).total_seconds() / 3600)
    return raw, priced.isoformat(), SOURCE


def _keyless_or_disk(league: str, disk: Dict[str, Dict]) -> Dict[str, Dict]:
    """What a lean run serves when the Odds API cannot answer (no key, or the
    call did not land): the free fixtures file when it is newer than the odds
    on disk, saved under its own source and timestamp, else the disk. Its
    prices are never a real-money price (betting_unified.price_is_takeable);
    the slate stays priced, on paper."""
    raw, priced_at, source = keyless_fixture_odds(league)
    unified = process_all_markets(raw) if raw else {}
    if not unified:
        return disk
    save_odds(unified, league=league, source=source, priced_at=priced_at)
    _bump_last_odds_fetch(priced_at, source)
    return _disk_odds(league) or unified


def fetch_and_save_odds(markets: List[str] = None, use_cache: bool = True, league: str = "serie_a") -> Dict[str, Dict]:
    """Main function to fetch and save real odds.

    Args:
        markets: List of markets to fetch ('h2h', 'totals', 'spreads')
                If None, fetches all markets
        use_cache: Whether to use cached data
        league: League identifier (default: "serie_a").
                Valid values: serie_a, premier_league, la_liga, bundesliga, ligue_1

    Returns:
        Unified match data with all market odds

    On the lean profile this is the DASHBOARD call and nothing else: at most one
    bulk h2h+totals request per local day, from a morning run only
    (settings.daily_run_slot), only with a kickoff inside
    LEAN_DASHBOARD_LOOKAHEAD_HOURS; every other call returns the odds on disk
    without a request (`markets` and `use_cache` are not consulted). The T-30
    commit and the closing line have their own entry points: fetch_commit_odds
    and fetch_tagged_snapshot(critical=True).
    """
    if is_lean():
        return _lean_dashboard_odds(league)

    log.info("=" * 60)
    log.info("MULTI-MARKET ODDS FETCHER")
    log.info("=" * 60)

    # Show usage stats
    usage = get_usage_summary()
    log.info(f"API Usage: {usage['daily_used']}/{usage['daily_limit']} today, "
             f"{usage.get('api_remaining', '?')} credits remaining")

    if markets is None:
        markets = list(MARKETS.keys())

    # Fetch all requested markets
    raw_data = {}
    for market in markets:
        if market in MARKETS or market in EXTRA_MARKETS:
            data = fetch_market_odds(market, use_cache=use_cache, league=league)
            if data:
                raw_data[market] = data

    # Also try extra markets (btts, draw_no_bet) - available closer to kickoff
    for market in EXTRA_MARKETS:
        if market not in raw_data:
            data = fetch_market_odds(market, use_cache=use_cache, league=league)
            if data:
                raw_data[market] = data
                log.info(f"Extra market available: {EXTRA_MARKETS[market]}")

    # No key, quota stop or network: the free fixtures file, when it is newer
    # than what is on disk. Its prices carry their own (old) timestamp.
    source, priced_at = ODDS_API_SOURCE, None
    if not raw_data:
        raw_data, _keyless_at, _keyless_source = keyless_fixture_odds(league)
        if raw_data:
            source, priced_at = _keyless_source, _keyless_at

    if not raw_data:
        # Fallback: API returned nothing (quota hard-stopped, network issue, key rotated, etc.)
        # If we have a previously-saved odds_full*.json on disk, return it with a STALE warning
        # so the upstream data gate doesn't abort the whole pipeline. Bets generated against
        # this data must NOT auto-commit to the journal — handled upstream via
        # BETTING_DRY_RUN_FROM_MORNING (candidate-mode).
        try:
            output_dir = DATA_DIR / "upcoming"  # the folder save_odds writes, not a second spelling of it
            _suffix = "" if league == "serie_a" else f"_{league}"
            cache_path = output_dir / f"odds_full{_suffix}.json"
            if cache_path.exists():
                with open(cache_path) as fh:
                    cached = json.load(fh)
                fetched_at = cached.get("fetched_at", "?")
                matches = cached.get("matches", {})
                age_str = "?"
                try:
                    fetched_dt = to_utc(fetched_at)
                    if fetched_dt:
                        age_hours = (now_utc() - fetched_dt).total_seconds() / 3600
                        age_str = f"{age_hours:.1f}h"
                except Exception:
                    pass
                log.warning(
                    "STALE FALLBACK: API returned no data (likely quota hard-stop). "
                    "Loaded %d cached matches from %s (age: %s). "
                    "Upstream consumers MUST treat as candidate-only — do not commit bets at these prices.",
                    len(matches), cache_path.name, age_str,
                )
                return matches
        except Exception as e:
            log.warning("Stale fallback failed: %s", e)
        log.warning("No odds data received and no on-disk cache available")
        return {}

    # Process all markets
    unified_data = process_all_markets(raw_data)

    if not unified_data:
        log.warning("No matches processed")
        return {}

    log.info(f"Processed {len(unified_data)} matches with odds")

    # Validate data
    valid_count = 0
    for match_key, data in unified_data.items():
        is_valid, errors = validate_match_data(data)
        if is_valid:
            valid_count += 1
        else:
            log.warning(f"Validation errors for {match_key}: {errors}")

    log.info(f"Valid matches: {valid_count}/{len(unified_data)}")

    # Save (league-aware: non-serie_a writes to suffixed files). An API answer
    # is dated with when its prices were READ (with use_cache=True that can be
    # most of an hour ago); the free file carries its own, older timestamp.
    read_at = _prices_read_at(raw_data, league) if source == ODDS_API_SOURCE else None
    save_odds(unified_data, league=league, read_at=read_at, source=source, priced_at=priced_at)

    # the freshness the monitor reports is the PRICE's, not the download's
    _bump_last_odds_fetch(priced_at or (read_at.isoformat() if read_at else None), source)

    if source != ODDS_API_SOURCE:
        return unified_data  # the per-event markets exist only behind the API

    # Fetch extra markets via per-event endpoint (btts, double_chance, team_totals, etc.)
    log.info("Fetching extra markets via per-event endpoint...")
    raw_extra = fetch_extra_markets_per_event(use_cache=use_cache, league=league)
    if raw_extra:
        extra_processed = process_extra_markets(raw_extra)
        save_extra_markets(extra_processed, league=league,
                           read_at=_prices_read_at(["extra_markets_per_event"], league))
    else:
        log.warning("No extra markets data from per-event endpoint")

    return unified_data


def sync_matches_from_odds(odds_data: Dict[str, Dict]) -> List[Dict]:
    """Auto-populate upcoming matches from Odds API data.

    Extracts home_team, away_team, commence_time from odds response
    and writes to manual_matches.json, preserving manually-entered
    fields (venue, matchweek, referee).

    Args:
        odds_data: Unified odds data from fetch_and_save_odds()

    Returns:
        List of match dicts written to file
    """
    manual_path = DATA_DIR / "upcoming" / "manual_matches.json"

    # Load existing manual matches to preserve extra fields
    existing_matches = {}
    matchweek = 0
    season = ""
    if manual_path.exists():
        try:
            with open(manual_path) as f:
                manual_data = json.load(f)
            for m in manual_data.get("matches", []):
                key = f"{m.get('home_team', '')}_{m.get('away_team', '')}"
                existing_matches[key] = m
            matchweek = manual_data.get("matchweek", 0)
            season = manual_data.get("season", "")
        except Exception as e:
            log.warning(f"Failed to load manual fixtures data: {e}")

    synced_matches = []
    for match_key, data in odds_data.items():
        home = data.get("home_team", "")
        away = data.get("away_team", "")
        if not home or not away:
            continue

        key = f"{home}_{away}"

        # Parse commence_time
        commence = data.get("commence_time", "")
        match_date = ""
        match_time = ""
        if commence:
            try:
                dt_utc = datetime.fromisoformat(commence.replace("Z", "+00:00"))
                # Convert UTC to Miami (America/New_York) time
                dt_miami = dt_utc.astimezone(ZoneInfo("America/New_York"))
                match_date = dt_miami.strftime("%Y-%m-%d")
                match_time = dt_miami.strftime("%H:%M")
            except Exception as e:
                log.debug(f"Failed to parse commence_time: {e}")

        # Merge with existing data (preserve venue, matchweek, etc.)
        if key in existing_matches:
            match = existing_matches[key].copy()
            if match.get("venue") == f"{home} Stadium":  # the old template, never a ground
                match["venue"] = ground_label(home) or ""
            if match_date:
                match["date"] = match_date
            if match_time:
                match["time"] = match_time
            if commence:
                match["commence_time"] = commence
        else:
            match = {
                "home_team": home,
                "away_team": away,
                "date": match_date,
                "time": match_time,
                "commence_time": commence,
                "venue": ground_label(home) or "",
                "matchweek": matchweek,
            }

        synced_matches.append(match)

    if not synced_matches:
        log.info("No matches to sync from odds data")
        return []

    now = now_local()
    output = {
        "matches": synced_matches,
        "matchweek": matchweek,
        "season": season or f"{now.year - 1}-{str(now.year)[2:]}",
        "updated_at": now_utc().isoformat(),
        "source": "synced_from_odds_api",
    }

    atomic_write_json(manual_path, output, indent=2)

    log.info(f"Synced {len(synced_matches)} matches from Odds API")
    return synced_matches


def print_odds_summary(odds_data: Dict[str, Dict]):
    """Print a summary of fetched odds."""
    print("\n" + "=" * 80)
    print(" MULTI-MARKET ODDS - SERIE A")
    print("=" * 80)

    if not odds_data:
        print("\n  No odds data available")
        return

    # Usage stats
    usage = get_usage_summary()
    print(f"\n  API Credits: {usage.get('api_remaining', '?')} remaining")
    print(f"  Today's usage: {usage['daily_used']}/{usage['daily_limit']}")

    print(f"\n  Matches with odds: {len(odds_data)}")

    # 1X2 Summary
    print(f"\n  {'='*70}")
    print(f"  1X2 ODDS (Match Winner)")
    print(f"  {'='*70}")
    print(f"  {'Match':<30} {'Home':>7} {'Draw':>7} {'Away':>7} {'Bookies':>8}")
    print("  " + "-" * 65)

    for match, data in odds_data.items():
        if data.get("h2h"):
            h2h = data["h2h"]
            print(f"  {match:<30} {h2h['home']:>7.2f} {h2h['draw']:>7.2f} "
                  f"{h2h['away']:>7.2f} {h2h['bookmakers_count']:>8}")

    # Over/Under Summary
    totals_count = sum(1 for d in odds_data.values() if d.get("totals"))
    if totals_count > 0:
        print(f"\n  {'='*70}")
        print(f"  OVER/UNDER ODDS (Totals)")
        print(f"  {'='*70}")
        print(f"  {'Match':<30} {'Line':>6} {'Over':>7} {'Under':>7}")
        print("  " + "-" * 55)

        for match, data in odds_data.items():
            if data.get("totals"):
                for total in data["totals"]:
                    if total["line"] == 2.5:  # Show main line
                        print(f"  {match:<30} {total['line']:>6.1f} "
                              f"{total['over']:>7.2f} {total['under']:>7.2f}")

    # Spreads Summary
    spreads_count = sum(1 for d in odds_data.values() if d.get("spreads"))
    if spreads_count > 0:
        print(f"\n  {'='*70}")
        print(f"  POINT SPREAD ODDS (Handicap)")
        print(f"  {'='*70}")
        print(f"  {'Match':<30} {'Home HC':>8} {'Odds':>7} {'Away HC':>8} {'Odds':>7}")
        print("  " + "-" * 65)

        for match, data in odds_data.items():
            if data.get("spreads"):
                for spread in data["spreads"][:1]:  # Show first line only
                    print(f"  {match:<30} {spread['home_handicap']:>+8.1f} "
                          f"{spread['home_odds']:>7.2f} {spread['away_handicap']:>+8.1f} "
                          f"{spread['away_odds']:>7.2f}")


def show_usage_dashboard():
    """Display API usage dashboard."""
    usage = _load_usage()
    summary = get_usage_summary()

    print("\n" + "=" * 60)
    print(" API USAGE DASHBOARD")
    print("=" * 60)

    print(f"\n  Plan: {MONTHLY_LIMIT:,} credits/month (profile: {ODDS_PROFILE})")
    print(f"  Stops: soft below {SOFT_STOP_REMAINING}, hard below {HARD_STOP_REMAINING}")
    print(f"  Daily guide: {DAILY_LIMIT} credits")

    print(f"\n  TODAY:")
    print(f"    Used: {summary['daily_used']}")
    print(f"    Remaining: {summary['daily_remaining']}")

    print(f"\n  THIS MONTH:")
    print(f"    Used: {summary['monthly_used']}")
    print(f"    Limit: {summary['monthly_limit']}")

    print(f"\n  API CREDITS:")
    print(f"    Remaining: {summary.get('api_remaining', 'Unknown')}")
    print(f"    Last call: {summary.get('last_call', 'Never')}")

    # Show recent history
    if usage.get("history"):
        print(f"\n  RECENT CALLS (last 5):")
        for entry in usage["history"][-5:]:
            print(f"    {entry['timestamp']}: +{entry['credits_used']} (remaining: {entry.get('remaining', '?')})")


# =============================================================================
# SNAPSHOT MODE (no cache, saves timestamped snapshot)
# =============================================================================

def _events_listing(league: str = "serie_a") -> List[Dict] | None:
    """The FREE /events listing, or None when it could not be read (no key, no
    requests library, an HTTP error, the network). An empty list is the API
    saying it lists no event; None is not knowing."""
    sport_key = _resolve_sport_key(league)
    if not check_api_key() or not HAS_REQUESTS:
        return None

    url = f"{API_BASE_URL}/sports/{sport_key}/events"
    try:
        resp = requests.get(url, params={"apiKey": API_KEY}, timeout=15)
        resp.raise_for_status()
        events = resp.json() or []
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 401:
            log.warning("list_upcoming_events: 401 — quota exhausted or key dead")
        else:
            log.warning("list_upcoming_events: HTTP %s", e.response.status_code)
        return None
    except Exception as e:
        log.warning("list_upcoming_events failed for %s: %s", league, e)
        return None

    # /events is billed at 0 credits; still log for visibility.
    _billed, remaining = _track_response(resp, 0, f"events_list_{sport_key}")
    log.info("list_upcoming_events(%s): %d events, remaining=%s",
             league, len(events), remaining if remaining is not None else "?")
    return events


def list_upcoming_events(league: str = "serie_a") -> List[Dict]:
    """List upcoming events for a league via the FREE /events endpoint.

    The Odds API bills /events at 0 credits. This is our authoritative, always-current
    source for upcoming fixtures + kickoff times across any supported league (including
    EPL, which isn't maintained in manual_matches.json).

    Returns a list of dicts with keys: id, sport_key, commence_time (ISO8601 UTC),
    home_team, away_team. Empty list on any failure (_events_listing tells a
    failure from an empty answer, for the caller that must not guess).

    The circuit breaker is bypassed for this call (it's free), but we still honor
    HTTP errors — if the API key is dead, we return [] and log.
    """
    return _events_listing(league) or []


def fetch_snapshot(league: str = "serie_a") -> Dict[str, Dict]:
    """Fetch bulk h2h+totals+spreads without cache and save a timestamped snapshot.

    This is designed for high-frequency scheduled calls (every 10-15 min).
    Bills len(MARKETS) credits per call: h2h, totals and spreads are one request
    each, one market x one region. Off on the lean profile (returns {} without
    a request).

    Args:
        league: League identifier (default: "serie_a").
                Valid values: serie_a, premier_league, la_liga, bundesliga, ligue_1

    Returns:
        Unified odds data dict.
    """
    if lean_blocks("odds snapshot"):
        return {}

    log.info("=== SNAPSHOT MODE (no cache) ===")

    usage = get_usage_summary()
    log.info(f"API Usage: {usage['daily_used']}/{usage['daily_limit']} today, "
             f"{usage['monthly_used']}/{usage['monthly_limit']} this month")

    # Fetch all core markets without cache
    raw_data = {}
    for market in MARKETS.keys():
        data = fetch_market_odds(market, use_cache=False, league=league)
        if data:
            raw_data[market] = data
        time.sleep(0.3)

    if not raw_data:
        log.warning("Snapshot: no data received")
        return {}

    # Process
    unified_data = process_all_markets(raw_data)
    if not unified_data:
        log.warning("Snapshot: no matches processed")
        return {}

    log.info(f"Snapshot: {len(unified_data)} matches with odds")

    # Save standard odds files (league-aware)
    save_odds(unified_data, league=league)

    # Save timestamped snapshot via odds_tracker
    try:
        from scripts.data.odds_tracker import save_snapshot as save_ts_snapshot
        save_ts_snapshot()  # reads the odds just saved (save_snapshot has no odds_data= argument)
    except Exception as e:
        log.warning(f"Snapshot: failed to save timestamped snapshot: {e}")

    return unified_data


def fetch_tagged_snapshot(
    league: str = "serie_a",
    include_extra_markets: bool = False,
    critical: bool = False,
    tag: str = "",
) -> Dict[str, Dict]:
    """Match-clock-aware snapshot. Called by scheduler stages (T-72h, T-24h, T-5min…).

    Args:
        league: league identifier, must be in ACTIVE_LEAGUES (see config/leagues.py).
        include_extra_markets: if True, also fetches per-event markets (btts,
            double_chance, team_totals, alt_totals, dnb, alt_spreads). Costs
            (# per-event markets) credits × (# events) at eu-only.
        critical: if True, this is the closing-line capture: it runs while the
            allowance can pay for it (see check_quota_budget).
        tag: short label stored in usage history + snapshot filename (e.g. "T72h").

    Returns:
        Unified odds data dict (same shape as fetch_snapshot).

    On the lean profile only the critical (closing) stage exists: it is the slot
    capture — bulk h2h+totals plus alternate_totals for the events kicking off
    inside LEAN_CLOSING_SLOT_MINUTES. Every other tag returns {} without a request.
    """
    from config.leagues import ACTIVE_LEAGUES
    if league not in ACTIVE_LEAGUES:
        log.info("fetch_tagged_snapshot: %s is not in ACTIVE_LEAGUES; skipping", league)
        return {}

    if is_lean():
        if not critical:
            lean_blocks(f"odds snapshot [{tag or 'ad-hoc'}]")
            return {}
        unified, _problem = capture_slot(league, within_minutes=_plan.LEAN_CLOSING_SLOT_MINUTES,
                                         purpose=f"closing[{tag or 'ad-hoc'}]", critical=True)
        return unified

    ok, msg = check_quota_budget(critical=critical, cost=len(MARKETS) * len(REGIONS.split(",")))
    if not ok:
        log.warning("fetch_tagged_snapshot[%s/%s]: quota breaker blocked — %s",
                    league, tag or "?", msg)
        return {}

    log.info("=== SNAPSHOT [%s] league=%s extra=%s critical=%s ===",
             tag or "ad-hoc", league, include_extra_markets, critical)

    raw_data: Dict[str, list] = {}
    for market in MARKETS.keys():
        data = fetch_market_odds(market, use_cache=False, league=league, critical=critical)
        if data:
            raw_data[market] = data
        time.sleep(0.3)

    if not raw_data:
        log.warning("Snapshot[%s]: no core data received", tag or "?")
        return {}

    unified_data = process_all_markets(raw_data)
    if not unified_data:
        return {}

    if include_extra_markets:
        try:
            extra = fetch_extra_markets_per_event(use_cache=False, league=league)
            if extra:
                processed_extra = process_extra_markets(extra)
                for match_key, ex in processed_extra.items():
                    if match_key in unified_data:
                        for market_key, market_data in ex.items():
                            if market_key not in ("home_team", "away_team", "commence_time"):
                                unified_data[match_key].setdefault("extra", {})[market_key] = market_data
        except Exception as e:
            log.warning("Snapshot[%s]: extra markets fetch failed: %s", tag or "?", e)

    log.info("Snapshot[%s]: %d matches for %s", tag or "ad-hoc", len(unified_data), league)

    save_odds(unified_data, league=league)

    try:
        from scripts.data.odds_tracker import save_snapshot as save_ts_snapshot
        # signature is save_snapshot(odds=None); the old odds_data=/tag=
        # kwargs raised TypeError on BOTH attempts, so tagged runs (incl.
        # the T-5m closing snapshot) never saved a tracker snapshot at all
        # (caught live 2026-09-04 14:41, Genoa-Como).
        save_ts_snapshot()
    except Exception as e:
        log.warning("Snapshot[%s]: tracker save failed: %s", tag or "?", e)

    return unified_data


def discover_kickoffs_via_events() -> List[Dict]:
    """Aggregate upcoming fixtures across ACTIVE_LEAGUES via the free /events endpoint.

    This is the scheduler's authoritative fixture discovery for leagues not
    maintained in manual_matches.json (primarily EPL). Costs 0 credits.

    Returns a list of dicts with keys: match (Home vs Away), home_team, away_team,
    kickoff_utc (datetime), league, source ("odds_api_events").
    """
    from config.leagues import ACTIVE_LEAGUES
    out: List[Dict] = []
    for league in ACTIVE_LEAGUES:
        try:
            events = list_upcoming_events(league)
        except Exception as e:
            log.warning("discover_kickoffs_via_events[%s]: %s", league, e)
            continue
        for ev in events:
            home = ev.get("home_team", "")
            away = ev.get("away_team", "")
            ct = ev.get("commence_time", "")
            if not (home and away and ct):
                continue
            try:
                kickoff_utc = datetime.fromisoformat(ct.replace("Z", "+00:00"))
                if kickoff_utc.tzinfo is None:
                    kickoff_utc = kickoff_utc.replace(tzinfo=UTC)
            except (ValueError, TypeError):
                continue
            # Normalize team names so match_key aligns with the rest of the pipeline.
            home_norm = normalize_team(home) if 'normalize_team' in globals() else home
            away_norm = normalize_team(away) if 'normalize_team' in globals() else away
            out.append({
                "match": f"{home_norm} vs {away_norm}",
                "home_team": home_norm,
                "away_team": away_norm,
                "kickoff_utc": kickoff_utc,
                "league": league,
                "source": "odds_api_events",
                "event_id": ev.get("id", ""),
            })
    return sorted(out, key=lambda x: x["kickoff_utc"])


# =============================================================================
# CLI
# =============================================================================

def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Fetch multi-market betting odds")
    parser.add_argument("--markets", nargs="+", choices=["h2h", "totals", "spreads"],
                       help="Markets to fetch (default: all)")
    parser.add_argument("--no-cache", action="store_true", help="Force fresh API call")
    parser.add_argument("--clear-cache", action="store_true", help="Clear cached data")
    parser.add_argument("--usage", action="store_true", help="Show API usage dashboard")
    parser.add_argument("--sports", action="store_true", help="List available sports")
    args = parser.parse_args()

    if args.clear_cache:
        clear_cache()
        return

    if args.usage:
        show_usage_dashboard()
        return

    if args.sports:
        # Show available sports
        if not check_api_key():
            return
        url = f"{API_BASE_URL}/sports/?apiKey={API_KEY}"
        response = requests.get(url, timeout=30)
        sports = response.json()
        remaining_hdr = response.headers.get("x-requests-remaining")
        remaining = int(remaining_hdr) if remaining_hdr is not None else None
        # /sports/ listing is billed 0 credits by The Odds API
        track_api_call(credits_remaining=remaining, estimated_cost=0, endpoint="sports_list")

        print("\nAvailable Soccer Leagues:")
        for s in sports:
            if s.get("group") == "Soccer":
                print(f"  {s.get('key')}: {s.get('title')}")
        return

    # Fetch odds
    odds_data = fetch_and_save_odds(
        markets=args.markets,
        use_cache=not args.no_cache
    )
    print_odds_summary(odds_data)


if __name__ == "__main__":
    main()
