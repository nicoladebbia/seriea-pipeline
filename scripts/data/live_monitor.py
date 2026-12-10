#!/usr/bin/env python3
"""LIVE MATCH MONITOR — Real-time score + odds tracking during matchday.

Full Odds API profile — two API calls per poll, per league with a match in play:
  1. /scores (daysFrom=1) — live scores                                  2 credits
  2. /odds (h2h,totals,spreads in one call, one region) — live odds      3 credits

Lean Odds API profile — no Odds API call at all: scores come from ESPN's free
scoreboard, there are no in-play prices, and the in-play paper engine says so
(`inplay_note`) instead of pricing. Goal pings ride the ESPN fast tick in both.

Builds a minute-by-minute timeline of how odds shift during live play,
detects early bet settlement, and archives everything for analysis.

Usage:
    python scripts/live_monitor.py --once          # Single poll
    python scripts/live_monitor.py --watch          # Loop every 15 min until no live matches
    python scripts/live_monitor.py --status         # Show current live state
    python scripts/live_monitor.py --history 2026-02-07  # Show archived matchday

Data:
    data/live/YYYY-MM-DD.json   — live snapshots for each matchday
    data/live/bet_tracker.json  — active bet tracking with early settlement
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.leagues import ACTIVE_LEAGUES, infer_league
from config.settings import DATA_DIR, atomic_write_json, env_value
from config.team_names import normalize_team
from scripts.utils import service_code

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────

API_BASE = "https://api.the-odds-api.com/v4"
SPORT_KEY = "soccer_italy_serie_a"  # legacy default; prefer SPORT_KEYS_BY_LEAGUE
POLL_INTERVAL_SECONDS = 15 * 60  # 15 minutes

LIVE_DIR = DATA_DIR / "live"

# Sharp bookmakers we want to track individually
SHARP_BOOKS = {"pinnacle", "betfair_ex_eu", "matchbook", "betcris"}

# ─── API Layer ────────────────────────────────────────────────────────────────

from config.api_keys import get_odds_api_key
from scripts.data.odds_fetcher import (
    LIVE_SCORES_COST,
    MARKETS,
    ODDS_API_LEAGUE_KEYS,
    REGIONS,
    _track_response,
    is_lean,
)

def sport_keys_for(leagues: List[str]) -> Dict[str, str]:
    """league -> Odds API sport key for the leagues given, in their order."""
    return {league: ODDS_API_LEAGUE_KEYS[league] for league in leagues if league in ODDS_API_LEAGUE_KEYS}


# The leagues the live monitor follows: the ACTIVE ones, nothing else. This was a
# literal pair until 2026-12, so a league taken out of ACTIVE_LEAGUES kept being
# polled (and billed) here.
SPORT_KEYS_BY_LEAGUE = sport_keys_for(ACTIVE_LEAGUES)

LEAN_LIVE_NOTE = "no live prices on the lean Odds API profile"
_LIVE_ODDS_MARKETS = ",".join(MARKETS)
# What a live poll bills per league with a match in play (markets x regions).
LIVE_ODDS_COST = len(MARKETS) * len(REGIONS.split(","))


def fetch_live_scores(api_key: str, sport_key: str = SPORT_KEY) -> List[Dict]:
    """Call /scores endpoint. Returns list of events with scores.

    Cost: LIVE_SCORES_COST credits (2: the call carries daysFrom). Per league.
    """
    url = f"{API_BASE}/sports/{sport_key}/scores/"
    params = {"apiKey": api_key, "daysFrom": 1}

    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    _track_response(resp, LIVE_SCORES_COST, f"live_monitor:{sport_key}:scores")

    return resp.json()


def fetch_live_odds(api_key: str, sport_key: str = SPORT_KEY) -> List[Dict]:
    """Call /odds endpoint for h2h,totals,spreads markets, one region.

    One request for the three markets; the API bills markets x regions, so
    LIVE_ODDS_COST credits (3), not 1. Per league.
    """
    url = f"{API_BASE}/sports/{sport_key}/odds/"
    params = {
        "apiKey": api_key,
        "regions": REGIONS,
        "markets": _LIVE_ODDS_MARKETS,
        "oddsFormat": "decimal",
    }

    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    _track_response(resp, LIVE_ODDS_COST, f"live_monitor:{sport_key}:odds")

    return resp.json()


def espn_scores_all_leagues(now: datetime) -> Tuple[List[Dict], bool]:
    """Today's scores for the active leagues from ESPN's free scoreboard, in the
    /scores shape poll_once reads. Returns (events, answered): `answered` is
    False when ESPN gave no scoreboard at all, so the caller can fall back."""
    from scripts.data import live_espn

    out: List[Dict] = []
    answered = False
    for league in SPORT_KEYS_BY_LEAGUE:
        events = live_espn.scores_events(league, now.strftime("%Y%m%d"))
        if events is None:
            continue
        answered = True
        out.extend(events)
    return out, answered


def _leagues_with_active_matches(window_min: int = 180) -> set[str]:
    """Return set of leagues with a match in (kickoff - 30min, kickoff + 180min).

    Used to skip API calls for leagues that have no relevant matches.
    Reads fixtures_*.json (cheap, local).
    """
    import json as _json
    from datetime import datetime

    # Season is DERIVED via the one existing helper — a "fixtures_2025_2026"
    # literal here is exactly the annual-fuse trap CLAUDE.md documents (this
    # was its 4th instance: frozen last-season files meant "active leagues:
    # none" on every matchday since the 2026-08-01 rollover, so live scores
    # were silently dead all season).
    from scripts.utils.match_timing import _sofascore_fixture_files
    active = set()
    now_ts = datetime.now(UTC).timestamp()
    for p, league in _sofascore_fixture_files():
        if league not in SPORT_KEYS_BY_LEAGUE or not p.exists():
            continue
        try:
            fixtures = _json.loads(p.read_text())
        except Exception:
            continue
        if not isinstance(fixtures, list):
            continue
        for fx in fixtures:
            ts = fx.get("startTimestamp")
            if not ts:
                continue
            elapsed_min = (now_ts - ts) / 60
            if -30 <= elapsed_min <= window_min:
                active.add(league)
                break
    return active


def fetch_live_scores_all_leagues(api_key: str, leagues: set[str] | None = None) -> List[Dict]:
    """Pull /scores for the active leagues. If `leagues` is None, only call
    leagues that actually have a match in the live window — saves credits when
    one league has no matches today.

    Cost: LIVE_SCORES_COST credits per league called.
    """
    target = leagues if leagues is not None else _leagues_with_active_matches()
    if not target:
        # No live matches anywhere — skip entirely
        return []
    out: List[Dict] = []
    for league in target:
        sport_key = SPORT_KEYS_BY_LEAGUE.get(league)
        if not sport_key:
            continue
        try:
            league_scores = fetch_live_scores(api_key, sport_key=sport_key)
            for ev in league_scores:
                ev["_league"] = league
                ev["_sport_key"] = sport_key
            out.extend(league_scores)
        except Exception as e:
            log.warning("fetch_live_scores(%s) failed: %s", league, e)
    return out


def fetch_live_odds_all_leagues(api_key: str, leagues: set[str] | None = None) -> List[Dict]:
    """Pull /odds for active leagues only. Cost: LIVE_ODDS_COST credits per league called."""
    target = leagues if leagues is not None else _leagues_with_active_matches()
    if not target:
        return []
    out: List[Dict] = []
    for league in target:
        sport_key = SPORT_KEYS_BY_LEAGUE.get(league)
        if not sport_key:
            continue
        try:
            league_odds = fetch_live_odds(api_key, sport_key=sport_key)
            for ev in league_odds:
                ev["_league"] = league
                ev["_sport_key"] = sport_key
            out.extend(league_odds)
        except Exception as e:
            log.warning("fetch_live_odds(%s) failed: %s", league, e)
    return out


# ─── Match State Logic ────────────────────────────────────────────────────────

def estimate_match_minute(commence_iso: str, now: datetime = None) -> int | None:
    """Estimate current match minute from commence_time.

    Returns None if match hasn't started. Accounts for ~15 min half-time.
    """
    if now is None:
        now = datetime.now(UTC)
    try:
        ct = datetime.fromisoformat(commence_iso.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None

    elapsed_seconds = (now - ct).total_seconds()
    if elapsed_seconds < 0:
        return None

    elapsed_minutes = elapsed_seconds / 60

    # Simple model: 0-45 = first half, 45-60 = half-time, 60-105 = second half
    if elapsed_minutes <= 47:
        return min(int(elapsed_minutes), 45)
    elif elapsed_minutes <= 62:
        return 45  # half-time
    else:
        second_half_min = elapsed_minutes - 62  # ~15 min HT gap
        return min(45 + int(second_half_min), 90)


def classify_match_status(commence_iso: str, completed: bool, scores) -> str:
    """Classify: pre_match, first_half, half_time, second_half, completed."""
    if completed:
        return "completed"

    minute = estimate_match_minute(commence_iso)
    if minute is None:
        return "pre_match"
    if minute <= 0:
        return "pre_match"
    if minute < 45:
        return "first_half"
    if minute == 45:
        # Could be end of first half or start of second
        now = datetime.now(UTC)
        try:
            ct = datetime.fromisoformat(commence_iso.replace("Z", "+00:00"))
            elapsed = (now - ct).total_seconds() / 60
            if elapsed < 50:
                return "first_half"
            elif elapsed < 62:
                return "half_time"
            else:
                return "second_half"
        except Exception:
            return "half_time"
    return "second_half"


# ─── Early Settlement Detection ───────────────────────────────────────────────

def check_bet_settlement(
    bet: Dict,
    home_score: int,
    away_score: int,
    minute: int | None,
    completed: bool,
) -> str | None:
    """Check if a bet outcome is decided.

    Understands the REAL journal shapes (market 'O/U 2.5' / '1X2' / 'DC' /
    'DNB' / 'BTTS' / 'AH 0.25' / 'spreads'; selections 'Over 2.5', 'Home',
    '1X (Home or Draw)', 'BTTS No', 'DNB Home', 'Away -0.2', ...).

    Returns: won / lost / push / half_won / half_lost /
    virtually_won / virtually_lost, or None if still open.
    """
    try:
        from scripts.betting.live_bet_context import (
            _normalize_market,
            _sel_side,
            resolve_bet_line,
        )
    except ImportError:
        return None

    market = bet.get("market", "")
    selection = bet.get("selection", "")
    norm = _normalize_market(market)
    sel_l = selection.lower()
    total_goals = home_score + away_score

    if norm == "totals":
        line = resolve_bet_line(market, selection)
        if line is None:
            return None
        floor_line = int(line)
        frac = int(round((line - floor_line) * 100))  # 0 / 25 / 50 / 75

        if "over" in sel_l:
            if frac == 75 and total_goals == floor_line + 1:
                return "half_won" if completed else None
            if total_goals > line:
                return "won" if completed else "virtually_won"
            if completed:
                if frac == 0 and total_goals == floor_line:
                    return "push"
                if frac == 25 and total_goals == floor_line:
                    return "half_lost"
                return "lost"
            # Can't lose OVER until FT — but ≥85' needing 3+ is virtually lost
            if minute and minute >= 85 and (floor_line + 1 - total_goals) >= 3:
                return "virtually_lost"
            return None

        if "under" in sel_l:
            if frac == 75 and total_goals == floor_line + 1:
                return "half_lost" if completed else None
            if total_goals > line:
                return "lost" if completed else "virtually_lost"
            if completed:
                if frac == 0 and total_goals == floor_line:
                    return "push"
                if frac == 25 and total_goals == floor_line:
                    return "half_won"
                return "won"
            return None
        return None

    if norm == "h2h":
        side = _sel_side(selection)
        if side == "home":
            if completed:
                return "won" if home_score > away_score else "lost"
            if minute and minute >= 80 and home_score > away_score + 1:
                return "virtually_won"
            if minute and minute >= 80 and away_score > home_score + 1:
                return "virtually_lost"
            return None
        if side == "away":
            if completed:
                return "won" if away_score > home_score else "lost"
            if minute and minute >= 80 and away_score > home_score + 1:
                return "virtually_won"
            if minute and minute >= 80 and home_score > away_score + 1:
                return "virtually_lost"
            return None
        if side == "draw":
            if completed:
                return "won" if home_score == away_score else "lost"
            return None
        return None

    if norm == "double_chance":
        tok = next((t for t in re.findall(r"[A-Z0-9]+", selection.upper())
                    if t in ("1X", "X2", "12")), "")
        if not tok or not completed:
            return None
        if tok == "1X":
            return "won" if home_score >= away_score else "lost"
        if tok == "X2":
            return "won" if away_score >= home_score else "lost"
        return "won" if home_score != away_score else "lost"

    if norm == "draw_no_bet":
        side = _sel_side(selection)
        if side not in ("home", "away") or not completed:
            return None
        lead = (home_score - away_score) if side == "home" else (away_score - home_score)
        if lead > 0:
            return "won"
        if lead == 0:
            return "push"
        return "lost"

    if norm == "btts":
        toks = re.findall(r"[a-z]+", sel_l)
        both_scored = home_score > 0 and away_score > 0
        if "yes" in toks:
            if both_scored:
                return "won" if completed else "virtually_won"
            return "lost" if completed else None
        if "no" in toks:
            if both_scored:
                return "lost" if completed else "virtually_lost"
            return "won" if completed else None
        return None

    if norm == "spreads":
        line = resolve_bet_line(market, selection)
        if line is None or not completed:
            return None
        side = _sel_side(selection) or "home"
        if side == "home":
            adjusted = home_score + line - away_score
        else:
            adjusted = away_score + line - home_score
        adjusted = round(adjusted, 2)
        if adjusted >= 0.5:
            return "won"
        if abs(adjusted - 0.25) < 0.01:
            return "half_won"
        if adjusted == 0:
            return "push"
        if abs(adjusted + 0.25) < 0.01:
            return "half_lost"
        return "lost"

    return None


# ─── Data Persistence ─────────────────────────────────────────────────────────

def _matchday_path(date_str: str = None) -> Path:
    if date_str is None:
        date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    return LIVE_DIR / f"{date_str}.json"


def load_matchday(date_str: str = None) -> Dict:
    path = _matchday_path(date_str)
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {
        "date": date_str or datetime.now(UTC).strftime("%Y-%m-%d"),
        "polls": 0,
        "api_calls": 0,
        "matches": {},
        "bet_tracking": [],
    }


def save_matchday(data: Dict):
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = _matchday_path(data["date"])
    atomic_write_json(path, data, indent=2)


def _load_active_bets() -> List[Dict]:
    """The journal's open bets. A superseded row is not one (withdrawn before
    kickoff, no stake, never settled): the cards and /live "Your Bets" read
    the same rows the ledger will settle."""
    try:
        from scripts.betting.bet_journal import get_pending_bets
        return get_pending_bets(include_superseded=False)
    except Exception as e:
        log.warning("Failed to load pending bets from journal: %s", e)
        return []


def _journal_bets_of_record() -> List[Dict]:
    """Every journal bet a tracked row may stand on: open, or settled (a row
    stays on /live after the settlement job has graded the bet it follows).

    Raises JournalUnreadable for a journal that cannot be parsed. The plain
    readers answer "no bets" for one, and the cut below took that as "no row
    has a bet behind it": the first version dropped every row on /live, with
    the minute and the score each bet was decided at, at the first poll after
    a damaged write (its test stubbed a reader that raised; the real one
    never did)."""
    from scripts.betting.bet_journal import get_pending_bets, get_settled_bets

    return get_pending_bets(include_superseded=False, strict=True) + get_settled_bets(strict=True)


def _drop_rows_of_other_fixtures(matchday: Dict, norm_map: Dict, fuzzy_key, on_this_fixture) -> int:
    """Keep in ``bet_tracking`` only the rows a journal bet ON THIS FIXTURE
    stands behind (open, or settled since kickoff).

    The list was append-only: a row written for last season's bet on the same
    two clubs (the weekend of 5-6 December 2026: three matches) stayed on
    /live, in the chat's live answer and on Telegram /live for the rest of the
    day, whatever the loop learnt afterwards, and so did the row of a bet the
    engine withdrew before kickoff. A journal that cannot be read drops
    nothing: the rows on file are the last thing known.
    """
    rows = matchday.get("bet_tracking") or []
    if not rows:
        return 0
    try:
        journal_rows = _journal_bets_of_record()
    except (OSError, ValueError) as exc:  # JournalUnreadable is a ValueError: not "no bets"
        log.warning("Bet tracking left as it is: %s", exc)
        return 0
    backed = set()
    for bet in journal_rows:
        mk = norm_map.get(fuzzy_key(bet.get("match", "")))
        if mk and on_this_fixture(bet, mk, _fixture_day(matchday["matches"][mk])):
            backed.add((mk, bet.get("market", ""), bet.get("selection", "")))
    kept = [
        row for row in rows
        if (norm_map.get(fuzzy_key(row.get("match", ""))), row.get("market", ""), row.get("selection", "")) in backed
    ]
    dropped = len(rows) - len(kept)
    if dropped:
        log.info("Bet tracking: %d row(s) dropped, no bet of this fixture behind them", dropped)
        matchday["bet_tracking"] = kept
    return dropped


def _pre_match_key(home: str, away: str) -> str:
    """odds_full.json and the odds snapshots key matches by NORMALISED names
    ("Roma vs Atalanta"); the live monitor keys by the raw Odds API names
    ("AS Roma vs Atalanta BC"). Until 2026-09-05 the lookup used the raw key
    and never matched, so pre_match_odds was {} on every match ever tracked."""
    return f"{normalize_team(home)} vs {normalize_team(away)}"


def _closing_line_from_snapshots(home: str, away: str, commence: str) -> Dict:
    """The last h2h price written to data/odds_snapshots/odds_*.json BEFORE
    kickoff. odds_full.json rolls over to the next fixtures as soon as a match
    starts, so a match first seen in-play has no pre-match row there; the
    snapshot store still has its closing line. Snapshot timestamps are naive
    LOCAL time; commence_time is UTC."""
    try:
        kick = datetime.fromisoformat(commence.replace("Z", "+00:00"))
        if kick.tzinfo is None:
            kick = kick.replace(tzinfo=UTC)
    except (TypeError, ValueError, AttributeError):
        return {}
    key = _pre_match_key(home, away)
    snap_dir = DATA_DIR / "odds_snapshots"
    if not snap_dir.exists():
        return {}
    days = {(kick - timedelta(days=d)).astimezone().strftime("%Y%m%d") for d in (0, 1)}
    best: Tuple[datetime, Dict, str] | None = None
    for path in snap_dir.glob("odds_*.json"):
        if path.stem.split("_")[1] not in days:
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            ts = datetime.fromisoformat(data.get("timestamp", "")).astimezone()
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if ts >= kick:
            continue
        row = (data.get("matches") or {}).get(key)
        if not row or row.get("home") is None:
            continue
        if best is None or ts > best[0]:
            best = (ts, row, path.name)
    if best is None:
        return {}
    ts, row, name = best
    return {"home": row.get("home"), "draw": row.get("draw"), "away": row.get("away"),
            "source": "closing_snapshot", "snapshot": name, "snapshot_at": ts.isoformat()}


def _pre_match_odds_for(pre_map: Dict[str, Dict], home: str, away: str, commence: str) -> Dict:
    """odds_full row (normalised key) else the closing snapshot line, else {}."""
    entry = pre_map.get(_pre_match_key(home, away)) or pre_map.get(f"{home} vs {away}")
    if entry and entry.get("home") is not None:
        return entry
    closing = _closing_line_from_snapshots(home, away, commence)
    if closing and entry:
        return {**entry, **closing}
    return closing or entry or {}


def _load_pre_match_odds() -> Dict[str, Dict]:
    """Load pre-match odds from odds_full.json for baseline comparison.

    Returns dict keyed by the NORMALISED match_key ("Roma vs Atalanta") with
    h2h, totals, and spreads baselines. Resolve through _pre_match_odds_for.
    """
    # Both leagues: the EPL file is the same shape under its own name.
    matches: Dict[str, Dict] = {}
    for fname in ("odds_full.json", "odds_full_premier_league.json"):
        path = DATA_DIR / "upcoming" / fname
        if not path.exists():
            continue
        try:
            with open(path) as f:
                matches.update(json.load(f).get("matches", {}))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("pre-match odds: could not read %s: %s", fname, exc)
    if not matches:
        return {}
    try:
        result = {}
        for mk, md in matches.items():
            entry = {}
            # H2H baseline
            h2h = md.get("h2h", {})
            if h2h:
                entry["home"] = h2h.get("home")
                entry["draw"] = h2h.get("draw")
                entry["away"] = h2h.get("away")

            # Totals baseline — find the 2.5 line (most common)
            totals_list = md.get("totals", [])
            if totals_list:
                for t in totals_list:
                    line = t.get("line")
                    if line == 2.5 or str(line) == "2.5":
                        entry["totals"] = {
                            "line": 2.5,
                            "over": t.get("avg_over") or t.get("over"),
                            "under": t.get("avg_under") or t.get("under"),
                        }
                        break
                # Fallback: use the first available line
                if "totals" not in entry and totals_list:
                    t = totals_list[0]
                    entry["totals"] = {
                        "line": t.get("line"),
                        "over": t.get("avg_over") or t.get("over"),
                        "under": t.get("avg_under") or t.get("under"),
                    }

            # Spreads baseline — use the primary (first) line
            spreads_list = md.get("spreads", [])
            if spreads_list:
                s = spreads_list[0]
                entry["spreads"] = {
                    "home_line": s.get("home_point") or s.get("line"),
                    "home_price": s.get("avg_home") or s.get("home"),
                    "away_line": s.get("away_point") or (-(s.get("home_point") or s.get("line", 0)) if s.get("home_point") or s.get("line") else None),
                    "away_price": s.get("avg_away") or s.get("away"),
                }

            if entry:
                result[mk] = entry
        return result
    except Exception:
        return {}


# --- Football-Data.org Backup Score Source -----------------------------------

# Import canonical football-data.org team normalization
from scraper.footballdata_lineups import _normalize_fd_team  # noqa: E402


def _get_footballdata_key() -> str:
    """FOOTBALLDATA_KEY from the environment, else from the .env file as it stands now
    (`config.settings.env_value`: the one rule, never the file in a test)."""
    return env_value("FOOTBALLDATA_KEY")


def _fetch_footballdata_scores() -> Dict[str, Dict]:
    """Backup score source from Football-Data.org (free, 10 req/min).

    Returns dict keyed by 'HomeTeam vs AwayTeam' (canonical names) with:
      {home_score: int, away_score: int, status: str, minute: int|None,
       home_team: str, away_team: str}
    """
    fd_key = _get_footballdata_key()
    if not fd_key:
        return {}

    if not HAS_REQUESTS:
        log.warning("football-data.org backup: requests library not available")
        return {}

    today = datetime.now(UTC).strftime("%Y-%m-%d")
    url = "https://api.football-data.org/v4/competitions/SA/matches"
    params = {
        "status": "LIVE,IN_PLAY,PAUSED,FINISHED",
        "dateFrom": today,
        "dateTo": today,
    }
    headers = {"X-Auth-Token": fd_key}

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        if resp.status_code == 429:
            log.warning("football-data.org: rate limit hit")
            return {}
        if resp.status_code == 403:
            log.warning("football-data.org: forbidden (check API key)")
            return {}
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.SSLError as e:
        log.warning("football-data.org: SSL error: %s", e)
        return {}
    except Exception as e:
        log.warning("football-data.org: request failed: %s", e)
        return {}

    results = {}
    for match in data.get("matches", []):
        home_raw = match.get("homeTeam", {}).get("name", "")
        away_raw = match.get("awayTeam", {}).get("name", "")
        home = _normalize_fd_team(home_raw)
        away = _normalize_fd_team(away_raw)
        if not home or not away:
            continue

        score_data = match.get("score", {})
        full_time = score_data.get("fullTime", {})
        home_score = full_time.get("home")
        away_score = full_time.get("away")

        # Fallback: halftime scores if fulltime not populated yet
        if home_score is None:
            half_time = score_data.get("halfTime", {})
            home_score = half_time.get("home", 0)
            away_score = half_time.get("away", 0)

        home_score = int(home_score) if home_score is not None else 0
        away_score = int(away_score) if away_score is not None else 0

        # Map Football-Data status to our status format
        fd_status = match.get("status", "")
        minute = match.get("minute")  # Football-Data provides this for live matches

        if fd_status == "IN_PLAY":
            if minute is not None and int(minute) > 45:
                status = "second_half"
            else:
                status = "first_half"
        elif fd_status == "PAUSED":
            status = "half_time"
        elif fd_status == "FINISHED":
            status = "completed"
        elif fd_status in ("TIMED", "SCHEDULED"):
            status = "pre_match"
        else:
            status = "first_half"  # safe default for unknown live states

        mk = f"{home} vs {away}"
        results[mk] = {
            "home_score": home_score,
            "away_score": away_score,
            "status": status,
            "minute": int(minute) if minute is not None else None,
            "home_team": home,
            "away_team": away,
        }

    return results


# ─── Live Event Notifications ────────────────────────────────────────────────

def _make_event_key(event: Dict) -> str:
    """Create a unique key for a live event to deduplicate notifications."""
    etype = event.get("type", "")
    minute = event.get("minute", 0)
    player = event.get("player", event.get("player_out", ""))
    return f"{etype}:{minute}:{player}"


def _fixture_day(match_data: Dict | None) -> str | None:
    """A tracked match's kickoff as its entry holds it, for telling this
    meeting of two clubs from last season's (``live_bet_context.on_this_fixture``).
    None when the entry does not say (a score from the backup feed): the bet
    context then takes the match for one of today's."""
    return (match_data or {}).get("commence_time") or None


def _get_bet_context(match_key: str, home_score: int = 0, away_score: int = 0,
                     minute: int = None,
                     player_stats: dict = None, match_day: str | None = None) -> Dict | None:
    """Get bet context for a match, or None if unavailable."""
    try:
        from scripts.betting.live_bet_context import get_match_bet_context
        return get_match_bet_context(match_key, home_score, away_score, minute,
                                     player_stats=player_stats, match_day=match_day)
    except Exception as e:
        log.warning("Failed to get bet context for %s: %s", match_key, e)
        return None


# "all"     — every tracked match, both leagues
# "serie_a" — Serie A always; any other league only when a bet is on it. The
#             default since 2026-09-07: 24 of 64 live cards in the 09-05..09-07
#             window were EPL, a league whose betting is gated, so those cards
#             could not flip a decision. Serie A is the money league and is
#             never silenced.
# "bets"    — only matches carrying a journal bet, any league
GOAL_PING_MODES = ("all", "serie_a", "bets")
GOAL_PING_DEFAULT_MODE = "serie_a"
GOAL_PING_STATE_KEY = "live_goal_pings"
# Leagues that ping unconditionally under "serie_a"
GOAL_PING_ALWAYS_LEAGUES = ("serie_a",)


def _goal_ping_mode() -> str:
    """'all', 'serie_a' or 'bets', from pipeline_state.json (set on /live or
    via /api/live/config)."""
    try:
        from scripts.pipeline.pipeline_state import load_state
        mode = str(load_state().get(GOAL_PING_STATE_KEY) or GOAL_PING_DEFAULT_MODE).lower()
    except Exception:  # noqa: BLE001 - state trouble must not silence goals
        return GOAL_PING_DEFAULT_MODE
    return mode if mode in GOAL_PING_MODES else GOAL_PING_DEFAULT_MODE


def _match_league_key(match_key: str, match_data: Dict | None = None) -> str:
    """Best-effort league key ('serie_a' / 'premier_league' / '') for a live
    match: the stored field first, then team-name inference."""
    explicit = str((match_data or {}).get("league") or "").strip().lower()
    if explicit:
        return explicit.replace(" ", "_")
    home = (match_data or {}).get("home_team") or (
        match_key.split(" vs ")[0].strip() if " vs " in match_key else "")
    away = (match_data or {}).get("away_team") or (
        match_key.split(" vs ")[1].strip() if " vs " in match_key else "")
    if not home:
        return ""
    try:
        return str(infer_league(home, away) or "").lower()
    except Exception:  # noqa: BLE001 - never let league inference silence a goal
        return ""


def live_pings_allowed(mode: str, match_key: str, match_data: Dict | None,
                       has_bets: bool) -> bool:
    """Should live event cards (goal / red / FT) send for this match?

    Fails OPEN: an unknown league under "serie_a" pings. Silencing a real goal
    costs more than one card too many.
    """
    if mode == "all":
        return True
    if has_bets:
        return True
    if mode == "bets":
        return False
    league = _match_league_key(match_key, match_data)
    return (not league) or league in GOAL_PING_ALWAYS_LEAGUES


def _send_live_event_notifications(match_key: str, match_data: Dict,
                                    old_events: List, new_events: List):
    """Compare old vs new feed events and send coaching-style notifications."""
    try:
        from scripts.pipeline.notify import (PRIORITY_URGENT, notify,
                                             notify_goal)
    except Exception:
        return

    # Build set of already-seen event keys
    seen_keys = {_make_event_key(e) for e in old_events}

    home = match_data.get("home_team", match_key.split(" vs ")[0] if " vs " in match_key else match_key)
    away = match_data.get("away_team", match_key.split(" vs ")[1] if " vs " in match_key else "")

    # Derive score from ALL goal events (not from snapshots, which lag behind).
    # The Odds API score can be minutes behind SofaScore events.
    all_events = new_events  # new_events is the full current event list
    h_score = sum(1 for e in all_events if e.get("type") == "goal"
                  and e.get("is_home") is True and e.get("goal_type") != "ownGoal")
    h_score += sum(1 for e in all_events if e.get("type") == "goal"
                   and e.get("is_home") is False and e.get("goal_type") == "ownGoal")
    a_score = sum(1 for e in all_events if e.get("type") == "goal"
                  and e.get("is_home") is False and e.get("goal_type") != "ownGoal")
    a_score += sum(1 for e in all_events if e.get("type") == "goal"
                   and e.get("is_home") is True and e.get("goal_type") == "ownGoal")

    # Fallback to snapshot if no goal events (shouldn't happen, but safe)
    if h_score == 0 and a_score == 0:
        snapshots = match_data.get("snapshots", [])
        if snapshots:
            last_score = snapshots[-1].get("score", [0, 0])
            h_score, a_score = last_score[0], last_score[1]

    # Find new events (not seen before)
    new_goal_events = []
    new_other_events = []
    for event in new_events:
        key = _make_event_key(event)
        if key in seen_keys:
            continue
        if event.get("type") == "goal":
            new_goal_events.append(event)
        else:
            new_other_events.append(event)

    # Get bet context once for all events in this match
    latest_minute = None
    if new_goal_events:
        latest_minute = max(e.get("minute", 0) for e in new_goal_events)
    elif new_other_events:
        latest_minute = max(e.get("minute", 0) for e in new_other_events)
    bet_ctx = _get_bet_context(match_key, h_score, a_score, latest_minute,
                               player_stats=match_data.get("live_player_stats"),
                               match_day=_fixture_day(match_data))

    # Goal/red-card pings: "all" (every tracked match — Nicola's 2026-09-05
    # ask, now that the events arrive via ESPN within seconds) or "bets"
    # (the 2026-08-31 setting: only matches carrying a journal bet).
    _mode = _goal_ping_mode()
    if not live_pings_allowed(_mode, match_key, match_data,
                              bool(bet_ctx and bet_ctx.get("has_bets"))):
        if new_goal_events or new_other_events:
            log.info("Live events on %s suppressed — no bets on this match (goal pings: %s)",
                     match_key, _mode)
        return

    # Send goal notifications (batch multiple into one if needed)
    if len(new_goal_events) > 1 and bet_ctx and bet_ctx.get("has_bets"):
        # Multi-goal batch: combine into single message
        goal_lines = []
        for event in new_goal_events:
            minute = event.get("minute", 0)
            player = event.get("player", "Unknown")
            is_home = event.get("is_home", True)
            team = home if is_home else away
            goal_type = event.get("goal_type", "regular")
            scorer = player
            if goal_type == "ownGoal":
                scorer = f"{player} (OG)"
            elif goal_type == "penalty":
                scorer = f"{player} (pen)"
            goal_lines.append(f"{scorer} ({team}) {minute}'")
        try:
            msg = f"GOALS! {match_key.replace(' vs ', ' ')} {h_score}-{a_score}\n"
            msg += "\n".join(f"  {gl}" for gl in goal_lines)
            if bet_ctx and bet_ctx.get("has_bets"):
                msg += "\n"
                for b in bet_ctx["bets"]:
                    msg += f"\n  \u00b7 {b['selection']}: {b['commentary']}"
            # URGENT stated, not inherited: this branch runs only when there
            # are bets on the match, and priority is what breaks quiet hours.
            notify(msg, title=f"GOALS {h_score}-{a_score}", level="info",
                   category="live", priority=PRIORITY_URGENT)
        except Exception as e:
            log.debug("Batch goal notification failed: %s", e)
    else:
        for event in new_goal_events:
            minute = event.get("minute", 0)
            player = event.get("player", "Unknown")
            is_home = event.get("is_home", True)
            team = home if is_home else away
            goal_type = event.get("goal_type", "regular")
            scorer = player
            if goal_type == "ownGoal":
                scorer = f"{player} (OG)"
            elif goal_type == "penalty":
                scorer = f"{player} (pen)"
            try:
                notify_goal(
                    match_key=match_key,
                    scorer=scorer,
                    team=team,
                    home_score=h_score,
                    away_score=a_score,
                    minute=minute,
                    is_home=is_home,
                    bet_context=bet_ctx,
                )
            except Exception as e:
                log.debug("Goal notification failed: %s", e)

    # Other events (red cards, etc.)
    for event in new_other_events:
        etype = event.get("type", "")
        minute = event.get("minute", 0)
        player = event.get("player", "Unknown")
        is_home = event.get("is_home", True)
        team = home if is_home else away

        if etype == "card":
            card_type = event.get("card_type", "")
            if card_type in ("red", "yellowRed"):
                # Only notify if user has bets on this match
                if bet_ctx and bet_ctx.get("has_bets"):
                    card_label = "Red card" if card_type == "red" else "Second yellow"
                    msg = f"{card_label}: {player} ({team}) {minute}'"
                    msg += f"\nYou have {len(bet_ctx['bets'])} bet(s) on this match \u2014 could shift the game."
                    try:
                        # Bet-gated two lines up \u2014 URGENT stated, not inherited.
                        notify(msg, title=f"RED: {match_key}", level="warning",
                               category="live", priority=PRIORITY_URGENT)
                    except Exception as e:
                        log.debug("Red card notification failed: %s", e)


# ─── Core Poll Logic ──────────────────────────────────────────────────────────

LIVE_STATUSES = ("first_half", "half_time", "second_half")


def _apply_live_data(mk: str, entry: Dict, live_data: Dict, fast: bool = False) -> None:
    """Merge one feed payload into a matchday entry and fire event pings.

    A field is overwritten only when the feed ANSWERED for it this cycle (a
    payload without flags counts as answered): a refused request must not
    blank last good data. Both the fast tick and the slow cycle read ESPN
    (``live_espn``); the Sofascore leg and its precedence rules are gone.
    """
    flags = dict(live_data.get("fetched") or {"events": True, "statistics": True, "player_stats": True})
    source = live_data.get("source", "espn")
    old_events = entry.get("live_events", [])
    new_events = live_data.get("events", []) if flags.get("events") else old_events
    if flags.get("events"):
        entry["live_events"] = new_events
    if flags.get("statistics"):
        entry["live_stats"] = live_data.get("statistics", {})
    if flags.get("player_stats"):
        entry["live_player_stats"] = live_data.get("player_stats", {})
        entry["live_player_source"] = source
    if fast:
        entry["live_fast_at"] = live_data.get("fetched_at", "")
        if live_data.get("score") is not None:
            entry["live_score"] = live_data["score"]
        if live_data.get("clock"):
            entry["live_clock"] = live_data["clock"]
        entry["live_source"] = source
        # The whistle comes from the fast feed too: ESPN says post → the match
        # is completed NOW, not at the next Odds API poll (which only knows the
        # kickoff time and can sit on "2nd half 90'" for ten minutes).
        if live_data.get("state") == "post" and entry.get("status") != "completed":
            entry["status"] = "completed"
            if live_data.get("score") is not None:
                entry["final_score"] = live_data["score"]
            entry["completed_by"] = source
        elif live_data.get("clock") == "HT" and entry.get("status") in ("first_half", "second_half"):
            entry["status"] = "half_time"
    elif flags.get("events") or flags.get("statistics"):
        entry["live_fetched_at"] = live_data.get("fetched_at", "")
        entry["live_source"] = source
    entry.pop("live_fetch_error", None)

    # ── Live event notifications (goals, red cards) ──
    _send_live_event_notifications(mk, entry, old_events, new_events)


PLAYER_BACKFILL_TRIES = 3


def backfill_completed_players(matchday: Dict) -> int:
    """One ESPN roster read for every completed match that has no per-player
    stats (a match that finished before the fast tick could read it). Writes
    player stats ONLY — never events,
    so no goal ping can re-fire for a finished match. Returns entries filled.
    """
    from scripts.data import live_espn

    filled = 0
    for mk, entry in matchday.get("matches", {}).items():
        if entry.get("status") != "completed" or entry.get("live_player_stats"):
            continue
        tries = int(entry.get("_players_backfill_tries") or 0)
        if tries >= PLAYER_BACKFILL_TRIES:
            continue
        entry["_players_backfill_tries"] = tries + 1
        home = entry.get("home_team") or mk.split(" vs ")[0]
        away = entry.get("away_team") or (mk.split(" vs ")[1] if " vs " in mk else "")
        # A Friday match sits in Saturday's file: ask ESPN for the kickoff day.
        date = (entry.get("commence_time") or "")[:10].replace("-", "") or None
        try:
            data = live_espn.fetch_live_data_for_match(home, away, date=date)
        except Exception as exc:  # noqa: BLE001 - one match must not sink the pass
            log.warning("player backfill failed for %s: %s", mk, exc)
            continue
        if not data or not (data.get("fetched") or {}).get("player_stats"):
            continue
        entry["live_player_stats"] = data.get("player_stats", {})
        entry["live_player_source"] = data.get("source", "espn")
        entry["live_players_backfilled_at"] = data.get("fetched_at", "")
        filled += 1
    return filled


_CLOCK_RE = re.compile(r"(\d+)'(?:\+(\d+)')?")
FAST_STATE_FRESH_S = 90


def fast_state_for_snapshot(entry: Dict, now: datetime | None = None) -> Dict | None:
    """The ESPN clock + score for a snapshot, when the fast tick read them
    within FAST_STATE_FRESH_S. The Odds API path estimates the minute from
    wall-clock time since the listed kickoff (fixed 15-min interval, no
    delays, no stoppage) and its score lags the pitch by minutes; a fair
    price computed on that state is a fair price for the wrong state — the
    in-play backtest's after-85' bucket is the bill. None when not fresh."""
    stamp = entry.get("live_fast_at")
    clock = entry.get("live_clock")
    if not stamp or not clock:
        return None
    now = now or datetime.now(UTC)
    try:
        age = (now - datetime.fromisoformat(stamp)).total_seconds()
    except (TypeError, ValueError):
        return None
    if age > FAST_STATE_FRESH_S:
        return None
    if clock == "HT":
        minute, added = 45, 0
    else:
        m = _CLOCK_RE.search(str(clock))
        if not m:
            return None
        minute, added = int(m.group(1)), int(m.group(2) or 0)
    out = {"minute": min(minute, 90), "added_time": added, "clock": clock}
    score = entry.get("live_score")
    if isinstance(score, list) and len(score) == 2:
        out["score"] = [int(score[0]), int(score[1])]
    return out


def _status_after_poll(prev_status: str, polled_status: str) -> str:
    """The Odds API cannot un-finish a match the live feed already finished."""
    if prev_status == "completed" and polled_status != "completed":
        return "completed"
    return polled_status


def refresh_live_fast() -> Dict:
    """The fast live tick: ESPN events + stats + score for every match on the pitch.

    Costs no Odds API credits. Runs on the auto-poll thread between two
    Odds API polls, so it never races poll_once on the matchday file.
    """
    from scripts.data import live_espn

    now = datetime.now(UTC)
    matchday = load_matchday(now.strftime("%Y-%m-%d"))
    live = {mk: e for mk, e in matchday.get("matches", {}).items() if e.get("status") in LIVE_STATUSES}
    if not live:
        backfilled = backfill_completed_players(matchday)
        if backfilled:
            save_matchday(matchday)
        return {"has_live_matches": False, "refreshed": 0, "players_backfilled": backfilled}
    refreshed = 0
    for mk, entry in live.items():
        home = entry.get("home_team") or mk.split(" vs ")[0]
        away = entry.get("away_team") or (mk.split(" vs ")[1] if " vs " in mk else "")
        try:
            data = live_espn.fetch_live_data_for_match(home, away)
        except Exception as exc:  # noqa: BLE001 - one match must not sink the tick
            log.warning("fast live refresh failed for %s: %s", mk, exc)
            continue
        if not data:
            continue
        _apply_live_data(mk, entry, data, fast=True)
        refreshed += 1
    if refreshed:
        save_matchday(matchday)
    return {"has_live_matches": True, "refreshed": refreshed, "live": len(live)}


def _track_bets(matchday: Dict, now: datetime) -> List[tuple]:
    """Bring ``bet_tracking`` up to this poll: every journal bet on a tracked
    match has a row updated EVERY poll (status, score, live commentary), not
    only when decided (2026-08-31). Feeds /live "Your Bets". Returns the bets
    this poll decided, as (match, selection, status)."""
    active_bets = _load_active_bets()
    bet_updates = []
    norm_map = None
    try:
        from scripts.betting.live_bet_context import (
            _check_winning,
            _fuzzy_match_key,
            _generate_commentary,
            on_this_fixture,
        )
        norm_map = {_fuzzy_match_key(k): k for k in matchday["matches"]}
    except ImportError as e:
        log.warning("live_bet_context unavailable (%s) — bet tracking skipped", e)

    if norm_map is not None:
        _drop_rows_of_other_fixtures(matchday, norm_map, _fuzzy_match_key, on_this_fixture)

    for bet in (active_bets if norm_map is not None else []):
        match_name = bet.get("match", "")
        mk_resolved = norm_map.get(_fuzzy_match_key(match_name))
        if not mk_resolved:
            continue
        match_entry = matchday["matches"][mk_resolved]
        if not on_this_fixture(bet, mk_resolved, _fixture_day(match_entry)):
            continue  # a row of another season's meeting of the same two clubs

        last_snap = match_entry["snapshots"][-1] if match_entry["snapshots"] else None
        if not last_snap:
            continue

        hs, aws = last_snap["score"]
        minute = last_snap.get("min")
        completed = match_entry["status"] == "completed"

        new_status = check_bet_settlement(bet, hs, aws, minute, completed) or "open"
        market = bet.get("market", "")
        selection = bet.get("selection", "")
        commentary = _generate_commentary(
            market, selection, hs, aws, minute,
            player_stats=match_entry.get("live_player_stats"))
        is_winning = _check_winning(market, selection, hs, aws)

        placed_odds = bet.get("odds", 0)
        placed_stake = bet.get("stake", 0)
        if new_status == "half_won":
            profit = round(placed_stake / 2 * (placed_odds - 1), 2)
        elif new_status == "half_lost":
            profit = round(-placed_stake / 2, 2)
        elif "won" in new_status:
            profit = round(placed_stake * (placed_odds - 1), 2)
        elif "lost" in new_status:
            profit = -placed_stake
        else:  # open / push
            profit = 0.0

        existing = None
        for bt in matchday["bet_tracking"]:
            if (bt.get("match") in (mk_resolved, match_name) and
                    bt.get("market") == market and
                    bt.get("selection") == selection):
                existing = bt
                break
        if existing is None:
            existing = {
                "match": mk_resolved,
                "market": market,
                "selection": selection,
                "placed_odds": placed_odds,
                "placed_stake": placed_stake,
                "status": "open",
            }
            matchday["bet_tracking"].append(existing)

        prev_status = existing.get("status", "open")
        existing.update({
            "match": mk_resolved,
            "status": new_status,
            "score": [hs, aws],
            "minute": minute,
            "commentary": commentary,
            "is_winning": is_winning,
            "potential_profit": profit,
            "updated_at": now.isoformat(),
        })
        if new_status != "open" and prev_status != new_status:
            existing.setdefault("decided_at_minute", minute)
            existing.setdefault("decided_at_ts", now.isoformat())
            existing["score_when_decided"] = [hs, aws]
            bet_updates.append((mk_resolved, selection, new_status))
    return bet_updates


def poll_once() -> Dict:
    """Execute one poll cycle: fetch scores + odds + ESPN events/stats.

    Full profile: 2 Odds API calls per league with a match in play
    (LIVE_SCORES_COST + LIVE_ODDS_COST credits) + one ESPN summary per live match.
    Lean profile: no Odds API call and no key needed — scores from ESPN, no
    in-play prices; the summary carries `live_prices: False` and the reason.
    Returns summary dict.
    """
    lean = is_lean()
    api_key = get_odds_api_key()
    if not api_key and not lean:
        log.error("ODDS_API_KEY not set")
        return {"error": "no_api_key"}

    now = datetime.now(UTC)
    today = now.strftime("%Y-%m-%d")
    matchday = load_matchday(today)

    # ── Scores: the Odds API on the full profile, ESPN's free scoreboard on lean ──
    scores_data = []
    odds_api_scores_failed = False
    if lean:
        log.info("Fetching live scores from ESPN (lean profile: no Odds API call)...")
        scores_data, answered = espn_scores_all_leagues(now)
        odds_api_scores_failed = not answered  # lets the Football-Data backup step in
    else:
        log.info("Fetching live scores (all leagues)...")
        try:
            scores_data = fetch_live_scores_all_leagues(api_key)
        except Exception as e:
            log.warning("Odds API scores fetch failed: %s", e)
            odds_api_scores_failed = True

    # ── Backup: Football-Data.org scores ──
    fd_scores = {}
    try:
        fd_scores = _fetch_footballdata_scores()
        if fd_scores:
            log.info("Football-Data.org: %d match score(s) fetched (backup)", len(fd_scores))
    except Exception as e:
        log.warning("Football-Data.org backup fetch failed: %s", e)

    # If Odds API failed entirely, synthesize scores_data from Football-Data
    if odds_api_scores_failed and fd_scores:
        log.info("Using Football-Data.org as primary score source (Odds API failed)")
        for fd_mk, fd in fd_scores.items():
            scores_data.append({
                "home_team": fd["home_team"],
                "away_team": fd["away_team"],
                "commence_time": "",
                "completed": fd["status"] == "completed",
                "scores": [
                    {"name": fd["home_team"], "score": str(fd["home_score"])},
                    {"name": fd["away_team"], "score": str(fd["away_score"])},
                ],
                "_fd_status": fd["status"],
                "_fd_minute": fd["minute"],
                "_score_source": "football_data",
            })

    # ── API Call 2: Odds (h2h + totals + spreads combined) for active leagues only ──
    if lean:
        # In-play prices are not bought on the lean plan: no request, and every
        # live entry below says why the in-play engine has nothing to price.
        active: set[str] = set()
        odds_data: List[Dict] = []
        matchday["live_prices_note"] = LEAN_LIVE_NOTE
    else:
        active = _leagues_with_active_matches()
        log.info("Fetching live odds (%s — %s); active leagues: %s",
                 _LIVE_ODDS_MARKETS, REGIONS, sorted(active) or "none")
        odds_data = fetch_live_odds_all_leagues(api_key, leagues=active)
        matchday.pop("live_prices_note", None)

    matchday["polls"] += 1
    # 2 calls per league with an active match (scores + odds = 2 calls); none on lean
    matchday["api_calls"] += 2 * len(active)

    # Build odds lookup: match_key → bookmaker odds (h2h + totals + spreads)
    odds_lookup: Dict[str, Dict] = {}
    for event in odds_data:
        home = event.get("home_team", "")
        away = event.get("away_team", "")
        mk = f"{home} vs {away}"

        # ── H2H parsing ──
        avg_odds = {}
        sharp_odds = {}
        all_bookmaker_h2h = {}

        # ── Totals parsing ──  {line: {"over": [prices], "under": [prices], "sharp_over": [], "sharp_under": []}}
        totals_by_line: Dict[float, Dict[str, list]] = {}

        # ── Spreads parsing ──  {line: {"home": [prices], "away": [prices], "sharp_home": [], "sharp_away": []}}
        spreads_by_line: Dict[float, Dict[str, list]] = {}

        for bm in event.get("bookmakers", []):
            bm_key = bm.get("key", "")
            bm_title = bm.get("title", bm_key)
            is_sharp = bm_key in SHARP_BOOKS

            for market in bm.get("markets", []):
                market_key = market.get("key", "")

                if market_key == "h2h":
                    outcomes = {o["name"]: o["price"] for o in market.get("outcomes", [])}
                    h = outcomes.get(home)
                    d = outcomes.get("Draw")
                    a = outcomes.get(away)
                    if h and d and a:
                        all_bookmaker_h2h[bm_title] = {"home": h, "draw": d, "away": a}
                        if is_sharp:
                            sharp_odds[bm_title] = {"home": h, "draw": d, "away": a}

                elif market_key == "totals":
                    for o in market.get("outcomes", []):
                        name = o.get("name", "")  # "Over" or "Under"
                        price = o.get("price")
                        point = o.get("point")  # e.g. 2.5
                        if not price or point is None:
                            continue
                        if point not in totals_by_line:
                            totals_by_line[point] = {"over": [], "under": [], "sharp_over": [], "sharp_under": []}
                        if name == "Over":
                            totals_by_line[point]["over"].append(price)
                            if is_sharp:
                                totals_by_line[point]["sharp_over"].append(price)
                        elif name == "Under":
                            totals_by_line[point]["under"].append(price)
                            if is_sharp:
                                totals_by_line[point]["sharp_under"].append(price)

                elif market_key == "spreads":
                    for o in market.get("outcomes", []):
                        name = o.get("name", "")  # team name
                        price = o.get("price")
                        point = o.get("point")  # e.g. -0.5, +0.5
                        if not price or point is None:
                            continue
                        # Normalize: use absolute value of home point as line key
                        if name == home:
                            line_key = point
                            if line_key not in spreads_by_line:
                                spreads_by_line[line_key] = {"home": [], "away": [], "sharp_home": [], "sharp_away": [], "away_point": -point}
                            spreads_by_line[line_key]["home"].append(price)
                            if is_sharp:
                                spreads_by_line[line_key]["sharp_home"].append(price)
                        elif name == away:
                            # Away point is the inverse; find/create via home line
                            home_line = -point
                            if home_line not in spreads_by_line:
                                spreads_by_line[home_line] = {"home": [], "away": [], "sharp_home": [], "sharp_away": [], "away_point": point}
                            spreads_by_line[home_line]["away"].append(price)
                            if is_sharp:
                                spreads_by_line[home_line]["sharp_away"].append(price)

        # ── Compute H2H medians ──
        def _median(values):
            s = sorted(values)
            n = len(s)
            if n % 2 == 1:
                return s[n // 2]
            return (s[n // 2 - 1] + s[n // 2]) / 2

        if all_bookmaker_h2h:
            avg_odds = {
                "home": round(_median([b["home"] for b in all_bookmaker_h2h.values()]), 2),
                "draw": round(_median([b["draw"] for b in all_bookmaker_h2h.values()]), 2),
                "away": round(_median([b["away"] for b in all_bookmaker_h2h.values()]), 2),
            }

        # ── Compute totals summary (prefer 2.5 line, fallback to most-offered line) ──
        totals_summary = {}
        if totals_by_line:
            # Prefer 2.5 line; fallback to line with most bookmaker prices
            target_line = 2.5 if 2.5 in totals_by_line else max(
                totals_by_line, key=lambda k: len(totals_by_line[k]["over"]) + len(totals_by_line[k]["under"])
            )
            tl = totals_by_line[target_line]
            if tl["over"] and tl["under"]:
                totals_summary = {
                    "line": target_line,
                    "over_avg": round(_median(tl["over"]), 2),
                    "under_avg": round(_median(tl["under"]), 2),
                }
                if tl["sharp_over"]:
                    totals_summary["over_sharp"] = round(_median(tl["sharp_over"]), 2)
                if tl["sharp_under"]:
                    totals_summary["under_sharp"] = round(_median(tl["sharp_under"]), 2)

            # Also include all available lines for completeness
            all_lines = {}
            for line_val, data in sorted(totals_by_line.items()):
                if data["over"] and data["under"]:
                    all_lines[str(line_val)] = {
                        "over": round(_median(data["over"]), 2),
                        "under": round(_median(data["under"]), 2),
                    }
            if all_lines:
                totals_summary["all_lines"] = all_lines

        # ── Compute spreads summary (use primary/first line) ──
        spreads_summary = {}
        if spreads_by_line:
            # Use the line closest to -0.5 (most common soccer handicap)
            primary_line = min(spreads_by_line.keys(), key=lambda k: abs(k + 0.5))
            sl = spreads_by_line[primary_line]
            if sl["home"] and sl["away"]:
                spreads_summary = {
                    "home_line": primary_line,
                    "away_line": sl.get("away_point", -primary_line),
                    "home_avg": round(_median(sl["home"]), 2),
                    "away_avg": round(_median(sl["away"]), 2),
                }
                if sl["sharp_home"]:
                    spreads_summary["home_sharp"] = round(_median(sl["sharp_home"]), 2)
                if sl["sharp_away"]:
                    spreads_summary["away_sharp"] = round(_median(sl["sharp_away"]), 2)

        odds_lookup[mk] = {
            "avg": avg_odds,
            "sharp": sharp_odds,
            "totals": totals_summary,
            "spreads": spreads_summary,
            "bookmaker_count": len(all_bookmaker_h2h),
        }

    # Load pre-match baselines for comparison
    pre_match_odds = _load_pre_match_odds()

    # ── Process each scored event ──
    live_count = 0
    completed_count = 0
    summary_lines = []
    live_match_keys = []  # the matches on the pitch, for the events/stats fetch

    for event in scores_data:
        home = event.get("home_team", "")
        away = event.get("away_team", "")
        mk = f"{home} vs {away}"
        commence = event.get("commence_time", "")
        completed = event.get("completed", False)
        raw_scores = event.get("scores")

        # Parse scores
        home_score = 0
        away_score = 0
        if raw_scores:
            for s in raw_scores:
                try:
                    if s["name"] == home:
                        home_score = int(s["score"])
                    elif s["name"] == away:
                        away_score = int(s["score"])
                except (KeyError, ValueError) as e:
                    log.debug(f"Failed to parse live score for {home} vs {away}: {e}")

        # Use Football-Data status/minute if this event came from FD backup
        score_source = event.get("_score_source", "odds_api")
        if score_source == "football_data":
            status = event.get("_fd_status", "first_half")
            minute = event.get("_fd_minute")
        elif score_source == "espn":
            # ESPN names the phase itself; an event that is over without a final
            # (postponed, abandoned) has no status and is not a live match.
            status = event.get("_espn_status") or "pre_match"
            minute = event.get("_espn_minute")
        else:
            status = classify_match_status(commence, completed, raw_scores)
            minute = estimate_match_minute(commence)

        # The fast ESPN tick owns the clock and the score while it is fresh.
        fast_state = None
        if status in LIVE_STATUSES:
            fast_state = fast_state_for_snapshot(matchday["matches"].get(mk) or {}, now)
        if fast_state:
            minute = fast_state["minute"]
            if fast_state.get("score"):
                home_score, away_score = fast_state["score"]
            score_source = "espn_fast"

        # Cross-check: if both sources have data, log discrepancies
        if score_source == "odds_api" and fd_scores:
            fd_match = fd_scores.get(mk)
            if fd_match:
                if fd_match["home_score"] != home_score or fd_match["away_score"] != away_score:
                    log.warning(
                        "Score discrepancy for %s: OddsAPI=%d-%d vs FD=%d-%d",
                        mk, home_score, away_score,
                        fd_match["home_score"], fd_match["away_score"],
                    )

        # Only track matches that are live or just completed
        if status == "pre_match":
            continue

        if status == "completed":
            completed_count += 1
        else:
            live_count += 1
            live_match_keys.append(mk)

        # ── Build snapshot ──
        match_odds = odds_lookup.get(mk, {})
        snapshot = {
            "ts": now.isoformat(),
            "min": minute,
            "score": [home_score, away_score],
            "status": status,
            "score_source": score_source,
            **({"clock": fast_state["clock"], "added_time": fast_state["added_time"]} if fast_state else {}),
            "avg_odds": match_odds.get("avg", {}),
            "sharp": match_odds.get("sharp", {}),
            "bookmaker_count": match_odds.get("bookmaker_count", 0),
        }
        # Add totals and spreads if available (backward-compatible: old snapshots won't have these)
        totals_data = match_odds.get("totals", {})
        if totals_data:
            snapshot["totals"] = totals_data
        spreads_data = match_odds.get("spreads", {})
        if spreads_data:
            snapshot["spreads"] = spreads_data

        # ── Update match in matchday ──
        if mk not in matchday["matches"]:
            pre = _pre_match_odds_for(pre_match_odds, home, away, commence)
            matchday["matches"][mk] = {
                "commence_time": commence,
                "home_team": home,
                "away_team": away,
                "league": event.get("_league") or infer_league(home, away),
                "status": status,
                "final_score": None,
                "pre_match_odds": pre,
                "snapshots": [],
            }

        match_entry = matchday["matches"][mk]
        if not match_entry.get("league"):
            match_entry["league"] = event.get("_league") or infer_league(home, away)
        if not match_entry.get("pre_match_odds"):
            # Self-heal: the row may have been absent (or the key mismatched)
            # when the entry was created; the closing snapshot is on disk.
            match_entry["pre_match_odds"] = _pre_match_odds_for(pre_match_odds, home, away, commence)
        prev_status = match_entry.get("status", "pre_match")
        status = _status_after_poll(prev_status, status)
        match_entry["status"] = status
        match_entry["snapshots"].append(snapshot)
        if lean and status in LIVE_STATUSES:
            match_entry["inplay_note"] = LEAN_LIVE_NOTE
        if status in LIVE_STATUSES and snapshot.get("avg_odds"):
            # In-play paper engine: fair price for this state, paper pick
            # after a score change. Never money, never sinks the poll.
            try:
                from scripts.betting import inplay
                inplay.on_snapshot(mk, match_entry, snapshot, notify_fn=inplay.send_pick_ping)
            except Exception as exc:  # noqa: BLE001
                log.warning("in-play pricing failed for %s: %s", mk, exc)

        # ── Score-change goal alert (Odds-API-only fallback) ──
        # With no events from the feed we don't know who scored, but we DO know
        # the score changed (the scores source gives home_score and away_score).
        # Send a basic "Pisa score!" notification with the team name only; the
        # event-based notification adds player and minute and owns the ping
        # whenever the feed has events.
        if status in ("first_half", "second_half", "extra_time", "live"):
            prev_h = match_entry.get("_last_home_score")
            prev_a = match_entry.get("_last_away_score")
            if prev_h is None or prev_a is None:
                # First snapshot for this match — record baseline, don't alert
                pass
            else:
                if home_score > prev_h or away_score > prev_a:
                    scoring_team = home if home_score > prev_h else away
                    # Bet-games only (2026-08-31): fires ONLY when a journal
                    # bet rides on this match, and ONLY while the feed's events
                    # are absent (the rich path owns the ping otherwise).
                    bet_ctx = _get_bet_context(mk, home_score, away_score, minute,
                                               match_day=_fixture_day(match_entry))
                    if (bet_ctx and bet_ctx.get("has_bets")
                            and not match_entry.get("live_events")):
                        try:
                            from scripts.pipeline.notify import (PRIORITY_URGENT,
                                                                 notify)
                            lines = [
                                f"⚽ <b>{scoring_team} scored!</b>",
                                f"{home} {home_score}-{away_score} {away}"
                                + (f"  ({minute}')" if minute else ""),
                                "",
                            ]
                            for b in bet_ctx["bets"]:
                                icon = ("✅" if b.get("is_winning") is True
                                        else "❌" if b.get("is_winning") is False
                                        else "⏳")
                                lines.append(
                                    f"{icon} {b['selection']} @ {b.get('odds', 0):.2f}"
                                    f" — {b.get('commentary', '')}")
                            notify(
                                "\n".join(lines),
                                title=f"GOAL {home_score}-{away_score}",
                                level="info",
                                category="live",
                                # Bet-gated by the `has_bets` condition above \u2014
                                # URGENT stated, not inherited from the default map.
                                priority=PRIORITY_URGENT,
                            )
                        except Exception as e:
                            log.debug("Score-change goal alert failed: %s", e)
                    else:
                        log.info("Goal on %s (%d-%d) — no bets or the event feed owns it, alert suppressed",
                                 mk, home_score, away_score)
        # Update score baseline for next tick
        match_entry["_last_home_score"] = home_score
        match_entry["_last_away_score"] = away_score

        # ── Kickoff notification (transition into first_half) ──
        if status == "first_half" and prev_status in ("pre_match", None) and not match_entry.get("_kickoff_notified"):
            # Kickoff ping removed (2026-08-27): it repeated the T-30 order
            # ticket half an hour later with less detail; the goal thread
            # takes over seconds after the whistle. Flag kept for state flow.
            match_entry["_kickoff_notified"] = True

        # Half-time ping removed (2026-08-27): the goal thread already carries
        # the score at every change; a no-goal heartbeat earned no interrupt.
        if status == "half_time" and prev_status != "half_time" and not match_entry.get("_ht_notified"):
            match_entry["_ht_notified"] = True

        if completed and not match_entry.get("final_score"):
            match_entry["final_score"] = [home_score, away_score]

        # ── Format summary ──
        odds_str = ""
        avg = match_odds.get("avg", {})
        if avg:
            odds_str = f"H={avg['home']:.2f} D={avg['draw']:.2f} A={avg['away']:.2f}"

        # Totals summary
        totals_str = ""
        live_totals = match_odds.get("totals", {})
        if live_totals and live_totals.get("line") is not None:
            o = live_totals.get("over_avg", 0)
            u = live_totals.get("under_avg", 0)
            if o and u:
                totals_str = f" | O/U {live_totals['line']}: {o:.2f}/{u:.2f}"

        # Spreads summary
        spreads_str = ""
        live_spreads = match_odds.get("spreads", {})
        if live_spreads and live_spreads.get("home_line") is not None:
            hl = live_spreads["home_line"]
            hp = live_spreads.get("home_avg", 0)
            ap = live_spreads.get("away_avg", 0)
            if hp and ap:
                spreads_str = f" | AH {hl:+.1f}: {hp:.2f}/{ap:.2f}"

        # Show shift from pre-match
        pre = pre_match_odds.get(mk, {})
        shift_str = ""
        if pre and avg:
            dh = 1/avg.get("home", 99)*100 - 1/pre.get("home", 99)*100
            dd = 1/avg.get("draw", 99)*100 - 1/pre.get("draw", 99)*100
            da = 1/avg.get("away", 99)*100 - 1/pre.get("away", 99)*100
            shift_str = f" [shift: H{dh:+.1f}pp D{dd:+.1f}pp A{da:+.1f}pp]"

        status_icon = {
            "first_half": "1H",
            "half_time": "HT",
            "second_half": "2H",
            "completed": "FT",
        }.get(status, "??")

        min_str = f"{minute}'" if minute else ""
        summary_lines.append(
            f"  [{status_icon} {min_str:>4}] {mk}: {home_score}-{away_score}  {odds_str}{totals_str}{spreads_str}{shift_str}"
        )

    # ── Events, team stats and player stats of the matches on the pitch (ESPN) ──
    if live_match_keys:
        try:
            from scripts.data import live_espn
            feed_data = live_espn.fetch_live_data_for_matches(live_match_keys)
            for mk, live_data in feed_data.items():
                if mk in matchday["matches"]:
                    _apply_live_data(mk, matchday["matches"][mk], live_data)
            for mk, why in live_espn.LAST_ERRORS.items():
                if mk in matchday["matches"]:
                    matchday["matches"][mk]["live_fetch_error"] = why
            if feed_data:
                log.info("Live data for %d/%d match(es) via ESPN", len(feed_data), len(live_match_keys))
        except Exception as e:
            log.warning("Live data fetch failed: %s", e)

    # ── Full-time notifications for completed matches ──
    for mk, mdata in matchday.get("matches", {}).items():
        if mdata.get("status") == "completed" and not mdata.get("_ft_notified"):
            fs = mdata.get("final_score") or (mdata["snapshots"][-1]["score"] if mdata.get("snapshots") else None)
            if fs:
                # Get full bet context with final score for P&L
                bet_ctx = _get_bet_context(mk, fs[0], fs[1], 90, match_day=_fixture_day(mdata))
                # Same gate as the goal path — the FT card had none at all, so a
                # gated-league match still posted a result card. Latch the flag
                # either way: a suppressed card must not be retried every cycle.
                if not live_pings_allowed(_goal_ping_mode(), mk, mdata,
                                          bool(bet_ctx and bet_ctx.get("has_bets"))):
                    mdata["_ft_notified"] = True
                    continue
                try:
                    from scripts.pipeline.notify import notify_full_time
                    notify_full_time(
                        match_key=mk,
                        home_score=fs[0],
                        away_score=fs[1],
                        bet_context=bet_ctx,
                    )
                    mdata["_ft_notified"] = True
                except Exception as e:
                    log.debug("FT notification failed: %s", e)

    # ── Reconciliation: cross-check scores across sources ──
    reconciliation_discrepancies = 0
    try:
        from scripts.data.live_reconciliation import reconcile_all_matches
        reconciliation_discrepancies = reconcile_all_matches(matchday)
        if reconciliation_discrepancies > 0:
            log.warning("Reconciliation: %d discrepancy(ies) found", reconciliation_discrepancies)
        else:
            log.info("Reconciliation: every score fits its goal events")
    except Exception as e:
        log.warning("Reconciliation check failed (non-blocking): %s", e)

    # ── Track bets, settle the in-play paper picks, save ──
    # The save is in a ``finally``: the cards this poll sent are latched on the
    # matchday in memory (_kickoff_notified, _ht_notified, _ft_notified) and
    # reach the disk only here. A tracker that raised lost the save, so every
    # later poll loaded the matchday of before the cards and sent them again,
    # for as long as it went on raising (found by the review of 2026-12-07 on
    # a journal that parsed into the wrong shape). The error still ends the
    # poll: the loop logs it.
    try:
        bet_updates = _track_bets(matchday, now)

        try:
            from scripts.betting import inplay
            inplay.settle_for_matchday(matchday)
        except Exception as exc:  # noqa: BLE001
            log.warning("in-play settlement failed: %s", exc)
    finally:
        save_matchday(matchday)

    # ── Print Summary ──
    print(f"\n{'='*70}")
    print(f" LIVE MONITOR — {now.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    print(f" Poll #{matchday['polls']} | API calls today: {matchday['api_calls']}")
    print(f"{'='*70}")

    if summary_lines:
        print(f"\n  Live: {live_count} | Completed: {completed_count}")
        print()
        for line in summary_lines:
            print(line)
    else:
        print("\n  No live or recently completed matches")

    if bet_updates:
        print(f"\n  BET UPDATES:")
        for match, sel, status in bet_updates:
            icon = "✓" if "won" in status else "✗" if "lost" in status else "~"
            print(f"    {icon} {match} | {sel} → {status}")

    tracked_bets = matchday.get("bet_tracking", [])
    if tracked_bets:
        print(f"\n  BET TRACKER ({len(tracked_bets)} bets):")
        total_pnl = 0
        for bt in tracked_bets:
            status = bt["status"]
            icon = "✓" if "won" in status else "✗" if "lost" in status else "○"
            pnl = bt.get("potential_profit", 0)
            total_pnl += pnl
            print(f"    {icon} {bt['match']} | {bt['selection']} @{bt['placed_odds']} "
                  f"→ {status} (min {bt.get('decided_at_minute', '?')}) "
                  f"{'+'if pnl>0 else ''}${pnl:.2f}")
        print(f"    {'─'*50}")
        print(f"    Net P&L: {'+'if total_pnl>0 else ''}${total_pnl:.2f}")

    # ── Reconciliation Summary ──
    if reconciliation_discrepancies > 0:
        print(f"\n  RECONCILIATION: {reconciliation_discrepancies} discrepancy(ies)")
        for mk, md in matchday.get("matches", {}).items():
            recon = md.get("reconciliation", {})
            discs = recon.get("discrepancies", [])
            if discs:
                severity = recon.get("severity", "info").upper()
                print(f"    [{severity}] {mk}:")
                for d in discs:
                    print(f"      - {d.get('message', d.get('type', '?'))}")
    elif live_count > 0 or completed_count > 0:
        print("\n  RECONCILIATION: every score fits its goal events")

    print(f"\n  Data saved to: {_matchday_path(today)}")
    print(f"{'='*70}\n")

    return {
        "live": live_count,
        "completed": completed_count,
        "polls": matchday["polls"],
        "bet_updates": len(bet_updates),
        "has_live_matches": live_count > 0,
        "reconciliation_discrepancies": reconciliation_discrepancies,
        "live_prices": not lean,
        **({"live_prices_note": LEAN_LIVE_NOTE} if lean else {}),
    }


def show_status():
    """Display current live monitoring status."""
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    matchday = load_matchday(today)

    print(f"\n{'='*70}")
    print(f" LIVE MONITOR STATUS — {today}")
    print(f"{'='*70}")
    print(f"  Polls: {matchday['polls']} | API calls: {matchday['api_calls']}")

    matches = matchday.get("matches", {})
    if not matches:
        print("\n  No matches tracked today")
    else:
        print(f"\n  Matches tracked: {len(matches)}")
        for mk, md in matches.items():
            status = md.get("status", "?")
            n_snaps = len(md.get("snapshots", []))
            final = md.get("final_score")
            last_snap = md["snapshots"][-1] if md.get("snapshots") else None

            if final:
                score_str = f"{final[0]}-{final[1]} (FT)"
            elif last_snap:
                s = last_snap["score"]
                score_str = f"{s[0]}-{s[1]} ({last_snap.get('min', '?')}')"
            else:
                score_str = "no data"

            # Show odds timeline summary
            odds_timeline = ""
            if n_snaps >= 2:
                first = md["snapshots"][0].get("avg_odds", {})
                last = md["snapshots"][-1].get("avg_odds", {})
                if first and last:
                    d_first = first.get("draw", 0)
                    d_last = last.get("draw", 0)
                    if d_first and d_last:
                        odds_timeline = f" | Draw: {d_first:.2f}→{d_last:.2f}"

                # Show totals movement
                first_totals = md["snapshots"][0].get("totals", {})
                last_totals = md["snapshots"][-1].get("totals", {})
                if first_totals and last_totals:
                    o_first = first_totals.get("over_avg", 0)
                    o_last = last_totals.get("over_avg", 0)
                    line = last_totals.get("line", "?")
                    if o_first and o_last:
                        odds_timeline += f" | O{line}: {o_first:.2f}→{o_last:.2f}"

            print(f"    {mk}: {score_str} [{status}] ({n_snaps} snapshots){odds_timeline}")

    bets = matchday.get("bet_tracking", [])
    if bets:
        print(f"\n  Bets tracked: {len(bets)}")
        total_pnl = 0
        for bt in bets:
            pnl = bt.get("potential_profit", 0)
            total_pnl += pnl
            icon = "✓" if "won" in bt["status"] else "✗" if "lost" in bt["status"] else "○"
            print(f"    {icon} {bt['match']} | {bt['selection']} @{bt['placed_odds']} → {bt['status']} (${pnl:+.2f})")
        print(f"    Net P&L: ${total_pnl:+.2f}")

    print()


def show_history(date_str: str):
    """Display archived matchday data with full odds timeline."""
    matchday = load_matchday(date_str)

    print(f"\n{'='*70}")
    print(f" MATCHDAY ARCHIVE — {date_str}")
    print(f"{'='*70}")
    print(f"  Polls: {matchday['polls']} | API calls: {matchday['api_calls']}")

    for mk, md in matchday.get("matches", {}).items():
        final = md.get("final_score")
        pre = md.get("pre_match_odds", {})
        snaps = md.get("snapshots", [])

        score_str = f"{final[0]}-{final[1]}" if final else "?"
        print(f"\n  {'─'*60}")
        print(f"  {mk} — Final: {score_str}")

        if pre:
            pre_h2h_str = ""
            if pre.get("home"):
                pre_h2h_str = f"H={pre.get('home','?'):.2f} D={pre.get('draw','?'):.2f} A={pre.get('away','?'):.2f}"
            pre_totals_str = ""
            pre_totals = pre.get("totals", {})
            if pre_totals and pre_totals.get("over"):
                pre_totals_str = f" | O/U {pre_totals.get('line', '?')}: {pre_totals['over']:.2f}/{pre_totals.get('under', 0):.2f}"
            pre_spreads_str = ""
            pre_spreads = pre.get("spreads", {})
            if pre_spreads and pre_spreads.get("home_price"):
                pre_spreads_str = f" | AH {pre_spreads.get('home_line', 0):+.1f}: {pre_spreads['home_price']:.2f}/{pre_spreads.get('away_price', 0):.2f}"
            print(f"    Pre-match: {pre_h2h_str}{pre_totals_str}{pre_spreads_str}")

        if snaps:
            print(f"    Snapshots ({len(snaps)}):")
            for snap in snaps:
                min_str = f"{snap.get('min', '?'):>3}'"
                s = snap.get("score", [0, 0])
                avg = snap.get("avg_odds", {})
                odds_str = ""
                if avg:
                    odds_str = f"H={avg['home']:.2f} D={avg['draw']:.2f} A={avg['away']:.2f}"

                # Totals in snapshot (backward-compatible)
                snap_totals = snap.get("totals", {})
                totals_str = ""
                if snap_totals and snap_totals.get("line") is not None:
                    o = snap_totals.get("over_avg", 0)
                    u = snap_totals.get("under_avg", 0)
                    if o and u:
                        totals_str = f" | O/U {snap_totals['line']}: {o:.2f}/{u:.2f}"

                # Spreads in snapshot
                snap_spreads = snap.get("spreads", {})
                spreads_str = ""
                if snap_spreads and snap_spreads.get("home_line") is not None:
                    hp = snap_spreads.get("home_avg", 0)
                    ap = snap_spreads.get("away_avg", 0)
                    if hp and ap:
                        spreads_str = f" | AH {snap_spreads['home_line']:+.1f}: {hp:.2f}/{ap:.2f}"

                sharp_str = ""
                sharp = snap.get("sharp", {})
                if sharp:
                    for name in ("Pinnacle", "pinnacle"):
                        if name in sharp:
                            p = sharp[name]
                            sharp_str = f" [PIN: H={p['home']:.2f} D={p['draw']:.2f} A={p['away']:.2f}]"
                            break

                print(f"      {min_str} {s[0]}-{s[1]}  {odds_str}{totals_str}{spreads_str}{sharp_str}")

    bets = matchday.get("bet_tracking", [])
    if bets:
        print(f"\n  {'─'*60}")
        print(f"  Bets: {len(bets)}")
        total_pnl = 0
        for bt in bets:
            pnl = bt.get("potential_profit", 0)
            total_pnl += pnl
            icon = "✓" if "won" in bt["status"] else "✗" if "lost" in bt["status"] else "○"
            print(f"    {icon} {bt['match']} | {bt['selection']} @{bt['placed_odds']} → {bt['status']} "
                  f"(min {bt.get('decided_at_minute', '?')}, score {bt.get('score_when_decided', '?')}) ${pnl:+.2f}")
        print(f"    Net P&L: ${total_pnl:+.2f}")

    print()


def watch_loop():
    """Continuously poll every 15 minutes until no live matches remain."""
    print(f"\n  Starting live monitor loop (poll every {POLL_INTERVAL_SECONDS // 60} min)")
    print(f"  Press Ctrl+C to stop\n")

    consecutive_no_live = 0
    MAX_NO_LIVE = 3  # Stop after 3 consecutive polls with no live matches

    while True:
        try:
            result = poll_once()

            if result.get("error"):
                print(f"  Error: {result['error']}")
                break

            if not result.get("has_live_matches"):
                consecutive_no_live += 1
                print(f"  No live matches ({consecutive_no_live}/{MAX_NO_LIVE} before auto-stop)")
                if consecutive_no_live >= MAX_NO_LIVE:
                    print(f"\n  No live matches for {MAX_NO_LIVE} consecutive polls. Stopping.")
                    break
            else:
                consecutive_no_live = 0

            # Wait for next poll
            next_poll = datetime.now(UTC) + timedelta(seconds=POLL_INTERVAL_SECONDS)
            print(f"  Next poll at {next_poll.strftime('%H:%M:%S')} UTC")
            time.sleep(POLL_INTERVAL_SECONDS)

        except KeyboardInterrupt:
            print(f"\n  Monitor stopped by user.")
            break
        except Exception as e:
            log.error(f"Poll error: {e}")
            time.sleep(60)  # Wait 1 min on error, then retry


# ─── Main ─────────────────────────────────────────────────────────────────────

# ===========================================================================
# The live loop PROCESS (reliability phase 8, 2026-09-06)
#
# Until this, the arming loop, the Odds API poll thread and the ESPN fast tick
# were daemon threads inside web/app.py (11.5k lines): a Flask restart killed a
# live poll mid-match, the loop's log lines were buried in the web log, and
# nothing outside the web process could tell whether the loop was alive. Now
# `python3 -m scripts.data.live_monitor --loop` is its own launchd job
# (com.seriea-pipeline.live-loop, KeepAlive) with its own log; the web app only
# WRITES requests (start / stop / intervals into pipeline_state.json) and READS
# `data/monitoring/live_loop_status.json`, which the loop rewrites on every
# state change and every LIVE_LOOP_HEARTBEAT_SEC. A heartbeat older than
# LIVE_LOOP_STALE_SEC while a kickoff is inside the arming window is a health
# WARNING (health_check.check_live_loop) — the loop being dead is loud, not a
# quiet Saturday.
#
# `live_loop_step(state, now)` is one tick, pure in `now` with injectable
# collaborators, so the whole arm / poll / stop / re-arm machine is tested at a
# frozen clock (tests/test_live_loop.py).
# ===========================================================================
LIVE_ARM_BEFORE_MIN = 5      # arm this long before a kickoff (the scores feed reports a match
                             # live only after the whistle; earlier polls are empty)
LIVE_ARM_AFTER_MIN = 150     # outer bound after kickoff (90' + HT + long stoppages)
LIVE_OVER_MIN = 95           # a "no live matches" stop this long after a kickoff means it is over
LIVE_ARM_CHECK_SEC = 60
AUTO_POLL_DEFAULT_S = 300    # 60s burnt ~2880 Odds API calls/day
AUTO_POLL_BOUNDS = (30, 3600)
LIVE_POLL_STATE_KEY = "live_poll_interval"
LIVE_FAST_DEFAULT_S = 5
LIVE_FAST_BOUNDS = (3, 60)
LIVE_FAST_STATE_KEY = "live_fast_interval"
LIVE_LOOP_REQUEST_KEY = "live_loop_request"
LIVE_LOOP_STATUS_FILE = DATA_DIR / "monitoring" / "live_loop_status.json"
LIVE_LOOP_HEARTBEAT_SEC = 15
LIVE_LOOP_STALE_SEC = 3 * LIVE_ARM_CHECK_SEC
EMPTY_POLLS_TO_STOP = 4      # 4 empty polls (20 min at the default) instead of 12 — ~16 credits per false start
AUTH_ERRORS_TO_STOP = 3


def clamp_poll_interval(value, default: int = AUTO_POLL_DEFAULT_S) -> int:
    try:
        return max(AUTO_POLL_BOUNDS[0], min(AUTO_POLL_BOUNDS[1], int(value)))
    except (TypeError, ValueError):
        return default


def load_live_poll_interval(default: int = AUTO_POLL_DEFAULT_S) -> int:
    """The interval chosen on /live, read back from pipeline_state.json (a
    chosen interval is state: it must survive any restart)."""
    try:
        from scripts.pipeline.pipeline_state import load_state
        saved = load_state().get(LIVE_POLL_STATE_KEY)
    except Exception as e:  # noqa: BLE001 - state file trouble must not stop anything
        log.debug("live poll interval: state unreadable (%s), using default", e)
        saved = None
    return clamp_poll_interval(saved, default) if saved is not None else default


def save_live_poll_interval(interval: int) -> None:
    try:
        from scripts.pipeline.pipeline_state import load_state, save_state
        state = load_state()
        state[LIVE_POLL_STATE_KEY] = int(interval)
        save_state(state)
    except Exception as e:  # noqa: BLE001
        log.warning("live poll interval %ss not persisted: %s", interval, e)


def load_live_fast_interval() -> int:
    try:
        from scripts.pipeline.pipeline_state import load_state
        saved = load_state().get(LIVE_FAST_STATE_KEY)
    except Exception:  # noqa: BLE001
        saved = None
    try:
        return max(LIVE_FAST_BOUNDS[0], min(LIVE_FAST_BOUNDS[1], int(saved)))
    except (TypeError, ValueError):
        return LIVE_FAST_DEFAULT_S


def save_live_fast_interval(value) -> int:
    v = max(LIVE_FAST_BOUNDS[0], min(LIVE_FAST_BOUNDS[1], int(value)))
    from scripts.pipeline.pipeline_state import load_state, save_state
    st = load_state()
    st[LIVE_FAST_STATE_KEY] = v
    save_state(st)
    return v


def live_window_open(now=None, kickoffs=None, stopped_at: float = 0.0) -> bool:
    """True while some fixture kicks off within LIVE_ARM_BEFORE_MIN or kicked
    off less than LIVE_ARM_AFTER_MIN ago AND the loop has not already stopped
    for lack of live matches after that fixture's LIVE_OVER_MIN mark (a stop at
    +100' says the match is over; re-arming would poll the tail of the window
    for nothing — LIVE_SCORES_COST + LIVE_ODDS_COST credits a poll on the full
    profile). The ONE gate for arming the live loop."""
    try:
        if kickoffs is None:
            from scripts.pipeline.scheduler import get_kickoff_times
            kickoffs = get_kickoff_times()
        now = now or datetime.now(UTC)
        for k in kickoffs:
            mins = (k["kickoff_utc"] - now).total_seconds() / 60
            if not (-LIVE_ARM_AFTER_MIN <= mins <= LIVE_ARM_BEFORE_MIN):
                continue
            if stopped_at and stopped_at > k["kickoff_utc"].timestamp() + LIVE_OVER_MIN * 60:
                continue  # the loop already saw this match finished
            return True
        return False
    except Exception as e:  # noqa: BLE001 - a broken fixture file must not crash the loop
        log.debug("live window check failed: %s", e)
        return False


def request_live_loop(action: str) -> dict:
    """The web app's only lever: a start/stop request the loop consumes on its next tick."""
    if action not in ("start", "stop"):
        raise ValueError(f"unknown live loop action {action!r}")
    from scripts.pipeline.pipeline_state import load_state, save_state
    st = load_state()
    req = {"action": action, "at": datetime.now(UTC).isoformat()}
    st[LIVE_LOOP_REQUEST_KEY] = req
    save_state(st)
    return req


def _read_request() -> dict | None:
    try:
        from scripts.pipeline.pipeline_state import load_state
        req = load_state().get(LIVE_LOOP_REQUEST_KEY)
        return req if isinstance(req, dict) else None
    except Exception:  # noqa: BLE001
        return None


REQUEST_FRESH_S = 120


def _request_of_the_last_process(now: float) -> str:
    """The timestamp of the request on file when the process starts, unless it
    was made in the last REQUEST_FRESH_S (pressed while the loop was between
    two processes: still to be taken).

    A request is consumed once, by its timestamp, and the timestamp lived in
    memory: every start of the process took the last "start" pressed on /live
    as new (a month old, the match long over), armed and polled
    EMPTY_POLLS_TO_STOP times. Rare while the loop ran for days; it ends itself
    for new code now."""
    at = str((_read_request() or {}).get("at") or "")
    if not at:
        return ""
    try:
        age = now - datetime.fromisoformat(at).timestamp()
    except ValueError:
        return at       # a request nobody can date is not a new one
    return "" if 0 <= age < REQUEST_FRESH_S else at


def read_live_loop_status(now: float | None = None) -> dict:
    """What the web app and the health check see. `alive` is a heartbeat
    inside LIVE_LOOP_STALE_SEC; a missing file is a loop that never ran."""
    now = now if now is not None else time.time()
    try:
        data = json.loads(LIVE_LOOP_STATUS_FILE.read_text())
    except (OSError, ValueError):
        data = {}
    hb = float(data.get("heartbeat") or 0.0)
    age = (now - hb) if hb else None
    out = {"active": False, "interval": load_live_poll_interval(), "next_at": 0.0,
           "fast_interval": load_live_fast_interval(), "fast_at": 0.0, "fast_refreshed": 0,
           "has_live": False, "stopped_at": 0.0, "heartbeat": hb, "pid": None,
           "live_prices": not is_lean(), "live_prices_note": LEAN_LIVE_NOTE if is_lean() else ""}
    out.update({k: v for k, v in data.items() if k in out})
    out["heartbeat_age_s"] = int(age) if age is not None else None
    out["alive"] = bool(age is not None and age < LIVE_LOOP_STALE_SEC)
    if not out["alive"]:
        out["active"] = False  # a dead loop is not polling, whatever its last file said
    return out


class LiveLoopState:
    """The loop's whole state — one object, no module globals."""

    def __init__(self, interval: int | None = None, fast_interval: int | None = None):
        self.active = False
        self.interval = interval if interval is not None else load_live_poll_interval()
        self.fast_interval = fast_interval if fast_interval is not None else load_live_fast_interval()
        self.next_poll_at = 0.0
        self.next_fast_at = 0.0
        self.next_arm_check = 0.0
        self.stopped_at = 0.0
        self.has_live = False
        self.empty_polls = 0
        self.auth_errors = 0
        self.fast_at = 0.0
        self.fast_refreshed = 0
        self.last_request_at = ""
        self.last_heartbeat = 0.0
        self.polls = 0

    def snapshot(self) -> tuple:
        return (self.active, self.has_live, self.next_poll_at, self.interval, self.fast_interval)

    def arm(self, now: float, why: str) -> None:
        log.info("Live loop armed (%s) — polling every %ss, fast tick %ss", why, self.interval, self.fast_interval)
        self.active = True
        self.empty_polls = 0
        self.auth_errors = 0
        self.has_live = False
        self.next_poll_at = now  # poll now

    def stop(self, now: float, why: str, *, match_over: bool = False) -> None:
        log.info("Live loop stopped: %s", why)
        self.active = False
        self.has_live = False
        if match_over:
            self.stopped_at = now


def live_loop_step(st: LiveLoopState, now: float, *, poll=None, fast=None, window=None) -> LiveLoopState:
    """One tick of the loop, pure in `now`. Order: web request, self-arming on
    the kickoff window, the poll when due (Odds API scores + odds on the full
    profile, ESPN scores and no prices on lean), the free ESPN fast tick when
    due. Collaborators default to the real ones."""
    poll = poll or poll_once
    fast = fast or refresh_live_fast
    window = window or live_window_open

    # 1. a start/stop request from the web app (consumed once, by its timestamp)
    req = _read_request()
    if req and req.get("at") and req["at"] != st.last_request_at:
        st.last_request_at = str(req["at"])
        if req.get("action") == "stop" and st.active:
            st.stop(now, "stop requested from /live")
        elif req.get("action") == "start" and not st.active:
            st.arm(now, "start requested from /live")

    # 2. self-arming: the one gate, checked every LIVE_ARM_CHECK_SEC
    if not st.active and now >= st.next_arm_check:
        st.next_arm_check = now + LIVE_ARM_CHECK_SEC
        if window(stopped_at=st.stopped_at):
            st.arm(now, "kickoff window open")

    # 3. the Odds API poll
    if st.active and now >= st.next_poll_at:
        st.interval = load_live_poll_interval(st.interval)
        st.fast_interval = load_live_fast_interval()
        try:
            result = poll() or {}
            st.polls += 1
            if result.get("error"):
                st.stop(now, f"poll error: {result['error']}")
            elif not result.get("has_live_matches"):
                st.empty_polls += 1
                st.has_live = False
                log.info("Live loop: no live matches (%d/%d)", st.empty_polls, EMPTY_POLLS_TO_STOP)
                if st.empty_polls >= EMPTY_POLLS_TO_STOP:
                    st.stop(now, f"{EMPTY_POLLS_TO_STOP} polls with no live matches", match_over=True)
            else:
                st.empty_polls = 0
                st.has_live = True
            st.auth_errors = 0
        except Exception as e:  # noqa: BLE001 - one bad poll must not kill the process
            msg = str(e)
            if "401" in msg or "OUT_OF_USAGE_CREDITS" in msg or "Unauthorized" in msg:
                st.auth_errors += 1
                log.warning("Live loop auth/quota error (%d/%d): %s", st.auth_errors, AUTH_ERRORS_TO_STOP, e)
                if st.auth_errors >= AUTH_ERRORS_TO_STOP:
                    st.stop(now, "3 consecutive auth/quota errors — re-arms on the next window")
            else:
                log.error("Live loop poll failed: %s", e)
        st.next_poll_at = now + st.interval
        st.next_fast_at = now + st.fast_interval

    # 4. the free fast tick between two polls (ESPN score / stats / events)
    if st.active and st.has_live and now >= st.next_fast_at:
        # cadence counts from the START of the tick: a 3s ESPN round trip must
        # not stretch a 5s interval into 8s
        st.next_fast_at = now + st.fast_interval
        try:
            f = fast() or {}
            st.fast_at = now
            st.fast_refreshed = int(f.get("refreshed", 0) or 0)
            st.has_live = bool(f.get("has_live_matches"))
        except Exception as e:  # noqa: BLE001
            log.debug("fast live tick failed: %s", e)
    return st


def write_live_loop_status(st: LiveLoopState, now: float) -> None:
    atomic_write_json(LIVE_LOOP_STATUS_FILE, {
        "active": st.active, "interval": st.interval, "next_at": st.next_poll_at if st.active else 0.0,
        "fast_interval": st.fast_interval, "fast_at": st.fast_at if st.active else 0.0,
        "fast_refreshed": st.fast_refreshed, "has_live": st.has_live, "stopped_at": st.stopped_at,
        "polls": st.polls, "heartbeat": now, "pid": os.getpid(),
        "live_prices": not is_lean(), "live_prices_note": LEAN_LIVE_NOTE if is_lean() else "",
    }, indent=None)
    st.last_heartbeat = now


def _last_stop_on_file() -> float:
    """When the loop last stopped because its matches were over, from the
    status file. The loop carried it in memory only: a process started again
    in the tail of a kickoff window (launchd after a crash, or the loop ending
    itself for new code) armed for a match it had already seen finish and
    polled four more times for nothing."""
    try:
        stopped = float(json.loads(LIVE_LOOP_STATUS_FILE.read_text()).get("stopped_at") or 0.0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0
    return stopped if 0.0 < stopped <= time.time() else 0.0


def run_live_loop(*, sleep=time.sleep, clock=time.time, max_ticks: int | None = None,
                  code_behind=None, restarts=None, ending=None, engine=None) -> LiveLoopState:
    """The process entry: tick every second, write the status file on every
    state change and every LIVE_LOOP_HEARTBEAT_SEC.

    The process runs the code it was started with, for days. Once a minute it
    asks which of its modules changed on disk since (``service_code.report``);
    with any, and no match in hand, it returns: the process ends and launchd
    (KeepAlive) starts it on the code on disk. While it is polling it goes on,
    and ends at the first idle minute. It stays up when ``service_code.ending``
    says so (files still being written or not committed, code that does not
    import, a restart that cured nothing). Started by hand it only says so.

    ``engine`` (``live_engine.LiveEngine``; the process entry passes one, a
    test none) runs while the loop is armed: the score feeds, the exchanges'
    books and the exact fair price, per match, in a thread of its own."""
    code_behind = code_behind or (lambda: service_code.report("live-loop"))
    restarts = restarts or service_code.restarts_by_itself
    ending = ending or (lambda behind: service_code.ending("live-loop", behind))
    st = LiveLoopState()
    st.stopped_at = _last_stop_on_file()
    log.info("Live loop process started (pid %d, poll %ss, fast %ss)", os.getpid(), st.interval, st.fast_interval)
    ticks = 0
    prev = None
    next_code_check = 0.0
    said = ""
    while max_ticks is None or ticks < max_ticks:
        now = clock()
        if ticks == 0:
            st.last_request_at = _request_of_the_last_process(now)
        try:
            live_loop_step(st, now)
        except Exception as e:  # noqa: BLE001 - the loop must outlive any one tick
            log.error("Live loop tick failed: %s", e)
        if engine is not None:
            try:
                engine.control(st.active)
            except Exception as e:  # noqa: BLE001 - nor any trouble of the in-play engine
                log.error("Live engine control failed: %s", e)
        snap = st.snapshot()
        if snap != prev or now - st.last_heartbeat >= LIVE_LOOP_HEARTBEAT_SEC:
            try:
                write_live_loop_status(st, now)
            except Exception as e:  # noqa: BLE001
                log.warning("live loop status not written: %s", e)
            prev = snap
        if now >= next_code_check:
            next_code_check = now + service_code.CHECK_EVERY_S
            try:
                behind = code_behind()
            except Exception as e:  # noqa: BLE001 - a check of the code never stops the loop
                log.warning("live loop could not check its code against the disk: %s", e)
                behind = []
            state = ""
            if behind and not restarts():
                state = "by_hand"
            elif behind and st.active:
                state = "busy"
            elif behind:
                try:
                    state = ending(behind)
                except Exception as e:  # noqa: BLE001 - nor does the question of ending
                    log.warning("live loop could not decide whether to end for new code: %s", e)
                    state = "busy"
                if state == service_code.END:
                    log.info("Live loop ending to be started again on the code on disk (changed since it "
                             "started: %s)", service_code.named(behind))
                    if engine is not None:
                        engine.control(False)
                    return st
            level = service_code.said_how(state) if state else None
            if state != said and level is not None:
                # one line per state that lasts, not one a minute
                log.log(level, "Live loop runs code older than the disk (%s): %s", service_code.named(behind), {
                    "by_hand": "not started by launchd, restart it by hand",
                    "busy": "it ends at the first minute with no match in hand",
                }.get(state) or service_code.why_it_stays("live-loop", state))
            said = state
        ticks += 1
        sleep(1)
    return st


def main():
    parser = argparse.ArgumentParser(description="Live Match Monitor")
    parser.add_argument("--once", action="store_true",
                       help="Single poll (2 Odds API calls per live league; none on the lean profile)")
    parser.add_argument("--watch", action="store_true",
                       help="Continuous polling every 15 min")
    parser.add_argument("--status", action="store_true",
                       help="Show current live monitoring status")
    parser.add_argument("--loop", action="store_true",
                       help="The live loop process (launchd com.seriea-pipeline.live-loop): "
                            "arms itself on the kickoff window, polls, fast-ticks, writes its status file")
    parser.add_argument("--history", type=str, metavar="YYYY-MM-DD",
                       help="Show archived matchday data")
    args = parser.parse_args()

    if args.loop:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
        from scripts.data.live_engine import LiveEngine

        run_live_loop(engine=LiveEngine())
    elif args.history:
        show_history(args.history)
    elif args.status:
        show_status()
    elif args.watch:
        watch_loop()
    elif args.once:
        poll_once()
    else:
        # Default: single poll
        poll_once()


if __name__ == "__main__":
    main()
