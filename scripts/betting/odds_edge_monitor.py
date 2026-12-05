"""Continuous Odds Edge Monitor — discovers value bets between pipeline runs.

Three capabilities:
  1. Continuous polling: Fetches odds every 15-30 min on match days
  2. Edge alerting: Notifies when a match crosses the value threshold
  3. Watchlist: Tracks matches approaching value (3-5% edge, below threshold)
  4. Live in-play value: Detects mid-match odds drift creating new edges

Designed to run as a lightweight daemon between full pipeline runs.
API cost: 3 credits per fresh poll and per league (h2h, totals and spreads at
one region). Off on the lean Odds API profile: the daemon exits at once and a
scan reads the odds on disk.

Usage:
    # Single scan (for testing or manual trigger)
    python3 -m scripts.betting.odds_edge_monitor --once

    # Continuous polling (runs until killed)
    python3 -m scripts.betting.odds_edge_monitor --daemon --interval 900

    # Dry run (analyze existing data, no API calls)
    python3 -m scripts.betting.odds_edge_monitor --dry-run
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.settings import DATA_DIR, UPCOMING_DIR, atomic_write_json
from scripts.betting.betting_unified import remove_overround
from scripts.utils.match_timing import now_local, now_utc

log = logging.getLogger(__name__)

BETTING_DIR = DATA_DIR / "betting"
SNAPSHOTS_DIR = DATA_DIR / "odds_snapshots"

from config.leagues import ACTIVE_LEAGUES

# Edge thresholds + enabled-flags are derived from BettingConfig.market_rules
# (the SINGLE source of truth, backtest-tuned) — NOT hard-coded here. The
# scanner was previously surfacing markets the config has DISABLED (all 1X2,
# DC, O/U Under are -EV / no-edge per held-out backtests; only O/U Over is
# enabled at +10% ROI / +2.5% CLV). Reading the flags keeps the scanner and
# the auto-bet path from disagreeing about what's bettable.
#
# Scanner market_category -> BettingConfig.market_rules key:
_SCANNER_CAT_TO_RULE = {
    "1X2_Home": "1X2",        # home maps to the "1X2" rule (betting_unified.py:2661)
    "1X2_Draw": "1X2_Draw",
    "1X2_Away": "1X2_Away",
    "O/U_Over": "O/U_Over",
    "O/U_Under": "O/U_Under",
    "DC": "DC",
}


def _build_edge_thresholds() -> dict:
    """EDGE_THRESHOLDS built from BettingConfig.market_rules: each scanner
    category carries min/max edge AND the config's `enabled` flag. A disabled
    market still gets thresholds (so it can be shown as informational), but
    `enabled=False` gates it out of actionable value_bets downstream."""
    from scripts.betting.betting_unified import BettingConfig
    rules = BettingConfig().market_rules
    out = {}
    for cat, rule_key in _SCANNER_CAT_TO_RULE.items():
        r = rules.get(rule_key, {})
        out[cat] = {
            "min": float(r.get("min_edge_pct", 5.0)),
            "max": float(r.get("max_edge_pct", 8.0)),
            # Per-line overrides (O/U 2.5 runs a [7, 10] band while 1.5 keeps
            # the market-wide [5, 7]) — consumed by the O/U scan, which knows
            # the line; category-level scans use min/max above.
            "line_min": dict(r.get("line_min_edge") or {}),
            "line_max": dict(r.get("line_max_edge") or {}),
            "enabled": bool(r.get("enabled", False)),
        }
    return out


EDGE_THRESHOLDS = _build_edge_thresholds()

# Watchlist: alert when edge is within this many pp of threshold
WATCHLIST_PROXIMITY_PP = 2.0  # e.g., alert at 3% when threshold is 5%

# Minimum odds movement to consider significant
MIN_ODDS_MOVE = 0.05

# State file to track what we've already alerted on
STATE_PATH = BETTING_DIR / "edge_monitor_state.json"


def _load_predictions(league: str = "serie_a") -> Dict[str, Dict]:
    """Load current model predictions keyed by match.

    Args:
        league: League identifier. Serie A uses predictions.json (default),
                other leagues use predictions_{league}.json.
    """
    if league == "serie_a":
        pred_path = UPCOMING_DIR / "predictions.json"
    else:
        pred_path = UPCOMING_DIR / f"predictions_{league}.json"

    if not pred_path.exists():
        return {}

    data = json.load(open(pred_path))
    preds = data.get("predictions", data) if isinstance(data, dict) else data
    if isinstance(preds, list):
        result = {}
        for p in preds:
            if p.get("match"):
                p.setdefault("league", league)
                result[p["match"]] = p
        return result
    return {}


def _load_all_predictions(leagues: List[str] = None) -> Dict[str, Dict]:
    """Load predictions from all active leagues, merged into one dict."""
    if leagues is None:
        leagues = ACTIVE_LEAGUES
    merged = {}
    for league in leagues:
        merged.update(_load_predictions(league))
    return merged


def _load_state() -> Dict:
    """Load monitor state (previously alerted edges, watchlist)."""
    if STATE_PATH.exists():
        try:
            return json.load(open(STATE_PATH))
        except Exception:
            pass
    return {"alerted": {}, "watchlist": {}, "last_poll": None}


def _save_state(state: Dict):
    """Save monitor state."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(STATE_PATH, state, indent=2, default=str)



def _get_pinnacle_odds(bookmakers: list, outcome: str) -> float:
    """Extract Pinnacle odds for a specific outcome."""
    for bm in bookmakers:
        if bm.get("bookmaker", "").lower() in ("pinnacle", "pinnaclesports"):
            return bm.get(outcome, 0)
    return 0


def scan_for_edges(predictions: Dict, odds_data: Dict) -> Dict:
    """Scan current odds against model predictions to find edges.

    Returns:
        {
            "value_bets": [{"match", "market", "selection", "edge_pct", "best_odds", "bookmaker", ...}],
            "watchlist": [{"match", "market", "selection", "edge_pct", "gap_to_threshold", ...}],
            "movements": [{"match", "selection", "old_odds", "new_odds", "direction", ...}],
        }
    """
    value_bets = []
    watchlist = []
    movements = []

    matches = odds_data.get("matches", odds_data)
    if not isinstance(matches, dict):
        return {"value_bets": [], "watchlist": [], "movements": []}

    for match_key, match_odds in matches.items():
        pred = predictions.get(match_key, {})
        if not pred:
            continue

        # Get model probabilities
        probs = pred.get("probabilities", pred.get("betting_probabilities", {}))
        if isinstance(probs, dict):
            model_h = probs.get("home", 0)
            model_d = probs.get("draw", 0)
            model_a = probs.get("away", 0)
        else:
            model_h = pred.get("prob_H", 0)
            model_d = pred.get("prob_D", 0)
            model_a = pred.get("prob_A", 0)

        if model_h + model_d + model_a < 0.5:
            continue

        # Get h2h odds — handle both dict and bookmaker-list formats
        h2h = match_odds.get("h2h", {})
        bookmakers_list = []
        if isinstance(h2h, dict):
            best_h = h2h.get("best_home", h2h.get("home", 0))
            best_d = h2h.get("best_draw", h2h.get("draw", 0))
            best_a = h2h.get("best_away", h2h.get("away", 0))
            bookmakers_list = h2h.get("all_bookmakers", [])
        elif isinstance(h2h, list):
            bookmakers_list = h2h
            best_h = max((bm.get("home", 0) for bm in h2h), default=0)
            best_d = max((bm.get("draw", 0) for bm in h2h), default=0)
            best_a = max((bm.get("away", 0) for bm in h2h), default=0)
        else:
            continue

        # Get Pinnacle for sharp benchmark
        pin_h = pin_d = pin_a = 0
        for bm in bookmakers_list:
            if bm.get("bookmaker", "").lower() in ("pinnacle", "pinnaclesports"):
                pin_h = bm.get("home", 0)
                pin_d = bm.get("draw", 0)
                pin_a = bm.get("away", 0)
                break

        # Remove overround using all 3 Pinnacle outcomes together
        pin_probs = {}
        if pin_h > 1.0 and pin_d > 1.0 and pin_a > 1.0:
            raw_probs = [1.0/pin_h, 1.0/pin_d, 1.0/pin_a]
            total = sum(raw_probs)
            pin_probs = {
                "home": raw_probs[0] / total,
                "draw": raw_probs[1] / total,
                "away": raw_probs[2] / total,
            }

        # Check each selection. Home is the most liquid (and most commonly
        # soft-priced) 1X2 outcome — it must be scanned alongside Draw/Away.
        for selection, model_p, best_odds, pin_odds, market_cat in [
            ("Home", model_h, best_h, pin_h, "1X2_Home"),
            ("Draw", model_d, best_d, pin_d, "1X2_Draw"),
            ("Away", model_a, best_a, pin_a, "1X2_Away"),
        ]:
            if best_odds <= 1.0 or model_p <= 0:
                continue

            # Sharp reference = overround-removed Pinnacle prob when available.
            # FALLBACK (no Pinnacle): de-vig the full best-line 1X2 triplet
            # rather than using 1/best_odds. best_odds is the MOST generous
            # price on the market, so 1/best_odds is the LOWEST implied prob →
            # it biases the edge HIGH and manufactures phantom value exactly
            # when the sharp ref is missing (~35% of matches). Removing the
            # overround from the best-line triplet gives an honest fair prob.
            sharp_implied = pin_probs.get(selection.lower(), 0)
            if sharp_implied <= 0:
                if best_h > 1.0 and best_d > 1.0 and best_a > 1.0:
                    fair = remove_overround([best_h, best_d, best_a])
                    idx = {"home": 0, "draw": 1, "away": 2}[selection.lower()]
                    sharp_implied = fair[idx] if fair else 0
                if sharp_implied <= 0:
                    # Last resort: single-price implied, but FLAG it so a
                    # phantom-edge can't masquerade as a sharp-referenced one.
                    sharp_implied = 1.0 / best_odds
                    bet_info_unsharp = True
                else:
                    bet_info_unsharp = False
            else:
                bet_info_unsharp = False

            edge_pct = ((model_p - sharp_implied) / sharp_implied * 100) if sharp_implied > 0 else 0
            thresholds = EDGE_THRESHOLDS.get(market_cat, {"min": 5.0, "max": 8.0})

            # Find best bookmaker
            best_bm = ""
            for bm in bookmakers_list:
                outcome_key = selection.lower()
                if bm.get(outcome_key, 0) == best_odds:
                    best_bm = bm.get("bookmaker", "")
                    break

            bet_info = {
                "match": match_key,
                "market": "1X2",
                "selection": selection,
                "model_prob": round(model_p, 4),
                "sharp_implied": round(sharp_implied, 4),
                "edge_pct": round(edge_pct, 2),
                "best_odds": round(best_odds, 3),
                "best_bookmaker": best_bm,
                "pinnacle_odds": round(pin_odds, 3) if pin_odds > 0 else None,
                "market_category": market_cat,
                "enabled": thresholds.get("enabled", False),
                # True = no sharp (Pinnacle) reference; fair price is a de-vig
                # of the best-line triplet. Lower-confidence edge — flagged so
                # it can be filtered/down-weighted downstream.
                "no_sharp_ref": bet_info_unsharp,
                "timestamp": now_utc().isoformat(),
            }

            # Reject obviously wrong edges (>50% = model overconfidence or data issue)
            if edge_pct > 50 or edge_pct < -50:
                continue

            in_band = thresholds["min"] <= edge_pct <= thresholds["max"]
            if in_band and thresholds.get("enabled", False):
                value_bets.append(bet_info)          # actionable: in-band AND market enabled
            elif in_band or (0 < edge_pct < thresholds["min"]
                             and edge_pct >= thresholds["min"] - WATCHLIST_PROXIMITY_PP):
                # Disabled-market edge OR near-threshold edge → informational only.
                bet_info["gap_to_threshold"] = round(max(0.0, thresholds["min"] - edge_pct), 2)
                if not thresholds.get("enabled", False):
                    bet_info["note"] = "market disabled in BettingConfig (no proven edge)"
                watchlist.append(bet_info)

        # Check O/U totals
        totals = match_odds.get("totals", [])
        for total in (totals if isinstance(totals, list) else []):
            line = total.get("line", 0)
            if line not in (1.5, 2.5):
                continue

            over_odds = total.get("over", 0)
            if over_odds <= 1.0:
                continue

            # Get model O/U probability from predictions
            # Try multiple key formats (different parts of pipeline use different names)
            model_over = 0
            for key_attempt in [
                f"over_{str(line).replace('.', '_')}",   # over_2_5
                f"over_{str(line).replace('.', '')}",     # over_25
                f"over_{line}",                           # over_2.5
            ]:
                model_over = pred.get(key_attempt, 0)
                if model_over > 0:
                    break

            # Try goal predictions sub-dict
            if model_over <= 0:
                gp = pred.get("goal_predictions", {})
                for key_attempt in [f"over_{line}", f"over_{str(line).replace('.', '_')}"]:
                    model_over = gp.get(key_attempt, 0)
                    if model_over > 0:
                        break

            # Fallback: compute from xG using Poisson
            if model_over <= 0:
                home_xg = pred.get("home_xg", 0)
                away_xg = pred.get("away_xg", 0)
                if home_xg > 0 and away_xg > 0:
                    try:
                        from scipy.stats import poisson
                        total_xg = home_xg + away_xg
                        # P(total goals > line) = 1 - P(total goals <= floor(line))
                        prob_under = 0
                        for h in range(8):
                            for a in range(8):
                                if h + a <= int(line):
                                    prob_under += poisson.pmf(h, home_xg) * poisson.pmf(a, away_xg)
                        model_over = max(0, 1.0 - prob_under)
                    except Exception:
                        pass

            if model_over <= 0:
                continue

            # Use Pinnacle for sharp benchmark if available
            pin_over = pin_under = 0
            for bm in total.get("all_bookmakers", []):
                if "pinnacle" in bm.get("bookmaker", "").lower():
                    pin_over = bm.get("over", 0)
                    pin_under = bm.get("under", 0)
                    break

            # De-vig the Over/Under PAIR. Prefer a Pinnacle pair (both legs
            # from the sharp book) so the fair line isn't a mismatched blend of
            # one book's over with another's under. If no genuine under price
            # exists, SKIP this total — do NOT fabricate ref_under=2.0, which
            # invents an even-money fair line and produces a fake edge (the old
            # behaviour). A missing sharp side means "no opinion", not "50%".
            if pin_over > 1.0 and pin_under > 1.0:
                ref_over, ref_under = pin_over, pin_under   # sharp pair
            else:
                ref_over = over_odds
                ref_under = total.get("under", 0)
                if ref_under <= 1.0:
                    ref_under = pin_under if pin_under > 1.0 else 0

            if ref_over <= 1.0 or ref_under <= 1.0:
                continue  # no honest two-sided price → can't compute a fair line

            true_probs = remove_overround([ref_over, ref_under])
            sharp_implied = true_probs[0] if true_probs else 1.0 / ref_over
            edge_pct = ((model_over - sharp_implied) / sharp_implied * 100) if sharp_implied > 0 else 0
            # The band values were calibrated in _make_bet against the
            # ABSOLUTE percentage-point edge (model_p - sharp_p) * 100, not
            # the relative edge above — classify on the same metric or a
            # relative 21% masquerades as "in the 7-10 band".
            edge_pp = (model_over - sharp_implied) * 100

            thresholds = EDGE_THRESHOLDS.get("O/U_Over", {"min": 6.0, "max": 8.0})
            # Line-aware band, mirroring _make_bet's line_min_edge/line_max_edge.
            band_min = thresholds.get("line_min", {}).get(line, thresholds["min"])
            band_max = thresholds.get("line_max", {}).get(line, thresholds["max"])

            bet_info = {
                "match": match_key,
                "market": f"O/U {line}",
                "selection": f"Over {line}",
                "model_prob": round(model_over, 4),
                "sharp_implied": round(sharp_implied, 4),
                "edge_pct": round(edge_pct, 2),
                "edge_pp": round(edge_pp, 2),
                "best_odds": round(over_odds, 3),
                "best_bookmaker": next(
                    (bm.get("bookmaker", "") for bm in total.get("all_bookmakers", [])
                     if bm.get("over", 0) == over_odds), ""),
                "market_category": "O/U_Over",
                "enabled": thresholds.get("enabled", False),
                "timestamp": now_utc().isoformat(),
            }

            # Reject obviously wrong edges (>50% = model overconfidence or data issue)
            if edge_pct > 50 or edge_pct < -50:
                continue

            in_band = band_min <= edge_pp <= band_max
            if in_band and thresholds.get("enabled", False):
                value_bets.append(bet_info)          # actionable: in-band AND market enabled
            elif in_band or (0 < edge_pp < band_min
                             and edge_pct >= band_min - WATCHLIST_PROXIMITY_PP):
                bet_info["gap_to_threshold"] = round(max(0.0, band_min - edge_pct), 2)
                if not thresholds.get("enabled", False):
                    bet_info["note"] = "market disabled in BettingConfig (no proven edge)"
                watchlist.append(bet_info)

    return {
        "value_bets": sorted(value_bets, key=lambda x: x["edge_pct"], reverse=True),
        "watchlist": sorted(watchlist, key=lambda x: x.get("gap_to_threshold") or 99),
        "scan_time": now_utc().isoformat(),
        "matches_scanned": len(matches),
    }


def scan_live_value(predictions: Dict) -> List[Dict]:
    """Scan live match odds for in-play value opportunities.

    Reads from data/live/YYYY-MM-DD.json (populated by live_monitor.py)
    and checks if current live odds create edge vs model prediction.

    GATED OFF by default (LIVE_MONITORING env, default "0"). In-play polling
    bills 5 Odds-API credits a poll per league in play on the full profile
    (nothing on lean, where there are no live prices) and is only useful if you actually bet
    LIVE. Nicola does not (pre-match only), so this stays off until explicitly
    enabled with LIVE_MONITORING=1 — prevents it silently resuming when the
    Odds API key is renewed. Pre-match scanning (scan_for_edges) is unaffected.
    """
    if os.environ.get("LIVE_MONITORING", "0") != "1":
        return []
    today = now_local().strftime("%Y-%m-%d")
    live_path = DATA_DIR / "live" / f"{today}.json"
    if not live_path.exists():
        return []

    try:
        live_data = json.load(open(live_path))
    except Exception:
        return []

    live_value = []
    matches = live_data.get("matches", live_data)
    if not isinstance(matches, dict):
        return []

    for match_key, match_data in matches.items():
        status = match_data.get("status", "")
        if status not in ("first_half", "second_half", "in_play"):
            continue

        snapshots = match_data.get("snapshots", [])
        if not snapshots:
            continue

        latest = snapshots[-1]
        score = latest.get("score", [0, 0])
        minute = latest.get("min", 0)
        avg_odds = latest.get("avg_odds", {})

        pred = predictions.get(match_key, {})
        if not pred:
            continue

        # Check O/U live value: if game has 1 goal at minute 60,
        # Over 2.5 odds may have drifted to 1.80 but model says 55% over
        total_goals = sum(score)
        goals_needed_25 = max(0, 3 - total_goals)
        minutes_left = max(1, 90 - minute)

        # Simple live O/U model: goals rate from xG, adjusted for current score
        home_xg = pred.get("home_xg", 1.3)
        away_xg = pred.get("away_xg", 1.0)
        total_xg = home_xg + away_xg
        xg_per_min = total_xg / 90

        # Expected remaining goals
        expected_remaining = xg_per_min * minutes_left
        # Probability of scoring N more goals (Poisson)
        from scipy.stats import poisson
        prob_over_25 = 1.0 - poisson.cdf(goals_needed_25 - 1, expected_remaining) if goals_needed_25 > 0 else 1.0

        # Get live Over 2.5 odds. De-vig against the live UNDER when present:
        # in-play margins are wide (books pad live vig heavily), so a raw
        # 1/over implied understates the fair prob and inflates the edge —
        # the worst false positive to surface, since live alerts are URGENT
        # and push fast in-play action. Fall back to raw 1/over only if no
        # under price exists, and flag it.
        live_over_odds = avg_odds.get("over_2_5", 0)
        live_under_odds = avg_odds.get("under_2_5", 0)
        if live_over_odds > 1.0 and prob_over_25 > 0.1:
            no_sharp_ref = True
            if live_under_odds > 1.0:
                fair = remove_overround([live_over_odds, live_under_odds])
                implied = fair[0] if fair else 1.0 / live_over_odds
                no_sharp_ref = False
            else:
                implied = 1.0 / live_over_odds
            edge = ((prob_over_25 - implied) / implied * 100) if implied > 0 else 0

            # Same sanity clamp the pre-match paths use — a >50% live "edge"
            # is a data/model artefact, never a real price.
            if edge > 50 or edge < -50:
                continue

            if edge >= 5.0:
                live_value.append({
                    "match": match_key,
                    "market": "O/U 2.5 LIVE",
                    "selection": f"Over 2.5 (score {score[0]}-{score[1]}, min {minute})",
                    "model_prob": round(prob_over_25, 4),
                    "live_odds": round(live_over_odds, 3),
                    "sharp_implied": round(implied, 4),
                    "edge_pct": round(edge, 2),
                    "minutes_remaining": minutes_left,
                    "goals_needed": goals_needed_25,
                    "no_sharp_ref": no_sharp_ref,
                    "is_live": True,
                    "timestamp": now_utc().isoformat(),
                })

    return live_value


def scan_arbitrage(odds_data: Dict) -> List[Dict]:
    """Detect cross-bookmaker arbitrage opportunities.

    Arb exists when sum of best implied probs across all outcomes < 1.0.
    E.g., Home @2.10 (Pinnacle) + Draw @3.80 (Betfair) + Away @4.50 (1xBet)
    = 47.6% + 26.3% + 22.2% = 96.1% → 3.9% guaranteed profit.
    """
    arbs = []
    matches = odds_data.get("matches", odds_data)
    if not isinstance(matches, dict):
        return []

    for match_key, match_odds in matches.items():
        h2h = match_odds.get("h2h", {})
        if not isinstance(h2h, dict):
            continue

        best_h = h2h.get("best_home", h2h.get("home", 0))
        best_d = h2h.get("best_draw", h2h.get("draw", 0))
        best_a = h2h.get("best_away", h2h.get("away", 0))

        if best_h <= 1.0 or best_d <= 1.0 or best_a <= 1.0:
            continue

        implied_sum = 1.0/best_h + 1.0/best_d + 1.0/best_a
        if implied_sum < 1.0:
            profit_pct = (1.0 - implied_sum) * 100

            # Find which bookmaker offers the best for each
            bm_list = h2h.get("all_bookmakers", [])
            best_h_bm = best_d_bm = best_a_bm = ""
            for bm in bm_list:
                if bm.get("home", 0) == best_h:
                    best_h_bm = bm.get("bookmaker", "")
                if bm.get("draw", 0) == best_d:
                    best_d_bm = bm.get("bookmaker", "")
                if bm.get("away", 0) == best_a:
                    best_a_bm = bm.get("bookmaker", "")

            arbs.append({
                "match": match_key,
                "profit_pct": round(profit_pct, 2),
                "implied_sum": round(implied_sum, 4),
                "home": {"odds": best_h, "bookmaker": best_h_bm},
                "draw": {"odds": best_d, "bookmaker": best_d_bm},
                "away": {"odds": best_a, "bookmaker": best_a_bm},
            })

    return sorted(arbs, key=lambda x: x["profit_pct"], reverse=True)


def scan_sharp_consensus(odds_data: Dict) -> List[Dict]:
    """Detect when sharp bookmakers disagree with each other.

    Tracks Pinnacle vs Betfair vs Matchbook. When they diverge significantly,
    it may signal an information asymmetry or a pricing error at one sharp book.
    """
    SHARP_BOOKS = {"Pinnacle", "Betfair Sportsbook", "Matchbook", "LowVig.ag"}
    alerts = []
    matches = odds_data.get("matches", odds_data)
    if not isinstance(matches, dict):
        return []

    for match_key, match_odds in matches.items():
        h2h = match_odds.get("h2h", {})
        bm_list = h2h.get("all_bookmakers", []) if isinstance(h2h, dict) else h2h if isinstance(h2h, list) else []

        sharp_odds = {}
        for bm in bm_list:
            name = bm.get("bookmaker", "")
            if name in SHARP_BOOKS:
                sharp_odds[name] = {
                    "home": bm.get("home", 0),
                    "draw": bm.get("draw", 0),
                    "away": bm.get("away", 0),
                }

        if len(sharp_odds) < 2:
            continue

        # Check each outcome for divergence between sharps
        for outcome in ["home", "draw", "away"]:
            values = [(name, data[outcome]) for name, data in sharp_odds.items() if data[outcome] > 1.0]
            if len(values) < 2:
                continue

            odds_vals = [v for _, v in values]
            spread = max(odds_vals) - min(odds_vals)
            if spread > 0.20:  # >0.20 odds difference between sharp books
                highest = max(values, key=lambda x: x[1])
                lowest = min(values, key=lambda x: x[1])
                alerts.append({
                    "match": match_key,
                    "outcome": outcome,
                    "spread": round(spread, 3),
                    "highest": {"bookmaker": highest[0], "odds": highest[1]},
                    "lowest": {"bookmaker": lowest[0], "odds": lowest[1]},
                    "all_sharps": {name: data[outcome] for name, data in sharp_odds.items()},
                })

    return sorted(alerts, key=lambda x: x["spread"], reverse=True)


def run_scan(fetch_fresh: bool = True, leagues: List[str] = None) -> Dict:
    """Run a single edge scan cycle across all active leagues.

    Args:
        fetch_fresh: If True, fetch fresh odds from API (3 credits per league:
                     h2h, totals and spreads at one region). If False, use
                     cached/existing odds data (free). On the lean Odds API
                     profile a fresh fetch is never made: the scan reads the
                     odds on disk.
        leagues: List of leagues to scan. Defaults to ACTIVE_LEAGUES.
    """
    if leagues is None:
        leagues = ACTIVE_LEAGUES
    if fetch_fresh:
        from scripts.data.odds_fetcher import lean_blocks
        if lean_blocks("edge-scan odds snapshot"):
            fetch_fresh = False

    # Load predictions from all active leagues
    predictions = _load_all_predictions(leagues)
    if not predictions:
        log.warning("No predictions available — skip scan")
        return {"error": "no_predictions"}

    # Aggregate odds from all leagues
    all_odds = {}
    for league in leagues:
        if fetch_fresh:
            try:
                from scripts.data.odds_fetcher import fetch_snapshot
                league_odds = fetch_snapshot(league=league)
                log.info("Fresh %s odds snapshot fetched", league)
            except Exception as e:
                log.warning("Fresh fetch failed for %s: %s — using cached", league, e)
                league_odds = _load_cached_odds(league)
        else:
            league_odds = _load_cached_odds(league)

        if league_odds:
            # Merge matches from this league's odds
            matches = league_odds.get("matches", league_odds)
            if isinstance(matches, dict):
                all_odds.update(matches)

    if not all_odds:
        log.warning("No odds data available")
        return {"error": "no_odds"}

    odds_data = {"matches": all_odds}

    # Scan for pre-match edges
    scan_result = scan_for_edges(predictions, odds_data)

    # Scan for live value
    live_value = scan_live_value(predictions)
    if live_value:
        scan_result["live_value"] = live_value

    # Scan for arbitrage opportunities
    arbs = scan_arbitrage(odds_data)
    if arbs:
        scan_result["arbitrage"] = arbs
        log.info("Found %d arbitrage opportunities", len(arbs))

    # Scan for sharp book disagreements
    sharp_alerts = scan_sharp_consensus(odds_data)
    if sharp_alerts:
        scan_result["sharp_divergence"] = sharp_alerts

    # Load state and check for NEW alerts
    state = _load_state()
    new_value = []
    new_watchlist = []
    improved_odds = []

    for bet in scan_result.get("value_bets", []):
        key = f"{bet['match']}_{bet['selection']}_{bet['market']}"
        prev = state["alerted"].get(key)
        if prev is None:
            new_value.append(bet)
            state["alerted"][key] = bet
        elif bet["best_odds"] > prev.get("best_odds", 0) + MIN_ODDS_MOVE:
            # Odds improved since last alert
            bet["prev_odds"] = prev.get("best_odds", 0)
            bet["odds_improvement"] = round(bet["best_odds"] - prev["best_odds"], 3)
            improved_odds.append(bet)
            state["alerted"][key] = bet

    for bet in scan_result.get("watchlist", []):
        key = f"{bet['match']}_{bet['selection']}_{bet['market']}"
        if key not in state["watchlist"]:
            new_watchlist.append(bet)
            state["watchlist"][key] = bet

    state["last_poll"] = now_utc().isoformat()
    _save_state(state)

    # Send notifications for new discoveries
    _notify_discoveries(new_value, new_watchlist, improved_odds, live_value)

    scan_result["new_value_bets"] = new_value
    scan_result["new_watchlist"] = new_watchlist
    scan_result["improved_odds"] = improved_odds
    scan_result["live_value"] = live_value

    # Save scan result
    out_path = BETTING_DIR / "edge_scan_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, scan_result, indent=2, default=str)

    return scan_result


def _load_cached_odds(league: str = "serie_a") -> Dict:
    """Load most recent odds from cache (no API cost).

    Args:
        league: League identifier. Serie A uses odds_full.json (default),
                other leagues use odds_full_{league}.json.
    """
    if league == "serie_a":
        odds_path = UPCOMING_DIR / "odds_full.json"
    else:
        odds_path = UPCOMING_DIR / f"odds_full_{league}.json"

    if odds_path.exists():
        try:
            return json.load(open(odds_path))
        except Exception:
            pass

    # Fallback: try bookmakers snapshot (Serie A only)
    if league == "serie_a":
        bm_path = UPCOMING_DIR / "odds_bookmakers.json"
        if bm_path.exists():
            try:
                return json.load(open(bm_path))
            except Exception:
                pass
    return {}


def _notify_discoveries(new_value: list, new_watchlist: list,
                        improved: list, live_value: list):
    """Send notifications for new edge discoveries."""
    try:
        from scripts.pipeline.notify import PRIORITY_NORMAL, PRIORITY_URGENT, TgMsg, notify
    except ImportError:
        log.debug("Notification system not available")
        return

    # New value bets — highest priority
    if new_value:
        tg = TgMsg()
        tg.title(f"{len(new_value)} New Value Bet{'s' if len(new_value) > 1 else ''}", emoji="\U0001f4b0")
        tg.blank()
        for bet in new_value[:5]:
            edge = bet["edge_pct"]
            tg.raw(f"\u2705 <b>{bet['match']}</b>")
            tg.raw(f"  {bet['selection']} @{bet['best_odds']:.2f} "
                   f"({bet.get('best_bookmaker', '?')}) | "
                   f"Edge: <b>{edge:+.1f}%</b>")
            tg.blank()

        notify(
            message=f"{len(new_value)} new value bet(s) found between pipeline runs",
            title="New Value Discovered",
            level="success",
            category="betting",
            tg_html=tg.build(),
            priority=PRIORITY_URGENT,
        )

    # Improved odds
    if improved:
        tg = TgMsg()
        tg.title("Odds Improved", emoji="\U0001f4c8")
        tg.blank()
        for bet in improved[:3]:
            tg.raw(f"\u2b06\ufe0f <b>{bet['match']}</b> {bet['selection']}")
            tg.raw(f"  @{bet.get('prev_odds', 0):.2f} \u2192 @{bet['best_odds']:.2f} "
                   f"(+{bet.get('odds_improvement', 0):.2f})")
            tg.blank()

        notify(
            message=f"{len(improved)} bet(s) have improved odds",
            title="Odds Improved",
            level="info",
            category="betting",
            tg_html=tg.build(),
        )

    # Watchlist — lower priority
    if new_watchlist:
        tg = TgMsg()
        tg.title(f"{len(new_watchlist)} Approaching Value", emoji="\U0001f440")
        tg.blank()
        for bet in new_watchlist[:3]:
            gap = bet.get("gap_to_threshold", 0)
            tg.raw(f"\u23f3 {bet['match']} {bet['selection']}")
            tg.raw(f"  Edge: {bet['edge_pct']:+.1f}% ({gap:.1f}pp from threshold)")
            tg.blank()

        notify(
            message=f"{len(new_watchlist)} match(es) approaching value threshold",
            title="Watchlist Update",
            level="info",
            category="betting",
            tg_html=tg.build(),
            priority=PRIORITY_NORMAL,
        )

    # Live value — urgent
    if live_value:
        tg = TgMsg()
        tg.title(f"Live Value Found!", emoji="\u26a1")
        tg.blank()
        for bet in live_value[:3]:
            tg.raw(f"\U0001f534 LIVE: <b>{bet['match']}</b>")
            tg.raw(f"  {bet['selection']} @{bet['live_odds']:.2f} | "
                   f"Edge: <b>{bet['edge_pct']:+.1f}%</b> | "
                   f"{bet['minutes_remaining']}min left")
            tg.blank()

        notify(
            message=f"Live in-play value detected!",
            title="LIVE VALUE",
            level="success",
            category="live",
            tg_html=tg.build(),
            priority=PRIORITY_URGENT,
        )


def run_daemon(interval_seconds: int = 900, max_hours: float = 18):
    """Run continuous polling daemon.

    Args:
        interval_seconds: Seconds between polls (default 15 min)
        max_hours: Max runtime hours (default 18h, avoids overnight waste)

    The daemon exists to poll fresh odds. On the lean Odds API profile that is
    switched off, so it returns at once: the launchd job stays installed and
    costs one INFO line a day.
    """
    from scripts.data.odds_fetcher import lean_blocks
    if lean_blocks("edge scanner daemon"):
        return

    log.info("Starting edge monitor daemon (interval=%ds, max=%.0fh)",
             interval_seconds, max_hours)

    start = time.time()
    max_seconds = max_hours * 3600
    poll_count = 0

    while time.time() - start < max_seconds:
        poll_count += 1
        try:
            # Only fetch fresh odds every other poll to save credits
            fetch_fresh = (poll_count % 2 == 1)
            result = run_scan(fetch_fresh=fetch_fresh)

            n_value = len(result.get("new_value_bets", []))
            n_watch = len(result.get("new_watchlist", []))
            n_live = len(result.get("live_value", []))
            n_improved = len(result.get("improved_odds", []))

            log.info("Poll #%d: %d new value, %d watchlist, %d improved, %d live | "
                     "total value=%d, total watchlist=%d",
                     poll_count, n_value, n_watch, n_improved, n_live,
                     len(result.get("value_bets", [])),
                     len(result.get("watchlist", [])))

        except Exception as e:
            log.error("Poll #%d failed: %s", poll_count, e)

        time.sleep(interval_seconds)

    log.info("Edge monitor daemon stopped after %.1fh (%d polls)",
             (time.time() - start) / 3600, poll_count)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(description="Continuous odds edge monitor")
    parser.add_argument("--once", action="store_true", help="Single scan, then exit")
    parser.add_argument("--daemon", action="store_true", help="Continuous polling mode")
    parser.add_argument("--dry-run", action="store_true", help="Use cached odds only (no API)")
    parser.add_argument("--interval", type=int, default=900, help="Poll interval in seconds (default 900)")
    parser.add_argument("--max-hours", type=float, default=18, help="Max daemon runtime hours")
    parser.add_argument("--if-match-day", action="store_true",
                        help="Exit 0 immediately when no active-league match is scheduled "
                             "today. Lets launchd fire this daily while polling credits are "
                             "only spent on match days (the /events check itself is free).")
    args = parser.parse_args()

    if args.daemon:
        from scripts.data.odds_fetcher import is_lean
        if is_lean():
            run_daemon(interval_seconds=args.interval, max_hours=args.max_hours)  # logs why and returns
            sys.exit(0)

    if args.if_match_day:
        from scripts.pipeline.scheduler import is_match_day
        if not is_match_day():
            log.info("Not a match day — exiting without polling (--if-match-day)")
            sys.exit(0)

    if args.daemon:
        run_daemon(interval_seconds=args.interval, max_hours=args.max_hours)
    else:
        result = run_scan(fetch_fresh=not args.dry_run)
        print(f"\nEdge scan complete:")
        print(f"  Matches scanned: {result.get('matches_scanned', 0)}")
        print(f"  Value bets: {len(result.get('value_bets', []))}")
        print(f"  Watchlist: {len(result.get('watchlist', []))}")
        print(f"  Improved odds: {len(result.get('improved_odds', []))}")
        print(f"  Live value: {len(result.get('live_value', []))}")

        for bet in result.get("value_bets", []):
            print(f"\n  \u2705 {bet['match']} | {bet['selection']} @{bet['best_odds']:.2f}")
            print(f"     Edge: {bet['edge_pct']:+.1f}% | Model: {bet['model_prob']:.1%}")

        for bet in result.get("watchlist", []):
            print(f"\n  \u23f3 {bet['match']} | {bet['selection']} @{bet['best_odds']:.2f}")
            print(f"     Edge: {bet['edge_pct']:+.1f}% (need {bet.get('gap_to_threshold', 0):.1f}pp more)")

        for bet in result.get("live_value", []):
            print(f"\n  \u26a1 LIVE: {bet['match']} | {bet['selection']} @{bet['live_odds']:.2f}")
            print(f"     Edge: {bet['edge_pct']:+.1f}% | {bet['minutes_remaining']}min left")
