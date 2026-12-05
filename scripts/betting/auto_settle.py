#!/usr/bin/env python3
"""AUTO-SETTLE ORCHESTRATOR — Fetch results, settle bets, track P&L, alert on drift.

Single entry point for daily post-match processing. Designed for cron or manual use.

What it does:
  1. Fetches completed match scores via Odds API
  2. Auto-settles pending bets in the journal
  3. Appends settlement snapshot to P&L time-series (pnl_history.json)
  4. Computes rolling performance metrics (ROI, win rate, CLV)
  5. Compares rolling ROI against backtest baselines
  6. Generates a daily report with alert flags

Usage:
    python -m scripts.betting.auto_settle              # Fetch & settle & report
    python -m scripts.betting.auto_settle --report      # Report only (no API call)
    python -m scripts.betting.auto_settle --days 5      # Look back 5 days
    python -m scripts.betting.auto_settle --dry-run     # Show what would settle, don't write

API cost: none. Results come from ESPN (results_fetcher), not the Odds API.
"""

import json
import logging
import math
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import DATA_DIR
from scripts.utils.match_timing import now_local, now_utc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ─── Paths ───
BETTING_DIR = DATA_DIR / "betting"
PNL_HISTORY_FILE = BETTING_DIR / "pnl_history.json"
DRIFT_ALERTS_FILE = BETTING_DIR / "drift_alerts.json"

# ─── Drift check ───
# The record read here is the one of the models actually betting: real bets
# placed since market_promotion.INCUMBENT_LIVE_FROM. Until 2026-12-05 it was the
# last 50 settled bets whoever placed them, judged against a typed-in backtest
# baseline (ROI 12.7%, accuracy 53.8%, "expected ~46%" wins, all from the 1X2
# models retired in April) and a rule that read a positive price-vs-close as
# "variance on intact edge". With the incumbents on paper the real journal takes
# no bet, so that window was the September record of retired models for good:
# a warning that could never clear, about models that no longer exist.
# The bar is break-even with a significance test, the gate's own shape
# (market_promotion.PROMOTION_BAR); the gate, not this check, moves money.
MIN_BETS_FOR_ALERT = 20      # below this the record says nothing either way
ROLLING_WINDOW = 50          # the last N settled bets since go-live
DRIFT_Z_CRITICAL = -2.0      # ROI below break-even and this far outside noise


# =============================================================================
# P&L HISTORY
# =============================================================================

def _load_pnl_history() -> List[Dict]:
    """Load P&L time-series."""
    if PNL_HISTORY_FILE.exists():
        try:
            with open(PNL_HISTORY_FILE) as f:
                return json.load(f)
        except Exception as e:
            log.warning("Failed to load P&L history: %s", e)
    return []


def _save_pnl_history(history: List[Dict]):
    """Save P&L time-series."""
    from config.settings import atomic_write_json
    atomic_write_json(PNL_HISTORY_FILE, history)


def append_pnl_snapshot(settlement_summary: Dict, stats: Dict) -> Dict:
    """Append a snapshot to the P&L time-series after settlement.

    Each snapshot records the state of the betting system at a point in time,
    enabling cumulative P&L charts and performance tracking.
    """
    history = _load_pnl_history()

    snapshot = {
        "timestamp": now_utc().isoformat(),
        "date": now_local().strftime("%Y-%m-%d"),
        # Settlement details
        "settled_this_run": settlement_summary.get("settled", 0),
        "won_this_run": settlement_summary.get("won", 0),
        "lost_this_run": settlement_summary.get("lost", 0),
        "push_this_run": settlement_summary.get("push", 0),
        "profit_this_run": settlement_summary.get("profit", 0.0),
        # Cumulative state
        "total_bets": stats.get("total_bets", 0),
        "total_settled": stats.get("settled", 0),
        "total_pending": stats.get("pending", 0),
        "total_won": stats.get("won", 0),
        "total_lost": stats.get("lost", 0),
        "total_pushes": stats.get("pushes", 0),
        "total_staked": stats.get("total_staked", 0.0),
        "cumulative_profit": stats.get("total_profit", 0.0),
        "roi_pct": stats.get("roi_pct", 0.0),
        "clv_avg_pct": stats.get("clv_avg_pct", 0.0),
        # Balance
        "balance": settlement_summary.get("new_balance", 0.0),
    }

    history.append(snapshot)
    _save_pnl_history(history)
    return snapshot


# =============================================================================
# ROLLING METRICS
# =============================================================================

def _go_live() -> str:
    from scripts.betting.market_promotion import INCUMBENT_LIVE_FROM
    return INCUMBENT_LIVE_FROM


def _roi_z(recent: List[Dict]) -> float | None:
    """t-statistic of the per-bet return (profit / stake) against break-even."""
    returns = [(b.get("profit") or 0) / b["stake"] for b in recent
               if (b.get("stake") or 0) > 0 and b.get("status") in ("won", "lost")]
    n = len(returns)
    if n < 2:
        return None
    mean = sum(returns) / n
    var = sum((r - mean) ** 2 for r in returns) / (n - 1)
    return mean / math.sqrt(var / n) if var > 0 else None


def compute_rolling_metrics(window: int = ROLLING_WINDOW, since: str | None = None) -> Dict:
    """Rolling performance over the last N settled bets placed since ``since``
    (default: the go-live of the models actually betting).

    Returns rolling ROI with its z against break-even, win rate, avg edge,
    price-vs-close CLV, line-movement CLV and streak info.
    """
    from scripts.utils.match_timing import to_utc

    since = since if since is not None else _go_live()
    try:
        from scripts.betting.bet_journal import get_settled_bets
        settled = get_settled_bets()
    except Exception:
        return {"error": "Could not load settled bets"}

    start = to_utc(since) if since else None
    if start is not None:
        # an undated bet cannot be shown to be the current models': it is left out
        settled = [b for b in settled if (placed := to_utc(b.get("placed_at"))) is not None and placed >= start]

    if not settled:
        return {"n_bets": 0, "since": since, "message": "No settled bets"}

    recent = settled[-window:]
    n = len(recent)

    total_staked = sum(b.get("stake", 0) or 0 for b in recent)
    total_profit = sum(b.get("profit", 0) or 0 for b in recent)
    wins = sum(1 for b in recent if b.get("status") == "won")
    losses = sum(1 for b in recent if b.get("status") == "lost")
    pushes = sum(1 for b in recent if b.get("status") == "push")

    roi = (total_profit / total_staked * 100) if total_staked > 0 else 0.0
    decided = wins + losses
    win_rate = (wins / decided * 100) if decided > 0 else 0.0

    # Average edge at time of bet
    edges = [b.get("edge_pct", 0) or 0 for b in recent if b.get("edge_pct")]
    avg_edge = (sum(edges) / len(edges)) if edges else 0.0

    # CLV. clv_pct is OUR best-of-N entry price against one book's close, so it
    # carries the price-shopping margin (near-always positive, says nothing of
    # movement); clv_move_pct is the same book at both ends, the line itself.
    clv_vals = [b.get("clv_pct", 0) for b in recent if b.get("clv_pct") is not None]
    avg_clv = (sum(clv_vals) / len(clv_vals)) if clv_vals else None
    move_vals = [b["clv_move_pct"] for b in recent if b.get("clv_move_pct") is not None]
    avg_clv_move = (sum(move_vals) / len(move_vals)) if move_vals else None
    positive_clv_pct = (
        sum(1 for c in clv_vals if c > 0) / len(clv_vals) * 100
    ) if clv_vals else None

    # Current streak
    streak_type = None
    streak_len = 0
    for b in reversed(recent):
        s = b.get("status")
        if s == "push":
            continue
        if streak_type is None:
            streak_type = s
            streak_len = 1
        elif s == streak_type:
            streak_len += 1
        else:
            break

    # By market
    by_market = {}
    for b in recent:
        m = b.get("market", "unknown")
        if m not in by_market:
            by_market[m] = {"bets": 0, "profit": 0.0, "staked": 0.0}
        by_market[m]["bets"] += 1
        by_market[m]["profit"] += b.get("profit", 0) or 0
        by_market[m]["staked"] += b.get("stake", 0) or 0
    for m in by_market:
        s = by_market[m]["staked"]
        by_market[m]["roi"] = round(by_market[m]["profit"] / s * 100, 1) if s > 0 else 0

    return {
        "window": window,
        "n_bets": n,
        "total_staked": round(total_staked, 2),
        "total_profit": round(total_profit, 2),
        "roi_pct": round(roi, 2),
        "win_rate": round(win_rate, 1),
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "avg_edge": round(avg_edge, 2),
        "avg_clv": round(avg_clv, 2) if avg_clv is not None else None,
        "avg_clv_move": round(avg_clv_move, 2) if avg_clv_move is not None else None,
        "n_clv_move": len(move_vals),
        "roi_z": (round(z, 2) if (z := _roi_z(recent)) is not None else None),
        "since": since,
        "positive_clv_pct": round(positive_clv_pct, 1) if positive_clv_pct is not None else None,
        "streak": f"{streak_len}{streak_type[0].upper()}" if streak_type else "—",
        "by_market": by_market,
    }


# =============================================================================
# DRIFT DETECTION
# =============================================================================

def check_performance_drift(rolling: Dict) -> List[Dict]:
    """Is the record of the models actually betting below break-even?

    Returns list of alert dicts: {level, metric, actual, message}
    Levels: INFO, WARNING, CRITICAL

    ROI against break-even with its t-statistic: CRITICAL when it is negative
    and outside noise (z <= DRIFT_Z_CRITICAL), WARNING when negative inside
    noise, INFO otherwise. A negative price-vs-close is a WARNING on its own
    (our best price lost to one book's close: the line moved against us by more
    than the shopping margin); a positive one is reported and proves nothing.
    """
    alerts = []
    n_bets = rolling.get("n_bets", 0)
    since = str(rolling.get("since") or "")[:10]
    scope = f" since go-live ({since})" if since else ""

    if n_bets < MIN_BETS_FOR_ALERT:
        alerts.append({
            "level": "INFO",
            "metric": "sample_size",
            "message": f"Only {n_bets} settled bets{scope} — need {MIN_BETS_FOR_ALERT}+ for drift alerts",
        })
        return alerts

    roi = rolling.get("roi_pct", 0)
    z = rolling.get("roi_z")
    z_txt = f"z {z:+.2f}" if z is not None else "z n/a"
    record = f"Rolling ROI {roi:+.1f}% on the last {n_bets} bets{scope} ({z_txt} against break-even)"
    if roi < 0 and z is not None and z <= DRIFT_Z_CRITICAL:
        alerts.append({"level": "CRITICAL", "metric": "roi", "actual": roi, "z": z,
                       "message": f"{record} — below break-even and outside noise"})
    elif roi < 0:
        alerts.append({"level": "WARNING", "metric": "roi", "actual": roi, "z": z,
                       "message": f"{record} — below break-even, inside noise"})
    else:
        alerts.append({"level": "INFO", "metric": "roi", "actual": roi, "z": z, "message": record})

    avg_clv = rolling.get("avg_clv")
    if avg_clv is not None:
        move = rolling.get("avg_clv_move")
        move_txt = (f"; the line itself moved {move:+.2f}pp on {rolling.get('n_clv_move', 0)} same-book bets"
                    if move is not None else "; no same-book closing prices to read movement from")
        if avg_clv < 0:
            alerts.append({
                "level": "WARNING",
                "metric": "clv",
                "actual": avg_clv,
                "message": (f"Entry price {avg_clv:+.1f}% against the close: our best price lost to one "
                            f"book's closing price{move_txt}"),
            })
        else:
            alerts.append({
                "level": "INFO",
                "metric": "clv",
                "actual": avg_clv,
                "message": (f"Entry price {avg_clv:+.1f}% against the close (includes the price-shopping "
                            f"margin, not evidence of edge){move_txt}"),
            })

    # Losing streak detection
    streak = rolling.get("streak", "")
    if streak and streak.endswith("L"):
        try:
            streak_len = int(streak[:-1])
            if streak_len >= 8:
                alerts.append({
                    "level": "WARNING",
                    "metric": "streak",
                    "actual": streak_len,
                    "message": f"Current losing streak of {streak_len} — consider pausing if > 10",
                })
        except ValueError:
            pass

    return alerts


def _save_drift_alerts(alerts: List[Dict]):
    """Persist drift alerts for external monitoring."""
    data = {
        "checked_at": now_utc().isoformat(),
        "alerts": alerts,
        "has_critical": any(a["level"] == "CRITICAL" for a in alerts),
        "has_warning": any(a["level"] == "WARNING" for a in alerts),
    }
    from config.settings import atomic_write_json
    atomic_write_json(DRIFT_ALERTS_FILE, data)


# =============================================================================
# DAILY REPORT
# =============================================================================

def print_daily_report(
    settlement_summary: Dict | None,
    rolling: Dict,
    alerts: List[Dict],
    pnl_snapshot: Dict | None = None,
):
    """Print a concise daily report to stdout."""
    print()
    print("=" * 60)
    print("  DAILY BETTING REPORT")
    print(f"  {now_local().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    # Settlement results
    if settlement_summary and settlement_summary.get("settled", 0) > 0:
        s = settlement_summary
        print(f"\n  TODAY'S SETTLEMENTS: {s['settled']} bets")
        print(f"    Won: {s['won']}  Lost: {s['lost']}  Push: {s.get('push', 0)}")
        profit = s.get("profit", 0)
        print(f"    P&L: {'+'if profit >= 0 else ''}${profit:.2f}")
        print(f"    Balance: ${s.get('new_balance', 0):.2f}")
    elif settlement_summary:
        pending = settlement_summary.get("pending", 0)
        print(f"\n  No bets settled today ({pending} still pending)")
    else:
        print("\n  (Report only — no settlement run)")

    # Rolling performance
    n = rolling.get("n_bets", 0)
    if n > 0:
        print(f"\n  ROLLING PERFORMANCE since go-live {str(rolling.get('since') or '')[:10]} "
              f"(last {rolling.get('window', ROLLING_WINDOW)} bets, actual {n}):")
        z = rolling.get("roi_z")
        print(f"    ROI:      {rolling['roi_pct']:+.1f}%  ({'z %+.2f' % z if z is not None else 'z n/a'} against break-even)")
        print(f"    Win Rate: {rolling['win_rate']:.1f}%")
        push_str = f"-{rolling['pushes']}P" if rolling.get('pushes') else ''
        print(f"    Record:   {rolling['wins']}W-{rolling['losses']}L{push_str}")
        print(f"    Profit:   {'+'if rolling['total_profit'] >= 0 else ''}"
              f"${rolling['total_profit']:.2f} on ${rolling['total_staked']:.2f} staked")
        print(f"    Avg Edge: {rolling['avg_edge']:.1f}%")
        if rolling.get("avg_clv") is not None:
            print(f"    Avg CLV:  {rolling['avg_clv']:+.1f}%  "
                  f"({rolling.get('positive_clv_pct', 0):.0f}% positive)")
        else:
            print(f"    Avg CLV:  N/A (no closing odds tracked)")
        print(f"    Streak:   {rolling.get('streak', '—')}")

        # By market
        by_market = rolling.get("by_market", {})
        if by_market:
            print(f"\n    By Market:")
            for m, d in sorted(by_market.items(), key=lambda x: -x[1]["bets"]):
                print(f"      {m:<8}  {d['bets']:>3} bets  ROI: {d['roi']:+.1f}%  "
                      f"P&L: {'+'if d['profit'] >= 0 else ''}${d['profit']:.2f}")

    # Alerts
    critical = [a for a in alerts if a["level"] == "CRITICAL"]
    warnings = [a for a in alerts if a["level"] == "WARNING"]
    infos = [a for a in alerts if a["level"] == "INFO"]

    if critical or warnings:
        print(f"\n  {'!'*50}")
        print(f"  ALERTS:")
        for a in critical:
            print(f"    [CRITICAL] {a['message']}")
        for a in warnings:
            print(f"    [WARNING]  {a['message']}")
        print(f"  {'!'*50}")
    else:
        print(f"\n  STATUS: All metrics within acceptable range")
        for a in infos:
            if a["metric"] != "sample_size":
                print(f"    [OK] {a['message']}")

    # P&L trend (from history)
    pnl_history = _load_pnl_history()
    if len(pnl_history) >= 3:
        recent_3 = pnl_history[-3:]
        profits = [s.get("profit_this_run", 0) for s in recent_3]
        dates = [s.get("date", "?") for s in recent_3]
        print(f"\n  RECENT RUNS:")
        for d, p in zip(dates, profits):
            emoji = "+" if p >= 0 else ""
            print(f"    {d}: {emoji}${p:.2f}")

    print()
    print("=" * 60)


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

def run(
    days_from: int = 3,
    dry_run: bool = False,
    report_only: bool = False,
) -> Dict:
    """Main orchestration: settle → track → check → report.

    Args:
        days_from: Days to look back for results (API param)
        dry_run: If True, show what would settle without writing
        report_only: If True, skip settlement, just show current state

    Returns:
        Dict with settlement_summary, rolling_metrics, drift_alerts
    """
    settlement_summary = None
    pnl_snapshot = None
    completed_results = {}  # Shared across steps for parlay settlement

    # ── Step 1: Settle ──
    if not report_only:
        try:
            from scripts.data.results_fetcher import fetch_scores, parse_scores, save_results, settle_bets

            log.info("Fetching scores (last %d days)...", days_from)
            raw_scores = fetch_scores(days_from=days_from)

            if raw_scores:
                results = parse_scores(raw_scores)
                completed = {k: v for k, v in results.items() if v.get("completed")}
                completed_results = completed
                log.info("Found %d completed matches", len(completed))

                if completed:
                    save_results(results)

                    if dry_run:
                        # Show what would settle without writing
                        from scripts.betting.bet_journal import get_pending_bets
                        pending = get_pending_bets()
                        would_settle = []
                        for bet in pending:
                            match_key = bet.get("match", "")
                            if match_key in completed:
                                would_settle.append(bet)
                        settlement_summary = {
                            "settled": 0,
                            "would_settle": len(would_settle),
                            "pending": len(pending),
                            "dry_run": True,
                        }
                        if would_settle:
                            log.info("DRY RUN — would settle %d bets:", len(would_settle))
                            for b in would_settle:
                                r = completed[b["match"]]
                                log.info("  %s | %s @ %.2f | Score: %d-%d",
                                         b["match"], b.get("selection", "?"),
                                         b.get("odds", 0),
                                         r["home_score"], r["away_score"])
                    else:
                        settlement_summary = settle_bets(completed)
                    # Paper track: grade gated-league paper bets against the
                    # same results. Separate journal — no bankroll contact.
                    if not dry_run:
                        try:
                            from scripts.betting.bet_journal import settle_paper_bets
                            paper_summary = settle_paper_bets(completed)
                            # The paper record is what moves an incumbent from
                            # paper to real stakes (market_promotion rung zero):
                            # score the gate when it changed, like the two real
                            # settlement paths do. Idempotent.
                            if paper_summary.get("settled"):
                                from scripts.betting.market_promotion import evaluate_promotions
                                evaluate_promotions()
                        except Exception as e:
                            log.warning("Paper settle failed: %s", e)
                        # Pick journal: full-time markets now, first-half and
                        # player props once the timeline / player stats land.
                        try:
                            from scripts.betting.picks import settle_picks
                            settle_picks(completed)
                        except Exception as e:
                            log.warning("Picks settle failed: %s", e)
                        # In-play paper engine: the walk-forward backtest
                        # (gate, shrink weight the live hook reads) refreshes
                        # from the newly settled matchdays.
                        try:
                            from scripts.betting.inplay import backtest as inplay_backtest
                            rep = inplay_backtest(write=True)
                            log.info("In-play backtest refreshed: skill=%s gate=%s w=%s",
                                     rep.get("skill_vs_inplay_market_1x2"), rep.get("passes_gate"),
                                     (rep.get("shrink") or {}).get("w_latest"))
                        except Exception as e:
                            log.warning("In-play backtest refresh failed: %s", e)
                else:
                    settlement_summary = {"settled": 0, "pending": 0, "message": "No completed matches"}
            else:
                settlement_summary = {"settled": 0, "message": "No scores from API"}

        except Exception as e:
            log.error("Settlement failed: %s", e)
            settlement_summary = {"settled": 0, "error": str(e)}

    # ── Step 2: Track P&L ──
    try:
        from scripts.betting.bet_journal import get_journal_stats
        stats = get_journal_stats()

        if settlement_summary and settlement_summary.get("settled", 0) > 0 and not dry_run:
            pnl_snapshot = append_pnl_snapshot(settlement_summary, stats)
            log.info("P&L snapshot saved (cumulative: $%.2f, ROI: %.1f%%)",
                     stats.get("total_profit", 0), stats.get("roi_pct", 0))
            # Update bankroll.json from journal (derived, not source of truth)
            try:
                from scripts.betting.bankroll_loader import compute_current_bankroll, update_bankroll_json
                balance_info = compute_current_bankroll()
                update_bankroll_json(balance_info)
            except Exception as e:
                log.warning("Failed to update bankroll.json: %s", e)
    except Exception as e:
        log.warning("P&L tracking failed: %s", e)
        stats = {}

    # ── Step 2b: Settle parlays ──
    if completed_results and not dry_run:
        try:
            from scripts.betting.parlay_tracker import settle_parlays
            n_parlay_settled = settle_parlays(completed_results)
            if n_parlay_settled > 0:
                log.info("Settled %d parlay(s) in tracker", n_parlay_settled)
        except Exception as e:
            log.warning("Parlay tracker settlement failed: %s", e)

    # ── Step 2c: Score predictions against results ──
    if completed_results and not dry_run:
        try:
            from scripts.betting.prediction_tracker import (
                compute_draw_edge_pnl,
                compute_metrics,
                load_predictions,
                load_tracker,
                save_tracker,
                score_predictions,
            )
            predictions = load_predictions()
            scored = score_predictions(predictions, completed_results)
            if scored:
                metrics = compute_metrics(scored)
                draw_pnl = compute_draw_edge_pnl(scored, completed_results)
                tracker = load_tracker()
                existing_keys = {(s["home_team"], s["away_team"], s["match_date"])
                                 for s in tracker["scored"]}
                new_scored = [s for s in scored
                              if (s["home_team"], s["away_team"], s["match_date"]) not in existing_keys]
                tracker["scored"].extend(new_scored)
                tracker["last_scored_at"] = now_utc().isoformat()
                save_tracker(tracker)
                log.info("Prediction tracker: scored %d predictions (%d new), accuracy %.1f%%",
                         len(scored), len(new_scored), metrics["accuracy"] * 100)
                if draw_pnl["total_bets"] > 0:
                    log.info("Draw edge: %d bets, %d won, ROI %+.1f%%",
                             draw_pnl["total_bets"], draw_pnl["won"], draw_pnl["roi"])
        except Exception as e:
            log.warning("Prediction tracking failed: %s", e)

    # (No "Step 2d". Until 2026-12-05 this fed the 1X2 correction layer from the
    # bet journal, which stores one probability per bet: the other two were made
    # up (the remainder split 35/65 or 55/45). The layer is off (see the engine),
    # 1X2 has placed no bet since April, and its real input is the prediction
    # ledger, read by scheduler.run_settle with all three probabilities.)

    # ── Step 3: Rolling metrics ──
    rolling = compute_rolling_metrics()

    # ── Step 4: Drift check ──
    alerts = check_performance_drift(rolling)
    _save_drift_alerts(alerts)

    # ── Step 5: Report ──
    print_daily_report(settlement_summary, rolling, alerts, pnl_snapshot)

    return {
        "settlement": settlement_summary,
        "rolling": rolling,
        "alerts": alerts,
        "pnl_snapshot": pnl_snapshot,
    }


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Auto-settle orchestrator: settle bets, track P&L, check drift"
    )
    parser.add_argument("--days", type=int, default=3,
                        help="Days to look back for results (default: 3)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would settle without writing")
    parser.add_argument("--report", action="store_true",
                        help="Report only — skip settlement, show current state")
    args = parser.parse_args()

    result = run(
        days_from=args.days,
        dry_run=args.dry_run,
        report_only=args.report,
    )

    # Exit code: non-zero if critical alerts
    if any(a["level"] == "CRITICAL" for a in result.get("alerts", [])):
        sys.exit(2)
    elif any(a["level"] == "WARNING" for a in result.get("alerts", [])):
        sys.exit(1)
    sys.exit(0)
