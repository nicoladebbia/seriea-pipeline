#!/usr/bin/env python3
"""Risk controls: what the real journal's record lets the next bet be.

Four checks over the settled real bets (limits in config/bankroll.yaml):
  1. drawdown from the peak: stakes cut at the warning level, real stakes
     off at the limit
  2. a run of bets without a win: the same two levels
  3. bankroll floor: real stakes off below it
  4. a market family whose real record is bad enough: real stakes off for it

They are applied where a stake is made, through ONE function
(``money_verdict``), by every writer of real money: the betting engine
(``betting_unified._make_bet``), the promoted-pick mirror
(``market_promotion.journal_promoted``) and the chat's placements
(``web.advisor``). Real stakes off means the engine's selection goes to PAPER
with the reason on it and the other two write nothing; a cut multiplies the
stake once the slate is chosen (``betting_unified.apply_risk_cut``) and never
changes which bets are selected. A bet already on the journal keeps the level
it was ticketed at (``risk_scale`` on the row).

Until 2026-12-06 the verdict was applied by the morning run alone, which
places no bet: it scaled a ``--bankroll`` the engine then overwrote with the
live one (the log said "Stakes reduced to 50%", the page said 25% of full,
the stake was the full one), and on a pause it returned before running the
pipeline at all while the T-30 run went on journaling real bets.

A pause is read from the real journal, and a paused journal stops moving: it
lifts when a limit in config/bankroll.yaml is changed, not by itself. The
same holds for a market family's own stop, which reads the family's whole
real record (no window).

Usage:
    from scripts.betting.risk_controls import read_gates, money_verdict

    real, multiplier, why = money_verdict(read_gates(), "O/U 2.5")
"""

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import DATA_DIR
from scripts.utils.match_timing import now_utc

log = logging.getLogger(__name__)

# Rewritten by EVERY check_risk_gates() call, including the ones a read makes
# (ledger.get_metrics -> alerts). A named constant so a test can point it at a
# temp dir: five tests used to rewrite the live file with their fixture bets.
RISK_STATE_PATH = DATA_DIR / "betting" / "risk_state.json"


# =============================================================================
# CONFIGURATION
# =============================================================================

_LIMITS: dict = {"stamp": None, "values": None}


def _limits() -> dict:
    """The limits as config/bankroll.yaml holds them NOW.

    They were read once, when this module was imported. The docs and the pause
    card say a pause "lifts when a limit in config/bankroll.yaml is changed":
    true of the T-30 run (a new process every time), not of the dashboard or
    the Telegram bot, which went on refusing a placement on the old limit and
    rewrote risk_state.json with the old verdict at every page load, under an
    engine staking on the new one. Read again whenever the file changes. A
    file on disk that cannot be read raises (ValueError / ImportError / OSError):
    read_gates closes the gates on it.
    """
    from scripts.betting import bankroll_loader

    path = bankroll_loader._CONFIG_PATH
    try:
        st = path.stat()
        stamp: tuple | None = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = (str(path), None, None)
    if _LIMITS["values"] is None or _LIMITS["stamp"] != stamp:
        values = bankroll_loader.load_bankroll_config(strict=True)
        _LIMITS.update(stamp=stamp, values=values)
    return _LIMITS["values"]


def _limit(key: str):
    """default_factory for a RiskConfig field: the yaml's value at the moment
    the config is made."""
    return lambda: _limits()[key]


def _stress_multiplier() -> float:
    """The size of a cut for a verdict that names none. Never raises (it is
    asked while the gates are being closed on limits that cannot be read):
    the hardcoded copy's value then."""
    try:
        return float(_limits()["stress_stake_multiplier"])
    except (ImportError, OSError, ValueError, KeyError, TypeError):
        from scripts.betting.bankroll_loader import _DEFAULTS

        return float(_DEFAULTS["stress_stake_multiplier"])


@dataclass
class RiskConfig:
    """The risk limits, read from config/bankroll.yaml when the config is made
    (``RiskConfig()``), each one overridable by name."""

    # Drawdown limits (% off the peak)
    max_drawdown_pct: float = field(default_factory=_limit("max_drawdown_pct"))
    warning_drawdown_pct: float = field(default_factory=_limit("warning_drawdown_pct"))

    # Consecutive losses
    max_consecutive_losses: int = field(default_factory=_limit("max_consecutive_losses"))
    warning_consecutive_losses: int = field(default_factory=_limit("warning_consecutive_losses"))
    recovery_wins_to_reset: int = field(default_factory=_limit("recovery_wins_to_reset"))

    # Bankroll floor
    min_bankroll_pct: float = field(default_factory=_limit("min_bankroll_pct"))
    starting_bankroll: float = field(default_factory=_limit("initial_balance"))

    # A market family's own stop: real stakes off on a family whose real
    # record is below the ROI threshold on at least min_bets settled bets
    market_kill_min_bets: int = field(default_factory=_limit("market_kill_min_bets"))
    market_kill_roi_threshold: float = field(default_factory=_limit("market_kill_roi_threshold"))

    # Stake multiplier while any check is at WARNING or BLOCKED
    stress_stake_multiplier: float = field(default_factory=_limit("stress_stake_multiplier"))


# =============================================================================
# CORE RISK CHECKS
# =============================================================================

def _load_settled_bets() -> List[Dict]:
    """The real journal's settled bets, oldest first: the ledger's own list.

    A second reader stood here (its own path, its own sort, an ``except
    Exception`` that answered [] for a journal it could not read: no bets, no
    drawdown, every gate open). No journal yet is an empty list; a journal that
    cannot be read raises (OSError / ValueError) and the caller closes the gates.
    """
    from scripts.betting import ledger

    return ledger._settled_chronological()


def check_drawdown(settled: List[Dict], cfg: RiskConfig) -> Dict:
    """Check if current drawdown exceeds limits.

    Drawdown = (peak bankroll - current bankroll) / peak bankroll.
    Standard industry formula: measures decline from highest achieved balance.
    """
    if len(settled) < 5:
        return {"status": "ok", "drawdown_pct": 0, "message": "insufficient data"}

    running = 0.0
    peak = 0.0
    max_dd = 0.0

    for bet in settled:
        running += bet.get("profit", 0) or 0
        peak = max(peak, running)
        dd = peak - running
        max_dd = max(max_dd, dd)

    # Standard drawdown: % decline from peak bankroll (not from starting bankroll).
    # Old formula divided by starting_bankroll, inflating drawdown (25.4% vs 19.8%).
    peak_bankroll = cfg.starting_bankroll + peak
    current_bankroll = cfg.starting_bankroll + running
    dd_pct = (max_dd / peak_bankroll * 100) if peak_bankroll > 0 else 0
    current_dd = ((peak_bankroll - current_bankroll) / peak_bankroll * 100) if peak_bankroll > 0 else 0

    result = {
        "current_pnl": round(running, 2),
        "peak_pnl": round(peak, 2),
        "max_drawdown": round(max_dd, 2),
        "max_drawdown_pct": round(dd_pct, 1),
        "current_drawdown_pct": round(current_dd, 1),
    }

    if current_dd >= cfg.max_drawdown_pct:
        result["status"] = "BLOCKED"
        result["message"] = (
            f"Drawdown {current_dd:.1f}% exceeds limit {cfg.max_drawdown_pct}%. "
            f"Betting paused until recovery."
        )
    elif current_dd >= cfg.warning_drawdown_pct:
        result["status"] = "WARNING"
        result["message"] = (
            f"Drawdown {current_dd:.1f}% approaching limit {cfg.max_drawdown_pct}%. "
            f"Stakes reduced by {(1-cfg.stress_stake_multiplier)*100:.0f}%."
        )
    else:
        result["status"] = "ok"
        result["message"] = f"Drawdown {current_dd:.1f}% within limits"

    return result


def check_consecutive_losses(settled: List[Dict], cfg: RiskConfig) -> Dict:
    """Check for consecutive loss streaks, with recovery detection."""
    if not settled:
        return {"status": "ok", "streak": 0, "message": "no data"}

    # Count current non-win streak (from most recent).
    # Push/void count as non-wins for risk management — they represent
    # consecutive outcomes without profit and the same drawdown psychology.
    current_streak = 0
    for bet in reversed(settled):
        status = bet.get("status")
        if status == "lost":
            current_streak += 1
        elif status in ("push", "voided", "void"):
            current_streak += 1  # non-wins extend the losing run
        else:  # won
            break

    # Count recent consecutive wins (for recovery detection)
    recent_wins = 0
    if current_streak == 0:
        for bet in reversed(settled):
            if bet.get("status") == "won":
                recent_wins += 1
            else:
                break

    # Find max historical streak
    max_streak = 0
    streak = 0
    for bet in settled:
        if bet.get("status") == "lost":
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    result = {
        "current_streak": current_streak,
        "max_streak": max_streak,
        "recent_wins": recent_wins,
    }

    if current_streak >= cfg.max_consecutive_losses:
        result["status"] = "BLOCKED"
        result["message"] = (
            f"{current_streak} consecutive losses — circuit breaker triggered. "
            f"Betting paused. Review model calibration."
        )
    elif current_streak >= cfg.warning_consecutive_losses:
        result["status"] = "WARNING"
        result["message"] = (
            f"{current_streak} consecutive losses — stakes reduced. "
            f"Expected variance for value betting, but monitoring."
        )
    elif current_streak == 0 and recent_wins >= cfg.recovery_wins_to_reset:
        result["status"] = "ok"
        result["message"] = (
            f"Recovery: {recent_wins} consecutive wins. Stress mode cleared."
        )
    else:
        result["status"] = "ok"
        result["message"] = f"Current loss streak: {current_streak}"

    return result


def check_bankroll_floor(settled: List[Dict], cfg: RiskConfig) -> Dict:
    """Check if bankroll has fallen below minimum threshold."""
    total_pnl = sum(b.get("profit", 0) or 0 for b in settled)
    current_bankroll = cfg.starting_bankroll + total_pnl
    floor = cfg.starting_bankroll * (cfg.min_bankroll_pct / 100)
    bankroll_pct = (current_bankroll / cfg.starting_bankroll) * 100

    result = {
        "current_bankroll": round(current_bankroll, 2),
        "bankroll_pct": round(bankroll_pct, 1),
        "floor": round(floor, 2),
    }

    if current_bankroll <= floor:
        result["status"] = "BLOCKED"
        result["message"] = (
            f"Bankroll €{current_bankroll:.0f} below floor €{floor:.0f} "
            f"({bankroll_pct:.0f}% of start). Hard stop."
        )
    else:
        result["status"] = "ok"
        result["message"] = f"Bankroll €{current_bankroll:.0f} ({bankroll_pct:.0f}% of start)"

    return result


def market_family(market: str) -> str:
    """The family a market's record is kept under ("O/U 1.5" and "O/U 2.5"
    are one record). One definition for the journal's rows and for a
    candidate bet, or the stop of a family would not find its own bets."""
    mkt = str(market or "?")
    if "O/U" in mkt or "totals" in mkt:
        return "O/U"
    if mkt in ("1X2", "h2h"):
        return "1X2"
    if "AH" in mkt or "spread" in mkt.lower():
        return "AH"
    return mkt


def check_market_health(settled: List[Dict], cfg: RiskConfig) -> Dict:
    """Per-family real record; a family at ``market_kill_roi_threshold`` on at
    least ``market_kill_min_bets`` settled bets is stopped (``killed``)."""
    by_market: Dict[str, Dict] = {}
    for bet in settled:
        mkt_key = market_family(bet.get("market", "?"))
        if mkt_key not in by_market:
            by_market[mkt_key] = {"bets": 0, "profit": 0, "staked": 0}
        by_market[mkt_key]["bets"] += 1
        by_market[mkt_key]["profit"] += bet.get("profit", 0) or 0
        by_market[mkt_key]["staked"] += bet.get("stake", 0) or 0

    killed: Dict[str, str] = {}
    warn_markets = []

    for mkt, stats in by_market.items():
        if stats["bets"] < cfg.market_kill_min_bets:
            continue
        roi = (stats["profit"] / stats["staked"] * 100) if stats["staked"] > 0 else 0
        stats["roi"] = round(roi, 1)

        if roi < cfg.market_kill_roi_threshold:
            killed[mkt] = f"{mkt} ({stats['bets']} bets, {roi:+.1f}% ROI)"
        elif roi < -15:
            warn_markets.append(f"{mkt} ({stats['bets']} bets, {roi:+.1f}% ROI)")

    result = {
        "markets": {k: v for k, v in by_market.items()},
        "killed": killed,
        "kill_markets": list(killed.values()),
        "warn_markets": warn_markets,
    }

    # A stopped family is its own verdict (money_verdict reads ``killed``);
    # it does not cut the stake of the other markets.
    result["status"] = "ok"
    result["message"] = f"Stopped: {', '.join(killed.values())}" if killed else "All markets within tolerance"

    return result


# =============================================================================
# MAIN GATE
# =============================================================================

def check_risk_gates(
    bankroll: float = 1000.0,
    cfg: RiskConfig = None,
) -> Dict:
    """Run all risk checks and return a unified verdict.

    Returns:
        {
            "allow_betting": bool,
            "reduce_stakes": bool,
            "stake_multiplier": float (1.0 = normal, 0.5 = reduced),
            "reason": str (if blocked),
            "checks": {drawdown, streak, bankroll, markets},
            "timestamp": str,
        }
    """
    if cfg is None:
        # The base for drawdown / floor / pct MUST be the journal's initial
        # bankroll, never the current one. Every live caller passes the
        # CURRENT bankroll (get_effective_bankroll / metrics.bankroll.current),
        # and until 2026-08-31 that was used as starting_bankroll, so
        # current_bankroll = current + total_pnl double-counted the P&L
        # (risk_state showed €1048 on a €1024 book). `bankroll` is kept for
        # signature compatibility and only logged.
        try:
            from scripts.betting.ledger import get_initial_bankroll
            starting = float(get_initial_bankroll())
        except Exception as e:  # journal unreadable -> config default
            log.warning("risk gates: initial bankroll unavailable (%s) — using config", e)
            starting = RiskConfig().starting_bankroll
        if bankroll and abs(bankroll - starting) > 0.01:
            log.debug("risk gates: base=%.2f (journal initial), caller passed %.2f",
                      starting, bankroll)
        cfg = RiskConfig(starting_bankroll=starting)

    settled = _load_settled_bets()

    dd = check_drawdown(settled, cfg)
    streak = check_consecutive_losses(settled, cfg)
    floor = check_bankroll_floor(settled, cfg)
    markets = check_market_health(settled, cfg)

    checks = {
        "drawdown": dd,
        "consecutive_losses": streak,
        "bankroll_floor": floor,
        "market_health": markets,
    }

    # Determine overall verdict
    blocked = [k for k, v in checks.items() if v.get("status") == "BLOCKED"]
    warnings = [k for k, v in checks.items() if v.get("status") == "WARNING"]

    if blocked:
        allow = False
        reason = "; ".join(checks[k]["message"] for k in blocked)
        multiplier = 0.0
    elif warnings:
        allow = True
        reason = "; ".join(checks[k]["message"] for k in warnings)
        multiplier = cfg.stress_stake_multiplier
    else:
        allow = True
        reason = "All checks passed"
        multiplier = 1.0

    result = {
        "allow_betting": allow,
        "reduce_stakes": multiplier < 1.0,
        "stake_multiplier": multiplier,
        # what a PAPER selection is sized at while real stakes are off
        "stress_multiplier": cfg.stress_stake_multiplier,
        "reason": reason,
        "checks": checks,
        "timestamp": now_utc().isoformat(),
        "n_settled": len(settled),
    }

    # Save risk state for monitoring
    _save_risk_state(result)

    return result


def read_gates() -> Dict:
    """The gates as the journal stands, or closed gates when they cannot be
    taken. Never raises: the caller is the code that sizes a bet, and "could
    not read the record" must not read as "nothing wrong with it"."""
    try:
        return check_risk_gates()
    except (ImportError, OSError, ValueError, KeyError, TypeError) as e:
        log.error("Risk gates could not be read, real stakes are off: %s: %s", type(e).__name__, e)
        closed = {
            "allow_betting": False,
            "reduce_stakes": True,
            "stake_multiplier": 0.0,
            "stress_multiplier": _stress_multiplier(),
            "reason": f"risk gates unreadable ({type(e).__name__}: {e})",
            "checks": {},
            "unreadable": True,
            "timestamp": now_utc().isoformat(),
        }
        # the pages read the file: without this they went on showing the last
        # good verdict ("allowed") while every selection was going to paper
        _save_risk_state(closed)
        return closed


def stopped_families(gates: Dict) -> Dict[str, str]:
    """Family -> its record ("O/U (12 bets, -23.4% ROI)") for every market
    family the gates have stopped. One reader of where the verdict keeps it:
    the stake, the settlement card, the ledger's alert and the pages."""
    killed = ((gates.get("checks") or {}).get("market_health") or {}).get("killed")
    return dict(killed) if isinstance(killed, dict) else {}


def money_verdict(gates: Dict, market: str) -> tuple[bool, float, str]:
    """(real money allowed, stake multiplier, why) for a bet on ``market``.

    The one place the gates become a stake. Real stakes off (a pause, or the
    market's own family stopped) leaves the selection to be made on PAPER at
    the stress multiplier; a warning cuts the stake and nothing else.
    """
    stress = float(gates.get("stress_multiplier") or _stress_multiplier())
    if not gates.get("allow_betting", False):
        return False, stress, f"risk pause: {gates.get('reason') or 'no reason given'}"
    killed = stopped_families(gates)
    multiplier = float(gates.get("stake_multiplier") or 1.0) if gates.get("reduce_stakes") else 1.0
    family = market_family(market)
    if family in killed:
        return False, multiplier, f"risk stop on this market: {killed[family]}"
    if multiplier < 1.0:
        return True, multiplier, f"stake x{multiplier:g}: {gates.get('reason') or 'risk warning'}"
    return True, 1.0, ""


def _save_risk_state(state: Dict):
    """Persist risk state for monitoring/dashboard."""
    from config.settings import atomic_write_json
    try:
        atomic_write_json(RISK_STATE_PATH, state)
    except Exception as e:
        log.warning("Failed to save risk state: %s", e)


def print_risk_report(gates: Dict):
    """Print a formatted risk report."""
    print("=" * 60)
    print("RISK CONTROLS REPORT")
    print("=" * 60)

    status = "BETTING ALLOWED" if gates["allow_betting"] else "BETTING PAUSED"
    if gates["reduce_stakes"]:
        status = f"BETTING ALLOWED (stakes at {gates['stake_multiplier']:.0%})"
    print(f"\n  Status: {status}")
    print(f"  Reason: {gates['reason']}")
    print(f"  Settled bets: {gates['n_settled']}")

    checks = gates["checks"]

    print(f"\n  Drawdown:")
    dd = checks["drawdown"]
    print(f"    Current P&L:    €{dd.get('current_pnl', 0):+.2f}")
    print(f"    Peak P&L:       €{dd.get('peak_pnl', 0):+.2f}")
    print(f"    Max drawdown:   €{dd.get('max_drawdown', 0):.2f} ({dd.get('max_drawdown_pct', 0):.1f}%)")
    print(f"    Current DD:     {dd.get('current_drawdown_pct', 0):.1f}%")
    print(f"    [{dd.get('status', '?')}] {dd.get('message', '')}")

    print(f"\n  Loss streak:")
    ls = checks["consecutive_losses"]
    print(f"    Current streak: {ls.get('current_streak', 0)}")
    print(f"    Max streak:     {ls.get('max_streak', 0)}")
    print(f"    [{ls.get('status', '?')}] {ls.get('message', '')}")

    print(f"\n  Bankroll:")
    bf = checks["bankroll_floor"]
    print(f"    Current:  €{bf.get('current_bankroll', 0):.2f} ({bf.get('bankroll_pct', 0):.0f}%)")
    print(f"    Floor:    €{bf.get('floor', 0):.2f}")
    print(f"    [{bf.get('status', '?')}] {bf.get('message', '')}")

    print(f"\n  Market health:")
    mh = checks["market_health"]
    for mkt, stats in mh.get("markets", {}).items():
        roi = stats.get("roi", "N/A")
        print(f"    {mkt:8s}: {stats['bets']:2d} bets, €{stats['profit']:+7.2f}, ROI={roi}")
    if mh.get("kill_markets"):
        print(f"    KILL: {', '.join(mh['kill_markets'])}")
    if mh.get("warn_markets"):
        print(f"    WARN: {', '.join(mh['warn_markets'])}")
    print(f"    [{mh.get('status', '?')}] {mh.get('message', '')}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Risk controls for betting system")
    parser.add_argument("--bankroll", type=float, default=0,
                        help="Bankroll amount (default: 0 = auto-load from journal)")
    args = parser.parse_args()

    bankroll = args.bankroll
    if bankroll <= 0:
        try:
            from scripts.betting.bankroll_loader import get_effective_bankroll
            bankroll = get_effective_bankroll()
        except Exception:
            bankroll = 1000.0

    gates = check_risk_gates(bankroll=bankroll)
    print_risk_report(gates)
    print(f"\n  Result: {'ALLOW' if gates['allow_betting'] else 'BLOCK'}")
