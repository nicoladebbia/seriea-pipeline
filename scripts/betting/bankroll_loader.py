#!/usr/bin/env python3
"""Bankroll Loader — thin shim over scripts.betting.ledger, plus the risk
limits of config/bankroll.yaml.

Balance numbers come from ledger.get_metrics() (bet_journal.json is the
truth). The yaml holds the starting balance and the risk limits
(risk_controls reads them); Kelly and the stake cap are config/settings.py.

Usage:
    from scripts.betting.bankroll_loader import get_effective_bankroll
    bankroll = get_effective_bankroll()  # e.g. 1093.66
"""

import logging
from pathlib import Path
from typing import Dict

log = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config" / "bankroll.yaml"

# Hardcoded defaults (fallback if YAML missing)
_DEFAULTS = {
    "initial_balance": 1000.0,
    "max_drawdown_pct": 25.0,
    "warning_drawdown_pct": 15.0,
    "max_consecutive_losses": 8,
    "warning_consecutive_losses": 5,
    "recovery_wins_to_reset": 2,
    "min_bankroll_pct": 50.0,
    "stress_stake_multiplier": 0.5,
    "market_kill_min_bets": 10,
    "market_kill_roi_threshold": -20.0,
}


def load_bankroll_config(strict: bool = False) -> Dict:
    """config/bankroll.yaml over the hardcoded copy of it.

    No file is the hardcoded copy. A file that is on disk and cannot be read
    (no PyYAML, a syntax error, not a mapping) is the hardcoded copy too, with
    a WARNING, for a caller that only wants the starting balance; with
    ``strict`` it raises, naming the file. The risk gates read it strictly:
    limits somebody set and nobody can read are not the shipped limits, and
    the gates close on them (risk_controls.read_gates).
    """
    if not _CONFIG_PATH.exists():
        return dict(_DEFAULTS)
    try:
        import yaml
        with open(_CONFIG_PATH) as f:
            cfg = yaml.safe_load(f) or {}
        if not isinstance(cfg, dict):
            raise ValueError(f"holds a {type(cfg).__name__}, not a table of limits")
    except ImportError:
        if strict:
            raise
        log.warning("PyYAML is not installed: %s not read, using the hardcoded limits", _CONFIG_PATH.name)
        return dict(_DEFAULTS)
    except Exception as e:
        if strict:
            raise ValueError(f"{_CONFIG_PATH} cannot be read: {type(e).__name__}: {e}") from e
        log.warning("Failed to load bankroll.yaml: %s — using defaults", e)
        return dict(_DEFAULTS)
    return {**_DEFAULTS, **cfg}


def compute_current_bankroll(config: Dict = None) -> Dict:
    """Balance numbers from ledger.get_metrics() — the one computation.

    Key names kept for existing callers (auto_settle, betting_unified).
    Kelly sizing uses available_balance (current minus pending stakes).
    """
    if config is None:
        config = load_bankroll_config()
    initial = config["initial_balance"]
    try:
        from scripts.betting.ledger import get_metrics
        mb = get_metrics(include_alerts=False)["bankroll"]
    except (ImportError, OSError, ValueError, KeyError, TypeError) as e:
        log.warning("ledger.get_metrics failed (%s) — using initial balance", e)
        return {
            "initial_balance": initial,
            "current_balance": initial,
            "available_balance": initial,
            "pending_stakes": 0.0,
            "settled_profit": 0.0,
            "peak_balance": initial,
        }
    return {
        "initial_balance": mb["initial"],
        "current_balance": mb["current"],
        "available_balance": mb["available"],
        "pending_stakes": mb["pending_stakes"],
        "settled_profit": round(mb["current"] - mb["initial"], 2),
        "peak_balance": mb["peak"],
    }


def get_effective_bankroll() -> float:
    """High-level: load config + compute balance, return the number for stake sizing.

    Returns available_balance (current minus pending stakes) so that new bets
    are sized against capital not already committed.
    """
    config = load_bankroll_config()
    info = compute_current_bankroll(config)
    balance = info["available_balance"]
    log.info("Effective bankroll: €%.2f (current: €%.2f, pending: €%.2f, P&L: %+.2f)",
             balance, info["current_balance"], info["pending_stakes"], info["settled_profit"])
    return balance


def update_bankroll_json(balance_info: Dict = None):
    """Regenerate bankroll.json via ledger.rebuild_caches() — the one writer.

    `balance_info` is ignored (was a source of drift — callers could pass
    stale values that overwrote correct ones).
    """
    try:
        from scripts.betting import ledger
        result = ledger.rebuild_caches()
        log.info("Updated bankroll.json via ledger: €%.2f",
                 result["bankroll"]["current_balance"])
    except Exception as e:
        log.error("ledger.rebuild_caches failed: %s — bankroll.json NOT updated", e)
