"""Staking has ONE definition (config.settings) — reliability phase 9, 2026-09-06.

Before this, twelve files carried their own kelly literal. Production staked at
0.15 while five modules claimed 0.10 "synced with production", and the parlay
generator (0.05, deleted 2026-12-05) disagreed with the advisor's parlay card
(0.10). None of it errored: a stale literal is a number that looks like a
decision.
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path

from config import settings
from config.settings import KELLY_FRACTION, LEAGUE_KELLY_FRACTIONS, MAX_STAKE_PCT, PARLAY_KELLY_FRACTION

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("scripts", "web", "features", "ml", "config", "scraper")
# A lowercase kelly literal anywhere but the definition is the drift this test exists to stop.
LITERAL = re.compile(r"^\s*(?:self\.)?(?:parlay_)?kelly_fraction\s*(?::\s*float\s*)?=\s*0\.\d+", re.M)


def test_the_production_engine_reads_the_one_definition():
    from scripts.betting import betting_unified as bu
    cfg = bu.BettingConfig()
    assert cfg.kelly_fraction == KELLY_FRACTION
    assert cfg.max_stake_pct == MAX_STAKE_PCT
    # the per-league scaler divides by cfg.kelly_fraction: serie_a must equal it or every SA stake rescales
    assert bu._LEAGUE_KELLY_DEFAULTS == LEAGUE_KELLY_FRACTIONS
    assert LEAGUE_KELLY_FRACTIONS["serie_a"] == KELLY_FRACTION
    assert cfg.market_rules["O/U_Over"]["kelly_fraction"] == KELLY_FRACTION
    assert inspect.signature(bu._load_league_kelly_fraction).parameters["default"].default == KELLY_FRACTION


def test_every_module_that_claimed_to_be_synced_actually_is():
    from scripts.analysis.backtest_unified import BacktestConfig

    assert BacktestConfig().kelly_fraction == KELLY_FRACTION


def test_the_advisors_parlay_tool_stakes_at_the_one_fraction():
    """The chat advisor's build_parlay (a person combining bets of the engine's
    own slip) is the one place a multiple is sized."""
    import web.advisor as adv

    assert adv.PARLAY_KELLY_FRACTION == PARLAY_KELLY_FRACTION
    # the whole statement: the fraction and nothing done to it
    assert re.search(r"^\s*kelly_fraction = PARLAY_KELLY_FRACTION\s*(?:#.*)?$",
                     inspect.getsource(adv._tool_build_parlay), re.M)


def test_no_kelly_literal_survives_outside_the_definition():
    """The mutation this guards: someone re-types `kelly_fraction = 0.10` in a
    module. The definition file is the only place a literal may live."""
    offenders = []
    for d in SCAN_DIRS:
        for py in (ROOT / d).rglob("*.py"):
            if py == Path(settings.__file__) or "tests" in py.parts:
                continue
            text = py.read_text(errors="replace")
            for m in LITERAL.finditer(text):
                offenders.append(f"{py.relative_to(ROOT)}: {m.group(0).strip()}")
    assert not offenders, "kelly literal outside config.settings:\n" + "\n".join(offenders)


def test_a_hand_run_of_the_engine_is_the_scheduled_runs_configuration(monkeypatch, capsys):
    """`python -m scripts.betting.betting_unified` gave every staking flag a
    default of its own and wrote it over the engine's: edge 2.0-12.0 against
    3.0-7.0, a Kelly literal of 0.15 under a help line that said 0.10. A hand
    run priced, and without --dry-run journaled, under other settings than
    the T-30 run of the same slate."""
    from dataclasses import fields
    from types import SimpleNamespace

    from scripts.betting import betting_unified as bu

    seen = {}

    class Engine:
        def __init__(self, cfg):
            seen["cfg"] = cfg

        def run(self):
            return SimpleNamespace(bets=[]), []

    monkeypatch.setattr(bu.BettingConfig, "from_config", classmethod(lambda cls, bankroll_override=None: cls()))
    monkeypatch.setattr(bu, "UnifiedBettingEngine", Engine)

    monkeypatch.setattr("sys.argv", ["betting_unified.py", "--dry-run"])
    assert bu.main() == 0
    scheduled = bu.BettingConfig()
    differing = [f.name for f in fields(scheduled)
                 if f.name != "dry_run" and getattr(seen["cfg"], f.name) != getattr(scheduled, f.name)]
    assert differing == [], "a flag nobody gave changed the engine's configuration"
    assert seen["cfg"].dry_run is True

    # a flag that IS given is taken
    monkeypatch.setattr("sys.argv", ["betting_unified.py", "--dry-run", "--kelly", "0.05", "--max-bets", "3"])
    assert bu.main() == 0
    assert (seen["cfg"].kelly_fraction, seen["cfg"].max_total_bets) == (0.05, 3)
    assert seen["cfg"].max_stake_pct == MAX_STAKE_PCT and seen["cfg"].min_edge_pct == scheduled.min_edge_pct
    capsys.readouterr()
