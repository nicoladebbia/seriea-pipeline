#!/usr/bin/env python3
"""Deep Functional Tests - Betting Logic Validation

These tests verify that betting calculations are ACTUALLY CORRECT,
not just that they execute.

"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json


class Results:
    """What a check in this file reports. A failed one fails the test: until
    2026-12-05 it was printed and counted, and the test passed."""

    def add_pass(self, test_name: str, details: str = "") -> None:
        print(f"  [PASS] {test_name}" + (f": {details}" if details else ""))

    def add_fail(self, test_name: str, error: str = "") -> None:
        pytest.fail(f"{test_name}: {error}")


results = Results()


def test_odds_implied_probability_calculation():
    """Test that implied probability calculations are correct."""
    print("\n=== Testing Odds/Probability Conversion ===")

    # Test direct calculation (implied probability = 1 / odds)
    def odds_to_probability(odds):
        return 1.0 / odds if odds > 0 else 0

    def probability_to_odds(prob):
        return 1.0 / prob if prob > 0 else 0

    # Test 1: Odds 2.0 = 50%
    prob = odds_to_probability(2.0)
    if abs(prob - 0.50) < 0.01:
        results.add_pass("Odds 2.0 -> 50% probability",
                        f"Calculated: {prob:.1%}")
    else:
        results.add_fail("Odds 2.0 conversion",
                        f"Expected 50%, got {prob:.1%}")

    # Test 2: Odds 1.5 = 66.7%
    prob = odds_to_probability(1.5)
    if abs(prob - 0.667) < 0.01:
        results.add_pass("Odds 1.5 -> 66.7% probability",
                        f"Calculated: {prob:.1%}")
    else:
        results.add_fail("Odds 1.5 conversion",
                        f"Expected 66.7%, got {prob:.1%}")

    # Test 3: Odds 3.0 = 33.3%
    prob = odds_to_probability(3.0)
    if abs(prob - 0.333) < 0.01:
        results.add_pass("Odds 3.0 -> 33.3% probability",
                        f"Calculated: {prob:.1%}")
    else:
        results.add_fail("Odds 3.0 conversion",
                        f"Expected 33.3%, got {prob:.1%}")

    # Test 4: Round-trip conversion
    original_prob = 0.45
    odds = probability_to_odds(original_prob)
    back_to_prob = odds_to_probability(odds)

    if abs(back_to_prob - original_prob) < 0.001:
        results.add_pass("Round-trip prob->odds->prob",
                        f"{original_prob:.1%} -> {odds:.2f} -> {back_to_prob:.1%}")
    else:
        results.add_fail("Round-trip conversion",
                        f"Lost precision: {original_prob:.1%} -> {back_to_prob:.1%}")


def _alt_line_odds(match, with_sharp_books=True):
    """The shape betting_unified synthesizes for an O/U ALTERNATE line: the
    aggregates are real, `all_bookmakers` is a single fabricated entry, and the
    real per-book prices (when the fetch is new enough to carry them) ride along
    under a key no pricing code reads."""
    entry = {
        "line": 1.5, "over": 1.29, "under": 3.50, "best_over": 1.32,
        "best_under": 3.60, "bookmakers_count": 5,
        "all_bookmakers": [
            {"bookmaker": "Alt totals book", "over": 1.32, "under": 3.60}],
    }
    if with_sharp_books:
        entry["sharp_bookmakers"] = [
            {"bookmaker": "bet365", "over": 1.32, "under": 3.40},
            {"bookmaker": "Pinnacle", "over": 1.28, "under": 3.60},
        ]
    return {match: {"totals": [entry]}}


def test_the_sharp_entry_price_is_recorded_without_moving_the_bet():
    """The movement leg needs the same book at both ends, and on an alternate
    line `pinnacle_odds` is really the market MEAN — the synthesized entry names
    no sharp book. Recording the true sharp price must NOT become the de-vig
    basis: that would change which bets get selected, which is a separate
    decision from measuring them."""
    from scripts.betting.betting_unified import UnifiedBettingEngine

    match = "Inter vs Napoli"
    preds = [{"match": match, "date": "2026-09-05", "over_1_5": 0.84, "ou_ml": {"1.5": 0.86}}]

    with_books = UnifiedBettingEngine().scan_ou_market(
        preds, _alt_line_odds(match), None)
    without = UnifiedBettingEngine().scan_ou_market(
        preds, _alt_line_odds(match, with_sharp_books=False), None)

    assert len(with_books) == 1 and len(without) == 1
    a, b = with_books[0], without[0]

    # the entry tag appears...
    assert (a.entry_sharp_book, a.entry_sharp_odds) == ("Pinnacle", 1.28)
    assert (b.entry_sharp_book, b.entry_sharp_odds) == ("", None)

    # ...and nothing that decides the bet moved
    assert a.pinnacle_odds == b.pinnacle_odds == 1.29, "still the market mean"
    assert (a.edge_pct, a.sharp_implied_prob, a.best_odds, a.stake_amount) == \
           (b.edge_pct, b.sharp_implied_prob, b.best_odds, b.stake_amount)
    assert a.entry_sharp_odds != a.pinnacle_odds, "the two references differ"


def _goal_row(match, ml_over):
    """A row as over_under_model writes it (the file's own shape, not a dict
    typed here: the first version of this test fed a float where the writer
    puts None, and the scanner it passed raised on the real file)."""
    from dataclasses import asdict

    from scripts.models.over_under_model import predict_goals

    home, away = match.split(" vs ")
    return asdict(predict_goals(home, away, "2026-09-05", home_xg=1.8, away_xg=0.9, ml_over=ml_over))


def test_a_total_with_no_model_behind_it_is_never_bet():
    """Until 2026-12-04 a goal row with no promoted O/U model carried a Poisson
    total under ``over_X_Y`` and the scanner priced it as the model: an empty
    models folder, or a retrain refused by its gate, still produced O/U bets.
    Since 2026-12-05 such a row holds None there. Differential: the same match
    and price, with and without the model's leg."""
    from scripts.betting.betting_unified import UnifiedBettingEngine, has_ou_model_leg

    match = "Inter vs Napoli"
    modelled = _goal_row(match, {1.5: 0.84})
    no_model = _goal_row(match, None)
    assert modelled["over_1_5"] == 0.84 and no_model["over_1_5"] is None
    assert has_ou_model_leg(modelled, 1.5) and not has_ou_model_leg(no_model, 1.5)
    assert not has_ou_model_leg(modelled, 2.5), "a leg for one line says nothing about another"
    assert not has_ou_model_leg({"match": match, "over_1_5": 0.84}, 1.5), "old files have no ou_ml at all"

    with_model = UnifiedBettingEngine()
    assert len(with_model.scan_ou_market([modelled], _alt_line_odds(match), None)) == 1
    assert with_model.no_model_lines == set()

    without = UnifiedBettingEngine()
    assert without.scan_ou_market([no_model], _alt_line_odds(match), None) == []
    assert without.no_model_lines == {(match, 1.5)}
    assert without.near_misses == [], "never priced, so not a near miss either"


def test_a_row_with_no_model_does_not_take_the_slate_with_it():
    """The None of a row with no model was compared with 0: a TypeError that
    ended the scan, so one fixture the engine could not score (no served row,
    no model leg) left every other match without a slip, a journal entry or a
    near miss. Found by the review of the change that introduced the None."""
    from scripts.betting.betting_unified import UnifiedBettingEngine

    priced, blank = "Inter vs Napoli", "Lecce vs Como"
    odds = {**_alt_line_odds(blank), **_alt_line_odds(priced)}
    engine = UnifiedBettingEngine()
    bets = engine.scan_ou_market([_goal_row(blank, None), _goal_row(priced, {1.5: 0.84})], odds, None)
    assert [b.match for b in bets] == [priced]
    assert engine.no_model_lines == {(blank, 1.5)}


def test_a_ladder_line_beside_the_modelled_one_is_display_only():
    """With one promoted model the other lines of the row are that model's
    Poisson ladder: a number on a page. A price on such a line is never a bet,
    and only a line the engine bets is named as missing its model."""
    from scripts.betting.betting_unified import UnifiedBettingEngine

    match = "Inter vs Napoli"
    row = _goal_row(match, {1.5: 0.84})
    assert row["over_2_5"] is not None and row["over_3_5"] is not None, "the ladder is filled"
    books = [{"bookmaker": b, "over": o, "under": u} for b, o, u in
             (("bet365", 2.60, 1.50), ("Pinnacle", 2.55, 1.52), ("Unibet", 2.62, 1.48))]
    odds = {match: {"totals": [{"line": ln, "over": 2.58, "under": 1.50, "bookmakers_count": 3,
                                "all_bookmakers": books} for ln in (2.5, 3.5)]}}
    engine = UnifiedBettingEngine()
    assert engine.scan_ou_market([row], odds, None) == []
    assert engine.near_misses == []
    assert engine.no_model_lines == {(match, 2.5)}, "3.5 is not a line the engine bets"


def test_a_market_with_no_rule_of_its_own_is_off():
    """The bet builder asked its rule table with a default of ON. The BTTS,
    corners and cards rules went out with their models (2026-12-05), so a bet
    in one of those markets would have been built on the default band. Same
    price and probability, in a market with a rule and in one without."""
    from scripts.betting.betting_unified import BettingConfig, UnifiedBettingEngine

    engine = UnifiedBettingEngine()
    assert "BTTS" not in BettingConfig().market_rules
    args = ("2026-09-05", 0.84, 0.7377, 1.32, "bet365", 1.30, 1.29, 5)
    assert engine._make_bet("Inter vs Napoli", args[0], "O/U 1.5", "Over 1.5", *args[1:]) is not None
    assert engine._make_bet("Inter vs Napoli", args[0], "BTTS", "Yes", *args[1:]) is None
    assert engine._make_bet("Inter vs Napoli", args[0], "Corners 9.5", "Over 9.5", *args[1:]) is None


def test_no_handicap_is_priced_on_a_typed_curve():
    """Two handicap scans stood behind switches that were off: a normal curve
    of typed width (1.3 goals) on the xG models' difference, read as 1.3 v 1.1
    for a match the models gave nothing for. Nobody had scored it. They are
    gone with their rules, and a handicap market string builds no bet."""
    import inspect

    import scripts.betting.betting_unified as bu

    assert not hasattr(bu.UnifiedBettingEngine, "scan_ah_market")
    assert not hasattr(bu.UnifiedBettingEngine, "scan_alt_spreads_market")
    rules = bu.BettingConfig().market_rules
    assert "AH" not in rules and "Alt_AH" not in rules
    source = inspect.getsource(bu)
    assert "norm.cdf" not in source and "or 1.3" not in source and "or 1.1" not in source
    # every rule left has a scan that run() calls
    run = inspect.getsource(bu.UnifiedBettingEngine.run)
    for scan in ("scan_1x2_market", "scan_ou_market", "scan_dc_market", "scan_dnb_market"):
        assert scan in run
    assert sorted({k.split("_")[0] for k in rules}) == ["1X2", "DC", "DNB", "O/U"]
    engine = bu.UnifiedBettingEngine()
    args = ("2026-09-05", 0.60, 0.50, 2.05, "bet365", 2.00, 1.98, 5)
    assert engine._make_bet("Inter vs Napoli", args[0], "AH -1.0", "Home -1", *args[1:]) is None


def test_a_double_chance_is_the_served_1x2_added_up():
    """The double chance was the served 1X2's two outcomes mixed 40 / 60 with
    the Poisson of the two xG numbers (`extended_markets.json`), on a weight
    nobody had measured. It is the sum now, against a price a book offers; a
    match with no sharp book or no double-chance price has no bet."""
    import scripts.betting.betting_unified as bu

    engine = bu.UnifiedBettingEngine()
    engine.cfg.market_rules["DC"] = dict(engine.cfg.market_rules["DC"], enabled=True)
    seen = []

    def _record(match, date, market, selection, model_p, sharp_p, *rest, **kw):
        seen.append((market, selection, round(model_p, 4), round(sharp_p, 4)))

    engine._make_bet = _record
    pred = {"match": "Inter vs Torino", "date": "2026-12-13",
            "probabilities": {"home": 0.55, "draw": 0.25, "away": 0.20}}
    books = [{"bookmaker": "Pinnacle", "home": 1.80, "draw": 3.80, "away": 4.60}]
    odds = {"Inter vs Torino": {"h2h": {"all_bookmakers": books}}}
    price = {"Inter vs Torino": {"double_chance": {"1X": {"best": 1.25, "avg": 1.22, "bookmakers_count": 4},
                                                   "X2": {"best": 2.10, "avg": 2.05, "bookmakers_count": 4}}}}
    engine.scan_dc_market([pred], odds, extra_odds=price)
    assert [(m, s, p) for m, s, p, _ in seen] == [("DC", "1X (Home or Draw)", 0.80), ("DC", "X2 (Draw or Away)", 0.45)]

    seen.clear()
    engine.scan_dc_market([pred], odds, extra_odds={})                       # no double-chance price
    no_sharp = {"Inter vs Torino": {"h2h": {"all_bookmakers": [{"bookmaker": "Snai", "home": 1.8, "draw": 3.8, "away": 4.6}]}}}
    engine.scan_dc_market([pred], no_sharp, extra_odds=price)                # no sharp book: no reference
    assert seen == []
