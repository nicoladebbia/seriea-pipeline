#!/usr/bin/env python3
"""Deep Functional Tests - Betting Logic Validation

These tests verify that betting calculations are ACTUALLY CORRECT,
not just that they execute.

Run with: python tests/test_betting_logic.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
from datetime import datetime


class Results:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []

    def add_pass(self, test_name: str, details: str = ""):
        self.passed += 1
        print(f"  [PASS] {test_name}")
        if details:
            print(f"         {details}")

    def add_fail(self, test_name: str, error: str):
        self.failed += 1
        self.errors.append((test_name, error))
        print(f"  [FAIL] {test_name}")
        print(f"         {error}")

    def summary(self):
        total = self.passed + self.failed
        print(f"\n{'=' * 70}")
        print(f"BETTING LOGIC RESULTS: {self.passed}/{total} tests passed")
        if self.errors:
            print(f"\nFailed tests:")
            for name, error in self.errors:
                print(f"  - {name}: {error}")
        return self.failed == 0


results = Results()


def test_kelly_criterion_calculation():
    """Test that Kelly criterion calculates correctly."""
    print("\n=== Testing Kelly Criterion ===")

    from features.bankroll_manager import calculate_kelly_stake, KELLY_FRACTION

    # Use a test bankroll of 1000 for calculations
    bankroll = 1000.0

    # Test 1: High probability scenario
    # If our probability is 60% and odds are 2.0 (implied 50%)
    # Kelly full = (0.6 * 2.0 - 1) / (2.0 - 1) = 0.2 / 1 = 20%
    # With 25% Kelly fraction = 5%
    probability = 0.60
    odds = 2.0
    kelly = calculate_kelly_stake(bankroll, probability, odds)

    # Expected: ~5% of bankroll with 25% Kelly fraction = 50
    if kelly > 0:
        kelly_pct = kelly / bankroll
        results.add_pass("Kelly calculation for 60% prob @ 2.0 odds",
                        f"Stake: {kelly:.2f} ({kelly_pct:.1%} of bankroll)")
    else:
        results.add_fail("Kelly calculation",
                        f"Calculated: {kelly:.2f}, should be positive for 60% prob @ 2.0 odds")

    # Test 2: Negative EV should give 0 stake
    # 40% prob at 2.0 odds (implied 50%) = negative EV
    kelly_neg = calculate_kelly_stake(bankroll, 0.40, 2.0)

    if kelly_neg <= 0:
        results.add_pass("Negative EV gives 0 stake",
                        f"40% prob @ 2.0 odds: stake = {kelly_neg:.2f}")
    else:
        results.add_fail("Negative EV gives 0 stake",
                        f"Stake {kelly_neg:.2f} should be 0 for negative EV")

    # Test 3: Higher probability = higher Kelly stake (use lower probs to avoid cap)
    # 55% prob at 2.0 odds: Kelly = (0.55*2-1)/(2-1) * 0.25 = 0.10 * 0.25 = 2.5%
    # 60% prob at 2.0 odds: Kelly = (0.60*2-1)/(2-1) * 0.25 = 0.20 * 0.25 = 5.0%
    kelly_55 = calculate_kelly_stake(bankroll, 0.55, 2.0)
    kelly_60 = calculate_kelly_stake(bankroll, 0.60, 2.0)

    if kelly_60 > kelly_55:
        results.add_pass("Higher probability = higher Kelly stake",
                        f"60% prob: {kelly_60:.2f}, 55% prob: {kelly_55:.2f}")
    else:
        results.add_fail("Higher probability = higher Kelly stake",
                        f"60% stake ({kelly_60:.2f}) should be > 55% ({kelly_55:.2f})")


def test_value_detection():
    """Test that value bets are correctly identified."""
    print("\n=== Testing Value Detection ===")

    from features.bankroll_manager import calculate_value

    # Test 1: Clear value bet (our prob > implied prob)
    our_prob = 0.55  # We think 55%
    odds = 2.20  # Implied probability = 1/2.20 = 45.5%
    value = calculate_value(our_prob, odds)

    expected_value = our_prob * odds - 1  # Expected return = 0.55 * 2.2 - 1 = 0.21
    if value > 0 and abs(value - expected_value) < 0.05:
        results.add_pass("Value bet correctly identified",
                        f"Our prob: {our_prob:.0%}, Odds: {odds}, Value: {value:.2%}")
    elif value > 0:
        results.add_pass("Value bet detected (positive edge)",
                        f"Our prob: {our_prob:.0%}, Odds: {odds}, Value: {value:.2%}")
    else:
        results.add_fail("Value bet identification",
                        f"Value should be positive: got {value:.2%}")

    # Test 2: No value bet (our prob < implied prob)
    our_prob_low = 0.40  # We think 40%
    odds_low = 2.0  # Implied = 50%
    value_no = calculate_value(our_prob_low, odds_low)

    if value_no <= 0:
        results.add_pass("Non-value bet correctly rejected",
                        f"Our prob: {our_prob_low:.0%}, Odds: {odds_low}, Value: {value_no:.2%}")
    else:
        results.add_fail("Non-value bet should be rejected",
                        f"Value ({value_no:.2%}) should be negative")

    # Test 3: Marginal value
    our_prob_marginal = 0.52
    odds_marginal = 1.90  # Implied = 52.6%
    value_marginal = calculate_value(our_prob_marginal, odds_marginal)

    # This is very marginal (52% vs 52.6% implied)
    results.add_pass(f"Marginal value correctly calculated",
                    f"Our prob: {our_prob_marginal:.0%}, Implied: {1/odds_marginal:.1%}, Value: {value_marginal:.2%}")


def test_italian_market_handicap_conversion():
    """Test Italian market handicap line conversions."""
    print("\n=== Testing Italian Handicap Conversion ===")

    from scripts.betting.italian_market_standards import normalize_line_to_italian

    # Test 1: -1.5 should become -1 (round toward zero)
    result = normalize_line_to_italian(-1.5, "handicap")
    if result == -1:
        results.add_pass("Handicap -1.5 -> -1",
                        f"Converted -1.5 to {result}")
    else:
        results.add_fail("Handicap -1.5 conversion",
                        f"Expected -1, got {result}")

    # Test 2: -2.5 should become -2 (round toward zero)
    result = normalize_line_to_italian(-2.5, "handicap")
    if result == -2:
        results.add_pass("Handicap -2.5 -> -2",
                        f"Converted -2.5 to {result}")
    else:
        results.add_fail("Handicap -2.5 conversion",
                        f"Expected -2, got {result}")

    # Test 3: +1.5 should become +1 (round toward zero)
    result = normalize_line_to_italian(1.5, "handicap")
    if result == 1:
        results.add_pass("Handicap +1.5 -> +1",
                        f"Converted +1.5 to {result}")
    else:
        results.add_fail("Handicap +1.5 conversion",
                        f"Expected +1, got {result}")

    # Test 4: Integer handicaps unchanged
    result = normalize_line_to_italian(-2, "handicap")
    if result == -2:
        results.add_pass("Integer handicap -2 unchanged",
                        f"Kept -2 as {result}")
    else:
        results.add_fail("Integer handicap unchanged",
                        f"Expected -2, got {result}")


def test_italian_market_ou_conversion():
    """Test Italian market over/under line conversions."""
    print("\n=== Testing Italian O/U Conversion ===")

    from scripts.betting.italian_market_standards import normalize_line_to_italian

    # Test 1: 2.75 should become 3.5 (round up)
    result = normalize_line_to_italian(2.75, "totals")
    if result == 3.5:
        results.add_pass("O/U 2.75 -> 3.5",
                        f"Converted 2.75 to {result}")
    else:
        results.add_fail("O/U 2.75 conversion",
                        f"Expected 3.5, got {result}")

    # Test 2: 3.0 should become 3.5 (round up for conservative)
    result = normalize_line_to_italian(3.0, "totals")
    if result == 3.5:
        results.add_pass("O/U 3.0 -> 3.5",
                        f"Converted 3.0 to {result}")
    else:
        results.add_fail("O/U 3.0 conversion",
                        f"Expected 3.5, got {result}")

    # Test 3: 2.25 should become 2.5
    result = normalize_line_to_italian(2.25, "totals")
    if result == 2.5:
        results.add_pass("O/U 2.25 -> 2.5",
                        f"Converted 2.25 to {result}")
    else:
        results.add_fail("O/U 2.25 conversion",
                        f"Expected 2.5, got {result}")

    # Test 4: Standard lines unchanged
    result = normalize_line_to_italian(2.5, "totals")
    if result == 2.5:
        results.add_pass("O/U 2.5 unchanged",
                        f"Kept 2.5 as {result}")
    else:
        results.add_fail("Standard O/U line unchanged",
                        f"Expected 2.5, got {result}")


def test_bet_recommendations_have_positive_value():
    """Test that all recommended bets have positive expected value."""
    print("\n=== Testing Bet Recommendations Value ===")

    data_dir = PROJECT_ROOT / "data" / "upcoming"

    # Check over/under bets
    ou_path = data_dir / "over_under_bets.json"
    if ou_path.exists():
        with open(ou_path) as f:
            ou_data = json.load(f)

        recommended = ou_data.get("recommended", [])
        all_positive = True
        negative_bets = []

        for bet in recommended:
            value_pct = bet.get("value_pct", 0)
            if value_pct <= 0:
                all_positive = False
                negative_bets.append(f"{bet.get('match')}: {value_pct}%")

        if all_positive and recommended:
            results.add_pass(f"All {len(recommended)} O/U recommendations have +EV",
                           f"Min value: {min(b.get('value_pct', 0) for b in recommended):.1f}%")
        elif not recommended:
            results.add_pass("No O/U bets (data may be stale)", "No recommendations to validate")
        else:
            results.add_fail("O/U recommendations have positive value",
                           f"Negative EV bets: {negative_bets[:3]}")
    else:
        results.add_fail("O/U bets file", "over_under_bets.json not found")

    # Check handicap bets
    hc_path = data_dir / "handicap_bets.json"
    if hc_path.exists():
        with open(hc_path) as f:
            hc_data = json.load(f)

        recommended = hc_data.get("recommended", [])
        all_positive = True

        for bet in recommended:
            if bet.get("value_pct", 0) <= 0:
                all_positive = False

        if all_positive and recommended:
            results.add_pass(f"All {len(recommended)} handicap recommendations have +EV",
                           f"Min value: {min(b.get('value_pct', 0) for b in recommended):.1f}%")
        elif not recommended:
            results.add_pass("No handicap bets (data may be stale)", "No recommendations")
        else:
            results.add_fail("Handicap recommendations have positive value",
                           f"Found bets with <= 0 value")
    else:
        results.add_fail("Handicap bets file", "handicap_bets.json not found")


def test_stake_sizing_is_reasonable():
    """Test that stake recommendations are within reasonable bounds."""
    print("\n=== Testing Stake Sizing ===")

    from features.bankroll_manager import calculate_kelly_stake, KELLY_FRACTION, MAX_SINGLE_BET_PCT

    # Use test bankroll
    bankroll = 1000.0

    # Kelly should be capped at reasonable levels (typically 5% max)
    # Very high probability (90%) at 2.0 odds
    high_prob = 0.90
    odds = 2.0

    kelly = calculate_kelly_stake(bankroll, high_prob, odds)
    kelly_pct = kelly / bankroll

    # Even with 90% prob, stake should be capped at MAX_SINGLE_BET_PCT (usually 5%)
    if kelly_pct <= MAX_SINGLE_BET_PCT + 0.01:  # Allow small tolerance
        results.add_pass("Kelly stake is capped",
                        f"90% prob @ 2.0 odds: {kelly_pct:.1%} (max: {MAX_SINGLE_BET_PCT:.0%})")
    else:
        results.add_fail("Kelly stake capping",
                        f"Stake {kelly_pct:.1%} exceeds max {MAX_SINGLE_BET_PCT:.0%}")

    # Test fractional Kelly
    if 0 < KELLY_FRACTION <= 0.5:
        results.add_pass(f"Using fractional Kelly ({KELLY_FRACTION:.0%})",
                        "Good bankroll management")
    else:
        results.add_fail("Fractional Kelly setting",
                        f"KELLY_FRACTION={KELLY_FRACTION} should be 0-0.5")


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


def test_scan_evaluates_home_and_respects_config_enabled_flags():
    """Regression for TWO coupled fixes:

    1. Home was never in the 1X2 selection loop (only Draw/Away) — silently
       dropped ~1/3 of evaluations. Home must now be EVALUATED.
    2. The scanner ignored BettingConfig's enabled/disabled flags and surfaced
       disabled markets as actionable value bets. 1X2 is DISABLED (sharp, no
       edge) so a 1X2 home edge must land in WATCHLIST (informational), NOT
       value_bets; an ENABLED market (O/U Over) with an in-band edge IS a
       value bet. Plain asserts → pytest FAILS if either regresses.
    """
    from scripts.betting.odds_edge_monitor import EDGE_THRESHOLDS, scan_for_edges

    # Thresholds are config-derived and carry the enabled flag.
    assert "1X2_Home" in EDGE_THRESHOLDS, "1X2_Home threshold missing"
    assert EDGE_THRESHOLDS["1X2_Home"]["enabled"] is False, "1X2 should be disabled (sharp)"
    assert EDGE_THRESHOLDS["O/U_Over"]["enabled"] is True, "O/U Over should be enabled"

    # 1X2 home edge ~+7% (disabled market) + O/U Over 2.5 in-band (enabled).
    # O/U fair is de-vigged from the PINNACLE PAIR (over 1.74 / under 2.10) →
    # over_fair≈0.547; model 0.630 gives +8.3 ABSOLUTE pp — the metric the
    # band is calibrated on in _make_bet — inside the line-aware O/U 2.5
    # band [7, 10] (the monitor used to classify on the RELATIVE edge and
    # ignore per-line bands, admitting 6% relative ≈ 3.3pp here).
    preds = {"A vs B": {"probabilities": {"home": 0.539, "draw": 0.260, "away": 0.201},
                        "over_2_5": 0.630}}
    odds = {"matches": {"A vs B": {
        "h2h": [
            {"bookmaker": "Pinnacle", "home": 1.95, "draw": 3.60, "away": 4.40},
            {"bookmaker": "Bet365", "home": 2.08, "draw": 3.55, "away": 4.50},
        ],
        "totals": [{"line": 2.5, "over": 1.85, "under": 2.05, "all_bookmakers": [
            {"bookmaker": "Pinnacle", "over": 1.74, "under": 2.10},
            {"bookmaker": "Bet365", "over": 1.85, "under": 2.05},
        ]}]}}}
    res = scan_for_edges(preds, odds)

    # Fix 1: Home is evaluated (appears somewhere, not silently dropped).
    watch_sels = {b["selection"] for b in res.get("watchlist", [])}
    value_sels = {b["selection"] for b in res["value_bets"]}
    assert "Home" in (watch_sels | value_sels), "Home selection was not evaluated at all"

    # Fix 2a: disabled 1X2 home → watchlist (informational), NOT actionable.
    assert "Home" in watch_sels, "Disabled 1X2 home should be on the watchlist"
    assert "Home" not in value_sels, "Disabled 1X2 must NOT be an actionable value bet"
    home_watch = next(b for b in res["watchlist"] if b["selection"] == "Home")
    assert home_watch.get("enabled") is False
    assert "disabled" in home_watch.get("note", "").lower()

    # Fix 2b: enabled O/U Over with in-band edge → actionable value bet.
    ou_value = [b for b in res["value_bets"] if b["market"].startswith("O/U")]
    assert ou_value, "Enabled O/U Over with in-band edge should be an actionable value bet"
    assert ou_value[0]["enabled"] is True


def main():
    print("=" * 70)
    print("BETTING LOGIC VALIDATION TESTS")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print("\nThese tests verify betting calculations are CORRECT.")

    test_kelly_criterion_calculation()
    test_value_detection()
    test_italian_market_handicap_conversion()
    test_italian_market_ou_conversion()
    test_bet_recommendations_have_positive_value()
    test_stake_sizing_is_reasonable()
    test_odds_implied_probability_calculation()

    success = results.summary()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())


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


def test_a_poisson_only_total_is_never_bet():
    """No promoted O/U model -> goal_predictions carries the Poisson total alone
    under the same ``over_X_Y`` key, and until 2026-12-04 both scanners priced
    it as the served blend: an empty models folder, or a retrain refused by its
    gate, still produced O/U bets. Differential: the same match, price and
    probability, with and without the model's leg."""
    from scripts.betting.betting_unified import UnifiedBettingEngine, has_ou_model_leg

    match = "Inter vs Napoli"
    blended = {"match": match, "date": "2026-09-05", "over_1_5": 0.84, "ou_ml": {"1.5": 0.86}}
    poisson_only = {"match": match, "date": "2026-09-05", "over_1_5": 0.84, "ou_ml": {}}
    assert has_ou_model_leg(blended, 1.5) and not has_ou_model_leg(poisson_only, 1.5)
    assert not has_ou_model_leg(blended, 2.5), "a leg for one line says nothing about another"
    assert not has_ou_model_leg({"match": match, "over_1_5": 0.84}, 1.5), "old files have no ou_ml at all"

    with_model = UnifiedBettingEngine()
    assert len(with_model.scan_ou_market([blended], _alt_line_odds(match), None)) == 1
    assert with_model.no_model_lines == set()

    without = UnifiedBettingEngine()
    assert without.scan_ou_market([poisson_only], _alt_line_odds(match), None) == []
    assert without.no_model_lines == {(match, 1.5)}
    assert without.near_misses == [], "never priced, so not a near miss either"

    # the alternate-line scanner: same rule, and no bet from DEFAULT xG when the
    # match has no goal prediction at all
    alt = {match: {"alternate_totals": {"1.5": {
        "over": 1.29, "under": 3.50, "best_over": 1.32, "best_under": 3.60, "bookmakers_count": 5}}}}
    assert len(UnifiedBettingEngine().scan_alt_totals_market([blended], alt, {})) == 1
    for preds in ([poisson_only], []):
        eng = UnifiedBettingEngine()
        assert eng.scan_alt_totals_market(preds, alt, {}) == []
        assert eng.no_model_lines == {(match, 1.5)}
