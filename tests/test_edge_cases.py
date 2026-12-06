#!/usr/bin/env python3
"""Edge Case Tests - Validate Error Handling and Graceful Degradation

These tests verify the system handles:
1. Missing data gracefully
2. Invalid inputs safely
3. API failures with recovery
4. Extreme values correctly

"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))



class Results:
    """What a check in this file reports. A failed one fails the test: until
    2026-12-05 it was printed and counted, and the test passed."""

    def add_pass(self, test_name: str, details: str = "") -> None:
        print(f"  [PASS] {test_name}" + (f": {details}" if details else ""))

    def add_fail(self, test_name: str, error: str = "") -> None:
        pytest.fail(f"{test_name}: {error}")


results = Results()


def test_extreme_values():
    """Test handling of extreme values."""
    print("\n=== Testing Extreme Values ===")

    from scripts.prediction.current_form_calculator import identify_factors

    # Extreme Elo difference (1000 points)
    home_form = {"form_status": "hot"}
    away_form = {"form_status": "cold"}
    extreme_elo = 1000

    try:
        factors = identify_factors(home_form, away_form, extreme_elo, {"home_team": "Inter", "away_team": "Lecce"})

        if "big_home_favorite" in factors:
            results.add_pass("Extreme Elo (1000) handled", f"Factors: {factors}")
        else:
            results.add_fail("Extreme Elo handled", f"Expected big_home_favorite")

    except Exception as e:
        results.add_fail("Extreme Elo doesn't crash", f"Crashed with: {e}")

    # Negative Elo difference (extreme underdog)
    try:
        factors = identify_factors(home_form, away_form, -500, {"home_team": "Lecce", "away_team": "Inter"})

        if "big_away_favorite" in factors or "away_favorite" in factors:
            results.add_pass("Extreme negative Elo (-500) handled", f"Factors: {factors}")
        else:
            results.add_fail("Extreme negative Elo handled", f"Expected away_favorite")

    except Exception as e:
        results.add_fail("Extreme negative Elo doesn't crash", f"Crashed with: {e}")


def test_weather_missing_data():
    """Test weather integration with missing data."""
    print("\n=== Testing Weather Missing Data ===")

    from scripts.prediction.weather_integration import get_weather_impact

    # Empty weather dict
    empty_result = get_weather_impact({})

    if empty_result.get("goals_adj", None) == 0:
        results.add_pass("Empty weather returns 0 adjustment")
    else:
        results.add_fail("Empty weather returns 0 adjustment", f"Got: {empty_result}")

    # None weather
    none_result = get_weather_impact(None)

    if none_result.get("goals_adj", None) == 0:
        results.add_pass("None weather returns 0 adjustment")
    else:
        results.add_fail("None weather returns 0 adjustment", f"Got: {none_result}")
