#!/usr/bin/env python3
"""Deep Functional Tests - Feature Impact Validation

These tests verify that features ACTUALLY IMPACT predictions,
not just that they're loaded.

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


def test_weather_impacts_goal_predictions():
    """Test that weather data actually affects goal predictions."""
    print("\n=== Testing Weather Impact on Goals ===")

    from scripts.prediction.weather_integration import get_weather_impact, classify_weather

    # Test 1: Rain should increase goals (per the code: rain +0.20 goals)
    rain_weather = {
        "temperature": 10,
        "precipitation": 10.0,  # Heavy rain (>5mm triggers is_rainy)
        "wind_speed": 3.0,
    }
    rain_weather["conditions"] = classify_weather(rain_weather)
    rain_impact = get_weather_impact(rain_weather)
    rain_goals_adj = rain_impact.get("goals_adj", 0)

    # Test 2: Clear weather should have no adjustment
    clear_weather = {
        "temperature": 20,
        "precipitation": 0.0,
        "wind_speed": 2.0,
    }
    clear_weather["conditions"] = classify_weather(clear_weather)
    clear_impact = get_weather_impact(clear_weather)
    clear_goals_adj = clear_impact.get("goals_adj", 0)

    # Rain should have positive goals adjustment per the code (+0.20)
    if rain_goals_adj > clear_goals_adj:
        results.add_pass("Rain affects goal prediction",
                        f"Rain: {rain_goals_adj:+.2f}, Clear: {clear_goals_adj:+.2f}")
    elif rain_goals_adj == clear_goals_adj == 0:
        results.add_fail("Rain affects goal prediction",
                        f"Weather not affecting goals: both = {rain_goals_adj}")
    else:
        results.add_fail("Rain affects goal prediction",
                        f"Rain ({rain_goals_adj:+.2f}) should differ from Clear ({clear_goals_adj:+.2f})")

    # Test 3: Wind should reduce goals (-0.22 per the code)
    windy_weather = {
        "temperature": 15,
        "precipitation": 0.0,
        "wind_speed": 35.0,  # Very windy (>30 triggers is_windy)
    }
    windy_weather["conditions"] = classify_weather(windy_weather)
    windy_impact = get_weather_impact(windy_weather)
    windy_goals_adj = windy_impact.get("goals_adj", 0)

    if windy_goals_adj < clear_goals_adj:
        results.add_pass("High wind reduces goal prediction",
                        f"Windy: {windy_goals_adj:+.2f}, Clear: {clear_goals_adj:+.2f}")
    else:
        results.add_fail("High wind reduces goal prediction",
                        f"Wind ({windy_goals_adj:+.2f}) should be < Clear ({clear_goals_adj:+.2f})")


def test_form_impacts_predictions():
    """Test that team form actually affects predictions."""
    print("\n=== Testing Form Impact on Predictions ===")

    from scripts.prediction.current_form_calculator import identify_factors

    # Test hot home vs cold away
    match = {"home_team": "Lecce", "away_team": "Empoli"}

    # Hot home form
    hot_home_form = {"form_status": "hot", "ppg": 2.8}
    cold_away_form = {"form_status": "cold", "ppg": 0.6}
    elo_diff = 100  # Home favorite

    factors_hot_home = identify_factors(hot_home_form, cold_away_form, elo_diff, match)

    if "hot_home" in factors_hot_home:
        results.add_pass("Hot home team gets 'hot_home' factor",
                        f"Factors: {factors_hot_home}")
    else:
        results.add_fail("Hot home team gets 'hot_home' factor",
                        f"'hot_home' not in factors: {factors_hot_home}")

    if "cold_away" in factors_hot_home:
        results.add_pass("Cold away team gets 'cold_away' factor",
                        f"Factors: {factors_hot_home}")
    else:
        results.add_fail("Cold away team gets 'cold_away' factor",
                        f"'cold_away' not in factors: {factors_hot_home}")

    # Test cold home
    cold_home_form = {"form_status": "cold", "ppg": 0.6}
    hot_away_form = {"form_status": "hot", "ppg": 2.8}
    factors_cold_home = identify_factors(cold_home_form, hot_away_form, -100, match)

    if "cold_home" in factors_cold_home:
        results.add_pass("Cold home team gets 'cold_home' factor",
                        f"Factors: {factors_cold_home}")
    else:
        results.add_fail("Cold home team gets 'cold_home' factor",
                        f"'cold_home' not in factors: {factors_cold_home}")


def test_stadium_size_impacts_predictions():
    """Test that big stadium factor is applied correctly."""
    print("\n=== Testing Stadium Size Impact ===")

    from scripts.prediction.current_form_calculator import identify_factors

    # Inter at San Siro (big stadium - in the list)
    match_big_stadium = {"home_team": "Inter", "away_team": "Lecce"}
    home_form = {"form_status": "normal", "ppg": 2.2}
    away_form = {"form_status": "normal", "ppg": 1.0}
    elo_diff = 300  # Big home favorite

    factors_inter = identify_factors(home_form, away_form, elo_diff, match_big_stadium)

    if "big_stadium" in factors_inter:
        results.add_pass("Big stadium factor applied for Inter",
                        f"Factors: {factors_inter}")
    else:
        results.add_fail("Big stadium factor applied for Inter",
                        f"'big_stadium' not in factors: {factors_inter}")

    # Test small stadium team
    match_small_stadium = {"home_team": "Lecce", "away_team": "Empoli"}
    factors_lecce = identify_factors(home_form, away_form, 50, match_small_stadium)

    if "big_stadium" not in factors_lecce:
        results.add_pass("Small stadium (Lecce) does NOT get big_stadium factor",
                        f"Factors: {factors_lecce}")
    else:
        results.add_fail("Small stadium should not get big_stadium factor",
                        f"Unexpected 'big_stadium' in: {factors_lecce}")


def test_elo_difference_impacts_favorite_status():
    """Test that Elo difference creates favorite/underdog factors."""
    print("\n=== Testing Elo Impact on Favorite Status ===")

    from scripts.prediction.current_form_calculator import identify_factors

    # Big home favorite (Elo diff >= 200)
    match = {"home_team": "Lecce", "away_team": "Empoli"}
    home_form = {"form_status": "normal", "ppg": 2.0}
    away_form = {"form_status": "normal", "ppg": 1.0}

    # Test big home favorite (200+ Elo diff)
    factors_big_fav = identify_factors(home_form, away_form, 250, match)

    if "big_home_favorite" in factors_big_fav:
        results.add_pass("Big Elo diff (250) creates 'big_home_favorite'",
                        f"Factors: {factors_big_fav}")
    else:
        results.add_fail("Big Elo diff creates 'big_home_favorite'",
                        f"No big_home_favorite in: {factors_big_fav}")

    # Test home favorite (100-199 Elo diff)
    factors_home_fav = identify_factors(home_form, away_form, 150, match)

    if "home_favorite" in factors_home_fav and "big_home_favorite" not in factors_home_fav:
        results.add_pass("Medium Elo diff (150) creates 'home_favorite' only",
                        f"Factors: {factors_home_fav}")
    else:
        results.add_fail("Medium Elo diff creates 'home_favorite'",
                        f"Factors: {factors_home_fav}")

    # Test away favorite (Elo diff <= -100)
    factors_away_fav = identify_factors(home_form, away_form, -150, match)

    if "away_favorite" in factors_away_fav:
        results.add_pass("Negative Elo diff (-150) creates 'away_favorite'",
                        f"Factors: {factors_away_fav}")
    else:
        results.add_fail("Negative Elo diff creates 'away_favorite'",
                        f"No away_favorite in: {factors_away_fav}")


def test_a_referee_is_read_from_his_record_and_from_the_typed_lists_only_without_one():
    """The record decides when there is one (ten matches); the typed lists are
    the fallback. The check this replaces asked the live record about the first
    name on the strict list and counted the answer "neutral" as a pass."""
    from scripts.prediction.referee_integration import (
        HOME_FAVORING_REFS,
        STRICT_REFS,
        _classify_from_hardcoded,
        _classify_from_profile,
        classify_referee,
    )

    def from_record(home_win_pct: float, yellows: float) -> dict:
        return _classify_from_profile({"matches": 60, "home_win_pct": home_win_pct, "avg_yellows_per_match": yellows})

    assert from_record(45.0, 5.4)["bias_type"] == "strict"
    assert from_record(45.0, 3.6)["bias_type"] == "lenient"
    assert from_record(45.0, 4.5)["bias_type"] == "neutral"
    home = from_record(56.0, 4.5)
    assert home["bias_type"] == "home_favoring" and home["home_win_lift"] > 0
    away = from_record(35.0, 4.5)
    assert away["bias_type"] == "away_favoring" and away["home_win_lift"] < 0

    for name in STRICT_REFS:
        assert _classify_from_hardcoded(name)["bias_type"] == "strict", name
    for name in HOME_FAVORING_REFS:
        typed = _classify_from_hardcoded(name)
        assert typed["bias_type"] == "home_favoring" and typed["home_win_lift"] > 0, name
    assert _classify_from_hardcoded("Nobody On Any List")["bias_type"] == "neutral"
    assert classify_referee("")["bias_type"] == "unknown"
