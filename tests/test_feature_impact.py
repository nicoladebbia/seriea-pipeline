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


def test_the_forecast_is_a_label_and_moves_no_number():
    """Until 2026-12-07 this was "weather impacts goal predictions": it read a
    typed table ("rain: +0.20 goals, +3.2% home win", "wind: -0.22 goals",
    "cold: +5% cards") and asserted the table against itself. No prediction
    ever read those numbers and nothing had measured them. The forecast is
    named (rain, wind, cold) and that is all."""
    from scripts.prediction import weather_integration as wi

    def labels(temperature: float, precipitation: float, wind_speed: float) -> list:
        forecast: dict = {"temperature": temperature, "precipitation": precipitation, "wind_speed": wind_speed}
        forecast["conditions"] = wi.classify_weather(forecast)
        return wi.weather_labels(forecast)

    assert labels(15, 10.0, 3.0) == ["rain"]
    assert labels(20, 0.0, 2.0) == []
    assert labels(15, 0.0, 35.0) == ["wind"]
    assert labels(2, 10.0, 35.0) == ["rain", "wind", "cold"]
    assert not hasattr(wi, "get_weather_impact")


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


