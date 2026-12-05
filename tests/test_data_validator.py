"""The post-pipeline validator holds the odds file to the matches its source prices.

The predictions look ten days ahead; the free price file lists the next round
only. Until 2026-12-04 the second round counted as "missing" and every keyless
run ended on a CRITICAL ("odds_full.json: missing 10/19"), the kind of standing
alarm that hid the August league leak for three days.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from scripts.utils import data_validator as dv

NOW = datetime(2026, 12, 4, 18, 0, tzinfo=UTC)
WEEKEND = [("Monza vs Como", "2026-12-05"), ("Napoli vs Lecce", "2026-12-05"), ("Milan vs Parma", "2026-12-06"),
           ("Lazio vs Atalanta", "2026-12-06"), ("Venezia vs Sassuolo", "2026-12-07")]
NEXT_ROUND = [("Udinese vs Frosinone", "2026-12-11"), ("Como vs Bologna", "2026-12-12"),
              ("Inter vs Torino", "2026-12-13"), ("Juventus vs Monza", "2026-12-14")]


@pytest.fixture
def slate(monkeypatch, tmp_path):
    monkeypatch.setattr(dv, "UPCOMING_DIR", tmp_path)
    monkeypatch.setattr(dv, "now_utc", lambda: NOW)

    def write(predicted, priced):
        preds = [{"match": m, "date": d} if d else {"match": m} for m, d in predicted]
        (tmp_path / "predictions.json").write_text(json.dumps({"predictions": preds}))
        matches = {m: {"commence_time": f"{d}T14:00:00Z", "h2h": {"home": 2.0, "draw": 3.3, "away": 3.9}}
                   for m, d in priced}
        (tmp_path / "odds_full.json").write_text(json.dumps({"league": "serie_a", "matches": matches}))
        issues: dict[str, list] = {"critical": [], "warning": [], "info": []}
        dv._check_cross_coverage(issues)
        return {level: [line for line in lines if line.startswith("odds_full.json")] for level, lines in issues.items()}

    return write


def test_a_round_the_source_has_not_priced_yet_is_not_a_missing_price(slate):
    issues = slate(WEEKEND + NEXT_ROUND, WEEKEND)
    assert issues["critical"] == [] and issues["warning"] == []
    assert issues["info"] == ["odds_full.json: 4 predictions.json matches are played after 2026-12-07, "
                              "the last day the source prices"]


def test_a_match_inside_the_priced_days_with_no_price_is_named(slate):
    issues = slate(WEEKEND + NEXT_ROUND, [m for m in WEEKEND if m[0] != "Milan vs Parma"])
    assert issues["critical"] == []
    assert issues["warning"] == ["odds_full.json: no price for Milan vs Parma "
                                 "(1/5 predictions.json matches the source should list)"]


def test_a_weekend_mostly_unpriced_is_critical_on_the_weekends_own_count(slate):
    issues = slate(WEEKEND + NEXT_ROUND, [WEEKEND[0], WEEKEND[-1]])
    assert issues["critical"] == ["odds_full.json: missing 3/5 predictions.json matches"]


def test_a_file_that_prices_nothing_vouches_for_nothing(slate):
    issues = slate(WEEKEND + NEXT_ROUND, [])
    assert issues["critical"] == ["odds_full.json: missing 9/9 predictions.json matches"]
    assert issues["info"] == []


def test_a_match_played_by_tomorrow_is_expected_whatever_the_file_prices(slate):
    """The file's last priced day is the 4th; the matches of the 5th (tomorrow)
    cannot hide behind it, the ones of the 6th and later can."""
    friday = [("Roma vs Bologna", "2026-12-04")]
    issues = slate(friday + WEEKEND, friday)
    assert issues["critical"] == ["odds_full.json: missing 2/3 predictions.json matches"]


def test_a_prediction_with_no_date_is_expected_to_be_priced(slate):
    issues = slate(WEEKEND + [("Inter vs Torino", "")], WEEKEND)
    assert issues["warning"] == ["odds_full.json: no price for Inter vs Torino "
                                 "(1/6 predictions.json matches the source should list)"]
