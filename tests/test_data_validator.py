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


def test_one_check_counts_the_prices_and_it_is_the_one_that_knows_the_source(slate, tmp_path):
    """The league check kept a count of its own ("Only 6/16 prediction matches
    found in odds_full.json"): a WARNING on every keyless run, over the round
    the free file does not list. It says which league a file is, nothing else."""
    slate(WEEKEND[:2] + NEXT_ROUND + [("Roma vs Genoa", "2026-12-13")], WEEKEND[:2])
    issues: dict[str, list] = {"critical": [], "warning": [], "info": []}
    dv._check_league_consistency(issues)
    assert issues == {"critical": [], "warning": [], "info": []}

    # what it is for: an odds file of another league under the Serie A name
    matches = {"Arsenal vs Chelsea": {"commence_time": "2026-12-05T14:00:00Z"}}
    (tmp_path / "odds_full.json").write_text(json.dumps({"matches": matches}))
    dv._check_league_consistency(issues)
    assert len(issues["critical"]) == 1 and "LEAGUE MISMATCH" in issues["critical"][0]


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


# --- How old the odds file may be ---------------------------------------------
#
# The free fixtures file changes twice a week; between two of them the keyless
# refresh leaves the odds file alone, rightly. Aged by the clock that was
# "odds_full.json: 14.3h old (limit 12h)", CRITICAL, on every run from the
# second morning on (2026-12-05, twice before noon).


@pytest.fixture
def odds_age(monkeypatch, tmp_path):
    """Write an odds file with a source and a sample time, age the file on disk,
    say when the free site was last asked and what it had published; get the
    validator's lines about it."""
    import os
    from datetime import timedelta

    import scripts.data.fd_fixture_odds as fd

    monkeypatch.setattr(dv, "UPCOMING_DIR", tmp_path)
    monkeypatch.setattr(dv, "now_utc", lambda: NOW)
    cache = tmp_path / "fd_fixtures.json"
    monkeypatch.setattr(fd, "CACHE_PATH", cache)

    def write(source, sampled_h_ago, file_age_h, asked_h_ago=None, published_h_ago=None):
        doc: dict = {"league": "serie_a", "matches": {}}
        if source:
            doc["source"] = source
        if sampled_h_ago is not None:
            doc["priced_at"] = (NOW - timedelta(hours=sampled_h_ago)).isoformat()
        path = tmp_path / "odds_full.json"
        path.write_text(json.dumps(doc))
        then = (NOW - timedelta(hours=file_age_h)).timestamp()
        os.utime(path, (then, then))
        (tmp_path / "predictions.json").write_text("{}")
        os.utime(tmp_path / "predictions.json", (NOW.timestamp(), NOW.timestamp()))
        cache.unlink(missing_ok=True)
        if asked_h_ago is not None:
            published = None if published_h_ago is None else (NOW - timedelta(hours=published_h_ago)).isoformat()
            cache.write_text(json.dumps({
                "text": "", "fetched_at": (NOW - timedelta(hours=asked_h_ago)).isoformat(), "last_modified": published,
            }))
        issues: dict[str, list] = {"critical": [], "warning": [], "info": []}
        dv._check_staleness(issues)
        return {level: [line for line in lines if line.startswith("odds_full.json")] for level, lines in issues.items()}

    return write


def test_a_free_file_price_is_as_fresh_as_its_source_can_make_it(odds_age):
    """Friday's file, read on Sunday morning, the site asked three hours ago:
    the newest prices in existence. Not a critical, not a warning."""
    said = odds_age("football-data.co.uk", sampled_h_ago=43, file_age_h=40, asked_h_ago=3, published_h_ago=43)
    assert said["critical"] == [] and said["warning"] == []
    assert said["info"] == ["odds_full.json: prices sampled 43h ago by football-data.co.uk, the newest it has "
                            "published (asked 3.0h ago); paper prices"]


def test_the_same_file_from_the_paid_feed_is_still_critical_at_that_age(odds_age):
    """TRUE POSITIVE for the rule above: only the source differs."""
    said = odds_age("the-odds-api.com", sampled_h_ago=43, file_age_h=40, asked_h_ago=3, published_h_ago=43)
    assert said["critical"] == ["odds_full.json: 40.0h old (limit 12h)"]
    # and so is a file that does not say where its prices came from, or when
    assert odds_age(None, sampled_h_ago=43, file_age_h=40, asked_h_ago=3)["critical"]
    assert odds_age("football-data.co.uk", sampled_h_ago=None, file_age_h=40, asked_h_ago=3)["critical"]


def test_a_free_site_nobody_has_asked_lately_is_a_warning(odds_age):
    said = odds_age("football-data.co.uk", sampled_h_ago=43, file_age_h=40, asked_h_ago=13, published_h_ago=43)
    assert said["critical"] == []
    assert said["warning"] == ["odds_full.json: football-data.co.uk was last asked for prices 13.0h ago (limit 12h); "
                               "the ones on disk were sampled 43h ago"]
    never = odds_age("football-data.co.uk", sampled_h_ago=43, file_age_h=40)
    assert never["warning"] == ["odds_full.json: prices sampled 43h ago by football-data.co.uk, and there is no "
                                "record that the site has been asked for a newer file"]


def test_newer_prices_published_than_the_ones_on_disk_is_a_warning(odds_age):
    said = odds_age("football-data.co.uk", sampled_h_ago=96, file_age_h=90, asked_h_ago=2, published_h_ago=4)
    assert said["warning"] == ["odds_full.json: football-data.co.uk published prices at 2026-12-04 14:00 UTC and "
                               "the ones on disk are from 2026-11-30 18:00 UTC"]
