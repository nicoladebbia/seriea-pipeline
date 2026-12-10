"""The free fixtures file as the odds source of last resort.

With no Odds API key (or a quota stop) the engine had no odds_full file at all
and priced nothing. football-data.co.uk publishes the coming round's 1X2 and
over/under 2.5 for free, twice a week. What these tests pin is that its prices
arrive with their OWN age: a download made a minute ago holds prices sampled
days earlier, and everything downstream ages a price by ``priced_at``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

import scripts.data.fd_fixture_odds as FD
import scripts.data.odds_fetcher as OF

NOW = datetime.now(UTC).replace(microsecond=0)
FILE_DATE = NOW - timedelta(hours=46)


def _csv(kickoff: datetime) -> str:
    uk = kickoff.astimezone(FD.UK)
    # the columns the file really carries for Serie A (specimen 2026-12-04): no Pinnacle,
    # two named totals books, and the site's Max / Avg over everything it samples
    head = ("Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A,BWH,BWD,BWA,MaxH,MaxD,MaxA,AvgH,AvgD,AvgA,"
            "BFEH,BFED,BFEA,B365>2.5,B365<2.5,Max>2.5,Max<2.5,Avg>2.5,Avg<2.5,BFE>2.5,BFE<2.5")
    serie_a = (f"I1,{uk:%d/%m/%Y},{uk:%H:%M},Udinese,Lazio,2.90,3.20,2.55,2.85,3.25,2.55,3.05,3.35,2.65,2.88,3.21,2.56,"
               "3.00,3.30,2.62,2.38,1.57,2.50,1.66,2.36,1.58,2.44,1.64")
    other = (f"E0,{uk:%d/%m/%Y},{uk:%H:%M},Arsenal,Chelsea,1.78,3.75,4.40,1.80,3.70,4.33,1.85,3.95,4.70,1.79,3.76,4.41,"
             "1.82,3.90,4.60,1.67,2.15,1.75,2.26,1.68,2.16,1.72,2.24")
    return "\n".join((head, serie_a, other)) + "\n"


@pytest.fixture
def fixtures_file(monkeypatch):
    payload = {"text": _csv(NOW + timedelta(hours=40)), "fetched_at": NOW.isoformat(),
               "last_modified": FILE_DATE.isoformat()}
    monkeypatch.setattr(FD, "download", lambda now=None, cache_path=None: payload)
    return payload


@pytest.fixture
def no_api(monkeypatch, tmp_path):
    """The Odds API answers nothing; every file the fetcher writes is under tmp_path."""
    monkeypatch.setattr(OF, "DATA_DIR", tmp_path)
    monkeypatch.setattr(OF, "API_KEY", "")          # the machine's standing state: nothing can be bought
    monkeypatch.setattr(OF, "fetch_market_odds", lambda *a, **k: [])
    monkeypatch.setattr(OF, "get_usage_summary", lambda: {"daily_used": 0, "daily_limit": 0})

    def _no_extras(*a, **k):
        raise AssertionError("the per-event markets exist only behind the API")

    monkeypatch.setattr(OF, "fetch_extra_markets_per_event", _no_extras)
    return tmp_path


def test_the_snapshot_is_dated_by_the_file_not_by_the_download(fixtures_file):
    events, priced_at = FD.fixture_odds_snapshot("serie_a", now=NOW)
    assert [e["home_team"] for e in events["h2h"]] == ["Udinese"], "another league's row is not Serie A's"
    assert len(events["totals"]) == 1
    assert datetime.fromisoformat(priced_at) == FILE_DATE
    assert FD.fetch_fixture_odds("serie_a", now=NOW) == events

    fixtures_file["last_modified"] = None
    events, priced_at = FD.fixture_odds_snapshot("serie_a", now=NOW)
    assert events["h2h"] and priced_at == "", "an undated file says so instead of claiming the download time"


def test_with_no_api_answer_the_slate_is_priced_from_the_fixtures_file_at_its_own_age(fixtures_file, no_api):
    # the clock of this call, not of the module's import: NOW is taken when pytest
    # collects, and a busy run reaches this test more than a minute later
    asked = datetime.now(UTC)
    matches = OF.fetch_and_save_odds(league="serie_a")
    assert list(matches) == ["Udinese vs Lazio"]

    saved = json.loads((no_api / "upcoming" / "odds_full.json").read_text())
    assert saved["source"] == FD.SOURCE
    assert datetime.fromisoformat(saved["priced_at"]) == FILE_DATE
    assert asked <= datetime.fromisoformat(saved["fetched_at"]) <= datetime.now(UTC)

    row = saved["matches"]["Udinese vs Lazio"]
    assert row["source"] == FD.SOURCE and row["priced_at"] == saved["priced_at"], "the engine reads a merge of rows"
    assert row["commence_time"] and row["h2h"]["home"] > 1
    assert [t["line"] for t in row["totals"]] == [2.5], "the file has no 1.5 line"

    # two named books and the site's market average: a consensus the engine can de-vig.
    # The average is never the price a selection is taken at, and "Max" is not carried.
    line = row["totals"][0]
    names = {b["bookmaker"] for b in line["all_bookmakers"]}
    assert names == {"Bet365", "Betfair Exchange", FD.MARKET_AVERAGE} and line["bookmakers_count"] == 3
    from scripts.betting.betting_unified import find_best_odds

    assert find_best_odds(line["all_bookmakers"], "over")[:2] == (2.44, "Betfair Exchange")
    assert find_best_odds(row["h2h"]["all_bookmakers"], "home")[:2] == (3.0, "Betfair Exchange")
    assert max(b["home"] for b in row["h2h"]["all_bookmakers"]) < 3.05, "the Max column is an extreme, not a line"

    # the monitor's freshness is the price's, not the download's
    state = json.loads((no_api / "pipeline_state.json").read_text())
    assert datetime.fromisoformat(state["last_odds_fetch"]) == FILE_DATE
    assert state["last_odds_source"] == FD.SOURCE


def test_the_engine_calls_a_fixtures_file_price_what_it_is(fixtures_file, no_api):
    import scripts.betting.betting_unified as BU

    OF.fetch_and_save_odds(league="serie_a")
    row = json.loads((no_api / "upcoming" / "odds_full.json").read_text())["matches"]["Udinese vs Lazio"]
    ok, why = BU.price_is_takeable(row["priced_at"], BU.now_utc(), row["source"])
    assert ok is False and why == "paper: the price (football-data.co.uk) was sampled 46h ago, nobody can take it now"
    # and on the day the file is an hour old it is still a published sample
    assert BU.price_is_takeable((BU.now_utc() - timedelta(hours=1)).isoformat(), BU.now_utc(), row["source"])[0] is False


def test_a_twice_a_week_file_never_overwrites_a_capture_taken_after_it(fixtures_file, no_api):
    captured = {"fetched_at": (NOW - timedelta(hours=2)).isoformat(), "source": OF.ODDS_API_SOURCE,
                "matches": {"Udinese vs Lazio": {"home_team": "Udinese", "away_team": "Lazio", "marker": "api",
                                                 "commence_time": (NOW + timedelta(hours=40)).isoformat()}}}
    path = no_api / "upcoming" / "odds_full.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(captured))

    assert OF.keyless_fixture_odds("serie_a")[0] == {}
    matches = OF.fetch_and_save_odds(league="serie_a")          # the on-disk copy, served as before
    assert matches["Udinese vs Lazio"]["marker"] == "api"
    assert json.loads(path.read_text()) == captured

    # an older capture is replaced: the file is the newer price
    captured["fetched_at"] = (FILE_DATE - timedelta(hours=5)).isoformat()
    path.write_text(json.dumps(captured))
    assert OF.fetch_and_save_odds(league="serie_a")["Udinese vs Lazio"]["source"] == FD.SOURCE


def test_a_file_that_cannot_be_dated_or_cannot_be_read_is_not_used(fixtures_file, no_api, monkeypatch):
    fixtures_file["last_modified"] = None
    assert OF.keyless_fixture_odds("serie_a") == ({}, "", FD.SOURCE)
    assert OF.fetch_and_save_odds(league="serie_a") == {}
    assert not (no_api / "upcoming" / "odds_full.json").exists()

    def _down(*a, **k):
        raise RuntimeError("site down")

    monkeypatch.setattr(FD, "fixture_odds_snapshot", _down)
    assert OF.fetch_and_save_odds(league="serie_a") == {}, "a free convenience source never fails the fetch"


def test_an_api_answer_is_priced_now_and_says_so(no_api, monkeypatch):
    kickoff = (NOW + timedelta(hours=40)).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = {"home_team": "Udinese", "away_team": "Lazio", "commence_time": kickoff, "h2h": None, "totals": []}
    OF.save_odds({"Udinese vs Lazio": row})
    saved = json.loads((no_api / "upcoming" / "odds_full.json").read_text())
    assert saved["source"] == OF.ODDS_API_SOURCE == saved["matches"]["Udinese vs Lazio"]["source"]
    assert datetime.now(UTC) - datetime.fromisoformat(saved["priced_at"]) < timedelta(minutes=1)
    assert saved["matches"]["Udinese vs Lazio"]["priced_at"] == saved["priced_at"]
