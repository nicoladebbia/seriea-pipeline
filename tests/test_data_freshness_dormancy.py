"""The off-season dormancy flag on /api/data-freshness.

``offseason_dormant`` is not cosmetic: it gates the ``league_hard`` branch and
forces ``ok: True``, so a wrong flag makes the dashboard's staleness banner
permanently green and the endpoint structurally unable to report a hard
failure. It asked ``matches.parquet`` for upcoming fixtures — a results-only
store that has never held a future-dated row — so it read dormant all year and
was masking a live Serie A HTML outage.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tests.league_fixtures import epl_active  # noqa: F401
from web.app import _club_leagues_dormant

HORIZON = 14


def _fixture(league: str, days_out: int) -> dict:
    when = datetime.now(timezone.utc) + timedelta(days=days_out)
    return {
        "league": league,
        "date": when.strftime("%Y-%m-%d"),
        "home_team": "A",
        "away_team": "B",
        "commence_time": when.isoformat(),
    }


def _patch(monkeypatch, within_horizon, season=None):
    """Stub the reader. ``season`` is what an UNBOUNDED read returns — the
    readability probe — and defaults to the same fixtures, since a file holding
    fixtures inside the window necessarily holds them at all."""
    import scripts.utils.match_timing as mt

    full = list(within_horizon) if season is None else list(season)

    def fake(_now, *a, horizon_days=14, **k):
        return full if horizon_days is None else list(within_horizon)

    monkeypatch.setattr(mt, "_load_sofascore_fixtures", fake)


@pytest.mark.usefixtures("epl_active")
def test_a_league_with_fixtures_this_week_is_not_dormant(monkeypatch):
    """MW2 is four days out — neither league is off-season."""
    _patch(monkeypatch, [_fixture("serie_a", 4), _fixture("premier_league", 4)])
    assert _club_leagues_dormant(HORIZON) == {
        "serie_a": False, "premier_league": False
    }


@pytest.mark.usefixtures("epl_active")
def test_one_league_can_be_dormant_while_the_other_plays(monkeypatch):
    """Serie A and the EPL do not share a calendar; the flag is per-league."""
    _patch(monkeypatch, [_fixture("premier_league", 3)])
    assert _club_leagues_dormant(HORIZON) == {
        "serie_a": True, "premier_league": False
    }


def test_an_inactive_league_is_absent_from_the_flags(monkeypatch):
    """As shipped the system is Serie A only. The flags feed ``all_dormant`` and
    the per-league ``offseason_dormant`` field, so a key for a league nobody runs
    is a league the banner can go red (or stay green) about. Absent, not False:
    the EPL fixtures in the calendar must not even produce a key."""
    _patch(monkeypatch, [_fixture("serie_a", 4), _fixture("premier_league", 4)])
    assert _club_leagues_dormant(HORIZON) == {"serie_a": False}

    _patch(monkeypatch, [_fixture("premier_league", 3)], season=[_fixture("serie_a", 60)])
    assert _club_leagues_dormant(HORIZON) == {"serie_a": True}

    # ...and the unreadable-source branch follows the same list.
    _patch(monkeypatch, [], season=[])
    assert _club_leagues_dormant(HORIZON) == {"serie_a": False}


@pytest.mark.usefixtures("epl_active")
def test_a_genuine_off_season_still_reads_dormant(monkeypatch):
    """The flag must keep doing its real job — June has no club fixtures.

    The season file IS readable (next season is published), it simply holds
    nothing within 14 days. That is the case the suppression exists for.
    """
    _patch(monkeypatch, [], season=[_fixture("serie_a", 60),
                                    _fixture("premier_league", 60)])
    assert _club_leagues_dormant(HORIZON) == {
        "serie_a": True, "premier_league": True
    }


@pytest.mark.usefixtures("epl_active")
def test_an_unreadable_fixture_source_is_not_reported_as_off_season(monkeypatch):
    """Silence from a broken source must not suppress the alert it should raise.

    This is the distinction the results-store version could not make at all,
    and the one a naive "no fixtures -> dormant" rewrite would lose again:
    dormant forces ``ok: True``, so mistaking a read failure for the off-season
    turns a real outage into a green banner.
    """
    _patch(monkeypatch, [], season=[])
    assert _club_leagues_dormant(HORIZON) == {
        "serie_a": False, "premier_league": False
    }


def test_the_results_store_is_not_the_fixture_source():
    """The regression itself, against real data.

    ``matches.parquet`` holds only played matches, so any dormancy rule reading
    it returns True forever. This asserts the precondition that made the old
    implementation wrong, so the test cannot pass by accident.
    """
    import pandas as pd

    from config.settings import DATA_DIR

    path = DATA_DIR / "parsed" / "matches.parquet"
    if not path.exists():
        pytest.skip("matches.parquet not on disk")
    m = pd.read_parquet(path, columns=["match_date", "home_score"])
    dates = pd.to_datetime(m["match_date"], errors="coerce")
    assert (dates > datetime.now()).sum() == 0, "premise changed: re-check the rule"
    assert m["home_score"].isna().sum() == 0


# ---------------------------------------------------------------------------
# The verdict: is a PLAYED match missing from the table being served?
# ---------------------------------------------------------------------------


@pytest.fixture
def freshness(monkeypatch):
    """The endpoint with the calendar-vs-table comparison stubbed per test."""
    import web.app as wa

    monkeypatch.setattr(wa, "_club_leagues_dormant", lambda *a, **k: {"serie_a": False})

    def ask(expected, ingested):
        missing = None if expected is None or ingested is None else max(0, expected - ingested)
        lag = {"serie_a": {"expected_played": expected, "ingested_played": ingested, "missing": missing}}
        monkeypatch.setattr(wa, "_league_ingest_lag", lambda *a, **k: lag)
        return wa.app.test_client().get("/api/data-freshness").get_json()

    return ask


def test_a_complete_table_is_ok_whatever_any_other_site_would_answer(freshness):
    """2026-12-05: the table was complete (131 of 130 expected) and every page
    carried a red "CRITICAL — Sofascore schema break" banner, because the
    verdict began with a scrape of a site that refuses this machine."""
    body = freshness(130, 131)
    assert body["ok"] is True and body["severity"] == "ok"
    assert "html_ok" not in body["leagues_health"]["serie_a"]
    assert "sofascore" not in str(body).lower()


def test_a_played_match_missing_from_the_table_is_the_one_red_banner(freshness):
    body = freshness(130, 127)
    assert body["ok"] is False and body["severity"] == "table_behind"
    assert "3 played matches not ingested (127/130)" in body["message"]


def test_a_calendar_that_cannot_be_read_is_not_a_clean_bill(freshness):
    """Unknown fails closed: silence from an unreadable source proves nothing."""
    body = freshness(None, None)
    assert body["ok"] is False and body["severity"] == "table_behind"
    assert "coverage unknown" in body["message"]


def test_the_dashboard_never_fetches_from_sofascore():
    """The app asked Sofascore for the league table on every standings
    request and for the match page on every match view, with ESPN's event id.
    Its tables come from the match record; nothing in it opens that site."""
    from pathlib import Path

    import web.app as wa

    source = Path(wa.__file__).read_text()
    assert "sofascore.com" not in source
    assert "sofascore_client" not in source and "curl_cffi" not in source


def test_only_the_unused_second_league_path_can_ask_sofascore():
    """Sofascore refuses this machine, and every request parks the shared
    client for an hour. Three callers were found one at a time after the
    rebuild (the dashboard, the live loop and the team-sheet chain, the
    fantacalcio rest flag), each because its 403 turned up in a log. The
    client's importers are the two modules of the non-Serie-A ingest path,
    which no scheduled job reaches; a new one fails here first."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    askers = set()
    for folder in ("config", "features", "ml", "models", "parser", "pipeline", "scraper", "scripts", "storage", "web"):
        for file in (root / folder).rglob("*.py"):
            text = file.read_text()
            if "sofascore_client" in text or "sofascore.com/api" in text:
                askers.add(file.relative_to(root).as_posix())
    assert askers == {
        "scraper/sofascore_client.py",
        "scraper/sofascore_events.py",
        "scripts/data/matchday_updater.py",
    }


def test_the_table_is_the_match_records_and_nothing_is_preferred_over_it(monkeypatch):
    import web.app as wa

    table = {"standings": {"Inter": {"played": 14, "points": 33}}, "season": "2026-2027",
             "current_matchweek": 14, "league": "serie_a"}
    monkeypatch.setattr(wa, "_compute_standings", lambda league: table)
    assert wa._get_standings("serie_a") is table
