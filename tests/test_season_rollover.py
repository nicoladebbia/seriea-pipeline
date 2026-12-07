"""Season rollover — the August trap.

Every August this repo has broken the same way: a hardcoded `"2025-2026"` goes
stale, the job keeps running, and nothing fails loudly. The fix is two helpers
with deliberately different meanings, and these tests pin the difference.

    get_current_season()          the season to SCRAPE   (calendar)
    latest_season_with_results()  the season to ANALYSE  (played matches)

The mutation these must survive is not "a season rolls over" — it is **next
season's fixtures being ingested with null scores**, which is what makes the
naive `df["season"].max()` wrong. Every test that matters below inserts those
rows, because a suite that only ever sees a settled dataframe stays green while
the helper is broken for its actual job.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import pandas as pd
import pytest

from config.settings import get_current_season, latest_season_with_results, transfer_season


# --------------------------------------------------------------------------
# get_current_season — the calendar side
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "today,expected",
    [
        (_dt.date(2026, 7, 31), "2025-2026"),   # day before rollover
        (_dt.date(2026, 8, 1), "2026-2027"),    # the boundary itself
        (_dt.date(2026, 8, 2), "2026-2027"),
        (_dt.date(2026, 12, 31), "2026-2027"),  # calendar year turns, season does not
        (_dt.date(2027, 1, 1), "2026-2027"),
        (_dt.date(2027, 5, 24), "2026-2027"),   # final matchday
    ],
)
def test_current_season_rolls_on_august_first(monkeypatch, today, expected):
    class _FrozenDate(_dt.date):
        @classmethod
        def today(cls):
            return today

    monkeypatch.setattr("config.settings.date", _FrozenDate)
    assert get_current_season() == expected


# --------------------------------------------------------------------------
# transfer_season — the season the market works on
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "today,expected",
    [
        (_dt.date(2027, 1, 20), "2026-2027"),   # winter window: the season being played
        (_dt.date(2027, 5, 31), "2026-2027"),   # the day before the summer window
        (_dt.date(2027, 6, 1), "2027-2028"),    # it opens: the season about to start
        (_dt.date(2027, 7, 31), "2027-2028"),   # get_current_season() still says 2026-2027
        (_dt.date(2027, 8, 1), "2027-2028"),
        (_dt.date(2027, 12, 31), "2027-2028"),
    ],
)
def test_the_transfer_season_turns_when_the_summer_window_opens(today, expected):
    """Every `season` default on the transfer path was the literal "2026-2027":
    right for one year, then last season's squads for ever."""
    assert transfer_season(today) == expected


def test_the_transfer_season_is_the_current_one_once_it_has_started(monkeypatch):
    for day in (_dt.date(2026, 8, 1), _dt.date(2026, 12, 6), _dt.date(2027, 5, 31)):
        class _FrozenDate(_dt.date):
            @classmethod
            def today(cls, _day=day):
                return _day

        monkeypatch.setattr("config.settings.date", _FrozenDate)
        assert transfer_season() == get_current_season() == "2026-2027"


# --------------------------------------------------------------------------
# latest_season_with_results — the data side
# --------------------------------------------------------------------------
def _frame(rows):
    return pd.DataFrame(rows, columns=["season", "home_score"])


def test_ignores_next_seasons_unplayed_fixtures():
    """THE test. Fixtures are written before kickoff with a null score, so from
    the moment next season's schedule lands, `.max()` names a season with no
    results and every downstream mean/count reads an empty frame."""
    df = _frame(
        [("2025-2026", 1.0)] * 380
        + [("2026-2027", None)] * 380  # schedule ingested, nothing played yet
    )
    assert df["season"].max() == "2026-2027"          # the naive answer...
    assert latest_season_with_results(df) == "2025-2026"  # ...and the right one


def test_follows_the_new_season_once_matches_are_actually_played():
    """The flip side: it must not pin to the old season forever."""
    df = _frame(
        [("2025-2026", 1.0)] * 380
        + [("2026-2027", 2.0)] * 10      # matchweek 1 played
        + [("2026-2027", None)] * 370    # rest of the schedule pending
    )
    assert latest_season_with_results(df) == "2026-2027"


def test_partially_played_current_season_is_still_current():
    df = _frame([("2025-2026", 1.0)] * 676 + [("2025-2026", None)] * 13)
    assert latest_season_with_results(df) == "2025-2026"


def test_returns_none_rather_than_a_wrong_season():
    """Callers must be able to tell 'nothing played' from 'some season'. The
    historical failure here was a soft empty return that looked like success."""
    assert latest_season_with_results(_frame([("2026-2027", None)] * 380)) is None
    assert latest_season_with_results(_frame([])) is None
    assert latest_season_with_results(pd.DataFrame()) is None
    assert latest_season_with_results(None) is None


def test_missing_season_column_is_none_not_an_exception():
    assert latest_season_with_results(pd.DataFrame({"home_score": [1.0]})) is None


def test_alternate_result_column():
    """Player tables mark participation with `minutes`, not `home_score`."""
    df = pd.DataFrame({
        "season": ["2025-2026"] * 3 + ["2026-2027"] * 2,
        "minutes": [90, 90, 45, None, None],
    })
    assert latest_season_with_results(df, result_col="minutes") == "2025-2026"


def test_absent_result_column_falls_back_to_presence():
    """When the frame has no result column at all, every row counts as played —
    correct for tables that only ever hold completed matches."""
    df = pd.DataFrame({"season": ["2024-2025", "2025-2026"]})
    assert latest_season_with_results(df, result_col="nope") == "2025-2026"


def test_season_ordering_is_lexicographic_safe():
    """YYYY-YYYY sorts correctly as a string across a decade boundary."""
    df = _frame([("2009-2010", 1.0), ("2010-2011", 1.0), ("2025-2026", 1.0)])
    assert latest_season_with_results(df) == "2025-2026"


# --------------------------------------------------------------------------
# Who was promoted is not typed any more (features.creative_factors reads it
# from the frame; tests/test_creative_factors.py). The table that stood in
# config.leagues had two tests here: one failed on the first suite run after a
# rollover until somebody typed the new line, which no scheduled job runs.
#
# Weather coverage for the clubs of the season being played.
#
# AUGUST_RUNBOOK.md lists TEAM_TO_CITY under "promoted teams — BEFORE first
# pipeline run", with the note "the EPL lesson: missing city = 0 weather rows".
# Found 2026-08-02 that the trap has a second, worse form: Hull was MAPPED to
# London (~290 km away, different coast) as a deliberate degrade because the
# coord table had no Hull entry. A missing city yields a visible NaN; a wrong
# city yields plausible weather for the wrong place and is invisible.
#
# Since 2026-12-06 a club with no city line is asked for at its ground
# (features.venue, the table health_check.check_stadiums_on_file asks for), so
# this test is the second guard, not the only one: it failed on the first
# suite run after a rollover, which no scheduled job runs.
# --------------------------------------------------------------------------

def test_every_club_of_the_season_has_real_weather_coordinates():
    """Every club of the record's latest season, the promoted ones included."""
    from scraper.weather import _extract_city_from_team, _get_coords

    record = Path(__file__).resolve().parent.parent / "data" / "parsed" / "matches.parquet"
    if not record.exists():
        pytest.skip("no match record on this machine")
    matches = pd.read_parquet(record, columns=["season", "home_team", "away_team"])
    latest = matches[matches["season"] == matches["season"].max()]
    clubs = set(latest["home_team"]) | set(latest["away_team"])
    assert len(clubs) >= 18, clubs
    for club in sorted(clubs):
        place = _extract_city_from_team(club)
        assert place, f"{club} plays this season and has neither a city line (scraper.weather) nor a ground (features.venue)"
        coords = _get_coords(place)
        assert coords, f"{club} -> {place} has no coordinates"
        # in Italy, not a default: a wrong place is invisible
        assert 35.0 < coords[0] < 47.5 and 6.0 < coords[1] < 19.0, f"{club} -> {place} at {coords}"


def test_english_clubs_are_not_silently_mapped_to_a_distant_city():
    """Pins the specific bug: an English club whose own city exists in the coord
    table must not be pointed at London instead."""
    from scraper.weather import TEAM_TO_CITY, VENUE_COORDS

    for club, own_city in (("Hull", "Hull"), ("Coventry City", "Coventry"),
                           ("Cardiff", "Cardiff")):
        mapped = TEAM_TO_CITY.get(club)
        assert mapped == own_city, f"{club} maps to {mapped!r}, not {own_city!r}"
        assert VENUE_COORDS[mapped] != VENUE_COORDS["London"]


def test_english_cities_use_the_london_timezone():
    """A club with Rome's timezone would shift every kickoff-hour weather lookup."""
    from scraper.weather import TEAM_TO_CITY, _CITY_TIMEZONE

    for club in ("Hull", "Coventry City", "Ipswich"):
        city = TEAM_TO_CITY[club]
        assert _CITY_TIMEZONE.get(city) == "Europe/London", city
