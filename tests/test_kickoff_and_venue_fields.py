"""A prediction's kickoff and ground come from the fixture, not from a default.

Found 2026-12-05 on the first served slate of the rebuild: all 18 upcoming
predictions said ``time: "TBD"`` and ``venue: "<Club> Stadium"`` beside a
fixture calendar that knew every kickoff. ``time`` was a field with three
readers and three meanings (New York wall time where the odds sync wrote it,
the stadium's hour where the forecast read it, UTC where the dashboard rebuilt
a kickoff from it); the kickoff instant is the one truth now.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

import scripts.prediction.weather_integration as wi
from features.venue import SERIE_A_STADIUMS, ground_label
from scripts.utils.match_timing import _load_sofascore_fixtures, fixture_display_fields, kickoff_hhmm

KICKOFF = "2026-12-05T19:45:00Z"          # 20:45 in Naples, 14:45 in New York


def _local(iso: str) -> str:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone().strftime("%H:%M")


# --- the kickoff ------------------------------------------------------------

def test_the_time_is_read_off_the_kickoff_instant():
    assert kickoff_hhmm(KICKOFF, ZoneInfo("Europe/Rome")) == "20:45"
    assert kickoff_hhmm(KICKOFF, ZoneInfo("America/New_York")) == "14:45"
    assert kickoff_hhmm(KICKOFF) == _local(KICKOFF)          # default: this machine's clock
    assert kickoff_hhmm("") is None and kickoff_hhmm(None) is None and kickoff_hhmm("soon") is None


def test_a_calendar_fixture_carries_its_kickoff_time(tmp_path):
    """The calendar leads every other source and wrote no ``time`` at all."""
    now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    ko = now + timedelta(days=1, hours=7, minutes=45)       # 2026-12-05T19:45Z
    path = tmp_path / "fixtures.json"
    path.write_text(json.dumps([{"homeTeam": {"name": "Napoli"}, "awayTeam": {"name": "Lecce"},
                                 "startTimestamp": int(ko.timestamp())}]))
    (row,) = _load_sofascore_fixtures(now, files=[(path, "serie_a")])
    assert row["commence_time"] == KICKOFF
    assert row["time"] == _local(KICKOFF)


def test_a_prediction_takes_time_venue_and_instant_from_the_fixture():
    fields = fixture_display_fields({"home_team": "Napoli", "away_team": "Lecce", "date": "2026-12-05",
                                     "commence_time": KICKOFF})
    assert fields == {"date": "2026-12-05", "time": _local(KICKOFF), "commence_time": KICKOFF,
                      "venue": "Diego Armando Maradona, Naples"}


def test_the_instant_outranks_a_stored_time():
    """The odds-synced file stores New York wall time; on any other clock the
    stored string and the instant disagree, and the instant is the fact."""
    fields = fixture_display_fields({"home_team": "Napoli", "date": "2026-12-05", "time": "03:00",
                                     "commence_time": KICKOFF})
    assert fields["time"] == _local(KICKOFF)


def test_a_fixture_with_no_kickoff_says_so_and_keeps_what_it_has():
    assert fixture_display_fields({"home_team": "Napoli", "date": "2026-12-05"})["time"] == "TBD"
    assert fixture_display_fields({"home_team": "Napoli", "time": "20:45"})["time"] == "20:45"
    assert fixture_display_fields({"home_team": "Napoli"})["date"] == "TBD"
    assert fixture_display_fields({})["commence_time"] == ""


# --- the ground ---------------------------------------------------------------

def test_the_venue_is_the_ground_on_file_never_a_template():
    assert ground_label("Milan") == "San Siro, Milan"
    assert ground_label("Roma") == "Stadio Olimpico, Rome"
    assert ground_label("Nowhere FC") is None
    # the template the odds sync wrote into manual_matches.json is replaced...
    assert fixture_display_fields({"home_team": "Milan", "venue": "Milan Stadium"})["venue"] == "San Siro, Milan"
    # ...and for a club with no ground on file it is dropped, not shown
    assert fixture_display_fields({"home_team": "Nowhere FC", "venue": "Nowhere FC Stadium"})["venue"] == ""
    # a real venue someone typed for a club the table lacks survives
    assert fixture_display_fields({"home_team": "Nowhere FC", "venue": "Campo Comunale"})["venue"] == "Campo Comunale"


def test_no_ground_label_repeats_its_city():
    for club, ground in SERIE_A_STADIUMS.items():
        label = ground_label(club)
        assert label and label.count(ground["city"]) == 1, (club, label)


# --- the forecast hour ----------------------------------------------------------

def test_the_forecast_is_asked_for_the_stadiums_own_hour():
    """An 18:00 kickoff in Frosinone was asked as 12:00 (New York) from the
    odds-synced file and as 15:00 (no time at all) from the calendar."""
    assert wi.kickoff_at_the_ground({"home_team": "Frosinone", "date": "2026-12-05", "time": "12:00",
                                     "commence_time": "2026-12-05T17:00:00Z"}) == ("2026-12-05", "18:00")
    # summer time: 18:45Z is 20:45 in Rome
    assert wi.kickoff_at_the_ground({"home_team": "Roma", "commence_time": "2026-08-28T18:45:00Z"}) \
        == ("2026-08-28", "20:45")
    # no instant: what the fixture says, then the afternoon default
    assert wi.kickoff_at_the_ground({"home_team": "Roma", "date": "2026-12-05", "time": "20:45"}) \
        == ("2026-12-05", "20:45")
    assert wi.kickoff_at_the_ground({"home_team": "Roma", "date": "2026-12-05"}) == ("2026-12-05", "15:00")


def test_the_forecast_reads_the_hour_it_was_given(monkeypatch):
    """End to end through fetch_all_match_weather: the hour that reaches the
    forecast call is the stadium's."""
    asked: list[tuple[str, str, str]] = []

    def fake_forecast(team, date, time="15:00"):
        asked.append((team, date, time))
        return None

    monkeypatch.setattr(wi, "get_weather_forecast", fake_forecast)
    now = datetime.now(UTC)
    ko = (now + timedelta(days=2)).replace(hour=19, minute=45, second=0, microsecond=0)
    monkeypatch.setattr("scripts.utils.match_timing._load_sofascore_fixtures",
                        lambda _now, *a, **k: [{"home_team": "Napoli", "away_team": "Lecce",
                                                "commence_time": ko.isoformat().replace("+00:00", "Z"),
                                                "date": ko.date().isoformat()}])
    monkeypatch.setattr(wi, "atomic_write_json", lambda *a, **k: None)
    wi.fetch_all_match_weather()
    rome = ko.astimezone(ZoneInfo("Europe/Rome"))
    assert asked == [("Napoli", rome.date().isoformat(), rome.strftime("%H:%M"))]


def test_serie_a_forecasts_use_the_venue_table():
    """One table: the forecast module held a second copy of every Serie A ground."""
    for club, ground in SERIE_A_STADIUMS.items():
        coords = wi.stadium_coords(club)
        assert coords == {"lat": ground["lat"], "lon": ground["lon"], "city": ground["city"], "tz": "Europe/Rome"}
    assert not set(wi.STADIUM_COORDS) & set(SERIE_A_STADIUMS)
    assert wi.stadium_coords("Nowhere FC") is None


# --- the dashboard ---------------------------------------------------------------

def test_a_match_with_no_odds_row_keeps_its_kickoff_on_the_dashboard(monkeypatch, tmp_path):
    """No odds row = the dashboard fell back to "<date>T<time>:00Z": the
    prediction's reading time called UTC (five hours late in New York), or
    "…TTBD:00Z". The prediction's own kickoff instant is the fallback."""
    import web.app as appmod

    ko = (datetime.now(UTC) + timedelta(days=2)).replace(hour=19, minute=45, second=0, microsecond=0)
    instant = ko.isoformat().replace("+00:00", "Z")
    pred = {"match": "Napoli vs Lecce", "home_team": "Napoli", "away_team": "Lecce", "league": "serie_a",
            "predicted_outcome": "HOME", "probabilities": {"home": 0.7, "draw": 0.2, "away": 0.1},
            "confidence": 0.7, **fixture_display_fields({"home_team": "Napoli", "date": ko.date().isoformat(),
                                                         "commence_time": instant})}
    real = appmod._load_json

    def fake(path, default=None):
        name = getattr(path, "name", str(path))
        if name == "predictions.json":
            return {"predictions": [pred]}
        if name in ("odds_full.json", "odds_full_premier_league.json", "odds_movement.json"):
            return {"matches": {}}
        return real(path, default=default)

    monkeypatch.setattr(appmod, "_load_json", fake)
    monkeypatch.setattr(appmod, "LIVE_DIR", tmp_path)  # not today's real live file
    monkeypatch.setattr("scripts.betting.fair_odds_tracker.record_predictions", lambda upcoming: None)
    r = appmod.app.test_client().get("/api/dashboard")
    assert r.status_code == 200
    (row,) = [m for m in r.get_json()["matches"] if m["match"] == "Napoli vs Lecce"]
    assert row["commence_time"] == instant
    assert row["venue"] == "Diego Armando Maradona, Naples"


def test_todays_live_file_does_not_finish_the_same_pairing_dated_days_from_now(monkeypatch, tmp_path):
    """The live overlay joined on the match NAME alone. On the evening Napoli v
    Lecce was played, the test above (the same pairing, two days out) lost its
    row: today's file said "completed" and the dashboard dropped a fixture that
    had not kicked off. A live file written today is about today's fixture."""
    import web.app as appmod

    now = datetime.now(UTC)

    def prediction(match: str, kickoff: datetime) -> dict:
        home, away = match.split(" vs ")
        return {"match": match, "home_team": home, "away_team": away, "league": "serie_a",
                "predicted_outcome": "HOME", "probabilities": {"home": 0.7, "draw": 0.2, "away": 0.1},
                "confidence": 0.7, "date": kickoff.date().isoformat(),
                "commence_time": kickoff.isoformat().replace("+00:00", "Z")}

    preds = [prediction("Napoli vs Lecce", now + timedelta(days=2)), prediction("Inter vs Torino", now - timedelta(hours=2))]
    (tmp_path / f"{now.strftime('%Y-%m-%d')}.json").write_text(
        json.dumps({"matches": {"Napoli vs Lecce": {"status": "completed"}, "Inter vs Torino": {"status": "completed"}}})
    )
    real = appmod._load_json

    def fake(path, default=None):
        name = getattr(path, "name", str(path))
        if name == "predictions.json":
            return {"predictions": preds}
        if name in ("odds_full.json", "odds_full_premier_league.json", "odds_movement.json", "results.json"):
            return {"matches": {}}
        return real(path, default=default)

    monkeypatch.setattr(appmod, "_load_json", fake)
    monkeypatch.setattr(appmod, "LIVE_DIR", tmp_path)
    monkeypatch.setattr("scripts.betting.fair_odds_tracker.record_predictions", lambda upcoming: None)
    r = appmod.app.test_client().get("/api/dashboard")
    assert r.status_code == 200
    listed = {m["match"]: m["status"] for m in r.get_json()["matches"]}
    assert "Napoli vs Lecce" in listed and listed["Napoli vs Lecce"] != "completed"
    assert "Inter vs Torino" not in listed  # the one that WAS played today is finished


@pytest.mark.parametrize(
    ("match", "around_now"),
    [
        ({"commence_time": (datetime.now(UTC) + timedelta(hours=3)).isoformat()}, True),
        ({"commence_time": (datetime.now(UTC) - timedelta(hours=30)).isoformat().replace("+00:00", "Z")}, True),
        ({"commence_time": (datetime.now(UTC) + timedelta(days=2)).isoformat()}, False),
        ({"commence_time": "", "date": (datetime.now(UTC) + timedelta(days=7)).date().isoformat()}, False),
        ({"commence_time": "TBD", "date": datetime.now(UTC).date().isoformat()}, True),
        ({}, True),  # nobody can date it: the overlay behaves as it always did
    ],
)
def test_a_fixture_is_todays_by_its_kickoff_else_by_its_date(match, around_now):
    import web.app as appmod

    assert appmod._kicks_off_around_now(match) is around_now
