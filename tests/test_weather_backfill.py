"""Weather backfill: one request per window, checkpointed, no empty rows.

The lost data/ folder was rebuilt from scratch (2026-12-04). The scraper made
one request per (city, date) -- ~8,000 for the Serie A history -- wrote only at
the very end, appended a ``{match_id}``-only row for every match it could not
serve (so the cache treated an all-NaN row as done forever) and had no
coordinates for 13 clubs that played Serie A in 2005-2016.

Nothing here touches the network or the real data/ folder.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from scraper import weather as wx


class _Resp:
    def __init__(self, payload=None, status=200, headers=None):
        self._payload = payload if payload is not None else {}
        self.status_code = status
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise wx.requests.HTTPError(f"HTTP {self.status_code}")


def _series(start: str, end: str, *, null_days: frozenset[str] = frozenset(), offset: int = 0):
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    days = [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]
    daily: dict = {"time": days}
    for var in wx.DAILY_VARS:
        # ints for the two integer-valued variables, like the real API
        int_valued = var in ("wind_direction_10m_dominant", "relative_humidity_2m_mean")
        daily[var] = [
            None if day in null_days else (int(day[-2:]) if int_valued else int(day[-2:]) + 0.5 + offset) for day in days
        ]
    return {"daily": daily}


@pytest.fixture
def api(tmp_path, monkeypatch):
    """A fake Open-Meteo: records every request, serves a synthetic series."""
    monkeypatch.setattr(wx, "WEATHER_CACHE_PATH", tmp_path / "weather.parquet")
    monkeypatch.setattr(wx, "WEATHER_FORECAST_PATH", tmp_path / "weather_forecast.parquet")
    sleeps: list[float] = []
    monkeypatch.setattr(wx.time, "sleep", lambda s: sleeps.append(s))
    state = {"calls": [], "urls": [], "script": [], "null_days": frozenset(), "offset": 0}

    def fake_get(self, url, params=None, timeout=None):
        state["calls"].append(dict(params))
        state["urls"].append(url)
        if state["script"]:
            nxt = state["script"].pop(0)
            if nxt is not None:
                return nxt
        return _Resp(
            _series(params["start_date"], params["end_date"], null_days=state["null_days"],
                    offset=state["offset"] if url == wx.FORECAST_URL else 0),
            headers={"X-RateLimit-Cost": "1.2", "X-RateLimit-Remaining": "500", "X-RateLimit-Reset": "0"},
        )

    monkeypatch.setattr(wx.requests.Session, "get", fake_get)
    state["sleeps"] = sleeps
    state["cache"] = tmp_path / "weather.parquet"
    state["forecast"] = tmp_path / "weather_forecast.parquet"
    return state


def _matches(rows):
    return pd.DataFrame(
        [
            {"match_id": mid, "match_date": pd.Timestamp(d), "venue": venue, "home_team": team}
            for mid, d, venue, team in rows
        ]
    )


def test_every_historical_serie_a_club_resolves_to_coordinates():
    """The 13 clubs whose matches had no weather. Messina and Treviso carry no
    venue at all, so they must resolve through home_team."""
    clubs = [
        "Ascoli",
        "Bari",
        "Carpi",
        "Catania",
        "Cesena",
        "Livorno",
        "Messina",
        "Novara",
        "Palermo",
        "Pescara",
        "Reggina",
        "Siena",
        "Treviso",
        "Chievo",
        "Empoli",
        "Parma",
        "Sassuolo",
        "Frosinone",
        "Spezia",
        "Salernitana",
        "Monza",
        "Cremonese",
        "Pisa",
        "Como",
        "Venezia",
        "Brescia",
        "SPAL",
        "Benevento",
        "Crotone",
        "Lecce",
        "Verona",
    ]
    for club in clubs:
        city = wx._extract_city_from_team(club)
        assert city, f"{club} has no city"
        assert wx._get_coords(city), f"{club} -> {city} has no coordinates"
    # real, distinct places: Palermo is not Napoli
    assert wx.VENUE_COORDS["Palermo"][0] < 39 < wx.VENUE_COORDS["Napoli"][0]


def test_plan_chunks_bridges_short_gaps_and_splits_long_ones():
    d = date(2024, 9, 1)
    near = [d, d + timedelta(days=14), d + timedelta(days=28)]  # 14-day gaps: one window
    assert wx._plan_chunks(near) == [(near[0], near[-1])]
    far = [d, d + timedelta(days=15)]  # 15-day gap: cheaper apart
    assert wx._plan_chunks(far) == [(far[0], far[0]), (far[1], far[1])]
    year = [d, d + timedelta(days=10), d + timedelta(days=370)]
    assert len(wx._plan_chunks(year)) == 2


def test_one_request_covers_a_cities_whole_window_and_schema_is_stable(api):
    m = _matches(
        [
            ("2024-09-15_Inter_Roma", "2024-09-15", "Stadio Giuseppe Meazza, Milano", "Inter"),
            ("2024-09-22_Milan_Lecce", "2024-09-22", "Stadio Giuseppe Meazza, Milano", "Milan"),
            ("2024-10-06_Inter_Genoa", "2024-10-06", "Stadio Giuseppe Meazza, Milano", "Inter"),
        ]
    )
    out = wx.fetch_weather_for_matches(m)

    assert len(api["calls"]) == 1, "three Milano dates 7 and 14 days apart are ONE window"
    assert api["calls"][0]["start_date"] == "2024-09-15" and api["calls"][0]["end_date"] == "2024-10-06"
    assert list(out.columns) == ["match_id", *wx.WEATHER_COLUMNS]
    assert set(out["match_id"]) == set(m["match_id"])
    assert all(str(out[c].dtype) == "float64" for c in wx.WEATHER_COLUMNS)
    row = out[out.match_id == "2024-09-22_Milan_Lecce"].iloc[0]
    assert row["weather_temperature_2m_max"] == 22.5  # the 22nd's value, not the 15th's
    assert row["weather_relative_humidity_2m_mean"] == 22.0
    assert pd.read_parquet(api["cache"]).equals(out)


def test_a_match_inside_the_archive_lag_is_left_out_and_costs_no_request(api):
    today = datetime.now(timezone.utc).date()
    m = _matches(
        [
            ("recent", (today - timedelta(days=1)).isoformat(), "Stadio Olimpico, Roma", "Roma"),
            ("future", (today + timedelta(days=9)).isoformat(), "Stadio Olimpico, Roma", "Lazio"),
        ]
    )
    out = wx.fetch_weather_for_matches(m)

    assert api["calls"] == []
    assert out.empty and not api["cache"].exists()
    assert wx.LAST_RUN_STATS["deferred_archive_lag"] == 2


def test_empty_rows_are_never_written_and_the_next_run_retries_them(api):
    m = _matches(
        [
            ("ok", "2023-03-04", "Stadio Olimpico, Roma", "Roma"),
            ("nodata", "2023-03-05", "Stadio Olimpico, Roma", "Lazio"),
            ("nocoords", "2023-03-05", "Stadio Mystery, Atlantide", "Nobody"),
            ("failed", "2018-03-05", "Stadio Artemio Franchi, Firenze", "Fiorentina"),
        ]
    )
    api["null_days"] = frozenset({"2023-03-05"})
    # the Firenze window: three failures (5xx) -> given up on
    api["script"] = [None] + [_Resp(status=503)] * 3  # Roma window ok, then 503 x3 for 2018

    out = wx.fetch_weather_for_matches(m)

    assert set(out["match_id"]) == {"ok"}
    st = wx.LAST_RUN_STATS
    assert (st["written"], st["no_data"], st["unresolved_city"], st["fetch_failed"]) == (1, 1, 1, 1)
    assert not out[wx.WEATHER_COLUMNS].isna().all(axis=1).any()

    # a later run, API healthy again: only the two retryable matches are requested
    api["calls"].clear()
    api["null_days"] = frozenset()
    out2 = wx.fetch_weather_for_matches(m)
    assert set(out2["match_id"]) == {"ok", "nodata", "failed"}
    assert len(api["calls"]) == 2


def test_an_all_nan_row_from_the_old_code_is_not_treated_as_cached(api):
    pd.DataFrame({"match_id": ["poisoned"], **{c: [float("nan")] for c in wx.WEATHER_COLUMNS}}).to_parquet(
        api["cache"], index=False
    )
    m = _matches([("poisoned", "2022-10-02", "Stadio Olimpico, Roma", "Roma")])
    out = wx.fetch_weather_for_matches(m)
    assert len(api["calls"]) == 1
    assert out.loc[out.match_id == "poisoned", "weather_temperature_2m_max"].iloc[0] == 2.5


def test_progress_is_checkpointed_and_survives_a_rate_limit_stop(api, monkeypatch):
    monkeypatch.setattr(wx, "CHECKPOINT_EVERY_ROWS", 1)
    m = _matches(
        [
            ("c-new", "2024-02-10", "Stadio Olimpico, Roma", "Roma"),
            ("c-mid", "2020-02-10", "Stadio Olimpico, Roma", "Roma"),
            ("c-old", "2016-02-10", "Stadio Olimpico, Roma", "Roma"),
        ]
    )
    hourly = _Resp({"error": True, "reason": "Hourly API request limit exceeded."}, status=429)
    api["script"] = [None, hourly]  # newest window fine, the next one is refused

    with pytest.raises(wx.WeatherRateLimited):
        wx.fetch_weather_for_matches(m)

    saved = pd.read_parquet(api["cache"])
    assert set(saved["match_id"]) == {"c-new"}, "the finished window must be on disk"
    assert len(api["calls"]) == 2, "an hourly refusal is a stop, not a retry"

    # resume: only the two missing matches are fetched
    api["calls"].clear()
    out = wx.fetch_weather_for_matches(m)
    assert set(out["match_id"]) == {"c-new", "c-mid", "c-old"}
    assert len(api["calls"]) == 2


def test_a_minute_window_refusal_waits_and_retries(api):
    minutely = _Resp({"error": True, "reason": "Minutely API request limit exceeded."}, status=429)
    api["script"] = [minutely]
    m = _matches([("only", "2021-04-03", "Stadio Olimpico, Roma", "Roma")])
    out = wx.fetch_weather_for_matches(m)
    assert set(out["match_id"]) == {"only"}
    assert len(api["calls"]) == 2
    assert any(s >= 60 for s in api["sleeps"])


def test_a_concurrency_refusal_waits_and_retries_instead_of_stopping(api):
    busy = _Resp({"error": True, "reason": "Too many concurrent requests"}, status=429)
    api["script"] = [busy, busy]
    m = _matches([("only", "2021-04-03", "Stadio Olimpico, Roma", "Roma")])
    out = wx.fetch_weather_for_matches(m)
    assert set(out["match_id"]) == {"only"}
    assert len(api["calls"]) == 3
    assert api["sleeps"].count(30) == 2


def test_a_run_of_failed_windows_stops_the_run_and_keeps_the_checkpoint(api, monkeypatch):
    monkeypatch.setattr(wx, "CHECKPOINT_EVERY_ROWS", 1)
    rows = [("ok", "2024-02-10", "Stadio Olimpico, Roma", "Roma")]
    rows += [(f"bad{i}", f"20{10 + i}-02-10", "Stadio Olimpico, Roma", "Roma") for i in range(6)]
    # newest window answers, then every request fails (4 windows x 3 attempts)
    api["script"] = [None] + [_Resp(status=500)] * 12
    with pytest.raises(wx.WeatherRateLimited):
        wx.fetch_weather_for_matches(_matches(rows))
    assert set(pd.read_parquet(api["cache"])["match_id"]) == {"ok"}
    assert len(api["calls"]) == 13, "it stopped after the 4th failed window, not after all six"


# ── forecast rows for unplayed fixtures ───────────────────────────────────

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


def _fixtures(rows):
    """Fixture rows as build_upcoming_feature_rows builds them: no venue, no id."""
    return pd.DataFrame(
        [{"home_team": h, "away_team": a, "match_date": pd.Timestamp(d), "season": "2026-2027"}
         for h, a, d in rows]
    )


def test_a_fixture_gets_forecast_weather_under_its_canonical_id(api):
    fx = _fixtures([
        ("Inter", "Roma", "2026-12-06"),       # Milano
        ("Milan", "Lecce", "2026-12-07"),      # same city: one request covers both
        ("Napoli", "Genoa", "2026-12-06"),     # Napoli
    ])
    out = wx.fetch_forecast_weather_for_fixtures(fx, now=NOW)

    assert set(out["match_id"]) == {"2026-12-06_Inter_Roma", "2026-12-07_Milan_Lecce",
                                    "2026-12-06_Napoli_Genoa"}
    assert api["urls"] == [wx.FORECAST_URL] * 2, "forecast API, one request per city"
    assert out[wx.WEATHER_COLUMNS].notna().all().all()
    saved = pd.read_parquet(api["forecast"])
    assert saved["is_forecast"].all() and set(saved.columns) >= set(wx.FORECAST_META_COLUMNS)
    assert all(str(saved[c].dtype) == "float64" for c in wx.WEATHER_COLUMNS)
    assert not api["cache"].exists(), "a forecast must never be written into the archive file"


def _promoted(monkeypatch):
    """A club the stadium table holds and this module has no city line for."""
    from features import venue

    assert "Juve Stabia" not in wx.TEAM_TO_CITY and "Castellammare di Stabia" not in wx.VENUE_COORDS
    monkeypatch.setitem(
        venue.ALL_STADIUMS,
        "Juve Stabia",
        venue._ground("Stadio Romeo Menti", "Castellammare di Stabia", 7642, 6, 40.7005, 14.483),
    )
    return (40.7005, 14.483)


def test_a_club_with_no_city_line_is_asked_for_at_its_ground(api, monkeypatch):
    """A promoted club needed a line in two tables kept by hand, and only one was checked.

    The stadium table (features.venue) is asked for by a health check the day a
    club has a fixture; the city table here was guarded by a test alone, which
    no scheduled job runs. A club with no city line is asked for at its ground:
    played matches and fixtures, the same place.
    """
    ground = _promoted(monkeypatch)
    played = _matches(
        [
            ("m1", "2026-09-01", None, "Juve Stabia"),  # no venue on the row
            (
                "m2",
                "2026-09-08",
                "Stadio Romeo Menti, Castellammare di Stabia",
                "Juve Stabia",
            ),  # a city with no coordinates here
        ]
    )
    out = wx.fetch_weather_for_matches(played)
    assert set(out["match_id"]) == {"m1", "m2"}
    assert wx.LAST_RUN_STATS["unresolved_city"] == 0
    assert {(c["latitude"], c["longitude"]) for c in api["calls"]} == {ground}

    api["calls"].clear()
    served = wx.fetch_forecast_weather_for_fixtures(_fixtures([("Juve Stabia", "Inter", "2026-12-08")]), now=NOW)
    assert list(served["match_id"]) == ["2026-12-08_Juve Stabia_Inter"]
    assert {(c["latitude"], c["longitude"]) for c in api["calls"]} == {ground}


def test_a_city_on_file_is_kept_where_the_ground_is_elsewhere(api):
    """The ground is the stand-in for a missing line, never a second opinion on an old one:
    weather already on file for a club's town is not asked for again somewhere else."""
    played = _matches([("m1", "2026-09-01", None, "Sassuolo")])
    wx.fetch_weather_for_matches(played)
    assert (api["calls"][0]["latitude"], api["calls"][0]["longitude"]) == wx.VENUE_COORDS["Sassuolo"]


def test_a_club_with_no_place_on_file_is_named_in_both_paths(api, caplog):
    """The fixture path dropped such a club in silence; the played path named a city of "<none>"."""
    import logging

    with caplog.at_level(logging.WARNING):
        out = wx.fetch_weather_for_matches(_matches([("m1", "2026-09-01", None, "Nowhere FC")]))
    assert out.empty and wx.LAST_RUN_STATS["unresolved_city"] == 1
    assert "Nowhere FC" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        served = wx.fetch_forecast_weather_for_fixtures(_fixtures([("Nowhere FC", "Inter", "2026-12-08")]), now=NOW)
    assert served.empty and wx.LAST_FORECAST_STATS["unresolved_city"] == 1
    assert "Nowhere FC" in caplog.text
    assert api["calls"] == [], "nowhere to ask for: no request"


def test_fixtures_outside_the_horizon_or_already_played_get_no_row(api):
    pd.DataFrame({"match_id": ["2026-12-05_Roma_Lazio"],
                  **{c: [1.0] for c in wx.WEATHER_COLUMNS}}).to_parquet(api["cache"], index=False)
    fx = _fixtures([
        ("Inter", "Roma", "2026-12-20"),       # 16 days out: past the 10-day horizon
        ("Roma", "Lazio", "2026-12-05"),       # already has an ARCHIVE row
        ("Juventus", "Torino", "2026-12-01"),  # in the past, not a fixture
        ("Napoli", "Genoa", "2026-12-06"),     # the only one in scope
    ])
    out = wx.fetch_forecast_weather_for_fixtures(fx, now=NOW)

    assert list(out["match_id"]) == ["2026-12-06_Napoli_Genoa"]
    st = wx.LAST_FORECAST_STATS
    assert (st["beyond_horizon"], st["already_archived"], st["past"]) == (1, 1, 1)
    assert len(api["calls"]) == 1


def test_a_later_refresh_replaces_the_forecast_and_drops_long_past_rows(api):
    wx.fetch_forecast_weather_for_fixtures(_fixtures([("Inter", "Roma", "2026-12-06")]), now=NOW)
    first = pd.read_parquet(api["forecast"]).iloc[0]

    api["offset"] = 10    # the forecast moved
    later = NOW + timedelta(days=1)
    wx.fetch_forecast_weather_for_fixtures(_fixtures([("Inter", "Roma", "2026-12-06")]), now=later)
    saved = pd.read_parquet(api["forecast"])
    assert len(saved) == 1, "one row per fixture, replaced not appended"
    assert saved.iloc[0]["weather_temperature_2m_max"] == first["weather_temperature_2m_max"] + 10

    # a row whose match is more than FORECAST_KEEP_DAYS past goes at the next refresh
    wx.fetch_forecast_weather_for_fixtures(
        _fixtures([("Napoli", "Genoa", "2026-12-30")]), now=NOW + timedelta(days=21))
    assert "2026-12-06_Inter_Roma" not in set(pd.read_parquet(api["forecast"])["match_id"])


def test_an_api_refusal_never_raises_into_the_daily_pipeline(api):
    api["script"] = [_Resp({"error": True, "reason": "Hourly API request limit exceeded."}, status=429)]
    out = wx.fetch_forecast_weather_for_fixtures(_fixtures([("Inter", "Roma", "2026-12-06")]), now=NOW)
    assert out.empty and not api["forecast"].exists()


def test_the_feature_frame_gets_forecast_weather_for_a_fixture_and_archive_for_a_played_match(
    api, tmp_path, monkeypatch
):
    """The point of it all: upcoming_features_*.parquet had every weather_* column
    NaN. This runs the real features.build._add_weather."""
    import config.settings as settings
    from features.build import _add_weather

    ext = tmp_path / "external"
    ext.mkdir()
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setattr(wx, "WEATHER_CACHE_PATH", ext / "weather.parquet")
    monkeypatch.setattr(wx, "WEATHER_FORECAST_PATH", ext / "weather_forecast.parquet")

    # the played match: forecast first (it was a fixture), then it is played and the archive lands
    wx.fetch_forecast_weather_for_fixtures(_fixtures([("Inter", "Roma", "2026-11-29")]),
                                           now=datetime(2026, 11, 27, 12, tzinfo=timezone.utc))
    played = "2026-11-29_Inter_Roma"
    pd.DataFrame({"match_id": [played], **{c: [99.0] for c in wx.WEATHER_COLUMNS}}
                 ).to_parquet(ext / "weather.parquet", index=False)
    # and a fixture that has only a forecast
    wx.fetch_forecast_weather_for_fixtures(_fixtures([("Napoli", "Genoa", "2026-12-06")]), now=NOW)
    fixture = "2026-12-06_Napoli_Genoa"

    frame = pd.DataFrame({"match_id": [played, fixture, "2020-01-01_Nowhere_Else"]})
    out = _add_weather(frame).set_index("match_id")

    assert out.loc[fixture, ["weather_precipitation_sum", "weather_rain_sum",
                             "weather_temperature_2m_min"]].notna().all()
    assert out.loc[played, "weather_temperature_2m_min"] == 99.0, "the archive value wins over the forecast"
    assert out.loc["2020-01-01_Nowhere_Else", wx.WEATHER_COLUMNS].isna().all(), "no guess for the unknown"
    assert len(out) == 3, "a match with both rows must not be duplicated"
    assert not set(wx.FORECAST_META_COLUMNS) & set(out.columns), "the marker must not become a feature"


def test_a_played_match_with_a_forecast_row_is_still_fetched_from_the_archive(api):
    wx.fetch_forecast_weather_for_fixtures(_fixtures([("Roma", "Lazio", "2026-11-20")]),
                                           now=datetime(2026, 11, 18, 12, tzinfo=timezone.utc))
    api["calls"].clear()
    api["urls"].clear()

    out = wx.fetch_weather_for_matches(_matches([
        ("2026-11-20_Roma_Lazio", "2026-11-20", "Stadio Olimpico, Roma", "Roma")]))

    assert api["urls"] == [wx.ARCHIVE_URL], "the forecast row must not count as cached"
    assert set(out["match_id"]) == {"2026-11-20_Roma_Lazio"}
    merged = wx.merge_forecast_rows(out, api["forecast"])
    assert len(merged) == 1 and merged.iloc[0]["weather_temperature_2m_max"] == 20.5   # archive: day 20 + 0.5
