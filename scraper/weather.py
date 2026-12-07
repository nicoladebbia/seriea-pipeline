"""Fetch historical weather data for match venues using Open-Meteo.

Open-Meteo provides free historical weather data (1940–present) with no API key.
Endpoint: https://archive-api.open-meteo.com/v1/archive

We map each stadium venue to its city's latitude/longitude, then fetch
temperature, precipitation, wind, and humidity for the match date.

Supports: Serie A (Italy), Premier League (England).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from config.settings import DATA_DIR, atomic_write_parquet
from features import venue as _venue

log = logging.getLogger(__name__)

WEATHER_CACHE_PATH = DATA_DIR / "external" / "weather.parquet"
# Forecast rows for UNPLAYED fixtures live in their own file, never in
# weather.parquet: that file is the archive (what refresh_weekly_data, the web
# app and the training frame treat as "this match has real weather"), and a
# forecast mixed into it would be read as a played match's weather forever.
WEATHER_FORECAST_PATH = DATA_DIR / "external" / "weather_forecast.parquet"

# City coordinates (lat, lon) for match venues.
# Keyed by city name as it appears after the comma in venue strings
# (e.g. "Stadio Olimpico, Roma" → "Roma").
VENUE_COORDS: dict[str, tuple[float, float]] = {
    # ── Serie A (Italy) ──────────────────────────────────────────────
    "Roma": (41.8967, 12.4822),
    "Milano": (45.4781, 9.1240),
    "Bergamo": (45.7094, 9.6808),
    "Udine": (46.0620, 13.2396),
    "Torino": (45.0416, 7.6500),
    "Parma": (44.7935, 10.3282),
    "Napoli": (40.8279, 14.1931),
    "Monza": (45.5845, 9.2744),
    "Lecce": (40.3526, 18.1759),
    "Bologna": (44.4939, 11.3097),
    "Verona": (45.4353, 10.9686),
    "Genova": (44.4159, 8.9525),
    "Firenze": (43.7808, 11.2824),
    "Empoli": (43.7237, 10.9537),
    "Como": (45.8111, 9.0847),
    "Cagliari": (39.2111, 9.1092),
    "Venezia": (45.4387, 12.3254),
    # Historical Serie A venues (promoted/relegated teams)
    "Sassuolo": (44.5349, 10.7924),
    "Salerno": (40.6831, 14.7997),
    "Benevento": (41.1297, 14.7826),
    "Crotone": (39.0843, 17.1175),
    "Cremona": (45.1333, 10.0167),
    "Frosinone": (41.6403, 13.3490),
    "La Spezia": (44.1025, 9.8241),
    "Ferrara": (44.8381, 11.6198),
    "Brescia": (45.5416, 10.2118),
    "Pisa": (43.7228, 10.3966),
    # Serie A 2005-2016 clubs that were absent from this table. Added 2026-12-04
    # when the lost data/ folder was rebuilt: their matches carry a venue city
    # (or, for Messina/Treviso, no venue at all) that resolved to no coordinates,
    # so 1,000+ historical matches had no weather row. Stadium-town centre
    # coordinates are enough: the archive grid is ~10 km.
    "Ascoli Piceno": (42.8536, 13.5749),
    "Bari": (41.0840, 16.8403),
    "Carpi": (44.7827, 10.8808),
    "Catania": (37.5079, 15.0830),
    "Cesena": (44.1391, 12.2431),
    "Livorno": (43.5485, 10.3106),
    "Messina": (38.1938, 15.5540),
    "Novara": (45.4469, 8.6221),
    "Palermo": (38.1157, 13.3615),
    "Pescara": (42.4618, 14.2161),
    "Reggio Calabria": (38.1113, 15.6473),
    "Siena": (43.3188, 11.3308),
    "Treviso": (45.6669, 12.2430),
    # ── Premier League (England) ─────────────────────────────────────
    "London": (51.5074, -0.1278),
    "Manchester": (53.4631, -2.2913),
    "Liverpool": (53.4308, -2.9608),
    "Birmingham": (52.5090, -1.8846),
    "Leeds": (53.7774, -1.5721),
    "Newcastle": (54.9756, -1.6143),
    "Brighton": (50.8615, -0.0833),
    "Southampton": (50.9058, -1.3911),
    "Wolverhampton": (52.5903, -2.1306),
    "Leicester": (52.6204, -1.1254),
    "Nottingham": (52.9400, -1.1329),
    "Bournemouth": (50.7352, -1.8388),
    "Burnley": (53.7890, -2.2301),
    "Sheffield": (53.3703, -1.4726),
    "Luton": (51.8843, -0.4316),
    "Brentford": (51.4907, -0.2888),
    "Ipswich": (52.0547, 1.1448),
    "Sunderland": (54.9146, -1.3882),
    "Fulham": (51.4749, -0.2217),
    "West Ham": (51.5387, 0.0166),
    "Stoke": (52.9884, -2.1756),
    "Watford": (51.6500, -0.4014),
    "Huddersfield": (53.6544, -1.7684),
    "Norwich": (52.6222, 1.3090),
    "Swansea": (51.6427, -3.9353),
    "West Bromwich": (52.5090, -1.9640),
    "Middlesbrough": (54.5782, -1.2169),
    # Promoted for 2026-27 — added 2026-08-02. Hull previously degraded to
    # LONDON (~290 km away, different coast) and Coventry was absent entirely.
    "Hull": (53.7676, -0.3274),
    "Coventry": (52.4068, -1.5197),
    "Cardiff": (51.4816, -3.1791),
}

# Open-Meteo archive endpoint
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
# Same daily variables, same units (°C, mm, cm, km/h, %) as the archive; checked
# 2026-12-04 against the archive over the same recent days.
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_HORIZON_DAYS = 10    # a fixture further out gets NaN, never a guess
FORECAST_KEEP_DAYS = 14       # a forecast row outlives its match this long, waiting for the archive

# City → timezone mapping.  Default is Europe/Rome (Serie A).
# English cities get Europe/London.
_CITY_TIMEZONE: dict[str, str] = {}
_UK_CITIES = {
    "London", "Manchester", "Liverpool", "Birmingham", "Leeds",
    "Newcastle", "Brighton", "Southampton", "Wolverhampton", "Leicester",
    "Nottingham", "Bournemouth", "Burnley", "Sheffield", "Luton",
    "Brentford", "Ipswich", "Sunderland", "Fulham", "West Ham",
    "Stoke", "Watford", "Huddersfield", "Norwich", "Swansea",
    "West Bromwich", "Middlesbrough",
    "Hull", "Coventry", "Cardiff",
}
for _c in _UK_CITIES:
    _CITY_TIMEZONE[_c] = "Europe/London"

# Weather variables to fetch (daily aggregates)
DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "relative_humidity_2m_mean",  # Available in newer API versions
]


def _extract_city(venue: str) -> str | None:
    """Extract the city name from a venue string like 'Stadio Olimpico, Roma'."""
    if not venue or pd.isna(venue):
        return None
    parts = venue.split(",")
    if len(parts) >= 2:
        return parts[-1].strip()
    return None


# Fallback when venue column is NaN — map home_team → city
TEAM_TO_CITY: dict[str, str] = {
    # ── Serie A ──
    "Inter": "Milano", "Milan": "Milano", "AC Milan": "Milano",
    "Juventus": "Torino", "Torino": "Torino",
    "Lazio": "Roma", "Roma": "Roma",
    "Napoli": "Napoli", "Fiorentina": "Firenze",
    "Atalanta": "Bergamo", "Bologna": "Bologna",
    "Genoa": "Genova", "Sampdoria": "Genova",
    "Verona": "Verona", "Hellas Verona": "Verona",
    "Cagliari": "Cagliari", "Sassuolo": "Sassuolo",
    "Udinese": "Udine", "Lecce": "Lecce",
    "Parma": "Parma", "Empoli": "Empoli",
    "Como": "Como", "Monza": "Monza",
    "Cremonese": "Cremona", "Pisa": "Pisa",
    "Spezia": "La Spezia", "Salernitana": "Salerno",
    "Frosinone": "Frosinone", "Venezia": "Venezia",
    "Crotone": "Crotone", "Benevento": "Benevento",
    "Brescia": "Brescia", "SPAL": "Ferrara",
    "Chievo": "Verona", "Bari": "Bari",
    "Palermo": "Palermo", "Catania": "Catania",
    "Siena": "Siena", "Livorno": "Livorno",
    "Reggina": "Reggio Calabria", "Cesena": "Cesena",
    "Ascoli": "Ascoli Piceno", "Novara": "Novara",
    "Pescara": "Pescara", "Carpi": "Carpi",
    "Messina": "Messina", "Treviso": "Treviso",
    # ── Premier League ──
    "Arsenal": "London", "Chelsea": "London", "Tottenham": "London",
    "Tottenham Hotspur": "London", "Spurs": "London",
    "West Ham": "West Ham", "West Ham United": "West Ham",
    "Crystal Palace": "London", "Brentford": "Brentford",
    "Fulham": "Fulham", "Charlton": "London", "QPR": "London",
    "Watford": "Watford",
    "Liverpool": "Liverpool", "Everton": "Liverpool",
    "Man City": "Manchester", "Manchester City": "Manchester",
    "Man United": "Manchester", "Manchester United": "Manchester",
    "Aston Villa": "Birmingham", "Birmingham": "Birmingham",
    "West Bromwich Albion": "West Bromwich", "West Brom": "West Bromwich",
    "Brighton": "Brighton", "Brighton & Hove Albion": "Brighton",
    "Brighton and Hove Albion": "Brighton",
    "Newcastle": "Newcastle", "Newcastle United": "Newcastle",
    "Sunderland": "Sunderland", "Middlesbrough": "Middlesbrough",
    "Leeds": "Leeds", "Leeds United": "Leeds",
    "Sheffield United": "Sheffield", "Sheffield Wednesday": "Sheffield",
    "Wolves": "Wolverhampton", "Wolverhampton": "Wolverhampton",
    "Wolverhampton Wanderers": "Wolverhampton",
    "Leicester": "Leicester", "Leicester City": "Leicester",
    "Nottingham Forest": "Nottingham",
    "Bournemouth": "Bournemouth", "AFC Bournemouth": "Bournemouth",
    "Burnley": "Burnley", "Stoke": "Stoke", "Stoke City": "Stoke",
    "Southampton": "Southampton", "Luton": "Luton", "Luton Town": "Luton",
    "Norwich": "Norwich", "Norwich City": "Norwich",
    "Swansea": "Swansea", "Swansea City": "Swansea",
    "Huddersfield": "Huddersfield", "Huddersfield Town": "Huddersfield",
    "Ipswich": "Ipswich", "Ipswich Town": "Ipswich",
    # Hull and Cardiff used to degrade to LONDON because the coord table had no
    # entry for either. Harmless while both were second-tier; Hull is a Premier
    # League club in 2026-27, and London weather is ~290 km and a different coast
    # from Hull. Real coordinates added 2026-08-02 — a wrong city is worse than a
    # missing one, because a missing one shows up as a NaN and a wrong one does
    # not show up at all.
    "Cardiff": "Cardiff", "Cardiff City": "Cardiff",
    "Hull": "Hull", "Hull City": "Hull",
    "Coventry": "Coventry", "Coventry City": "Coventry",
}


# A club with no city line in TEAM_TO_CITY is asked for at its ground: a place
# key of this form, answered from the stadium table (features.venue).
GROUND_PREFIX = "ground:"


def _extract_city_from_team(home_team: str | None) -> str | None:
    """The place a club's home matches are asked for when the row's venue names none.

    Its city line here, else its ground in the stadium table
    (``features.venue``). That table is the one a promoted club must be added
    to and the one a health check asks for (``check_stadiums_on_file``); the
    city table here was guarded by a test alone, which no scheduled job runs,
    and a club missing from it got no weather with one WARNING in a fetch log
    (no line at all on the fixture path). A city already on file is kept: the
    ground is the stand-in for a missing line, never a second opinion.
    """
    if not home_team or pd.isna(home_team):
        return None
    if home_team in VENUE_COORDS:
        return home_team
    city = TEAM_TO_CITY.get(home_team)
    if city:
        return city
    return f"{GROUND_PREFIX}{home_team}" if home_team in _venue.ALL_STADIUMS else None


def _get_coords(city: str | None) -> tuple[float, float] | None:
    """Coordinates of a place: a city of VENUE_COORDS, or a club's ground (``ground:<club>``)."""
    if not isinstance(city, str) or not city:
        return None
    if city.startswith(GROUND_PREFIX):
        ground = _venue.ALL_STADIUMS.get(city[len(GROUND_PREFIX):])
        return (float(ground["lat"]), float(ground["lon"])) if ground else None
    return VENUE_COORDS.get(city)


def match_places(frame: pd.DataFrame) -> pd.Series:
    """Where each match's weather is asked for: a key ``_get_coords`` answers, None for nowhere on file.

    The venue's city ("Stadio Olimpico, Roma" -> "Roma") when its coordinates
    are on file, else the home club's place. One rule for a played match and a
    fixture: the two paths each had their own copy.
    """
    def place(venue, home) -> str | None:
        city = _extract_city(venue)
        return city if _get_coords(city) is not None else _extract_city_from_team(home)

    venues = frame["venue"] if "venue" in frame.columns else [None] * len(frame)
    homes = frame["home_team"] if "home_team" in frame.columns else [None] * len(frame)
    return pd.Series([place(v, h) for v, h in zip(venues, homes)], index=frame.index, dtype=object)


def _nowhere_on_file(frame: pd.DataFrame, unresolved: pd.Series) -> dict[str, int]:
    """The home clubs of the matches no place could be found for, with how many."""
    if "home_team" not in frame.columns:
        return {"<no home team>": int(unresolved.sum())}
    return frame.loc[unresolved, "home_team"].fillna("<no home team>").astype(str).value_counts().to_dict()


# ── Fetch policy ─────────────────────────────────────────────────────────
# Open-Meteo bills a request by SIZE, not by count: cost = (variables / 10) x
# max(1, days / 14), reported back in the ``X-RateLimit-Cost`` header (12
# variables: 1.2 for any window up to 14 days, 26 for a 304-day window).  The
# free tier allows 600 per minute, 5,000 per hour and 10,000 per day, so the
# pacing below is on COST, never on request count.
ARCHIVE_LAG_DAYS = 5          # ERA5 is final ~5 days behind; newer matches are retried later
MAX_BRIDGE_GAP_DAYS = 14      # bridging a longer gap costs more than a new request
MAX_CHUNK_DAYS = 366
MIN_REQUEST_INTERVAL_S = 1.0  # <= 1 request per second (the brief allowed 2; the API slowed down at 2)
HOURLY_COST_BUDGET = 4000.0   # self-imposed, under the 5,000 / hour cap
DAILY_COST_BUDGET = 9000.0    # self-imposed, under the 10,000 / day cap
MINUTELY_RETRIES = 3
CONCURRENT_RETRIES = 5        # "Too many concurrent requests": transient, wait and retry
MAX_CONSECUTIVE_FAILED_WINDOWS = 4   # then the API is not answering: stop, keep the checkpoint
CHECKPOINT_EVERY_ROWS = 300
# Measured 2026-12-04: about a third of NEW connections to the archive host stall
# until the 5 s connect timeout (9/30 failures, twice), while a pooled keep-alive
# connection answered 60/60 in 0.12 s each. So: one Session per run, and a short
# connect timeout so the rare stall is cheap to retry.
REQUEST_TIMEOUT = (4, 60)

WEATHER_COLUMNS = [f"weather_{v}" for v in DAILY_VARS]

# Counts from the most recent fetch_weather_for_matches call, for drivers that
# want to report them (the return value stays the cache frame).
LAST_RUN_STATS: dict[str, int] = {}


class WeatherRateLimited(RuntimeError):
    """Open-Meteo refused with an hourly/daily limit (or our own budget ran out)."""


class _Pacer:
    """Keeps the run under Open-Meteo's cost limits (see the policy above)."""

    def __init__(self) -> None:
        self.session = requests.Session()
        self._last_request = 0.0
        self._spend: deque[tuple[float, float]] = deque()  # (timestamp, cost)
        self._remaining: float | None = None  # minute window, from response headers
        self._reset_at = 0.0

    def before(self, est_cost: float) -> None:
        now = time.time()
        gap = MIN_REQUEST_INTERVAL_S - (now - self._last_request)
        if gap > 0:
            time.sleep(gap)
        # Minute window: sleep to the reset when the next request would not fit.
        if self._remaining is not None and self._remaining < est_cost * 1.1:
            wait = self._reset_at - time.time() + 1.0
            if wait > 0:
                time.sleep(min(wait, 65.0))
            self._remaining = None
        # Hour and day windows over our own ledger.
        for window, budget in ((86400.0, DAILY_COST_BUDGET), (3600.0, HOURLY_COST_BUDGET)):
            while True:
                now = time.time()
                while self._spend and now - self._spend[0][0] > window:
                    self._spend.popleft()
                used = sum(c for t, c in self._spend if now - t <= window)
                if used + est_cost <= budget:
                    break
                if not self._spend:
                    break  # a single request larger than the budget: let it through
                if window > 3600.0:
                    raise WeatherRateLimited(
                        f"local daily budget of {budget:.0f} request-cost spent; resume tomorrow"
                    )
                wait = window - (now - self._spend[0][0]) + 1.0
                log.info("Hourly cost budget reached (%.0f/%.0f) — sleeping %.0fs", used, budget, wait)
                time.sleep(max(wait, 1.0))
        self._last_request = time.time()

    def after(self, resp: requests.Response, est_cost: float) -> None:
        try:
            cost = float(resp.headers.get("X-RateLimit-Cost", est_cost))
        except ValueError:
            cost = est_cost
        self._spend.append((time.time(), cost))
        try:
            self._remaining = float(resp.headers["X-RateLimit-Remaining"])
            self._reset_at = float(resp.headers["X-RateLimit-Reset"])
        except (KeyError, ValueError):
            self._remaining = None


def _request_cost(n_days: int) -> float:
    return len(DAILY_VARS) / 10 * max(1.0, n_days / 14)


def _fetch_range(
    lat: float,
    lon: float,
    start: date,
    end: date,
    timezone_name: str = "Europe/Rome",
    pacer: _Pacer | None = None,
    retries: int = 3,
    url: str = ARCHIVE_URL,
) -> dict[str, dict[str, float]] | None:
    """Fetch the daily series for [start, end] at one location in ONE request
    (from the archive by default, from the forecast API with ``url=FORECAST_URL``).

    Returns {iso_date: {weather_<var>: float (NaN when the API has no value)}},
    or None when the request failed.  Raises WeatherRateLimited on an hourly /
    daily refusal: that is a stop, not something to retry into.
    """
    pacer = pacer or _Pacer()
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": ",".join(DAILY_VARS),
        "timezone": timezone_name,
    }
    est_cost = _request_cost((end - start).days + 1)
    minutely_left = MINUTELY_RETRIES
    concurrent_left = CONCURRENT_RETRIES
    data = None
    attempt = 0
    while attempt < retries:
        attempt += 1
        pacer.before(est_cost)
        try:
            resp = pacer.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            pacer.after(resp, est_cost)
            if resp.status_code == 429:
                reason = ""
                try:
                    reason = str(resp.json().get("reason", ""))
                except ValueError:
                    pass
                low = reason.lower()
                if "minutely" in low and minutely_left > 0:
                    minutely_left -= 1
                    attempt -= 1  # a minute-window refusal is not a failed attempt
                    log.warning("Open-Meteo minute limit hit — waiting for the window to reset")
                    time.sleep(61)
                    continue
                if "concurrent" in low and concurrent_left > 0:
                    # Open-Meteo allows few simultaneous requests per IP, and a
                    # request we gave up on (read timeout) may still be running on
                    # its side: retrying at once only makes the pile-up worse.
                    concurrent_left -= 1
                    attempt -= 1
                    log.warning("Open-Meteo: too many concurrent requests — waiting 30s")
                    time.sleep(30)
                    continue
                raise WeatherRateLimited(reason or "HTTP 429 from Open-Meteo")
            resp.raise_for_status()
            data = resp.json()
            break
        except WeatherRateLimited:
            raise
        except Exception as e:  # noqa: BLE001 — network/5xx/JSON: retry, then give up on this chunk
            if attempt < retries:
                # Long enough for a request we abandoned to finish server-side.
                wait = min(60, 15 * attempt)
                log.warning(
                    "Weather fetch attempt %d/%d failed for (%s,%s) %s..%s: %s — retrying in %ds",
                    attempt, retries, lat, lon, start, end, e, wait,
                )
                time.sleep(wait)
            else:
                log.warning(
                    "Weather fetch failed after %d attempts for (%s,%s) %s..%s: %s",
                    retries, lat, lon, start, end, e,
                )
                return None

    daily = (data or {}).get("daily") or {}
    days = daily.get("time") or []
    if not days:
        return None
    out: dict[str, dict[str, float]] = {}
    for i, day in enumerate(days):
        row: dict[str, float] = {}
        for var in DAILY_VARS:
            series = daily.get(var) or []
            v = series[i] if i < len(series) else None
            row[f"weather_{var}"] = float("nan") if v is None else float(v)
        out[day] = row
    return out


def _plan_chunks(dates: list[date]) -> list[tuple[date, date]]:
    """Group one city's needed dates into the cheapest set of date windows.

    A window costs max(1, days/14) units, so two dates 13 days apart are
    cheaper in one request than two, and a gap of 14+ days (summer break,
    a fixture-free fortnight) is cheaper as a new request.
    """
    chunks: list[tuple[date, date]] = []
    ds = sorted(set(dates))
    if not ds:
        return chunks
    start = prev = ds[0]
    for d in ds[1:]:
        if (d - prev).days > MAX_BRIDGE_GAP_DAYS or (d - start).days >= MAX_CHUNK_DAYS:
            chunks.append((start, prev))
            start = d
        prev = d
    chunks.append((start, prev))
    return chunks


def _load_cache() -> pd.DataFrame:
    """The cached rows that actually carry weather.

    A row with every weather value NaN (written by the old per-day path when a
    fetch failed, or for a match whose city had no coordinates) is NOT cached:
    the cache used to treat it as done forever.
    """
    if not WEATHER_CACHE_PATH.exists():
        return pd.DataFrame()
    cached = pd.read_parquet(WEATHER_CACHE_PATH)
    cols = [c for c in WEATHER_COLUMNS if c in cached.columns]
    if not cols:
        return pd.DataFrame()
    return cached[cached[cols].notna().any(axis=1)].reset_index(drop=True)


def _save_cache(cached: pd.DataFrame, new_rows: list[dict]) -> pd.DataFrame:
    if not new_rows:
        return cached
    new_df = pd.DataFrame(new_rows, columns=["match_id", *WEATHER_COLUMNS])
    frames = [f for f in (cached, new_df) if not f.empty]
    if not frames:
        return cached
    result = pd.concat(frames, ignore_index=True).drop_duplicates("match_id", keep="last")
    for c in WEATHER_COLUMNS:  # one dtype whatever the chunk mix (int64 vs float64 otherwise)
        if c not in result.columns:
            result[c] = float("nan")
        result[c] = result[c].astype("float64")
    result = result[["match_id", *WEATHER_COLUMNS]].reset_index(drop=True)
    atomic_write_parquet(WEATHER_CACHE_PATH, result, index=False)
    return result


def fetch_weather_for_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Fetch weather data for all matches that are not cached yet.

    Args:
        matches: DataFrame with columns 'match_id', 'match_date' and 'venue'
            and/or 'home_team'

    Returns:
        The whole weather cache: match_id + one ``weather_<var>`` float column
        per entry of DAILY_VARS.  Only matches that really have weather are
        ever written, so a match this call could not serve (inside the archive
        lag, a failed request, a city with no coordinates) stays out of the
        parquet and is retried by the next call.  Counts of each case are in
        LAST_RUN_STATS and in the log.

    One request per city and date window covers all of that city's needed dates
    in the window (see _plan_chunks), not one request per match; progress is checkpointed to the parquet every
    CHECKPOINT_EVERY_ROWS rows, so an interrupted run resumes where it stopped.
    """
    cached = _load_cache()
    cached_ids = set(cached["match_id"]) if not cached.empty else set()

    needed = matches[~matches["match_id"].isin(cached_ids)].drop_duplicates("match_id").copy()
    stats = {"needed": len(needed), "written": 0, "deferred_archive_lag": 0,
             "unresolved_city": 0, "fetch_failed": 0, "no_data": 0, "requests": 0}
    LAST_RUN_STATS.clear()
    LAST_RUN_STATS.update(stats)
    if needed.empty:
        log.info("All weather data already cached (%d matches)", len(cached))
        return cached

    needed["_city"] = match_places(needed)
    needed["_date"] = pd.to_datetime(needed["match_date"], errors="coerce").dt.date

    unresolved = needed["_city"].isna() | needed["_date"].isna()
    stats["unresolved_city"] = int(unresolved.sum())
    if stats["unresolved_city"]:
        log.warning("Weather: %d matches have no place on file (no coordinates for the venue's city, no city "
                    "or ground for the home club) or no date; by home club: %s",
                    stats["unresolved_city"], _nowhere_on_file(needed, unresolved))
    needed = needed[~unresolved]

    cutoff = datetime.now(timezone.utc).date() - timedelta(days=ARCHIVE_LAG_DAYS)
    lagged = needed["_date"] > cutoff
    stats["deferred_archive_lag"] = int(lagged.sum())
    needed = needed[~lagged]

    log.info("Fetching weather for %d matches (%d deferred: inside the %d-day archive lag)",
             len(needed), stats["deferred_archive_lag"], ARCHIVE_LAG_DAYS)

    # (city, start, end) windows, newest first: recent seasons matter most to a
    # model trained on the last decade, so an interrupted run keeps those.
    by_city = {c: g for c, g in needed.groupby("_city")}
    plan = [(city, s, e) for city, g in by_city.items() for s, e in _plan_chunks(list(g["_date"]))]
    plan.sort(key=lambda t: t[1], reverse=True)

    pacer = _Pacer()
    new_rows: list[dict] = []
    unsaved = 0
    failed_in_a_row = 0
    try:
        for n, (city, start, end) in enumerate(plan, 1):
            g = by_city[city]
            g = g[(g["_date"] >= start) & (g["_date"] <= end)]
            lat, lon = _get_coords(city)  # type: ignore[misc]  # resolved above
            series = _fetch_range(lat, lon, start, end, _CITY_TIMEZONE.get(city, "Europe/Rome"), pacer)
            stats["requests"] += 1
            if series is None:
                stats["fetch_failed"] += len(g)
                failed_in_a_row += 1
                if failed_in_a_row >= MAX_CONSECUTIVE_FAILED_WINDOWS:
                    raise WeatherRateLimited(
                        f"{failed_in_a_row} windows in a row failed: Open-Meteo is not answering"
                    )
                continue
            failed_in_a_row = 0
            for _, row in g.iterrows():
                day = series.get(str(row["_date"]))
                if day is None or all(pd.isna(v) for v in day.values()):
                    stats["no_data"] += 1
                    continue
                new_rows.append({"match_id": row["match_id"], **day})
                unsaved += 1
                stats["written"] += 1
            if unsaved >= CHECKPOINT_EVERY_ROWS:
                cached = _save_cache(cached, new_rows)
                new_rows, unsaved = [], 0
                log.info("Weather checkpoint: %d rows cached (%d/%d windows)", len(cached), n, len(plan))
    finally:
        # Also on WeatherRateLimited / Ctrl-C: everything fetched so far is kept.
        result = _save_cache(cached, new_rows)
        LAST_RUN_STATS.update(stats)

    log.info(
        "Weather data cached: %d matches at %s (written %d, deferred by archive lag %d, "
        "fetch failed %d, no data %d, unresolved city %d)",
        len(result), WEATHER_CACHE_PATH, stats["written"], stats["deferred_archive_lag"],
        stats["fetch_failed"], stats["no_data"], stats["unresolved_city"],
    )
    return result


# ── Forecast rows for unplayed fixtures ──────────────────────────────────
# Measured 2026-12-04: data/features/upcoming_features_serie_a.parquet had every
# weather_* column 0% filled for the fixture rows while played rows had them, so
# the O/U models' weather inputs (precipitation_sum / rain_sum, temperature_2m_min)
# were NaN at serving time but real in training.  A fixture has no archive row
# (nothing has happened yet), so the daily path writes the FORECAST for it, keyed
# by the same canonical "{date}_{home}_{away}" id features.build._fixture_frame
# gives the fixture row.  Rows are marked is_forecast (a column that only exists
# in the forecast file, so it can never reach the feature frame) and a played
# match's archive row always wins (merge_forecast_rows).

FORECAST_META_COLUMNS = ["is_forecast", "forecast_fetched_at", "forecast_for"]

# Counts from the most recent fetch_forecast_weather_for_fixtures call.
LAST_FORECAST_STATS: dict[str, int] = {}


def _fixture_ids(fx: pd.DataFrame) -> pd.Series:
    """The canonical match_id of each fixture row (see features.build._fixture_frame)."""
    day = pd.to_datetime(fx["match_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if "away_team" in fx.columns:
        built = day + "_" + fx["home_team"].astype(str) + "_" + fx["away_team"].astype(str)
    else:
        built = pd.Series(pd.NA, index=fx.index, dtype="object")
    if "match_id" in fx.columns:
        return fx["match_id"].where(fx["match_id"].notna(), built)
    return built


def _read_forecast(path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception as e:  # noqa: BLE001 — a corrupt forecast file must never block the run
        log.warning("Forecast weather file unreadable (%s) — starting it over", e)
        return pd.DataFrame()


def fetch_forecast_weather_for_fixtures(
    fixtures: pd.DataFrame, now: datetime | None = None
) -> pd.DataFrame:
    """Write forecast weather for the unplayed fixtures inside the forecast horizon.

    Args:
        fixtures: rows with 'match_date', 'home_team' and 'away_team' (or a
            'match_id'); 'venue' is used for the city when present, else the
            home team's city, exactly like the archive path.
        now: the clock (tests).

    Returns the rows written by this call (match_id + the weather_* columns +
    is_forecast / forecast_fetched_at / forecast_for).  Fixtures further out than
    FORECAST_HORIZON_DAYS, already played (an archive row exists), in a city with
    no coordinates, or whose request failed get no row: they stay NaN downstream,
    never a seasonal guess.  Uses the same pacer, budget and breaker as the archive.
    Never raises on an API refusal: the daily pipeline must not stop for weather.
    """
    now = now or datetime.now(timezone.utc)
    today = now.date()
    stats = {"fixtures": len(fixtures), "written": 0, "beyond_horizon": 0, "past": 0,
             "already_archived": 0, "unresolved_city": 0, "fetch_failed": 0, "requests": 0}
    LAST_FORECAST_STATS.clear()
    LAST_FORECAST_STATS.update(stats)
    empty = pd.DataFrame(columns=["match_id", *WEATHER_COLUMNS, *FORECAST_META_COLUMNS])
    if fixtures.empty:
        return empty

    fx = fixtures.copy()
    fx["_id"] = _fixture_ids(fx)
    fx["_date"] = pd.to_datetime(fx["match_date"], errors="coerce").dt.date
    fx = fx[fx["_id"].notna() & fx["_date"].notna()].drop_duplicates("_id")

    past = fx["_date"] < today
    stats["past"] = int(past.sum())
    fx = fx[~past]
    far = fx["_date"] > today + timedelta(days=FORECAST_HORIZON_DAYS)
    stats["beyond_horizon"] = int(far.sum())
    fx = fx[~far]

    cached = _load_cache()
    archived = fx["_id"].isin(set(cached["match_id"])) if not cached.empty else pd.Series(False, index=fx.index)
    stats["already_archived"] = int(archived.sum())
    fx = fx[~archived]

    fx["_city"] = match_places(fx)
    unresolved = fx["_city"].isna()
    stats["unresolved_city"] = int(unresolved.sum())
    if stats["unresolved_city"]:
        log.warning("Forecast weather: %d fixtures have no place on file (no city or ground for the home "
                    "club): %s", stats["unresolved_city"], _nowhere_on_file(fx, unresolved))
    fx = fx[~unresolved]

    pacer = _Pacer()
    rows: list[dict] = []
    failed_in_a_row = 0
    fetched_at = now.isoformat()
    try:
        for city, g in fx.groupby("_city"):
            lat, lon = _get_coords(city)  # type: ignore[misc]  # resolved above
            for start, end in _plan_chunks(list(g["_date"])):
                sub = g[(g["_date"] >= start) & (g["_date"] <= end)]
                series = _fetch_range(
                    lat, lon, start, end, _CITY_TIMEZONE.get(city, "Europe/Rome"), pacer,
                    url=FORECAST_URL,
                )
                stats["requests"] += 1
                if series is None:
                    stats["fetch_failed"] += len(sub)
                    failed_in_a_row += 1
                    if failed_in_a_row >= MAX_CONSECUTIVE_FAILED_WINDOWS:
                        raise WeatherRateLimited("forecast API is not answering")
                    continue
                failed_in_a_row = 0
                for _, r in sub.iterrows():
                    day = series.get(str(r["_date"]))
                    if day is None or all(pd.isna(v) for v in day.values()):
                        stats["fetch_failed"] += 1   # the horizon did not cover it: NaN, not a guess
                        continue
                    rows.append({"match_id": r["_id"], **day, "is_forecast": True,
                                 "forecast_fetched_at": fetched_at, "forecast_for": str(r["_date"])})
    except WeatherRateLimited as e:
        log.warning("Forecast weather stopped: %s — keeping the %d rows fetched so far", e, len(rows))
    finally:
        stats["written"] = len(rows)
        LAST_FORECAST_STATS.update(stats)

    if rows:
        _write_forecast(rows, today)
    log.info("Forecast weather: wrote %d fixture rows (%s)", len(rows), stats)
    return pd.DataFrame(rows, columns=["match_id", *WEATHER_COLUMNS, *FORECAST_META_COLUMNS]) if rows else empty


def _write_forecast(new_rows: list[dict], today: date) -> None:
    """Replace the forecast row of every fixture just fetched, drop rows whose
    match is long past, and keep the rest (fixtures not refreshed this call)."""
    old = _read_forecast(WEATHER_FORECAST_PATH)
    if not old.empty:
        new_ids = {r["match_id"] for r in new_rows}
        keep_from = (today - timedelta(days=FORECAST_KEEP_DAYS)).isoformat()
        old = old[~old["match_id"].isin(new_ids) & (old["forecast_for"] >= keep_from)]
    new_df = pd.DataFrame(new_rows, columns=["match_id", *WEATHER_COLUMNS, *FORECAST_META_COLUMNS])
    out = pd.concat([f for f in (old, new_df) if not f.empty], ignore_index=True)
    for c in WEATHER_COLUMNS:
        out[c] = out[c].astype("float64")
    out["is_forecast"] = True
    atomic_write_parquet(WEATHER_FORECAST_PATH, out, index=False)


def merge_forecast_rows(archive: pd.DataFrame, forecast_path=None) -> pd.DataFrame:
    """The archive weather frame plus a forecast row for every fixture that has
    no archive weather yet.

    Called by features.build._add_weather right before it merges on match_id.  A
    match with an archive row (it has been played and the archive caught up)
    always keeps the archive value; the forecast row is only the stand-in until
    then.  Only match_id + the weather_* columns of the forecast file are used,
    so the is_forecast / forecast_* marker columns never reach a feature frame.
    """
    path = forecast_path or WEATHER_FORECAST_PATH
    fc = _read_forecast(path)
    if fc.empty or "match_id" not in fc.columns:
        return archive
    if "match_id" not in archive.columns:
        archive = pd.DataFrame(columns=["match_id", *WEATHER_COLUMNS])
    cols = [c for c in WEATHER_COLUMNS if c in archive.columns]
    have = archive[cols].notna().any(axis=1) if cols else pd.Series(False, index=archive.index)
    fc = fc[~fc["match_id"].isin(set(archive.loc[have, "match_id"]))]
    fc = fc[["match_id", *[c for c in WEATHER_COLUMNS if c in fc.columns]]]
    if fc.empty:
        return archive
    # an all-NaN archive row for the same id (old code wrote them) must not sit
    # next to the forecast row: the merge would duplicate the match
    archive = archive[~archive["match_id"].isin(set(fc["match_id"]))]
    return pd.concat([archive, fc], ignore_index=True)
