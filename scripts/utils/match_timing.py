#!/usr/bin/env python3
"""Match timing classification and live-match filtering.

Classifies matches into timing windows based on commence_time and filters
out live/completed matches from odds processing.
"""

import json
import logging
import os
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Dict, List, Tuple

from config import leagues as league_config
from config.settings import DATA_DIR, get_current_season
from config.team_names import normalize_team

# ---------------------------------------------------------------------------
# The clock — the only three ways to ask "now" in this repo (ruff DTZ003/DTZ005
# enforce it; guard: tests/test_naive_datetime_ban.py).
#
# A naive datetime.now() compared with a tz-aware parsed timestamp raises
# TypeError, and in this repo that TypeError was caught and turned into -1
# (odds staleness read 179h while the file was minutes old, 2026-05-01).
# 304 of 416 call sites were naive on 2026-09-06.
#
#   now_utc()    -> store it, compare it with anything parsed from a file/API
#   now_local()  -> derive a calendar date or a string a human reads
#   to_utc(x)    -> the OTHER side of a comparison: ISO string / datetime,
#                   naive means UTC (the convention every writer uses)
# ---------------------------------------------------------------------------

def now_utc() -> datetime:
    """Timezone-aware UTC now: the value to store and to compare against."""
    return datetime.now(UTC)


def now_local() -> datetime:
    """Timezone-aware LOCAL now: for calendar dates and human-facing strings.

    `.strftime("%Y-%m-%d")` on this gives the same day the old naive call
    gave, so "today" logic keeps its meaning while the value stays aware.
    """
    return datetime.now(UTC).astimezone()


def to_utc(value) -> datetime | None:
    """Normalise an ISO string / datetime / None to an aware UTC datetime.

    Naive input is taken as UTC (the convention every writer in this repo
    follows, and what monitor._iso_age_hours assumed). Unparseable input
    returns None rather than raising: callers treat None as "unknown age".
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            text = str(value).strip()
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
        except (TypeError, ValueError):
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)

log = logging.getLogger(__name__)


def kickoff_hhmm(commence_time, tz: tzinfo | None = None) -> str | None:
    """"HH:MM" of a kickoff instant in ``tz`` (default: this machine's zone,
    the convention of every human-facing string here). None when the instant
    is missing or unreadable."""
    ko = to_utc(commence_time)
    if ko is None:
        return None
    return (ko.astimezone(tz) if tz is not None else ko.astimezone()).strftime("%H:%M")


def fixture_display_fields(match: dict) -> dict:
    """``date`` / ``time`` / ``commence_time`` / ``venue`` as a prediction carries them.

    The kickoff INSTANT (``commence_time``, UTC) is the one truth and ``time``
    is derived from it for reading. Until 2026-12-05 ``time`` was a field of
    its own with three readers and three meanings: New York wall time where
    the odds sync wrote it, the stadium's hour where the forecast read it,
    UTC where the dashboard rebuilt a kickoff from it. And the fixture
    calendar (the source that leads) wrote none at all, so every prediction
    said "TBD" beside a known kickoff. The venue is the ground on file
    (``features.venue``), never "<Club> Stadium".
    """
    from features.venue import ground_label

    home = match.get("home_team") or ""
    commence = match.get("commence_time") or ""
    given = match.get("venue") or ""
    return {
        "date": match.get("date") or "TBD",
        "time": kickoff_hhmm(commence) or match.get("time") or "TBD",
        "commence_time": commence,
        "venue": ground_label(home) or ("" if given == f"{home} Stadium" else given),
    }


# Match window thresholds (hours relative to kickoff)
WINDOW_FAR = 6.0         # >6h = far
WINDOW_APPROACHING = 1.0  # 1-6h = approaching
WINDOW_IMMINENT = 0.0     # 0-1h = imminent (lineups available)
WINDOW_LIVE_END = -2.0    # -2h to 0 = likely live
# < -2h = completed


def classify_match_window(
    commence_time_iso: str,
    now: datetime | None = None,
) -> str:
    """Classify a match into a timing window.

    Args:
        commence_time_iso: ISO 8601 timestamp (e.g. "2026-02-07T19:45:00Z")
        now: Override current time (for testing)

    Returns:
        One of: "far", "approaching", "imminent", "live", "completed"
    """
    if now is None:
        now = datetime.now(UTC)

    try:
        commence_dt = datetime.fromisoformat(
            commence_time_iso.replace("Z", "+00:00")
        )
    except (ValueError, AttributeError):
        log.warning(f"Invalid commence_time: {commence_time_iso}, treating as far")
        return "far"

    hours_until = (commence_dt - now).total_seconds() / 3600

    if hours_until > WINDOW_FAR:
        return "far"
    elif hours_until > WINDOW_APPROACHING:
        return "approaching"
    elif hours_until > WINDOW_IMMINENT:
        return "imminent"
    elif hours_until > WINDOW_LIVE_END:
        return "live"
    else:
        return "completed"


def get_hours_until_kickoff(
    commence_time_iso: str,
    now: datetime | None = None,
) -> float:
    """Return hours until kickoff (negative = already started)."""
    if now is None:
        now = datetime.now(UTC)
    try:
        commence_dt = datetime.fromisoformat(
            commence_time_iso.replace("Z", "+00:00")
        )
        return (commence_dt - now).total_seconds() / 3600
    except (ValueError, AttributeError):
        return 999.0


def filter_prematch_only(matches: Dict) -> Tuple[Dict, int]:
    """Filter out live and completed matches.

    Args:
        matches: Dict of match_key -> match_data, each with "commence_time"

    Returns:
        (filtered_matches, num_filtered)
    """
    filtered = {}
    num_filtered = 0

    for match_key, match_data in matches.items():
        commence = match_data.get("commence_time", "")
        window = classify_match_window(commence)

        # Add window classification to match data
        match_data["match_window"] = window

        if window in ("live", "completed"):
            hours = get_hours_until_kickoff(commence)
            log.warning(
                f"Filtering {window} match: {match_key} "
                f"(commence_time={commence}, {hours:+.1f}h)"
            )
            num_filtered += 1
        else:
            filtered[match_key] = match_data

    if num_filtered:
        log.info(
            f"Filtered {num_filtered} live/completed match(es), "
            f"{len(filtered)} pre-match remaining"
        )

    return filtered, num_filtered


# ---------------------------------------------------------------------------
# Upcoming-fixture sources.
#
# Lives here, not in predict_unified, because TWO independent consumers need it:
# the prediction generator and the scheduler (which decides when the T-30
# pre-kickoff monitors fire). Duplicating a two-league fixture reader is exactly
# how this repo's recurring league-parity bugs get made -- see the "EPL data
# missing where SA has it" catalogue in CLAUDE.md.
#
# Deliberately dependency-light: stdlib plus config (unicodedata / pathlib only).
# The scheduler runs on a timer, so importing this must never pull in numpy,
# pandas, or anything that could trigger a scrape as an import side effect.
# ---------------------------------------------------------------------------

# How far ahead a fixture still counts as "upcoming". The Sofascore source
# carries the WHOLE season (370 per league), so without a horizon every run
# would predict into next May — semantically meaningless, since form and lineup
# signal do not exist that far out, and 740 predictions per run instead of ~20.
# Measured 2026-08-24: 7 and 10 days both yield exactly one matchweek per league
# (10 SA + 10 EPL); 14 yields two. 10 gives a matchweek plus slack for a midweek
# round without pulling in the one after it.
UPCOMING_HORIZON_DAYS = int(os.environ.get("UPCOMING_HORIZON_DAYS", "10"))


def _entry_kickoff(entry: Dict) -> datetime | None:
    """UTC kickoff for a fixture dict, or None if it carries no usable date.

    Returning None (rather than a default) is deliberate: an entry we cannot
    date must be dropped, because "keep what you can't judge" is exactly how a
    frozen row survives every filter downstream.
    """
    for key in ("commence_time", "kickoff", "date", "match_date"):
        raw = entry.get(key)
        if not raw:
            continue
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            continue
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return None


def _is_future(entry: Dict, now: datetime, horizon_days: int | None = None) -> bool:
    """True for a fixture that has not kicked off and is inside the horizon."""
    ko = _entry_kickoff(entry)
    if ko is None or ko <= now:
        return False
    days = UPCOMING_HORIZON_DAYS if horizon_days is None else horizon_days
    return ko <= now + timedelta(days=days)


def _dedup_key(entry: Dict) -> str:
    """Identity of a fixture, on CANONICAL names.

    Sources spell clubs differently — Sofascore says "AC Milan" where the manual
    file says "Milan". Keying on raw names lets the same match through twice.
    """
    return f"{normalize_team(entry.get('home_team'))}_{normalize_team(entry.get('away_team'))}"


def _sofascore_fixture_files() -> List[Tuple[Path, str]]:
    """The current season's fixture file for every active league.

    Season is derived, never written down — a hardcoded ``2026_2027`` here is
    just next August's silent breakage. The list follows
    ``config.leagues.ACTIVE_LEAGUES`` (read at call time): a league that is not
    active has no kickoff here, so it opens no live window and no pre-kickoff
    cycle.
    """
    season = get_current_season().replace("-", "_")
    base = DATA_DIR / "external" / "sofascore"
    names = league_config.active_league_files(f"fixtures_{season}")
    return [(base / name, league) for name, league in zip(names, league_config.ACTIVE_LEAGUES, strict=True)]


# (calendar path, table path, season, league) -> ((calendar mtime, table mtime), clubs)
_CLUBS_OF_SEASON: Dict[Tuple[str, str, str, str], Tuple[Tuple[int | None, int | None], frozenset[str]]] = {}


def _mtime(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def clubs_of_season(season: str | None = None, league: str = "serie_a") -> set[str]:
    """The clubs of a league's season (default: the one being played), as the
    record names them.

    Two files say it and nobody types either. The season's CALENDAR lists every
    fixture, so it names a club before it has played: between 1 August and the
    first match the table holds no row of the season. The MATCH TABLE names the
    clubs of every played match, also of a season whose calendar is not on
    file. The answer is both together; an EMPTY set when neither holds the
    season, which means "cannot tell": never another season's clubs.

    Until 2026-12-06 three readers each had their own answer: the chat resolved
    a club against two lists typed per season in ``config.team_names`` ("roll
    BOTH lists every August"), the injury fetch read the match table alone (the
    whole id table, relegated clubs included, until the first match), and the
    transfer job's Wikipedia cross-check read nothing on a day Transfermarkt
    named no clubs. Kept per pair of files and re-read when either changes.
    """
    season = season or get_current_season()
    calendar = (
        DATA_DIR
        / "external"
        / "sofascore"
        / league_config.league_file_name(f"fixtures_{season.replace('-', '_')}", league)
    )
    table = DATA_DIR / "parsed" / "matches.parquet"
    key = (str(calendar), str(table), season, league)
    stamp = (_mtime(calendar), _mtime(table))
    kept = _CLUBS_OF_SEASON.get(key)
    if kept is not None and kept[0] == stamp:
        return set(kept[1])

    clubs: set[str] = set()
    read_whole = True  # a file that is there and could not be read is asked again, not remembered
    if stamp[0] is not None:
        try:
            rows = json.loads(calendar.read_text())
        except (OSError, ValueError) as e:
            log.warning("Could not read the calendar %s: %s", calendar.name, e)
            rows, read_whole = [], False
        for row in rows if isinstance(rows, list) else []:
            for side in ("homeTeam", "awayTeam"):
                club = row.get(side) if isinstance(row, dict) else None
                name = club.get("name") if isinstance(club, dict) else None
                if isinstance(name, str) and name.strip():
                    clubs.add(normalize_team(name))
    if stamp[1] is not None:
        import pandas as pd

        try:
            played = pd.read_parquet(table, columns=["season", "league", "home_team", "away_team"])
        except (OSError, ValueError, KeyError) as e:
            log.warning("Could not read the clubs of %s from %s: %s", season, table.name, e)
            read_whole = False
        else:
            mine = played[(played["season"] == season) & (played["league"] == league)]
            for column in ("home_team", "away_team"):
                clubs.update(normalize_team(name) for name in mine[column].dropna().astype(str))
    clubs.discard("")
    if read_whole:
        _CLUBS_OF_SEASON[key] = (stamp, frozenset(clubs))
    return clubs


def _load_sofascore_fixtures(
    now: datetime,
    files: List[Tuple[Path, str]] | None = None,
    horizon_days: int | None = UPCOMING_HORIZON_DAYS,
) -> List[Dict]:
    """Forward fixtures from the Sofascore season files.

    This is the only fixture source that does NOT depend on the Odds API, which
    is why it leads. Emits the same shape ``manual_matches.json`` uses, so the
    downstream readers (current_form_calculator, weather_integration,
    scheduler) need no change.

    The horizon is applied HERE and defaults to ON. These files carry the whole
    season (~740 fixtures across both leagues), so an unhorizoned read is a
    footgun: the weather fetcher hit it on 2026-08-24 and would have requested
    740 forecasts running into May 2027. A caller that genuinely wants the full
    season must pass ``horizon_days=None`` -- the dangerous option should be the
    one you have to type.
    """
    out: List[Dict] = []
    for path, league in files if files is not None else _sofascore_fixture_files():
        if not path.exists():
            continue
        try:
            with open(path) as f:
                rows = json.load(f)
        except (OSError, ValueError) as e:
            log.warning("Could not read fixtures %s: %s", path.name, e)
            continue
        if not isinstance(rows, list):
            continue
        for r in rows:
            if not isinstance(r, dict):
                continue
            ts = r.get("startTimestamp")
            if not isinstance(ts, (int, float)):
                continue
            ko = datetime.fromtimestamp(ts, tz=UTC)
            if ko <= now:
                continue
            if horizon_days is not None and ko > now + timedelta(days=horizon_days):
                continue
            try:
                home = r["homeTeam"]["name"]
                away = r["awayTeam"]["name"]
            except (KeyError, TypeError):
                continue
            # The record's own count (build_espn_record.matchweeks: the home
            # side's n-th league match of the season), None when the calendar
            # does not say. A fixture row is built on it (points pace = points
            # / matchweek) and trained on the same number once played.
            matchweek = (r.get("roundInfo") or {}).get("round")
            out.append({
                "home_team": normalize_team(home),
                "away_team": normalize_team(away),
                "commence_time": ko.isoformat().replace("+00:00", "Z"),
                "date": ko.date().isoformat(),
                "time": kickoff_hhmm(ko),
                "league": league,
                "matchweek": matchweek if isinstance(matchweek, int) and matchweek > 0 else None,
            })
    return out


def fixtures_due(
    league: str = "serie_a",
    now: datetime | None = None,
    horizon_days: int = UPCOMING_HORIZON_DAYS,
) -> int | None:
    """How many fixtures of ``league`` the season calendar lists inside the
    serving horizon, or None when no calendar of the league can be read.

    0 is a break longer than the horizon (20 December to 2 January, the March
    internationals, the summer): no fixture row and no prediction is owed, and
    a job that finds none has nothing to report. None is not 0: a calendar
    that is missing or unreadable says nothing about what is to be played.
    """
    readable: List[Tuple[Path, str]] = []
    for path, file_league in _sofascore_fixture_files():
        if file_league != league:
            continue
        try:
            rows = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rows, list) and rows:
            readable.append((path, file_league))
    if not readable:
        return None
    return len(_load_sofascore_fixtures(now or now_utc(), files=readable, horizon_days=horizon_days))
