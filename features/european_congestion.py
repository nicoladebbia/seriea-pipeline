"""Fixture congestion outside the league: UEFA matches, Coppa Italia, Supercoppa.

``home_congestion_3`` / ``_5`` count league matches only. A club in Europe
plays six to fifteen more matches a season, most of them three days before a
league match.

Inputs, all written by ``scripts.data.build_espn_record`` from the ESPN club
calendars (``data/external/espn/schedules/{season}/{team_id}.json.gz``):

    data/parsed/european_matches.json        every UEFA match of a Serie A club
    data/parsed/coppa_italia_matches.json    every Coppa Italia / Supercoppa match
    data/parsed/club_calendars.json          which club's calendar is on file, per season

Columns, per side:

    {side}_european_matches_last_7d / _14d
    {side}_coppa_matches_last_7d / _14d
    {side}_days_since_european               since the club's last UEFA night OF THE ROW'S SEASON
    {side}_total_congestion_7_including_cups / _14_including_cups    league + cups + Europe

A cup match still to be played is a row of the cup files (``played`` false) and
counts like a played one: the fixture row served on Thursday for Sunday's
league match is trained, once played, with Wednesday's Champions League night
in it, and the frame's own unplayed league fixtures are counted the same way.

``days_since_european`` is blank for a club with no UEFA night earlier in the
row's season. Its first version reached back across seasons: 4,840 days for a
club last in Europe in 2013, a number that grew with the calendar and started
where the archive starts (a clock, not a fixture list).

**A club whose calendar for the row's season is not on file has all seven
blank.** No row in the cup files then means "not archived", not "played no cup
match". Until 2026-12-05 only the current season's calendars had ever been
fetched and every earlier row said 0: Inter's league match three days after a
Champions League night in 2023 read as a free week, while the same situation
this season read as two matches in seven days. Real when served, zero when
trained, in three models.

Windows are ``[date - N days, date)``: the match's own day is never counted.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EUROPEAN_PATH = PROJECT_ROOT / "data" / "parsed" / "european_matches.json"
COPPA_PATH = PROJECT_ROOT / "data" / "parsed" / "coppa_italia_matches.json"
CALENDARS_PATH = PROJECT_ROOT / "data" / "parsed" / "club_calendars.json"

WINDOWS = (7, 14)
# In this order: the frame's copy-dedup keeps the earlier of two equal columns.
COLUMNS = (
    "european_matches_last_7d",
    "european_matches_last_14d",
    "coppa_matches_last_7d",
    "coppa_matches_last_14d",
    "days_since_european",
    "total_congestion_7_including_cups",
    "total_congestion_14_including_cups",
)


def load_calendars(path: Path | None = None) -> dict[str, dict[str, str | None]]:
    """{season: {club: when its calendar was listed}}. Empty when the list is
    absent or unreadable: nothing is known to be on file."""
    path = path or CALENDARS_PATH
    try:
        seasons = json.loads(path.read_text()).get("seasons") or {}
    except (OSError, ValueError, AttributeError):
        return {}
    return {str(season): dict(clubs or {}) for season, clubs in seasons.items()}


def load_calendar_coverage(path: Path | None = None) -> set[tuple[str, str]]:
    """(season, club) for every club calendar on file."""
    return {(season, str(club)) for season, clubs in load_calendars(path).items() for club in clubs}


def _load_extra_matches() -> pd.DataFrame:
    """The cup files as one row per club per match: team, match_date, source,
    season (None in a file written before the rows carried one)."""
    records = []
    for path, source in [(EUROPEAN_PATH, "european"), (COPPA_PATH, "coppa")]:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, list):
            continue
        for row in data:
            if not isinstance(row, dict) or not row.get("date"):
                continue
            for side in ("home_team", "away_team"):
                if row.get(side):
                    records.append({
                        "team": row[side], "match_date": row["date"], "source": source, "season": row.get("season"),
                    })  # fmt: skip
    if not records:
        return pd.DataFrame(columns=["team", "match_date", "source", "season"])
    df = pd.DataFrame(records)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    return df.dropna(subset=["match_date"])


def _day_numbers(dates: pd.Series) -> np.ndarray:
    """Dates as whole days since the epoch. Only meaningful where the date is not NaT."""
    return pd.to_datetime(dates).to_numpy().astype("datetime64[D]").astype("int64")


def _in_window(sorted_days: np.ndarray, at: np.ndarray, window: int) -> np.ndarray:
    """How many of ``sorted_days`` fall in [at - window, at), for every ``at``."""
    return np.searchsorted(sorted_days, at, "left") - np.searchsorted(sorted_days, at - window, "left")


def add_european_congestion_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    required = {"home_team", "away_team", "match_date", "season"}
    if not required.issubset(feature_df.columns):
        log.warning("Cup congestion: the frame has no %s: no cup columns", sorted(required - set(feature_df.columns)))
        return feature_df
    covered = load_calendar_coverage()
    if not covered:
        log.warning(
            "Cup congestion: no club calendar on file (%s; scripts.data.build_espn_record writes it): no cup columns",
            CALENDARS_PATH.name,
        )
        return feature_df

    none = np.empty(0, dtype="int64")
    cup_days: dict[str, dict[str, np.ndarray]] = {"european": {}, "coppa": {}}
    extras = _load_extra_matches()
    for (team, source), group in extras.groupby(["team", "source"]):
        cup_days[str(source)][str(team)] = np.sort(_day_numbers(group["match_date"]))
    # a club's UEFA nights season by season, for "days since the last one"
    nights: dict[tuple[str, str], np.ndarray] = {}
    in_europe_rows = extras[(extras["source"] == "european") & extras["season"].notna()]
    for (team, season), group in in_europe_rows.groupby(["team", "season"]):
        nights[(str(team), str(season))] = np.sort(_day_numbers(group["match_date"]))

    dates = pd.to_datetime(feature_df["match_date"], errors="coerce")
    dated = dates.notna().to_numpy()
    day = _day_numbers(dates)
    seasons = feature_df["season"].astype(str).to_numpy()
    n = len(feature_df)

    # The league matches themselves, from the frame: every dated row of a club,
    # at home or away, an unplayed fixture included (it will have been played).
    league_days: dict[str, np.ndarray] = {}
    for side in ("home", "away"):
        for team, rows in feature_df.groupby(f"{side}_team", sort=False).indices.items():
            rows = rows[dated[rows]]
            league_days[str(team)] = np.union1d(league_days.get(str(team), none), day[rows])

    blank_rows = 0
    for side in ("home", "away"):
        out = {name: np.full(n, np.nan) for name in COLUMNS}
        for team, rows in feature_df.groupby(f"{side}_team", sort=False).indices.items():
            team = str(team)
            rows = rows[dated[rows]]
            on_file = np.fromiter(((seasons[i], team) in covered for i in rows), dtype=bool, count=len(rows))
            blank_rows += int((~on_file).sum())
            rows = rows[on_file]
            if not len(rows):
                continue
            at = day[rows]
            european, coppa = cup_days["european"].get(team, none), cup_days["coppa"].get(team, none)
            for window in WINDOWS:
                in_europe, in_cup = _in_window(european, at, window), _in_window(coppa, at, window)
                out[f"european_matches_last_{window}d"][rows] = in_europe
                out[f"coppa_matches_last_{window}d"][rows] = in_cup
                out[f"total_congestion_{window}_including_cups"][rows] = (
                    _in_window(league_days.get(team, none), at, window) + in_europe + in_cup
                )
            since = np.full(len(rows), np.nan)
            row_seasons = seasons[rows]
            for season in np.unique(row_seasons):
                of_season = nights.get((team, str(season)), none)
                if not len(of_season):
                    continue
                here = np.flatnonzero(row_seasons == season)
                before = np.searchsorted(of_season, at[here], "left")
                had_one = before > 0
                since[here[had_one]] = at[here][had_one] - of_season[before[had_one] - 1]
            out["days_since_european"][rows] = since
        for name in COLUMNS:
            feature_df[f"{side}_{name}"] = out[name]

    newest = max(seasons) if n else None
    if newest is not None:
        playing = {
            str(team)
            for side in ("home_team", "away_team")
            for team in feature_df.loc[seasons == newest, side].dropna()
        }
        missing = sorted(club for club in playing if (newest, club) not in covered)
        if missing:
            log.warning(
                "Cup congestion: no %s calendar on file for %s: their cup columns are blank",
                newest, ", ".join(missing),
            )  # fmt: skip
    log.info(
        "Cup congestion: %d columns from %d cup matches; blank on %d of %d club-rows (no calendar on file)",
        2 * len(COLUMNS), len(extras) // 2, blank_rows, 2 * n,
    )  # fmt: skip
    return feature_df
