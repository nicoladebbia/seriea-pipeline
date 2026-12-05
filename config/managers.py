"""
Module: config/managers.py
Purpose: Who was in charge of a club on the day of a match
Inputs:  data/external/transfermarkt/manager_history_{league}.parquet (tenures dated to the day, kept current by
         scraper.transfermarkt.refresh_manager_history, run by the twice-daily transfer-refresh job)
Outputs: manager_spell(team, date), resolve_manager(team, date), backfill_managers(matches),
         clubs_without_a_manager(fixtures), manager_history_file / manager_history_status (the file and its sidecar)
Called by: features/build.py (the backfill_managers pre-step), features/manager.py, scripts/pipeline/health_check.py

Until 2026-12-05 this module WAS the data: 460 lines of tenures typed in by hand,
"approximate to the week". Measured that day against Transfermarkt's dated staff
history on the 7,970 team-matches from 2016-17 on: the table named a different
man on 639 (every one that could be checked was the table's mistake: Sassuolo
under De Zerbi five months before he was appointed, Lazio under Tudor a year
early) and nobody on 591; three promoted clubs had no line and none of the nine
changes of 2026 was in it. On no played match did it hold an answer the history
lacks. The table is gone. There is one source; where it has nothing the answer
is None and health_check.check_managers_on_file says so.
"""

from __future__ import annotations

import unicodedata
from typing import NamedTuple

import pandas as pd


class Spell(NamedTuple):
    """One man's stay at a club: who, and the day he was appointed."""

    manager: str
    since: pd.Timestamp


def manager_name(name: object) -> str:
    """One spelling per man: accents folded ("Kosta Runjaić" is "Kosta
    Runjaic"). Tenure and head-to-head compare names, so a manager spelled two
    ways is two managers."""
    folded = unicodedata.normalize("NFKD", str(name or ""))
    return " ".join("".join(ch for ch in folded if not unicodedata.combining(ch)).split())


_Tenure = tuple[pd.Timestamp, pd.Timestamp | None, str]

#: (path, mtime) -> {team: [(start, end or None, manager)]}: the history is read
#: once per file version, not once per row.
_HISTORY_CACHE: dict[tuple[str, int], dict[str, list[_Tenure]]] = {}

_OPEN = pd.Timestamp.max


def manager_history_file(league: str = "serie_a"):
    from config.settings import DATA_DIR

    return DATA_DIR / "external" / "transfermarkt" / f"manager_history_{league}.parquet"


def manager_history_status_file(league: str = "serie_a"):
    """Beside the history: what the last refresh did and when the file was
    last confirmed against the site (the parquet's own mtime moves on every
    write, confirmed or not)."""
    history = manager_history_file(league)
    return history.with_name(f"{history.stem}_status.json")


#: What a refresh can leave open (``scraper.transfermarkt.refresh_manager_history``
#: says what each means). A run that left any of them open confirms nothing.
MANAGER_OPEN_ENDS = ("missing", "unparsed", "unread", "unconfirmed", "unmapped", "unknown_members")


def manager_open_ends(summary: dict) -> list[str]:
    """What a refresh summary left open, in words: one entry per open end."""
    ends = []
    for key in MANAGER_OPEN_ENDS:
        value = summary.get(key)
        if isinstance(value, (list, tuple, set)) and value:
            ends.append(f"{key} {', '.join(str(v) for v in sorted(value))}")
        elif value is True:
            ends.append("this season's clubs could not be read" if key == "unknown_members" else key)
    return ends


def manager_history_status(league: str = "serie_a") -> dict:
    """The last refresh's summary (``confirmed_at``, ``checked_at``, what it
    left open), {} when there has been none."""
    import json

    try:
        status = json.loads(manager_history_status_file(league).read_text())
    except (OSError, ValueError):
        return {}
    return status if isinstance(status, dict) else {}


def _dated_history(league: str = "serie_a") -> dict[str, list[_Tenure]]:
    """Each club's tenures from the file. {} when it is not on disk. A row
    whose end is before its start (eleven on the site, all before 1990) holds
    no day and is left out."""
    path = manager_history_file(league)
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return {}
    if key not in _HISTORY_CACHE:
        df = pd.read_parquet(path, columns=["team", "manager", "start_date", "end_date"])
        starts = pd.to_datetime(df["start_date"], errors="coerce")
        ends = pd.to_datetime(df["end_date"], errors="coerce")
        history: dict[str, list[_Tenure]] = {}
        for team, manager, start, end in zip(df["team"], df["manager"], starts, ends, strict=True):
            if pd.isna(start) or (pd.notna(end) and end < start):
                continue
            history.setdefault(str(team), []).append((start, None if pd.isna(end) else end, manager_name(manager)))
        _HISTORY_CACHE.clear()
        _HISTORY_CACHE[key] = history
    return _HISTORY_CACHE[key]


def _in_charge(tenures, dt: pd.Timestamp) -> _Tenure | None:
    """The tenure that holds ``dt``, or None.

    Several can (measured on the record: 140 team-matches). In order:

    * A man appointed ON the day did not take that day's match. A handover day
      is one man's last and the next man's first, and the match on it is why
      there was a handover: Cosmi lost 4-0 at Catania on 2011-04-03 and Rossi
      was recalled that evening (three more match days in the record have the
      same shape: Brescia 2011-01-30, Catania 2014-04-06, Livorno 2014-04-19).
      Only when nobody was in post before the day does a same-day appointment
      answer.
    * Then the latest appointment: a stand-in's spell sits inside the manager's
      (Carrera and Alessio on the bench through Conte's ban in 2012).
    * Then the spell that ends first (the narrower statement), then the name,
      so two co-caretakers appointed and released together always resolve to
      the same one.
    """
    holding = [t for t in tenures if t[0] <= dt and (t[1] is None or dt <= t[1])]
    if not holding:
        return None
    before = [t for t in holding if t[0] < dt]
    return max(before or holding, key=lambda t: (t[0], -(t[1] or _OPEN).value, t[2]))


def _match_day(match_date: object) -> pd.Timestamp | None:
    dt = pd.Timestamp(match_date)  # type: ignore[arg-type]
    if pd.isna(dt):
        return None
    return (dt.tz_localize(None) if dt.tzinfo is not None else dt).normalize()


def manager_spell(team: str, match_date: object, league: str = "serie_a") -> Spell | None:
    """Who managed ``team`` on ``match_date`` and since when, or None: no file,
    a club the file does not hold, a day between two tenures (three played
    matches in the record, all before 2013)."""
    dt = _match_day(match_date)
    if dt is None:
        return None
    found = _in_charge(_dated_history(league).get(team, ()), dt)
    return Spell(found[2], found[0]) if found else None


def resolve_manager(team: str, match_date: object, league: str = "serie_a") -> str | None:
    """Who managed ``team`` on ``match_date``, or None."""
    spell = manager_spell(team, match_date, league)
    return spell.manager if spell else None


def clubs_without_a_manager(fixtures: pd.DataFrame, league: str = "serie_a") -> list[str]:
    """Clubs in ``fixtures`` (home_team, away_team, match_date) nobody is on
    file as managing on the day of the match."""
    missing: set[str] = set()
    for side in ("home_team", "away_team"):
        for team, day in zip(fixtures[side], fixtures["match_date"], strict=True):
            if resolve_manager(str(team), day, league) is None:
                missing.add(str(team))
    return sorted(missing)


def backfill_managers(matches: pd.DataFrame) -> pd.DataFrame:
    """Fill in home_manager/away_manager for rows that carry none."""
    df = matches.copy()

    for prefix in ("home", "away"):
        mgr_col = f"{prefix}_manager"
        team_col = f"{prefix}_team"

        if mgr_col not in df.columns:
            df[mgr_col] = None

        mask = df[mgr_col].isna() | (df[mgr_col].astype(str).str.strip() == "")
        if not mask.any():
            continue

        df.loc[mask, mgr_col] = [
            resolve_manager(team, day)
            for team, day in zip(df.loc[mask, team_col], df.loc[mask, "match_date"], strict=True)
        ]

    return df
