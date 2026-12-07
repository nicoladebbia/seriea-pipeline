"""What the press said before each match, joined to the match record.

``scraper/gazzetta_probabili.py`` keeps La Gazzetta's probable line-ups page as
dated captures and parses them into one row per man named
(``data/external/gazzetta/probabili.parquet``). This module says WHICH match
and WHICH man each row is about:

* the match: the league fixture between the two clubs that kicks off after the
  capture was taken, within ``MAX_LEAD_DAYS`` (a capture that still shows a
  match already played names no fixture and is dropped);
* the man: the record's player id, found by shirt number and name among the
  men the club had named in a squad BEFORE the day of the capture (this
  season's league, cup and friendly sheets up to then, and last season's). A
  capture of a played match is read with what a run on its day could read: a
  man whose first sheet for the club is that match's own has no id in it, as
  he has none in the capture of a fixture still to play. A name that fits
  nobody, or two men equally, keeps no id: a wrong man is worse than none.

Output, ``data/external/gazzetta/press_lineups.parquet``: one row per
(capture, match, club, man) with ``lead_h`` (hours from the capture to the
kickoff), his ``role`` on the page (starter / bench / out / banned / other),
``warned``, ``ballot_pct`` and the club's ``formation``. The line-up predictor
reads it as-of: for a match, the newest capture taken before the moment it
predicts at.

A capture less than ``MIN_LEAD_MIN`` before the kickoff is not used: the page
is rewritten with the official sheets about an hour before a match, and a
"probable" eleven read off the official one would score itself.

Run:  python -m scripts.data.press_lineups
"""

from __future__ import annotations

import difflib
import functools
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import DATA_DIR, atomic_write_parquet
from scripts.prediction.lineup_predictor import _fold

log = logging.getLogger(__name__)

PROBABILI_PATH = DATA_DIR / "external" / "gazzetta" / "probabili.parquet"
PRESS_PATH = DATA_DIR / "external" / "gazzetta" / "press_lineups.parquet"
LINEUPS_PATH = DATA_DIR / "external" / "espn" / "lineups.parquet"
CUP_LINEUPS_PATH = DATA_DIR / "external" / "espn" / "cup_lineups.parquet"

MIN_LEAD_MIN = 90
MAX_LEAD_DAYS = 8
EVE_H = 18.0  # a kickoff this near: the page is read hourly and every reading kept (the predictor's nearest band)
FUZZY_WITH_NUMBER = 0.72  # a misspelt name beside the right shirt number
FUZZY_ALONE = 0.88

PRESS_COLUMNS = [
    "captured_at",
    "match_id",
    "season",
    "kickoff_utc",
    "lead_h",
    "team",
    "is_home",
    "formation",
    "coach",
    "name",
    "number",
    "player_id",
    "role",
    "note",
    "warned",
    "ballot_pct",
]


class PressUnusable(ValueError):
    """The press table cannot be built; the message says why."""


# ---------------------------------------------------------------------------
# which match
# ---------------------------------------------------------------------------


def fixtures_table(root: Path | None = None) -> pd.DataFrame:
    """Every league match the calendar holds, played or to play: match_id,
    season, kickoff_utc, home_team, away_team."""
    from scripts.data.build_espn_record import load_calendar

    rows = [
        {
            "match_id": m.event_id,
            "season": m.season,
            "kickoff_utc": pd.Timestamp(m.kickoff),
            "home_team": m.home_team,
            "away_team": m.away_team,
        }
        for matches in load_calendar(root).values()
        for m in matches
        if m.status not in ("postponed", "canceled")
    ]
    out = pd.DataFrame(rows, columns=["match_id", "season", "kickoff_utc", "home_team", "away_team"])
    out["kickoff_utc"] = pd.to_datetime(out["kickoff_utc"], utc=True)
    return out


def attach_fixtures(table: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """The rows that are about a fixture still to be played when the capture
    was taken, with its id, kickoff, season and ``lead_h``."""
    if table.empty or fixtures.empty:
        return table.iloc[0:0].assign(match_id=None, season=None, kickoff_utc=None, lead_h=None)
    pairs = table[["captured_at", "home", "away"]].drop_duplicates().sort_values("captured_at")
    pairs["captured_at"] = pd.to_datetime(pairs["captured_at"], utc=True).astype("datetime64[ns, UTC]")
    ahead = fixtures.rename(columns={"home_team": "home", "away_team": "away"}).sort_values("kickoff_utc")
    ahead["kickoff_utc"] = ahead["kickoff_utc"].astype("datetime64[ns, UTC]")
    found = pd.merge_asof(
        pairs,
        ahead,
        left_on="captured_at",
        right_on="kickoff_utc",
        by=["home", "away"],
        direction="forward",
        tolerance=pd.Timedelta(MAX_LEAD_DAYS, "D"),
        allow_exact_matches=False,
    ).dropna(subset=["match_id"])
    found["lead_h"] = (found["kickoff_utc"] - found["captured_at"]).dt.total_seconds() / 3600.0
    found = found[found["lead_h"] * 60 >= MIN_LEAD_MIN]
    left = table.assign(captured_at=pd.to_datetime(table["captured_at"], utc=True).astype("datetime64[ns, UTC]"))
    out = left.merge(found, on=["captured_at", "home", "away"], how="inner")
    out["match_id"] = out["match_id"].astype("int64")
    return out


# ---------------------------------------------------------------------------
# which man
# ---------------------------------------------------------------------------


def _words(name: Any) -> tuple[list[str], list[str]]:
    """(the words of a name, its initials), folded: "Martinez L." -> (["martinez"], ["l"]).
    A short word written with a full stop is the start of a first name too:
    "Esposito Se." -> (["esposito"], ["se"]), which is how the fantacalcio desks
    tell Sebastiano from Salvatore."""
    raw = str(name or "").replace("'", "").replace("’", "").replace("-", " ")
    short = {_fold(token) for token in raw.split() if token.endswith(".") and len(token) <= 4}
    parts = _fold(raw).split()
    initial = [len(w) == 1 or w in short for w in parts]
    return [w for w, i in zip(parts, initial) if not i], [w for w, i in zip(parts, initial) if i]


def fits(press_name: Any, full_name: Any) -> bool:
    """Is the page's name a way of writing the record's? Every word of it is a
    word of his name (or the two halves of one: "De Vrij"), and an initial is
    the first letter of another of his words."""
    return _fits(str(press_name or ""), str(full_name or ""))


@functools.cache
def _fits(press_name: str, full_name: str) -> bool:
    words, initials = _words(press_name)
    his, _ = _words(full_name)
    if not words or not his:
        return False
    joined = "".join(his)
    rest = list(his)
    for word in words:
        if word in rest:
            rest.remove(word)
        elif word not in joined or len(word) < 4:
            return False
    return all(any(w.startswith(i) for w in rest) for i in initials)


def _fits_whole(press_name: str, full_name: str) -> bool:
    """``fits`` with every word of the page's name a WHOLE word of his: "Obert"
    is Adam Obert's name and only letters inside Roberto Gagliardini's."""
    words, _ = _words(press_name)
    his, _ = _words(full_name)
    return bool(words) and all(word in his for word in words)


def _alike(press_name: Any, full_name: Any) -> float:
    return _alike_cached(str(press_name or ""), str(full_name or ""))


@functools.cache
def _alike_cached(press_name: str, full_name: str) -> float:
    words, _ = _words(press_name)
    his, _ = _words(full_name)
    if not words or not his:
        return 0.0
    text = " ".join(words)
    options = [" ".join(his), his[-1], *(" ".join(his[i:]) for i in range(1, len(his)))]
    return max(difflib.SequenceMatcher(None, text, option).ratio() for option in options)


def squad_lists(lineups: pd.DataFrame, cups: pd.DataFrame | None = None) -> dict[tuple[str, str], pd.DataFrame]:
    """{(club, season): player_id, player_name, numbers, number_days,
    first_named} for every man the club named in a squad of that season, any
    competition. ``first_named`` is the day of his first sheet for the club
    that season (blank when the sheets carry no ``date``: then every man is
    known); ``number_days`` is each shirt number he wore with the first day
    he wore it, so that a capture is read with the numbers of its day."""
    cols = ["team", "season", "player_id", "player_name", "shirt_number"]

    def dated(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[cols].copy()
        # the day as text ("2026-12-05" sorts as a date does): a column of dates that is blank in every
        # row does not survive a concat
        out["day"] = (
            pd.to_datetime(frame["date"], errors="coerce").dt.strftime("%Y-%m-%d").astype(object)
            if "date" in frame.columns
            else None
        )
        return out

    frames = [dated(lineups)]
    if cups is not None and len(cups):
        frames.append(dated(cups.loc[cups["player_id"].notna()]))
    named = pd.concat(frames, ignore_index=True).dropna(subset=["player_id"])
    named["player_id"] = named["player_id"].astype("int64")
    out: dict[tuple[str, str], pd.DataFrame] = {}

    def first_day(days: pd.Series) -> str | None:
        return min((d for d in days if isinstance(d, str)), default=None)

    for key, rows in named.groupby(["team", "season"], sort=False):
        men = rows.groupby("player_id").agg(
            player_name=("player_name", "last"),
            numbers=("shirt_number", lambda s: frozenset(int(n) for n in s.dropna().unique())),
            first_named=("day", first_day),
        )
        worn: dict[int, list[tuple[int, str | None]]] = {}
        numbered = rows.dropna(subset=["shirt_number"])
        for pid, number, day in zip(numbered["player_id"], numbered["shirt_number"], numbered["day"]):
            held = worn.setdefault(int(pid), [])
            at = next((i for i, (n, _d) in enumerate(held) if n == int(number)), None)
            text = day if isinstance(day, str) else None
            if at is None:
                held.append((int(number), text))
            elif text is not None and (held[at][1] is None or text < str(held[at][1])):
                held[at] = (int(number), text)
        men["number_days"] = pd.Series(
            [tuple(worn.get(int(pid), ())) for pid in men.index], index=men.index, dtype=object
        )
        men["first_named"] = pd.to_datetime(men["first_named"], errors="coerce")
        pair: Any = key
        out[(str(pair[0]), str(pair[1]))] = men.reset_index()
    return out


def _season_beside(season: str, step: int) -> str:
    year = int(season[:4]) + step
    return f"{year}-{year + 1}"


def known_by(
    squads: dict[tuple[str, str], pd.DataFrame], team: str, season: str, day: Any
) -> dict[tuple[str, str], pd.DataFrame]:
    """The club's squads as a run on ``day`` could read them: this season's
    men first named BEFORE that day, each with the shirt numbers he had worn
    before it (the capture's own match is not among the sheets it can be read
    with), and last season's squad whole."""
    view: dict[tuple[str, str], pd.DataFrame] = {}
    men = squads.get((team, season))
    if men is not None and len(men):
        if "first_named" in men.columns and day is not None and not pd.isna(day):
            first = pd.to_datetime(men["first_named"], errors="coerce")
            men = men[(first.isna() | (first < pd.Timestamp(day))).to_numpy()]
            if "number_days" in men.columns:
                cut = pd.Timestamp(day).strftime("%Y-%m-%d")
                men = men.copy()
                men["numbers"] = pd.Series(
                    [
                        frozenset(n for n, worn_from in pairs if worn_from is None or worn_from < cut)
                        for pairs in men["number_days"]
                    ],
                    index=men.index,
                    dtype=object,
                )
        view[(team, season)] = men
    last = (team, _season_beside(season, -1))
    if squads.get(last) is not None:
        view[last] = squads[last]
    return view


def identify(name: Any, number: Any, team: str, season: str, squads: dict[tuple[str, str], pd.DataFrame]) -> int | None:
    """The record's player id for a man the page names for ``team``, or None.
    This season's squad, then last season's (a man who has not been named yet
    this season); never a later one: a capture cannot know a man by sheets
    written after it. ``known_by`` cuts this season's squad at a day."""
    shirt = None if number is None or pd.isna(number) else int(number)
    for step in (0, -1):
        men = squads.get((team, season if step == 0 else _season_beside(season, step)))
        if men is None or men.empty:
            continue
        ids = [int(pid) for pid in men["player_id"].tolist()]
        fit = [bool(fits(name, full)) for full in men["player_name"]]
        wore = [shirt is not None and shirt in numbers for numbers in men["numbers"]]
        both = [i for i in range(len(men)) if fit[i] and wore[i]]
        if len(both) == 1:
            return ids[both[0]]
        fitting = [i for i in range(len(men)) if fit[i]]
        if len(fitting) == 1:
            return ids[fitting[0]]
        if len(fitting) > 1:
            # two men of the squad are written that way and the number does not say which: the one whose
            # name holds the page's words whole, when there is one such man, else nobody
            whole = [i for i in fitting if _fits_whole(str(name or ""), str(men["player_name"].iloc[i]))]
            return ids[whole[0]] if len(whole) == 1 else None
        if step == 0:
            alike = [_alike(name, full) for full in men["player_name"]]
            close = [i for i in range(len(men)) if wore[i] and alike[i] >= FUZZY_WITH_NUMBER]
            if len(close) == 1:
                return ids[close[0]]
            best = sorted(alike, reverse=True)[:2]
            if best and best[0] >= FUZZY_ALONE and (len(best) == 1 or best[1] < FUZZY_ALONE):
                return ids[alike.index(best[0])]
    return None


def attach_players(table: pd.DataFrame, squads: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    """Each row's player id, read with the squads as they stood on the day of
    its capture (``known_by``)."""
    taken = pd.to_datetime(table["captured_at"], utc=True)
    table = table.assign(_day=taken.dt.tz_convert("Europe/Rome").dt.tz_localize(None).dt.normalize())
    keys = table[["team", "season", "_day", "name", "number"]].drop_duplicates()
    found: list[int | None] = []
    views: dict[tuple[str, str, Any], dict[tuple[str, str], pd.DataFrame]] = {}
    for team, season, day, name, number in keys.itertuples(index=False, name=None):
        at = (str(team), str(season), day)
        if at not in views:
            views[at] = known_by(squads, at[0], at[1], day)
        found.append(identify(name, number, at[0], at[1], views[at]))
    keys["player_id"] = found
    out = table.merge(keys, on=["team", "season", "_day", "name", "number"], how="left").drop(columns="_day")
    out["player_id"] = out["player_id"].astype("Int64")
    # one man, one row a capture: the page lists a few men twice (a starter repeated among "others")
    order = {"starter": 0, "banned": 1, "out": 2, "bench": 3, "other": 4}
    out["_rank"] = out["role"].map(order).fillna(9)
    out = out.sort_values(["captured_at", "match_id", "team", "_rank"], kind="stable")
    with_id = out[out["player_id"].notna()].drop_duplicates(["captured_at", "match_id", "team", "player_id"])
    return pd.concat([with_id, out[out["player_id"].isna()]], ignore_index=True).drop(columns="_rank")


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------


def build(
    probabili_path: Path | None = None,
    out_path: Path | None = None,
    *,
    fixtures: pd.DataFrame | None = None,
    lineups: pd.DataFrame | None = None,
    cups: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Join the parsed captures to the record and write ``press_lineups.parquet``."""
    probabili_path, out_path = probabili_path or PROBABILI_PATH, out_path or PRESS_PATH
    if not probabili_path.exists():
        raise PressUnusable(f"{probabili_path.name} is not on disk (run scraper.gazzetta_probabili --build)")
    table = pd.read_parquet(probabili_path)
    fixtures = fixtures_table() if fixtures is None else fixtures
    if lineups is None:
        lineups = _sheets(LINEUPS_PATH)
    if cups is None and CUP_LINEUPS_PATH.exists():
        cups = _sheets(CUP_LINEUPS_PATH)
    joined = attach_fixtures(table, fixtures)
    joined = attach_players(joined, squad_lists(lineups, cups))
    joined = joined.sort_values(["kickoff_utc", "match_id", "captured_at", "team"], kind="stable")[PRESS_COLUMNS]
    atomic_write_parquet(out_path, joined.reset_index(drop=True))
    named = joined[joined["role"].isin(["starter", "bench"])]
    return {
        "captures": int(table["captured_at"].nunique()),
        "captures_with_a_fixture": int(joined["captured_at"].nunique()),
        "matches": int(joined["match_id"].nunique()),
        "rows": int(len(joined)),
        "identified": round(float(named["player_id"].notna().mean()), 4) if len(named) else None,
        "identified_out_or_banned": (
            round(float(joined.loc[joined["role"].isin(["out", "banned"]), "player_id"].notna().mean()), 4)
            if joined["role"].isin(["out", "banned"]).any()
            else None
        ),
    }


# ---------------------------------------------------------------------------
# the other desks
# ---------------------------------------------------------------------------

# Two more desks publish a probable eleven per club, each with its own start % per man:
# fantacalcio.it and SosFanta (``scripts/fantacalcio/probabili.py`` fetches them for the fantacalcio
# advisor and, since 2026-12-07, keeps every reading dated under ``data/external/desks/``). Their
# history starts that day: nothing is measured on them yet and nothing served reads them.
DESKS = ("fantacalcio", "sosfanta")
# A desk that did not answer is asked again no sooner than this (the press page's
# own pace), and one that refused (401 / 403 / 429) waits longer: the step runs
# every 15 minutes, and every retry of a refusal is a vote for a longer one.
DESK_RETRY_H = 2.0
DESK_REFUSED_WAIT_H = 6.0
DESK_COLUMNS = [*PRESS_COLUMNS, "start_pct"]


def desk_readings(desk: str, root: Path | None = None) -> list[dict[str, Any]]:
    """Every kept reading of a desk's page, oldest first. A file that cannot be
    read is left out and said."""
    import gzip
    import json

    from scripts.fantacalcio.probabili import DESKS_DIR

    out = []
    for path in sorted(((root or DESKS_DIR) / desk).glob("*.json.gz")):
        try:
            reading = json.loads(gzip.decompress(path.read_bytes()))
        except (OSError, EOFError, ValueError) as exc:
            log.warning("press: the %s reading %s cannot be read (%s)", desk, path.name, exc)
            continue
        if isinstance(reading, dict) and isinstance(reading.get("teams"), dict) and reading.get("fetched_at"):
            out.append(reading)
        else:
            log.warning("press: the %s reading %s is not a reading of the page", desk, path.name)
    return out


def _desk_pairs(reading: dict[str, Any]) -> list[tuple[str, str]]:
    """The matches a reading is about, as the page pairs its clubs: SosFanta
    lists them; fantacalcio.it draws one card per club in match order, home
    side first. A pair is only what the page says: ``attach_fixtures`` holds it
    to the calendar (a pair that is no fixture still to play has no row)."""
    listed = reading.get("matches")
    if isinstance(listed, list):
        return [
            (str(m["home"]), str(m["away"])) for m in listed if isinstance(m, dict) and m.get("home") and m.get("away")
        ]
    clubs = list(reading["teams"])
    return [(clubs[i], clubs[i + 1]) for i in range(0, len(clubs) - 1, 2)]


def _desk_men(block: dict[str, Any]) -> list[tuple[str, str, float | None]] | None:
    """(name, role, the desk's start %) for each man a club's block lists, or
    None when the block does not say who its eleven is (a SosFanta reading kept
    before the parser wrote ``starters``: the first eleven names are not asked
    to stand for it)."""
    from html import unescape

    def text(name: Any) -> str:
        return unescape(str(name or "")).strip()

    men: list[tuple[str, str, float | None]] = []
    starters = block.get("starters")
    if not isinstance(starters, list):
        return None
    if isinstance(block.get("players"), dict):  # SosFanta: names, a % per name
        share = {text(n): pct for n, pct in block["players"].items()}
        eleven = [text(n) for n in starters]
        men += [(n, "starter", share.get(n)) for n in eleven]
        men += [(n, "bench", pct) for n, pct in share.items() if n not in eleven]
        for row in block.get("out") or []:
            banned = "squalific" in str(row.get("status") or "").lower()
            men.append((text(row.get("nome")), "banned" if banned else "out", None))
    else:  # fantacalcio.it: a row per man
        men += [(text(r.get("nome")), "starter", r.get("pct")) for r in starters if isinstance(r, dict)]
        men += [
            (text(r.get("nome")), "bench", r.get("pct")) for r in block.get("reserves") or [] if isinstance(r, dict)
        ]
    return [(n, role, None if pct is None else float(pct)) for n, role, pct in men if n]


def desk_rows(reading: dict[str, Any]) -> list[dict[str, Any]]:
    """One reading as rows of the parsed-capture shape (a row per man, with the
    match the page puts his club in), ready for ``attach_fixtures``."""
    from config.team_names import normalize_team

    taken = pd.Timestamp(reading["fetched_at"])
    taken = taken.tz_localize("UTC") if taken.tzinfo is None else taken.tz_convert("UTC")
    rows: list[dict[str, Any]] = []
    for pair in _desk_pairs(reading):
        home, away = normalize_team(pair[0]), normalize_team(pair[1])
        for club, team in zip(pair, (home, away)):
            block = reading["teams"].get(club)
            men = _desk_men(block) if isinstance(block, dict) else None
            for name, role, pct in men or []:
                rows.append(
                    {
                        "captured_at": taken,
                        "home": home,
                        "away": away,
                        "team": team,
                        "is_home": team == home,
                        "formation": block.get("formation"),
                        "coach": None,
                        "name": name,
                        "number": float("nan"),
                        "role": role,
                        "note": None,
                        "warned": False,
                        "ballot_pct": float("nan"),
                        "start_pct": pct,
                    }
                )
    return rows


def desk_table(
    desk: str,
    *,
    root: Path | None = None,
    fixtures: pd.DataFrame | None = None,
    lineups: pd.DataFrame | None = None,
    cups: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A desk's kept readings joined to the record like the press table
    (``DESK_COLUMNS``: the same columns plus the desk's own ``start_pct``; a
    man's ``ballot_pct`` is blank, the desks give no share of a place): each
    row's fixture by the pair the page names and the calendar, each name's
    player id with the squads as they stood on the day of the reading. Empty,
    with the columns, when no reading is kept."""
    empty = pd.DataFrame(columns=DESK_COLUMNS)
    rows = [row for reading in desk_readings(desk, root) for row in desk_rows(reading)]
    if not rows:
        return empty
    fixtures = fixtures_table() if fixtures is None else fixtures
    if lineups is None:
        lineups = _sheets(LINEUPS_PATH)
    if cups is None and CUP_LINEUPS_PATH.exists():
        cups = _sheets(CUP_LINEUPS_PATH)
    joined = attach_fixtures(pd.DataFrame(rows), fixtures)
    if joined.empty:
        return empty
    joined = attach_players(joined, squad_lists(lineups, cups))
    return joined.sort_values(["kickoff_utc", "match_id", "captured_at", "team"], kind="stable")[
        DESK_COLUMNS
    ].reset_index(drop=True)


def _sheets(path: Path) -> pd.DataFrame:
    """The columns a squad list is made of; ``date`` when the table has it
    (both of the record's do: without it nobody's first sheet can be dated)."""
    import pyarrow.parquet as pq

    cols = ["team", "season", "player_id", "player_name", "shirt_number"]
    return pd.read_parquet(path, columns=[*cols, *(["date"] if "date" in pq.read_schema(path).names else [])])


def is_stale(out_path: Path | None = None, probabili_path: Path | None = None) -> bool:
    """Is the joined table behind the captures or the squads it names men from?"""
    out_path, probabili_path = out_path or PRESS_PATH, probabili_path or PROBABILI_PATH
    if not probabili_path.exists():
        return False
    try:
        written = out_path.stat().st_mtime
    except OSError:
        return True
    return any(p.exists() and p.stat().st_mtime > written for p in (probabili_path, LINEUPS_PATH, CUP_LINEUPS_PATH))


def kickoff_on_its_eve(now: Any = None, fixtures: pd.DataFrame | None = None) -> bool | None:
    """Does a league match kick off inside the next ``EVE_H`` hours (and not
    inside ``MIN_LEAD_MIN``: a reading that near is no row of any table)?
    None when the calendar cannot be read."""
    at = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    at = at.tz_localize("UTC") if at.tzinfo is None else at.tz_convert("UTC")
    if fixtures is None:
        try:
            fixtures = fixtures_table()
        except Exception as exc:  # the calendar is another module's files: unreadable is not "no match"
            log.warning("press line-ups: the calendar could not be read (%s: %s)", type(exc).__name__, exc)
            return None
    lead_h = (pd.to_datetime(fixtures["kickoff_utc"], utc=True) - at).dt.total_seconds() / 3600.0
    return bool(((lead_h * 60 >= MIN_LEAD_MIN) & (lead_h <= EVE_H)).any())


def _desk_may_be_asked(asked: dict | None, now: pd.Timestamp) -> bool:
    """May a desk's page be asked now, given how its last request went
    (``probabili.desk_asked``)? Always after one that was answered (the age of
    the reading on file is the pace then) or with nothing written down; after
    one that failed only ``DESK_RETRY_H`` later, ``DESK_REFUSED_WAIT_H`` when
    the site refused."""
    if not asked or asked.get("outcome") == "ok":
        return True
    at = pd.to_datetime(str(asked.get("asked_at") or ""), utc=True, errors="coerce")
    if pd.isna(at):
        return True
    wait_h = DESK_REFUSED_WAIT_H if asked.get("refused") else DESK_RETRY_H
    return (now - at).total_seconds() >= wait_h * 3600


def read_desks(eve: bool | None = None, now: Any = None) -> dict[str, str | None]:
    """A reading of each other desk for its archive: the fantacalcio feeds' own
    fetch, which keeps what it reads (``probabili.keep_reading``). Left to the
    fantacalcio pages alone a desk was read when somebody opened one. A reading
    on file stands for six hours, one hour on the eve of a kickoff; a desk whose
    last request failed is not asked again before ``DESK_RETRY_H`` (a refusal:
    ``DESK_REFUSED_WAIT_H``), because the reading on file does not get younger
    by failing and this step runs every 15 minutes. Answers when each desk's
    reading on file was taken; a desk that cannot be read keeps its last one
    (the feed's rule), and nothing here raises: the press's own page and the
    tables do not wait."""
    import json

    from scraper import gazzetta_probabili as gz
    from scripts.fantacalcio import probabili as pb

    at = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    at = at.tz_localize("UTC") if at.tzinfo is None else at.tz_convert("UTC")
    out: dict[str, str | None] = {}
    for desk, fetch, cache in (
        ("fantacalcio", "fetch_probabili", pb.CACHE),
        ("sosfanta", "fetch_sosfanta", pb.SOSFANTA_CACHE),
    ):
        try:
            try:
                reading = json.loads(cache.read_text())
            except (OSError, ValueError):
                reading = None
            age_h = pb.feed_age_h(reading)
            due = age_h is None or age_h >= (gz.LIVE_EVE_GAP_H if eve else pb.CACHE_TTL_H)
            if due and _desk_may_be_asked(pb.desk_asked(desk), at):
                reading = getattr(pb, fetch)(refresh=True)
            out[desk] = reading.get("fetched_at") if isinstance(reading, dict) else None
        except Exception as exc:  # noqa: BLE001 - an archive of another site's page never stops this step
            log.warning("press line-ups: the %s desk could not be read (%s: %s)", desk, type(exc).__name__, exc)
            out[desk] = None
    return out


def refresh(now: Any = None) -> dict[str, Any]:
    """The scheduled step: ask the page (at most once in the scraper's own
    minimum gap), parse the captures that are new, join them to the record
    when the table is behind. On the eve of a kickoff the page is asked hourly
    and every reading is kept, changed or not (the distance a fixture is
    served at is when its page was last READ); otherwise every two hours, an
    unchanged page kept once the newest capture is six hours old. A page that
    refuses or cannot be reached stops the fetch, never the build:
    ``fetch_error`` says which. The two other desks are read for their
    archive in the same step (``read_desks``)."""
    from scraper import gazzetta_probabili as gz

    out: dict[str, Any] = {"fetched": None, "fetch_error": None}
    eve = kickoff_on_its_eve(now)
    out["eve"] = eve
    try:
        if eve:
            written = gz.fetch_live(now=now, min_gap_h=gz.LIVE_EVE_GAP_H, keep_unchanged_h=gz.LIVE_EVE_GAP_H)
        else:
            written = gz.fetch_live(now=now)
        out["fetched"] = written.name if written else None
    except gz.GazzettaRefused as exc:
        out["fetch_error"] = str(exc)
        log.warning("press line-ups: %s; building from the captures on disk", exc)
    out["outcome"] = gz.live_state().get("outcome")
    out["desks"] = read_desks(eve)
    out["table"] = gz.build_table()
    if is_stale():
        out["press"] = build()
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(refresh())
