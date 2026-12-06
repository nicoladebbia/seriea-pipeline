"""Player careers: who played for whom, and what Transfermarkt says about him.

Used by the player page (career path, market value, arrival), the Telegram
/player card and the "facing his former club" context of a match.

Two sources, both dated:

- the match record (ESPN, 2010-11 on) is the only career source. A man is his
  player id there: fourteen names are carried by two or three players
  ("Danilo", "Marco Rossi"), and a history keyed on the name gave one of them
  the other's clubs.
- Transfermarkt's squad and transfer pages, one file per season. A row is this
  player's only when the page names him unambiguously. The older lookup took
  the first row whose name CONTAINED his surname: Lautaro Martinez's profile
  carried Josep Martinez's 2024 fee (EUR 14M; his own was 25M in 2018) and
  Josep Martinez's value history opened with two seasons of Lucas Martinez
  Quarta's at Fiorentina.

No season is written here. The seasons are the ones the record holds and the
files the folder holds: the old literals stopped at 2025-26, so the current
season's squad page was never read and no career gap was ever found for a
player still playing.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"

_SPELL_COLUMNS = ["player_id", "player_name", "team", "season", "match_id", "date"]
_TABLES: dict[tuple[Path, tuple[str, ...]], tuple[int, pd.DataFrame]] = {}
_HISTORY: dict[Path, tuple[int, Dict[str, List[Dict]]]] = {}


def _record_path() -> Path:
    return DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet"


def _transfermarkt_dir() -> Path:
    return DATA_DIR / "external" / "transfermarkt"


def _table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """A parquet file, read again only when it has been rewritten."""
    key = (path, tuple(columns or ()))
    stamp = path.stat().st_mtime_ns
    held = _TABLES.get(key)
    if held is None or held[0] != stamp:
        held = _TABLES[key] = (stamp, pd.read_parquet(path, columns=columns))
    return held[1]


def _page(path: Path) -> pd.DataFrame:
    """One season's Transfermarkt file, with the club under the record's name."""
    page = _table(path)
    if "_club" not in page.columns:
        from config.team_names import normalize_team

        page["_club"] = page["team"].map(lambda t: normalize_team(str(t)) or str(t))
    return page


def record_seasons() -> list[str]:
    """The seasons the match record holds, oldest first; [] with no record."""
    path = _record_path()
    if not path.exists():
        return []
    return sorted(set(_table(path, _SPELL_COLUMNS)["season"].astype(str)))


def career_from_rows(rows: pd.DataFrame) -> List[Dict]:
    """One man's rows of the record as his clubs, the most recent first."""
    clubs = []
    for club, played in rows.groupby("team"):
        seasons = sorted(set(played["season"].astype(str)))
        clubs.append(
            {
                "team": str(club),
                "seasons": seasons,
                "total_matches": int(played["match_id"].nunique()),
                "first_season": seasons[0],
                "last_season": seasons[-1],
                "_last": str(played["date"].max()),
            }
        )
    clubs.sort(key=lambda c: (c["last_season"], c["_last"]), reverse=True)
    for club_entry in clubs:
        del club_entry["_last"]
    return clubs


def build_player_history() -> Dict[str, List[Dict]]:
    """{player name: his clubs in the record, most recent first}.

    Returns: {
        "player_name": [
            {"team": "Inter", "seasons": ["2021-2022", "2022-2023"], "total_matches": 58, ...},
            {"team": "Roma", "seasons": ["2018-2019", "2019-2020"], "total_matches": 65, ...},
        ]
    }

    A name two men carry is the one who played most recently: he is the one a
    line-up or a search today can mean, and his clubs are his own.
    """
    path = _record_path()
    if not path.exists():
        return {}
    stamp = path.stat().st_mtime_ns
    held = _HISTORY.get(path)
    if held is not None and held[0] == stamp:
        return held[1]

    record = _table(path, _SPELL_COLUMNS)
    last_played: dict[str, str] = {}
    history: Dict[str, List[Dict]] = {}
    for (_, name), rows in record.groupby(["player_id", "player_name"]):
        last = str(rows["date"].max())
        if last <= last_played.get(str(name), ""):
            continue
        last_played[str(name)] = last
        history[str(name)] = career_from_rows(rows)
    _HISTORY[path] = (stamp, history)
    return history


def detect_career_gaps(career: List[Dict], seasons: list[str] | None = None) -> List[Dict]:
    """The seasons between a man's first and last on record in which he has no
    row: away from Serie A (abroad, a lower division, a season out injured).

    ``seasons`` is every season the record holds (read from it when not given).
    """
    present: set[str] = set()
    for club in career or []:
        present.update(club.get("seasons", []))
    known = record_seasons() if seasons is None else sorted(seasons)
    if not present or not known:
        return []
    span = [s for s in known if min(present) <= s <= max(present)]

    gaps: list[list[str]] = []
    open_gap: list[str] = []
    for season in span:
        if season in present:
            if open_gap:
                gaps.append(open_gap)
            open_gap = []
        else:
            open_gap.append(season)

    return [
        {
            "type": "gap",
            "seasons": gap,
            "n_seasons": len(gap),
            "first_season": gap[0],
            "last_season": gap[-1],
            "label": f"Away from Serie A ({len(gap)} {'season' if len(gap) == 1 else 'seasons'})",
        }
        for gap in gaps
    ]


# --- Transfermarkt's dated pages ------------------------------------------------


def transfermarkt_files(kind: str, directory: Path | None = None) -> list[tuple[str, Path]]:
    """(season, path) of every ``<kind>_<YYYY>_<YYYY>.parquet`` on disk, the
    newest season first. ``kind`` is "market_values" (squad pages) or
    "transfers"."""
    folder = _transfermarkt_dir() if directory is None else directory
    named = re.compile(rf"^{re.escape(kind)}_(\d{{4}})_(\d{{4}})\.parquet$")
    found = []
    if folder.exists():
        for path in folder.iterdir():
            match = named.match(path.name)
            if match:
                found.append((f"{match.group(1)}-{match.group(2)}", path))
    return sorted(found, reverse=True)


def unreadable_pages(
    kind: str, directory: Path | None = None, *, seasons: set[str] | None = None, through: str | None = None
) -> list[str]:
    """The dated pages of one kind that are on disk and cannot be read, by file
    name; only ``seasons``, or the seasons up to ``through``, when given.

    The lookups below skip such a page and log it (one unreadable page costs
    one season). A caller that found nothing asks here which of "no page names
    him" and "a page could not be looked at" it is."""
    unread = []
    for season, path in transfermarkt_files(kind, directory):
        if (seasons is not None and season not in seasons) or (through is not None and season > through):
            continue
        try:
            _page(path)
        except Exception:  # noqa: BLE001 - pyarrow raises its own types for a damaged file
            unread.append(path.name)
    return unread


def squad_listing_for(player: str, listed: list[str], teammates: list[str]) -> str | None:
    """The name a club's squad page lists ``player`` under, None when it does
    not name him unambiguously.

    The price matcher's rules first (picks._match_player: exact, token subset,
    surname + initial). Then, inside ONE club's squad only, the spellings the
    two sources really differ by (measured on 2026-27: eight regulars had no
    value): a run-together surname ("Del Prato" / "Delprato"), a short listing
    ("Kialonda Gaspar" / "Gaspar"), a nickname ("Enrique Perez" / "Kike
    Pérez", "Tasos" / "Anastasios"): the surname alone, when exactly one
    listed player and exactly one squad member carry it."""
    from scripts.betting.picks import _match_player, _tokens

    found = _match_player(player, listed)
    if found is not None:
        return found

    def letters(name: str) -> tuple[str, ...]:
        return tuple(t for t in (re.sub(r"[^a-z]", "", token) for token in _tokens(name)) if t)

    mine = letters(player)
    if not mine:
        return None
    theirs = {name: letters(name) for name in listed}
    hits = [name for name, tokens in theirs.items() if "".join(tokens) == "".join(mine)]
    if len(hits) == 1:  # the same letters, spaced differently
        return hits[0]
    # The listing is a shorter form of the name: one listing fits this player
    # and this player is the only squad member it fits ("Martinez" beside
    # Lautaro and Josep Martinez names neither).
    hits = [name for name, tokens in theirs.items() if tokens and set(tokens) <= set(mine)]
    if len(hits) == 1:
        fits = [mate for mate in teammates if set(theirs[hits[0]]) <= set(letters(mate))]
        if len(fits) <= 1:
            return hits[0]
    surname = mine[-1]
    hits = [name for name, tokens in theirs.items() if tokens and tokens[-1] == surname]
    carriers = [name for name in teammates if (letters(name) or ("",))[-1] == surname]
    return hits[0] if len(hits) == 1 and len(carriers) == 1 else None


def _same_name(player: str, listed: list[str]) -> list[str]:
    """The listed names that ARE this player's, with no squad to check against:
    the same words ("Danilo" is "Danilo"), or one name holding all of the
    other's two or more words ("Goncalo Ramos" / "Goncalo Matias Ramos"). One
    word is never enough to match a longer name ("Danilo" is not "Danilo
    D'Ambrosio", "Martinez" is not "Lautaro Martinez")."""
    from scripts.betting.picks import _tokens

    mine = _tokens(player)
    if not mine:
        return []
    same = [name for name in listed if _tokens(name) == mine]
    if same:
        return same
    return [
        name
        for name in listed
        if (theirs := _tokens(name))
        and min(len(theirs), len(mine)) >= 2
        and (set(theirs) <= set(mine) or set(mine) <= set(theirs))
    ]


def _one_man(rows: pd.DataFrame) -> bool:
    """Do these rows of one page describe one person? A player who moved in
    January is on two clubs' pages with one nationality and one age."""
    nations = {str(n) for n in rows.get("nationality", pd.Series(dtype=object)).dropna() if str(n)}
    ages = pd.to_numeric(rows.get("age", pd.Series(dtype=float)), errors="coerce").dropna()
    return len(nations) <= 1 and (ages.empty or float(ages.max() - ages.min()) <= 1)


def _squad_page_row(page: pd.DataFrame, player: str, squads: dict[str, list[str]], clubs: set[str] | None):
    """This player's row of one season's squad pages, None when no row is
    surely his.

    ``squads`` is {club: the record's squad there that season} for the clubs
    the record has him at that season: his row is looked for on those pages
    first (``squad_listing_for``). A season the record does not have him in (a
    year on the bench, the squad before his debut) is his only under his full
    name AND at one of ``clubs``, the clubs the record ever has him at: the
    same name on another club's page twenty years on is another man (three
    Marco Rossi). ``clubs`` None = a man with no match in the record."""
    for club, teammates in squads.items():
        on_page = page[page["_club"] == club]
        listed = squad_listing_for(player, list(dict.fromkeys(on_page["player_name"].astype(str))), teammates)
        if listed is not None:
            return on_page[on_page["player_name"].astype(str) == listed].iloc[0]
    if clubs is not None:
        page = page[page["_club"].isin(clubs)]
    names = _same_name(player, list(dict.fromkeys(page["player_name"].astype(str))))
    if len(names) != 1:
        return None
    rows = page[page["player_name"].astype(str) == names[0]]
    return rows.iloc[0] if _one_man(rows) else None


def squad_page_rows(
    player: str, squads_by_season: dict[str, dict[str, list[str]]], directory: Path | None = None
) -> list[tuple[str, pd.Series]]:
    """(season, his row) for every season whose squad pages name him, newest
    first. ``squads_by_season``: {season: {club: the record's squad}} for every
    season and club the record has him at ({} for a man it does not hold)."""
    clubs = {club for squads in squads_by_season.values() for club in squads} or None
    found = []
    for season, path in transfermarkt_files("market_values", directory):
        try:
            row = _squad_page_row(_page(path), player, squads_by_season.get(season, {}), clubs)
        except Exception as e:  # noqa: BLE001 - one unreadable page costs one season
            log.warning("player history: %s unreadable: %s", path.name, e)
            continue
        if row is not None:
            found.append((season, row))
    return found


def _text(value) -> str | None:
    return None if value is None or pd.isna(value) or not str(value).strip() else str(value).strip()


def _amount(value) -> int | None:
    number = pd.to_numeric(value, errors="coerce")
    return int(number) if pd.notna(number) and number > 0 else None


def market_value_history(pages: list[tuple[str, pd.Series]]) -> list[dict]:
    """His value season by season, oldest first, from ``squad_page_rows``."""
    history = []
    for season, row in reversed(pages):
        value = _amount(row.get("market_value_eur"))
        if value is not None:
            history.append({"season": season, "value": value, "team": str(row.get("_club", ""))})
    return history


def arrival_at(
    player: str,
    club: str,
    directory: Path | None = None,
    *,
    through: str | None = None,
    nationality: str | None = None,
) -> dict | None:
    """His most recent arrival at ``club`` on the transfer pages: season,
    where from, the fee when one was published. None when the pages do not
    name him.

    A window's arrivals are a handful of names, not a squad, so the regular who
    shares a surname is not there to make a listing ambiguous: only the full
    name counts (``_same_name``). The return from a loan is not an arrival.

    The pages are twenty years of one club's signings, and a name comes back:
    ``through`` is his last season at the club (a signing after it is another
    man's) and ``nationality`` is the one his own squad page gives him (a
    signing under another flag is another man's). Both are Transfermarkt's own
    words, so they are compared as written."""
    for season, path in transfermarkt_files("transfers", directory):
        if through is not None and season > through:
            continue
        try:
            page = _page(path)
            arrivals = page[
                (page["transfer_type"] == "in")
                & (page["_club"] == club)
                & ~page["fee_text"].astype(str).str.startswith("End of loan")
            ]
            if nationality and "nationality" in arrivals.columns:
                theirs = arrivals["nationality"].astype(str).str.strip().str.casefold()
                arrivals = arrivals[arrivals["nationality"].isna() | (theirs == nationality.strip().casefold())]
            names = _same_name(player, list(dict.fromkeys(arrivals["player_name"].astype(str))))
            if len(names) != 1:
                continue
            rows = arrivals[arrivals["player_name"].astype(str) == names[0]]
            if not _one_man(rows):
                continue
            row = rows.iloc[-1]
        except Exception as e:  # noqa: BLE001 - one unreadable page costs one season
            log.warning("player history: %s unreadable: %s", path.name, e)
            continue
        return {
            "season": season,
            "from_club": _text(row.get("from_club")),
            "fee_eur": _amount(row.get("fee_eur")),
            "is_loan": bool(row.get("is_loan")) if pd.notna(row.get("is_loan")) else False,
            "free": str(row.get("fee_text", "")).strip().lower() == "free transfer",
        }
    return None


def transfermarkt_profile(pages: list[tuple[str, pd.Series]]) -> dict:
    """What the newest squad page naming him says: position, nationality,
    value, contract, the day he joined. {} when no page names him."""
    if not pages:
        return {}
    season, row = pages[0]
    return {
        "season": season,
        "club": str(row.get("_club", "")),
        "position": _text(row.get("position")),
        "nationality": _text(row.get("nationality")),
        "market_value_eur": _amount(row.get("market_value_eur")),
        "contract_until": _text(row.get("contract_until")),
        "joined_date": _text(row.get("joined_date")),
    }


def get_player_profile(player_name: str, history: Dict | None = None) -> Dict | None:
    """Career path, nationality, value and arrival fee for a player by name."""
    if history is None:
        history = build_player_history()
    career = history.get(player_name) or []

    # The record's squads are not at hand here, so a page row is his by the
    # full-name rules only ([] = no squad to settle a bare surname with).
    squads: dict[str, dict[str, list[str]]] = {}
    for club in career:
        for season in club["seasons"]:
            squads.setdefault(season, {})[club["team"]] = []
    profile = transfermarkt_profile(squad_page_rows(player_name, squads))
    if not career and not profile:
        return None
    arrival = arrival_at(
        player_name,
        career[0]["team"] if career else profile.get("club", ""),
        through=career[0]["last_season"] if career else None,
        nationality=profile.get("nationality"),
    )

    return {
        "name": player_name,
        "nationality": profile.get("nationality"),
        "market_value_eur": profile.get("market_value_eur"),
        # the season of the page the value is from: a value of years ago is not today's
        "market_value_season": profile.get("season") if profile.get("market_value_eur") else None,
        "transfer_fee_eur": (arrival or {}).get("fee_eur"),
        "career": career,
        "career_gaps": detect_career_gaps(career) if career else [],
    }


def find_ex_players(match_key: str, home_lineup: list, away_lineup: list, history: Dict = None) -> Dict:
    """Find players in a match who are facing their former team.

    Returns: {
        "home_vs_former": [
            {"player": "Dzeko", "current_team": "Inter", "former_team": "Roma",
             "seasons_at_former": ["2015-2016", ...], "matches_at_former": 65}
        ],
        "away_vs_former": [...]
    }
    """
    if history is None:
        history = build_player_history()

    parts = match_key.split(" vs ")
    if len(parts) != 2:
        return {"home_vs_former": [], "away_vs_former": []}

    home_team = parts[0].strip()
    away_team = parts[1].strip()

    # Team name aliases for matching
    ALIASES = {
        "Milan": ["AC Milan", "Milan"],
        "AC Milan": ["AC Milan", "Milan"],
        "Inter": ["Inter", "Internazionale"],
        "Roma": ["Roma", "AS Roma"],
        "AS Roma": ["Roma", "AS Roma"],
        "Verona": ["Verona", "Hellas Verona"],
        "Hellas Verona": ["Verona", "Hellas Verona"],
    }

    def _team_match(team_a: str, team_b: str) -> bool:
        aliases_a = ALIASES.get(team_a, [team_a])
        aliases_b = ALIASES.get(team_b, [team_b])
        return any(a == b for a in aliases_a for b in aliases_b)

    home_ex = []
    away_ex = []

    # Check home players who used to play for away team
    for player_name in home_lineup:
        player_history = history.get(player_name, [])
        for entry in player_history:
            if _team_match(entry["team"], away_team):
                home_ex.append(
                    {
                        "player": player_name,
                        "current_team": home_team,
                        "former_team": entry["team"],
                        "seasons_at_former": entry["seasons"],
                        "matches_at_former": entry["total_matches"],
                    }
                )
                break

    # Check away players who used to play for home team
    for player_name in away_lineup:
        player_history = history.get(player_name, [])
        for entry in player_history:
            if _team_match(entry["team"], home_team):
                away_ex.append(
                    {
                        "player": player_name,
                        "current_team": away_team,
                        "former_team": entry["team"],
                        "seasons_at_former": entry["seasons"],
                        "matches_at_former": entry["total_matches"],
                    }
                )
                break

    return {
        "home_vs_former": home_ex,
        "away_vs_former": away_ex,
        "total_ex_players": len(home_ex) + len(away_ex),
    }


def get_match_context(match_key: str) -> Dict:
    """Get full player history context for a match using confirmed lineups."""
    lineups_path = DATA_DIR / "upcoming" / "confirmed_lineups.json"
    if not lineups_path.exists():
        return {"error": "No confirmed lineups"}

    lineups = json.load(open(lineups_path))
    match_data = lineups.get("matches", {}).get(match_key, {})
    if not match_data:
        return {"error": f"No lineup for {match_key}"}

    home_lineup = match_data.get("home_lineup", [])
    away_lineup = match_data.get("away_lineup", [])

    history = build_player_history()
    ex_players = find_ex_players(match_key, home_lineup, away_lineup, history)

    return ex_players


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    history = build_player_history()
    print(f"Players with multi-team history: {len(history)}")

    # Show top movers
    for player, teams in sorted(history.items(), key=lambda x: len(x[1]), reverse=True)[:10]:
        team_str = " → ".join(f"{t['team']} ({t['last_season']})" for t in reversed(teams))
        print(f"  {player}: {team_str}")
