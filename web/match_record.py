"""What a page and the chat advisor both say about the match record.

``web/app.py`` imports ``web/advisor.py`` (its blueprint), so the advisor cannot
call a page's code. Until 2026-12-05 it had readers of its own instead: FBref,
Sofascore-era and Understat files that had not existed since the rebuild, each
inside a broad ``except``, so a player question came back as "not found" or as
a table of dashes and zeros beside another man's market value.

The builders here take the record's rows and return what is shown. Each caller
reads its own tables (the dashboard through its cache, the advisor through
``web.advisor._record_table``) and hands the frames in, so a number on a page
and the same number in a chat answer come out of one function.

Two rules hold for everything in this file:

- a count the record does not hold is None, never 0;
- a number with no source since the 2026-12 rebuild (a match rating, key
  passes, tackles, duels, touches, passes, dribbles, big chances) is in no
  payload.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

# The counts the record holds for every player-match (player_match_stats).
PLAYER_COUNTS = (
    "goals",
    "assists",
    "total_shots",
    "shots_on_target",
    "fouls",
    "was_fouled",
    "offsides",
    "yellow_cards",
    "red_cards",
)
KEEPER_COUNTS = ("saves", "goals_conceded")
PER_90 = (
    ("goals", "goals"),
    ("xg", "xg"),
    ("xa", "xa"),
    ("shots", "total_shots"),
    ("shots_on_target", "shots_on_target"),
)
KEEPER_PER_90 = (("saves", "saves"), ("goals_conceded", "goals_conceded"))
POSITION_WORDS = {"G": "Goalkeeper", "D": "Defender", "M": "Midfielder", "F": "Forward"}
POSITION_ORDER = {"G": 0, "D": 1, "M": 2, "F": 3}
# What the player table counts for each man in one match.
MATCH_PLAYER_COUNTS = (
    "goals",
    "assists",
    "total_shots",
    "shots_on_target",
    "fouls",
    "was_fouled",
    "offsides",
    "saves",
    "yellow_cards",
    "red_cards",
    "own_goals",
)
# The columns a player table must carry before a man can be looked for in it.
PLAYER_KEY_COLUMNS = frozenset({"team", "player_name", "player_id", "season", "date"})


def whole(value) -> int | None:
    """A count as an int, None when the record does not hold it (never 0)."""
    return None if value is None or pd.isna(value) else int(round(float(value)))


def decimal(value, digits: int = 2) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value), digits)


def season_sum(rows, column: str, digits: int | None):
    """The total of one counted column of a man's match rows; None when the
    record does not carry the column or holds no value for him (a stat nobody
    measured is blank, never 0)."""
    if column not in rows.columns:
        return None
    values = pd.to_numeric(rows[column], errors="coerce").dropna()
    if values.empty:
        return None
    total = float(values.sum())
    return int(round(total)) if digits is None else round(total, digits)


def player_age(pm: dict):
    """Age from ``player_metadata.json``, derived live from date of birth.

    The stored ``age`` int is only correct on the day the metadata file was
    written — that is what left every bio a birthday stale while the file sat
    unregenerated from 2026-02-17 to 2026-08-26. Derive from ``date_of_birth``
    whenever it is present and fall back to the stored int only for records
    that predate it.
    """
    dob = (pm or {}).get("date_of_birth")
    if dob:
        try:
            born = datetime.strptime(str(dob)[:10], "%Y-%m-%d").date()
        except (ValueError, TypeError):
            return pm.get("age")
        today = datetime.now(UTC).date()
        return today.year - born.year - ((today.month, today.day) < (born.month, born.day))
    return (pm or {}).get("age")


# --- one player ---------------------------------------------------------------


def match_log_entry(row) -> dict:
    """One row of the record's player table as a match-log line. A count the
    record does not hold for him that day is None, never 0."""
    entry = {
        "date": str(row.get("date", ""))[:10],
        "season": str(row.get("season", "")),
        "team": str(row.get("team", "")),
        "opponent": str(row.get("opponent", "")),
        "is_home": bool(row.get("is_home", False)),
        "is_starter": bool(row.get("is_starter", False)),
        "minutes": whole(row.get("minutes")),
        "xg": decimal(row.get("xg")),
        "xa": decimal(row.get("xa")),
        "home_team": str(row.get("home_team", "")),
        "away_team": str(row.get("away_team", "")),
        "home_score": whole(row.get("home_score")),
        "away_score": whole(row.get("away_score")),
    }
    for column in PLAYER_COUNTS + KEEPER_COUNTS:
        entry[column] = whole(row.get(column))
    return entry


def player_totals(rows, keeper: bool) -> dict:
    """One man's match rows added up: appearances, minutes, every count the
    record holds and what they come to per ninety minutes.

    A stat the record holds no value of for him is None. A per-90 rate divides
    by the minutes of the matches that CARRY the stat (shot locations, and so
    xG, start in 2012-13: a career that began in 2010 has matches without one)
    and needs ninety of them."""
    minutes = pd.to_numeric(rows["minutes"], errors="coerce").fillna(0)
    totals: dict = {
        "matches": int(rows["match_id"].nunique()),
        "starts": int(rows["is_starter"].fillna(False).astype(bool).sum()),
        "minutes": int(minutes.sum()),
    }
    for column in PLAYER_COUNTS + (KEEPER_COUNTS if keeper else ()):
        totals[column] = season_sum(rows, column, digits=None)
    for column in ("xg", "xa"):
        totals[column] = season_sum(rows, column, digits=2)
    for name, column in PER_90 + (KEEPER_PER_90 if keeper else ()):
        values = pd.to_numeric(rows[column], errors="coerce") if column in rows.columns else minutes * float("nan")
        played = float(minutes[values.notna()].sum())
        totals[f"{name}_per_90"] = round(float(values.sum()) * 90 / played, 2) if played >= 90 else None
    totals["xg_matches"] = int(rows["xg"].notna().sum()) if "xg" in rows.columns else 0
    if keeper:
        conceded = (
            pd.to_numeric(rows["goals_conceded"], errors="coerce")
            if "goals_conceded" in rows.columns
            else minutes * float("nan")
        )
        totals["clean_sheets"] = int(((conceded == 0) & (minutes >= 60)).sum()) if conceded.notna().any() else None
    return totals


def player_payload(
    record: pd.DataFrame,
    team: str,
    name: str,
    season_now: str,
    *,
    directory: dict,
    transfermarkt: Path,
    season: str = "",
    club: str = "",
) -> dict:
    """One player: profile, season totals, match log, career, market value.

    ``record`` is the match record's player table (one row per player-match);
    ``directory`` the ESPN player directory by id (``player_metadata.json``);
    ``transfermarkt`` the folder of dated squad and transfer pages. The player
    is his id in the record, found by club and name; his season, log and career
    then follow him across clubs.

    ``record`` in the payload says which of "ok", "no_player" (the table holds
    no match of his at this club) and "unreadable" (no table, or one without
    the columns a man is found by) happened: an empty answer does not say that
    by itself. ``transfermarkt`` says the same of the squad pages: "ok" (one
    names him), "no_listing" (every page of his seasons was read and none
    does) or "unreadable" (none names him and one of them could not be read).
    With no arrival found, ``transfermarkt_arrival: "unreadable"`` says a
    transfer page could not be read; without the key, no arrival means none on
    file.

    ``season`` (and ``club``) swap the log for that season's full one (the
    page's career drill-down).
    """
    from config.team_names import normalize_team
    from scripts.analysis import player_history
    from scripts.betting.picks import _match_player

    pname = name
    result: dict = {
        "player": {"name": pname, "team": team},
        "current_season": season_now,
        "record": "unreadable",
        "transfermarkt": "unreadable",
        "season_stats": {},
        "match_log": [],
        "career": {},
        "career_history": [],
        "career_gaps": [],
        "market_value_history": [],
    }
    profile = result["player"]

    # --- The match record: who he is, and everything he did on a pitch ---
    mine = pd.DataFrame()
    if not record.empty and PLAYER_KEY_COLUMNS <= set(record.columns):
        result["record"] = "no_player"
        at_club = record[record["team"] == team]
        listed = _match_player(pname, list(dict.fromkeys(at_club["player_name"].astype(str))))
        if listed is not None:
            his = at_club[at_club["player_name"].astype(str) == listed].sort_values("date")
            mine = record[record["player_id"] == his["player_id"].iloc[-1]].sort_values("date", ascending=False)
            pname = profile["name"] = listed
            result["record"] = "ok"

    # {season: {club: the record's squad}} for every season and club he played
    # in: what a Transfermarkt squad page is checked against.
    squads: dict[str, dict[str, list[str]]] = {season_now: {team: []}}
    keeper = False
    if not mine.empty:
        seasons = mine["season"].astype(str)
        positions = mine["position"].dropna().astype(str) if "position" in mine.columns else pd.Series(dtype=str)
        code = positions.mode().iloc[0].upper() if len(positions) else ""
        keeper = code.startswith("G")
        profile["is_gk"] = keeper
        if code[:1] in POSITION_WORDS:
            profile["position"] = POSITION_WORDS[code[:1]]
        number = whole(mine.iloc[0].get("shirt_number"))
        if number:
            profile["number"] = number

        last_season = seasons.max()
        result["season_stats"] = {"season": last_season, **player_totals(mine[seasons == last_season], keeper)}
        result["match_log"] = [match_log_entry(row) for _, row in mine.head(40).iterrows()]
        result["career"] = {
            **player_totals(mine, keeper),
            "first_season": seasons.min(),
            "last_season": last_season,
            "recent": player_totals(mine.head(10), keeper),
        }

        clubs = player_history.career_from_rows(mine)
        if clubs:
            # The page is reached through any club he played for; the header
            # names the one he is at (Josep Martinez opened from Genoa's page
            # stood under Genoa beside Inter's value and Inter's fee).
            profile["team"] = clubs[0]["team"]
        for club_entry in clubs:
            there = mine[mine["team"] == club_entry["team"]]
            club_entry["by_season"] = [
                {"season": played, **player_totals(there[there["season"].astype(str) == played], keeper)}
                for played in sorted(club_entry["seasons"], reverse=True)
            ]
        result["career_history"] = clubs
        result["career_gaps"] = player_history.detect_career_gaps(clubs, sorted(set(record["season"].astype(str))))

        squads = {}
        his_clubs = record[record["team"].isin([club_entry["team"] for club_entry in clubs])]
        for (played, club_name), names in his_clubs.groupby([his_clubs["season"].astype(str), "team"])["player_name"]:
            if any(played in club_entry["seasons"] for club_entry in clubs if club_entry["team"] == club_name):
                squads.setdefault(str(played), {})[str(club_name)] = list(dict.fromkeys(names.astype(str)))

        if season:
            chosen = mine[seasons == season]
            if club:
                chosen = chosen[chosen["team"] == (normalize_team(club) or club)]
            result["match_log"] = [match_log_entry(row) for _, row in chosen.iterrows()]

        # Age, nationality and height: the ESPN player directory, by his id.
        about = directory.get(str(int(mine["player_id"].iloc[0])), {})
        if about:
            profile["age"] = player_age(about)
            if about.get("nationality"):
                profile["nationality"] = about["nationality"]
            if about.get("height"):
                profile["height"] = about["height"]

    # --- Transfermarkt's dated pages: value by season, contract, arrival ---
    try:
        pages = player_history.squad_page_rows(pname, squads, transfermarkt)
        listing = player_history.transfermarkt_profile(pages)
        history = player_history.market_value_history(pages)
    except Exception as e:  # noqa: BLE001 - the payload stands without the Transfermarkt block, and says so
        log.warning("player %s: Transfermarkt squad pages unreadable: %s", pname, e)
        return result
    result["market_value_history"] = history
    result["transfermarkt"] = "ok" if listing else "no_listing"
    if not listing and player_history.unreadable_pages("market_values", transfermarkt, seasons=set(squads)):
        # the join skips a page it cannot read: "no page names him" is not known
        result["transfermarkt"] = "unreadable"
        return result
    if listing:
        if listing.get("market_value_eur"):
            profile["market_value_eur"] = listing["market_value_eur"]
            profile["market_value_season"] = listing.get("season")
        if listing.get("nationality") and not profile.get("nationality"):
            profile["nationality"] = listing["nationality"]
        if listing.get("position") and not keeper:
            profile["position"] = listing["position"]
        # A contract on a page of seasons ago is history, not his contract.
        if listing.get("season") == season_now:
            for field in ("contract_until", "joined_date"):
                if listing.get(field):
                    profile[field] = listing[field]

    # His arrival is bounded by his own flag (the squad page's), so it is looked
    # for only once those pages were read. A transfer page that cannot be read
    # leaves the value above standing and says so under its own key.
    latest = result["career_history"][0] if result["career_history"] else None
    club_now = latest["team"] if latest else team
    through = latest["last_season"] if latest else None
    try:
        arrival = player_history.arrival_at(
            pname,
            club_now,
            transfermarkt,
            through=through,
            nationality=listing.get("nationality") if listing else None,
        )
        unread = [] if arrival else player_history.unreadable_pages("transfers", transfermarkt, through=through)
    except Exception as e:  # noqa: BLE001 - the same: the payload stands, and says which part is missing
        log.warning("player %s: Transfermarkt transfer pages unreadable: %s", pname, e)
        arrival, unread = None, [str(e)]
    if arrival:
        profile["arrival"] = {**arrival, "club": club_now}
    elif unread:
        result["transfermarkt_arrival"] = "unreadable"
    return result


# --- one match ----------------------------------------------------------------


def match_players(rows: pd.DataFrame) -> dict:
    """Both sides' players of one match with what the record counts for each:
    starters first (keeper to forwards), then the men who came on. ``rows`` is
    the player table's rows for the match. A count the record does not hold for
    a man (an outfield player's saves; the minutes of 33 substitutes of 2010 to
    2021) is None, not 0."""
    result: dict = {"home": [], "away": []}
    for _, row in rows.iterrows():
        man = {
            "name": str(row.get("player_name") or ""),
            "player_id": whole(row.get("player_id")),
            "position": str(row.get("position") or ""),
            "position_detail": str(row.get("position_detail") or ""),
            "shirt_number": whole(row.get("shirt_number")),
            "is_starter": bool(row.get("is_starter", False)),
            "minutes": whole(row.get("minutes")),
            "xg": decimal(row.get("xg")),
            "xa": decimal(row.get("xa")),
        }
        for name in MATCH_PLAYER_COUNTS:
            man[name] = whole(row.get(name))
        result["home" if bool(row.get("is_home", False)) else "away"].append(man)
    for side in ("home", "away"):
        result[side].sort(
            key=lambda man: (
                not man["is_starter"],
                POSITION_ORDER.get(man["position"], 9) if man["is_starter"] else 0,
                -(man["minutes"] or 0),
                man["shirt_number"] or 99,
            )
        )
    return result


def match_events(incidents: pd.DataFrame) -> dict:
    """Goals, cards and substitutions of one match, in order, from the record's
    incident rows for it.

    A goal's ``is_home`` is the side it counted for (an own goal is the
    beneficiary's: measured on 400 matches with one, 395 add up to the score
    that way). A substitution's ``player_out`` is the man going off.
    """

    def text(value) -> str:
        return "" if value is None or pd.isna(value) else str(value)

    goals, cards, subs = [], [], []
    for _, row in incidents.iterrows():
        kind = text(row.get("incident_type"))
        event = {
            "minute": whole(row.get("minute")) or 0,
            "added_time": whole(row.get("added_time")) or 0,
            "is_home": bool(row.get("is_home", False)),
        }
        if kind == "goal":
            goals.append(
                {
                    **event,
                    "player": text(row.get("player_name")),
                    "type": text(row.get("goal_type")) or "regular",
                    "assist": text(row.get("assist_player")),
                }
            )
        elif kind == "card":
            cards.append(
                {
                    **event,
                    "player": text(row.get("player_name")),
                    "card_type": text(row.get("card_type")) or text(row.get("incident_class")) or "yellow",
                }
            )
        elif kind == "substitution":
            subs.append(
                {**event, "player_out": text(row.get("player_name")), "player_in": text(row.get("player_in_name"))}
            )

    def clock(event: dict) -> tuple[int, int]:
        return event["minute"], event["added_time"]

    return {
        "goals": sorted(goals, key=clock),
        "cards": sorted(cards, key=clock),
        "substitutions": sorted(subs, key=clock),
    }
