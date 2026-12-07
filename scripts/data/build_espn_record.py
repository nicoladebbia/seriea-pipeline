"""Build the pipeline's match tables from the ESPN archive.

    python -m scripts.data.build_espn_record            # parse what is new
    python -m scripts.data.build_espn_record --full     # re-parse every file

Reads ``data/external/espn/{scoreboards,summaries}`` (written by
``scraper/espn_archive.py``) and writes, all atomically:

    data/external/sofascore/fixtures_{season}.json      the season calendar
    data/external/sofascore/player_match_stats.parquet  one row per player who played
    data/external/sofascore/match_team_stats.parquet    ALL / 1ST / 2ND per side
    data/external/sofascore/match_incidents.parquet     goals, cards, substitutions
    data/external/sofascore/all_shots_with_xg.parquet   one row per shot, with xG
    data/external/sofascore/shotmap_stats.parquet       per-side shot aggregate
    data/external/espn/lineups.parquet                  the whole matchday squad
    data/external/espn/matches.parquet                  one row per finished match (index)
    data/external/espn/players.parquet                  one row per player: profile + career in the record
    data/parsed/match_id_mapping.parquet                ESPN event id <-> canonical match id
    data/parsed/european_matches.json                   every club's UEFA matches (fixture congestion)
    data/parsed/coppa_italia_matches.json               every club's Coppa Italia / Supercoppa matches
    data/parsed/club_calendars.json                     which club's calendar is on file per season, and when listed

and fills ``data/parsed/matches.parquet`` (NaN cells only, plus a row for any
finished match football-data.co.uk has not published yet).

The ``sofascore`` directory is where every feature loader looks for these
tables; the rows say ``source: "espn"``. ``match_id`` there is ESPN's event id
and ``data/parsed/match_id_mapping.parquet`` (``write_match_id_mapping``, at
the end of every build) joins it to the canonical ``{date}_{home}_{away}``.

Incremental by content, not by existence: the index keeps each summary file's
mtime (``source_mtime``) and a file is parsed again when it is newer than the
row it produced. ESPN keeps correcting a match for hours after the whistle and
the archive re-downloads it once; a rebuild that only asked "is this match in
the parquet" would keep the first draft forever.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import DATA_DIR, atomic_write_json, atomic_write_parquet, season_file_suffix
from config.team_names import TEAM_NAME_MAP
from scraper.espn_archive import ARCHIVE_DIR, athlete_path, read_gz, summary_path
from scripts.data import espn_record as er

log = logging.getLogger(__name__)

SOFA_DIR = DATA_DIR / "external" / "sofascore"
MATCHES_PATH = DATA_DIR / "parsed" / "matches.parquet"
INDEX_PATH = ARCHIVE_DIR / "matches.parquet"
LINEUPS_PATH = ARCHIVE_DIR / "lineups.parquet"
PLAYER_DIR_PATH = ARCHIVE_DIR / "players.parquet"
EUROPEAN_PATH = DATA_DIR / "parsed" / "european_matches.json"
COPPA_PATH = DATA_DIR / "parsed" / "coppa_italia_matches.json"
CALENDARS_PATH = DATA_DIR / "parsed" / "club_calendars.json"
CUP_LINEUPS_PATH = ARCHIVE_DIR / "cup_lineups.parquet"
MAPPING_PATH = DATA_DIR / "parsed" / "match_id_mapping.parquet"
MAPPING_COLUMNS = ["match_id", "match_date", "home_team", "away_team", "season", "league", "sofascore_id"]
# ESPN competition slug -> which congestion file the match belongs to. The
# "european" file is every international club competition: UEFA's, and FIFA's
# Club World Cup (Inter played two matches of it in December 2010).
_DOMESTIC_CUPS = ("ita.coppa_italia", "ita.super_cup")
_INTERNATIONAL = ("uefa.", "fifa.")
_LEAGUE = "ita.1"

INCH_CM = 2.54
POUND_KG = 0.45359237

# table -> (path, how match_id is typed in that table)
TABLES: dict[str, tuple[Path, type]] = {
    "players": (SOFA_DIR / "player_match_stats.parquet", int),
    "team_stats": (SOFA_DIR / "match_team_stats.parquet", int),
    "incidents": (SOFA_DIR / "match_incidents.parquet", int),
    "shots": (SOFA_DIR / "all_shots_with_xg.parquet", str),
    "lineups": (LINEUPS_PATH, int),
}
SHOTMAP_PATH = SOFA_DIR / "shotmap_stats.parquet"

# Which calendar entry survives when one pairing is listed twice (a postponed
# date and the date it was replayed on).
_STATUS_RANK = {"finished": 0, "inprogress": 1, "notstarted": 2, "postponed": 3, "canceled": 4}

# ESPN boxscore stat -> matches.parquet column stem (filled only where NaN).
# Shots, fouls, corners and cards are NOT here: football-data.co.uk counts them
# for all 22 seasons and the two feeds do not count shots the same way.
_BOX_TO_MATCHES = {
    "possessionPct": "possession",
    "saves": "saves",
    "offsides": "offsides",
    "totalTackles": "tackles",
    "interceptions": "interceptions",
    "effectiveClearance": "clearances",
    "totalCrosses": "crosses",
    "totalLongBalls": "long_balls",
    "accuratePasses": "passing_accuracy_count",
    "totalPasses": "passing_accuracy_total",
}
# matches.parquet's kickoff_time is football-data.co.uk's ``Time`` column, which
# is UK time on every imported row; a row appended here is stamped the same way.
IMPORTER_TZ = "Europe/London"
# Boxscore stats kept on the index, by side.
_INDEX_STATS = {
    "possessionPct": "possession",
    "totalShots": "shots",
    "shotsOnTarget": "shots_on_target",
    "blockedShots": "blocked_shots",
    "wonCorners": "corners",
    "foulsCommitted": "fouls",
    "offsides": "offsides",
    "saves": "saves",
    "yellowCards": "yellow_cards",
    "redCards": "red_cards",
    "totalPasses": "passes",
    "accuratePasses": "accurate_passes",
    "totalCrosses": "crosses",
    "accurateCrosses": "accurate_crosses",
    "totalLongBalls": "long_balls",
    "accurateLongBalls": "accurate_long_balls",
    "totalTackles": "tackles",
    "effectiveTackles": "tackles_won",
    "interceptions": "interceptions",
    "effectiveClearance": "clearances",
    "penaltyKickGoals": "penalty_goals",
    "penaltyKickShots": "penalty_shots",
}


# ---------------------------------------------------------------------------
# calendar
# ---------------------------------------------------------------------------


def load_calendar(root: Path | None = None) -> dict[str, list[er.EspnMatch]]:
    """Every season's fixtures from the archived scoreboards, one entry per pairing."""
    base = (root or ARCHIVE_DIR) / "scoreboards"
    calendar: dict[str, list[er.EspnMatch]] = {}
    if not base.exists():
        return calendar
    for season_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        season = season_dir.name
        by_pair: dict[tuple[str, str], er.EspnMatch] = {}
        for day_file in sorted(season_dir.glob("*.json.gz")):
            try:
                board = read_gz(day_file)
            except (OSError, ValueError) as exc:
                log.warning("unreadable scoreboard %s: %s", day_file.name, exc)
                continue
            for event in board.get("events") or []:
                match = er.match_from_event(event, season)
                if match is None or not match.home_team or not match.away_team:
                    continue
                key = (match.home_team, match.away_team)
                held = by_pair.get(key)
                if held is None or _prefer(match, held):
                    by_pair[key] = match
        calendar[season] = sorted(by_pair.values(), key=lambda m: (m.kickoff, m.event_id))
    return calendar


def _prefer(new: er.EspnMatch, held: er.EspnMatch) -> bool:
    rank_new, rank_held = _STATUS_RANK.get(new.status, 9), _STATUS_RANK.get(held.status, 9)
    if rank_new != rank_held:
        return rank_new < rank_held
    return new.kickoff > held.kickoff


def matchweeks(matches: list[er.EspnMatch]) -> dict[int, int]:
    """{event_id: matchweek} — the home side's n-th league match of the season, the
    same convention ``scraper.historical`` uses, so the two agree row for row."""
    played: dict[str, int] = defaultdict(int)
    out: dict[int, int] = {}
    for match in matches:
        if match.status in ("postponed", "canceled"):
            continue
        played[match.home_team] += 1
        played[match.away_team] += 1
        out[match.event_id] = played[match.home_team]
    return out


def write_fixtures(
    calendar: dict[str, list[er.EspnMatch]], half_times: dict[int, tuple[int, int]], out_dir: Path | None = None
) -> int:
    out_dir = out_dir or SOFA_DIR
    written = 0
    for season, matches in calendar.items():
        weeks = matchweeks(matches)
        payload = [er.fixture_payload(m, weeks.get(m.event_id), half_times.get(m.event_id)) for m in matches]
        atomic_write_json(out_dir / f"fixtures_{season_file_suffix(season)}.json", payload, indent=None)
        written += len(payload)
    return written


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def _index_row(
    match: er.EspnMatch, facts: dict[str, Any], matchweek: int | None, source_mtime: float
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_id": match.event_id,
        "season": match.season,
        "kickoff_utc": match.kickoff,
        "date": match.date,
        "home_team": match.home_team,
        "away_team": match.away_team,
        "home_score": match.home_score,
        "away_score": match.away_score,
        "matchweek": matchweek,
        "venue": facts["venue"] or match.venue,
        "city": facts["city"],
        "attendance": facts["attendance"],
        "referee": facts["referee"],
        "home_formation": facts["home_formation"],
        "away_formation": facts["away_formation"],
        "home_ht_score": facts["half_time"][0] if facts["half_time"] else None,
        "away_ht_score": facts["half_time"][1] if facts["half_time"] else None,
    }
    for side in ("home", "away"):
        stats = facts["boxscore"].get(side) or {}
        for espn_name, stem in _INDEX_STATS.items():
            row[f"{side}_{stem}"] = stats.get(espn_name)
    row["source_mtime"] = source_mtime
    return row


def pending_events(
    calendar: dict[str, list[er.EspnMatch]], index: pd.DataFrame | None, full: bool, root: Path | None = None
) -> list[tuple[er.EspnMatch, Path, float]]:
    """Finished matches whose summary file is new or newer than the row it produced."""
    known: dict[int, float] = {}
    if index is not None and not index.empty and not full:
        known = dict(zip(index["event_id"].astype(int), index["source_mtime"].astype(float), strict=True))
    out = []
    for matches in calendar.values():
        for match in matches:
            if match.status != "finished":
                continue
            path = summary_path(match.season, str(match.event_id), root)
            if not path.exists():
                continue
            mtime = path.stat().st_mtime
            if match.event_id in known and mtime <= known[match.event_id]:
                continue
            out.append((match, path, mtime))
    return out


def parse_events(
    pending: list[tuple[er.EspnMatch, Path, float]], weeks: dict[int, int]
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in TABLES}
    index_rows: list[dict[str, Any]] = []
    for n, (match, path, mtime) in enumerate(pending, 1):
        try:
            summary = read_gz(path)
        except (OSError, ValueError) as exc:
            log.warning("unreadable summary %s: %s", path.name, exc)
            continue
        parsed = er.parse_summary(summary, match)
        for name in TABLES:
            rows[name].extend(parsed[name])
        index_rows.append(_index_row(match, parsed["facts"], weeks.get(match.event_id), mtime))
        if n % 500 == 0:
            log.info("parsed %d / %d summaries", n, len(pending))
    return rows, index_rows


def _merge(path: Path, new_rows: list[dict[str, Any]], replaced: set[int], id_type: type) -> pd.DataFrame:
    """Existing rows minus the re-parsed matches' ESPN rows, plus the new rows."""
    new = pd.DataFrame(new_rows)
    if path.exists():
        old = pd.read_parquet(path)
        if replaced and not old.empty:
            ids = {id_type(i) for i in replaced}
            is_espn = old["source"].astype(object) == er.SOURCE if "source" in old else False
            old = old[~(old["match_id"].isin(ids) & is_espn)]
        if old.empty and not new.empty:
            # Nothing of the old file survives: its columns must not either
            # (a column the parser no longer writes would live on as all-NaN).
            return new
        frame = pd.concat([old, new], ignore_index=True) if not new.empty else old
    else:
        frame = new
    return frame


def _usual_group(positions: pd.Series) -> Any:
    """The group started in most often, oldest start first; a tie goes to the most recent start."""
    counts = positions.value_counts()
    tied = set(counts.index[counts == counts.iloc[0]])
    return next(group for group in reversed(positions.tolist()) if group in tied)


def fill_positions(players: pd.DataFrame, lineups: pd.DataFrame) -> None:
    """A substitute is listed as "SUB": give him the group he starts in elsewhere.

    The mode over the player's own starts (ties broken by the most recent); a
    player who never started anywhere keeps None.
    """
    starts = lineups[(lineups["role"] == "starter") & lineups["position"].notna()]
    if starts.empty:
        return
    usual = starts.sort_values("date", kind="stable").groupby("player_id")["position"].agg(_usual_group)
    for frame in (players, lineups):
        if frame.empty or "position" not in frame:
            continue
        missing = frame["position"].isna()
        frame.loc[missing, "position"] = frame.loc[missing, "player_id"].map(usual)


# ---------------------------------------------------------------------------
# expected goals and the aggregates that depend on it
# ---------------------------------------------------------------------------


def apply_xg(shots: pd.DataFrame, team_stats: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Fill ``xg`` on the shots, then roll it up per side, per half and per player."""
    from scripts.models import shot_xg

    if shots.empty:
        return shots
    espn = shots["source"].astype(object) == er.SOURCE
    scored = shot_xg.assign(shots[espn])
    if scored is None:
        log.warning("shot xG model unavailable: xg columns left empty")
        return shots
    shots.loc[espn, "xg"] = scored
    shots.loc[espn, "xg_predicted"] = scored

    sx = shots[espn & shots["xg"].notna()].copy()
    sx["mid"] = sx["match_id"].astype(int)
    per_side = sx.groupby(["mid", "is_home"])["xg"].sum()
    per_half = sx.groupby(["mid", "is_home", "period"])["xg"].sum()
    has_shots = set(sx["mid"])
    if not team_stats.empty:
        t_espn = team_stats["source"].astype(object) == er.SOURCE
        keys = list(zip(team_stats["match_id"].astype(int), team_stats["is_home"].astype(bool), strict=True))
        period_no = team_stats["period"].map({"1ST": 1, "2ND": 2})
        values = []
        for (mid, is_home), period, number in zip(keys, team_stats["period"], period_no, strict=True):
            if period == "ALL":
                values.append(per_side.get((mid, is_home)))
            elif pd.notna(number):
                values.append(per_half.get((mid, is_home, int(number))))
            else:
                values.append(None)
        xg_col = pd.Series(values, index=team_stats.index, dtype="float64")
        # A side with shots on record and none of them carrying xG stays NaN; a
        # side that took no shot at all has an xG of zero.
        took_none = xg_col.isna() & team_stats["match_id"].astype(int).isin(has_shots)
        xg_col[took_none] = 0.0
        team_stats.loc[t_espn, "xg"] = xg_col[t_espn].round(4)
    if not players.empty:
        p_espn = players["source"].astype(object) == er.SOURCE
        per_player = sx[sx["player_id"].notna()].groupby(["mid", "player_id"])["xg"].sum()
        keys_p = list(zip(players["match_id"].astype(int), players["player_id"], strict=True))
        player_xg = pd.Series([per_player.get(k) for k in keys_p], index=players.index, dtype="float64")
        no_shot = (
            player_xg.isna() & players["match_id"].astype(int).isin(has_shots) & (players["total_shots"].fillna(0) == 0)
        )
        player_xg[no_shot] = 0.0
        players.loc[p_espn, "xg"] = player_xg[p_espn].round(4)
        # xA: the xG of the shots a player set up (0 when he was on the pitch and set up none).
        assisted = sx[sx["assist_player_id"].notna()]
        per_assist = assisted.groupby(["mid", assisted["assist_player_id"].astype("int64")])["xg"].sum()
        player_xa = pd.Series([per_assist.get(k) for k in keys_p], index=players.index, dtype="float64")
        player_xa[player_xa.isna() & players["match_id"].astype(int).isin(has_shots)] = 0.0
        players.loc[p_espn, "xa"] = player_xa[p_espn].round(4)
    return shots


def shotmap_stats(shots: pd.DataFrame, calendar: dict[str, list[er.EspnMatch]]) -> pd.DataFrame:
    """Two rows per match aggregated from the shot rows (the FotMob adapter owns the shape)."""
    from scraper.fotmob import shotmap_stats_rows

    by_id = {m.event_id: m for matches in calendar.values() for m in matches}
    rows: list[dict[str, Any]] = []
    espn = shots[shots["source"].astype(object) == er.SOURCE]
    for match_id, group in espn.groupby(espn["match_id"].astype(int)):
        match = by_id.get(int(match_id))
        if match is None:
            continue
        # astype(object) first: on a float column where(..., None) keeps NaN.
        boxed = group.astype(object)
        records = boxed.mask(group.isna(), None).to_dict("records")
        for row in shotmap_stats_rows(records, match):  # type: ignore[arg-type]
            row["source"] = er.SOURCE
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# matches outside the league (fixture congestion)
# ---------------------------------------------------------------------------


def _club_calendars(root: Path | None = None, season: str | None = None) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """(season, ESPN team id, payload) of every archived club calendar that can
    be read; of one season when ``season`` is given."""
    base = (root or ARCHIVE_DIR) / "schedules"
    if not base.exists():
        return
    for file in sorted(base.glob(f"{season or '*'}/*.json.gz")):
        try:
            payload = read_gz(file)
        except (OSError, ValueError) as exc:
            log.warning("unreadable schedule %s: %s", file.name, exc)
            continue
        yield file.parent.name, file.name.split(".")[0], payload


def _calendar_club(team_id: str, payload: dict[str, Any]) -> str | None:
    """The club a calendar file is of: the payload's own team, else the side of
    one of its matches that carries the file's team id."""
    from config.team_names import normalize_team

    name = (payload.get("team") or {}).get("displayName")
    if not name:
        for event in payload.get("events") or []:
            for side in ((event.get("competitions") or [{}])[0].get("competitors")) or []:
                team = side.get("team") or {}
                if str(team.get("id") or "") == team_id and team.get("displayName"):
                    name = team["displayName"]
                    break
            if name:
                break
    return normalize_team(str(name)) if name else None


def calendar_coverage(root: Path | None = None) -> dict[str, dict[str, str | None]]:
    """{season: {club: when its calendar was listed}} for every calendar on file.

    The cup files alone cannot say this: a club with no row there either
    played no cup match or has no calendar archived, and the congestion
    columns must be blank for the second and 0 for the first.
    """
    out: dict[str, dict[str, str | None]] = {}
    for season, team_id, payload in _club_calendars(root):
        club = _calendar_club(team_id, payload)
        if club is None:
            log.warning("club calendar %s/%s names no club: not counted as on file", season, team_id)
            continue
        fetched = (payload.get("_archive") or {}).get("fetched_at")
        out.setdefault(season, {})[club] = str(fetched) if fetched else None
    return out


def _played(competition: dict[str, Any]) -> bool | None:
    """True for a match that was played, False for one that is to be played on
    its listed day (scheduled, or under way), None for neither: a postponed,
    cancelled or abandoned match is no match of that day."""
    status = ((competition.get("status") or {}).get("type")) or {}
    if status.get("completed"):
        return True
    state = status.get("state")
    if state == "in" or (state == "pre" and status.get("name") == "STATUS_SCHEDULED"):
        return False
    return None


def club_matches(season: str, root: Path | None = None) -> dict[str, dict[str, Any]]:
    """{club: {"listed": when its calendar was fetched, "matches": [{"ts", "competition", "played"}, ...]}}:
    each club's competitive matches of ``season``, every competition, played
    and still to play, oldest first.

    The truth as of ``listed`` and no later (a tie drawn since is not in it): a
    caller that asks "when does this club play before Saturday" must look at
    how old the listing is. The league, the domestic cups and the international
    competitions count, the same matches the frame's congestion columns count;
    a pre-season tour or a one-off trophy does not.
    """
    out: dict[str, dict[str, Any]] = {}
    for _season, team_id, payload in _club_calendars(root, season):
        club = _calendar_club(team_id, payload)
        if club is None:
            continue
        matches: list[dict[str, Any]] = []
        for event in payload.get("events") or []:
            league = event.get("league") or {}
            slug = str(league.get("slug") or "")
            played = _played((event.get("competitions") or [{}])[0])
            competitive = slug == _LEAGUE or slug in _DOMESTIC_CUPS or slug.startswith(_INTERNATIONAL)
            if not competitive or played is None:
                continue
            try:
                kickoff = pd.Timestamp(str(event.get("date")))
                kickoff = kickoff.tz_localize("UTC") if kickoff.tzinfo is None else kickoff.tz_convert("UTC")
            except (ValueError, TypeError):
                continue
            if pd.isna(kickoff):
                continue
            matches.append({
                "ts": kickoff.timestamp(),
                "competition": str(league.get("shortName") or league.get("name") or slug),
                "played": played,
            })
        fetched = (payload.get("_archive") or {}).get("fetched_at")
        out[club] = {
            "listed": str(fetched) if fetched else None,
            "matches": sorted(matches, key=lambda m: m["ts"]),
        }
    return out


def cup_matches(root: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """{"european": [...], "coppa": [...]} from the archived club calendars.

    One row per match (a tie between two Serie A clubs is listed in both
    clubs' files and kept once, the played copy when the two disagree), with
    canonical team names, the date in Italy, the calendar's season and
    ``played``. A match still to play is a row: the fixture row served on
    Thursday for Sunday's league match is trained, once played, with
    Wednesday's Champions League night in it. A postponed or cancelled tie is
    not. League matches and friendlies are not rows: the league is already the
    frame the features are built on, and a friendly is not a fixture a squad
    is rotated for.
    """
    from config.team_names import normalize_team

    seen: dict[str, dict[str, Any]] = {}
    kinds: dict[str, str] = {}
    for season, _team_id, payload in _club_calendars(root):
        for event in payload.get("events") or []:
            slug = str((event.get("league") or {}).get("slug") or "")
            kind = "european" if slug.startswith(_INTERNATIONAL) else "coppa" if slug in _DOMESTIC_CUPS else None
            event_id = str(event.get("id") or "")
            if kind is None or not event_id:
                continue
            comp = (event.get("competitions") or [{}])[0]
            played = _played(comp)
            if played is None or (event_id in seen and (seen[event_id]["played"] or not played)):
                continue
            sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
            home, away = sides.get("home"), sides.get("away")
            try:
                kickoff = pd.Timestamp(str(event.get("date"))).tz_convert(er.ROME)
            except (ValueError, TypeError):
                continue
            if not home or not away:
                continue
            seen[event_id] = {
                "event_id": event_id,
                "date": kickoff.date().isoformat(),
                "home_team": normalize_team((home.get("team") or {}).get("displayName") or ""),
                "away_team": normalize_team((away.get("team") or {}).get("displayName") or ""),
                "competition": slug,
                "season": season,
                "played": played,
                "source": er.SOURCE,
            }
            kinds[event_id] = kind
    out: dict[str, list[dict[str, Any]]] = {"european": [], "coppa": []}
    for event_id, row in sorted(seen.items(), key=lambda kv: (kv[1]["date"], kv[0])):
        out[kinds[event_id]].append(row)
    return out


def _write_if_changed(path: Path, rows: list[dict[str, Any]]) -> None:
    """The served fixture rows are built again when a cup file is newer than
    they are, so a file is rewritten only when its matches changed."""
    try:
        if json.loads(path.read_text()) == rows:
            return
    except (OSError, ValueError):
        pass
    atomic_write_json(path, rows, indent=None)


def write_cup_matches(root: Path | None = None) -> dict[str, int]:
    """Write the two congestion files and the list of calendars they were read
    from; an empty archive leaves existing files alone."""
    rows = cup_matches(root)
    if rows["european"]:
        _write_if_changed(EUROPEAN_PATH, rows["european"])
    if rows["coppa"]:
        _write_if_changed(COPPA_PATH, rows["coppa"])
    coverage = calendar_coverage(root)
    if coverage:
        atomic_write_json(CALENDARS_PATH, {"seasons": coverage}, indent=None)
    return {kind: len(items) for kind, items in rows.items()}


# ---------------------------------------------------------------------------
# team sheets outside the league (who played the cup tie before a league match)
# ---------------------------------------------------------------------------

CUP_LINEUP_COLUMNS = [
    "match_id",
    "season",
    "date",
    "kickoff_utc",
    "competition",
    "team",
    "opponent",
    "is_home",
    "formation",
    "player_id",
    "player_name",
    "shirt_number",
    "role",
    "position",
    "position_detail",
    "minutes",
    "source_mtime",
]


def _cup_match(summary: dict[str, Any]) -> tuple[er.EspnMatch, str] | None:
    """(the match, its competition's slug) of a summary outside the league,
    read from the summary's own header; None when it names no two sides."""
    from datetime import UTC, datetime

    from config.team_names import normalize_team

    header = summary.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    home, away = sides.get("home"), sides.get("away")
    archive = summary.get("_archive") or {}
    event_id = er._int(header.get("id") or archive.get("event_id"))
    try:
        kickoff = datetime.fromisoformat(str(comp.get("date")).replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None
    if not home or not away or event_id is None:
        return None
    match = er.EspnMatch(
        event_id=event_id,
        season=str(archive.get("season") or ""),
        kickoff=kickoff,
        home_team=normalize_team((home.get("team") or {}).get("displayName") or ""),
        away_team=normalize_team((away.get("team") or {}).get("displayName") or ""),
        home_espn_id=str((home.get("team") or {}).get("id") or ""),
        away_espn_id=str((away.get("team") or {}).get("id") or ""),
        home_score=er._int(home.get("score")),
        away_score=er._int(away.get("score")),
        status="finished",
        venue=None,
    )
    slug = str(archive.get("slug") or (header.get("league") or {}).get("slug") or "")
    return match, slug


def cup_lineup_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per man per squad of a match outside the league: who started,
    who was on the bench, for how long he played. ``minutes`` is 0 for a man
    who did not come on and blank where the feed names no substitution for a
    man who did. A side the feed lists with fewer than eleven starters has no
    rows: half a sheet read as a whole one says nine men were rested."""
    found = _cup_match(summary)
    if found is None:
        return []
    match, slug = found
    played, sheets = er.squad_rows(summary, match)
    minutes = {(row["team"], row["player_id"]): row["minutes"] for row in played}
    starters: dict[str, int] = defaultdict(int)
    for row in sheets:
        starters[row["team"]] += row["role"] == "starter"
    out = []
    for row in sheets:
        if starters[row["team"]] < er.ELEVEN or row["player_id"] is None:
            continue
        key = (row["team"], row["player_id"])
        out.append(
            {
                "match_id": row["match_id"],
                "season": row["season"],
                "date": row["date"],
                "kickoff_utc": match.kickoff,
                "competition": slug,
                "team": row["team"],
                "opponent": match.away_team if row["is_home"] else match.home_team,
                "is_home": row["is_home"],
                "formation": row["formation"],
                "player_id": row["player_id"],
                "player_name": row["player_name"],
                "shirt_number": row["shirt_number"],
                "role": row["role"],
                "position": row["position"],
                "position_detail": row["position_detail"],
                "minutes": minutes[key] if key in minutes else 0,
            }
        )
    return out


def write_cup_lineups(root: Path | None = None, out_path: Path | None = None, full: bool = False) -> dict[str, int]:
    """``cup_lineups.parquet`` from the summaries under ``cups/``: only a file
    newer than the rows it produced is parsed (``source_mtime``)."""
    base = (root or ARCHIVE_DIR) / "cups"
    out_path = out_path or CUP_LINEUPS_PATH
    held = None
    if out_path.exists() and not full:
        try:
            held = pd.read_parquet(out_path)
        except (OSError, ValueError) as exc:
            log.warning("cup line-ups: %s is unreadable (%s): every summary is parsed again", out_path.name, exc)
    known: dict[int, float] = {}
    if held is not None and len(held):
        newest = held.groupby("match_id")["source_mtime"].max()
        known = dict(zip(newest.index.astype("int64").tolist(), newest.astype(float).tolist()))
    stats = {"summaries": 0, "parsed_now": 0, "no_sheet": 0}
    fresh: list[dict[str, Any]] = []
    replaced: set[int] = set()
    for file in sorted(base.glob("*/*.json.gz")) if base.exists() else []:
        stats["summaries"] += 1
        mtime = file.stat().st_mtime
        event_id = er._int(file.name.split(".")[0])
        if event_id is not None and event_id in known and mtime <= known[event_id]:
            continue
        try:
            rows = cup_lineup_rows(read_gz(file))
        except (OSError, ValueError) as exc:
            log.warning("unreadable cup summary %s: %s", file.name, exc)
            continue
        stats["parsed_now"] += 1
        if not rows:
            stats["no_sheet"] += 1
            # a marker row, so that a summary with no sheet is not parsed at every run
            rows = [dict.fromkeys(CUP_LINEUP_COLUMNS) | {"match_id": event_id}] if event_id is not None else []
        for row in rows:
            row["source_mtime"] = mtime
        if event_id is not None:
            replaced.add(event_id)
        fresh.extend(rows)
    if not stats["parsed_now"]:
        return stats | {"rows": int(held["player_id"].notna().sum()) if held is not None else 0}
    table = pd.DataFrame(fresh, columns=CUP_LINEUP_COLUMNS)
    if held is not None and len(held):
        table = pd.concat([held[~held["match_id"].isin(replaced)], table], ignore_index=True)
    table["kickoff_utc"] = pd.to_datetime(table["kickoff_utc"], utc=True)
    for col in ("player_id", "shirt_number", "minutes"):
        table[col] = pd.to_numeric(table[col], errors="coerce")
    table["is_home"] = table["is_home"].astype("boolean")
    table = table.sort_values(["kickoff_utc", "match_id", "team"], kind="stable").reset_index(drop=True)
    atomic_write_parquet(out_path, table)
    return stats | {"rows": int(table["player_id"].notna().sum())}


# ---------------------------------------------------------------------------
# player directory
# ---------------------------------------------------------------------------


def _profile(player_id: int, root: Path | None = None) -> dict[str, Any]:
    """Birth date, height, weight, country and listed position from the athlete file."""
    path = athlete_path(player_id, root)
    empty: dict[str, Any] = {
        "date_of_birth": None,
        "height_cm": None,
        "weight_kg": None,
        "citizenship": None,
        "listed_position": None,
        "has_profile": False,
    }
    if not path.exists():
        return empty
    try:
        raw = read_gz(path)
    except (OSError, ValueError):
        return empty
    if (raw.get("_archive") or {}).get("missing"):
        return empty
    born = str(raw.get("dateOfBirth") or "")[:10] or None
    height, weight = raw.get("height"), raw.get("weight")
    return {
        "date_of_birth": born,
        # ESPN writes 0 for "not recorded"
        "height_cm": round(float(height) * INCH_CM, 1) if height else None,
        "weight_kg": round(float(weight) * POUND_KG, 1) if weight else None,
        "citizenship": raw.get("citizenship") or None,
        "listed_position": er.position_group(((raw.get("position") or {}).get("abbreviation")) or ""),
        "has_profile": True,
    }


def player_directory(players: pd.DataFrame, lineups: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """One row per player: who he is and what the record holds of him."""
    if lineups.empty:
        return pd.DataFrame()
    squads = lineups.sort_values("date").groupby("player_id")
    out = squads.agg(
        player_name=("player_name", "last"),
        first_date=("date", "first"),
        last_date=("date", "last"),
        last_team=("team", "last"),
        clubs=("team", "nunique"),
        squads=("match_id", "nunique"),
    )
    if not players.empty:
        played = players[players["source"].astype(object) == er.SOURCE]
        sums = {
            "appearances": ("match_id", "nunique"),
            "starts": ("is_starter", "sum"),
            "minutes": ("minutes", "sum"),
            "goals": ("goals", "sum"),
            "assists": ("assists", "sum"),
            "shots": ("total_shots", "sum"),
            "shots_on_target": ("shots_on_target", "sum"),
            "yellow_cards": ("yellow_cards", "sum"),
            "red_cards": ("red_cards", "sum"),
        }
        career = played.groupby("player_id").agg(**sums)
        for col in ("xg", "xa"):
            if col in played:
                # min_count=1: a player with no xG on record at all stays NaN, never 0
                career[col] = pd.to_numeric(played[col], errors="coerce").groupby(played["player_id"]).sum(min_count=1)
        usual = (
            played.dropna(subset=["position"]).groupby("player_id")["position"].agg(lambda s: s.value_counts().index[0])
        )
        out = out.join(career, how="left").join(usual.rename("position"), how="left")
    profiles = pd.DataFrame([{"player_id": int(pid), **_profile(int(pid), root)} for pid in out.index])
    out = out.reset_index().merge(profiles, on="player_id", how="left")
    if "position" in out:
        out["position"] = out["position"].fillna(out["listed_position"])
    return out.sort_values("player_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# ground truth
# ---------------------------------------------------------------------------


def update_matches(index: pd.DataFrame, shots_ready: bool, path: Path | None = None) -> dict[str, Any]:
    """Fill ``matches.parquet`` from the index: NaN cells only, new rows for unpublished matches.

    A row this module appended itself (``data_source`` "espn") has no other
    owner, so it follows the index: every cell ESPN supplies is set to what the
    index says now, and a corrected summary corrects the row like it corrects
    the tables. A cell the index has nothing for is left as it is. Both kinds
    of write are counted in ``filled_cells``.

    The one thing taken back is this module's own mistake: the zeros of a
    boxscore ESPN served and did not fill in (``_clear_unrecorded``, counted
    in ``cleared_cells`` when there were any).

    xG follows the index on EVERY row. It has one owner whatever wrote the
    row: the shot model's number for the shots on record, and that model is
    fitted again whenever the shots of its training seasons change and when a
    season joins them (``shot_xg.assign``); the shots, the team table and the
    index all take the new number at the next build. Filled once and kept, the
    table's xG was an earlier fit's on 5,442 of the 5,454 rows that have one
    (2026-12-06: mean 1.40 a home side where the record says 1.47, mean
    difference 0.13 a side) and the present fit's on the eight matches
    appended since, so the rolling xG the models read (``features/base.py``)
    was one model's when trained and, a match at a time, another's when
    served. A side the index has no xG for keeps what it has.

    A match with no row is appended only when both club names are canonical
    (a value of ``TEAM_NAME_MAP``). An unknown spelling is not a new match, it
    is a known match under a name the normaliser has never seen: ESPN's "Chievo
    Verona" added 27 duplicate fixtures next to football-data's "Chievo" rows
    on 2026-12-04. Such rows are counted in ``unmatched`` and named in
    ``unknown_teams`` so the spelling gets added to ``config/team_names.py``.
    """
    path = path or MATCHES_PATH
    report: dict[str, Any] = {"filled_cells": 0, "new_rows": 0, "unmatched": 0}
    if index.empty or not path.exists():
        return report
    matches = pd.read_parquet(path)
    key_cols = ["season", "home_team", "away_team"]
    lookup = {tuple(k): i for i, k in zip(matches.index, matches[key_cols].itertuples(index=False), strict=True)}
    canonical = set(TEAM_NAME_MAP.values())
    unknown: set[str] = set()
    new_rows: list[dict[str, Any]] = []
    cleared = 0
    for row in index.itertuples(index=False):
        key = (row.season, row.home_team, row.away_team)
        pos = lookup.get(key)
        if pos is None:
            strangers = {str(t) for t in (row.home_team, row.away_team) if t not in canonical}
            if strangers:
                unknown |= strangers
                report["unmatched"] += 1
                continue
            new_rows.append(_new_match_row(row, matches.columns))
            continue
        cleared += _clear_unrecorded(matches, pos, row)
        if "data_source" in matches.columns and matches.at[pos, "data_source"] == er.SOURCE:
            for col, value in _espn_cells(row).items():
                report["filled_cells"] += _fill(matches, pos, col, value, overwrite=True)
            continue
        for side in ("home", "away"):
            for stem in _BOX_TO_MATCHES.values():
                col = f"{side}_{stem}"
                src = {"passing_accuracy_count": "accurate_passes", "passing_accuracy_total": "passes"}.get(stem, stem)
                report["filled_cells"] += _fill(matches, pos, col, getattr(row, f"{side}_{src}", None))
            accuracy = _share(getattr(row, f"{side}_accurate_passes", None), getattr(row, f"{side}_passes", None))
            report["filled_cells"] += _fill(matches, pos, f"{side}_passing_accuracy", accuracy)
            report["filled_cells"] += _fill(matches, pos, f"{side}_formation", getattr(row, f"{side}_formation"))
            if shots_ready:
                report["filled_cells"] += _fill(
                    matches, pos, f"{side}_xg", getattr(row, f"{side}_xg", None), overwrite=True
                )
        report["filled_cells"] += _fill(matches, pos, "attendance", row.attendance)
        report["filled_cells"] += _fill(matches, pos, "referee", row.referee)
    if new_rows:
        matches = pd.concat([matches, pd.DataFrame(new_rows)], ignore_index=True)
        matches = matches.sort_values(["match_date", "match_id"]).reset_index(drop=True)
        report["new_rows"] = len(new_rows)
    if cleared:
        report["cleared_cells"] = cleared
        log.info("%d cell(s) of %s emptied: zeros of a boxscore ESPN did not fill in", cleared, path.name)
    if unknown:
        report["unknown_teams"] = sorted(unknown)
        log.error(
            "%d ESPN match(es) NOT added to %s: club name(s) %s are not canonical. Add the spelling to "
            "config/team_names.py and rebuild with --full.",
            report["unmatched"],
            path.name,
            sorted(unknown),
        )
    matches["result"] = match_results(matches)
    atomic_write_parquet(path, matches)
    return report


def match_results(matches: pd.DataFrame) -> pd.Series:
    """ "H" / "D" / "A" from each row's final score; None where there is no
    score (an unplayed match is not a draw).

    The column is part of the table's contract: the prediction grader
    (``feedback_analyzer.match_predictions_to_results``: Track Record,
    Analytics, the learning loop), the component ledger and the shadow-log
    settlement all read it. The rebuilt record had no such column, so from
    2026-12 every one of them graded nothing and said nothing: the grader's
    read failed on the missing column and came back as "no archived prediction
    joined a result". It is derived here, for every row, on every write."""
    home = pd.to_numeric(matches["home_score"], errors="coerce")
    away = pd.to_numeric(matches["away_score"], errors="coerce")
    result = pd.Series(None, index=matches.index, dtype="object")
    played = home.notna() & away.notna()
    result[played & (home > away)] = "H"
    result[played & (home == away)] = "D"
    result[played & (home < away)] = "A"
    return result


def _fill(frame: pd.DataFrame, pos: Any, col: str, value: Any, overwrite: bool = False) -> int:
    """Write ``value`` into an empty cell; with ``overwrite``, into any cell that holds something else.

    1 when the cell was written. Nothing is ever written from an empty value:
    a cell is filled or corrected, never erased.
    """
    if col not in frame.columns or value is None or (isinstance(value, float) and pd.isna(value)):
        return 0
    current = frame.at[pos, col]
    if current is not None and not (isinstance(current, float) and pd.isna(current)) and current != "":
        if not overwrite or current == value:
            return 0
    if frame[col].dtype != object and isinstance(value, str):
        return 0
    frame.at[pos, col] = value
    return 1


def _empty(value: Any) -> bool:
    return value is None or bool(pd.isna(value))


def _clear_unrecorded(matches: pd.DataFrame, pos: Any, row: Any) -> int:
    """Empty the zeros a boxscore ESPN served and did not fill in left in a row; cells emptied.

    Until 2026-12 such a boxscore was read as a measurement and filled in here:
    possession 0, tackles 0, passes 0 on 195 sides of 99 rows, which every
    rolling mean then read. A side cannot have had no possession: where the
    row says 0 and the index has no boxscore for that side, the zeros in the
    columns this module fills (``_BOX_TO_MATCHES``) are that boxscore's, and
    they are emptied. A real zero (no offside in a match whose boxscore is on
    record) is never touched.
    """
    cleared = 0
    for side in ("home", "away"):
        possession = f"{side}_possession"
        if possession not in matches.columns or not _empty(getattr(row, possession, None)):
            continue
        held = matches.at[pos, possession]
        if _empty(held) or held != 0:
            continue
        for stem in _BOX_TO_MATCHES.values():
            col = f"{side}_{stem}"
            if col in matches.columns and not _empty(matches.at[pos, col]) and matches.at[pos, col] == 0:
                matches.at[pos, col] = None
                cleared += 1
    return cleared


def _share(part: Any, whole: Any) -> float | None:
    """``part`` as a percentage of ``whole``, one decimal; None when either is missing or the whole is 0."""
    if not whole or part is None or pd.isna(whole) or pd.isna(part):
        return None
    return round(100.0 * float(part) / float(whole), 1)


def _new_match_row(row: Any, columns: pd.Index) -> dict[str, Any]:
    """A finished match football-data.co.uk has not published yet, in the importer's schema."""
    out: dict[str, Any] = {c: None for c in columns}
    out.update(_espn_cells(row))
    return {k: v for k, v in out.items() if k in columns}


def _espn_cells(row: Any) -> dict[str, Any]:
    """Every matches.parquet cell an index row supplies, under the importer's column names."""
    from scraper.historical import TEAM_VENUES

    out: dict[str, Any] = {
        "match_id": f"{row.date}_{row.home_team}_{row.away_team}",
        "season": row.season,
        "league": "serie_a",
        "league_name": "Serie A",
        "match_date": pd.Timestamp(row.date),
        "kickoff_time": pd.Timestamp(row.kickoff_utc).tz_convert(IMPORTER_TZ).strftime("%H:%M"),
        "matchweek": row.matchweek,
        "home_team": row.home_team,
        "away_team": row.away_team,
        "home_score": row.home_score,
        "away_score": row.away_score,
        "venue": TEAM_VENUES.get(row.home_team) or row.venue,
        "attendance": row.attendance,
        "referee": row.referee,
        "home_formation": row.home_formation,
        "away_formation": row.away_formation,
        "home_ht_score": row.home_ht_score,
        "away_ht_score": row.away_ht_score,
        "data_source": er.SOURCE,
    }
    for side in ("home", "away"):
        shots, on_target = getattr(row, f"{side}_shots"), getattr(row, f"{side}_shots_on_target")
        out[f"{side}_shots_on_target_total"] = shots
        out[f"{side}_shots_on_target_count"] = on_target
        out[f"{side}_shots_on_target"] = _share(on_target, shots)
        passes, accurate = getattr(row, f"{side}_passes", None), getattr(row, f"{side}_accurate_passes", None)
        out[f"{side}_passing_accuracy_total"] = passes
        out[f"{side}_passing_accuracy_count"] = accurate
        out[f"{side}_passing_accuracy"] = _share(accurate, passes)
        for stem in (
            "fouls",
            "corners",
            "yellow_cards",
            "red_cards",
            "possession",
            "saves",
            "offsides",
            "tackles",
            "interceptions",
            "clearances",
            "crosses",
            "long_balls",
        ):
            out[f"{side}_{stem}"] = getattr(row, f"{side}_{stem}", None)
        out[f"{side}_xg"] = getattr(row, f"{side}_xg", None)
    return out


# ---------------------------------------------------------------------------
# event id <-> canonical match id
# ---------------------------------------------------------------------------


def write_match_id_mapping(
    calendar: dict[str, list[er.EspnMatch]], matches_path: Path | None = None, out_path: Path | None = None
) -> dict[str, int]:
    """One row per ``matches.parquet`` row with the ESPN event id of the same match.

    Every table this module writes is keyed on ESPN's event id; every feature
    is keyed on the canonical ``{date}_{home}_{away}``. This file is the only
    join between the two (shot-level xG, first-half splits, the goal timeline
    all inner-join on it), so a match missing here has shots and incidents on
    disk that no feature ever reads.

    The event id sits in the column the readers already select,
    ``sofascore_id``, as text. The join is ``(season, home, away)``, the key
    ``update_matches`` uses: a pairing is played once a season and the two
    feeds do not always agree on the day (football-data.co.uk has Roma v Inter
    on 2012-02-04, ESPN on the 5th).

    Until 2026-12-05 a separate script built this file from the fixture JSONs
    and only the weekly job ran it. The copy on disk predated the archive's
    extension back to 2010-11: nothing before 2020-21 was mapped, and 64
    shot-quality columns (eight of them inputs of each O/U model) were blank
    for the ten seasons of shots lying next to it.

    Written only when it differs from the file on disk. Returns the row count,
    how many carry an event id, and how many finished matches of the calendar
    have no row to carry theirs (``update_matches`` names the reason).
    """
    matches_path = matches_path or MATCHES_PATH
    out_path = out_path or MAPPING_PATH
    report = {"rows": 0, "with_event_id": 0, "finished_without_row": 0}
    if not matches_path.exists():
        return report
    matches = pd.read_parquet(matches_path, columns=["match_id", "match_date", "home_team", "away_team", "season"])
    event_ids = {
        (season, m.home_team, m.away_team): str(m.event_id) for season, entries in calendar.items() for m in entries
    }
    keys = list(zip(matches["season"].astype(str), matches["home_team"], matches["away_team"], strict=True))
    mapping = matches.copy()
    mapping["match_date"] = pd.to_datetime(mapping["match_date"], errors="coerce")
    mapping["season"] = mapping["season"].astype(str)
    mapping["league"] = "serie_a"
    mapping["sofascore_id"] = pd.Series([event_ids.get(k) for k in keys], index=mapping.index, dtype=object)
    mapping = mapping[MAPPING_COLUMNS].reset_index(drop=True)

    held = set(keys)
    report["rows"] = int(len(mapping))
    report["with_event_id"] = int(mapping["sofascore_id"].notna().sum())
    report["finished_without_row"] = sum(
        1
        for season, entries in calendar.items()
        for m in entries
        if m.status == "finished" and (season, m.home_team, m.away_team) not in held
    )
    if out_path.exists():
        try:
            on_disk = pd.read_parquet(out_path)
        except (OSError, ValueError):
            on_disk = None
        if on_disk is not None and list(on_disk.columns) == MAPPING_COLUMNS and on_disk.equals(mapping):
            return report
    atomic_write_parquet(out_path, mapping)
    return report


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def _stored_index(full: bool) -> pd.DataFrame | None:
    """The index on disk, None when there is none. A full build starts over an index it cannot read."""
    if not INDEX_PATH.exists():
        return None
    try:
        return pd.read_parquet(INDEX_PATH)
    except (OSError, ValueError) as exc:
        if not full:
            raise
        log.warning("index %s is unreadable (%s): the full build starts it over", INDEX_PATH, exc)
        return None


def build(full: bool = False, root: Path | None = None) -> dict[str, Any]:
    calendar = load_calendar(root)
    if not calendar:
        log.warning("no ESPN scoreboards under %s", (root or ARCHIVE_DIR))
        return {"seasons": 0}
    weeks: dict[int, int] = {}
    for matches in calendar.values():
        weeks.update(matchweeks(matches))

    index = _stored_index(full)
    pending = pending_events(calendar, index, full, root)
    rows, index_rows = parse_events(pending, weeks)
    # Only what was actually parsed is replaced. A summary that could not be
    # read is skipped by ``parse_events``: its rows from an earlier reading stay
    # in the tables and in the index until a readable file replaces them.
    replaced = {int(row["event_id"]) for row in index_rows}

    frames = {name: _merge(path, rows[name], replaced, id_type) for name, (path, id_type) in TABLES.items()}
    new_index = pd.DataFrame(index_rows)
    kept = None
    if index is not None and not index.empty:
        if full:
            # a full build starts the index over, except for a match it could not read this time
            unread = {m.event_id for m, _, _ in pending} - replaced
            kept = index[index["event_id"].isin(unread)] if unread else None
        else:
            kept = index[~index["event_id"].isin(replaced)]
    if kept is not None:
        index = pd.concat([kept, new_index], ignore_index=True) if not new_index.empty else kept
    else:
        index = new_index

    if replaced:
        # The summary does not say which round a match belongs to; the calendar
        # does. Stamped on every row of every table that has the column, on
        # every run: a postponement renumbers the rounds after it. Until
        # 2026-12-04 the column was all None and the dashboard's standings
        # died on int(NaN) taking the current matchweek from it.
        for frame in frames.values():
            if not frame.empty and "round" in frame.columns and "match_id" in frame.columns:
                frame["round"] = pd.to_numeric(frame["match_id"], errors="coerce").map(weeks).astype("Int64")
        fill_positions(frames["players"], frames["lineups"])
        frames["shots"] = apply_xg(frames["shots"], frames["team_stats"], frames["players"])
        shots_ready = bool(frames["shots"]["xg"].notna().any()) if not frames["shots"].empty else False
        if shots_ready and not index.empty:
            team_stats = frames["team_stats"]
            # ESPN's own rows only, like ``_merge`` and ``apply_xg``: another feed's row under the same id
            # would make the lookup return two values
            all_rows = team_stats[(team_stats["period"] == "ALL") & (team_stats["source"].astype(object) == er.SOURCE)]
            xg = all_rows.set_index([all_rows["match_id"].astype(int), all_rows["is_home"].astype(bool)])["xg"]
            index["home_xg"] = [xg.get((int(e), True)) for e in index["event_id"]]
            index["away_xg"] = [xg.get((int(e), False)) for e in index["event_id"]]
        for name, (path, _) in TABLES.items():
            if not frames[name].empty:
                atomic_write_parquet(path, frames[name])
        aggregates = shotmap_stats(frames["shots"], calendar)
        if not aggregates.empty:
            atomic_write_parquet(SHOTMAP_PATH, aggregates)
        index = index.sort_values(["kickoff_utc", "event_id"]).reset_index(drop=True)
        atomic_write_parquet(INDEX_PATH, index)
    else:
        shots_ready = bool("home_xg" in index.columns and index["home_xg"].notna().any()) if not index.empty else False

    half_times = {}
    if not index.empty:
        ht = index.dropna(subset=["home_ht_score", "away_ht_score"])
        half_times = {
            int(e): (int(h), int(a))
            for e, h, a in zip(ht["event_id"], ht["home_ht_score"], ht["away_ht_score"], strict=True)
        }
    directory = player_directory(frames["players"], frames["lineups"], root)
    if not directory.empty:
        atomic_write_parquet(PLAYER_DIR_PATH, directory)
    cups = write_cup_matches(root)
    cup_sheets = write_cup_lineups(root, full=full)
    fixtures = write_fixtures(calendar, half_times)
    ground_truth = update_matches(index, shots_ready) if not index.empty else {}
    id_mapping = write_match_id_mapping(calendar)

    report = {
        "seasons": len(calendar),
        "fixtures": fixtures,
        "finished": sum(1 for ms in calendar.values() for m in ms if m.status == "finished"),
        "parsed_now": len(replaced),
        "rows": {name: int(len(frame)) for name, frame in frames.items()},
        "cup_matches": cups,
        "cup_lineups": cup_sheets,
        "players_known": int(len(directory)),
        "players_with_profile": int(directory["has_profile"].sum()) if not directory.empty else 0,
        "matches_parquet": ground_truth,
        "id_mapping": id_mapping,
    }
    log.info("ESPN record: %s", json.dumps(report))
    return report


@contextlib.contextmanager
def refresh_lock(root: Path | None = None) -> Iterator[None]:
    """One refresh of the record at a time, across processes.

    Three scheduled jobs call ``refresh`` (the morning and evening run, the
    weekly data job, the settlement ingest after every final whistle) and
    launchd starts them independently: on 2026-12-05 two of them fetched,
    parsed and wrote the same tables in the same second. The second caller
    waits here, then finds nothing new to fetch and nothing new to parse.
    """
    import fcntl

    lock_path = (root or ARCHIVE_DIR) / ".refresh.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def refresh(season: str | None = None, root: Path | None = None, client: Any = None) -> dict[str, Any]:
    """The daily ingest, one run at a time (``refresh_lock``)."""
    with refresh_lock(root):
        return _refresh(season, root, client)


def _refresh(season: str | None, root: Path | None, client: Any) -> dict[str, Any]:
    """The daily ingest: fetch what ESPN published since the last run, rebuild.

    One call brings the current season up to date end to end: scoreboards and
    the summaries of newly finished matches, every club's all-competition
    calendar, the tables (only the new matches are parsed), and the profile of
    any player seen for the first time. It is what ``run_matchday_update``
    runs for Serie A.

    A refused or unreachable ESPN stops the FETCH, never the build: whatever
    is already on disk is parsed, and ``fetch_error`` names what went wrong so
    the caller can tell "nothing new" from "could not look".
    """
    from config.settings import get_current_season
    from scraper import espn_archive as ea

    season = season or get_current_season()
    client = client or ea.EspnClient()
    out: dict[str, Any] = {"source": "espn", "season": season, "fetch_error": None}
    try:
        out["archive"] = ea.archive_season(client, season, root=root)
        out["schedules"] = ea.archive_schedules(client, [season], root=root)
        # who played the cup tie, the European night or the friendly before the next league match
        out["cup_summaries"] = ea.archive_cup_summaries(client, [season], root=root)
    except (ea.EspnRefused, ea.EspnUnavailable) as exc:
        out["fetch_error"] = f"{type(exc).__name__}: {exc}"
        log.warning("ESPN fetch stopped (%s): building from what is on disk", out["fetch_error"])

    report = build(root=root)
    out["new_matches"] = int(report.get("parsed_now", 0) or 0)
    table = report.get("matches_parquet") or {}
    out["matches_added"] = int(table.get("new_rows", 0) or 0)
    # cells of the match table written or emptied in rows that were already there (a correction, the xG of
    # a shot model fitted again): the frame is built from the table and is behind it, new match or not
    out["cells_changed"] = int(table.get("filled_cells", 0) or 0) + int(table.get("cleared_cells", 0) or 0)
    if out["fetch_error"] is None:
        try:
            out["athletes"] = ea.archive_athletes(client, ea._roster_player_ids(root), root=root)
        except (ea.EspnRefused, ea.EspnUnavailable) as exc:
            out["fetch_error"] = f"{type(exc).__name__}: {exc}"
            log.warning("ESPN athlete profiles stopped (%s)", out["fetch_error"])
        else:
            if out["athletes"]["fetched"]:
                # a new player's birth date and height reach the directory now,
                # not on the next run (nothing is pending: this is a re-read)
                report = build(root=root)
    out["record"] = report
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--full", action="store_true", help="re-parse every summary file")
    parser.add_argument(
        "--refresh", action="store_true", help="fetch the current season from ESPN first (the daily ingest)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.refresh:
        out = refresh()
        return 0 if out["record"].get("seasons") and not out["fetch_error"] else 1
    # A build by hand waits for a scheduled refresh too: both write the same tables.
    with refresh_lock():
        report = build(full=args.full)
    return 0 if report.get("seasons") else 1


if __name__ == "__main__":
    raise SystemExit(main())
