"""ESPN match archive: every Serie A match kept as one raw JSON file on disk.

ESPN's unauthenticated site API (``site.api.espn.com``) answers a plain HTTP
client with no key, no cookie and no challenge, and one ``summary`` request per
match carries the whole record: the 27-stat team boxscore, both squads with
formation / starters / substitutions / 14 per-player stats, the key events
(goals, cards, substitutions) with their minute, and the Opta text commentary
whose shot plays carry pitch coordinates (from 2012-13 on). Measured 2026-12-04
(shot coordinates re-measured on the built table 2026-12-06: 379 of 380 matches
of 2012-13 carry them):

    season     boxscore  roster stats  commentary  shot coordinates
    2006-07    no        no            no          no        (rosters + key events only)
    2010-11    yes       yes           yes         no        (untyped commentary)
    2012-13 →  yes       yes           yes         yes

This module only DOWNLOADS. It is deliberately dumb: raw payload in, gzip file
out, no parsing — so a parser bug never costs a re-download, and the files are
the durable record the parquets are rebuilt from (``scripts/data/build_espn_record``).

Layout under ``data/external/espn/``::

    scoreboards/{season}/{yyyymmdd}.json.gz   one per calendar day ESPN lists
    summaries/{season}/{event_id}.json.gz     one per finished match
    athletes/{player_id}.json.gz              one per player: birth date, height, weight, country
    schedules/{season}/{team_id}.json.gz      one per club per season: every match in EVERY competition
    cups/{season}/{event_id}.json.gz          one per finished match OUTSIDE the league (cups, Europe, friendlies)

Etiquette, because this is somebody else's server: one request at a time, a
fixed pause between requests, and a 403 / 429 ends the run on the spot (a retry
after a refusal is a vote for a ban — the Sofascore history in CLAUDE.md is what
that costs). Server errors and timeouts are retried a few times with a growing
pause, then the run stops.

Usage::

    python -m scraper.espn_archive                      # current season, incremental
    python -m scraper.espn_archive --from 2010-2011     # backfill every season since
    python -m scraper.espn_archive --season 2019-2020   # one season
    python -m scraper.espn_archive --athletes           # profiles of every player in lineups.parquet
    python -m scraper.espn_archive --schedules --from 2010-2011   # all-competition club calendars
    python -m scraper.espn_archive --cups --from 2010-2011        # the team sheets of the matches in them
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import time
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from config.settings import DATA_DIR, get_current_season, unique_tmp_path

log = logging.getLogger(__name__)

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"
# The athlete record lives on the core API (specimen 2026-12-04, Yann Sommer
# 93197: dateOfBirth, height in inches, weight in pounds, citizenship, position).
CORE_URL = "https://sports.core.api.espn.com/v2/sports/soccer/leagues"
LEAGUE_SLUGS = {"serie_a": "ita.1"}
ARCHIVE_DIR = DATA_DIR / "external" / "espn"

# First season whose summary carries a boxscore and per-player stats.
FIRST_SEASON = "2010-2011"

REQUEST_INTERVAL_S = 0.75
TIMEOUT_S = 30
RETRY_PAUSES_S = (5, 20, 60)
# Media and editorial blocks: large, not data, never read.
DROPPED_KEYS = ("news", "videos", "article", "broadcasts")
# A summary fetched this soon after kickoff may still be filling in (stats,
# officials); it is fetched once more on a later run.
SETTLE_HOURS = 12
# A cached future day is re-listed after this long (kickoff times move).
FUTURE_DAY_TTL_H = 24
# The season being played: a club's all-competition calendar is re-listed
# after this long (cup draws and European fixtures are added as they are made).
SCHEDULE_TTL_H = 24


class EspnRefused(RuntimeError):
    """ESPN answered 403 / 429: stop the run, do not retry."""


class EspnUnavailable(RuntimeError):
    """ESPN kept failing (5xx / timeouts) after the retries."""


def _season_start_year(season: str) -> int:
    return int(season.split("-")[0])


def seasons_between(first: str, last: str) -> list[str]:
    a, b = _season_start_year(first), _season_start_year(last)
    return [f"{y}-{y + 1}" for y in range(a, b + 1)]


def scoreboard_path(season: str, day: str, root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "scoreboards" / season / f"{day}.json.gz"


def summary_path(season: str, event_id: str, root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "summaries" / season / f"{event_id}.json.gz"


def schedule_path(season: str, team_id: int | str, root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "schedules" / season / f"{team_id}.json.gz"


def cup_summary_path(season: str, event_id: str, root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "cups" / season / f"{event_id}.json.gz"


def athlete_path(player_id: int | str, root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "athletes" / f"{player_id}.json.gz"


def read_gz(path: Path) -> dict[str, Any]:
    """The payload saved at ``path``.

    A file that cannot be read back raises OSError or ValueError, whatever is
    wrong with it. A gzip cut short raises EOFError and one with damaged bytes
    zlib.error, which are neither: both leave here as ``gzip.BadGzipFile`` (an
    OSError, like a file that is no gzip at all), so the one handler every
    caller has covers them and a damaged file is fetched or skipped like any
    other unreadable one instead of stopping the run.
    """
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
    except (EOFError, zlib.error) as exc:
        raise gzip.BadGzipFile(f"damaged gzip {path}: {exc}") from exc
    return data


def write_gz(path: Path, payload: dict[str, Any]) -> None:
    """Atomic gzip-JSON write: a crash never leaves a half file that parses as 'cached'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class EspnClient:
    """One polite session: fixed spacing, bounded retries, refusal ends the run."""

    def __init__(self, interval_s: float = REQUEST_INTERVAL_S, session: requests.Session | None = None) -> None:
        self.interval_s = interval_s
        self.session = session or requests.Session()
        self._last = 0.0
        self.requests_made = 0

    def _pause(self) -> None:
        wait = self.interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)

    def get(self, path: str, params: dict[str, str], base: str = BASE_URL) -> dict[str, Any] | None:
        """JSON for one endpoint; None when ESPN says the resource does not exist."""
        url = f"{base}/{path}"
        last_error = ""
        for pause in (0, *RETRY_PAUSES_S):
            if pause:
                log.warning("ESPN %s: %s; retrying in %ds", path, last_error, pause)
                time.sleep(pause)
            self._pause()
            self._last = time.monotonic()
            self.requests_made += 1
            try:
                resp = self.session.get(url, params=params, timeout=TIMEOUT_S)
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:80]}"
                continue
            if resp.status_code == 200:
                try:
                    data: dict[str, Any] = resp.json()
                except ValueError:
                    last_error = "200 with a non-JSON body"
                    continue
                return data
            if resp.status_code in (403, 429):
                raise EspnRefused(f"HTTP {resp.status_code} on {path} {params}")
            if resp.status_code in (400, 404):
                log.info("ESPN %s %s: HTTP %d", path, params, resp.status_code)
                return None
            last_error = f"HTTP {resp.status_code}"
        raise EspnUnavailable(f"{path} {params}: {last_error}")


def _event_completed(event: dict[str, Any]) -> bool:
    return bool(((event.get("status") or {}).get("type") or {}).get("completed"))


def _event_kickoff(event: dict[str, Any]) -> datetime | None:
    raw = event.get("date")
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None


def season_calendar(client: EspnClient, season: str, league: str = "serie_a") -> list[str]:
    """Every day ESPN lists for the season, as ``yyyymmdd``.

    Any in-season day returns the whole season's calendar; mid-October is always
    in season.
    """
    probe = f"{_season_start_year(season)}1015"
    board = client.get(f"{LEAGUE_SLUGS[league]}/scoreboard", {"dates": probe})
    if not board:
        return []
    leagues = board.get("leagues") or [{}]
    days = []
    for entry in leagues[0].get("calendar") or []:
        text = entry if isinstance(entry, str) else str((entry or {}).get("startDate") or "")
        if len(text) >= 10:
            days.append(text[:10].replace("-", ""))
    return sorted(set(days))


def _day_needs_fetch(path: Path, day: str, now: datetime) -> bool:
    """A cached day is final once every match on it has finished."""
    if not path.exists():
        return True
    try:
        cached = read_gz(path)
    except (OSError, ValueError):
        return True
    events = cached.get("events") or []
    if events and all(_event_completed(e) for e in events):
        return False
    day_date = datetime.strptime(day, "%Y%m%d").replace(tzinfo=UTC).date()
    fetched_raw = (cached.get("_archive") or {}).get("fetched_at")
    try:
        fetched = datetime.fromisoformat(fetched_raw) if fetched_raw else None
    except ValueError:
        fetched = None
    if day_date > now.date():
        return fetched is None or (now - fetched) > timedelta(hours=FUTURE_DAY_TTL_H)
    if not events:
        # An empty past day: keep it once it has been seen after the day ended.
        return fetched is None or fetched.date() <= day_date
    return True


def _summary_needs_fetch(path: Path, kickoff: datetime | None, now: datetime | None = None) -> bool:
    """A saved summary is fetched once more: its copy was taken inside the settle window, and the window is over.

    Both halves are needed. Asking only when the copy was taken re-downloads the
    match on every run inside the window, each time stamping it inside the
    window again: a run every two hours fetched it four times.
    """
    if not path.exists():
        return True
    if kickoff is None:
        return False
    try:
        fetched_raw = (read_gz(path).get("_archive") or {}).get("fetched_at")
        fetched = datetime.fromisoformat(fetched_raw) if fetched_raw else None
    except (OSError, ValueError):
        return True
    settle = timedelta(hours=SETTLE_HOURS)
    now = now or datetime.now(UTC)
    return fetched is not None and (fetched - kickoff) < settle and (now - kickoff) >= settle


def archive_season(
    client: EspnClient, season: str, league: str = "serie_a", root: Path | None = None, now: datetime | None = None
) -> dict[str, int]:
    """Bring one season's files up to date. Returns counts for the run report."""
    now = now or datetime.now(UTC)
    slug = LEAGUE_SLUGS[league]
    stats = {"days": 0, "days_fetched": 0, "matches_finished": 0, "summaries_fetched": 0, "summaries_missing": 0}
    days = season_calendar(client, season, league)
    if not days:
        log.warning("ESPN lists no calendar for %s", season)
        return stats
    stats["days"] = len(days)
    for day in days:
        board_file = scoreboard_path(season, day, root)
        if _day_needs_fetch(board_file, day, now):
            board = client.get(f"{slug}/scoreboard", {"dates": day})
            if board is None:
                continue
            board["_archive"] = {"fetched_at": now.isoformat(), "season": season, "day": day}
            write_gz(board_file, board)
            stats["days_fetched"] += 1
        else:
            board = read_gz(board_file)
        for event in board.get("events") or []:
            if not _event_completed(event):
                continue
            stats["matches_finished"] += 1
            event_id = str(event.get("id"))
            target = summary_path(season, event_id, root)
            if not _summary_needs_fetch(target, _event_kickoff(event), now):
                continue
            summary = client.get(f"{slug}/summary", {"event": event_id})
            if summary is None:
                stats["summaries_missing"] += 1
                continue
            for key in DROPPED_KEYS:
                summary.pop(key, None)
            summary["_archive"] = {"fetched_at": datetime.now(UTC).isoformat(), "season": season, "event_id": event_id}
            write_gz(target, summary)
            stats["summaries_fetched"] += 1
    return stats


def archive(
    seasons: list[str], league: str = "serie_a", root: Path | None = None, interval_s: float = REQUEST_INTERVAL_S
) -> dict[str, dict[str, int]]:
    """Archive the given seasons, newest first (the training window fills first)."""
    client = EspnClient(interval_s=interval_s)
    report: dict[str, dict[str, int]] = {}
    for season in sorted(seasons, reverse=True):
        started = time.monotonic()
        report[season] = archive_season(client, season, league, root)
        log.info(
            "ESPN archive %s: %s (%.0fs, %d requests so far)",
            season,
            report[season],
            time.monotonic() - started,
            client.requests_made,
        )
    return report


def archive_athletes(
    client: EspnClient, player_ids: list[int], league: str = "serie_a", root: Path | None = None
) -> dict[str, int]:
    """One profile file per player not yet on disk.

    A profile is fetched once and never again: what it is kept for (birth
    date, height, country) does not change. A player ESPN has no record for
    gets a marker file (``_archive.missing``) so he is not asked for on every
    run.
    """
    slug = LEAGUE_SLUGS[league]
    stats = {"players": len(player_ids), "fetched": 0, "missing": 0}
    for player_id in sorted(set(player_ids)):
        target = athlete_path(player_id, root)
        if target.exists():
            continue
        stamp = {"fetched_at": datetime.now(UTC).isoformat(), "player_id": int(player_id)}
        profile = client.get(f"{slug}/athletes/{player_id}", {}, base=CORE_URL)
        if profile is None:
            write_gz(target, {"_archive": {**stamp, "missing": True}})
            stats["missing"] += 1
            continue
        profile["_archive"] = stamp
        write_gz(target, profile)
        stats["fetched"] += 1
        if stats["fetched"] % 500 == 0:
            log.info("ESPN athletes: %d fetched (%d requests so far)", stats["fetched"], client.requests_made)
    return stats


def season_team_ids(season: str, root: Path | None = None) -> list[str]:
    """ESPN team ids of the clubs in a season, from the archived league scoreboards."""
    base = (root or ARCHIVE_DIR) / "scoreboards" / season
    ids: set[str] = set()
    if not base.exists():
        return []
    for day_file in sorted(base.glob("*.json.gz")):
        try:
            board = read_gz(day_file)
        except (OSError, ValueError):
            continue
        for event in board.get("events") or []:
            for side in ((event.get("competitions") or [{}])[0].get("competitors")) or []:
                team_id = str((side.get("team") or {}).get("id") or "")
                if team_id:
                    ids.add(team_id)
    return sorted(ids)


def _schedule_needs_fetch(path: Path, season: str, now: datetime) -> bool:
    """A finished season's calendar is final; the current one is re-listed daily."""
    if not path.exists():
        return True
    if season != get_current_season():
        return False
    try:
        archive = read_gz(path).get("_archive") or {}
        fetched = datetime.fromisoformat(str(archive.get("fetched_at")))
    except (OSError, ValueError, TypeError):
        return True
    if not archive.get("fixtures"):
        return True  # listed before the matches still to play were asked for
    return (now - fetched) > timedelta(hours=SCHEDULE_TTL_H)


def archive_schedules(
    client: EspnClient, seasons: list[str], root: Path | None = None, now: datetime | None = None
) -> dict[str, int]:
    """Every club's calendar across ALL competitions (league, cups, Europe).

    ``soccer/all/teams/{id}/schedule?season=YYYY`` (specimen 2026-12-04, Inter
    110, season 2024: 38 league, 15 Champions League, 4 Coppa Italia, 2 Super
    Cup, 5 friendlies) is the one request that says when a club played outside
    the league, which is what fixture congestion is measured from.

    That request lists the matches PLAYED. The ones still to play are a second
    listing (``fixture=true``; specimen 2026-12-05, Inter: 24 league, 3
    Champions League, 1 Coppa Italia, 1 Super Cup) and the current season's
    file holds both: a fixture row is served days before the cup night that
    precedes it, and trained after it. Both listings or no file: a calendar
    with half of them reads as "no cup match coming".
    """
    now = now or datetime.now(UTC)
    current = get_current_season()
    stats = {"clubs": 0, "fetched": 0, "missing": 0}
    for season in sorted(seasons, reverse=True):
        for team_id in season_team_ids(season, root):
            stats["clubs"] += 1
            target = schedule_path(season, team_id, root)
            if not _schedule_needs_fetch(target, season, now):
                continue
            year = str(_season_start_year(season))
            payload = client.get(f"all/teams/{team_id}/schedule", {"season": year})
            if payload is None:
                stats["missing"] += 1
                continue
            archive: dict[str, Any] = {"fetched_at": now.isoformat(), "season": season, "team_id": team_id}
            if season == current:
                coming = client.get(f"all/teams/{team_id}/schedule", {"season": year, "fixture": "true"})
                if coming is None:
                    stats["missing"] += 1
                    continue
                listed = {str(event.get("id")) for event in payload.get("events") or []}
                payload["events"] = list(payload.get("events") or []) + [
                    event for event in coming.get("events") or [] if str(event.get("id")) not in listed
                ]
                archive["fixtures"] = True
            payload["_archive"] = archive
            write_gz(target, payload)
            stats["fetched"] += 1
    return stats


def cup_events(seasons: list[str], root: Path | None = None) -> dict[str, dict[str, Any]]:
    """{event id: {"season", "slug", "kickoff", "completed"}}: every match outside
    the league that a club calendar on file lists, once (a tie between two
    Serie A clubs is in both calendars)."""
    out: dict[str, dict[str, Any]] = {}
    for season in seasons:
        base = (root or ARCHIVE_DIR) / "schedules" / season
        for file in sorted(base.glob("*.json.gz")) if base.exists() else []:
            try:
                payload = read_gz(file)
            except (OSError, ValueError) as exc:
                log.warning("unreadable schedule %s: %s", file.name, exc)
                continue
            for event in payload.get("events") or []:
                slug = str((event.get("league") or {}).get("slug") or "")
                event_id = str(event.get("id") or "")
                if not event_id or not slug or slug in LEAGUE_SLUGS.values():
                    continue
                status = (((event.get("competitions") or [{}])[0].get("status")) or {}).get("type") or {}
                held = out.get(event_id)
                if held is None or (status.get("completed") and not held["completed"]):
                    out[event_id] = {
                        "season": season,
                        "slug": slug,
                        "kickoff": _event_kickoff(event),
                        "completed": bool(status.get("completed")),
                    }
    return out


def archive_cup_summaries(
    client: EspnClient, seasons: list[str], root: Path | None = None, now: datetime | None = None
) -> dict[str, int]:
    """The summary of every finished match outside the league in the club
    calendars on file: who started a cup tie, a European night or a friendly.

    ``soccer/all/summary?event=`` answers for any competition (specimen
    2026-12-07, Supercoppa 758975: both squads with formation and starters).
    The league's own matches are ``archive_season``'s; the same settle rule
    applies (a copy taken inside the window is fetched once more after it),
    also to a match ESPN has no summary of (``_archive.missing``)."""
    now = now or datetime.now(UTC)
    stats = {"listed": 0, "finished": 0, "fetched": 0, "missing": 0}
    events = cup_events(seasons, root)
    stats["listed"] = len(events)
    for event_id, event in sorted(events.items(), key=lambda kv: (kv[1]["season"], kv[0]), reverse=True):
        if not event["completed"]:
            continue
        stats["finished"] += 1
        target = cup_summary_path(event["season"], event_id, root)
        if not _summary_needs_fetch(target, event["kickoff"], now):
            continue
        summary = client.get("all/summary", {"event": event_id})
        # ESPN holds no summary of some matches (a friendly, an early round). An empty one is kept, dated
        # like any other: with no file the match was asked for again at every run for the rest of the season
        missing = summary is None
        summary = summary or {}
        for key in DROPPED_KEYS:
            summary.pop(key, None)
        summary["_archive"] = {
            "fetched_at": datetime.now(UTC).isoformat(),
            "season": event["season"],
            "event_id": event_id,
            "slug": event["slug"],
            **({"missing": True} if missing else {}),
        }
        write_gz(target, summary)
        stats["missing" if missing else "fetched"] += 1
    return stats


def _roster_player_ids(root: Path | None = None) -> list[int]:
    """Every player id in the line-up table the record builder writes."""
    import pandas as pd

    path = (root or ARCHIVE_DIR) / "lineups.parquet"
    if not path.exists():
        return []
    return sorted({int(p) for p in pd.read_parquet(path, columns=["player_id"])["player_id"].dropna()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--season", help="one season, e.g. 2019-2020")
    parser.add_argument("--from", dest="first", help=f"backfill from this season (earliest {FIRST_SEASON})")
    parser.add_argument("--interval", type=float, default=REQUEST_INTERVAL_S, help="seconds between requests")
    parser.add_argument("--athletes", action="store_true", help="fetch the profile of every player in lineups.parquet")
    parser.add_argument("--schedules", action="store_true", help="fetch every club's all-competition calendar")
    parser.add_argument("--cups", action="store_true", help="fetch the summary of every match outside the league")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.athletes:
        ids = _roster_player_ids()
        if not ids:
            log.error("no player ids: run scripts.data.build_espn_record first (it writes lineups.parquet)")
            return 1
        try:
            counts = archive_athletes(EspnClient(interval_s=args.interval), ids)
        except EspnRefused as exc:
            log.error("ESPN refused the request, run stopped: %s", exc)
            return 2
        except EspnUnavailable as exc:
            log.error("ESPN unavailable, run stopped: %s", exc)
            return 1
        log.info("ESPN athletes done: %s", counts)
        return 0

    current = get_current_season()
    if args.season:
        seasons = [args.season]
    elif args.first:
        seasons = seasons_between(args.first, current)
    else:
        seasons = [current]
    if args.cups:
        try:
            counts = archive_cup_summaries(EspnClient(interval_s=args.interval), seasons)
        except EspnRefused as exc:
            log.error("ESPN refused the request, run stopped: %s", exc)
            return 2
        except EspnUnavailable as exc:
            log.error("ESPN unavailable, run stopped: %s", exc)
            return 1
        log.info("ESPN cup summaries done: %s", counts)
        return 0
    if args.schedules:
        try:
            counts = archive_schedules(EspnClient(interval_s=args.interval), seasons)
        except EspnRefused as exc:
            log.error("ESPN refused the request, run stopped: %s", exc)
            return 2
        except EspnUnavailable as exc:
            log.error("ESPN unavailable, run stopped: %s", exc)
            return 1
        log.info("ESPN schedules done: %s", counts)
        return 0
    try:
        report = archive(seasons, interval_s=args.interval)
    except EspnRefused as exc:
        log.error("ESPN refused the request, run stopped: %s", exc)
        return 2
    except EspnUnavailable as exc:
        log.error("ESPN unavailable, run stopped: %s", exc)
        return 1
    total = sum(r["summaries_fetched"] for r in report.values())
    log.info("ESPN archive done: %d seasons, %d summaries fetched", len(report), total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
