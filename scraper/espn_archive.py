"""ESPN match archive: every Serie A match kept as one raw JSON file on disk.

ESPN's unauthenticated site API (``site.api.espn.com``) answers a plain HTTP
client with no key, no cookie and no challenge, and one ``summary`` request per
match carries the whole record: the 27-stat team boxscore, both squads with
formation / starters / substitutions / 14 per-player stats, the key events
(goals, cards, substitutions) with their minute, and the Opta text commentary
whose shot plays carry pitch coordinates (from 2013-14 on). Measured 2026-12-04:

    season     boxscore  roster stats  commentary  shot coordinates
    2006-07    no        no            no          no        (rosters + key events only)
    2010-11    yes       yes           yes         no        (untyped commentary)
    2013-14 →  yes       yes           yes         yes

This module only DOWNLOADS. It is deliberately dumb: raw payload in, gzip file
out, no parsing — so a parser bug never costs a re-download, and the files are
the durable record the parquets are rebuilt from (``scripts/data/build_espn_record``).

Layout under ``data/external/espn/``::

    scoreboards/{season}/{yyyymmdd}.json.gz   one per calendar day ESPN lists
    summaries/{season}/{event_id}.json.gz     one per finished match

Etiquette, because this is somebody else's server: one request at a time, a
fixed pause between requests, and a 403 / 429 ends the run on the spot (a retry
after a refusal is a vote for a ban — the Sofascore history in CLAUDE.md is what
that costs). Server errors and timeouts are retried a few times with a growing
pause, then the run stops.

Usage::

    python -m scraper.espn_archive                      # current season, incremental
    python -m scraper.espn_archive --from 2010-2011     # backfill every season since
    python -m scraper.espn_archive --season 2019-2020   # one season
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from config.settings import DATA_DIR, get_current_season

log = logging.getLogger(__name__)

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"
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


def read_gz(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return data


def write_gz(path: Path, payload: dict[str, Any]) -> None:
    """Atomic gzip-JSON write: a crash never leaves a half file that parses as 'cached'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    os.replace(tmp, path)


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

    def get(self, path: str, params: dict[str, str]) -> dict[str, Any] | None:
        """JSON for one endpoint; None when ESPN says the resource does not exist."""
        url = f"{BASE_URL}/{path}"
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


def _summary_needs_fetch(path: Path, kickoff: datetime | None) -> bool:
    if not path.exists():
        return True
    if kickoff is None:
        return False
    try:
        fetched_raw = (read_gz(path).get("_archive") or {}).get("fetched_at")
        fetched = datetime.fromisoformat(fetched_raw) if fetched_raw else None
    except (OSError, ValueError):
        return True
    return fetched is not None and (fetched - kickoff) < timedelta(hours=SETTLE_HOURS)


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
            if not _summary_needs_fetch(target, _event_kickoff(event)):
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--season", help="one season, e.g. 2019-2020")
    parser.add_argument("--from", dest="first", help=f"backfill from this season (earliest {FIRST_SEASON})")
    parser.add_argument("--interval", type=float, default=REQUEST_INTERVAL_S, help="seconds between requests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    current = get_current_season()
    if args.season:
        seasons = [args.season]
    elif args.first:
        seasons = seasons_between(args.first, current)
    else:
        seasons = [current]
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
