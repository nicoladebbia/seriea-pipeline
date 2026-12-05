"""Upcoming-match odds from football-data.co.uk, in the Odds API's event shape.

``https://www.football-data.co.uk/fixtures.csv`` is a free, keyless file with
the coming round of every league the site covers: 1X2 from several named
bookmakers and the Betfair Exchange, over/under 2.5 from Bet365 and the
exchange, the Asian handicap. Specimen 2026-12-04: 164 rows, 10 of them
Serie A, ``Last-Modified`` that afternoon; the site refreshes it on Fridays
and Tuesdays.

It is the odds source that costs nothing: no key, no credits. What it is NOT:

- not live. A price here is the one the site sampled, hours to days before
  kickoff. Every bookmaker entry carries the file's ``Last-Modified`` as
  ``last_update`` so staleness is visible downstream; never present these as
  closing prices.
- not the 1.5 line. Only over/under 2.5 is listed.
- not the "Max" column: a maximum over books this file does not name is an
  extreme, not a line, and nobody can be shown where to take it.
- the "Avg" column is carried as ONE entry titled ``MARKET_AVERAGE``, never as
  a bookmaker name. It is the site's mean over every book it samples (far more
  than the two it names for totals: Bet365 and the exchange), which makes it
  the best statement of the market's probability in the file. It can never be
  the best price (a mean is never above its own maximum), so no selection is
  ever attributed to it.

Nothing priced from this file is a bet that can be taken: the engine journals
it on paper and the promotion gate does not count it
(betting_unified.price_is_takeable, market_promotion.counts_toward_price_evidence).

The return value of :func:`fetch_fixture_odds` is ``{"h2h": [...], "totals":
[...]}`` with events shaped like ``/v4/sports/{key}/odds`` responses, so
``odds_fetcher.process_all_markets`` and ``save_odds`` take it unchanged.

    python -m scripts.data.fd_fixture_odds        # print what the file holds for Serie A
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from config.settings import DATA_DIR, LEAGUES, atomic_write_json
from config.team_names import normalize_team

log = logging.getLogger(__name__)

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
CACHE_PATH = DATA_DIR / "cache" / "odds" / "fd_fixtures.json"
SOURCE = "football-data.co.uk"
TIMEOUT_S = 30
# The file changes twice a week: asking more often than this buys nothing.
CACHE_TTL = timedelta(hours=3)
# A cached copy older than this is not served when the site cannot be reached:
# by then the round it priced has been played.
CACHE_MAX_AGE = timedelta(days=4)
# The site states kick-off times in UK time.
UK = ZoneInfo("Europe/London")

# Column prefix -> bookmaker title, from the site's own notes.txt (read
# 2026-12-04). "SKB" is in the file but not in the notes, so it keeps its code.
BOOKMAKERS: dict[str, str] = {
    "PS": "Pinnacle",
    "BFE": "Betfair Exchange",
    "B365": "Bet365",
    "BW": "Bwin",
    "BV": "BetVictor",
    "BFD": "Betfred",
    "PP": "Paddy Power",
    "BMGM": "BetMGM",
    "CL": "Coral",
    "LB": "Ladbrokes",
    "BF": "Betfair",
    "SKB": "SKB",
}
# Totals columns spell Pinnacle "P", not "PS".
_TOTALS_PREFIX = {"PS": "P"}
# The site's mean over all the books it samples: a consensus, not a bookmaker.
MARKET_AVERAGE = "Market average (football-data)"
_ALL_PRICES: dict[str, str] = {**BOOKMAKERS, "Avg": MARKET_AVERAGE}

_SPORT_KEYS = {"serie_a": "soccer_italy_serie_a"}


def _price(value: Any) -> float | None:
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if price > 1.0 else None


def _kickoff(date_text: Any, time_text: Any) -> datetime | None:
    """UK-local date and time -> aware UTC datetime; None when unreadable."""
    date_s = str(date_text or "").strip()
    time_s = str(time_text or "").strip() or "00:00"
    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%y %H:%M"):
        try:
            return datetime.strptime(f"{date_s} {time_s}", fmt).replace(tzinfo=UK).astimezone(UTC)
        except ValueError:
            continue
    return None


def events_from_csv(
    text: str, league: str = "serie_a", last_modified: datetime | None = None, now: datetime | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Parse the fixtures file into ``{"h2h": [...], "totals": [...]}`` for one league.

    Only matches that have not kicked off are returned: the file keeps a round's
    rows until its next refresh, and a played match has no price to take.
    """
    now = now or datetime.now(UTC)
    division = LEAGUES[league][0]
    frame = pd.read_csv(io.StringIO(text))
    frame.columns = [str(c).strip().lstrip("﻿") for c in frame.columns]
    if "Div" not in frame or "HomeTeam" not in frame:
        return {"h2h": [], "totals": []}
    rows = frame[frame["Div"].astype(str).str.strip() == division]
    stamp = (last_modified or now).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    sport_key = _SPORT_KEYS.get(league, league)
    out: dict[str, list[dict[str, Any]]] = {"h2h": [], "totals": []}
    for row in rows.to_dict("records"):
        kickoff = _kickoff(row.get("Date"), row.get("Time"))
        home = normalize_team(str(row.get("HomeTeam") or "").strip())
        away = normalize_team(str(row.get("AwayTeam") or "").strip())
        if kickoff is None or kickoff <= now or not home or not away:
            continue
        base = {
            "id": f"fd:{kickoff.date().isoformat()}_{home}_{away}",
            "sport_key": sport_key,
            "commence_time": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "home_team": home,
            "away_team": away,
            "source": SOURCE,
        }
        h2h_books, totals_books = [], []
        for prefix, title in _ALL_PRICES.items():
            key = "market_average" if title == MARKET_AVERAGE else title.lower().replace(" ", "_")
            h, d, a = (_price(row.get(f"{prefix}{side}")) for side in ("H", "D", "A"))
            if h and d and a:
                outcomes = [
                    {"name": home, "price": h},
                    {"name": away, "price": a},
                    {"name": "Draw", "price": d},
                ]
                h2h_books.append(
                    {
                        "key": key,
                        "title": title,
                        "last_update": stamp,
                        "markets": [{"key": "h2h", "outcomes": outcomes}],
                    }
                )
            tp = _TOTALS_PREFIX.get(prefix, prefix)
            over, under = _price(row.get(f"{tp}>2.5")), _price(row.get(f"{tp}<2.5"))
            if over and under:
                outcomes = [
                    {"name": "Over", "price": over, "point": 2.5},
                    {"name": "Under", "price": under, "point": 2.5},
                ]
                totals_books.append(
                    {
                        "key": key,
                        "title": title,
                        "last_update": stamp,
                        "markets": [{"key": "totals", "outcomes": outcomes}],
                    }
                )
        if h2h_books:
            out["h2h"].append({**base, "bookmakers": h2h_books})
        if totals_books:
            out["totals"].append({**base, "bookmakers": totals_books})
    return out


def _load_cache(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with open(path) as fh:
            cached: dict[str, Any] = json.load(fh)
        datetime.fromisoformat(cached["fetched_at"])
        return cached
    except (OSError, ValueError, KeyError, TypeError):
        return None


def source_state(cache_path: Path | None = None) -> dict[str, str | None] | None:
    """When the site was last asked (``asked_at``) and the date it gave its file
    (``last_modified``); None when it has never answered. A twice-a-week file
    cannot be aged by the odds it priced: what goes stale is the asking."""
    cached = _load_cache(cache_path or CACHE_PATH)
    if cached is None:
        return None
    return {"asked_at": cached["fetched_at"], "last_modified": cached.get("last_modified")}


def download(now: datetime | None = None, cache_path: Path | None = None) -> dict[str, Any] | None:
    """``{"text", "fetched_at", "last_modified"}`` from the site, else from a recent cache.

    None when the site cannot be reached and no copy younger than
    ``CACHE_MAX_AGE`` is on disk.
    """
    now = now or datetime.now(UTC)
    path = cache_path or CACHE_PATH
    cached = _load_cache(path)
    if cached is not None and now - datetime.fromisoformat(cached["fetched_at"]) < CACHE_TTL:
        return cached
    try:
        resp = requests.get(FIXTURES_URL, timeout=TIMEOUT_S)
        resp.raise_for_status()
        text = resp.content.decode("utf-8-sig", errors="replace")
        modified = None
        if resp.headers.get("Last-Modified"):
            try:
                modified = parsedate_to_datetime(resp.headers["Last-Modified"]).astimezone(UTC).isoformat()
            except (TypeError, ValueError):
                modified = None
        fresh = {"text": text, "fetched_at": now.isoformat(), "last_modified": modified}
        atomic_write_json(path, fresh, indent=None)
        return fresh
    except requests.RequestException as exc:
        log.warning("football-data fixtures file unreachable: %s", exc)
    if cached is not None and now - datetime.fromisoformat(cached["fetched_at"]) < CACHE_MAX_AGE:
        return cached
    return None


def fixture_odds_snapshot(
    league: str = "serie_a", now: datetime | None = None, cache_path: Path | None = None
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """``(events, priced_at)`` for the league's coming matches.

    ``priced_at`` is the file's ``Last-Modified`` (UTC ISO): the moment the
    site sampled these prices, which is what a reader must age them by. It is
    ``""`` when the site sent none. Never the download time: a file fetched a
    minute ago can hold prices two days old.
    """
    now = now or datetime.now(UTC)
    empty: dict[str, list[dict[str, Any]]] = {"h2h": [], "totals": []}
    if league not in LEAGUES:
        return empty, ""
    payload = download(now, cache_path)
    if payload is None:
        return empty, ""
    modified = None
    if payload.get("last_modified"):
        try:
            modified = datetime.fromisoformat(payload["last_modified"])
        except ValueError:
            modified = None
    events = events_from_csv(payload["text"], league, modified, now)
    log.info(
        "football-data fixtures: %d %s matches with 1X2, %d with O/U 2.5 (file of %s)",
        len(events["h2h"]),
        league,
        len(events["totals"]),
        payload.get("last_modified") or "unknown date",
    )
    return events, (modified.astimezone(UTC).isoformat() if modified else "")


def fetch_fixture_odds(
    league: str = "serie_a", now: datetime | None = None, cache_path: Path | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Raw h2h and totals events for the league's coming matches; empty lists when there is no file."""
    return fixture_odds_snapshot(league, now, cache_path)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--league", default="serie_a")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    events = fetch_fixture_odds(args.league)
    totals = {e["id"]: e for e in events["totals"]}
    for event in events["h2h"]:
        books = {b["title"]: {o["name"]: o["price"] for o in b["markets"][0]["outcomes"]} for b in event["bookmakers"]}
        line = totals.get(event["id"])
        ou = ""
        if line:
            ou = "  O/U 2.5: " + ", ".join(
                f"{b['title']} {b['markets'][0]['outcomes'][0]['price']}/{b['markets'][0]['outcomes'][1]['price']}"
                for b in line["bookmakers"]
            )
        first = next(iter(books.items()))
        print(
            f"{event['commence_time']}  {event['home_team']} v {event['away_team']}  {len(books)} books, {first[0]} {first[1]}{ou}"
        )
    return 0 if events["h2h"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
