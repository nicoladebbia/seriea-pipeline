"""Fetch the upcoming fixture list from The Odds API ``/events``.

Writes ``data/upcoming/matches.json``, the schedule the scheduler refreshes when
it goes stale (``scripts/pipeline/scheduler.py:923``) and the digest falls back
to for leagues with no per-league prediction file
(``scripts/pipeline/notify.py:1946``).

Rebuilt 2026-07-16. The original module was never git-added (the phantom-module
sweep) and, unlike ``live_reconciliation``, left **no oracle**: the only
surviving ``matches.json`` is the synthetic fallback tier — ``source: "manual"``,
templated ``venue`` (``f"{home} Stadium"``), no ``league`` key, and a
``fetched_at`` a week *after* the matches it describes. It records the fallback
firing, not the real fetch, so it could not be replayed. The source was chosen
deliberately instead; ``notify.py:1931`` calls this file the "raw Odds API
schedule", which corroborates the choice.

Why The Odds API ``/events``:

* It is already wired and authenticated here (``odds_fetcher.py:754``), so this
  adds no new dependency, no new credential, and no new ban surface.
* Its ``id`` is the same event id the odds layer already joins on — no
  name-matching layer is needed.
* The listing is billed **0 credits** (``odds_fetcher.py:759``).

Verification status — read this before trusting the module:

* **Schema: verified.** The four fields read here (``id``, ``home_team``,
  ``away_team``, ``commence_time``) are confirmed twice over: a real Odds API
  envelope this codebase fetched and cached
  (``tests/fixtures/odds_api/event_envelope.json``), and the working consumer at
  ``odds_fetcher.py:776-783`` that already extracts the same four from
  ``/events``. ``tests/test_fetch_upcoming_matches.py`` maps the real specimen.
* **Live: NOT verified.** The API key is deactivated (``DEACTIVATED_KEY``, 401)
  for the off-season, so no live ``/events`` call was made. The residual
  unknown is narrow: whether live ``/events`` diverges from the ``/odds``
  envelope the specimen came from. It should not — ``/events`` is that envelope
  minus ``bookmakers`` — but it is unconfirmed until the key is reactivated and
  real fixtures exist (mid-August).

Deliberately NOT emitted: ``venue`` and ``matchweek``. The Odds API supplies
neither, no consumer reads either from this file, and templating them is exactly
the synthetic fallback's fingerprint.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any

import requests

from config.leagues import ACTIVE_LEAGUES
from config.settings import DATA_DIR, atomic_write_json
from scripts.data.odds_fetcher import (
    API_BASE_URL,
    API_KEY,
    _resolve_sport_key,
    check_rate_limit,
    normalize_team,
    track_api_call,
)

log = logging.getLogger(__name__)

OUTPUT_PATH = DATA_DIR / "upcoming" / "matches.json"


def _event_to_match(event: dict[str, Any], league: str) -> dict[str, Any] | None:
    """Map one Odds API event onto a matches.json record.

    Returns None if the event lacks the fields the consumers require, rather
    than emitting a half-record with empty team names.
    """
    commence = event.get("commence_time") or ""
    home_raw = event.get("home_team") or ""
    away_raw = event.get("away_team") or ""
    if not (commence and home_raw and away_raw):
        return None

    # commence_time is UTC ISO with a trailing Z (e.g. 2026-04-17T16:30:00Z).
    parsed = datetime.fromisoformat(commence.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)

    return {
        "home_team": normalize_team(home_raw),
        "away_team": normalize_team(away_raw),
        # date/time mirror the previous file's shape. They are UTC, matching
        # commence_time — notify.py compares `commence_time` against a UTC day.
        "date": parsed.strftime("%Y-%m-%d"),
        "time": parsed.strftime("%H:%M"),
        "commence_time": commence,
        "league": league,
        # The event id the odds layer joins on — the reason this source was picked.
        "event_id": event.get("id") or "",
        "source": "odds_api",
    }


def _redact(text: object) -> str:
    """Strip the API key out of anything bound for a log.

    `requests` puts the FULL request URL — query string included — into the
    string form of an HTTPError, so logging the exception verbatim wrote
    `apiKey=<the real key>` into logs/ on every failure. Observed 2026-08-02
    against a 401. The key is a secret; a failure path is not a licence to
    print it.
    """
    s = str(text)
    if API_KEY:
        s = s.replace(API_KEY, "<redacted>")
    return re.sub(r"(apiKey=)[^&\s]+", r"\1<redacted>", s)


def _fetch_league_events(league: str) -> tuple[list[dict[str, Any]], bool]:
    """Upcoming events for one league, and whether the call SUCCEEDED.

    Mirrors odds_fetcher.py:754-763 — same URL, same rate-limit gate, same
    0-credit accounting.

    The bool is the point. An empty list is ambiguous on its own: the off-season
    legitimately returns zero events, and so does a 401. Callers that persist the
    result must be able to tell those apart, or a dead key silently overwrites a
    good schedule with nothing (which is exactly what happened).
    """
    sport_key = _resolve_sport_key(league)

    # No key, no request. Running without one is a supported state (said once
    # per process by odds_fetcher.check_api_key; the season calendar is the
    # fixture list): until 2026-12-05 this asked anyway, with `apiKey=` empty,
    # and every morning and evening run logged the 401 as an ERROR.
    if not API_KEY:
        return [], False

    # The listing is free, so only an empty allowance stops it (critical tier):
    # as a routine call it was refused below the soft stop, and the fixture
    # list then went stale for the rest of the month over a request that costs 0.
    ok, msg = check_rate_limit(critical=True)
    if not ok:
        log.error("Rate limit: %s", msg)
        return [], False

    try:
        resp = requests.get(
            f"{API_BASE_URL}/sports/{sport_key}/events",
            params={"apiKey": API_KEY},
            timeout=30,
        )
        resp.raise_for_status()
        events = resp.json()
    except Exception as e:  # noqa: BLE001 - one dead league must not sink the rest
        log.error("Failed to fetch events for %s (%s): %s",
                  league, sport_key, _redact(e))
        return [], False

    # /events listing is billed 0 credits by The Odds API.
    remaining_hdr = resp.headers.get("x-requests-remaining")
    track_api_call(
        credits_remaining=int(remaining_hdr) if remaining_hdr is not None else None,
        estimated_cost=0,
        endpoint=f"events_list_{sport_key}",
    )

    matches = [m for e in (events or []) if (m := _event_to_match(e, league))]
    log.info("%s: %d upcoming events", league, len(matches))
    return matches, True


def get_upcoming_matches(leagues: list[str] | None = None,
                         with_status: bool = False):
    """Upcoming fixtures across ``leagues``, sorted by kickoff.

    An empty list is a legitimate result — the off-season returns no events, and
    the caller at scheduler.py:925 already guards with ``if matches``. What is
    NOT legitimate is treating an empty list as a result when every league
    FAILED; pass ``with_status=True`` to get ``(matches, any_league_succeeded)``
    and refuse to persist when that flag is False.

    Default stays list-only so existing callers are unaffected.
    """
    out: list[dict[str, Any]] = []
    any_ok = False
    for league in leagues or ACTIVE_LEAGUES:
        matches, ok = _fetch_league_events(league)
        any_ok = any_ok or ok
        out.extend(matches)
    out.sort(key=lambda m: m["commence_time"])
    return (out, any_ok) if with_status else out


def save_upcoming_matches(matches: list[dict[str, Any]]) -> None:
    """Write matches.json in the shape notify.py:1950 reads."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fetched_at": datetime.now(UTC).isoformat(),
        "matches": matches,
        "count": len(matches),
    }
    tmp = OUTPUT_PATH.with_suffix(".json.tmp")
    atomic_write_json(tmp, payload, indent=2)
    tmp.replace(OUTPUT_PATH)  # atomic — readers never see a half-written file
    log.info("Wrote %d upcoming matches to %s", len(matches), OUTPUT_PATH)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    matches, any_ok = get_upcoming_matches(with_status=True)
    if not any_ok:
        # Every league failed. Writing here would replace a good schedule with
        # an empty one and report success — which is what a dead API key did on
        # 2026-08-02, clobbering matches.json and still exiting 0.
        log.error(
            "every league failed to fetch — refusing to overwrite %s "
            "(a total failure is not an off-season)", OUTPUT_PATH,
        )
        return 1
    save_upcoming_matches(matches)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
