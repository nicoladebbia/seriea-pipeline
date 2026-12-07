"""Odds snapshot capture and line-movement analysis.

Rebuilt 2026-07-16. The original module was never `git add`ed and was swept
after 2026-06-01 (see AUGUST_RUNBOOK.md §3b). Its behaviour was reconstructed
from surviving artifacts, NOT from memory of the source:

- 1,098 `odds_/bookmakers_/extra_*.json` snapshots in `data/odds_snapshots/`
- 17 logged `analyze_movements` results in `logs/` (with timestamps)
- the last written `data/upcoming/odds_movement.json` (2026-06-01)

What that evidence pins exactly, and what it does not, is documented at each
constant below. Anything not pinned is marked and flagged in the runbook.

Who reads the snapshots: the live monitor (`odds_*.json`, the last pre-kickoff
line as the in-play baseline). Every caller here wraps the import in a bare
`except`, so a missing module degrades to "no snapshots" *silently*. A bet's
closing price is not read from here: `clv_capture` takes it from the odds file
before kickoff (the settlement-time reader, `clv_tracker`, looked a match up by
club names alone and was deleted 2026-12-05).

The movement file holds the prices and nothing said about them (2026-12-07).
Each entry carried three labels: `is_line_move` / `is_steam_move` (the largest
change of the three 1X2 prices above 0.10 / 0.15 odds points, two thresholds
reconstructed from old logs: the same 0.15 is a sixth of the way from 1.90 to
2.80 and a rounding step at 9.00) and a `direction`. Their readers were a typed
"market intelligence" score, a stake multiplier and a STEAM badge. Measured on
every match since 2019-20 with an opening and a closing average (2,789), in
the four cases "home / away price shortened / drifted by two points of
probability or more": the outcome landed within 1.5 to 2.8 points of what the
CLOSING price said, z between -0.9 and +1.5. A move says nothing about the
result beyond the price it moved to. The labels are gone with their readers;
the pages show the prices.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from config.settings import atomic_write_json
from scripts.utils.match_timing import now_local

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
UPCOMING_DIR = DATA_DIR / "upcoming"
SNAPSHOTS_DIR = DATA_DIR / "odds_snapshots"
MOVEMENT_PATH = UPCOMING_DIR / "odds_movement.json"

ODDS_FULL_PATH = UPCOMING_DIR / "odds_full.json"
BOOKMAKERS_PATH = UPCOMING_DIR / "odds_bookmakers.json"
EXTRA_MARKETS_PATH = UPCOMING_DIR / "odds_extra_markets.json"

_OUTCOMES = ("home", "draw", "away")
_TS_FMT = "%Y%m%d_%H%M%S"
_TS_RE = re.compile(r"_(\d{8}_\d{6})\.json$")

# Window over which "opening" odds are taken. UNIQUELY IDENTIFIED by the data:
# swept against all 17 logged runs, 48h is the only candidate with any feasible
# threshold pair -- 24h, 36h and 72h are all refuted (no pair reproduces the
# logs). Independently confirmed per-match: 48h reproduces the stored
# `snapshots_count` (5) and `hours_tracked` (35.8) exactly on all 5 matches of
# the 2026-06-01 run.
MOVEMENT_WINDOW_HOURS = 48.0


#: What is derived from odds_full.json by local arithmetic: the books side by
#: side (features/bookmaker_analysis.py) and each price's movement (this module).
MARKET_ANALYSIS_FILES = ("bookmaker_analysis.json", "odds_movement.json")
MARKET_ANALYSIS_EPSILON_S = 60  # files written within a minute of each other are one run's


def market_analysis_lag(upcoming: Path | None = None) -> float | None:
    """Seconds by which odds_full.json is newer than the OLDER of the two files
    derived from it, or None when they are not behind (or there are no odds).

    The one rule for "the comparison is behind the prices": the dashboard's
    loop and the incremental run both ask it. Both files, not one: the
    line-movement job rewrites odds_movement.json by itself, and a rule that
    read that file alone would call a books comparison of the odds before
    current. A file that is not there is behind. Until 2026-12-07 the loop
    read the age of market_intelligence.json (deleted with the typed score it
    held) and the incremental run a six-hour clock on the same file.
    """
    upcoming = upcoming or UPCOMING_DIR
    odds_path = upcoming / ODDS_FULL_PATH.name
    if not odds_path.exists():
        return None
    oldest = min(
        ((upcoming / name).stat().st_mtime if (upcoming / name).exists() else 0.0) for name in MARKET_ANALYSIS_FILES
    )
    lag = odds_path.stat().st_mtime - oldest
    return lag if lag > MARKET_ANALYSIS_EPSILON_S else None


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return default


def _ts_from_name(path: Path) -> datetime | None:
    m = _TS_RE.search(path.name)
    if not m:
        return None
    try:
        # Filenames carry a naive LOCAL wall-clock stamp (see save_snapshot's
        # docstring). .astimezone() on a naive datetime assumes it's already
        # local time and attaches the system tz, so it compares safely against
        # now_local() without shifting the wall-clock value.
        return datetime.strptime(m.group(1), _TS_FMT).astimezone()
    except ValueError:
        return None


def _iter_snapshots() -> list[tuple[datetime, Path]]:
    """Return (timestamp, path) for every h2h snapshot, oldest first."""
    if not SNAPSHOTS_DIR.exists():
        return []
    out = []
    for p in SNAPSHOTS_DIR.glob("odds_*.json"):
        ts = _ts_from_name(p)
        if ts is not None:
            out.append((ts, p))
    return sorted(out)


def _simple_odds_from_full() -> dict[str, dict[str, float]]:
    """Derive {match: {home, draw, away}} from odds_full.json.

    Mirrors what run_full_pipeline passes in explicitly; used for the bare
    `save_snapshot()` calls in odds_fetcher.py and by `run_single_snapshot`.
    """
    # Both leagues: the snapshot store was Serie A-only until 2026-09-05, so
    # no EPL match ever had a closing line on disk.
    matches: dict = {}
    for path in (ODDS_FULL_PATH, ODDS_FULL_PATH.with_name("odds_full_premier_league.json")):
        matches.update(((_read_json(path, {}) or {}).get("matches") or {}))
    simple: dict[str, dict[str, float]] = {}
    for key, md in matches.items():
        h2h = md.get("h2h")
        if not h2h:
            continue
        try:
            simple[key] = {o: float(h2h[o]) for o in _OUTCOMES}
        except (KeyError, TypeError, ValueError):
            continue
    return simple


def save_snapshot(odds: dict[str, dict[str, float]] | None = None) -> str | None:
    """Write the three per-run snapshot files, sharing one timestamp.

    Timestamps are LOCAL-naive, deliberately: all 1,098 existing snapshots are
    named in local time, and the movement window compares filename timestamps to
    `datetime.now()`. Switching to UTC here would make new files sort against old
    ones incorrectly and silently corrupt the window. This is a conscious
    deviation from the repo-wide "UTC-aware ISO" rule, scoped to this directory.

    `odds_<ts>.json` is read by `analyze_movements` and by the live monitor
    (the last pre-kickoff line). The `bookmakers_<ts>` and `extra_<ts>` copies
    have had no reader at run time since the entry timer was deleted
    (2026-12-07); they are kept as price history: the odds files are written
    over at every fetch, and a day's per-book and alternate-line prices (where
    the 1.5 line lives) exist nowhere else.
    """
    if odds is None:
        odds = _simple_odds_from_full()
    if not odds:
        log.warning("save_snapshot: no odds to snapshot")
        return None

    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    now = now_local()
    stamp = now.strftime(_TS_FMT)
    iso = now.isoformat()

    atomic_write_json(SNAPSHOTS_DIR / f"odds_{stamp}.json", {"timestamp": iso, "matches": odds}, indent=2)
    log.info("Saved odds snapshot: odds_%s.json (%d matches)", stamp, len(odds))

    for label, src in (("bookmakers", BOOKMAKERS_PATH), ("extra", EXTRA_MARKETS_PATH)):
        payload = _read_json(src, {}) or {}
        matches = payload.get("matches")
        if not matches:
            # nothing fetched is nothing to keep: the per-book and extra-market
            # files are empty on every run that bought no such price
            log.info("save_snapshot: %s has no matches; no %s_%s.json", src.name, label, stamp)
            continue
        atomic_write_json(SNAPSHOTS_DIR / f"{label}_{stamp}.json", {"timestamp": iso, "matches": matches}, indent=2)
        log.info("Saved %s snapshot: %s_%s.json", "bookmaker" if label == "bookmakers" else label, label, stamp)

    return stamp


def analyze_movements(
    current_odds: dict[str, dict[str, float]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compare current odds to the oldest snapshot within MOVEMENT_WINDOW_HOURS.

    The window is resolved PER MATCH -- the opening price is the oldest snapshot
    that actually contains that match, not the oldest snapshot overall. Matches
    enter the feed at different times, and the per-match rule is what reproduces
    the stored snapshots_count/hours_tracked.
    """
    if current_odds is None:
        current_odds = _simple_odds_from_full()
    if not current_odds:
        # no 1X2 price on disk is what the file says then: the movements of an
        # earlier price list are not this one's
        _save_movement({})
        return {}

    now = now_local()
    cutoff = now - timedelta(hours=MOVEMENT_WINDOW_HOURS)
    history = [(ts, p) for ts, p in _iter_snapshots() if cutoff <= ts <= now]

    # Load once; per-match scans reuse this.
    loaded = [(ts, (_read_json(p, {}) or {}).get("matches") or {}) for ts, p in history]

    movements: dict[str, dict[str, Any]] = {}
    for key, cur in current_odds.items():
        hits = [(ts, m[key]) for ts, m in loaded if key in m]
        if not hits:
            continue
        open_ts, opening = hits[0]
        try:
            deltas = {o: round(float(cur[o]) - float(opening[o]), 4) for o in _OUTCOMES}
        except (KeyError, TypeError, ValueError):
            continue

        movements[key] = {
            "match": key,
            "current_home": cur["home"],
            "current_draw": cur["draw"],
            "current_away": cur["away"],
            "opening_home": opening["home"],
            "opening_draw": opening["draw"],
            "opening_away": opening["away"],
            "home_movement": deltas["home"],
            "draw_movement": deltas["draw"],
            "away_movement": deltas["away"],
            "snapshots_count": len(hits),
            "hours_tracked": round((now - open_ts).total_seconds() / 3600, 1),
        }

    _save_movement(movements)
    return movements


def _save_movement(movements: dict[str, dict[str, Any]]) -> None:
    """Write odds_movement.json: the pages and the chat's match-context tool read it."""
    summary = {"total_matches": len(movements)}
    UPCOMING_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "analyzed_at": now_local().isoformat(),
        "matches": movements,
        "summary": summary,
    }
    atomic_write_json(MOVEMENT_PATH, payload, indent=2)
    log.info("Saved movement analysis: %s", summary)


def run_single_snapshot() -> dict[str, int]:
    """Keep one dated copy of the prices on disk and take each price's movement
    again. The /system "Odds Snapshot" button; no request to anybody."""
    odds = _simple_odds_from_full()
    if not odds:
        log.warning("run_single_snapshot: no odds available")
        return {"matches": 0, "bookmakers": 0, "tracked": 0}

    save_snapshot(odds)
    movements = analyze_movements(odds)
    bookmakers = (_read_json(BOOKMAKERS_PATH, {}) or {}).get("matches") or {}
    return {
        "matches": len(odds),
        "bookmakers": len(bookmakers),
        "tracked": len(movements),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    print(json.dumps(run_single_snapshot(), indent=2))
