"""Sofascore match events scraper — incidents (cards, goals, subs) + captain data.

Fetches from Sofascore's undocumented API:
  - /api/v1/event/{matchId}           → match incidents (goals, cards, subs with minute)
  - /api/v1/event/{matchId}/lineups   → lineup with captain flag

Outputs:
  data/external/sofascore/match_incidents.parquet
  data/external/sofascore/captains.parquet

Rate-limited to 1 request per 3 seconds to avoid blocks.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from scraper import sofascore_client as _client

log = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SOFASCORE_DIR = _PROJECT_ROOT / "data" / "external" / "sofascore"
_INCIDENTS_PATH = _SOFASCORE_DIR / "match_incidents.parquet"
_CAPTAINS_PATH = _SOFASCORE_DIR / "captains.parquet"

_BASE_URL = "https://api.sofascore.com/api/v1"
_DELAY = 2.5  # seconds between requests (session reuse makes lower delay safe)

# The HTTP layer lives in scraper.sofascore_client (one cooldown per tier,
# shared by every process). These names stay because six modules and a dozen
# tests import them from here; _LAST_FAILURE_STATUS mirrors the client's
# answer after every call so `getattr(sofascore_events, "_LAST_FAILURE_STATUS")`
# readers (lineup chain, live monitor) keep telling "blocked" from "not yet".
_LAST_FAILURE_STATUS: int | None = None
_get_session = _client.get_session
_reset_session = _client.reset_session
_jitter_delay = _client.jitter_delay


def _get_json(url: str, session=None) -> dict | None:
    """Fetch JSON from the Sofascore API through the shared client."""
    global _LAST_FAILURE_STATUS
    data = _client.get_json(url, session=session)
    _LAST_FAILURE_STATUS = _client.last_failure_status()
    return data


def _parse_incidents(data: dict, match_id: int) -> list[dict]:
    """Parse incidents from Sofascore /incidents endpoint.

    API structure per incident:
      incidentType: 'card' | 'goal' | 'substitution' | 'period' | ...
      incidentClass: 'yellow' | 'red' | 'yellowRed' | 'regular' | 'penalty' | 'ownGoal' | 'injury' | ...
      time: int (minute)
      addedTime: int (stoppage time, optional)
      isHome: bool
      player: {name, id, ...}                (cards/goals: the subject)
      playerOut: {name, id, ...}             (substitutions: player coming off)
      playerIn:  {name, id, ...}             (substitutions: player coming on)

    Schema convention: row['player_name'] always holds the "subject" of the
    incident — for cards/goals that's `inc.player`; for substitutions that's
    `inc.playerOut` (the player being replaced). row['player_in_name'] is only
    populated for substitutions.
    """
    rows = []
    incidents = data.get("incidents", [])

    for inc in incidents:
        inc_type = inc.get("incidentType", "")

        # Keep the event types; period / injuryTime markers are dropped.
        # varDecision (incidentClass goalAwarded / penaltyAwarded / cardUpgrade /
        # redCardGiven ..., `confirmed` = whether the reviewed decision stood;
        # verified 2026-09-05: goalAwarded + confirmed=False on a minute with no
        # goal in the goal list = goal cancelled) and inGamePenalty (missed
        # penalties) were skipped until 2026-09-05, which is why the VAR
        # markets could not be priced from this parquet. Backfill: --var-backfill.
        if inc_type not in ("card", "goal", "substitution", "varDecision", "inGamePenalty"):
            continue

        minute = inc.get("time", 0) or 0
        added_time = inc.get("addedTime", 0) or 0
        is_home = inc.get("isHome")
        inc_class = inc.get("incidentClass", "")

        # Substitutions use playerOut for the subject; everything else uses player.
        if inc_type == "substitution":
            subject = inc.get("playerOut", {}) or {}
        else:
            subject = inc.get("player", {}) or {}
        player_name = subject.get("name", "") or subject.get("shortName", "")
        player_id = subject.get("id", "")

        row = {
            "match_id": match_id,
            "incident_type": inc_type,
            "incident_class": inc_class,
            "minute": minute,
            "added_time": added_time,
            "player_name": player_name,
            "player_id": str(player_id),
            "is_home": is_home,
        }

        if inc_type == "varDecision":
            row["confirmed"] = inc.get("confirmed")
        if inc_type == "card":
            row["card_type"] = inc_class  # yellow, red, yellowRed
        elif inc_type == "goal":
            row["goal_type"] = inc_class  # regular, penalty, ownGoal
            assist = inc.get("assist1", {}) or {}
            row["assist_player"] = assist.get("name", "")
        elif inc_type == "substitution":
            player_in = inc.get("playerIn", {}) or {}
            row["player_in_name"] = player_in.get("name", "")
            row["player_in_id"] = str(player_in.get("id", ""))

        rows.append(row)

    return rows


def _parse_captains(data: dict, match_id: int) -> list[dict]:
    """Parse captain data from Sofascore lineups response."""
    rows = []

    for side, is_home in [("home", True), ("away", False)]:
        side_data = data.get(side, {})
        players = side_data.get("players", [])

        for p in players:
            player_data = p.get("player", p)
            if p.get("captain", False):
                rows.append({
                    "match_id": match_id,
                    "is_home": is_home,
                    "captain_name": player_data.get("name", ""),
                    "captain_id": player_data.get("id", ""),
                    "position": player_data.get("position", ""),
                })

    return rows


def get_match_ids() -> list[int]:
    """Get all match IDs from existing Sofascore data across the ACTIVE leagues.

    One player_match_stats parquet per active league (Serie A owns the bare
    name, every other league a ``_<league>`` sibling), so incidents/captains/etc.
    cover every league that is live. Pre-EPL versions of this function only
    looked at the SA parquet, leaving 309 EPL matches unscraped; an INACTIVE
    league is left out on purpose — this list is what the scraper then fetches,
    so a leftover EPL parquet must not turn into 3,000 Sofascore requests.
    """
    from config.leagues import active_league_files

    ids = set()
    for fname in active_league_files("player_match_stats", ".parquet"):
        p = _SOFASCORE_DIR / fname
        if p.exists():
            try:
                df = pd.read_parquet(p, columns=["match_id"])
                ids.update(df["match_id"].unique().tolist())
            except Exception as e:
                log.warning(f"get_match_ids: failed to read {fname}: {e}")
    if ids:
        return sorted(ids)

    # Fallback: from match JSONs
    match_dir = _SOFASCORE_DIR / "matches"
    if match_dir.exists():
        for season_dir in match_dir.iterdir():
            for f in season_dir.glob("*.json"):
                try:
                    ids.add(int(f.stem))
                except ValueError as e:
                    log.debug(f"Skipping non-numeric match file '{f.stem}': {e}")
    return sorted(ids)


def scrape_incidents(
    match_ids: list[int] | None = None,
    force: bool = False,
    max_matches: int | None = None,
) -> pd.DataFrame:
    """Scrape match incidents (goals, cards, subs) from Sofascore API.

    Args:
        match_ids: Specific match IDs to scrape. None = all available.
        force: Re-scrape even if data exists.
        max_matches: Limit number of matches to scrape.

    Returns:
        DataFrame with all incidents.
    """
    if match_ids is None:
        match_ids = get_match_ids()

    # Load existing data to skip already-scraped matches. A match whose rows
    # came from ESPN (matchday_updater.heal_from_espn, while the Sofascore API
    # is challenged) is NOT covered: Sofascore's own rows replace them on save.
    existing_ids = set()
    if _INCIDENTS_PATH.exists() and not force:
        existing_ids = sofascore_covered_ids()
        log.info("Found %d matches already scraped for incidents", len(existing_ids))

    to_scrape = [mid for mid in match_ids if mid not in existing_ids]
    if max_matches:
        to_scrape = to_scrape[:max_matches]

    if not to_scrape:
        log.info("All incidents already scraped")
        if _INCIDENTS_PATH.exists():
            return pd.read_parquet(_INCIDENTS_PATH)
        return pd.DataFrame()

    total = len(to_scrape)
    log.info("Scraping incidents for %d matches (already have %d)...", total, len(existing_ids))

    all_rows = []
    scraped = 0
    failed = 0
    failed_ids = []
    start_time = time.time()

    for i, mid in enumerate(to_scrape):
        url = f"{_BASE_URL}/event/{mid}/incidents"
        _jitter_delay()

        data = _get_json(url)
        if data:
            rows = _parse_incidents(data, mid)
            all_rows.extend(rows)
            scraped += 1
        else:
            failed += 1
            failed_ids.append(mid)

        if (i + 1) % 25 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed * 60  # matches per minute
            remaining = (total - i - 1) / rate if rate > 0 else 0
            log.info("  Incidents: %d/%d done (%d ok, %d fail), %d events | %.0f/min, ~%.0f min left",
                     i + 1, total, scraped, failed, len(all_rows), rate, remaining)

        # Save checkpoint every 100 matches
        if (i + 1) % 100 == 0 and all_rows:
            _save_incidents(all_rows, existing_ids)
            all_rows = []  # Clear buffer after checkpoint
            # Reload existing_ids to include newly saved
            if _INCIDENTS_PATH.exists():
                existing_ids = sofascore_covered_ids()

    # Final save
    if all_rows:
        _save_incidents(all_rows, existing_ids)

    # Retry failed IDs once
    if failed_ids:
        log.info("Retrying %d failed matches...", len(failed_ids))
        retry_rows = []
        for mid in failed_ids:
            _jitter_delay(6.0)  # Longer delay for retries
            data = _get_json(f"{_BASE_URL}/event/{mid}/incidents")
            if data:
                retry_rows.extend(_parse_incidents(data, mid))
        if retry_rows:
            if _INCIDENTS_PATH.exists():
                existing_ids = sofascore_covered_ids()
            _save_incidents(retry_rows, existing_ids)

    if _INCIDENTS_PATH.exists():
        final = pd.read_parquet(_INCIDENTS_PATH)
        log.info("Incidents complete: %d total matches, %d total events",
                 final["match_id"].nunique(), len(final))
        return final
    return pd.DataFrame(all_rows)


_VAR_TYPES = ("varDecision", "inGamePenalty")


def backfill_var_incidents(match_ids: list[int], save_every: int = 25) -> int:
    """Re-fetch incidents for matches already in the parquet and append ONLY
    the varDecision / inGamePenalty rows the old parser dropped. Resumable:
    a match is skipped once it has any VAR-type row OR a `var_checked` marker
    row (matches with no VAR incident get the marker so they are not re-fetched
    forever). Returns the number of matches fetched."""
    have = set()
    if _INCIDENTS_PATH.exists():
        ex = pd.read_parquet(_INCIDENTS_PATH, columns=["match_id", "incident_type"])
        have = set(ex[ex["incident_type"].isin(_VAR_TYPES + ("var_checked",))]["match_id"].unique())
    todo = [m for m in match_ids if m not in have]
    log.info("VAR backfill: %d matches to fetch (%d already checked)", len(todo), len(have))
    rows: list[dict] = []
    fetched = 0
    for i, mid in enumerate(todo, 1):
        data = _get_json(f"{_BASE_URL}/event/{mid}/incidents")
        if data is None:
            log.warning("VAR backfill: no data for %s (stopping to respect the ban/backoff)", mid)
            break
        fetched += 1
        var_rows = [r for r in _parse_incidents(data, mid) if r["incident_type"] in _VAR_TYPES]
        rows.extend(var_rows or [{"match_id": mid, "incident_type": "var_checked", "incident_class": "",
                                  "minute": 0, "added_time": 0, "player_name": "", "player_id": "",
                                  "is_home": None}])
        if i % save_every == 0:
            _save_incidents(rows, set())
            rows = []
        _jitter_delay()
    if rows:
        _save_incidents(rows, set())
    return fetched


def incident_rows_from_espn(summary: dict, match_id: int) -> list[dict]:
    """ESPN post-match summary -> rows in THIS parquet's schema, ``source``
    "espn" (matchday_updater.heal_from_espn). Lives in live_espn; re-exported
    here so the incidents store has one import surface."""
    from scripts.data.live_espn import incident_rows_from_summary
    return incident_rows_from_summary(summary, match_id)


def sofascore_covered_ids(path: Path | None = None) -> set:
    """Match ids with Sofascore-sourced incident rows. Rows stamped
    ``source == "espn"`` are a stand-in, not coverage."""
    path = path or _INCIDENTS_PATH
    if not path.exists():
        return set()
    try:
        df = pd.read_parquet(path, columns=["match_id", "source"])
    except (KeyError, ValueError):  # older file: no source column
        return set(pd.read_parquet(path, columns=["match_id"])["match_id"].unique())
    return set(df.loc[df["source"].astype(object) != "espn", "match_id"].unique())


def _save_incidents(new_rows: list[dict], existing_ids: set) -> pd.DataFrame | None:
    """Save incidents, merging with existing data. Sofascore rows for a match
    REPLACE any ESPN stand-in rows it had (the reverse never happens: ESPN
    rows are only written for matches without Sofascore rows)."""
    if not new_rows:
        return None

    new_df = pd.DataFrame(new_rows)
    if "source" not in new_df.columns:
        new_df["source"] = None

    if _INCIDENTS_PATH.exists():
        existing = pd.read_parquet(_INCIDENTS_PATH)
        if "source" not in existing.columns:
            existing["source"] = None
        real = new_df.loc[new_df["source"].astype(object) != "espn", "match_id"].unique()
        stand_in = (existing["source"].astype(object) == "espn") & existing["match_id"].isin(real)
        if stand_in.any():
            log.info("Sofascore rows replace ESPN stand-ins for %d matches", int(existing.loc[stand_in, "match_id"].nunique()))
            existing = existing.loc[~stand_in]
        combined = pd.concat([existing, new_df], ignore_index=True)
        # incident_class is part of the identity: two VAR reviews at the same
        # minute for the same player (penaltyAwarded + cardUpgrade) are two rows
        if "incident_class" not in combined.columns:
            combined["incident_class"] = ""
        combined = combined.drop_duplicates(
            subset=["match_id", "incident_type", "incident_class", "minute", "player_name"],
            keep="last",
        )
    else:
        combined = new_df

    _INCIDENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(_INCIDENTS_PATH, index=False)
    log.info("Saved %d incidents to %s", len(combined), _INCIDENTS_PATH)
    return combined


def _save_captains(new_rows: list[dict], existing_ids: set) -> pd.DataFrame | None:
    """Save captains, merging with existing data."""
    if not new_rows:
        return None

    new_df = pd.DataFrame(new_rows)

    if _CAPTAINS_PATH.exists():
        existing = pd.read_parquet(_CAPTAINS_PATH)
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["match_id", "is_home"], keep="last",
        )
    else:
        combined = new_df

    _SOFASCORE_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(_CAPTAINS_PATH, index=False)
    log.info("Saved %d captain records to %s", len(combined), _CAPTAINS_PATH)
    return combined


def scrape_captains(
    match_ids: list[int] | None = None,
    force: bool = False,
    max_matches: int | None = None,
) -> pd.DataFrame:
    """Scrape captain data from Sofascore lineups API.

    Args:
        match_ids: Specific match IDs to scrape. None = all available.
        force: Re-scrape even if data exists.
        max_matches: Limit number of matches to scrape.

    Returns:
        DataFrame with captain info per match.
    """
    if match_ids is None:
        match_ids = get_match_ids()

    existing_ids = set()
    if _CAPTAINS_PATH.exists() and not force:
        existing = pd.read_parquet(_CAPTAINS_PATH)
        existing_ids = set(existing["match_id"].unique())
        log.info("Found %d matches already scraped for captains", len(existing_ids))

    to_scrape = [mid for mid in match_ids if mid not in existing_ids]
    if max_matches:
        to_scrape = to_scrape[:max_matches]

    if not to_scrape:
        log.info("All captain data already scraped")
        if _CAPTAINS_PATH.exists():
            return pd.read_parquet(_CAPTAINS_PATH)
        return pd.DataFrame()

    total = len(to_scrape)
    log.info("Scraping captain data for %d matches (already have %d)...", total, len(existing_ids))

    all_rows = []
    scraped = 0
    failed = 0
    no_captain_count = 0
    failed_ids = []
    start_time = time.time()

    for i, mid in enumerate(to_scrape):
        url = f"{_BASE_URL}/event/{mid}/lineups"
        _jitter_delay()

        data = _get_json(url)
        if data:
            rows = _parse_captains(data, mid)
            if rows:
                all_rows.extend(rows)
            else:
                no_captain_count += 1
            scraped += 1
        else:
            failed += 1
            failed_ids.append(mid)

        if (i + 1) % 25 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed * 60
            remaining = (total - i - 1) / rate if rate > 0 else 0
            log.info("  Captains: %d/%d done (%d ok, %d fail, %d no-captain), %d records | %.0f/min, ~%.0f min left",
                     i + 1, total, scraped, failed, no_captain_count, len(all_rows), rate, remaining)

        # Save checkpoint every 100 matches
        if (i + 1) % 100 == 0 and all_rows:
            _save_captains(all_rows, existing_ids)
            all_rows = []
            if _CAPTAINS_PATH.exists():
                existing_ids = set(pd.read_parquet(_CAPTAINS_PATH, columns=["match_id"])["match_id"].unique())

    # Final save
    if all_rows:
        _save_captains(all_rows, existing_ids)

    # Retry failed IDs once
    if failed_ids:
        log.info("Retrying %d failed captain matches...", len(failed_ids))
        retry_rows = []
        for mid in failed_ids:
            _jitter_delay(6.0)
            data = _get_json(f"{_BASE_URL}/event/{mid}/lineups")
            if data:
                rows = _parse_captains(data, mid)
                if rows:
                    retry_rows.extend(rows)
        if retry_rows:
            if _CAPTAINS_PATH.exists():
                existing_ids = set(pd.read_parquet(_CAPTAINS_PATH, columns=["match_id"])["match_id"].unique())
            _save_captains(retry_rows, existing_ids)

    if _CAPTAINS_PATH.exists():
        final = pd.read_parquet(_CAPTAINS_PATH)
        log.info("Captains complete: %d matches with captain data, %d total records",
                 final["match_id"].nunique(), len(final))
        return final
    return pd.DataFrame(all_rows)


def scrape_all() -> dict:
    """Run full scrape: incidents first, then captains (sequentially, never concurrent).

    Returns dict with summary stats.
    """
    log.info("Starting full Sofascore scrape (incidents + captains)...")
    t0 = time.time()

    incidents = scrape_incidents()
    n_inc = incidents["match_id"].nunique() if not incidents.empty else 0

    captains = scrape_captains()
    n_cap = captains["match_id"].nunique() if not captains.empty else 0

    elapsed = (time.time() - t0) / 60
    log.info("Full scrape done in %.1f min: %d matches w/ incidents, %d w/ captains",
             elapsed, n_inc, n_cap)
    return {"incidents_matches": n_inc, "captain_matches": n_cap, "elapsed_min": elapsed}


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Sofascore events scraper")
    parser.add_argument("--test", action="store_true", help="Test with 5 matches only")
    parser.add_argument("--incidents", action="store_true", help="Scrape incidents only")
    parser.add_argument("--captains", action="store_true", help="Scrape captains only")
    parser.add_argument("--limit", type=int, default=None, help="Max matches to scrape")
    parser.add_argument("--force", action="store_true", help="Re-scrape matches even if already in parquet (used for backfill after schema fix)")
    parser.add_argument("--var-backfill", type=int, default=None, metavar="N_SEASONS",
                        help="Append VAR/inGamePenalty rows for Serie A matches of the last N seasons (resumable)")
    args = parser.parse_args()

    ids = get_match_ids()
    print(f"Total match IDs available: {len(ids)}")

    if args.var_backfill:
        mp = pd.read_parquet(_SOFASCORE_DIR.parent.parent / "parsed" / "match_id_mapping.parquet")
        sa = mp[mp["league"] == "serie_a"].dropna(subset=["sofascore_id"])
        seasons = sorted(sa["season"].unique())[-args.var_backfill:]
        ids = sa[sa["season"].isin(seasons)]["sofascore_id"].astype("int64").tolist()
        print(f"VAR backfill over {seasons}: fetched {backfill_var_incidents(ids)} matches")
        raise SystemExit(0)
    if args.test:
        print("\nTesting with 5 matches...")
        incidents = scrape_incidents(match_ids=ids[-5:], force=True)
        print(f"Incidents scraped: {len(incidents)}")
        if not incidents.empty:
            print(f"Types: {incidents['incident_type'].value_counts().to_dict()}")
        captains = scrape_captains(match_ids=ids[-5:], force=True)
        print(f"Captains found: {len(captains)}")
        if not captains.empty:
            print(captains.to_string())
    elif args.incidents:
        scrape_incidents(max_matches=args.limit, force=args.force)
    elif args.captains:
        scrape_captains(max_matches=args.limit, force=args.force)
    else:
        scrape_all()
