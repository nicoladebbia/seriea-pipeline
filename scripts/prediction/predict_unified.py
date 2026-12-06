#!/usr/bin/env python3
"""Upcoming fixtures, and the situation labels of a match.

``load_upcoming_matches`` is the Serie A fixture list every prediction run
starts from. ``identify_all_factors`` names what is true of a match (derby, a
side in form, the weather, the referee's record): labels for the page and for
the secondary market models. They move no 1X2 number.

Until 2026-12-05 this module was a second prediction engine: a table of typed
"factor lifts" (big stadium +15 points of home win, home favourite +12, a
stacking bonus for several at once) over typed base rates, served on its own
whenever the model engine failed to start and mixed into the 1X2 at 3.5% to
40% otherwise. On the 1X2 model's 1,274 walk-forward matches it scored a
log-loss of 1.0235 against the model's 0.9797 (z +4.9), and no share of it
over the model cleared the bar. See ENSEMBLE_WEIGHTS in
scripts/prediction/ensemble_prediction_engine.py.
"""

import json
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

from config.settings import DATA_DIR

# Fixture-source helpers live in scripts/utils/match_timing so the scheduler can
# import them without pulling in numpy/pandas. Re-exported here because this
# module is their oldest caller and the tests import them from both paths.
from scripts.utils.match_timing import (  # noqa: F401
    _dedup_key,
    _is_future,
    _load_sofascore_fixtures,
)

log = logging.getLogger(__name__)

HOME_SIDE_LABELS = ("big_stadium", "home_favorite", "big_home_favorite", "hot_home", "cold_away")
AWAY_SIDE_LABELS = ("away_favorite", "big_away_favorite", "hot_away", "cold_home")


def load_upcoming_matches() -> List[Dict]:
    """Load upcoming matches from all available sources, freshest source first.

    Every source is date-filtered. Before 2026-08-24 none of them were, and both
    sources were Odds-API-derived: with the key dead, ``matches.json`` was empty
    and ``manual_matches.json`` sat frozen on the previous season's final
    matchweek, so the pipeline emitted predictions for matches played three
    months earlier and still exited 0.

    Precedence note: ``manual_matches.json`` used to be described as "most
    reliable, has commence_time from Odds API". That is no longer true — it is
    the stalest link in the chain. Sofascore leads because it is refreshed
    independently of the Odds API. Do not restore the old order.
    """
    now = datetime.now(timezone.utc)
    matches: List[Dict] = []
    seen: set = set()

    def _absorb(candidates: List[Dict], source: str) -> None:
        kept = 0
        for m in candidates:
            if not isinstance(m, dict) or not m.get("home_team") or not m.get("away_team"):
                continue
            # This loader is Serie A only. The Sofascore fixture files carry
            # BOTH leagues; without this guard every SA prediction run also
            # predicted the EPL slate and wrote it into predictions.json
            # tagged serie_a — riding the per-file betting gate (2026-08-27).
            if m.get("league", "serie_a") != "serie_a":
                continue
            if not _is_future(m, now):
                continue
            key = _dedup_key(m)
            if key in seen:
                continue
            seen.add(key)
            matches.append(m)
            kept += 1
        if candidates:
            log.info("Upcoming: %d/%d usable from %s", kept, len(candidates), source)

    _absorb(_load_sofascore_fixtures(now), "the season calendar (ESPN)")

    manual_path = DATA_DIR / "upcoming" / "manual_matches.json"
    if manual_path.exists():
        try:
            with open(manual_path) as f:
                _absorb(json.load(f).get("matches", []), "manual file")
        except (OSError, ValueError, AttributeError) as e:
            log.warning("Could not read manual_matches.json: %s", e)

    scraped_path = DATA_DIR / "upcoming" / "matches.json"
    if scraped_path.exists():
        try:
            with open(scraped_path) as f:
                _absorb(json.load(f).get("matches", []), "odds api schedule")
        except (OSError, ValueError, AttributeError) as e:
            log.warning("Could not read upcoming/matches.json: %s", e)

    log.info("Upcoming: %d fixtures after date filter + dedup", len(matches))
    return matches


def identify_all_factors(
    match: Dict, form_data: Dict, weather_data: Dict, referee_data: Optional[Dict] = None
) -> Dict:
    """The situation labels of a match, by the side they speak for.

    From the form table (``current_form_calculator.identify_factors``), the
    weather forecast and the referee's record (``referee_integration``). No
    number is attached to a label here: what a label is worth is for a model
    that was scored with it to say.
    """
    home = match["home_team"]
    away = match["away_team"]
    key = f"{home} vs {away}"

    home_factors: List[str] = []
    away_factors: List[str] = []
    neutral_factors: List[str] = []

    for f in form_data.get("matchups", {}).get(key, {}).get("factors", []):
        if f in HOME_SIDE_LABELS:
            home_factors.append(f)
        elif f in AWAY_SIDE_LABELS:
            away_factors.append(f)
        elif f == "derby":
            neutral_factors.append(f)

    weather_impact = weather_data.get(key, {}).get("impact", {})
    neutral_factors.extend(weather_impact.get("factors", []))

    for f in ((referee_data or {}).get(key, {})).get("factors", []):
        if f == "home_fav_ref":
            home_factors.append(f)
        elif f == "away_fav_ref":
            away_factors.append(f)
        elif f in ("strict_ref", "lenient_ref"):
            neutral_factors.append(f)

    return {
        "home_factors": home_factors,
        "away_factors": away_factors,
        "neutral_factors": neutral_factors,
        "n_home_factors": len(home_factors),
        "n_away_factors": len(away_factors),
        "weather": weather_impact,
    }
