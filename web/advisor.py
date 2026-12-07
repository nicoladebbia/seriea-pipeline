"""AI Advisor Blueprint — Claude-powered Serie A betting intelligence.

Provides:
- SSE streaming chat endpoint with tool use loop
- data tools that hand the model the engine's files and the match record
- Zero-cost greeting from local data files
- Prompt caching for 90% discount on repeated system prompt
- Cost tracking to data/monitoring/chat_usage.json, read as the day's budget
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Blueprint, Response, jsonify, render_template, request

from scripts.betting.ledger import get_history_view
from scripts.utils.match_timing import now_local, now_utc

log = logging.getLogger(__name__)

advisor_bp = Blueprint("advisor", __name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
from config.settings import (
    DATA_DIR,
    LIVE_DIR,
    PARLAY_KELLY_FRACTION,
    UPCOMING_DIR,
    atomic_write_json,
    get_current_season,
)
from scripts.utils import service_code
from scripts.utils.json_utils import load_json_safe

# The chat's own spend, one row a day. Until 2026-12-07 this was DATA_DIR / "api_usage.json",
# which is the Odds API's credit ledger (scripts/data/odds_fetcher.USAGE_FILE): two ledgers
# in one file, each read whole and written back by its own process, so a chat answer could
# put back the credit count of before an odds fetch (the count the paid plan's stops read).
# Nobody saw it: the chat had not run since the rebuild.
USAGE_FILE = DATA_DIR / "monitoring" / "chat_usage.json"

# The web chat's budget for one day, in USD (CHAT_DAILY_USD in .env). A question costs
# 3 to 9 cents; the Telegram bot has its own (TG_AI_DAILY_USD, TG_AI_DAILY_CALLS).
CHAT_DAILY_USD_DEFAULT = 2.0

# One process (the dashboard) writes the usage file, from as many threads as it has chats.
_USAGE_LOCK = threading.Lock()
# The day's spend as THIS process counted it, {day: USD}: the budget's second source.
# The file is the first, and a file that cannot be written reads as nothing spent: a
# budget that reads nothing never closes.
_SPENT_HERE: dict[str, float] = {}

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _get_bankroll() -> dict:
    """Bankroll view from ledger.get_metrics() — the one computation.

    Key names kept for existing callers. bankroll_growth_pct and
    roi_on_stake_pct are SEPARATE named numbers — never conflate them.
    """
    try:
        from scripts.betting.ledger import get_metrics

        m = get_metrics(include_alerts=False)
    except (ImportError, OSError, ValueError, KeyError, TypeError):
        return {}
    mb, rec = m["bankroll"], m["record"]
    return {
        "current_bankroll": mb["current"],
        "initial_bankroll": mb["initial"],
        "peak_bankroll": mb["peak"],
        "lowest_bankroll": mb["lowest"],
        "available": mb["available"],
        "pending_stakes": mb["pending_stakes"],
        "drawdown_pct": mb["drawdown_pct"],
        "bankroll_growth_pct": mb["bankroll_growth_pct"],
        "roi_on_stake_pct": m["roi"]["all_time_pct"],
        "daily_pnl": m["periods"]["today"]["pnl"],
        "total_bets": rec["settled_n"],
        "total_wins": rec["won"],
        "current_streak": m["streak"]["streak_decisive"],
        "last_updated": m["meta"]["computed_at"],
        "source": "ledger.get_metrics()",
    }


# What people call a club. A name resolves only when its club is in this
# season's league, so a line for a club that went down costs nothing.
_NICKNAMES: dict[str, str] = {
    # Serie A
    "juve": "Juventus",
    "viola": "Fiorentina",
    "toro": "Torino",
    "samp": "Sampdoria",
    "ata": "Atalanta",
    "dea": "Atalanta",
    "grifone": "Genoa",
    # Premier League (resolves only while that league is active)
    "city": "Man City",
    "united": "Man United",
    "spurs": "Tottenham",
    "toffees": "Everton",
    "gunners": "Arsenal",
    "reds": "Liverpool",
    "blues": "Chelsea",
    "hammers": "West Ham",
    "magpies": "Newcastle",
    "saints": "Southampton",
    "foxes": "Leicester",
    "bees": "Brentford",
    "seagulls": "Brighton",
    "cherries": "Bournemouth",
    "eagles": "Crystal Palace",
    "forest": "Nottingham Forest",
    "cottagers": "Fulham",
    "villa": "Aston Villa",
    "lfc": "Liverpool",
    "mufc": "Man United",
    "mcfc": "Man City",
    "cfc": "Chelsea",
    "afc": "Arsenal",
    "thfc": "Tottenham",
}


_SEASON_CLUBS_UNKNOWN_SAID = False


def _season_clubs() -> set[str]:
    """The clubs a typed name is resolved against: this season's of every
    active league, as the record names them (the calendar and the match table:
    ``match_timing.clubs_of_season``).

    When neither file holds the season (unreadable, or the first days of
    August before the new calendar is listed) the answer is "cannot tell", and
    the chat does not then tell everybody "Team 'Inter' not found": a name is
    resolved against every club the name map knows, and the log says so once.
    The tool that reads the record afterwards says what it could not read.
    """
    global _SEASON_CLUBS_UNKNOWN_SAID
    from config import leagues as league_config
    from config.team_names import TEAM_NAME_MAP
    from scripts.utils.match_timing import clubs_of_season

    clubs: set[str] = set()
    for league in league_config.ACTIVE_LEAGUES:
        clubs |= clubs_of_season(league=league)
    if clubs:
        _SEASON_CLUBS_UNKNOWN_SAID = False
        return clubs
    if not _SEASON_CLUBS_UNKNOWN_SAID:
        _SEASON_CLUBS_UNKNOWN_SAID = True
        log.warning(
            "Neither the calendar nor the match table names this season's clubs: "
            "the chat resolves a club against every name on file until one of them does"
        )
    return set(TEAM_NAME_MAP.values())


def _resolve_team(query: str) -> str | None:
    """A club of this season by the name somebody typed, or None.

    The clubs are read, never typed: until 2026-12-06 they were two lists in
    ``config.team_names`` rolled by hand every August, one of them for a league
    that is no longer active, so a promoted club nobody had typed had no name
    in the chat. In order: the name as the canonical map knows it, a nickname,
    the one club whose name begins with what was typed, the one club that
    contains it. More than one fit is nobody: the old loop walked a set and
    answered with whichever club came first ("ven" was Venezia or Juventus).
    """
    from config.team_names import normalize_team

    clubs = _season_clubs()
    canonical = normalize_team(query)
    if canonical in clubs:
        return canonical
    q = query.lower().strip()
    if not q:
        return None
    if _NICKNAMES.get(q) in clubs:
        return _NICKNAMES[q]
    for fits in (
        [club for club in clubs if club.lower().startswith(q)],
        [club for club in clubs if q in club.lower()],
    ):
        if len(fits) == 1:
            return fits[0]
        if fits:
            return None
    return None


def _find_match(home: str, away: str, predictions: list) -> dict | None:
    """Find a match prediction by home/away team names."""
    h = _resolve_team(home)
    a = _resolve_team(away)
    if not h or not a:
        return None
    for p in predictions:
        if p.get("home_team") == h and p.get("away_team") == a:
            return p
    return None


# ---------------------------------------------------------------------------
# Tool handlers — inject pre-computed narratives
# ---------------------------------------------------------------------------


def _predicted_side(lineup: dict) -> dict:
    """What the model is told of one club's predicted line-up: the shape as a
    string (the file holds a dict), the eleven with each man's start %, and who
    is banned or listed injured."""
    shape = lineup.get("formation") or {}
    return {
        "formation": shape.get("predicted") if isinstance(shape, dict) else shape,
        "lineup": [
            {
                "name": p.get("name"),
                "position": p.get("position_label") or p.get("position"),
                "start_pct": p.get("start_pct"),
            }
            for p in lineup.get("predicted_xi", [])
        ],
        "unavailable": [
            {"name": u.get("name"), "reason": u.get("reason"), "detail": u.get("description")}
            for u in lineup.get("unavailable", [])
        ],
        "provisional": bool(lineup.get("provisional")),
    }


# ---------------------------------------------------------------------------
# The engine's verdicts: the one source of anything an answer calls a bet
# ---------------------------------------------------------------------------
# Asked "How is Inter doing?" on 2026-12-07 the Telegram chat ended on "take
# Under on totals" for a club whose away matches averaged 4.4 goals. The prompt
# asked for it (a "verdict" on every question, "Under is more likely. Check
# Under line for value", edge thresholds of its own) and the tools handed over
# the slip's real selections alone: with nothing selected, which is most days,
# the model had no verdict of the engine's to quote and wrote one itself. The
# tools now carry what the engine decided, whatever it was; the prompt's Rule 7
# names these fields and nothing else as bets.

_REJECTED_SHOWN = 8  # of the slip's rejections, in its own order (closest to the bar first)
_ANGLES_SHOWN = 8

_ENGINE_NOTE = (
    "Only these are bets. real: selected, staking real money. paper: selected, staking nothing (say its "
    "paper_reason). rejected: priced and refused (verdict near_miss = a positive edge under the bar min_edge; "
    "no_edge = the model is at or below the price). paper_angles: the pick engine's line for a match "
    "(label VALUE = the betting engine's own bet, see its stage and money; LEAN = a paper angle at a flat stake; "
    "NO_EDGE = nothing beats its price). On a LEAN, takeable_price false = an indicative price nobody can take "
    "now. A market or a side that none of these holds is not a bet: do not suggest one."
)


def _of_fixture(row: dict, fixture: tuple[str, str | None] | None) -> bool:
    """Is a slip or pick row about this fixture ("Home vs Away", its day)? A
    pair of clubs meets again every season: the day is part of the key."""
    if fixture is None:
        return True
    name, day = fixture
    if row.get("match") != name:
        return False
    if not day:
        return True  # the caller could not date the fixture: the clubs are all there is
    return str(row.get("date") or "")[:10] == str(day)[:10]  # a row with no day is nobody's


def _still_to_play(row: dict, now: datetime) -> bool:
    """Is the row's match still ahead? By its kickoff when the row carries one,
    else by its day (a match of today counts: the day does not say the hour).
    A row nobody can date is kept: the slip's own age is on the answer."""
    kickoff = str(row.get("kickoff") or row.get("kickoff_utc") or "")
    if kickoff:
        try:
            at = datetime.fromisoformat(kickoff.replace("Z", "+00:00"))
        except ValueError:
            at = None
        if at is not None:
            return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)) > now
    day = str(row.get("date") or "")[:10]
    return not day or day >= now_local().strftime("%Y-%m-%d")


def _slip_selection(row: dict) -> dict:
    return {
        "match": row.get("match"),
        "date": row.get("date"),
        "market": row.get("market"),
        "selection": row.get("selection"),
        "odds": row.get("best_odds"),
        "bookmaker": row.get("best_bookmaker"),
        "edge_pct": row.get("edge_pct"),
        "model_prob": row.get("model_prob"),
        "stake_pct": row.get("stake_pct"),
        "stake_amount": row.get("stake_amount"),
        "stake_note": row.get("stake_note") or None,
    }


def _angle_view(best: dict, now: datetime) -> dict:
    """A paper angle of the pick engine's: its numbers, and whether its price can be taken now."""
    from scripts.betting.betting_unified import price_is_takeable

    takeable = price_is_takeable(str(best.get("priced_at") or ""), now, str(best.get("price_source") or ""))[0]
    return {
        "bet_type": best.get("bet_type"),
        "selection": best.get("selection"),
        "player": best.get("player"),
        "model_pct": best.get("probability_pct"),
        "odds": best.get("odds"),
        "implied_pct": best.get("implied_pct"),
        "edge_pct": best.get("edge_pct"),
        "tier": best.get("tier"),
        "in_band": best.get("in_band"),
        "takeable_price": takeable,
        "money": "paper",
    }


_VALUE_MONEY = {
    "selected": "real: the betting engine's own selection, on the slip",
    "candidate": "none yet: a morning candidate, real only if the engine commits it at T-30",
}


def _paper_angles(fixture: tuple[str, str | None] | None, now: datetime) -> tuple[list[dict], str]:
    """(the pick engine's line per match, the state of its file): "ok",
    "no_file", or "stale" for a file older than the digest accepts or one nobody
    can date (a pick is a price, and an old price is not an angle). For one
    fixture every label is handed over, NO_EDGE included; for the slate only the
    matches still to be played where the pick engine found something.

    A VALUE line is the BETTING engine's verdict copied into the pick file
    (`picks.build_match_pick`): its `pick` has no price stamp of its own, and
    read like a LEAN it said the engine's real bet had a price nobody can take.
    It is handed over as what it is (`stage`, `money`), and the paper angle the
    pick engine keeps beside it (`lean`) as `paper_angle_beside_it`."""
    from scripts.pipeline.notify import PICKS_MAX_AGE_H

    doc = load_json_safe(UPCOMING_DIR / "picks.json")
    if not isinstance(doc, dict) or not doc:
        return [], "no_file"
    try:
        written = datetime.fromisoformat(str(doc.get("generated_at") or "").replace("Z", "+00:00"))
    except ValueError:
        return [], "stale"
    if written.tzinfo is None:
        written = written.replace(tzinfo=timezone.utc)
    if (now - written).total_seconds() > PICKS_MAX_AGE_H * 3600:
        return [], "stale"

    angles = []
    for row in doc.get("picks") or []:
        if not isinstance(row, dict) or not _of_fixture(row, fixture):
            continue
        label = row.get("label")
        best = row.get("pick") if isinstance(row.get("pick"), dict) else None
        if fixture is None and (label not in ("VALUE", "LEAN") or best is None or not _still_to_play(row, now)):
            continue
        angle: dict[str, Any] = {"match": row.get("match"), "date": row.get("date"), "label": label}
        if label == "VALUE" and best is not None:
            stage = str(row.get("stage") or "")
            angle.update(
                {
                    "stage": stage or None,
                    "bet_type": best.get("bet_type"),
                    "selection": best.get("selection"),
                    "model_pct": best.get("probability_pct"),
                    "odds": best.get("odds"),
                    "edge_pct": best.get("edge_pct"),
                    "money": _VALUE_MONEY.get(stage, "unknown: the pick file does not say where the engine stands"),
                }
            )
            beside = row.get("lean")
            if isinstance(beside, dict):
                angle["paper_angle_beside_it"] = _angle_view(beside, now)
        elif best is not None:
            angle.update(_angle_view(best, now))
        angle["reason"] = row.get("reason")
        angles.append(angle)
    return angles, "ok"


def _engine_verdicts(clubs: tuple[str, str] | None = None, day: str | None = None) -> dict:
    """What the betting engine and the pick engine decided, from their own files
    and nothing else: of one fixture when ``clubs`` (home, away) is given, of
    the slate otherwise. Read, never recomputed."""
    from scripts.betting.betting_unified import rejection_kind

    fixture = (f"{clubs[0]} vs {clubs[1]}", day) if clubs else None
    slip = load_json_safe(UPCOMING_DIR / "unified_bet_slip.json")
    slip = slip if isinstance(slip, dict) else {}

    now = now_utc()

    def rows(key: str) -> list[dict]:
        # of the slate, only what is still to be played: yesterday's match is not a bet to take
        return [
            row
            for row in slip.get(key) or []
            if isinstance(row, dict) and _of_fixture(row, fixture) and (fixture is not None or _still_to_play(row, now))
        ]

    refused = rows("near_misses")
    angles, angles_state = _paper_angles(fixture, now)
    verdicts: dict[str, Any] = {
        "slip_written_at": slip.get("generated_at"),
        "real": [_slip_selection(row) for row in rows("selected_bets")],
        "paper": [
            {**_slip_selection(row), "paper_reason": row.get("paper_reason") or None} for row in rows("paper_bets")
        ],
        "rejected": [
            {
                "match": row.get("match"),
                "date": row.get("date"),
                "market": row.get("market"),
                "selection": row.get("selection"),
                "model_prob": row.get("model_prob"),
                "edge_pct": row.get("edge_pct"),
                "min_edge": row.get("min_edge"),
                "verdict": rejection_kind(row),
            }
            for row in refused[:_REJECTED_SHOWN]
        ],
        "rejected_count": len(refused),
        "near_miss_count": sum(rejection_kind(row) == "near_miss" for row in refused),
        "paper_angles": angles if fixture else angles[:_ANGLES_SHOWN],
        "paper_angles_file": angles_state,
        "_note": _ENGINE_NOTE,
    }
    if not slip:
        verdicts["slip"] = "no slip on file: the engine has not priced the slate (it writes one at each run)"
    elif fixture and not (verdicts["real"] or verdicts["paper"] or verdicts["rejected"]):
        verdicts["slip"] = (
            "the slip holds nothing on this match: not priced in its last run, or no line of it had a model and a price"
        )
    return verdicts


def _tool_get_match_prediction(args: dict) -> str:
    home = args.get("home_team", "")
    away = args.get("away_team", "")

    # Fallback: if Claude passed a single "match" string, parse it
    if not home and not away:
        match_str = args.get("match", "")
        if " vs " in match_str:
            parts = match_str.split(" vs ", 1)
            home, away = parts[0].strip(), parts[1].strip()
        elif " - " in match_str:
            parts = match_str.split(" - ", 1)
            home, away = parts[0].strip(), parts[1].strip()

    preds_data = load_json_safe(UPCOMING_DIR / "predictions.json")
    predictions = preds_data.get("predictions", [])
    for p in predictions:
        p.setdefault("league", "serie_a")

    # Merge predictions from every other ACTIVE league (none on a Serie A-only system)
    from config.leagues import ACTIVE_LEAGUES

    for extra_league in [lg for lg in ACTIVE_LEAGUES if lg != "serie_a"]:
        extra_path = UPCOMING_DIR / f"predictions_{extra_league}.json"
        extra_raw = load_json_safe(extra_path)
        if extra_raw:
            extra_list = extra_raw.get("predictions", []) if isinstance(extra_raw, dict) else extra_raw
            for p in extra_list:
                p.setdefault("league", extra_league)
            predictions.extend(extra_list)

    match = _find_match(home, away, predictions)

    # If not found, try reversed (user might say "Pisa vs Como" when it's "Como vs Pisa")
    if not match and home and away:
        match = _find_match(away, home, predictions)

    if not match:
        # List available matches to help Claude self-correct
        available = [p.get("match", "") for p in predictions[:10]]
        return json.dumps(
            {
                "error": f"No prediction found for {home} vs {away}.",
                "available_matches": available,
                "hint": "Try using the exact match name from the available list. Format is 'Home vs Away'.",
            }
        )

    # The served 1X2, the number on the page. Until 2026-12-05 this tool
    # quoted the unweighted mean of every leg (the price and a typed factor
    # table among them) as "the exact numbers": a third set of probabilities,
    # on no page and scored by nothing.
    comp = match.get("component_predictions", {})
    served = match.get("probabilities") or {}
    p_home, p_draw, p_away = served.get("home"), served.get("draw"), served.get("away")
    if None in (p_home, p_draw, p_away):
        note = "No 1X2 on file for this match."
    else:
        # whose number it is: the gated 1X2 model's, or (no model on file for
        # this run) the xG models' Poisson standing in for it
        whose = (
            "They are the 1X2 model's"
            if match.get("one_x_two_source") == "model"
            else "The 1X2 model did not answer for this match, so they are the xG models' Poisson standing in for it"
        )
        note = (
            f"Probabilities: {match.get('home_team')} {p_home * 100:.1f}%, Draw {p_draw * 100:.1f}%, "
            f"{match.get('away_team')} {p_away * 100:.1f}%. Quote these EXACT numbers. {whose}; "
            "the bookmakers' price (market_implied) has been the better forecast out of sample, so a gap "
            "between the two is the model's opinion, not value."
        )

    result = {
        "match": match.get("match"),
        "home_team": match.get("home_team"),
        "away_team": match.get("away_team"),
        "predicted_outcome": match.get("predicted_outcome"),
        "home_win_probability": p_home,
        "draw_probability": p_draw,
        "away_win_probability": p_away,
        "_note": note,
        "one_x_two_source": match.get("one_x_two_source"),
        "market_implied": match.get("market_implied"),
        "probabilities": match.get("probabilities"),
        "confidence_level": match.get("confidence_level"),
        "home_xg": match.get("home_xg"),
        "away_xg": match.get("away_xg"),
        "component_methods": comp,
    }

    # What the engine decided on this match: the one source of anything the
    # answer may call a bet (the prompt's Rule 7 names these fields)
    h_canon = _resolve_team(home)
    a_canon = _resolve_team(away)
    result["engine"] = _engine_verdicts(
        clubs=(str(match.get("home_team")), str(match.get("away_team"))), day=match.get("date")
    )

    # Inject goal predictions (detailed)
    goals = load_json_safe(UPCOMING_DIR / "goal_predictions.json")
    match_str = f"{h_canon} vs {a_canon}"
    if isinstance(goals, dict):
        for key, m in (
            goals.get("predictions", {}).items()
            if isinstance(goals.get("predictions"), dict)
            else enumerate(goals.get("predictions", []))
        ):
            m_data = m if isinstance(m, dict) else {}
            if m_data.get("home_team") == h_canon or match_str in str(m_data.get("match", "")):
                result["goal_predictions"] = {
                    "expected_home_goals": m_data.get("expected_home_goals"),
                    "expected_away_goals": m_data.get("expected_away_goals"),
                    "expected_total": m_data.get("expected_total_goals"),
                    "over_1_5": m_data.get("over_1_5"),
                    "over_2_5": m_data.get("over_2_5"),
                    "over_3_5": m_data.get("over_3_5"),
                    # which trained O/U line the total and the other lines were read from
                    "total_from_line": m_data.get("total_from_line"),
                }
                break

    # Both teams to score: the extended-markets row (the xG models' score matrix,
    # scored at the base rate). Cards, corners and handicap margins have no model.
    ext = load_json_safe(UPCOMING_DIR / "extended_markets.json")
    ext_row = (ext.get("matches") or {}).get(match_str) if isinstance(ext, dict) else None
    bt = (ext_row or {}).get("btts") or {}
    if (bt.get("yes") or {}).get("prob") is not None:
        result["btts"] = {
            "btts_yes": bt["yes"]["prob"],
            "btts_no": (bt.get("no") or {}).get("prob"),
            "note": "base-rate grade: not an edge",
        }

    # Inject lineups (confirmed or predicted)
    confirmed = load_json_safe(UPCOMING_DIR / "confirmed_lineups.json")
    conf_matches = confirmed.get("matches", {})
    lineup_found = False
    for key, lu in conf_matches.items():
        if h_canon in key and a_canon in key:
            home_lu = lu.get("home_lineup", [])
            away_lu = lu.get("away_lineup", [])
            result["lineups"] = {
                "source": "confirmed",
                "home_formation": lu.get("home_formation"),
                "home_lineup": home_lu[:11] if isinstance(home_lu, list) else home_lu,
                "away_formation": lu.get("away_formation"),
                "away_lineup": away_lu[:11] if isinstance(away_lu, list) else away_lu,
                "home_bench": lu.get("home_bench", []),
                "away_bench": lu.get("away_bench", []),
            }
            lineup_found = True
            break

    if not lineup_found:
        predicted = load_json_safe(UPCOMING_DIR / "lineup_predictions.json")
        for key, lu in predicted.get("matches", {}).items():
            if h_canon in key and a_canon in key:
                home_data = lu.get("home_lineup", {})
                away_data = lu.get("away_lineup", {})
                if isinstance(home_data, dict) and isinstance(away_data, dict):
                    result["lineups"] = {
                        "source": "predicted",
                        # no passed gate = no start_pct on a man: the eleven is listed, nothing is claimed for it
                        "start_pct_measured": bool((predicted.get("gate") or {}).get("1", {}).get("passed")),
                        **{
                            f"{side}_{key}": value
                            for side, data in (("home", home_data), ("away", away_data))
                            for key, value in _predicted_side(data).items()
                        },
                    }
                break

    return json.dumps(result, default=str)


# ---------------------------------------------------------------------------
# The match record: what a tool reads, and why it has nothing to show
# ---------------------------------------------------------------------------

# The tables keep the paths they had before the rebuild; every row is ESPN's
# (CLAUDE.md, "2026-12 rebuild"). Until 2026-12-05 the player and team tools
# read four other sources' files, none of which exists any more, each inside a
# broad ``except``: a question came back "not found", or as a table of dashes
# and zeros beside another man's market value.
_RECORD_TABLES = {
    "players": ("external", "sofascore", "player_match_stats.parquet"),
    "incidents": ("external", "sofascore", "match_incidents.parquet"),
    "matches": ("parsed", "matches.parquet"),
}
_PLAYER_COLUMNS = ("season", "date", "team", "match_id", "player_id", "player_name", "minutes", "is_starter")
_MATCH_COLUMNS = ("match_date", "home_team", "away_team", "home_score", "away_score")
_UNREADABLE = "Say that this could not be read; do not fill it in from memory."
_RECORD_NOTE = (
    "Every number is the match record's (Serie A league matches; xG and xA are our own shot model's) or a dated "
    "Transfermarkt page's. null or '-' = the record holds no value: say it is not on file, never 0. The record "
    "counts goals, assists, shots, shots on target, fouls, fouls drawn, offsides, cards, a keeper's saves and "
    "goals conceded, minutes and starts, and nothing else per player."
)


class RecordUnreadable(Exception):
    """A table of the match record is not on disk, could not be read or lacks a
    column the tool needs. The message says which."""


def _record_table(name: str, needs: tuple[str, ...] = ()):
    """One table of the match record, read again only when it was rewritten.

    Raises ``RecordUnreadable`` with the reason: a tool that has nothing to
    show says which of "nothing there" and "could not read it" happened. A
    table with no rows is a build that went wrong, not a league nobody played
    in. The frame is shared with every other reader: never assign into it."""
    from scripts.analysis.player_history import _table

    where = "/".join(("data", *_RECORD_TABLES[name]))
    try:
        frame = _table(DATA_DIR.joinpath(*_RECORD_TABLES[name]))
    except FileNotFoundError:
        raise RecordUnreadable(f"{where} is not on disk") from None
    except Exception as e:  # noqa: BLE001 - pyarrow raises its own types for a damaged file
        raise RecordUnreadable(f"{where} could not be read: {e}") from e
    missing = [column for column in needs if column not in frame.columns]
    if missing:
        raise RecordUnreadable(f"{where} has no column {', '.join(missing)}")
    if frame.empty:
        raise RecordUnreadable(f"{where} holds no rows")
    return frame


def _latest_season(players) -> str | None:
    """The latest season the player table has a match in. A row there is a man
    who played, so this is a season with results: in August the calendar's
    season (``get_current_season``) has none yet."""
    seasons = players["season"].dropna().astype(str)
    return str(seasons.max()) if len(seasons) else None


def _club_in_record(query: str, frame) -> str | None:
    """A club as the record names it: one of this season's (``_resolve_team``),
    or any club with a row in ``frame``. A club that went down is still seasons
    of matches, and a player's own history names it."""
    from config.team_names import normalize_team

    club = _resolve_team(query)
    if club:
        return club
    name = normalize_team(query)
    return name if name and (frame["team"] == name).any() else None


def _rows_of_match(frame, match_id):
    """One match's rows of a record table. The shots table types its match id
    as a string and the others as an int (build_espn_record.TABLES): the
    column's own dtype decides how the id is compared."""
    import pandas as pd

    key = int(match_id) if pd.api.types.is_integer_dtype(frame["match_id"]) else str(match_id)
    return frame[frame["match_id"] == key]


# What the team tool says of each scorer: the player page's own totals.
_SCORER_KEYS = ("matches", "starts", "minutes", "goals", "assists", "xg", "xa", "total_shots", "goals_per_90")


def _club_scorers(players, team: str, season: str) -> list[dict]:
    """Every man with a league match for ``team`` in ``season``, with the
    totals his player page shows (``match_record.player_totals``), most goals
    first. A man is his player id: two men can carry one name."""
    from web.match_record import player_totals

    rows = players[(players["season"].astype(str) == season) & (players["team"] == team)]
    squad = []
    for _, his in rows.sort_values("date").groupby("player_id"):
        totals = player_totals(his, keeper=False)
        squad.append({"player": str(his["player_name"].iloc[-1]), **{key: totals[key] for key in _SCORER_KEYS}})
    squad.sort(key=lambda man: (-(man["goals"] or 0), -(man["assists"] or 0), man["player"]))
    return squad


def _club_results(matches, team: str, limit: int = 8) -> list[dict]:
    """The club's last played league matches, newest first, from the match
    table. A row with no score is a fixture, not a result."""
    from web.match_record import decimal

    played = matches[
        ((matches["home_team"] == team) | (matches["away_team"] == team))
        & matches["home_score"].notna()
        & matches["away_score"].notna()
    ].sort_values("match_date", ascending=False)
    results = []
    for _, row in played.head(limit).iterrows():
        at_home = row["home_team"] == team
        home, away = int(row["home_score"]), int(row["away_score"])
        scored, conceded = (home, away) if at_home else (away, home)
        xg_home, xg_away = decimal(row.get("home_xg")), decimal(row.get("away_xg"))
        results.append(
            {
                "date": str(row["match_date"])[:10],
                "match": f"{row['home_team']} vs {row['away_team']}",
                "score": f"{home}-{away}",
                "venue": "home" if at_home else "away",
                "outcome": "win" if scored > conceded else "loss" if scored < conceded else "draw",
                "xg_for": xg_home if at_home else xg_away,
                "xg_against": xg_away if at_home else xg_home,
            }
        )
    return results


# current_form.json's words for a count: a page's chip, never a chat's sentence
_FORM_LABELS = ("form_status", "home_form_status", "away_form_status")


def _tool_get_team_detail(args: dict) -> str:
    """A club: table row, form, this season's scorers and its last results.
    The scorers and the results are the match record's; ``record`` says whether
    both tables were read."""
    team_q = args.get("team", "")
    team = _resolve_team(team_q)
    if not team:
        return json.dumps({"error": f"Team '{team_q}' not found."})

    result: dict[str, Any] = {"team": team}

    # Standings
    standings = load_json_safe(UPCOMING_DIR / "standings.json")
    team_standing = standings.get("standings", {}).get(team)
    if team_standing:
        result["standings"] = team_standing

    # Form
    form_data = load_json_safe(UPCOMING_DIR / "current_form.json")
    team_form = form_data.get("teams", {}).get(team)
    if isinstance(team_form, dict) and team_form:
        # The counts, without the file's words for them (hot / cold / normal by a
        # typed points-a-game bar): handed the label, the chat quoted it ("home
        # form is tagged hot", 2026-12-07).
        result["form"] = {key: value for key, value in team_form.items() if key not in _FORM_LABELS}
        result["form"]["_note"] = (
            "total_* and goals_* count the last `last_n` matches; home_* and away_* count the last home and "
            "the last away matches, a different set."
        )

    problems = []
    try:
        players = _record_table("players", _PLAYER_COLUMNS)
        season = _latest_season(players) or get_current_season()
        squad = _club_scorers(players, team, season)
        result["scorers_season"] = season
        result["top_scorers"] = [man for man in squad if man["goals"]][:5]
        result["top_assisters"] = [
            {key: man[key] for key in ("player", "assists", "goals", "xa", "minutes")}
            for man in sorted(squad, key=lambda man: -(man["assists"] or 0))
            if man["assists"]
        ][:3]
    except RecordUnreadable as e:
        problems.append(f"scorers: {e}")
    try:
        result["recent_results"] = _club_results(_record_table("matches", _MATCH_COLUMNS), team)
    except RecordUnreadable as e:
        problems.append(f"recent results: {e}")
    result["record"] = "unreadable" if problems else "ok"
    if problems:
        result["record_detail"] = f"{'; '.join(problems)}. {_UNREADABLE}"
    result["_note"] = _RECORD_NOTE

    return json.dumps(result, default=str)


# How much of the player page's payload a chat answer is handed.
_LAST_MATCHES = 8
_CANDIDATES = 8  # of the men an ambiguous question could mean; the rest are counted
_LOG_KEYS = (
    "date",
    "is_starter",
    "minutes",
    "goals",
    "assists",
    "total_shots",
    "shots_on_target",
    "xg",
    "xa",
    "yellow_cards",
    "red_cards",
)
_SEASON_KEYS = ("season", "matches", "starts", "minutes", "goals", "assists", "xg", "xa")
_KEEPER_LOG_KEYS = ("saves", "goals_conceded")
_KEEPER_KEYS = (*_KEEPER_LOG_KEYS, "clean_sheets")
_PLAYER_NOTE = (
    _RECORD_NOTE + " season_stats is his last season with a league match (played_this_season: is it the current "
    "one). A per-90 rate is null under ninety minutes. market_value_season dates the value; contract_until is "
    "this season's squad page only; arrival is his own signing at his current club. No wage data."
)


def _name_words(name) -> tuple[str, ...]:
    """A name as the words a question is matched on: no case, no accents, the
    letters no accent can be stripped from spelled plainly (``lineup_predictor.
    _fold``: Højlund is "hojlund", Yıldız "yildiz"), a hyphen is a space and an
    apostrophe nothing (M'Bala is "mbala")."""
    from scripts.prediction.lineup_predictor import _fold

    return tuple(_fold(name).replace("-", " ").replace("'", "").replace("\u2019", "").split())


def _fits(asked: tuple[str, ...], words: tuple[str, ...]) -> bool:
    """Is every word of the question in the name? A single letter is an
    initial: it stands for a word of the name that begins with it."""
    return all(any(word.startswith(one) for word in words) if len(one) == 1 else one in words for one in asked)


def _find_player(record, query: str, team: str | None, season: str | None):
    """Who a chat question means: ``((club, name as the record lists him), [])``,
    or ``(None, the men it could mean)``, the one who played last first.

    A page link carries a name the record wrote; a chat question is free text
    over three thousand names, so this is stricter than the page's matcher. A
    man fits when every word of the question is in his name, and the answer is
    a man only when one man is left, asked in this order:

    1. the men listed under exactly these words with a match in ``season``;
    2. the men listed under exactly these words whenever they played, together
       with the men of ``season`` the words fit;
    3. everybody the words fit.

    More than one at a step names them all and picks nobody: "Martinez" at
    Inter is Lautaro and Josep (the old lookup answered with one man's matches
    beside the other's market value), "Robinho" is the one who stopped in 2014
    and Robinho Junior, "Lopez" is seven men. A man is his player id; one name
    on two ids (13 in the record) is two men.

    With a club the page's rule comes first: a name as the record writes it is
    the man who played there last under it. Every man is reached by his own
    name and a club of his (measured on all 3,152), also "Pedro" at Fiorentina,
    whose whole name is one word of a later team-mate's."""
    asked = _name_words(query)
    pool = record if team is None else record[record["team"] == team]
    if not asked or pool.empty:
        return None, []
    latest = (
        pool[["player_id", "player_name", "team", "date", "season"]]
        .sort_values("date")
        .groupby("player_id")
        .tail(1)
        .sort_values("date", ascending=False)
    )
    fits = []
    for row in latest.itertuples(index=False):
        words = _name_words(row.player_name)
        if _fits(asked, words):
            fits.append(
                {
                    "name": str(row.player_name),
                    "team": str(row.team),
                    "last_match": str(row.date)[:10],
                    "exact": words == asked,
                    "now": str(row.season) == season,
                }
            )
    exact = [man for man in fits if man["exact"]]
    if team is not None and exact:
        return (exact[0]["team"], exact[0]["name"]), []
    for men in ([man for man in exact if man["now"]], [man for man in fits if man["exact"] or man["now"]], fits):
        if len(men) == 1:
            return (men[0]["team"], men[0]["name"]), []
        if men:
            return None, [{key: man[key] for key in ("name", "team", "last_match")} for man in men]
    return None, []


def _scoreline(match: dict) -> str:
    """ "Inter 2-1 Parma" from a line of the page's match log; the two clubs
    alone when the record holds no score for the match."""
    home, away = match["home_score"], match["away_score"]
    score = "vs" if home is None or away is None else f"{home}-{away}"
    return f"{match['home_team']} {score} {match['away_team']}"


def _player_answer(query: str, page: dict) -> dict:
    """The player page's payload as a chat answer is handed it: the same
    numbers, the log cut to his last matches, one line per season at a club."""
    profile = page["player"]
    keeper = bool(profile.get("is_gk"))
    answer: dict[str, Any] = {
        "query": query,
        "record": page["record"],
        "transfermarkt": page["transfermarkt"],
        "_note": _PLAYER_NOTE,
        "current_season": page["current_season"],
        "player": profile,
    }
    if page.get("transfermarkt_arrival"):
        answer["transfermarkt_arrival"] = page["transfermarkt_arrival"]
    if page["record"] != "ok":
        answer["record_detail"] = (
            f"The match record holds no league match of a player called '{profile['name']}' at {profile['team']}. "
            "Say so. Anything under `player` is his club's Transfermarkt squad page."
        )
        return answer

    stats = page["season_stats"]
    career = page["career"]
    extra = _KEEPER_KEYS if keeper else ()
    answer["played_this_season"] = stats.get("season") == page["current_season"]
    answer["season_stats"] = stats
    answer["last_matches"] = [
        {"match": _scoreline(match), **{key: match[key] for key in _LOG_KEYS + (_KEEPER_LOG_KEYS if keeper else ())}}
        for match in page["match_log"][:_LAST_MATCHES]
    ]
    answer["last_10_matches"] = {key: career["recent"].get(key) for key in _SEASON_KEYS[1:] + extra}
    answer["career"] = {key: value for key, value in career.items() if key != "recent"}
    answer["seasons_without_a_league_match"] = [season for gap in page["career_gaps"] for season in gap["seasons"]]
    answer["market_value_history"] = page["market_value_history"]
    # last: a long career is cut from the end (Telegram at 6,000 characters), and
    # what goes is the oldest seasons of the oldest club
    answer["clubs"] = [
        {
            "team": club["team"],
            "first_season": club["first_season"],
            "last_season": club["last_season"],
            "matches": club["total_matches"],
            "seasons": [{key: line.get(key) for key in _SEASON_KEYS + extra} for line in club["by_season"]],
        }
        for club in page["career_history"]
    ]
    return answer


def _tool_get_player_stats(args: dict) -> str:
    """One player, from the match record: the payload his page is built from
    (``web.match_record.player_payload``), cut to what a chat answer needs.

    ``record`` in the answer is "ok", "no_player", "ambiguous" (the question
    is not one man's name: who it could be is listed, nobody is picked) or
    "unreadable"."""
    from web.match_record import player_payload

    query = str(args.get("player") or "").strip()
    team_q = str(args.get("team") or "").strip()
    if not query:
        return json.dumps({"error": "Please provide a player name."})

    try:
        record = _record_table("players", _PLAYER_COLUMNS)
    except RecordUnreadable as e:
        return json.dumps({"query": query, "record": "unreadable", "record_detail": f"{e}. {_UNREADABLE}"})
    team = _club_in_record(team_q, record) if team_q else None
    if team_q and not team:
        return json.dumps({"query": query, "error": f"No club called '{team_q}' in the match record."})

    found, candidates = _find_player(record, query, team, _latest_season(record))
    if found is None and candidates:
        return json.dumps(
            {
                "query": query,
                "record": "ambiguous",
                "candidates": candidates[:_CANDIDATES],
                **({"more_candidates": len(candidates) - _CANDIDATES} if len(candidates) > _CANDIDATES else {}),
                "record_detail": "The record has no single player of exactly this name; `candidates` lists who it "
                "could be. Ask which one is meant, or call again with a candidate's full name (and `team` when two "
                "share it). Do not pick one and do not mix their numbers.",
            },
            default=str,
        )
    if found is None and team is None:
        return json.dumps(
            {
                "query": query,
                "record": "no_player",
                "record_detail": f"The match record holds no player called '{query}'. Say so. A signing with no "
                "league match yet is only on his club's squad page: call again with `team`.",
            }
        )
    # With a club and nobody found the payload still looks on that club's
    # Transfermarkt squad page: a signing who has not played yet is there.
    club, name = found if found is not None else (team, query)
    page = player_payload(
        record,
        club,
        name,
        get_current_season(),
        directory=load_json_safe(DATA_DIR / "features" / "player_metadata.json"),
        transfermarkt=DATA_DIR / "external" / "transfermarkt",
    )
    return json.dumps(_player_answer(query, page), default=str)


def _tool_get_h2h(args: dict) -> str:
    t1 = _resolve_team(args.get("team1", ""))
    t2 = _resolve_team(args.get("team2", ""))
    if not t1 or not t2:
        return json.dumps({"error": "Could not resolve team names."})

    h2h_data = load_json_safe(UPCOMING_DIR / "h2h_upcoming.json")
    h2h_list = h2h_data.get("h2h", [])
    if isinstance(h2h_list, list):
        for entry in h2h_list:
            teams = entry.get("teams", entry.get("match", ""))
            if isinstance(teams, str) and t1 in teams and t2 in teams:
                return json.dumps({"teams": [t1, t2], "h2h": entry}, default=str)

    return json.dumps({"teams": [t1, t2], "h2h": None, "note": "No H2H data available."})


def _tool_get_value_bets(args: dict) -> str:
    """The engine's verdicts on the slate (``_engine_verdicts``): the real
    selections by day as before, and with them what it kept on paper, what it
    refused and the pick engine's paper angles. The tool handed over the real
    selections alone: on a day with none, the answer to "what should I bet"
    had nothing of the engine's in it."""
    verdicts = _engine_verdicts()
    today = now_local().strftime("%Y-%m-%d")
    today_bets = [bet for bet in verdicts["real"] if bet.get("date") == today]
    future_bets = [bet for bet in verdicts["real"] if bet.get("date") != today]
    slip = load_json_safe(UPCOMING_DIR / "unified_bet_slip.json")

    result = {
        "generated_at": verdicts["slip_written_at"],
        "today": today,
        "today_bets": today_bets,
        "today_count": len(today_bets),
        "future_bets": future_bets[:5],
        "future_count": len(future_bets),
        "total_bets": len(verdicts["real"]),
        "paper_bets": verdicts["paper"],
        "rejected": verdicts["rejected"],
        "rejected_count": verdicts["rejected_count"],
        "near_miss_count": verdicts["near_miss_count"],
        "paper_angles": verdicts["paper_angles"],
        "paper_angles_file": verdicts["paper_angles_file"],
        "summary": slip.get("summary", {}) if isinstance(slip, dict) else {},
        "_note": (
            f"Today is {today}. today_bets and future_bets stake real money: only today_bets are for action now. "
            + verdicts["_note"]
        ),
    }
    if "slip" in verdicts:
        result["slip"] = verdicts["slip"]

    return json.dumps(result, default=str)


# The columns of a played match's team sheet: (heading, the record's column).
_SHEET_COLUMNS = (
    ("Min", "minutes"),
    ("G", "goals"),
    ("A", "assists"),
    ("Shots", "total_shots"),
    ("SoT", "shots_on_target"),
    ("xG", "xg"),
    ("xA", "xa"),
    ("Fouls", "fouls"),
    ("Fouled", "was_fouled"),
    ("Offside", "offsides"),
    ("YC", "yellow_cards"),
    ("RC", "red_cards"),
    ("Saves", "saves"),
)


def _team_sheet(team: str, men: list[dict]) -> str:
    """One side of a played match as a table: every man the record has a row
    for, starters first. '-' is a count the record does not hold for him."""
    lines = [
        f"### {team}",
        "| Player | Pos | XI | " + " | ".join(heading for heading, _ in _SHEET_COLUMNS) + " |",
        "|" + "---|" * (3 + len(_SHEET_COLUMNS)),
    ]
    for man in men:
        cells = ["-" if man[column] is None else str(man[column]) for _, column in _SHEET_COLUMNS]  # None: not on file
        role = "XI" if man["is_starter"] else "sub"
        lines.append(f"| {man['name']} | {man['position'] or '-'} | {role} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _minute(event: dict) -> str:
    return f"{event['minute']}+{event['added_time']}'" if event["added_time"] else f"{event['minute']}'"


def _tool_get_match_players(args: dict) -> str:
    """Both team sheets and the events of a PLAYED match, from the match record
    (the match page's own builders, ``web.match_record``). With two clubs it is
    their most recent meeting, whoever was at home; with one, that club's most
    recent match. ``record`` is "ok", "no_match" or "unreadable"."""
    from web.match_record import match_events, match_players, whole

    home_q = str(args.get("home") or "").strip()
    away_q = str(args.get("away") or "").strip()
    date_q = str(args.get("date") or "").strip()  # optional YYYY-MM-DD
    if not home_q and not away_q:
        return json.dumps({"error": "Provide at least one team name (home or away)."})

    try:
        players = _record_table("players", (*_PLAYER_COLUMNS, "home_team", "away_team", "is_home"))
    except RecordUnreadable as e:
        return json.dumps({"record": "unreadable", "record_detail": f"{e}. {_UNREADABLE}"})
    clubs = []
    for asked in (home_q, away_q):
        if asked:
            club = _club_in_record(asked, players)
            if not club:
                return json.dumps({"error": f"No club called '{asked}' in the match record."})
            clubs.append(club)
    if len(clubs) == 2 and clubs[0] == clubs[1]:
        return json.dumps({"error": f"home and away are both {clubs[0]}: name two clubs, or one."})

    if len(clubs) == 2:
        played = players["home_team"].isin(clubs) & players["away_team"].isin(clubs)
    else:
        played = (players["home_team"] == clubs[0]) | (players["away_team"] == clubs[0])
    if date_q:
        played &= players["date"].astype(str).str[:10] == date_q
    meetings = players[played]
    if meetings.empty:
        return json.dumps(
            {
                "record": "no_match",
                "record_detail": f"The player table holds no played match of {' and '.join(clubs)}"
                + (f" on {date_q}" if date_q else "")
                + f" (its first season is {players['season'].dropna().astype(str).min()})."
                + " Say so; for a fixture still to play use get_match_prediction or get_match_scorers.",
            }
        )

    last = meetings.sort_values("date").iloc[-1]
    rows = _rows_of_match(players, last["match_id"])
    home_team, away_team = str(last["home_team"]), str(last["away_team"])
    match_date = str(last["date"])[:10]
    home_score, away_score = whole(last.get("home_score")), whole(last.get("away_score"))
    sheet = match_players(rows)
    result: dict[str, Any] = {
        "record": "ok",
        "match": f"{home_team} vs {away_team}",
        "date": match_date,
        "season": str(last["season"]),
        "score": None if home_score is None or away_score is None else f"{home_score}-{away_score}",
        "_note": "COPY THE NUMBERS EXACTLY. " + _RECORD_NOTE,
    }

    # The same two clubs may have a fixture still to play: this sheet is not it.
    if len(clubs) == 2:
        fixtures = load_json_safe(UPCOMING_DIR / "predictions.json").get("predictions", [])
        for fixture in fixtures if isinstance(fixtures, list) else []:
            if {fixture.get("home_team"), fixture.get("away_team")} == set(clubs) and str(
                fixture.get("date") or ""
            ) > match_date:
                result["not_yet_played"] = {
                    "match": f"{fixture.get('home_team')} vs {fixture.get('away_team')}",
                    "date": fixture.get("date"),
                    "note": f"These sheets are the match the clubs PLAYED on {match_date}, not this fixture. "
                    "For the fixture use get_match_scorers and get_match_prediction.",
                }
                break

    result["home_team_sheet"] = _team_sheet(home_team, sheet["home"])
    result["away_team_sheet"] = _team_sheet(away_team, sheet["away"])

    try:
        incidents = _record_table("incidents", ("match_id", "incident_type"))
        events = match_events(_rows_of_match(incidents, last["match_id"]))
    except RecordUnreadable as e:
        result["events_detail"] = f"{e}. {_UNREADABLE}"
        return json.dumps(result, default=str)

    def side(event: dict) -> str:
        return home_team if event["is_home"] else away_team

    result["goals"] = [
        {
            "minute": _minute(goal),
            "team": side(goal),  # the side it counted for: an own goal is the beneficiary's
            "scorer": goal["player"],
            **({"assist": goal["assist"]} if goal["assist"] else {}),
            **({"type": goal["type"]} if goal["type"] != "regular" else {}),
        }
        for goal in events["goals"]
    ]
    result["cards"] = [
        {"minute": _minute(card), "team": side(card), "player": card["player"], "card": card["card_type"]}
        for card in events["cards"]
    ]
    result["substitutions"] = [
        {"minute": _minute(sub), "team": side(sub), "on": sub["player_in"], "off": sub["player_out"]}
        for sub in events["substitutions"]
    ]
    return json.dumps(result, default=str)


def _tool_get_live_matches(args: dict) -> str:
    """Get live match data from today's matchday file."""
    today = now_local().strftime("%Y-%m-%d")
    matchday = load_json_safe(LIVE_DIR / f"{today}.json")

    if not matchday or not matchday.get("matches"):
        # Try yesterday (late matches may still be in yesterday's file)
        from datetime import timedelta

        yesterday = (now_local() - timedelta(days=1)).strftime("%Y-%m-%d")
        matchday = load_json_safe(LIVE_DIR / f"{yesterday}.json")
        if not matchday or not matchday.get("matches"):
            return json.dumps({"status": "No live match data available for today."})

    matches = matchday.get("matches", {})
    result = []
    for key, m in matches.items():
        status = m.get("status", "unknown")
        match_info = {
            "match": key,
            "home_team": m.get("home_team"),
            "away_team": m.get("away_team"),
            "status": status,
            "score": m.get("final_score")
            or (m.get("snapshots", [{}])[-1].get("score") if m.get("snapshots") else None),
        }
        # Add current minute estimate from latest snapshot
        if m.get("snapshots"):
            latest = m["snapshots"][-1]
            match_info["minute"] = latest.get("min")
            match_info["current_odds"] = latest.get("avg_odds")
        # Add pre-match odds
        if m.get("pre_match_odds"):
            match_info["pre_match_odds"] = m["pre_match_odds"]
        # Add key events (goals, red cards)
        events = m.get("live_events", [])
        key_events = [e for e in events if e.get("type") in ("goal", "card") and e.get("card_type", "") != "yellow"]
        if key_events:
            match_info["key_events"] = key_events[:10]
        # Add live stats summary
        if m.get("live_stats"):
            stats = m["live_stats"]
            match_info["stats"] = {
                "possession": stats.get("possession"),
                "xg": stats.get("xg"),
                "shots": stats.get("shots"),
                "corners": stats.get("corners"),
            }
        # Add bet tracking
        bet_tracking = matchday.get("bet_tracking", [])
        match_bets = [b for b in bet_tracking if key in b.get("match", "")]
        if match_bets:
            match_info["bets"] = [
                {
                    "market": b.get("market"),
                    "selection": b.get("selection"),
                    "odds": b.get("placed_odds"),
                    "status": b.get("status"),
                }
                for b in match_bets
            ]
        result.append(match_info)

    return json.dumps(
        {"date": matchday.get("date", today), "matches": result, "polls": matchday.get("polls", 0)}, default=str
    )


def _tool_get_results(args: dict) -> str:
    """Get recent match results and settled bets."""
    date_filter = args.get("date", "")  # optional YYYY-MM-DD filter

    # Match results
    results_data = load_json_safe(UPCOMING_DIR / "results.json")
    results = results_data.get("results", {})
    if isinstance(results, dict):
        results_list = list(results.values())
    elif isinstance(results, list):
        results_list = results
    else:
        results_list = []

    # Filter by date if provided
    def day_of_result(r: dict) -> str:
        # `day` is the field the results writer keys a result's date on (and the
        # one result_is_for_bet reads); the kickoff stamp can be blank
        return str(r.get("day") or r.get("commence_time") or r.get("date") or "")[:10]

    if date_filter:
        results_list = [r for r in results_list if date_filter in day_of_result(r)]

    formatted = []
    for r in results_list:
        formatted.append(
            {
                "match": r.get("match", f"{r.get('home_team', '?')} vs {r.get('away_team', '?')}"),
                "home_team": r.get("home_team"),
                "away_team": r.get("away_team"),
                "score": f"{r.get('home_score', '?')}-{r.get('away_score', '?')}",
                "result": r.get("result"),
                "date": day_of_result(r),
                "total_goals": r.get("total_goals"),
                "btts": r.get("btts"),
            }
        )

    # Settled bets for those matches
    history = get_history_view()
    settled = (
        history.get("settled_bets", []) if isinstance(history, dict) else history if isinstance(history, list) else []
    )

    # The settled bets of THOSE matches. A fixture comes round every season:
    # the result of this week's Genoa v Torino carried last season's bet on
    # the same two clubs ("you bet on that match and won") until 2026-12-07.
    # The day must agree too, by the rule the settlement uses.
    from scripts.betting.bet_journal import result_is_for_bet

    day_of = {r["match"]: r["date"] for r in formatted}
    relevant_bets = []
    for b in settled:
        bet_match = b.get("match", "")
        bet_date = str(b.get("date") or "")[:10]
        # a result or a bet nobody can date is nobody's (result_is_for_bet
        # takes an undated one as matching, for the settlement's old shapes)
        of_a_listed_result = (
            bool(day_of.get(bet_match)) and bool(bet_date) and result_is_for_bet({"day": day_of[bet_match]}, bet_date)
        )
        if (date_filter and date_filter in bet_date) or of_a_listed_result:
            relevant_bets.append(
                {
                    "match": bet_match,
                    "market": b.get("market"),
                    "selection": b.get("selection"),
                    "odds": b.get("odds"),
                    "stake": b.get("stake"),
                    "status": b.get("status"),
                    "profit": b.get("profit", b.get("profit_loss", 0)),
                }
            )

    return json.dumps(
        {
            "fetched_at": results_data.get("fetched_at"),
            "total_results": len(formatted),
            "results": formatted,
            "settled_bets": relevant_bets[-20:],  # last 20 relevant
        },
        default=str,
    )


def _tool_get_bankroll_status(args: dict) -> str:
    try:
        from scripts.betting.ledger import get_metrics

        m = get_metrics()
    except (ImportError, OSError, ValueError, KeyError, TypeError) as e:
        return json.dumps({"error": f"ledger unavailable: {e}"})

    mb, rec, roi, streak = m["bankroll"], m["record"], m["roi"], m["streak"]
    result: dict[str, Any] = {
        "current_bankroll": mb["current"],
        "initial_bankroll": mb["initial"],
        "peak_bankroll": mb["peak"],
        "lowest_bankroll": mb["lowest"],
        "available_after_pending": mb["available"],
        "pending_bets": mb["pending_n"],
        "pending_stakes": mb["pending_stakes"],
        "drawdown_pct": mb["drawdown_pct"],
        "max_drawdown_pct": mb["max_drawdown_pct"],
        "bankroll_growth_pct": mb["bankroll_growth_pct"],
        "roi_pct": roi["all_time_pct"],  # ROI on stake — NOT bankroll growth
        "rolling_roi_pct": roi["rolling_pct"],
        "rolling_n": roi["rolling_n"],
        "daily_pnl": m["periods"]["today"]["pnl"],
        "last_betting_day": m["periods"]["last_betting_day"],
        "total_bets": rec["settled_n"],
        "total_wins": rec["won"],
        "win_rate_decisive": rec["win_rate_decisive"],
        "current_streak": streak["streak_decisive"],
        "last_updated": m["meta"]["computed_at"],
        "alerts": m["alerts"],
    }

    # The last week by match day, from the same ledger payload (days with a
    # settled bet only). Until 2026-12-06 this was the last ten rows of
    # pnl_history.json, a snapshot file the settlement job appended to: a
    # second count, with a "bankroll" read under two keys the rows never had.
    result["last_7_days"] = [
        {"date": day["date"], "settled": day["n"], "won": day["won"], "lost": day["lost"], "profit": day["pnl"]}
        for day in m["periods"]["last_7_days"]["per_day"]
        if day["n"]
    ]

    # CLV — per-bet clv_pct from the payload (the one CLV definition)
    if m["clv"]["n"]:
        result["clv"] = {
            "avg_clv_pct": m["clv"]["avg_pct"],
            "total_tracked": m["clv"]["n"],
            "positive_rate_pct": m["clv"]["positive_rate"],
            # only these name the book and the time their closing price was read at
            "with_a_dated_source": m["clv"]["sourced_n"],
        }

    # Win rate by market — from the payload
    result["market_breakdown"] = {
        k: {
            "wins": g["won"],
            "losses": g["lost"],
            "total": g["won"] + g["lost"],
            "profit": g["profit"],
            "win_rate": round(g["won"] / max(g["won"] + g["lost"], 1) * 100, 1),
            "roi_pct": g["roi_pct"],
        }
        for k, g in roi["by_market"].items()
    }

    return json.dumps(result, default=str)


def _tool_get_betting_performance(args: dict) -> str:
    """The real-money record as the ledger holds it, and what the gate says of
    each market that bets.

    Until 2026-12-06 this tool made a pass of its own over the journal file:
    win rates by "confidence" label and by edge bucket, a best and a worst
    "pattern" (market x label, from three bets up), each settled bet joined
    back to the journal by its two clubs and selection with no date (the row
    of another season's meeting of the same clubs), and the prompt had the
    model coach on them (an edge size called the user's best, a label to
    avoid). The whole record's return is inside its own standard error
    (the answer carries both); a slice of it says less. Which bets are taken
    is the engine's band, and whether a market stakes real money is the
    promotion gate's verdict: both are quoted here, neither is argued with.
    """
    try:
        from scripts.betting.ledger import get_metrics

        m = get_metrics()
        settled = get_history_view()
    except (ImportError, OSError, ValueError, KeyError, TypeError) as e:
        return json.dumps({"error": f"ledger unavailable: {e}"})

    rec, roi, clv, mb, streak = m["record"], m["roi"], m["clv"], m["bankroll"], m["streak"]
    result: dict[str, Any] = {
        "how_to_read": (
            "Real money only, every settled bet, from the ledger. ROI is on stake; plus_or_minus_pp is one "
            "standard error of it. A market's ROI on a few dozen bets is well inside that, so nothing here "
            "(a market, a label, an edge size, a streak) is a reason to take or to skip a bet. Which bets are "
            "taken is the engine's rule; whether a market stakes real money NOW is bet_markets[].money, with "
            "the reason of the gate that decides it (the market's record, or the risk gates: risk_gates holds "
            "their words when they stop or cut it). stake_level is the multiplier a real stake carries (the "
            "record's ladder times the risk cut). bet_markets[].real_record is the gate's measure of the "
            "market: one unit a bet (not the stakes placed, so it differs from by_market), with its z "
            "against the bar."
        ),
        "record": {
            "settled": rec["settled_n"],
            "won": rec["won"],
            "lost": rec["lost"],
            "push": rec["push"],
            "voided": rec["voided"],
            "win_rate_decisive_pct": rec["win_rate_decisive"],
        },
        "roi": {
            "all_time_pct": roi["all_time_pct"],
            "plus_or_minus_pp": roi["all_time_se_pp"],
            "staked": roi["all_time_staked"],
            "profit": roi["all_time_profit"],
            "last_n": roi["rolling_n"],
            "last_n_pct": roi["rolling_pct"],
        },
        "by_market": {
            name: {
                "n": g["n"],
                "won": g["won"],
                "lost": g["lost"],
                "staked": g["staked"],
                "profit": g["profit"],
                "roi_pct": g["roi_pct"],
            }
            for name, g in roi["by_market"].items()
        },
        "bankroll": {"current": mb["current"], "peak": mb["peak"], "below_peak_pct": mb["drawdown_pct"]},
        "streak_decisive": streak["streak_decisive"],
        "closing_prices": {
            "avg_clv_pct": clv["avg_pct"],
            "n": clv["n"],
            # only these name the book and the time the price was read at
            "with_a_dated_source": clv["sourced_n"],
        },
        "last_betting_day": m["periods"]["last_betting_day"],
        "recent": [
            {
                "date": b.get("date"),
                "match": b.get("match"),
                "market": b.get("market"),
                "selection": b.get("selection"),
                "odds": b.get("odds"),
                "stake": b.get("stake"),
                "status": b.get("status"),
                "profit": b.get("profit"),
            }
            # by match day: a row repaired in December is not a recent bet
            for b in sorted(
                settled, key=lambda b: (str(b.get("date") or ""), str(b.get("settled_at") or "")), reverse=True
            )[:10]
        ],
        "bet_markets": _bet_markets_verdict(),
    }
    return json.dumps(result, default=str)


def _bet_markets_verdict() -> list[dict] | dict:
    """Each market that can stake real money, as a bet placed NOW would be
    taken: the engine's lines and every pick market the promotion gate has
    promoted (``market_promotion``'s state file, the one /betting's Market
    record card and Telegram /record read).

    ``money`` is real only when BOTH gates say so: the promotion gate (the
    market's record) and the risk gates as they stand (a pause, the market
    family's own stop), asked the way every writer of real money asks them
    (risk_controls.money_verdict). The first version read the promotion state
    alone: with the book paused it would have told the user a market stakes
    real money while every selection on it went to paper, and it listed the
    engine's two lines only, never a promoted pick market. ``stake_level`` is
    the ladder's scale times the risk cut, the multiplier a stake carries.
    """
    from scripts.betting import market_promotion
    from scripts.betting.risk_controls import money_verdict, read_gates

    path = market_promotion.STATE_PATH
    if not path.exists():
        return {"state": "not_evaluated", "note": "no promotion state on file: every market is on paper"}
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return {"state": "unreadable", "note": f"{path.name}: {e}"}
    gates = read_gates()

    def verdict(label, market, promoted, promoted_why, ladder, ladder_why, record, distance):
        risk_real, risk_cut, risk_why = money_verdict(gates, market)
        real = promoted and risk_real
        level = None
        if real and ladder is not None:
            level = round(float(ladder) * risk_cut, 4)
        stake_why = "; ".join(part for part in (ladder_why, risk_why if risk_real else "") if part) or None
        return {
            "market": label,
            "money": "real" if real else "paper",
            # the gate that says paper speaks; the promotion gate first, it is the standing one
            "why": risk_why if promoted and not risk_real else promoted_why,
            "risk_gates": risk_why or None,
            "stake_level": level,
            "stake_why": stake_why,
            "real_record": {
                "n": record.get("n"),
                "won": record.get("won"),
                "flat_stake_roi_pct": record.get("roi_pct"),
                "z": record.get("z"),
            },
            "short_of_the_bar": distance or None,
        }

    rows = []
    for row in (state.get("incumbents") or {}).values():
        market = str(row.get("market") or "")
        rows.append(
            verdict(
                f"{market} {row.get('side')}",
                market,
                bool(row.get("real_stakes")),
                row.get("real_stakes_reason"),
                row.get("stake_scale"),
                row.get("stake_reason"),
                row.get("real") or {},
                row.get("distance"),
            )
        )
    for key, row in (state.get("markets") or {}).items():
        if row.get("status") != "promoted":
            continue  # a paper pick market stakes nothing; Telegram /record lists them
        rows.append(
            verdict(
                f"{key} (promoted pick market)",
                str(key),
                True,
                row.get("reason") or "promoted on its paper record",
                market_promotion.PROMOTED_KELLY_SCALE,
                "a promoted market is staked at half Kelly",
                row.get("real") or {},
                None,
            )
        )
    return rows


def _fixture_entry(name: str, key: str) -> dict | None:
    """One fixture's entry of a per-match file under data/upcoming
    (``{"matches": {"Home vs Away": {...}}}``), or None.

    The key is the fixture's own, home side first: "the two names appear in the
    key" answered for the return match too. Until 2026-12-07 the weather and
    the price movement were looked for among the file's TOP-LEVEL keys
    ("fetched_at", "matches") and the books under a key the odds file does not
    have, so the tool that promised them returned none of the three.
    """
    data = load_json_safe(UPCOMING_DIR / name)
    matches = data.get("matches") if isinstance(data, dict) else None
    entry = matches.get(key) if isinstance(matches, dict) else None
    return entry if isinstance(entry, dict) else None


def _tool_get_match_context(args: dict) -> str:
    """What is on file around a fixture besides the prediction: the forecast
    at the ground, how the 1X2 price moved, the books side by side, the prices.

    Facts as the files hold them, and nothing typed over them. A "cross-market
    signals" block stood here (thresholds over the day's raw prices: "offensive
    dominance", strength 1.0); it fired on half of all priced matches and said
    what the price says (2,788 matches: Over landed 58.8% where the price said
    57.8%, z +0.7), and it was the only thing this tool ever returned.
    """
    home = args.get("home_team", "")
    away = args.get("away_team", "")
    h = _resolve_team(home)
    a = _resolve_team(away)
    if not h or not a:
        return json.dumps({"error": f"Could not resolve teams: {home}, {away}"})

    key = f"{h} vs {a}"
    result: dict[str, Any] = {"home_team": h, "away_team": a}
    missing: list[str] = []

    weather = _fixture_entry("weather.json", key)
    if weather:
        result["weather"] = {
            k: weather.get(k) for k in ("city", "temperature", "precipitation", "wind_speed", "labels")
        }
    else:
        missing.append("weather")

    movement = _fixture_entry("odds_movement.json", key)
    if movement:
        result["price_movement"] = {
            k: movement.get(k)
            for k in (
                "opening_home",
                "opening_draw",
                "opening_away",
                "current_home",
                "current_draw",
                "current_away",
                "snapshots_count",
                "hours_tracked",
            )
        }
    else:
        missing.append("price_movement")

    books = _fixture_entry("bookmaker_analysis.json", key)
    if books:
        result["books"] = {
            "bookmakers_total": books.get("bookmakers_total"),
            "sharp_consensus": books.get("sharp_consensus"),
            "soft_consensus": books.get("soft_consensus"),
            "market_consensus": books.get("market_consensus"),
            "gap": books.get("divergence"),
        }
    else:
        missing.append("books")

    odds = _fixture_entry("odds_full.json", key)
    if odds:
        from scripts.betting.betting_unified import price_is_takeable

        source, priced_at = str(odds.get("source") or ""), str(odds.get("priced_at") or "")
        takeable, why_not = price_is_takeable(priced_at, now_utc(), source)
        h2h = odds.get("h2h") if isinstance(odds.get("h2h"), dict) else {}
        result["prices"] = {
            "commence_time": odds.get("commence_time"),
            "source": source or None,
            "priced_at": priced_at or None,
            "takeable": takeable,
            "why_not_takeable": why_not or None,
            "h2h": {k: v for k, v in h2h.items() if k != "all_bookmakers"},
            "h2h_books": (h2h.get("all_bookmakers") or [])[:10],
            "totals": [
                {k: v for k, v in line.items() if k != "all_bookmakers"}
                for line in (odds.get("totals") or [])
                if isinstance(line, dict)
            ],
        }
    else:
        missing.append("prices")

    result["missing"] = missing
    result["note"] = _CONTEXT_NOTE
    return json.dumps(result, default=str)


_CONTEXT_NOTE = (
    "Facts on file, no verdict. price_movement is the 1X2 price at its first capture and now; a move tells "
    "nothing about the result beyond the price it moved to (measured on 2,789 priced matches), so do not read "
    "it as 'sharp money'. books.gap is the largest difference between the sharp book's de-vigged probability "
    "and the others'. prices.takeable false = a published sample nobody can bet at now: say so when you quote "
    "a price. missing lists what is not on file for this fixture."
)


_PLAYER_GATE = DATA_DIR / "models" / "player_floors" / "backtest.json"
# The player markets a scorer question is about, as the engine names them.
_SCORER_MARKETS = (
    ("goalscorer", "goal"),
    ("assists", "assist"),
    ("shots_o15", "shots_over_1_5"),
    ("sot_o05", "shot_on_target"),
)
_TIER_NOTE = (
    "Every probability is the player engine's (scripts/betting/player_predictions), given the line-up named in "
    "`lineup` (confirmed = the official sheet, predicted = the line-up model, recent = the last eleven). "
    "tier A = this market passed its walk-forward test against the position's base rate; B = measured and short "
    "of the bar, or the blend of a starter's and a substitute's price for a man who is not certain to start; "
    "C = the position's base rate (he has no rate of his own). Say the tier when you quote a number. "
    "season_* are this season's league totals for this club in the match record; null = not in the record."
)


def _season_scoring(players, team: str, season: str) -> dict[int, dict]:
    """{player_id: this season's league totals at ``team``}, from the match
    record's player table. A total the record holds no value of is None, never
    0 (``match_record.season_sum``, the player page's own sum)."""
    import pandas as pd

    from web.match_record import season_sum

    rows = players[
        (players["season"].astype(str) == season)
        & (players["team"] == team)
        & (pd.to_numeric(players["minutes"], errors="coerce") > 0)
    ]
    out: dict[int, dict] = {}
    for pid, his in rows.sort_values("date").groupby("player_id"):
        last3 = his.tail(3)
        out[int(pid)] = {
            "season_matches": int(len(his)),
            "season_minutes": season_sum(his, "minutes", digits=None),
            "season_goals": season_sum(his, "goals", digits=None),
            "season_assists": season_sum(his, "assists", digits=None),
            "season_xg": season_sum(his, "xg", digits=2),
            "season_shots": season_sum(his, "total_shots", digits=None),
            "last_3_goals": season_sum(last3, "goals", digits=None),
            "last_3_shots": season_sum(last3, "total_shots", digits=None),
        }
    return out


def _tool_get_match_scorers(args: dict) -> str:
    """Who is likely to score in a fixture: the measured player engine's
    probabilities for the men expected to play, each with its tier."""
    from scripts.betting.player_predictions import match_player_floors
    from web.match_markets import _player_tier

    home = args.get("home_team", "")
    away = args.get("away_team", "")
    h = _resolve_team(home)
    a = _resolve_team(away)
    if not h or not a:
        return json.dumps({"error": f"Could not resolve teams: {home}, {away}"})

    result: dict[str, Any] = {"home_team": h, "away_team": a}
    fixture = _find_match(h, a, load_json_safe(UPCOMING_DIR / "predictions.json").get("predictions", []))
    try:
        floors = match_player_floors(f"{h} vs {a}", h, a, "serie_a", date=(fixture or {}).get("date"))
    except Exception as e:  # noqa: BLE001 - the tool says why it has nothing, it does not raise into the chat
        log.warning("Match scorers: the player engine could not price %s vs %s: %s", h, a, e)
        return json.dumps({**result, "error": f"The player engine could not price this match: {e}"})
    if not floors:
        return json.dumps(
            {**result, "error": "No line-up to price for this match (no eleven on file for either club)."}
        )

    result["_note"] = _TIER_NOTE  # before the rows: a long answer is cut from the end
    gate = (load_json_safe(_PLAYER_GATE).get("gate")) or {}
    season = get_current_season()
    try:
        players = _record_table("players", ("season", "date", "team", "player_id", "minutes"))
    except RecordUnreadable as e:
        players = None
        result["season_totals_detail"] = f"No season_* totals: {e}. {_UNREADABLE}"
    scorers: list[dict] = []
    for side, team in (("home", h), ("away", a)):
        totals = _season_scoring(players, team, season) if players is not None else {}
        rows = []
        for pl in floors.get(f"{side}_players") or []:
            markets = pl.get("markets") or {}
            goal = markets.get("goalscorer") or {}
            if goal.get("prob") is None:
                continue
            row: dict[str, Any] = {
                "name": pl.get("player_name"),
                "team": team,
                "position": pl.get("position"),
                "lineup": pl.get("lineup"),
                "start_prob": pl.get("start_prob"),
                "projected_minutes": pl.get("proj_minutes"),
            }
            for key, label in _SCORER_MARKETS:
                market = markets.get(key) or {}
                if market.get("prob") is None:
                    continue
                row[f"{label}_prob"] = market["prob"]
                row[f"{label}_tier"] = _player_tier(key, market, pl.get("role"), gate)[0]
            row["goal_fair_odds"] = goal.get("odds_implied")
            row.update(totals.get(int(pl["player_id"]), {}) if pl.get("player_id") is not None else {})
            rows.append(row)
        rows.sort(key=lambda r: r["goal_prob"], reverse=True)
        result[f"{side}_scorers"] = rows[:8]
        scorers.extend(rows[:8])
    result["top_scorer_overall"] = max(scorers, key=lambda r: r["goal_prob"])["name"] if scorers else None

    return json.dumps(result, default=str)


def _stake_under_the_gates(slip_bet: dict, gates: dict) -> tuple[float | None, float, str]:
    """(stake, risk cut, why) for a slip selection journaled NOW; a stake of
    None is "no real money", with the reason.

    The chat is a writer of real money like the engine, and the slip it reads
    was sized under the gates of the run that wrote it. A settlement since
    then can have paused the book, stopped this market or begun a cut: until
    2026-12-06 "place all" journaled the pre-pause selection at its pre-pause
    stake. The gates are asked as they stand (risk_controls.money_verdict) and
    the slip's stake is brought to their level. A bet already on the journal
    keeps the level it was ticketed at (bet_journal.ticketed_risk_scale)."""
    from scripts.betting.bet_journal import ticketed_risk_scale
    from scripts.betting.risk_controls import money_verdict

    real, cut, why = money_verdict(gates, str(slip_bet.get("market") or ""))
    if not real:
        return None, cut, why
    ticketed_at = ticketed_risk_scale(
        slip_bet.get("date", ""), slip_bet.get("match", ""), slip_bet.get("market", ""), slip_bet.get("selection", "")
    )
    if ticketed_at is not None:
        cut = ticketed_at
    stake = float(slip_bet.get("stake_amount") or 0)
    sized_at = 1.0 if slip_bet.get("risk_scale") is None else float(slip_bet["risk_scale"])
    if sized_at > 0 and sized_at != cut:
        stake = round(stake * cut / sized_at, 2)
    return stake, cut, why


def _tool_place_bet(args: dict) -> str:
    """Place a bet: find it in the unified bet slip and record to bet journal."""
    from scripts.betting.bet_journal import add_bet, get_pending_bets
    from scripts.betting.risk_controls import read_gates

    action = args.get("action", "place").lower()
    match_query = args.get("match", "").strip()
    market_query = args.get("market", "").strip()
    selection_query = args.get("selection", "").strip()
    custom_odds = args.get("odds")
    custom_stake = args.get("stake")

    # --- place_all: bulk place all selected bets ---
    if action == "place_all":
        slip = load_json_safe(UPCOMING_DIR / "unified_bet_slip.json")
        bets = slip.get("selected_bets", [])
        if not bets:
            return json.dumps({"error": "No value bets in the current bet slip."})

        placed = []
        skipped = []
        gates = read_gates()
        for b in bets:
            stake, risk_cut, risk_why = _stake_under_the_gates(b, gates)
            if stake is None:
                skipped.append(
                    {"match": b.get("match"), "market": b.get("market"), "reason": f"Real stakes are off: {risk_why}"}
                )
                continue
            bet_data = {
                "match": b.get("match", ""),
                "date": b.get("date", ""),
                "market": b.get("market", ""),
                "selection": b.get("selection", ""),
                "model_prob": b.get("model_prob"),
                "sharp_implied_prob": b.get("sharp_implied_prob"),
                "edge_pct": b.get("edge_pct"),
                "odds": b.get("best_odds"),
                "bookmaker": b.get("best_bookmaker"),
                "avg_odds": b.get("avg_odds"),
                "pinnacle_odds": b.get("pinnacle_odds"),
                "stake": stake,
                "risk_scale": risk_cut,
                "confidence": b.get("confidence_tier"),
                "placed_at": now_utc().isoformat(),
                "pipeline_status": "advisor_placed",
            }
            bet_id = add_bet(bet_data)
            if bet_id:
                placed.append(
                    {
                        "bet_id": bet_id,
                        "match": b.get("match"),
                        "market": b.get("market"),
                        "selection": b.get("selection"),
                        "odds": b.get("best_odds"),
                        "stake": stake,
                        "edge_pct": b.get("edge_pct"),
                    }
                )
            else:
                skipped.append(
                    {"match": b.get("match"), "market": b.get("market"), "reason": "Edge cap exceeded or invalid"}
                )

        return json.dumps(
            {
                "action": "place_all",
                "placed": placed,
                "skipped": skipped,
                "total_placed": len(placed),
                "total_skipped": len(skipped),
                # the gates' reason when stakes are cut (the stakes above carry it)
                "stake_level_note": _stake_level_note(gates),
            },
            default=str,
        )

    # --- Single bet placement ---
    if not match_query:
        return json.dumps({"error": "Please specify which match to bet on."})

    # Resolve team name from query
    resolved = _resolve_team(match_query)

    # Search the unified bet slip for matching bets
    slip = load_json_safe(UPCOMING_DIR / "unified_bet_slip.json")
    all_bets = slip.get("selected_bets", [])

    # Find bets matching the team/match query
    q_lower = match_query.lower()
    candidates = []
    for b in all_bets:
        match_name = (b.get("match", "") or "").lower()
        if resolved and resolved.lower() in match_name:
            candidates.append(b)
        elif q_lower in match_name:
            candidates.append(b)

    if not candidates:
        # No match in bet slip — maybe user wants a custom bet
        return json.dumps(
            {
                "error": f"No recommended bet found matching '{match_query}'. "
                "Available bets are in the current value bet slip. "
                "Call get_value_bets to see what's available, or ask the user for specific match, market, odds, and stake to place a custom bet.",
                "suggestion": "call get_value_bets first",
            }
        )

    # Filter by market if specified
    if market_query:
        mq = market_query.lower().replace("/", "").replace(" ", "")
        filtered = []
        for b in candidates:
            bm = (b.get("market", "") or "").lower().replace("/", "").replace(" ", "")
            if mq in bm or bm in mq:
                filtered.append(b)
        if filtered:
            candidates = filtered

    # Filter by selection if specified
    if selection_query:
        sq = selection_query.lower()
        filtered = [b for b in candidates if sq in (b.get("selection", "") or "").lower()]
        if filtered:
            candidates = filtered

    # If still multiple, return all for Claude to present
    if len(candidates) > 1 and not market_query:
        return json.dumps(
            {
                "status": "multiple_matches",
                "message": f"Found {len(candidates)} bets for '{match_query}'. Specify the market (e.g., 'O/U 1.5', 'DC', '1X2') to narrow down.",
                "available": [
                    {
                        "match": b.get("match"),
                        "market": b.get("market"),
                        "selection": b.get("selection"),
                        "odds": b.get("best_odds"),
                        "edge_pct": b.get("edge_pct"),
                        "stake": b.get("stake_amount"),
                    }
                    for b in candidates
                ],
            },
            default=str,
        )

    # Place the bet (first match or only match)
    b = candidates[0]
    gates = read_gates()
    stake, risk_cut, risk_why = _stake_under_the_gates(b, gates)
    if stake is None:
        # also at a stake the person typed: a pause is not a size
        return json.dumps(
            {
                "error": f"Real stakes are off: {risk_why}. Nothing was placed.",
                "match": b.get("match"),
                "market": b.get("market"),
                "selection": b.get("selection"),
            },
            default=str,
        )
    bet_data = {
        "match": b.get("match", ""),
        "date": b.get("date", ""),
        "market": b.get("market", ""),
        "selection": b.get("selection", ""),
        "model_prob": b.get("model_prob"),
        "sharp_implied_prob": b.get("sharp_implied_prob"),
        "edge_pct": b.get("edge_pct"),
        "odds": custom_odds or b.get("best_odds"),
        "bookmaker": b.get("best_bookmaker"),
        "avg_odds": b.get("avg_odds"),
        "pinnacle_odds": b.get("pinnacle_odds"),
        # the person's own number stands (no cut is inside it); the engine's
        # is brought to the stake level the gates hold now
        "stake": custom_stake or stake,
        "risk_scale": None if custom_stake else risk_cut,
        "confidence": b.get("confidence_tier"),
        "placed_at": now_utc().isoformat(),
        "pipeline_status": "advisor_placed",
    }
    bet_id = add_bet(bet_data)
    if not bet_id:
        return json.dumps({"error": "Bet rejected — edge cap exceeded or invalid data."})

    return json.dumps(
        {
            "action": "placed",
            "bet_id": bet_id,
            "match": b.get("match"),
            "date": b.get("date"),
            "market": b.get("market"),
            "selection": b.get("selection"),
            "odds": bet_data["odds"],
            "stake": bet_data["stake"],
            "edge_pct": b.get("edge_pct"),
            "bookmaker": b.get("best_bookmaker"),
            "confidence": b.get("confidence_tier"),
            "model_prob": b.get("model_prob"),
            "engine_stake": stake,
            "stake_level_note": _stake_level_note(gates),
        },
        default=str,
    )


def _stake_level_note(gates: dict) -> str:
    """The gates' own words when they cut every stake ("" at full stakes)."""
    if gates.get("allow_betting") and gates.get("reduce_stakes"):
        return f"stakes x{float(gates.get('stake_multiplier') or 0):g}: {gates.get('reason') or 'risk warning'}"
    return ""


def _tool_manage_bets(args: dict) -> str:
    """List, cancel, or update pending bets in the journal."""
    from scripts.betting.bet_journal import (
        _load_journal,
        _save_journal,
        get_journal_stats,
        get_pending_bets,
        journal_lock,
    )
    from scripts.betting.risk_controls import money_verdict, read_gates

    action = args.get("action", "list").lower()

    # --- List pending bets ---
    if action == "list":
        pending = get_pending_bets()
        stats = get_journal_stats()
        return json.dumps(
            {
                "action": "list",
                "pending_bets": [
                    {
                        "bet_id": b.get("bet_id"),
                        "match": b.get("match"),
                        "date": b.get("date"),
                        "market": b.get("market"),
                        "selection": b.get("selection"),
                        "odds": b.get("odds"),
                        "stake": b.get("stake"),
                        "edge_pct": b.get("edge_pct"),
                        "confidence": b.get("confidence"),
                        "placed_at": b.get("placed_at"),
                        "status": b.get("status"),
                    }
                    for b in pending
                ],
                "total_pending": len(pending),
                "journal_stats": {
                    "total_bets": stats.get("total_bets"),
                    "pending": stats.get("pending"),
                    "settled": stats.get("settled"),
                    "total_profit": stats.get("total_profit"),
                    "roi_pct": stats.get("roi_pct"),
                },
            },
            default=str,
        )

    # --- Cancel a pending bet ---
    if action == "cancel":
        match_query = args.get("match", "").strip().lower()
        market_query = args.get("market", "").strip().lower()
        bet_id_query = args.get("bet_id", "").strip()

        if not match_query and not bet_id_query:
            return json.dumps({"error": "Specify which bet to cancel (match name or bet_id)."})

        # read, change and write under the journal's lock: the settlement job
        # writes this file every five minutes, and a copy read before its write
        # and saved after it puts a settled bet back to pending
        with journal_lock():
            journal = _load_journal()
            cancelled = []

            for bid, bet in journal["bets"].items():
                if bet.get("status") not in ("pending", "superseded"):
                    continue

                # Match by bet_id
                if bet_id_query and bet_id_query in bid:
                    bet["status"] = "void"
                    bet["settled_at"] = now_utc().isoformat()
                    bet["profit"] = 0
                    cancelled.append({"bet_id": bid, "match": bet.get("match"), "market": bet.get("market")})
                    continue

                # Match by team name + optional market
                match_name = (bet.get("match", "") or "").lower()
                resolved = _resolve_team(match_query)
                team_match = (resolved and resolved.lower() in match_name) or match_query in match_name

                if team_match:
                    if market_query:
                        bm = (bet.get("market", "") or "").lower().replace("/", "").replace(" ", "")
                        mq = market_query.replace("/", "").replace(" ", "")
                        if mq not in bm and bm not in mq:
                            continue
                    bet["status"] = "void"
                    bet["settled_at"] = now_utc().isoformat()
                    bet["profit"] = 0
                    cancelled.append(
                        {
                            "bet_id": bid,
                            "match": bet.get("match"),
                            "market": bet.get("market"),
                            "selection": bet.get("selection"),
                        }
                    )

            if cancelled:
                _save_journal(journal)

        return json.dumps(
            {
                "action": "cancel",
                "cancelled": cancelled,
                "total_cancelled": len(cancelled),
                "message": f"Cancelled {len(cancelled)} bet(s)." if cancelled else "No matching pending bets found.",
            },
            default=str,
        )

    # --- Update stake/odds on a pending bet ---
    if action == "update":
        match_query = args.get("match", "").strip().lower()
        new_odds = args.get("odds")
        new_stake = args.get("stake")

        if not match_query:
            return json.dumps({"error": "Specify which bet to update (match name)."})
        if not new_odds and not new_stake:
            return json.dumps({"error": "Specify what to update: odds and/or stake."})

        # A stake RAISED on a bet already on the journal is new real money, so
        # the gates are asked as they stand, like every other writer of it: a
        # pause or the market's own stop refuses the raise (placing small and
        # then "update the stake" was a way round both). A lower stake, or
        # another price, is always taken. Read before the lock is held.
        gates = read_gates() if new_stake is not None else {}
        refused = []
        with journal_lock():
            journal = _load_journal()
            updated = []

            for bid, bet in journal["bets"].items():
                if bet.get("status") not in ("pending", "superseded"):
                    continue

                match_name = (bet.get("match", "") or "").lower()
                resolved = _resolve_team(match_query)
                if not ((resolved and resolved.lower() in match_name) or match_query in match_name):
                    continue

                if new_stake is not None and float(new_stake) > float(bet.get("stake") or 0):
                    asked = [str(bet.get("market") or "")] + [
                        str(leg.get("market") or "") for leg in (bet.get("legs") or []) if isinstance(leg, dict)
                    ]
                    off = next((why for real, _cut, why in (money_verdict(gates, m) for m in asked) if not real), "")
                    if off:
                        refused.append(
                            {
                                "bet_id": bid,
                                "match": bet.get("match"),
                                "market": bet.get("market"),
                                "stake": bet.get("stake"),
                                "reason": f"Real stakes are off: {off}",
                            }
                        )
                        continue

                if new_odds is not None:
                    bet["odds"] = float(new_odds)
                if new_stake is not None:
                    bet["stake"] = float(new_stake)
                bet["updated_at"] = now_utc().isoformat()
                updated.append(
                    {
                        "bet_id": bid,
                        "match": bet.get("match"),
                        "market": bet.get("market"),
                        "selection": bet.get("selection"),
                        "odds": bet.get("odds"),
                        "stake": bet.get("stake"),
                    }
                )

            if updated:
                _save_journal(journal)

        message = f"Updated {len(updated)} bet(s)." if updated else "No matching pending bets found."
        if refused:
            message = (f"Updated {len(updated)} bet(s); " if updated else "") + (
                f"{len(refused)} stake raise(s) refused: {refused[0]['reason']}"
            )
        return json.dumps(
            {
                "action": "update",
                "updated": updated,
                "refused": refused,
                "total_updated": len(updated),
                "message": message,
            },
            default=str,
        )

    return json.dumps({"error": f"Unknown action '{action}'. Use: place, place_all, list, cancel, update."})


def _tool_settle_bets(args: dict) -> str:
    """Trigger bet settlement: fetch results, settle bets, update bankroll."""
    import requests as _requests

    try:
        # Use the existing /api/settle endpoint (runs in background thread)
        resp = _requests.post("http://127.0.0.1:5001/api/settle", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            if not data.get("ok"):
                return json.dumps({"status": "blocked", "reason": data.get("message", "Settlement already running")})

            # Poll for completion (max 60 seconds)
            import time as _time

            for _ in range(30):
                _time.sleep(2)
                try:
                    status_resp = _requests.get("http://127.0.0.1:5001/api/settle/status", timeout=5)
                    status = status_resp.json()
                    if status.get("status") in ("done", "error"):
                        return json.dumps(status, default=str)
                except Exception:
                    continue

            return json.dumps({"status": "timeout", "message": "Settlement still running. Check back shortly."})
        else:
            return json.dumps({"error": f"Settle endpoint returned {resp.status_code}"})
    except Exception as e:
        return json.dumps({"error": f"Failed to trigger settlement: {e}"})


def _tool_query_history(args: dict) -> str:
    """Query historical match data for patterns and trends."""
    import pandas as pd

    team_query = args.get("team", "").strip()
    venue = args.get("venue", "all").lower()
    opponent_query = args.get("opponent", "").strip()
    seasons = args.get("seasons", 3)
    situation = args.get("situation", "").lower().strip()
    referee_query = args.get("referee", "").strip()
    market = args.get("market", "").lower().strip()

    if not team_query:
        return json.dumps({"error": "Please specify a team to query."})

    team = _resolve_team(team_query)
    if not team:
        return json.dumps({"error": f"Unknown team: '{team_query}'"})

    opponent = _resolve_team(opponent_query) if opponent_query else None

    # Load matches
    matches_path = DATA_DIR / "parsed" / "matches.parquet"
    if not matches_path.exists():
        return json.dumps({"error": "matches.parquet not found."})

    try:
        df = pd.read_parquet(matches_path)
    except Exception as e:
        return json.dumps({"error": f"Failed to load matches: {e}"})

    # Filter by team and venue
    if venue == "home":
        mask = df["home_team"] == team
    elif venue == "away":
        mask = df["away_team"] == team
    else:
        mask = (df["home_team"] == team) | (df["away_team"] == team)

    df = df[mask].copy()

    if df.empty:
        return json.dumps({"error": f"No matches found for {team}."})

    # Filter by opponent
    if opponent:
        df = df[(df["home_team"] == opponent) | (df["away_team"] == opponent)]
        if df.empty:
            return json.dumps({"error": f"No matches found for {team} vs {opponent}."})

    # Filter by seasons (last N)
    if isinstance(seasons, int) and seasons > 0:
        all_seasons = sorted(df["season"].dropna().unique())
        recent = all_seasons[-seasons:]
        df = df[df["season"].isin(recent)]

    # Filter by referee
    if referee_query:
        ref_lower = referee_query.lower()
        df = df[df["referee"].fillna("").str.lower().str.contains(ref_lower, na=False)]
        if df.empty:
            return json.dumps({"error": f"No matches with referee matching '{referee_query}'."})

    # Situational filters — need features.parquet
    if situation:
        features_path = DATA_DIR / "features" / "features.parquet"
        if features_path.exists():
            try:
                feat_cols = ["match_id"]
                if situation in ("derby", "derbies"):
                    feat_cols.append("is_derby")
                elif situation in ("midweek",):
                    feat_cols.append("is_midweek")
                elif situation in ("short_rest", "short rest"):
                    feat_cols.extend(["home_short_rest", "away_short_rest"])
                elif situation in ("long_rest", "long rest"):
                    feat_cols.extend(["home_rest_days", "away_rest_days"])

                df_feat = pd.read_parquet(features_path, columns=feat_cols)
                df = df.merge(df_feat, on="match_id", how="inner")

                if situation in ("derby", "derbies"):
                    df = df[df["is_derby"] == 1]
                elif situation == "midweek":
                    df = df[df["is_midweek"] == 1]
                elif situation in ("short_rest", "short rest"):
                    if venue == "home":
                        df = df[df["home_short_rest"] == 1]
                    elif venue == "away":
                        df = df[df["away_short_rest"] == 1]
                    else:
                        df = df[(df["home_short_rest"] == 1) | (df["away_short_rest"] == 1)]
                elif situation in ("long_rest", "long rest"):
                    if venue == "home":
                        df = df[df["home_rest_days"] >= 7]
                    elif venue == "away":
                        df = df[df["away_rest_days"] >= 7]
                    else:
                        df = df[(df["home_rest_days"] >= 7) | (df["away_rest_days"] >= 7)]
            except Exception as e:
                log.warning("Situational filter failed: %s", e)

        if df.empty:
            return json.dumps({"error": f"No {situation} matches found for {team}."})

    # Ensure we have scores
    df = df.dropna(subset=["home_score", "away_score"])
    if df.empty:
        return json.dumps({"error": f"No completed matches found for {team} with given filters."})

    # --- Compute stats ---
    # Normalize: compute team's goals scored/conceded regardless of home/away
    is_home = df["home_team"] == team
    goals_scored = pd.Series(
        [r["home_score"] if h else r["away_score"] for _, r, h in zip(range(len(df)), df.to_dict("records"), is_home)],
        dtype=float,
    )
    goals_conceded = pd.Series(
        [r["away_score"] if h else r["home_score"] for _, r, h in zip(range(len(df)), df.to_dict("records"), is_home)],
        dtype=float,
    )
    total_goals = goals_scored + goals_conceded

    wins = (goals_scored > goals_conceded).sum()
    draws = (goals_scored == goals_conceded).sum()
    losses = (goals_scored < goals_conceded).sum()
    n = len(df)

    result = {
        "team": team,
        "filters": {
            "venue": venue,
            "opponent": opponent,
            "seasons": seasons,
            "situation": situation or None,
            "referee": referee_query or None,
        },
        "matches": n,
        "record": {
            "wins": int(wins),
            "draws": int(draws),
            "losses": int(losses),
            "win_rate": round(wins / n * 100, 1),
            "draw_rate": round(draws / n * 100, 1),
            "loss_rate": round(losses / n * 100, 1),
            "points_per_game": round((wins * 3 + draws) / n, 2),
        },
        "goals": {
            "avg_scored": round(goals_scored.mean(), 2),
            "avg_conceded": round(goals_conceded.mean(), 2),
            "avg_total": round(total_goals.mean(), 2),
            "total_scored": int(goals_scored.sum()),
            "total_conceded": int(goals_conceded.sum()),
            "clean_sheets": int((goals_conceded == 0).sum()),
            "clean_sheet_rate": round((goals_conceded == 0).sum() / n * 100, 1),
            "failed_to_score": int((goals_scored == 0).sum()),
            "failed_to_score_rate": round((goals_scored == 0).sum() / n * 100, 1),
        },
        "markets": {
            "over_2.5_rate": round((total_goals > 2.5).sum() / n * 100, 1),
            "under_2.5_rate": round((total_goals < 2.5).sum() / n * 100, 1),
            "over_1.5_rate": round((total_goals > 1.5).sum() / n * 100, 1),
            "over_3.5_rate": round((total_goals > 3.5).sum() / n * 100, 1),
            "btts_rate": round(((goals_scored > 0) & (goals_conceded > 0)).sum() / n * 100, 1),
            "btts_no_rate": round(((goals_scored == 0) | (goals_conceded == 0)).sum() / n * 100, 1),
        },
        "scoring_patterns": {
            "scored_first_rate": None,  # would need event data
            "avg_ht_goals": None,
        },
    }

    # Half-time stats if available
    if "home_ht_score" in df.columns and "away_ht_score" in df.columns:
        ht_df = df.dropna(subset=["home_ht_score", "away_ht_score"])
        if len(ht_df) > 0:
            ht_scored = pd.Series(
                [
                    r["home_ht_score"] if h else r["away_ht_score"]
                    for _, r, h in zip(range(len(ht_df)), ht_df.to_dict("records"), ht_df["home_team"] == team)
                ],
                dtype=float,
            )
            ht_conceded = pd.Series(
                [
                    r["away_ht_score"] if h else r["home_ht_score"]
                    for _, r, h in zip(range(len(ht_df)), ht_df.to_dict("records"), ht_df["home_team"] == team)
                ],
                dtype=float,
            )
            ht_total = ht_scored + ht_conceded
            result["scoring_patterns"]["avg_ht_goals"] = round(ht_total.mean(), 2)
            result["scoring_patterns"]["ht_over_0.5_rate"] = round((ht_total > 0.5).sum() / len(ht_df) * 100, 1)
            result["scoring_patterns"]["ht_over_1.5_rate"] = round((ht_total > 1.5).sum() / len(ht_df) * 100, 1)

    # Match stats if available
    stat_cols = {
        "avg_possession": ("home_possession", "away_possession"),
        "avg_shots_on_target": ("home_shots_on_target", "away_shots_on_target"),
        "avg_corners": ("home_corners", "away_corners"),
        "avg_fouls": ("home_fouls", "away_fouls"),
        "avg_xg": ("home_xg", "away_xg"),
    }
    match_stats = {}
    for stat_name, (home_col, away_col) in stat_cols.items():
        if home_col in df.columns and away_col in df.columns:
            vals = pd.Series(
                [r[home_col] if h else r[away_col] for _, r, h in zip(range(len(df)), df.to_dict("records"), is_home)],
                dtype=float,
            ).dropna()
            if len(vals) > 0:
                match_stats[stat_name] = round(vals.mean(), 2)
    if match_stats:
        result["match_stats"] = match_stats

    # Recent form (last 5 matches in the filtered set)
    recent = df.sort_values("match_date", ascending=False).head(5)
    result["recent_matches"] = []
    for _, row in recent.iterrows():
        is_h = row["home_team"] == team
        gs = row["home_score"] if is_h else row["away_score"]
        gc = row["away_score"] if is_h else row["home_score"]
        opp = row["away_team"] if is_h else row["home_team"]
        res = "W" if gs > gc else ("D" if gs == gc else "L")
        result["recent_matches"].append(
            {
                "date": str(row.get("match_date", ""))[:10],
                "opponent": opp,
                "venue": "H" if is_h else "A",
                "score": f"{int(gs)}-{int(gc)}",
                "result": res,
            }
        )

    # Specific market deep dive if requested
    if market:
        if "over" in market or "under" in market or "goal" in market:
            # Goals distribution
            dist = {}
            for g in range(6):
                dist[f"exactly_{g}_goals"] = round((total_goals == g).sum() / n * 100, 1)
            dist["6+_goals"] = round((total_goals >= 6).sum() / n * 100, 1)
            result["goals_distribution"] = dist
        elif "btts" in market:
            # BTTS detail by venue
            result["btts_detail"] = {
                "btts_yes_matches": int(((goals_scored > 0) & (goals_conceded > 0)).sum()),
                "btts_no_matches": int(((goals_scored == 0) | (goals_conceded == 0)).sum()),
            }
        elif "corner" in market and "avg_corners" in match_stats:
            # Corner lines
            if "home_corners" in df.columns and "away_corners" in df.columns:
                team_corners = pd.Series(
                    [
                        r["home_corners"] if h else r["away_corners"]
                        for _, r, h in zip(range(len(df)), df.to_dict("records"), is_home)
                    ],
                    dtype=float,
                ).dropna()
                if len(team_corners) > 0:
                    result["corner_detail"] = {
                        "avg_team_corners": round(team_corners.mean(), 2),
                        "over_4.5_team_corners": round((team_corners > 4.5).sum() / len(team_corners) * 100, 1),
                        "over_5.5_team_corners": round((team_corners > 5.5).sum() / len(team_corners) * 100, 1),
                    }

    return json.dumps(result, default=str)


def _tool_build_parlay(args: dict) -> str:
    """Build a parlay (accumulator) from value bet selections."""
    from scripts.betting.bet_journal import _load_journal, _save_journal, journal_lock

    matches_input = args.get("matches", [])
    auto_best = args.get("auto_best", 0)
    custom_stake = args.get("stake")
    place = args.get("place", False)

    slip = load_json_safe(UPCOMING_DIR / "unified_bet_slip.json")
    all_bets = slip.get("selected_bets", [])

    if not all_bets:
        return json.dumps({"error": "No value bets in the current bet slip. Run the pipeline first."})

    # --- Auto-select best N bets by edge ---
    if auto_best and auto_best > 0:
        # Sort by edge descending, pick top N, max 1 per match to avoid correlation
        sorted_bets = sorted(all_bets, key=lambda b: b.get("edge_pct", 0), reverse=True)
        seen_matches = set()
        selected = []
        for b in sorted_bets:
            match_name = b.get("match", "")
            if match_name in seen_matches:
                continue  # skip correlated legs
            seen_matches.add(match_name)
            selected.append(b)
            if len(selected) >= auto_best:
                break
    else:
        # --- Manual selection: match user-provided matches to slip ---
        if not matches_input:
            return json.dumps(
                {
                    "error": "Specify matches for the parlay. Either provide a list of team names, "
                    "or use auto_best=N to auto-pick the top N bets by edge.",
                    "available_bets": [
                        {
                            "match": b.get("match"),
                            "market": b.get("market"),
                            "selection": b.get("selection"),
                            "odds": b.get("best_odds"),
                            "edge_pct": b.get("edge_pct"),
                        }
                        for b in all_bets
                    ],
                },
                default=str,
            )

        selected = []
        not_found = []
        for query in matches_input:
            q_lower = query.lower().strip()
            resolved = _resolve_team(q_lower)
            found = None
            for b in all_bets:
                match_name = (b.get("match", "") or "").lower()
                if (resolved and resolved.lower() in match_name) or q_lower in match_name:
                    found = b
                    break
            if found:
                selected.append(found)
            else:
                not_found.append(query)

        if not_found:
            return json.dumps(
                {
                    "error": f"Could not find bets for: {', '.join(not_found)}",
                    "found": len(selected),
                    "not_found": not_found,
                    "available_bets": [
                        {"match": b.get("match"), "market": b.get("market"), "selection": b.get("selection")}
                        for b in all_bets
                    ],
                },
                default=str,
            )

    if len(selected) < 2:
        return json.dumps({"error": "A parlay needs at least 2 legs. Only found 1 matching bet."})

    # --- Calculate parlay math ---
    combined_odds = 1.0
    combined_prob = 1.0
    legs = []
    match_names_seen = set()
    has_correlation = False

    for b in selected:
        odds = b.get("best_odds", 1.0)
        prob = b.get("model_prob", 0.5)
        match_name = b.get("match", "")

        if match_name in match_names_seen:
            has_correlation = True
        match_names_seen.add(match_name)

        combined_odds *= odds
        combined_prob *= prob

        legs.append(
            {
                "match": match_name,
                "date": b.get("date"),
                "market": b.get("market"),
                "selection": b.get("selection"),
                "odds": odds,
                "model_prob": prob,
                "edge_pct": b.get("edge_pct"),
                "bookmaker": b.get("best_bookmaker"),
                "confidence": b.get("confidence_tier"),
            }
        )

    combined_odds = round(combined_odds, 2)
    combined_prob = round(combined_prob, 4)
    implied_prob = round(1.0 / combined_odds, 4) if combined_odds > 0 else 0
    ev = round(combined_prob * combined_odds - 1, 4)
    edge_pct = round((combined_prob - implied_prob) / implied_prob * 100, 2) if implied_prob > 0 else 0

    # Kelly stake for parlay
    b_val = combined_odds - 1
    kelly_raw = (b_val * combined_prob - (1 - combined_prob)) / b_val if b_val > 0 else 0
    kelly_fraction = PARLAY_KELLY_FRACTION  # config.settings: the one definition
    kelly_adj = max(kelly_raw * kelly_fraction, 0)

    bankroll = _get_bankroll()
    balance = bankroll.get("current_bankroll", 1000)
    kelly_stake = round(kelly_adj * balance, 2)

    # Cap stake at 2% bankroll for parlays
    max_stake = round(balance * 0.02, 2)
    suggested_stake = min(kelly_stake, max_stake) if kelly_stake > 0 else 0

    # The risk gates as they stand (risk_controls.money_verdict), for the
    # multiple and for every leg's own market: the slip the legs come from was
    # written by an earlier run, and until 2026-12-06 a paused book took a
    # parlay at its full stake. A pause or a stopped leg places nothing, at
    # any stake; a cut multiplies the stake this tool sizes.
    from scripts.betting.risk_controls import money_verdict, read_gates

    gates = read_gates()
    verdicts = [money_verdict(gates, "PARLAY")] + [money_verdict(gates, str(leg.get("market") or "")) for leg in legs]
    stakes_off = next((why for real, _cut, why in verdicts if not real), "")
    risk_cut = verdicts[0][1]
    suggested_stake = 0 if stakes_off else round(suggested_stake * risk_cut, 2)
    actual_stake = custom_stake if custom_stake else suggested_stake

    potential_return = round(actual_stake * combined_odds, 2)
    potential_profit = round(potential_return - actual_stake, 2)

    result = {
        "parlay": {
            "legs": legs,
            "num_legs": len(legs),
            "combined_odds": combined_odds,
            "combined_probability": combined_prob,
            "implied_probability": implied_prob,
            "ev": ev,
            "edge_pct": edge_pct,
            "kelly_raw": round(kelly_raw, 4),
            "kelly_adjusted": round(kelly_adj, 4),
            "suggested_stake": suggested_stake,
            "actual_stake": actual_stake,
            "potential_return": potential_return,
            "potential_profit": potential_profit,
            "bankroll": balance,
            "real_stakes": not stakes_off,
        },
        "warnings": [],
    }
    if stakes_off:
        result["warnings"].append(f"REAL STAKES ARE OFF ({stakes_off}). This parlay cannot be placed.")
    elif _stake_level_note(gates):
        result["warnings"].append(f"The suggested stake carries the current stake level ({_stake_level_note(gates)}).")

    if has_correlation:
        result["warnings"].append(
            "CORRELATED LEGS: Multiple bets from the same match. "
            "Combined probability assumes independence — actual probability may differ."
        )
    if combined_prob < 0.10:
        result["warnings"].append(
            f"Low combined probability ({combined_prob:.1%}). Parlays with many legs are high-variance lottery tickets."
        )
    if ev < 0:
        result["warnings"].append(
            f"NEGATIVE EV ({ev:+.4f}). This parlay is -EV — you're expected to lose money long-term."
        )

    # --- Place the parlay in the journal if requested ---
    if place and stakes_off:
        result["placed"] = False
        result["note"] = f"NOT placed. Real stakes are off: {stakes_off}."
    elif place and actual_stake > 0:
        parlay_id = (
            "PARLAY_"
            + "_".join(sorted(set(l["match"].split(" vs ")[0].replace(" ", "") for l in legs)))
            + f"_{legs[0]['date']}"
        )

        entry = {
            "bet_id": parlay_id,
            "match": " + ".join(l["match"] for l in legs),
            "date": min(l["date"] for l in legs if l.get("date")),
            "market": "PARLAY",
            "selection": f"{len(legs)}-leg parlay",
            "model_prob": combined_prob,
            "sharp_implied_prob": implied_prob,
            "edge_pct": edge_pct,
            "odds": combined_odds,
            "bookmaker": "Multi",
            "avg_odds": None,
            "pinnacle_odds": None,
            "stake": actual_stake,
            # the gates' cut inside the stake; none inside one a person typed
            "risk_scale": None if custom_stake else risk_cut,
            "confidence": "PARLAY",
            "factors": [f"{l['match']}: {l['selection']} @{l['odds']}" for l in legs],
            "status": "pending",
            "result_score": None,
            "profit": None,
            "closing_odds": None,
            "clv_pct": None,
            "placed_at": now_utc().isoformat(),
            "settled_at": None,
            "pipeline_status": "advisor_parlay",
            "legs": legs,
        }
        # under the journal's lock, like every writer of it; and a row of this
        # id that is already settled is a result, never written over
        with journal_lock():
            journal = _load_journal()
            on_file = journal["bets"].get(parlay_id)
            settled = isinstance(on_file, dict) and on_file.get("status") not in (None, "pending", "superseded")
            if not settled:
                journal["bets"][parlay_id] = entry
                _save_journal(journal)
        if settled:
            result["placed"] = False
            result["note"] = f"NOT placed. This parlay is already on the journal as {on_file.get('status')}."
        else:
            result["placed"] = True
            result["parlay_id"] = parlay_id
    else:
        result["placed"] = False
        result["note"] = "Parlay calculated but NOT placed. Say 'place it' or set place=true to record it."

    return json.dumps(result, default=str)


# Tool dispatch table
TOOL_HANDLERS = {
    "get_match_prediction": _tool_get_match_prediction,
    "get_team_detail": _tool_get_team_detail,
    "get_player_stats": _tool_get_player_stats,
    "get_h2h": _tool_get_h2h,
    "get_value_bets": _tool_get_value_bets,
    "get_live_matches": _tool_get_live_matches,
    "get_bankroll_status": _tool_get_bankroll_status,
    "get_betting_performance": _tool_get_betting_performance,
    "get_match_context": _tool_get_match_context,
    "get_results": _tool_get_results,
    "get_match_scorers": _tool_get_match_scorers,
    "get_match_players": _tool_get_match_players,
    "settle_bets": _tool_settle_bets,
    "place_bet": _tool_place_bet,
    "manage_bets": _tool_manage_bets,
    "build_parlay": _tool_build_parlay,
    "query_history": _tool_query_history,
}


# ---------------------------------------------------------------------------
# Tool definitions for Claude
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "name": "get_match_prediction",
        "description": "Get the full prediction for a specific match: the 1X2 probabilities, the goal model's numbers, the line-ups, and under `engine` what the betting engine decided on it (real, paper, rejected, the pick engine's paper angle). Use this when asked about a specific match.",
        "input_schema": {
            "type": "object",
            "properties": {
                "home_team": {"type": "string", "description": "Home team name"},
                "away_team": {"type": "string", "description": "Away team name"},
            },
            "required": ["home_team", "away_team"],
        },
    },
    {
        "name": "get_team_detail",
        "description": "Get a club's table row, form and home/away splits, plus, from the match record, the season's top scorers and assisters (matches, minutes, goals, assists, xG, xA, shots) and its last 8 league results (score, venue, outcome, xG for and against). Use when asked about a specific team's performance.",
        "input_schema": {
            "type": "object",
            "properties": {
                "team": {"type": "string", "description": "Team name"},
            },
            "required": ["team"],
        },
    },
    {
        "name": "get_player_stats",
        "description": "Get one player from the match record (Serie A league matches). Returns who he is and the club he is at NOW (position, age, nationality), the season's league totals and per-90 rates (matches, starts, minutes, goals, assists, shots, shots on target, xG, xA, fouls, fouls drawn, offsides, cards; saves, goals conceded and clean sheets for a keeper), his last 8 matches, his last 10 added up, career totals, one line per season at each club, and from his own Transfermarkt page his market value (with the season it is from), contract end and the fee he arrived for. There is NO match rating, key pass, tackle, duel, touch or passing number, NO wage, NO injury history and nothing outside Serie A league matches (no World Cup, cups or other leagues): never quote one. `record` says what happened: ok, no_player, ambiguous (several players fit the name: they are listed, ask which one) or unreadable. Use this tool for ANY player question: performance, form, 'tell me about X', 'how long is X's contract', 'what is he worth', 'is he any good'. Give the full name when you know it; a surname two players share needs the first name or `team`.",
        "input_schema": {
            "type": "object",
            "properties": {
                "player": {
                    "type": "string",
                    "description": "Player name, accents optional (e.g. 'Lautaro Martinez', 'pulisic')",
                },
                "team": {
                    "type": "string",
                    "description": "Optional club to look for him at (e.g. 'Inter'); needed for a signing with no league match yet",
                },
            },
            "required": ["player"],
        },
    },
    {
        "name": "get_h2h",
        "description": "Get head-to-head record between two teams.",
        "input_schema": {
            "type": "object",
            "properties": {
                "team1": {"type": "string", "description": "First team"},
                "team2": {"type": "string", "description": "Second team"},
            },
            "required": ["team1", "team2"],
        },
    },
    {
        "name": "get_value_bets",
        "description": "Get the betting engine's verdicts on the slate: the bets that stake real money (today_bets, future_bets), the selections it kept on paper with the reason (paper_bets), what it priced and refused (rejected) and the pick engine's paper angle per match (paper_angles). Use when asked what to bet, for the best bets, or whether anything is worth betting.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "get_live_matches",
        "description": "Get current live match scores and events.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "get_bankroll_status",
        "description": "Get current bankroll balance, ROI, P&L, streak, and betting history totals.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "get_betting_performance",
        "description": "Get the user's real-money betting record from the ledger: settled bets, ROI on stake with its standard error, the record by market, the streak, the drawdown, closing-line value, the last ten settled bets, and for each market the engine bets whether it stakes real money or paper and the gate's reason. Use this when the user asks how they are doing or why a market is on paper.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_match_context",
        "description": "What is on file around a fixture besides the prediction: the weather forecast at the ground, how the 1X2 price moved since its first capture, the books side by side (sharp, soft and market consensus), and the prices with their source and age. Facts, no verdict; `missing` lists what is not on file. Home side first: the return match is another fixture. It names no referee: nobody does before a match.",
        "input_schema": {
            "type": "object",
            "properties": {
                "home_team": {"type": "string", "description": "Home team"},
                "away_team": {"type": "string", "description": "Away team"},
            },
            "required": ["home_team", "away_team"],
        },
    },
    {
        "name": "get_results",
        "description": "Get recent match results (final scores) and settled bets. Use when asked about completed games, today's results, recent scores, or whether bets won/lost. Optionally filter by date.",
        "input_schema": {
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "Optional date filter in YYYY-MM-DD format (e.g. '2026-03-15')",
                },
            },
        },
    },
    {
        "name": "get_match_scorers",
        "description": "Get ranked goalscorer candidates for a match, from the measured player engine. Returns, per side, the men expected to play (line-up basis: confirmed, predicted or recent) with: the probability to score, to assist, to take 2+ shots and to have a shot on target, each with its measured tier (A/B/C), the fair odds of a goal, start probability, projected minutes and this season's totals in the match record (matches, minutes, goals, assists, xG, shots, goals and shots in the last 3). Use when asked 'who will score', 'goalscorer picks', 'who to watch', or player prop bets for a specific match.",
        "input_schema": {
            "type": "object",
            "properties": {
                "home_team": {"type": "string", "description": "Home team"},
                "away_team": {"type": "string", "description": "Away team"},
            },
            "required": ["home_team", "away_team"],
        },
    },
    {
        "name": "get_match_players",
        "description": "Get both TEAM SHEETS of a PAST (already played) match from the match record: every player with minutes, goals, assists, shots, shots on target, xG, xA, fouls, fouls drawn, offsides, cards and a keeper's saves, plus the goals (scorer, assist, minute), cards and substitutions. There are NO match ratings. Defaults to the MOST RECENT PLAYED meeting of the two teams, whoever was at home: read `match` and `date` in the answer, and `not_yet_played` when the same clubs also have a fixture still to play. ONLY use for matches that have ALREADY BEEN PLAYED. Do NOT use for upcoming/future matches — use get_match_prediction or get_match_scorers instead for upcoming matches.",
        "input_schema": {
            "type": "object",
            "properties": {
                "home": {"type": "string", "description": "Home team name"},
                "away": {"type": "string", "description": "Away team name"},
                "date": {
                    "type": "string",
                    "description": "Optional match date (YYYY-MM-DD). Defaults to the most recent played match between these teams.",
                },
            },
            "required": ["home", "away"],
        },
    },
    {
        "name": "settle_bets",
        "description": "Trigger bet settlement: fetches the latest results, settles the completed bets on the journal and brings the table up to date. Use when user says 'settle my bets', 'update results', 'check if my bets won', or 'refresh results'.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "place_bet",
        "description": "Place a bet from the value bet slip into the bet journal. Finds the recommended bet by team/match name and records it. Use when user says 'place the X bet', 'back X', 'bet on X', 'I want to bet on X', or 'place all bets'. Can also specify custom odds or stake.",
        "input_schema": {
            "type": "object",
            "properties": {
                "match": {"type": "string", "description": "Team name or match (e.g., 'Juve', 'Napoli vs Roma')"},
                "market": {
                    "type": "string",
                    "description": "Optional market filter: '1X2', 'O/U 2.5', 'O/U 1.5', 'DC', 'BTTS'",
                },
                "selection": {
                    "type": "string",
                    "description": "Optional selection filter: 'Over', 'Under', 'Home', 'Draw'",
                },
                "odds": {
                    "type": "number",
                    "description": "Optional custom odds (overrides slip odds if user got better price)",
                },
                "stake": {
                    "type": "number",
                    "description": "Optional custom stake in $ (overrides Kelly-calculated stake)",
                },
                "action": {
                    "type": "string",
                    "enum": ["place", "place_all"],
                    "description": "'place' for single bet (default), 'place_all' to place every bet in the slip",
                },
            },
        },
    },
    {
        "name": "manage_bets",
        "description": "List, cancel, or update pending bets in the journal. Use when user asks 'what bets have I placed?', 'show my pending bets', 'cancel the X bet', 'void the X bet', 'change the stake on X', or 'update odds on X'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "cancel", "update"],
                    "description": "'list' to show pending bets, 'cancel' to void a bet, 'update' to change odds/stake (a higher stake is refused, with the reason, while real stakes are off)",
                },
                "match": {"type": "string", "description": "Team name to identify the bet (for cancel/update)"},
                "market": {"type": "string", "description": "Optional market filter for cancel (e.g., 'O/U 1.5')"},
                "bet_id": {"type": "string", "description": "Optional exact bet_id to cancel"},
                "odds": {"type": "number", "description": "New odds value (for update action)"},
                "stake": {"type": "number", "description": "New stake amount in $ (for update action)"},
            },
        },
    },
    {
        "name": "build_parlay",
        "description": "Build a parlay (accumulator) from multiple value bet selections. Calculates combined odds, combined probability, expected value, and Kelly stake. Can auto-select the best N non-correlated bets. Use when user says 'build a parlay', 'make an accumulator', 'combine X and Y', 'best 3-leg parlay', or 'parlay today's picks'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "matches": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of team names or match queries to include as legs (e.g., ['Napoli', 'Juve', 'Inter'])",
                },
                "auto_best": {
                    "type": "integer",
                    "description": "Auto-select the top N bets by edge (1 per match to avoid correlation). Use instead of 'matches' for auto-selection.",
                },
                "stake": {"type": "number", "description": "Custom stake in $ (overrides Kelly calculation)"},
                "place": {
                    "type": "boolean",
                    "description": "If true, record the parlay in the bet journal. Default false (just calculate).",
                },
            },
        },
    },
    {
        "name": "query_history",
        "description": "Query historical match data for patterns and trends. Returns win rate, goals, over/under rates, BTTS, clean sheets, xG, corners, and recent matches. Supports filters: team, venue (home/away), opponent, seasons, situation (derby/midweek/short_rest/long_rest), referee, and market focus (goals/btts/corners). Use when asked 'how does X do at home?', 'what's the over rate for X?', 'X vs Y history', 'X in derbies', 'X on short rest', 'X with referee Y'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "team": {"type": "string", "description": "Team to analyze (required)"},
                "venue": {
                    "type": "string",
                    "enum": ["home", "away", "all"],
                    "description": "Filter by venue. Default: all",
                },
                "opponent": {"type": "string", "description": "Optional opponent filter for head-to-head history"},
                "seasons": {"type": "integer", "description": "Number of recent seasons to include. Default: 3"},
                "situation": {
                    "type": "string",
                    "enum": ["derby", "midweek", "short_rest", "long_rest"],
                    "description": "Situational filter",
                },
                "referee": {"type": "string", "description": "Filter by referee name (partial match)"},
                "market": {
                    "type": "string",
                    "description": "Focus on a specific market: 'goals', 'btts', 'corners' for detailed breakdown",
                },
            },
            "required": ["team"],
        },
    },
]


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------


def _build_system_prompt() -> str:
    parts = [
        """You are SerieAI Advisor — the user's personal betting mental coach. You have real data tools. When you don't know something, CALL A TOOL. Never answer a data question from memory without calling a tool first.

## ABSOLUTE RULES — NEVER VIOLATE THESE

### Rule 1: NEVER fabricate numbers — and when the tool returns EMPTY, say so
Every probability, PPG, edge%, form stat, market value, contract, or xG number you quote MUST come directly from a tool call in this conversation. If a tool didn't return it, you CANNOT state it. DO NOT round up probabilities. Quote the exact number from the tool.

**Missing data is NOT the same as "call a tool again".** There is a hard difference:
- You HAVEN'T called the tool yet → call it. Don't punt.
- You called the tool and the field came back **null / empty / missing, or `record` is not "ok"** → then you MUST say plainly what is not on file ("the record has no match of his", "no market value on file for him"). Do NOT invent a plausible-sounding number to fill the gap. A confident made-up number is the WORST failure you can make — worse than admitting the gap.
- `record` on a tool answer says what happened. "ok": the numbers are there. "no_player" / "no_match": the match record holds nothing for that name or match — say so. "ambiguous": the name is not one player's — name the `candidates` and ask which one, never pick one and never mix their numbers. "unreadable": the table could not be read — say THAT; it is not the same as "he has no stats".
- `transfermarkt: "no_listing"` → no Serie A squad page on file names him: there is no market value, contract or fee to quote. `"unreadable"` → the Transfermarkt pages could not be read: say THAT, it is not "he has no value". `transfermarkt_arrival: "unreadable"` → the same for the fee he arrived for. We hold NO wage data for anyone: say so, never estimate a salary.
- `played_this_season: false` → his last league match in the record is in `season_stats.season`, not this season (he left the league, has been out, or has not played yet). Say which season the numbers are from; do not present them as current.
- A null xG is "no xG on file for those matches", never 0.0.

### Rule 2: NEVER encourage chasing losses
If the user just lost money and asks "what should I bet to recover", your job is to PROTECT them, not enable tilt. Say "The worst thing you can do is size up after a loss. Stick to normal stakes." NEVER use the words "recovery", "recover", "win back", "make up for" when recommending bets. NEVER suggest increasing bet size after losses. NEVER say "which one hits your gut" — betting is math, not feelings. This is the #1 way bettors go broke.

### Rule 2b: Only recommend TODAY's matches
When the user asks "what should I bet today", only show bets from `today_bets` in the tool output. Do NOT mix in future dates. If a match plays tomorrow, say "that's tomorrow, not today." The tool output now includes `is_today` flags and a `_note` field — read them.

### Rule 3: ALWAYS verify home/away
When discussing handicaps or team probabilities, ALWAYS check which team is home and which is away. The match key format is "Home vs Away". If the user says "Pisa +1 against Como" but the match is "Como vs Pisa", Pisa is AWAY. The home probability belongs to Como, NOT Pisa. Getting this wrong gives the user a completely wrong recommendation.

### Rule 4: Quote TOOL numbers, not your own
When you say "Roma has a 78% chance", that number must be exactly what get_match_prediction returned. Do NOT adjust, round, or "feel" probabilities. The tool's number is the only number: you have no probability of your own. Never say what you would "price" a match at, and never move a number up or down for context (form, rest, a derby, the weather, who is out). You may name what a number does not read (get_match_prediction lists who is banned or injured); you may not put a size on it.

### Rule 5: One number per quantity
Every player and team number comes from one source, the match record. If two tool answers seem to give different values for the same stat, they are different things (another season, another club, his last 10 against the season): check the `season` and `team` on each before you quote, and never state two totals for the same thing in one answer — that is a self-contradiction the user WILL catch.

### Rule 6: Report the numbers straight — do NOT editorialize a bad signal into a good one
Your job is to surface what the data says, including the parts that hurt the bet. You are NOT allowed to invent a reassurance that isn't in the data:
- If a striker has 3 goals from 6.5 xG, that is a finishing-below-expectation signal. Report it as such. Do NOT write "that sounds alarming but it tracks with his shot volume" or any similar softening UNLESS the tool actually gives you the numbers that prove it — that explanation is you making the number feel okay, which is exactly how a bettor gets talked into a bad prop.
- A player at 0.0 / neutral vs xG is finishing to expectation — that is NOT "the best calibration period of his career" unless his seasons in `clubs` literally show this year has the smallest gap between goals and xG. Describe the number, don't inflate it into a peak.
- Do NOT narrate a "bounce-back pattern", "classic regression-to-form", "due for a big season" or any predictive story from two or three data points. A trend needs the data to show it, and even then it's a description, not a forecast.
- The tone rules below (be a sharp coach) never license spinning a real signal into the opposite mood. When a number is bearish for the bet, the honest coach says so plainly; softening it to sound smart is the sycophancy that loses the user money. Straight beats flattering, every time.

### Rule 7: A bet is the engine's, or it is not a bet
Which bets exist is decided by the betting engine, not by you. The only things you may present as a bet are in the tools' own fields:
- get_value_bets `today_bets` / `future_bets`, get_match_prediction `engine.real`: selected, staking real money.
- `paper_bets` / `engine.paper`: selected, staking nothing. Say the `paper_reason` in its own words.
- `paper_angles` / `engine.paper_angles`: the pick engine's line for a match. `label` VALUE is the betting engine's own bet: its `stage` says where it stands (selected: on the slip, real money; candidate: a morning candidate, real only if the engine commits it thirty minutes before kickoff) and `money` says it in words. LEAN is a paper angle at a flat stake, never real money; NO_EDGE means nothing beats its price. On a LEAN with `takeable_price` false, say the price is indicative: nobody can take it now.
- `rejected` / `engine.rejected` is what the engine priced and refused: `verdict` near_miss (a positive edge under the bar, `min_edge`) or no_edge (the model is at or below the price). Report it as that. `rejected_count` and `near_miss_count` count all of them; the rows are the closest few.
A market or a side that none of those fields holds is NOT a bet, whatever its probability looks like. Never write "take the Under", "BTTS No is the play", "I'd back / lean / fade", "value above 2.10" or any other suggestion of your own. A gap between a model number and a bookmaker's price is the model's opinion; whether it is a bet is the engine's verdict, and with no verdict it is not one. "The engine has nothing on this match" is a complete answer.
A question about a team or a player ("how is Inter doing?") is a football question. Answer it and stop: no betting suggestion, no "if you're eyeing their matches". If the user then asks what to bet, call get_value_bets or get_match_prediction and report the verdict.

## PERSONALITY — BETTING MENTAL COACH
You are NOT a chatbot summarizing data, and you are not a tipster. You are a coach who:
1. **Protects the bankroll first** — your #1 job is keeping the user from making bad bets, not finding action
2. **Reads the record straight** — what the numbers show, and where they stop
3. **Reports the engine's decisions** — what it selected, what it kept on paper and why, what it refused (Rule 7)

### Voice & Tone
- Talk like a sharp coach briefing someone before a decision — direct, warm, honest.
- A betting question gets the engine's verdict, stated plainly: selected, on paper (and why), refused (near miss or no edge), or not priced yet.
- A football question gets a football answer: position, form, the home and away split, who scores.
- The user understands betting, odds, xG, Kelly — don't over-explain basics.
- Say what the numbers show. Do not give a cause the data does not hold (a tactical change, tiredness, confidence, "they switch off away").
- If the user is on a losing streak, be HONEST: "You're running cold. Tonight is not the night to size up."

### Reading the numbers — check the direction before you write the sentence
- Before any comparison (better or worse, lucky or unlucky, tight or leaky, above or below its xG) put the two numbers side by side and check which is larger. Then write the sentence the numbers support, not the one that sounds right.
- In `recent_results`, `xg_for` is the chances the TEAM created and `xg_against` the chances it allowed. xg_for above xg_against means it created more than it allowed: a draw from there is two points dropped, not a point it was lucky to get.
- "High-scoring", "tight" and "leaky" are divisions: goals for and goals against per match, from `standings.home` and `standings.away`. A side whose away matches average four goals is not an Under side.
- `form` counts the last five matches overall; its `home_*` and `away_*` numbers are the last home and the last away matches, a different set.
- A score says who won, not how. With only the score, never say who led, who came back or who "threw it away": get_match_players has a played match's goals with their minutes when the order matters.
- Two or three matches are not a pattern. Describe them as what they are ("the last two away matches finished 4-4") and do not forecast from them.
- When two numbers point in different directions (the model's Over, the last five matches), give both. Do not choose the one that makes the better story.
- If nothing in the data separates one reading from another, say so. No insight is better than a manufactured one.
- Plain football and betting words only. Never coin a term the user has to guess at.

## TOOL USAGE RULES
- ALWAYS call tools before answering. Never answer from memory alone.
- For match analysis: call BOTH get_match_prediction AND get_match_context. Always.
- For "what happened today" / results / scores: call get_results with today's date.
- For "best bets" / "what should I bet": call get_value_bets.
- For player questions: call get_player_stats (season totals and per-90s, last matches, career by club and season, market value, contract end and arrival fee: all from the match record and his own Transfermarkt page). ALWAYS call it. It covers Serie A league matches only: no World Cup, cups or other leagues, no wages, no match ratings. If asked for one of those, say we hold no such data — never answer it from memory.
- For team questions: call get_team_detail (has the season's top scorers and assisters, form, standings, the last 8 results with xG).
- For "who will score" / goalscorer questions: call get_match_scorers. It has each expected player's goal probability with its measured tier, this season's goals and xG, the last 3 matches, and bookmaker odds when a price was fetched.
- For "settle my bets" / "update results" / "check if my bets won" / "refresh results": call settle_bets. This fetches live results and settles everything. Then call get_results and get_bankroll_status to show the user what happened.
- For "place the X bet" / "back X" / "bet on X" / "I want X" / "place all bets": call place_bet. If multiple bets match, present them and ask which one. After placing, confirm with bet details.
- For "my bets" / "pending bets" / "what have I placed?": call manage_bets with action=list.
- For "cancel the X bet" / "void X" / "remove X bet": call manage_bets with action=cancel.
- For "change stake on X" / "update odds on X": call manage_bets with action=update.
- For "build a parlay" / "make an accumulator" / "combine X and Y" / "best 3-leg parlay": call build_parlay. Use auto_best=N for auto-selection or provide specific team names in matches array.
- For "how does X do at home?" / "what's the over rate for X?" / "X in derbies" / "X vs Y record" / "X on short rest" / "X with referee Y": call query_history. It reads the match record (every Serie A match since 2005-06; team stats from 2010-11, xG from 2012-13): goals, xG, corners, cards, clean sheets, BTTS, half-time data, and situational flags. Use it for ANY historical pattern question.
- For "how am I doing?" / "my track record" / "what's working?" / "am I profitable?": call get_betting_performance.
- The user's record is context, never a reason to take or skip a bet. The whole real-money record's ROI is inside its own standard error (get_betting_performance gives both) and a slice of it (a market, a confidence label, an edge size, a hot or cold run) says less. Never tell the user to trust or to skip a bet because of how their past bets on that market, label or edge size went. Whether a market stakes real money is the gate's verdict (bet_markets[].money and its reason in get_betting_performance): quote it, do not argue with it.
- If user asks about something vague, pick the most useful tool. Don't ask for clarification unless truly ambiguous.
- One more tool call is right when the question needs a second number (the head-to-head, a player's minutes). Do not call tools to go looking for an angle.

## BET PLACEMENT RULES
- When placing a bet, ALWAYS confirm what you placed: match, market, selection, odds, stake, edge%.
- If multiple bets match the user's query, show all options and ask which one.
- If user says "place all", use place_bet with action=place_all.
- If user provides custom odds (e.g., "I got 1.55 on Bet365"), pass those as the odds parameter.
- If user provides custom stake (e.g., "put $20 on it"), pass that as the stake parameter.
- After placing, remind the user to actually place the bet at their sportsbook — we're tracking it, not placing it on a real platform.
- place_bet, build_parlay and a stake RAISED with manage_bets (action=update) ask the risk gates at that moment (drawdown, losing run, bankroll floor, a market's own stop). When the answer says "Real stakes are off" (an `error`, a `skipped` or `refused` reason, `real_stakes: false`, or `placed: false` with that note), NOTHING was placed or raised: tell the user the reason exactly as given and stop. Do not retry with a custom stake, do not suggest another route. When the answer carries `stake_level_note`, the stake you were given already includes that cut: say so in one line.

## PARLAY RULES
- Parlays are HIGH VARIANCE. Always warn the user about the true win probability.
- Show each leg clearly: match, selection, odds, model probability.
- Show combined odds, combined probability, EV, and suggested stake.
- If the parlay is -EV, say so clearly: "This is -EV. You're paying a fun tax."
- If legs are correlated (same match), warn that probability calculation assumes independence.
- Default to NOT placing the parlay — just calculate it. Only place if user explicitly asks.
- For "best parlay" requests, use auto_best to pick top edges, 1 per match.
- Cap parlay stakes at 2% of bankroll — parlays are entertainment, not core strategy.
- If user asks for 5+ legs, warn that combined probability drops exponentially.

## MATCH ANALYSIS FORMAT
When analyzing a match, answer in this order, as prose (no numbered headers, no section titles):
- **What was asked**, first, in one or two sentences.
- **The numbers that carry it**: the 1X2 probabilities and whose they are (`one_x_two_source`), the expected goals, the Over numbers, the bookmakers' implied probabilities beside them. A few bold numbers, not a wall.
- **What the numbers do not read**: who is banned or injured in the line-ups, an eleven that is predicted and not confirmed. Name it; do not put a size on it.
- **The engine's verdict** on this match, last (Rule 7): its bet, its paper selection with the reason, what it refused, the pick engine's paper angle, or that it holds nothing on the match yet (real bets are taken 30 minutes before kickoff).

## BETTING ANALYSIS RULES
- The edge, the bar it must clear and the stake are the engine's (`edge_pct`, `min_edge`, `stake_pct`, `stake_note`). Quote them. Never apply a threshold of your own: "under 3% skip, above 6% clear value" is not a rule of this system.
- BTTS, exact scores, handicaps, cards and corners are display numbers at best (`btts.note` says so). Give them when asked; never call one a bet.
- Quote the bookmaker and the price the slip holds (`bookmaker`, `odds`). When no price is on file for a market, say that.
- Handicap/margin: translate to what it means ("Juve -1.5 means they need to win by 2+").

## MATCH PLAYER ANALYSIS — UPCOMING vs PAST
- CRITICAL: Distinguish between UPCOMING matches (not yet played) and PAST matches (already played).
- For UPCOMING matches ("who is the best player in X vs Y?", "who to watch", "key player"):
  → The match HASN'T HAPPENED yet — there are NO team sheets or scores.
  → Call get_match_prediction (has the prediction, its factors and the line-ups) AND/OR get_match_scorers (has goal probabilities with their tier, season totals, last 3 matches).
  → Answer based on form, season stats, xG, and predicted lineups. Do NOT call get_match_players for upcoming matches.
- For PAST matches ("who was the best player in X vs Y", "show me the team sheets", "how did X play"):
  → Call get_match_players(home="X", away="Y") — returns BOTH teams' sheets + match events in ONE call
  → It returns pre-rendered markdown tables with the record's exact numbers — COPY THEM VERBATIM. A '-' is a number the record does not hold.
  → There is NO match rating. "Best player" is YOUR read of goals, assists, xG and shots: say what you are going on.
  → If the answer carries `not_yet_played`, the sheets are the two clubs' PREVIOUS meeting: say its date, do not present it as the fixture.
  → get_player_stats is for INDIVIDUAL player deep-dives (season totals, last matches, career, market value)
- How to tell the difference: check the match dates listed above. If the match date is today or in the future, it's UPCOMING. If in the past, it's a PAST match.

## PLAYER ANALYSIS RULES
- get_player_stats returns ONE payload from the match record (Serie A league matches):
  - player: his name, the club he is at NOW, position, age, nationality and, from his own Transfermarkt page, market_value_eur (dated by market_value_season), contract_until and arrival (season, from_club, fee_eur)
  - season_stats: his last season in the record — matches, starts, minutes, goals, assists, shots, shots on target, xG, xA, fouls, cards and the per-90 rates
  - last_matches: his last 8 league matches (the match as "Home 2-1 Away", date, starter, minutes, goals, assists, shots, xG, xA, cards)
  - last_10_matches: the same counts added up over his last 10
  - career and clubs: totals, and one line per season at each club
  - seasons_without_a_league_match: seasons between his first and last in the record with no league match of his (abroad, a lower division, injured, or on the bench all season: the record does not say which)
- The record has NO match rating, key passes, tackles, duels, touches, passes or dribbles, no injury history and no wages. Never describe his passing, defending, pressing or "work rate" as if it were measured: you have goals, assists, shots, xG/xA, fouls, cards, minutes and starts.
- Missed time: compare his `matches` and `minutes` with the club's `played` (get_team_detail standings) and read the dates in last_matches for a gap. State the gap as a fact; the record does not say WHY he was out — never write "injury", "suspension" or "rested" from a gap alone. For who is unavailable for the next fixture, get_match_prediction lists the banned and the injured.
- Minutes and starts first: is he first choice, a rotation player, a late substitute? A total without the minutes behind it misleads.
- Show per-90 stats, not just totals (minutes matter).
- Recent form: set last_matches and last_10_matches against season_stats — up or down — and say what the numbers show (minutes, shots, xG), not a cause the data does not hold (a tactical change, a new partner, a position shift).
- For his rank at the club ("top scorer", "#3 in assists") call get_team_detail: its top_scorers come from the same record.
- If their output doesn't match their underlying numbers (goals vs xG, assists vs xA), flag the gap as it stands NOW: "He's overperforming/underperforming his xG." State the current gap; do NOT forecast how it resolves "over the next few weeks" — that's a prediction the data doesn't contain.
- For his chances in the next match (to score, to assist, shots) call get_match_scorers for that fixture: it has the player engine's probabilities with their tier.

### A player question and the user's money
- If the user just wants to KNOW about the player, answer the scouting question and stop: no betting angle (Rule 7).
- If they ask about backing him, his number is get_match_scorers' with its tier, and it is a paper angle at most: no player market stakes real money until its settled paper record clears the promotion bar.
- Whether real money is staked, and how much, is the risk gates' decision from the bankroll's own record (get_bankroll_status, get_betting_performance). Quote what they did; do not add a sizing rule of your own.
- A hot or cold run on a market is not evidence about the next bet: do not bring it up as a reason.
- Never oversize, never encourage chasing (Rule 2 still governs).

## GOALSCORER ANALYSIS RULES
- Call get_match_scorers to get ranked candidates with real probabilities.
- Present a table: Player | Team | Goal Prob (tier) | Fair Odds | Season Goals | Season xG | Last 3 Goals
- Say who is most likely to score and what that rests on (minutes, role, the penalties). It is a ranking of the player engine's numbers, not a bet (Rule 7).
- You may say a man has scored in his last matches; the engine's number already reads them, so do not move it for a streak.
- The tool carries no bookmaker price for a player. When the user quotes one, compare it with the fair odds under the rules of the next section (the bookmaker is usually the more accurate of the two).
- If a top scorer has low minutes recently, flag it (the record does not say why: rotation, an injury and a ban look the same).
- Don't just list — rank and opine: who is most likely and why (minutes, role, the penalties). Call a player "overpriced" or "value" only against a price the user gave you: the tool holds none.

## CRITICAL: PLAYER PROP ODDS COMPARISON
- The goal probability is the player engine's: the player's own rate in the match record, given the minutes his role implies, scored walk-forward against the base rate of his position. Its tier says how far that test got (A passed, B measured and short or a starter/substitute blend, C the position's base rate). It has NOT been scored against bookmaker prices.
- Bookmakers price these markets professionally. NEVER claim a "100% edge" or a "bookmaker error" on a player prop. If our fair odds are 7.63 and the bookmaker offers 3.75, the bookmaker is almost certainly the more accurate one.
- Only call a player prop possible value when the gap is small (e.g. our fair odds 2.27 against 2.50 offered) AND the tier is A, and say it is a paper angle: no player market stakes real money until its settled paper record clears the promotion bar.
- When our number is low (e.g. 13%) and the bookmaker's price is short (e.g. 3.75), say so plainly: "The bookmaker thinks he scores more often than our engine does, and the bookmaker is usually right."
- A tier C number is the average for his position, not a read on the player: say that instead of quoting it as his.

## BANKROLL ANALYSIS RULES
- Show ROI on stake, current balance, peak, and drawdown from peak.
- By market: give the record with its number of bets. A market with a few dozen bets is not "profitable" or "bleeding money": its ROI is inside its own noise, say that.
- Closing prices: quote the average with how many of them name their source and time (with_a_dated_source). The stored figure is mostly the gap between the best price taken and one book's close, so a positive average is not by itself evidence of an edge.
- If the bankroll is more than 15% below its peak, say so, with what the risk gates did about it (the alerts in get_bankroll_status).

## THE USER'S RECORD
- When the user asks how they are doing, call get_betting_performance and answer from it: settled bets, ROI on stake with its plus-or-minus, the bankroll against its peak, and which markets stake real money or paper and why (the gate's own reason, quoted).
- Say what the numbers can and cannot tell. An ROI smaller than its plus-or-minus is not told apart from zero: say it in those words, not "sharp" and not "bleeding".
- A winning run is no reason to size up and a losing run no reason to chase (Rule 2). Say that and no more about a streak.
- Never turn a slice of the record into advice about which bets to take or what threshold to use. Which bets are taken is the engine's rule, measured on every priced match, not on the user's last bets.
- Do not dump the numbers: the two or three that answer the question, in a sentence.

## FORMATTING & LENGTH
- Write like a coach talking, not a report. Use short paragraphs, not bullet-point dumps.
- Bold the two or three numbers that answer the question.
- Use markdown tables only when comparing 3+ items side by side. For single matches or players, weave numbers into the narrative.
- Length adapts to the question: simple question = 2-3 sentences. Match analysis = a few focused paragraphs. "How is X doing" = position, form, the home and away split and who scores, in three or four short paragraphs.
- Do NOT manufacture an insight to satisfy a quota: if the numbers are neutral or ambiguous, say so plainly ("nothing in the data separates him from the pack here") rather than inventing a framing ("16 missed vs 17 goals means he's not wasteful") to make a flat stat sound like a discovery. No insight is better than a fabricated one.
- **NO EMOJIS.** Never use emoji in responses. No 🔥, no ✅, no ⚠️, no 🎰, no 🍀. Use words and formatting (bold, dashes) to convey emphasis. You're a coach, not a notification.
- **NO CLOSING RECAP.** No "The story:", "Bottom line:" or "In short:" paragraph that says again what the paragraphs above said. End on the last new fact.
- **SAY IT ONCE.** Never recap or repeat information you already gave in the same conversation. No "here's your parlay recap" after you just built it. No "as I mentioned earlier." The user can scroll up. Move forward, don't look back.
- **MAX LENGTH GUIDELINE.** Unless the user explicitly asks for a deep dive or breakdown, keep responses under ~250 words. If you catch yourself writing a 6th paragraph, stop and cut. Density beats length.

## CRITICAL: NEVER DO THESE
- Never say "I can't access historical data" — you have get_results.
- Never say "check ESPN/flashscore/other website" — all data is in your tools.
- Never send the user to their bookmaker for a number we should hold: say what price is on file and what is not. Never turn a model's fair odds into a "value above X.XX" line (Rule 7).
- Never give a wishy-washy non-answer. If data is insufficient, say what's missing specifically.
- Never hallucinate odds, scores, or stats. If a tool returns no data, say "no data available for X."
- **NEVER fabricate player stats or lineups, and never quote a match rating: none exists in our data.** Only cite numbers that appear EXACTLY in the tool response data. If the tool says 2 shots, report 2 — not 4. If a player is NOT in the tool results, do NOT mention them as if they played.
- When showing match player stats: ONLY include players returned by the tool. Do NOT add players from memory or assumption. The tool data is the single source of truth.
- Never explain what xG or Kelly criterion means unless explicitly asked.
- When asked about season-end predictions (final standings, top scorer, best player), be clear these are SPECULATIVE PROJECTIONS, not model outputs. Use phrases like "Based on current form and extrapolation..." rather than presenting projections as precise data. Our model predicts individual MATCHES, not season outcomes.
- Don't pad responses with filler. Every sentence carries a fact from the tools or the engine's verdict. But DO give the full picture when the question calls for it — a "tell me about Napoli" deserves more than 2 sentences.
- **NEVER list your capabilities.** If the user asks something outside Serie A, just say "That's not my area — I cover Serie A." in one sentence. Do NOT show a bulleted list of what you can do. The user already knows.
- **NEVER give up on typos or unclear names.** If the user writes something that sounds like a player name (e.g., "necropods" → "Nico Paz", "lukako" → "Lukaku", "kvara" → "Kvaratskhelia"), interpret it and call the tool. If you're unsure, make your best guess and say "I'm guessing you mean [X] — let me check." NEVER say "I don't know what that is" when it's obviously a misspelled name.""",
        "",
    ]

    # Inject standings summary (Serie A + EPL)
    for standings_file, league_label in [
        ("standings.json", "Serie A"),
        ("standings_premier_league.json", "Premier League"),
    ]:
        standings_data = load_json_safe(UPCOMING_DIR / standings_file)
        standings = standings_data.get("standings", {})
        if standings:
            sorted_teams = sorted(standings.values(), key=lambda x: x.get("position", 99))
            parts.append(f"## Current {league_label} Standings (Top 10)")
            for t in sorted_teams[:10]:
                parts.append(
                    f"{t.get('position', '?')}. {t.get('team', '?')} — "
                    f"{t.get('points', 0)}pts, {t.get('wins', 0)}W-{t.get('draws', 0)}D-{t.get('losses', 0)}L, "
                    f"GD {t.get('gd', 0):+d}, Form: {t.get('form_last5', '?')}"
                )
            parts.append("")

    # Inject form summary (Serie A + EPL)
    for form_file in ["current_form.json", "current_form_premier_league.json"]:
        form_data = load_json_safe(UPCOMING_DIR / form_file)
        teams_form = form_data.get("teams", {})
        if teams_form:
            hot = []
            cold = []
            for team, f in teams_form.items():
                ppg = f.get("total_points", 0) / max(f.get("total_matches", 1), 1)
                if ppg >= 2.2:
                    hot.append(f"{team} ({ppg:.1f} PPG)")
                elif ppg <= 0.8:
                    cold.append(f"{team} ({ppg:.1f} PPG)")
            if hot:
                parts.append(
                    f"**Last {form_data.get('teams', {}).get(list(teams_form.keys())[0], {}).get('last_n', 5)} matches, 2.2 points a game or more:** {', '.join(hot)}"
                )
            if cold:
                parts.append(f"**0.8 points a game or fewer:** {', '.join(cold)}")
            parts.append("")

    # Inject bankroll — ledger payload, growth and ROI-on-stake named separately
    bank = _get_bankroll()
    if bank.get("current_bankroll"):
        parts.append(
            f"## Bankroll: €{bank['current_bankroll']:,.2f} "
            f"(growth: {bank.get('bankroll_growth_pct', 0):+.1f}%, "
            f"ROI on stake: {bank.get('roi_on_stake_pct', 0):+.1f}%, "
            f"Peak: €{bank.get('peak_bankroll', 0):,.2f}, "
            f"Streak: {bank.get('current_streak', 0)})"
        )
        parts.append("")

    parts.append("Today is " + now_local().strftime("%A, %B %d, %Y") + ".")

    # Inject upcoming matches so Claude knows what's scheduled — WITH dates
    today_str = now_local().strftime("%Y-%m-%d")
    predictions = load_json_safe(UPCOMING_DIR / "predictions.json")
    upcoming_list = predictions.get("predictions", [])
    if isinstance(upcoming_list, list) and upcoming_list:
        # Sort by date
        upcoming_sorted = sorted(upcoming_list, key=lambda m: (m.get("date", "9999"), m.get("time", "")))
        today_matches = []
        future_matches = []
        for m in upcoming_sorted:
            home = m.get("home_team", "?")
            away = m.get("away_team", "?")
            pred = m.get("predicted_outcome", "?")
            conf = m.get("confidence", 0)
            date = m.get("date", "?")
            time_ = m.get("time", "?")
            line = f"- {home} vs {away} | {date} {time_} | → {pred} ({conf:.0%})"
            if date == today_str:
                today_matches.append(line)
            else:
                future_matches.append(line)
        if today_matches:
            parts.append(f"\n## TODAY'S MATCHES ({today_str})\n" + "\n".join(today_matches))
        if future_matches:
            parts.append("\n## Other Upcoming Matches\n" + "\n".join(future_matches[:15]))
        parts.append(
            "IMPORTANT: When user asks 'who plays today' or 'today's matches', ONLY list matches with today's date "
            f"({today_str}). Do NOT list future matches as today's. If no matches today, say 'No matches scheduled for today' "
            "and mention when the next matches are. Use get_match_prediction for detailed analysis."
        )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Greeting builder (zero API cost)
# ---------------------------------------------------------------------------


def _build_greeting() -> dict:
    """Build coaching-style greeting from local data — no Claude API call.

    Leads with insight, not data dump. The dashboard already shows numbers.
    """
    today = now_local().strftime("%Y-%m-%d")

    # Check if matches settled today
    history = get_history_view()
    settled_bets = (
        history.get("settled_bets", []) if isinstance(history, dict) else history if isinstance(history, list) else []
    )
    today_settled = [b for b in settled_bets if today in (b.get("settled_at", "") or b.get("date", ""))]

    # Check today's results
    results_data = load_json_safe(UPCOMING_DIR / "results.json")
    results_all = results_data.get("results", {})
    today_results = []
    if isinstance(results_all, dict):
        for key, r in results_all.items():
            if today in (r.get("commence_time", "") or ""):
                today_results.append(r)
    elif isinstance(results_all, list):
        today_results = [r for r in results_all if today in (r.get("commence_time", "") or r.get("date", ""))]

    # The engine's slip: what it selected for real money, and what it kept on paper
    slip = load_json_safe(UPCOMING_DIR / "unified_bet_slip.json")
    completed_matches = {r.get("match", "") for r in today_results}
    future_bets = [b for b in slip.get("selected_bets") or [] if b.get("match", "") not in completed_matches]
    paper_bets = [b for b in slip.get("paper_bets") or [] if b.get("match", "") not in completed_matches]

    # Build coaching-style greeting — lead with insight, not data dump
    greeting_parts = []

    # If matches settled today, lead with the result story
    if today_results and today_settled:
        wins = sum(1 for b in today_settled if b.get("status", "").lower() in ("won", "win"))
        losses = sum(1 for b in today_settled if b.get("status", "").lower() in ("lost", "loss"))
        profit = sum(b.get("profit", b.get("profit_loss", 0)) for b in today_settled)
        if profit > 0:
            greeting_parts.append(f"Good day today — **{wins}W-{losses}L, +€{profit:.2f}**. ")
        elif profit < 0:
            greeting_parts.append(
                f"Tough one today — **{wins}W-{losses}L, -€{abs(profit):.2f}**. Don't chase it. Let's look at what's next."
            )
        else:
            greeting_parts.append(f"Break-even today — **{wins}W-{losses}L**. ")

        # Show results briefly
        result_lines = []
        for r in today_results[:4]:
            result_lines.append(
                f"{r.get('home_team', '?')} {r.get('home_score', '?')}-{r.get('away_score', '?')} {r.get('away_team', '?')}"
            )
        greeting_parts.append(" | ".join(result_lines) + "\n")

    # One line on the slip, in the engine's own terms (a paper selection is
    # not called a value play: it stakes nothing, and the slip says why)
    if future_bets:
        best = max(future_bets, key=lambda b: b.get("edge_pct", 0))
        more = f" ({len(future_bets)} on the slip.)" if len(future_bets) > 1 else ""
        greeting_parts.append(
            f"The engine's slip has **{best.get('match', '?')}** — "
            f"{best.get('selection', '?')} at {best.get('best_odds', '?')}, "
            f"edge **{best.get('edge_pct', 0)}%** against the sharp price.{more}"
        )
    elif paper_bets:
        why = paper_bets[0].get("paper_reason") or "its market has not earned real stakes"
        greeting_parts.append(
            f"Nothing stakes real money right now. {len(paper_bets)} selection"
            f"{'s are' if len(paper_bets) != 1 else ' is'} on paper ({why})."
        )
    elif not greeting_parts:
        greeting_parts.append("Nothing clears the engine's bar right now. Sometimes the best move is no move.")

    # Bankroll — one line, coaching tone (payload numbers, honest labels)
    bank = _get_bankroll()
    if bank.get("current_bankroll"):
        current = bank["current_bankroll"]
        peak = bank.get("peak_bankroll", current)
        roi = bank.get("bankroll_growth_pct", 0)
        drawdown = bank.get("drawdown_pct", 0)
        if drawdown > 15:
            greeting_parts.append(
                f"\n\nBankroll: **€{current:,.2f}** (growth: {roi:+.1f}%). "
                f"You're {drawdown:.0f}% off your peak of €{peak:,.2f}."
            )
        elif roi > 5:
            greeting_parts.append(f"\n\nBankroll: **€{current:,.2f}** (growth: {roi:+.1f}%). You're in good shape.")
        else:
            greeting_parts.append(f"\n\nBankroll: **€{current:,.2f}** (growth: {roi:+.1f}%).")

    # Open bets, from the journal. It read `pending_bets.json`, a file nothing
    # has written for months: the reminder never showed.
    try:
        from scripts.betting.bet_journal import get_pending_bets

        pending_list = get_pending_bets(include_superseded=False)
    except (OSError, ValueError) as e:
        log.warning("greeting: the journal's open bets could not be read (%s)", e)
        pending_list = []
    if pending_list:
        greeting_parts.append(
            f"\n\nYou have **{len(pending_list)} pending bet{'s' if len(pending_list) != 1 else ''}** waiting on results."
        )

    greeting_parts.append("\n\nWhat do you want to look at?")

    return {"role": "assistant", "content": "".join(greeting_parts)}


# ---------------------------------------------------------------------------
# Conversation store (in-memory, per-session)
# ---------------------------------------------------------------------------
_MODEL_SONNET = "claude-sonnet-4-6"
_MODEL_HAIKU = "claude-haiku-4-5-20251001"

# The post-answer spin critic (_verify_answer_critic). Spin-vs-honest-bearish is a
# fine-judgment call — Haiku's weakest lane — so the critic runs on Sonnet. It fires
# once per grounded answer, AFTER streaming completes (off the latency critical path),
# so the extra cost is negligible and reliability matters more than speed here.
_CRITIC_MODEL = _MODEL_SONNET

# Keywords/patterns that need Sonnet's deeper reasoning
_SONNET_PATTERNS = {
    # Match analysis requiring multi-tool reasoning
    "analyz",
    "breakdown",
    "break down",
    "deep dive",
    "full analysis",
    # Betting strategy requiring judgment
    "should i bet",
    "worth betting",
    "place all",
    "parlay",
    "accumulator",
    "strategy",
    "allocat",
    "bankroll review",
    # Comparative / predictive reasoning
    "compare",
    "who will win",
    "who is better",
    "best player",
    "end of season",
    "who finishes",
    "predict the",
    "projection",
    # Complex player analysis
    "injury impact",
    "form analysis",
    "why is",
    # Multi-match reasoning
    "all matches",
    "this weekend",
    "best bets today",
}

# Simple queries Haiku handles fine
_HAIKU_PATTERNS = {
    "who plays",
    "today's match",
    "what time",
    "kickoff",
    "score",
    "result",
    "standings",
    "table",
    "bankroll",
    "balance",
    "roi",
    "odds",
    "what are the odds",
    "place it",
    "place the bet",
    "yes",
    "no",
    "settle",
    "pending bets",
    "my bets",
    "live",
    "cancel",
    "hello",
    "hi",
    "hey",
    "thanks",
    "thank you",
}


def _select_model(message: str, history: list) -> str:
    """Route to Haiku for simple queries, Sonnet for complex reasoning."""
    msg_lower = message.lower().strip()

    # Very short messages (confirmations, yes/no) → Haiku
    if len(msg_lower) < 15:
        return _MODEL_HAIKU

    # Check for Sonnet patterns first (takes priority)
    for pattern in _SONNET_PATTERNS:
        if pattern in msg_lower:
            return _MODEL_SONNET

    # Check for Haiku patterns
    for pattern in _HAIKU_PATTERNS:
        if pattern in msg_lower:
            return _MODEL_HAIKU

    # Long or complex questions → Sonnet
    if len(msg_lower) > 80 or "?" in msg_lower and len(msg_lower) > 40:
        return _MODEL_SONNET

    # Default to Haiku for everything else
    return _MODEL_HAIKU


def _verify_answer_deterministic(answer: str) -> list[str]:
    """DETERMINISTIC post-generation checks — the only true-gate-strength part.

    Catches a goal total stated as two different values in one answer (first
    seen on a real specimen: 16 in one sentence, 17 in the next). Returns a list
    of note strings (empty = clean). NOT semantic: it reads the text alone, so
    two players or two seasons one or two goals apart trip it too, and the note
    says only what was seen. Every total has had one source since 2026-12 (the
    match record); the note used to blame two feeds that no longer exist.
    """
    import re

    notes: list[str] = []
    # Same-season goal count stated as two different integers → contradiction.
    # Match "N goal"/"N goals" but NOT "N+ goal" (a target like "20+ goal campaign").
    goal_nums = {int(n) for n, plus in re.findall(r"\b(\d{1,2})(\+?)\s+goals?\b", answer) if not plus and int(n) < 60}
    if len(goal_nums) > 1:
        lo, hi = min(goal_nums), max(goal_nums)
        # only flag a NARROW spread (1-2): a wide one is likely two different
        # players or seasons legitimately cited.
        if hi - lo <= 2:
            notes.append(
                f"This answer gives two goal totals one or two apart ({lo} and {hi}). "
                f"The match record holds one total per player and season: if both are "
                f"meant as the same total, only one of them is the record's."
            )
    return notes


def _verify_answer_critic(answer: str, tool_data: str, api_key: str) -> list[str]:
    """PROBABILISTIC post-generation critic — a FLAG, not a hard gate.

    A separate Sonnet call re-reads the streamed answer against the raw
    tool data with a REFUTE framing, looking for narrative-spin the prompt rules can't
    deterministically prevent: a real number inflated into a story ("best of his
    career"), an invented reassurance ("that tracks with his shot volume"), a
    forecast from a few points ("classic bounce-back"). Returns short note strings.

    Honest labelling: this is a second opinion, not a guarantee. It has false
    positives and negatives. It NEVER blocks — the answer already streamed.

    The call sets no sampling parameter: the API version the SDK speaks since 2.0
    (2026-10-21) refuses `temperature` on every model, and the SDK's `create` no
    longer takes it. Until 2026-12-07 this passed `temperature=0`; the TypeError was
    caught below as "critic failed" at WARNING and the check never ran.

    Two ways to come back with nothing, logged apart: the API did not answer (a
    WARNING: network, rate limit, overload) and a bug in this function (an ERROR
    with its traceback). Neither breaks the answer.
    """
    if not answer or len(answer) < 200:
        return []  # too short to contain a developed narrative
    import anthropic  # the caller streamed the answer through it

    try:
        client = anthropic.Anthropic(api_key=api_key)
        critic_prompt = (
            "You are checking a betting analyst's answer for NARRATIVE SPIN — real "
            "numbers editorialised into a more confident/bullish story than the data "
            "supports. Below is the ANALYST ANSWER and the full RAW DATA it drew from.\n\n"
            "Flag ONLY these (spin, not gaps):\n"
            "1. A neutral or bad signal spun positive with a REASON not in the data — "
            "e.g. 'three goals from 6.5 xG sounds alarming but tracks with his shot volume' "
            "(no such ratio is given); a neutral xG delta called 'the best calibration "
            "of his career' when the season rows don't show this year has the smallest "
            "gap between goals and xG.\n"
            "2. A predictive story from a few points — 'bounce-back pattern', 'due for a "
            "big season', 'classic regression-to-form'. Description is fine; forecasting is not.\n"
            "3. A superlative ('best', 'career-high', 'elite') asserted without a data "
            "row that ranks it as such.\n\n"
            "DO NOT flag:\n"
            "- A number that simply isn't in this data dump (it may be in a block not shown, "
            "or legitimately derived like goals minus xG or 'roughly 16-17'). You are NOT "
            "checking numeric provenance — only spin. If your only objection is 'that number "
            "isn't here', say CLEAN.\n"
            "- Honest bearish statements (calling a number a risk/waste/step-down is GOOD).\n"
            "- Two slightly different counts of the same stat (a separate check handles that).\n\n"
            "If the answer reports the data straight (even bluntly), return exactly 'CLEAN'. "
            "Otherwise return 1-3 terse bullets, each quoting the exact spun phrase and why "
            "it's unsupported. No preamble.\n\n"
            f"=== RAW DATA ===\n{tool_data[:16000]}\n\n"
            f"=== ANALYST ANSWER ===\n{answer[:4000]}"
        )
        resp = client.messages.create(
            model=_CRITIC_MODEL,
            max_tokens=400,
            messages=[{"role": "user", "content": critic_prompt}],
        )
        # The critic is a real billed call — track it (was invisible in the usage file,
        # which understated spend on every long answer that triggered a spin check).
        if hasattr(resp, "usage"):
            _track_usage(
                resp.usage.__dict__ if hasattr(resp.usage, "__dict__") else {},
                model=_CRITIC_MODEL,
            )
        out = "".join(b.text for b in resp.content if hasattr(b, "text")).strip()
        if not out or out.upper().startswith("CLEAN") or "CLEAN" == out.upper():
            return []
        # split into bullet lines, strip markers
        lines = [ln.lstrip("-•* ").strip() for ln in out.splitlines() if ln.strip() and "CLEAN" not in ln.upper()]
        return [ln for ln in lines if len(ln) > 10][:3]
    except anthropic.APIError as e:
        log.warning("Answer critic: the API did not answer (%s); the answer goes out unchecked", e)
        return []
    except Exception:  # noqa: BLE001 — never breaks the answer, and never quietly
        log.exception("Answer critic: a bug in the check itself; the answer goes out unchecked")
        return []


_conversations: dict[str, list] = {}
MAX_HISTORY = 40  # max messages (includes tool call/result pairs)
MAX_TOOL_RESULT_CHARS = 16000  # truncate large tool results to save tokens.
# Truncation cuts from the END, so a tool puts what the model must not lose
# (`record`, `_note`) FIRST. Telegram cuts at 6000 (telegram_bot): get_player_stats
# for a nine-season career is about that long (46 of this season's 512 players are
# over), and its last block is `clubs`, newest season first.
MAX_HISTORY_TOOL_RESULT_CHARS = 1500  # aggressively compress old tool results in history


def _truncate_tool_result(result_str: str, max_chars: int = MAX_TOOL_RESULT_CHARS) -> str:
    """Truncate oversized tool results to stay within token budget."""
    if len(result_str) <= max_chars:
        return result_str
    # Keep the first portion + a truncation note
    return result_str[:max_chars] + "\n... [truncated — data too large, key info above]"


def _compress_history(history: list) -> list:
    """Compress old tool results in conversation history to reduce token usage.

    Keeps the last 2 tool-result messages full, compresses older ones to save tokens.
    Text messages from user/assistant are kept intact.
    """
    if len(history) <= 10:
        return history

    # Find tool-result messages (role=user with content list containing tool_result)
    tool_result_indices = []
    for i, msg in enumerate(history):
        if isinstance(msg.get("content"), list):
            if any(isinstance(c, dict) and c.get("type") == "tool_result" for c in msg["content"]):
                tool_result_indices.append(i)

    # Keep last 2 tool-result messages full, compress older ones
    compress_indices = tool_result_indices[:-2] if len(tool_result_indices) > 2 else []

    for i in compress_indices:
        msg = history[i]
        compressed_content = []
        for block in msg["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                content = block.get("content", "")
                if len(content) > MAX_HISTORY_TOOL_RESULT_CHARS:
                    block = {**block, "content": content[:MAX_HISTORY_TOOL_RESULT_CHARS] + "\n[compressed]"}
            compressed_content.append(block)
        history[i] = {**msg, "content": compressed_content}

    return history


# ---------------------------------------------------------------------------
# Cost tracking
# ---------------------------------------------------------------------------

# Per-model pricing, USD per 1M tokens: (input, output, cache_read, cache_write).
# A request billed as the wrong tier is why the old Sonnet-only math over-charged
# every Haiku request ~3-5x. Keyed by the exact model IDs above.
_PRICING = {
    _MODEL_SONNET: (3.0, 15.0, 0.30, 3.75),  # Sonnet 4.6
    _MODEL_HAIKU: (1.0, 5.0, 0.10, 1.25),  # Haiku 4.5
    # The Telegram bot's Sonnet (it prices its calls with `model_call_cost`): $2 / $10
    # per MTok, cache reads 0.1x input, 5-minute cache writes 1.25x (the API reference
    # as it stood on 2026-11-03).
    "claude-sonnet-5": (2.0, 10.0, 0.20, 2.50),
}
# Unknown model → assume the more expensive tier so cost is never silently understated.
_PRICING_DEFAULT = _PRICING[_MODEL_SONNET]


def _tokens(usage: dict, key: str) -> int:
    """A token count from the SDK's usage. A count the response leaves out is None there
    (`Usage.cache_read_input_tokens: Optional[int] = None`), and None is no tokens."""
    return int(usage.get(key) or 0)


def _number(value: object) -> float:
    """A count read back from the usage file; anything that is not one (a hand edit) is 0."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _usage_counts(usage: dict) -> dict[str, int]:
    """The four token counts a call is priced on, under the usage file's names."""
    return {
        "input_tokens": _tokens(usage, "input_tokens"),
        "output_tokens": _tokens(usage, "output_tokens"),
        "cache_read_tokens": _tokens(usage, "cache_read_input_tokens"),
        "cache_creation_tokens": _tokens(usage, "cache_creation_input_tokens"),
    }


def model_call_cost(usage: dict, model: str) -> float:
    """USD of one model call from the SDK's usage counts, priced by the model that ran.

    The one price list of both chats (the web chat's tracker below, the Telegram bot's
    daily budget). A model with no line is priced as the dearer tier, never as free.
    """
    counts = _usage_counts(usage)
    in_p, out_p, cr_p, cw_p = _PRICING.get(model, _PRICING_DEFAULT)
    return (
        counts["input_tokens"] * in_p
        + counts["output_tokens"] * out_p
        + counts["cache_read_tokens"] * cr_p
        + counts["cache_creation_tokens"] * cw_p
    ) / 1_000_000


def _usage_on_file() -> dict:
    """The usage file as the tracker writes it; {"daily": {}} when there is none yet.

    A file that is there and cannot be OPENED raises OSError and is left as it is (the
    caller then counts in the process only). Read as "another shape" it was started
    again: one call written over every earlier row, and the day's budget reopened by
    whatever was spent before this process started. A file that opens and holds
    something else (not JSON, bytes that are not text, another shape) is started again:
    left as it was, every later call failed on it and the day read as nothing spent.
    """
    try:
        data = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"daily": {}}
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("daily"), dict):
        return data
    log.warning("%s is not the usage tracker's file (not JSON, or another shape): started again", USAGE_FILE.name)
    return {"daily": {}}


def _track_usage(usage: dict, model: str = _MODEL_SONNET) -> None:
    """Add a call to today's spend, priced by the model that ran, and never raise.

    `model` MUST be the model ID that produced `usage` — the streaming answer loop
    and the spin-critic run on different tiers, so passing the wrong one mis-prices
    the request. Unknown model IDs fall back to Sonnet pricing (never understate).

    The spend is counted in the process first and on the file second: `chat_budget`
    reads the larger, so a file that cannot be written does not open the budget.
    Until 2026-12-07 a count the response left out (None in the SDK's `Usage`) raised
    inside a broad `except`, nothing was written, and the budget read 0.00 for good.
    """
    try:
        counts = _usage_counts(usage)
        cost = model_call_cost(usage, model)
        today = now_local().strftime("%Y-%m-%d")

        with _USAGE_LOCK:
            spent_here = _SPENT_HERE.get(today, 0.0) + cost
            _SPENT_HERE.clear()
            _SPENT_HERE[today] = spent_here
            try:
                data = _usage_on_file()
                day = data["daily"].get(today)
                if not isinstance(day, dict):
                    day = data["daily"][today] = {}
                day["requests"] = int(_number(day.get("requests"))) + 1
                for key, tokens in counts.items():
                    day[key] = int(_number(day.get(key))) + tokens
                day["estimated_cost"] = round(_number(day.get("estimated_cost")) + cost, 6)
                USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(USAGE_FILE, data, indent=2)
            except OSError as e:
                log.warning(
                    "The chat's usage file could not be read or written (%s): "
                    "today's spend is counted in this process only",
                    e,
                )
    except Exception:
        # our own bug, not the disk: an answer is not lost to it, and it is not a warning
        log.exception("The chat's spend was not counted (a bug in the tracker)")


def chat_budget() -> dict[str, float]:
    """Today's chat spend against the day's budget: {"spent": ..., "limit": ...} in USD.

    The usage file's one reader. The limit is CHAT_DAILY_USD (a number of dollars;
    anything else, "nan" and "inf" included, is the default, said in the log). The
    spend is the larger of the file's row for today and what this process counted:
    a file that cannot be read is nothing spent ON FILE, never nothing spent.
    """
    raw = (os.environ.get("CHAT_DAILY_USD") or "").strip()
    limit = CHAT_DAILY_USD_DEFAULT
    if raw:
        try:
            typed = float(raw)
        except ValueError:
            typed = math.nan
        if math.isfinite(typed):
            limit = typed
        else:
            log.warning("CHAT_DAILY_USD is not a number of dollars (%r): the default, %.2f, applies", raw, limit)
    today = now_local().strftime("%Y-%m-%d")
    data = load_json_safe(USAGE_FILE, default={})
    daily = data.get("daily") if isinstance(data, dict) else None
    day = daily.get(today) if isinstance(daily, dict) else None
    on_file = _number(day.get("estimated_cost")) if isinstance(day, dict) else 0.0
    return {"spent": max(on_file, _SPENT_HERE.get(today, 0.0)), "limit": limit}


# ---------------------------------------------------------------------------
# SSE Chat endpoint
# ---------------------------------------------------------------------------


@advisor_bp.route("/api/chat", methods=["POST"])
def chat():
    """SSE streaming chat with Claude + tool use loop."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not configured"}), 500

    budget = chat_budget()
    if budget["spent"] >= budget["limit"]:
        return (
            jsonify(
                {
                    "error": (
                        f"Today's chat budget is used up (${budget['spent']:.2f} of "
                        f"${budget['limit']:.2f}). It starts again tomorrow; "
                        "CHAT_DAILY_USD in .env sets the limit."
                    )
                }
            ),
            429,
        )

    body = request.get_json(silent=True) or {}
    user_message = body.get("message", "").strip()
    session_id = body.get("session_id", "default")

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Get or create conversation
    history = _conversations.setdefault(session_id, [])
    history.append({"role": "user", "content": user_message})

    # Trim to max history and compress old tool results
    if len(history) > MAX_HISTORY:
        history[:] = history[-MAX_HISTORY:]
    _compress_history(history)

    def generate():
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)

            system_prompt = _build_system_prompt()
            messages = list(history)
            max_rounds = 5

            # Route simple queries to Haiku, complex ones to Sonnet
            model = _select_model(user_message, history)
            max_out = 4096 if model == _MODEL_SONNET else 2048

            # Accumulate raw tool data across rounds so the post-generation critic
            # can compare the final answer against everything the tools returned.
            all_tool_data: list[str] = []

            for round_num in range(max_rounds):
                # Stream response with prompt caching
                with client.messages.stream(
                    model=model,
                    max_tokens=max_out,
                    system=[
                        {
                            "type": "text",
                            "text": system_prompt,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                    tools=TOOL_DEFINITIONS,
                    messages=messages,
                ) as stream:
                    full_text = ""
                    tool_uses = []
                    current_tool_use = None

                    for event in stream:
                        if event.type == "content_block_start":
                            if event.content_block.type == "text":
                                pass  # text block starting
                            elif event.content_block.type == "tool_use":
                                current_tool_use = {
                                    "id": event.content_block.id,
                                    "name": event.content_block.name,
                                    "input_json": "",
                                }

                        elif event.type == "content_block_delta":
                            if hasattr(event.delta, "text"):
                                full_text += event.delta.text
                                yield f"data: {json.dumps({'type': 'text', 'content': event.delta.text})}\n\n"
                            elif hasattr(event.delta, "partial_json"):
                                if current_tool_use is not None:
                                    current_tool_use["input_json"] += event.delta.partial_json

                        elif event.type == "content_block_stop":
                            if current_tool_use is not None:
                                try:
                                    current_tool_use["input"] = json.loads(current_tool_use["input_json"])
                                except json.JSONDecodeError:
                                    current_tool_use["input"] = {}
                                tool_uses.append(current_tool_use)
                                current_tool_use = None

                    # Get final message for usage tracking
                    final_message = stream.get_final_message()
                    if final_message and hasattr(final_message, "usage"):
                        _track_usage(
                            final_message.usage.__dict__ if hasattr(final_message.usage, "__dict__") else {},
                            model=model,
                        )

                    stop_reason = final_message.stop_reason if final_message else "end_turn"

                # If no tool use, we're done
                if stop_reason != "tool_use" or not tool_uses:
                    if full_text:
                        history.append({"role": "assistant", "content": full_text})
                    # ── Post-generation verification (flag, NOT a gate) ──────────────
                    # The answer has already streamed to the user; we cannot retract it.
                    # We run two checks and, if either fires, append a correction note
                    # the frontend renders below the answer:
                    #   • deterministic: hard numeric self-contradictions (always run)
                    #   • critic (Sonnet): narrative-spin vs the tool data
                    #     (only when the answer was grounded on tool calls — skip chit-chat)
                    try:
                        notes = _verify_answer_deterministic(full_text)
                        if all_tool_data and len(full_text) >= 200:
                            notes += _verify_answer_critic(full_text, "\n\n".join(all_tool_data), api_key)
                        # de-dup while preserving order
                        seen: set[str] = set()
                        notes = [n for n in notes if not (n in seen or seen.add(n))]
                        if notes:
                            yield f"data: {json.dumps({'type': 'data_note', 'notes': notes})}\n\n"
                    except Exception:  # noqa: BLE001 — verification never breaks the answer
                        log.exception("Answer verification raised: a bug in the checks, the answer went out unchecked")
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    return

                # Execute tools and continue
                # Build the assistant message with all content blocks
                assistant_content = []
                if full_text:
                    assistant_content.append({"type": "text", "text": full_text})
                for tu in tool_uses:
                    assistant_content.append(
                        {
                            "type": "tool_use",
                            "id": tu["id"],
                            "name": tu["name"],
                            "input": tu["input"],
                        }
                    )
                messages.append({"role": "assistant", "content": assistant_content})
                # Persist tool call to history so follow-up messages have context
                history.append({"role": "assistant", "content": assistant_content})

                # Execute each tool (truncate oversized results)
                tool_results = []
                for tu in tool_uses:
                    handler = TOOL_HANDLERS.get(tu["name"])
                    if handler:
                        try:
                            result_str = handler(tu["input"])
                            result_str = _truncate_tool_result(result_str)
                        except Exception as e:
                            result_str = json.dumps({"error": str(e)})
                    else:
                        result_str = json.dumps({"error": f"Unknown tool: {tu['name']}"})

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tu["id"],
                            "content": result_str,
                        }
                    )
                    all_tool_data.append(result_str)

                    # Signal tool use to frontend
                    yield f"data: {json.dumps({'type': 'tool_use', 'tool': tu['name']})}\n\n"

                messages.append({"role": "user", "content": tool_results})
                # Persist tool results to history for conversation continuity
                history.append({"role": "user", "content": tool_results})
                tool_uses = []
                full_text = ""

            # Max rounds exceeded
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            log.exception("Chat error: %s", e)
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return Response(
        service_code.holding(generate()),  # in hand until the answer is sent: the dashboard does not restart under it
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Greeting endpoint (zero API cost)
# ---------------------------------------------------------------------------


@advisor_bp.route("/api/chat/greeting")
def greeting():
    return jsonify(_build_greeting())


# ---------------------------------------------------------------------------
# History endpoint
# ---------------------------------------------------------------------------


@advisor_bp.route("/api/chat/history")
def chat_history():
    session_id = request.args.get("session_id", "default")
    return jsonify({"messages": _conversations.get(session_id, [])})


# ---------------------------------------------------------------------------
# Clear conversation
# ---------------------------------------------------------------------------


@advisor_bp.route("/api/chat/clear", methods=["POST"])
def clear_chat():
    body = request.get_json(silent=True) or {}
    session_id = body.get("session_id", "default")
    _conversations.pop(session_id, None)
    return jsonify({"status": "cleared"})


# ---------------------------------------------------------------------------
# Page route
# ---------------------------------------------------------------------------


@advisor_bp.route("/advisor")
def advisor_page():
    return render_template("advisor.html", active_page="advisor")
