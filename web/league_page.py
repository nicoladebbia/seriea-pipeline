"""League: the table, the results, the transfer window, a club and a player.

The redesign's League section (docs/redesign/architecture.md, "League"). It
replaces /standings, /teams, /team/<name>, /matches, /players, /player/...,
/rosters and /transfers with three pages:

- ``/league`` (``/league/results``, ``/league/window``): Table, Results, Window.
- ``/league/<club>``: the club.
- ``/league/<club>/<player>``: the player.

Nothing here reads a data file of its own or decides a number. Each payload is
composed from the dashboard's existing readers, asked through their own view
functions (``/api/teams/overview``, ``/api/team/<name>``, ``/api/players``,
``/api/rosters``, ``/api/transfers``, ``/api/matches``, ``/api/player/...``),
plus the season's calendar (the fixture file ``match_timing`` names) and the
crests of ``web.crests``. The composition is a set of pure functions over those
payloads, so the rules the pages keep are tested on plain dicts:

- a count the record does not hold stays None (an empty cell), never 0;
- the 1X2 never reaches a League page: no predicted outcome, no probability;
- a club's next match is the O/U model's probability, absent with no model;
- a start % is shown only while the line-up predictor's gate has passed;
- a Transfermarkt value is the one ``/api/players`` joined to the man, or none.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import UTC, datetime
from typing import Any

from flask import Blueprint, abort, current_app, jsonify, render_template, request

from config.team_names import normalize_team
from web import crests

bp = Blueprint("league", __name__)

# The rulebook's places, for the bands on the table (Serie A: four Champions
# League places, three clubs relegated). A band names a place, never a number.
ZONES = (
    {"from": 1, "to": 4, "key": "ucl", "label": "Champions League places"},
    {"from": 18, "to": 20, "key": "rel", "label": "Relegation"},
)
TOP_MOVES = 15


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _num(x: Any) -> float | None:
    """A number or None: NaN, "", None and text are no value (never 0)."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def _int(x: Any) -> int | None:
    v = _num(x)
    return None if v is None else int(round(v))


def fold(s: str) -> str:
    """A name for matching: accents off, lower case, single spaces."""
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().lower()


def _art(club: str, art: dict) -> dict:
    row = art.get(normalize_team(club)) or {}
    return {"crest": row.get("crest"), "color": row.get("color")}


def slug(match: str) -> str:
    """The match slug the match page is keyed on (``web.app._match_slug``'s rule)."""
    return re.sub(r"[^a-z0-9]+", "-", (match or "").lower()).strip("-")


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


def table_rows(overview: dict, art: dict) -> list[dict]:
    """The table, one row per club, from ``/api/teams/overview``.

    The overview's next fixture carries a 1X2 ``predicted_outcome``: it is left
    out. A value the overview does not carry is None."""
    rows = []
    for t in overview.get("teams") or []:
        s = t.get("standing") or {}
        st = t.get("stats") or {}
        up = t.get("upcoming") or {}
        team = t.get("team") or ""
        nxt = None
        if up.get("opponent"):
            opp = normalize_team(str(up["opponent"]))
            nxt = {
                "opponent": opp,
                "opponent_crest": _art(opp, art)["crest"],
                "is_home": bool(up.get("is_home")),
                "kickoff_utc": up.get("commence_time") or None,
                "date": up.get("date") or None,
                "slug": slug(up.get("match") or ""),
            }

        def split(side: dict) -> dict | None:
            if not side:
                return None
            return {
                "played": _int(side.get("played")),
                "w": _int(side.get("wins")),
                "d": _int(side.get("draws")),
                "l": _int(side.get("losses")),
                "gf": _int(side.get("gf")),
                "ga": _int(side.get("ga")),
                "ppg": _num(side.get("ppg")),
            }

        rows.append(
            {
                "position": _int(s.get("position")),
                "team": team,
                "crest": t.get("crest") or _art(team, art)["crest"],
                "color": t.get("color") or _art(team, art)["color"],
                "played": _int(s.get("played")),
                "won": _int(s.get("won")),
                "drawn": _int(s.get("drawn")),
                "lost": _int(s.get("lost")),
                "gf": _int(s.get("gf")),
                "ga": _int(s.get("ga")),
                "gd": _int(s.get("gd")),
                "points": _int(s.get("points")),
                "form": str(s.get("form_last5") or "") or None,
                "home": split(s.get("home") or {}),
                "away": split(s.get("away") or {}),
                "xpts": _num(st.get("xpts")),
                "pts_diff": _num(t.get("pts_diff")),
                "xg": _num(st.get("avg_xg")),
                "xga": _num(st.get("avg_xga")),
                "xg_diff": _num(st.get("xg_diff")),
                "elo": _num(st.get("elo")),
                "next": nxt,
            }
        )
    rows.sort(key=lambda r: (r["position"] is None, r["position"] or 0))
    return rows


# ---------------------------------------------------------------------------
# Results: the season's 38 rounds from the calendar, the record's detail joined
# ---------------------------------------------------------------------------


def _detail_key(home: str, away: str) -> tuple[str, str]:
    # a club meets another at home once a season: the pair is the key inside a season
    return (normalize_team(home), normalize_team(away))


def results_rounds(calendar: list[dict], played: dict, art: dict, now: datetime | None = None) -> dict:
    """Every round of the season, its matches in kickoff order.

    ``calendar``: the season's fixture list (``roundInfo.round``, the status,
    the score). ``played``: ``/api/matches`` (the match record's played rows,
    with xG and scorers). A played match takes its score from the record; one
    the calendar calls finished and the record does not hold yet keeps the
    calendar's score, and says so (``score_source``)."""
    now = now or datetime.now(UTC)
    detail: dict[tuple[str, str], dict] = {}
    for mw in played.get("matchweeks") or []:
        for m in mw.get("matches") or []:
            detail[_detail_key(m.get("home_team", ""), m.get("away_team", ""))] = m

    rounds: dict[int, list[dict]] = {}
    for e in calendar:
        rnd = _int((e.get("roundInfo") or {}).get("round"))
        if rnd is None:
            continue
        home = normalize_team(str((e.get("homeTeam") or {}).get("name") or ""))
        away = normalize_team(str((e.get("awayTeam") or {}).get("name") or ""))
        ts = _num(e.get("startTimestamp"))
        kickoff = datetime.fromtimestamp(ts, UTC).isoformat().replace("+00:00", "Z") if ts else None
        status = str((e.get("status") or {}).get("type") or "")
        d = detail.get(_detail_key(home, away))
        hs = _int((e.get("homeScore") or {}).get("current"))
        as_ = _int((e.get("awayScore") or {}).get("current"))
        if d is not None:
            status, score, source = "finished", [_int(d.get("home_score")), _int(d.get("away_score"))], "record"
        elif status == "finished" and hs is not None and as_ is not None:
            score, source = [hs, as_], "calendar"
        else:
            score, source = None, None
        if status not in ("finished", "postponed", "canceled") and ts and ts < now.timestamp():
            status = "awaiting"  # kicked off, no result on file yet
        scorers = []
        if d is not None:
            for s in d.get("scorers") or []:
                scorers.append(
                    {
                        "name": s.get("name"),
                        "side": "home" if normalize_team(str(s.get("team") or "")) == home else "away",
                        "goals": _int(s.get("goals")),
                        "minute": _int(s.get("minute")),
                    }
                )
        rounds.setdefault(rnd, []).append(
            {
                "match": f"{home} vs {away}",
                "slug": slug(f"{home} vs {away}"),
                "home": home,
                "away": away,
                "kickoff_utc": kickoff,
                "status": status or "notstarted",
                "score": score,
                "score_source": source,
                "xg": [_num(d.get("home_xg")), _num(d.get("away_xg"))] if d is not None else None,
                "scorers": scorers,
            }
        )

    out = []
    for rnd in sorted(rounds):
        ms = sorted(rounds[rnd], key=lambda m: (m["kickoff_utc"] or "", m["match"]))
        kicks = [m["kickoff_utc"] for m in ms if m["kickoff_utc"]]
        out.append(
            {
                "round": rnd,
                "first": min(kicks) if kicks else None,
                "last": max(kicks) if kicks else None,
                "played": sum(1 for m in ms if m["score"] is not None),
                "count": len(ms),
                "matches": ms,
            }
        )
    with_result = [r["round"] for r in out if r["played"]]
    current = max(with_result) if with_result else (out[0]["round"] if out else None)
    clubs = {m[side] for r in out for m in r["matches"] for side in ("home", "away")}
    return {"rounds": out, "current": current, "art": {c: _art(c, art) for c in sorted(clubs)}}


# ---------------------------------------------------------------------------
# Window: every move once, the biggest first
# ---------------------------------------------------------------------------


def move_kind(row: dict) -> str:
    """transfer / loan / loan_end / free / unknown, from Transfermarkt's own fee text."""
    text = str(row.get("fee_text") or "").strip().lower()
    if text.startswith("end of loan"):
        return "loan_end"
    if row.get("is_loan") or text.startswith("loan"):
        return "loan"
    if "free" in text:
        return "free"
    if _num(row.get("fee_eur")) is not None and text.startswith("€"):
        return "transfer"
    return "unknown"


def window_moves(transfers: dict, art: dict) -> dict:
    """``/api/transfers`` flattened to one row per move.

    A move between two Serie A clubs is listed under both (one club's "out",
    the other's "in"); it is kept once, keyed on the player, the two clubs and
    the fee. ``fee`` is the fee of a paid transfer or of a loan; a loan's end,
    a free move and a fee the source does not state have none."""
    seen: dict[tuple, dict] = {}
    for club, block in (transfers.get("clubs") or {}).items():
        club_n = normalize_team(club)
        for direction in ("in", "out"):
            for r in block.get(direction) or []:
                frm = normalize_team(str(r.get("from_club") or ""))
                to = normalize_team(str(r.get("to_club") or ""))
                kind = move_kind(r)
                fee = _num(r.get("fee_eur")) if kind in ("transfer", "loan") else None
                key = (fold(r.get("player") or ""), frm, to, fee, kind)
                if key in seen:
                    continue
                seen[key] = {
                    "player": r.get("player"),
                    "position": r.get("position") or None,
                    "age": _int(r.get("age")),
                    "from": frm or None,
                    "to": to or None,
                    "kind": kind,
                    "fee": fee,
                    "value": _num(r.get("market_value_eur")),
                    "club": club_n,  # the Serie A club whose list it came from
                    "direction": direction,
                }
    moves = list(seen.values())
    paid = sorted((m for m in moves if m["kind"] == "transfer" and m["fee"]), key=lambda m: -(m["fee"] or 0))
    named = {c for m in moves for c in (m["from"], m["to"]) if c}
    season_clubs = {normalize_team(c) for c in (transfers.get("clubs") or {})}
    return {
        # a club page exists only for this season's clubs: "league" says which to link
        "art": {c: {**_art(c, art), "league": c in season_clubs} for c in sorted(named) if c in art},
        "season": transfers.get("season"),
        "count": len(moves),
        "top": paid[:TOP_MOVES],
        "moves": sorted(moves, key=lambda m: (-(m["fee"] or 0), fold(m["player"] or ""))),
        "clubs": sorted({normalize_team(c) for c in (transfers.get("clubs") or {})}),
    }


# ---------------------------------------------------------------------------
# Club
# ---------------------------------------------------------------------------


def _xi_player(p: dict, gate_passed: bool) -> dict:
    return {
        "name": p.get("name"),
        "number": _int(p.get("shirt_number")),
        "position": p.get("position") or None,
        "label": p.get("position_label") or None,
        # a start % the backtest has not scored is never written (CLAUDE.md, line-up predictor)
        "start_pct": _num(p.get("start_pct")) if gate_passed else None,
        "status": p.get("status") or None,
        "season_goals": _int(p.get("season_goals")),
    }


def _press_view(press: Any, measured: Any = None) -> dict | None:
    """The press's probable eleven beside the predictor's: how many of the men
    are the same, who is not, and whether anything served reads the page (the
    predictor's file says so; it is never decided here). ``measured`` is what
    the model that reads the page measured AT THIS CAPTURE'S DISTANCE from the
    kickoff (the predictor wrote it into the club's own block), shown only
    when this eleven was made by that model. ``served_at`` are the distances,
    in hours before a kickoff, at which that model is served (the file's
    ``press_gate``), and ``not_at_this_distance`` says it is in use and did
    not make this eleven: the page was read at another distance, nearer or
    farther."""
    if not isinstance(press, dict):
        return None
    eleven = [m for m in press.get("eleven") or [] if isinstance(m, dict) and m.get("name")]
    if not eleven:
        return None
    verdict = measured if isinstance(measured, dict) else {}
    own = press.get("measured")
    gate = own if isinstance(own, dict) and press.get("in_the_model") else {}
    leads = verdict.get("ships_leads") if verdict.get("ships") else None
    served_at = [
        [float(band[0]), float(band[1])]
        for band in (leads if isinstance(leads, list) else [])
        if isinstance(band, list | tuple) and len(band) == 2 and _num(band[0]) is not None and _num(band[1]) is not None
    ]
    return {
        "served_at": served_at,
        "not_at_this_distance": bool(served_at) and not press.get("in_the_model"),
        "hours_before_kickoff": _num(press.get("hours_before_kickoff")),
        "measured": {
            "club_matches": _int(gate.get("club_matches")),
            "eleven_right": _num(gate.get("eleven_right")),
            "record_model_eleven_right": _num(gate.get("record_model_eleven_right")),
        }
        if gate.get("eleven_right") is not None
        else None,
        "source": press.get("source") or None,
        "captured_at": press.get("captured_at") or None,
        "formation": press.get("formation") or None,
        "same": _int(press.get("same_as_predicted")),
        "of": len(eleven),
        "theirs_not_ours": [str(m["name"]) for m in eleven if m.get("in_predicted") is False],
        "in_the_model": bool(press.get("in_the_model")),
        "out_rule": bool(press.get("out_rule")),
    }


def _same_man(name: Any) -> str:
    """A name as two files of one source write it: accents and case aside."""
    from config.team_names import strip_accents

    return " ".join(strip_accents(str(name or "")).casefold().split())


# The source whose names the predicted eleven is written in (the match record's).
# A sheet from a backup source writes "L. Martínez" where the record writes
# "Lautaro Martínez": compared by name it would say we had predicted two of eleven.
RECORD_SOURCE = "espn"


def official_xi(off: Any) -> dict | None:
    """The official eleven of the club's match (``lineup_fetcher.official_side``,
    with the eleven we had predicted for it under ``predicted``), for the pitch.

    A man's line is the sheet's own place for him (``slots``, read by the
    record's rule, ``espn_record.position_group``), else the line the record has
    him in, and no line when neither says: the source does not list the eleven
    in the order of the shape, so a line is never read from a place in the
    list. ``predicted_right`` is how many of the eleven we had named: None when
    no prediction for this match is on file, and for a sheet from a source
    other than the record's, whose names cannot be held against ours. A count
    nobody took is not a 0."""
    from scripts.data.espn_record import position_group

    if not isinstance(off, dict) or not isinstance(off.get("eleven"), list) or len(off["eleven"]) != 11:
        return None
    had = off.get("predicted")
    predicted: dict = had if isinstance(had, dict) and off.get("source") == RECORD_SOURCE else {}
    ours = [p for p in predicted.get("predicted_xi") or [] if isinstance(p, dict) and p.get("name")]
    known = {_same_man(p.get("name")): p for p in [*(predicted.get("bench") or []), *ours] if isinstance(p, dict)}
    named = {_same_man(p["name"]) for p in ours}
    slots = off.get("slots") if isinstance(off.get("slots"), list) and len(off["slots"]) == 11 else None
    xi = []
    for place, name in enumerate(off["eleven"]):
        man = known.get(_same_man(name)) or {}
        slot = slots[place] if slots else None
        xi.append(
            {
                "name": name,
                "number": _int(man.get("shirt_number")),
                "position": (position_group(slot) if isinstance(slot, str) else None) or man.get("position") or None,
                "predicted": _same_man(name) in named if ours else None,
            }
        )
    started = {_same_man(n) for n in off["eleven"]}
    return {
        "match": off.get("match") or None,
        "opponent": off.get("opponent") or None,
        "is_home": bool(off.get("is_home")),
        "formation": off.get("formation") or None,
        "confirmed_at": off.get("confirmed_at") or None,
        "source": off.get("source") or None,
        "xi": xi,
        "bench": [n for n in off.get("bench") or [] if isinstance(n, str)],
        "predicted_right": sum(1 for m in xi if m["predicted"]) if ours else None,
        "not_predicted": [m["name"] for m in xi if m["predicted"] is False],
        "predicted_not_started": [p["name"] for p in ours if _same_man(p["name"]) not in started],
    }


def predicted_xi(lp: dict) -> dict | None:
    """The line-up predictor's eleven for the club's next match.

    ``start_pct`` reaches the page only while the predictor's gate passed
    (``measured.passed``); the formation is a count of the club's last matches,
    never a percentage. ``ties_before`` are the club's matches outside the
    league still to play before this one (the eleven is provisional until they
    are played) and ``press`` the newspaper's probable eleven beside ours."""
    if not lp or not lp.get("predicted_xi"):
        return None
    measured = lp.get("measured") or {}
    passed = bool(measured.get("passed"))
    form = lp.get("formation") or {}
    predicted = form.get("predicted")
    count = next(
        (_int(a.get("count")) for a in form.get("alternatives") or [] if a.get("formation") == predicted),
        None,
    )
    return {
        "formation": predicted or None,
        "formation_count": count,
        "formation_of": _int(form.get("based_on_matches")),
        "gate_passed": passed,
        "measured": {
            "skill": _num(measured.get("skill")),
            "club_matches": _int(measured.get("club_matches")),
            "eleven_right": _num(measured.get("eleven_right")),
            "last_eleven_right": _num(measured.get("last_eleven_right")),
        }
        if measured
        else None,
        "provisional": bool(lp.get("provisional")),
        "ties_before": [
            {"date": t.get("date") or None, "competition": t.get("competition") or None}
            for t in lp.get("ties_before") or []
            if isinstance(t, dict)
        ],
        "press": _press_view(lp.get("press"), lp.get("press_measured")),
        "record_through": lp.get("record_through") or None,
        "xi": [_xi_player(p, passed) for p in lp.get("predicted_xi") or []],
        "bench": [_xi_player(p, passed) for p in (lp.get("bench") or [])[:7]],
        "unavailable": [
            {
                "name": u.get("name"),
                "reason": u.get("reason") or None,
                "description": u.get("description") or None,
                "expected_return": u.get("expected_return") or None,
                "source": u.get("source") or None,
            }
            for u in lp.get("unavailable") or []
        ],
        "suspension_risk": [
            {"name": s.get("name"), "yellows": _int(s.get("yellows"))} for s in lp.get("suspension_risk") or []
        ],
    }


def next_match(team: str, up: dict, art: dict) -> dict | None:
    """The club's next fixture (``/api/team`` picks the earliest still to play),
    with the O/U model's Over 2.5 and nothing of the 1X2."""
    if not up or not up.get("match"):
        return None
    home, _, away = str(up["match"]).partition(" vs ")
    opp = away if up.get("is_home") else home
    opp = normalize_team(opp)
    return {
        "match": up["match"],
        "slug": slug(up["match"]),
        "kickoff_utc": up.get("commence_time") or None,
        "date": up.get("date") or None,
        "venue": up.get("venue") or None,
        "is_home": bool(up.get("is_home")),
        "opponent": {"name": opp, **_art(opp, art)},
        # the goal row's Over 2.5 (the O/U model's), None with no promoted model
        "over_2_5": _num(up.get("over_2_5")),
    }


def form_rows(history: list[dict], art: dict, n: int = 10) -> list[dict]:
    """The club's last ``n`` league matches, newest first."""
    rows = sorted(history or [], key=lambda m: str(m.get("match_date") or ""), reverse=True)[:n]
    return [
        {
            "date": m.get("match_date"),
            "opponent": {
                "name": normalize_team(str(m.get("opponent") or "")),
                **_art(str(m.get("opponent") or ""), art),
            },
            "is_home": bool(m.get("is_home")),
            "gf": _int(m.get("goals_scored")),
            "ga": _int(m.get("goals_conceded")),
            "result": m.get("result") or None,
            "xg": _num(m.get("xg")),
            "xga": _num(m.get("xg_against")),
            "matchweek": _int(m.get("matchweek")),
        }
        for m in rows
    ]


def leaders(players: list[dict]) -> list[dict]:
    """The squad's leader per count, from the record's season rows. A count
    nobody in the squad has above zero names nobody."""
    out = []
    for key, label in (("goals", "Goals"), ("xg", "xG"), ("assists", "Assists"), ("minutes", "Minutes")):
        best = None
        for p in players:
            v = _num(p.get(key))
            if v is not None and v > 0 and (best is None or v > best[1]):
                best = (p, v)
        if best:
            out.append({"key": key, "label": label, "name": best[0].get("name"), "value": best[1]})
    return out


def squad_rows(players_team: dict | None) -> list[dict]:
    """The record's squad (``/api/players``): every man with a league minute
    this season, his counts and the value ``/api/players`` joined to him."""
    rows = []
    for p in (players_team or {}).get("players") or []:
        rows.append(
            {
                "name": p.get("name"),
                "number": _int(p.get("number")),
                "position": p.get("position") or None,
                "age": _int(p.get("age")),
                "nationality": p.get("nationality") or None,
                "matches": _int(p.get("matches")),
                "starts": _int(p.get("starts")),
                "minutes": _int(p.get("minutes")),
                "goals": _int(p.get("goals")),
                "assists": _int(p.get("assists")),
                "xg": _num(p.get("xg")),
                "xa": _num(p.get("xa")),
                "value": _num(p.get("market_value")),
            }
        )
    rows.sort(key=lambda r: -(r["minutes"] or 0))
    return rows


def club_payload(
    team: str,
    team_payload: dict,
    players: dict,
    rosters: dict,
    transfers: dict,
    art: dict,
    season: str,
) -> dict:
    """Everything the club page shows, cut from the readers' payloads."""
    ov = team_payload.get("overview") or {}
    seasons = team_payload.get("seasons") or {}
    history = seasons.get(season) or [m for m in team_payload.get("match_history") or [] if m.get("season") == season]
    pteam = next((t for t in players.get("teams") or [] if normalize_team(t.get("team", "")) == team), None)
    roster = next((c for c in rosters.get("clubs") or [] if normalize_team(c.get("team", "")) == team), None)
    tblock = next((b for c, b in (transfers.get("clubs") or {}).items() if normalize_team(c) == team), None) or {}
    squad = squad_rows(pteam)
    window = window_moves({"clubs": {team: tblock}}, art) if tblock else {"moves": [], "art": {}}
    moves = window["moves"]
    summaries = team_payload.get("season_summaries") or {}
    return {
        "team": team,
        **_art(team, art),
        "season": season,
        "standing": {
            "position": _int(ov.get("position")),
            "points": _int(ov.get("points")),
            "played": _int(ov.get("played")),
            "won": _int(ov.get("won")),
            "drawn": _int(ov.get("drawn")),
            "lost": _int(ov.get("lost")),
            "gf": _int(ov.get("goals_for")),
            "ga": _int(ov.get("goals_against")),
            "gd": _int(ov.get("goal_difference")),
        }
        if ov
        else None,
        "next": next_match(team, team_payload.get("upcoming") or {}, art),
        "form": form_rows(history, art),
        "lineup": predicted_xi(team_payload.get("lineup_prediction") or {}),
        # the official team sheet while it is its match's: it stands in place of a prediction for that match
        "official": official_xi(team_payload.get("lineup_official")),
        "leaders": leaders(squad),
        "squad": squad,
        "squad_source": "match record, league minutes this season",
        "roster": [
            {
                "name": p.get("name"),
                "position": p.get("pos") or None,
                "group": p.get("pg") or None,
                "age": _int(p.get("age")),
                "nationality": p.get("nat") or None,
                "value": _num(p.get("val")),
                "contract_until": p.get("contract_until") or None,
                "new": bool(p.get("new")),
            }
            for p in (roster or {}).get("players") or []
        ],
        "roster_value": _num((roster or {}).get("total_value")),
        "transfers": {
            "art": window["art"],
            "in": [m for m in moves if m["direction"] == "in"],
            "out": [m for m in moves if m["direction"] == "out"],
        },
        "seasons": [
            {
                "season": s,
                "played": _int(v.get("played")),
                "won": _int(v.get("won")),
                "drawn": _int(v.get("drawn")),
                "lost": _int(v.get("lost")),
                "gf": _int(v.get("gf")),
                "ga": _int(v.get("ga")),
                "win_pct": _num(v.get("win_pct")),
            }
            for s, v in sorted(summaries.items(), reverse=True)
        ],
    }


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------


def player_payload(detail: dict, art: dict, season: str, season_clubs: set[str] | None = None) -> dict:
    """``/api/player``'s payload as it is, plus each club's crest and colour,
    whether the club is in the league this season (only those have a page) and
    a match slug for this season's log rows."""
    clubs = {normalize_team(str((detail.get("player") or {}).get("team") or ""))}
    for c in detail.get("career_history") or []:
        clubs.add(normalize_team(str(c.get("team") or "")))
    for m in detail.get("match_log") or []:
        clubs.add(normalize_team(str(m.get("opponent") or "")))
        if m.get("season") == season and m.get("home_team") and m.get("away_team"):
            m["slug"] = slug(f"{normalize_team(m['home_team'])} vs {normalize_team(m['away_team'])}")
    detail["art"] = {c: {**_art(c, art), "league": c in (season_clubs or set())} for c in clubs if c}
    return detail


# ---------------------------------------------------------------------------
# Wiring: the readers are the dashboard's own view functions
# ---------------------------------------------------------------------------


def _view_json(view: str, **kwargs) -> tuple[dict, int]:
    """(payload, status) of one of the dashboard's JSON views, called in this request."""
    rv = current_app.view_functions[view](**kwargs)
    code = 200
    if isinstance(rv, tuple):
        rv, code = rv[0], rv[1]
    data = rv.get_json(silent=True) if hasattr(rv, "get_json") else rv
    return (data if isinstance(data, dict) else {}), code


def _season() -> str:
    from config.settings import get_current_season

    return get_current_season()


def _calendar() -> tuple[list[dict], str | None]:
    """The current season's Serie A calendar, and why it could not be read."""
    from scripts.utils.match_timing import _sofascore_fixture_files

    for path, league in _sofascore_fixture_files():
        if league != "serie_a":
            continue
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            return [], f"no calendar on file ({path.name})"
        except (OSError, ValueError) as e:
            return [], f"{path.name} could not be read ({type(e).__name__})"
        return (data if isinstance(data, list) else []), None
    return [], "Serie A is not an active league"


def _season_clubs() -> set[str]:
    overview, _ = _view_json("api_teams_overview")
    return {normalize_team(t.get("team", "")) for t in overview.get("teams") or []}


def _known_club(club: str) -> str | None:
    team = normalize_team(club)
    return team if team in _season_clubs() else None


@bp.route("/league")
@bp.route("/league/results")
@bp.route("/league/window")
def league_page():
    tab = request.path.rstrip("/").rsplit("/", 1)[-1]
    return render_template("league.html", section="league", tab=tab if tab in ("results", "window") else "table")


@bp.route("/league/<club>")
def club_page(club: str):
    return render_template("league_club.html", section="league", club=normalize_team(club))


@bp.route("/league/<club>/<path:player>")
def player_page(club: str, player: str):
    return render_template("league_player.html", section="league", club=normalize_team(club), player=player)


@bp.route("/api/league/table")
def api_league_table():
    overview, code = _view_json("api_teams_overview")
    if code != 200:
        return jsonify({"error": "the league table could not be read"}), 502
    art = crests.club_art()
    return jsonify(
        {
            "generated_at": datetime.now(UTC).isoformat(),
            "season": overview.get("season"),
            "matchweek": _int(overview.get("current_matchweek")),
            "zones": ZONES,
            "rows": table_rows(overview, art),
        }
    )


@bp.route("/api/league/results")
def api_league_results():
    calendar, problem = _calendar()
    played, _ = _view_json("api_matches")
    out = results_rounds(calendar, played, crests.club_art())
    return jsonify({"generated_at": datetime.now(UTC).isoformat(), "season": _season(), "problem": problem, **out})


@bp.route("/api/league/window")
def api_league_window():
    transfers, code = _view_json("api_transfers")
    if code != 200:
        return jsonify({"error": "the transfer list could not be read"}), 502
    return jsonify({"generated_at": datetime.now(UTC).isoformat(), **window_moves(transfers, crests.club_art())})


@bp.route("/api/league/club/<club>")
def api_league_club(club: str):
    team = _known_club(club)
    if team is None:
        return jsonify({"error": f"no Serie A club called '{club}' this season"}), 404
    season = _season()
    team_payload, _ = _view_json("api_team", team_name=team)
    players, _ = _view_json("api_players")
    rosters, _ = _view_json("api_rosters")
    transfers, _ = _view_json("api_transfers")
    payload = club_payload(team, team_payload, players, rosters, transfers, crests.club_art(), season)
    payload["generated_at"] = datetime.now(UTC).isoformat()
    return jsonify(payload)


@bp.route("/api/league/player/<club>/<path:player>")
def api_league_player(club: str, player: str):
    detail, code = _view_json("api_player_detail", team_name=club, player_name=player)
    if code != 200 and not detail:
        abort(code)
    payload = player_payload(detail, crests.club_art(), _season(), _season_clubs())
    return jsonify(payload), code
