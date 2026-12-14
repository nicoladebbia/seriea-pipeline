"""The Match page (``/match/<slug>``): one page per fixture, before, during and after.

Nothing here decides anything. The payload (``/api/match-page/<slug>``) is cut
from the readers the other pages use, each named where it is read:

- the fixture row, the O/U block and the club art: ``_dashboard_payload`` /
  ``web.today.fixture_rows`` (the O/U block is ``_ou_signal``'s, the verdict
  the gate wrote);
- whose money each bet line is and whether the price can be taken:
  ``web.today.money_state`` (``advisor._bet_markets_verdict`` + the risk gates
  the engine last wrote);
- the market rows: ``/api/match-markets/<slug>`` (``build_match_markets``), cut
  to what was measured (tier A, from each engine's walk-forward file at request
  time), plus the "who makes more" rows the projections view served alone
  (``_comparative_rows``): one list (architecture G4);
- the pick engine's line: ``picks.json``, found by the two clubs AND the day
  (architecture G5). The per-request pick ``/api/match-markets`` builds is
  dropped: one source per count;
- after the whistle: the record (``matches.parquet``), the component ledger's
  frozen numbers, and the journal rows of THIS fixture (clubs and day; a
  superseded row is not a bet).

A slug carries no date and a Serie A pair meets every season: the fixture
still to play wins, else the latest played meeting, and ``?date=YYYY-MM-DD``
pins one. Every lookup after that is keyed on the clubs and the day.

The 1X2 is display only: it never reaches the money card, the measured list or
a gap to the price. A 1X2 paper angle is listed last, labelled as the display
model's.
"""

from __future__ import annotations

import importlib
import re
import threading
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, jsonify, render_template, request

match_page_bp = Blueprint("match_page", __name__)

BET_LINES = (1.5, 2.5)
LADDER = (0.5, 1.5, 2.5, 3.5, 4.5)
LIVE_STATES = ("live", "half_time")

# The bet types of the measured view, named for a reader. The engine's own name
# stays on the row (``bet_type``) for the search and the title.
FAMILY_NAMES = {
    "Vince o quasi": "Win or almost",
    "1° tempo 1x2": "First-half result",
    "Doppia chance 1° tempo": "First-half double chance",
    "Prima squadra a segnare": "First to score",
    "Primo tempo / Finale": "Half-time / full-time",
    "2° tempo 1x2": "Second-half result",
    "Goal 1° tempo": "Both score in the first half",
}


def _host():
    """The module the app lives in: ``web.app`` under pytest and imports,
    ``__main__`` when the dashboard is started as ``python web/app.py``.
    Importing ``web.app`` by name from here would run a second copy of it."""
    return importlib.import_module(current_app.import_name)


def slug_of(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")


def _day(value: Any) -> str:
    return str(value or "")[:10]


def _parse_day(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Which fixture a slug is
# ---------------------------------------------------------------------------


def resolve(slug: str, day: str | None, fixtures: list[dict], played: list[dict]) -> dict | None:
    """The fixture a slug names.

    ``fixtures``: the dashboard's rows (still to play, or played today).
    ``played``: the record's rows ({date, home_team, away_team, ...}).
    With ``day`` given, only a row of that day is the fixture. Without one, a
    fixture on the dashboard wins (the next one of the pair), else the latest
    played meeting. None when nothing of the pair is on file."""
    on_board = [
        f for f in fixtures if slug_of(f.get("match") or f"{f.get('home_team')} vs {f.get('away_team')}") == slug
    ]
    if day:
        on_board = [f for f in on_board if _day(f.get("date") or f.get("commence_time")) == day]
    if on_board:
        on_board.sort(key=lambda f: str(f.get("commence_time") or f.get("date") or ""))
        row = on_board[0]
        return {"source": "fixture", "row": row, "date": _day(row.get("date") or row.get("commence_time"))}
    meetings = [p for p in played if slug_of(f"{p.get('home_team')} vs {p.get('away_team')}") == slug]
    if day:
        meetings = [p for p in meetings if _day(p.get("date")) == day]
    if not meetings:
        return None
    row = max(meetings, key=lambda p: _day(p.get("date")))
    return {"source": "record", "row": row, "date": _day(row.get("date"))}


_RECORD_CACHE: dict[str, Any] = {"key": None, "rows": []}
_RECORD_LOCK = threading.Lock()
_RECORD_COLUMNS = (
    "match_date",
    "league",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "home_ht_score",
    "away_ht_score",
    "kickoff_time",
    "venue",
    "matchweek",
    "season",
)


def played_rows(path: Path) -> list[dict]:
    """The record's played Serie A matches, read once per version of the file.
    [] when the file is not there; an unreadable file raises (the caller says so)."""
    import pandas as pd

    try:
        stamp = path.stat().st_mtime
    except FileNotFoundError:
        return []
    with _RECORD_LOCK:
        if _RECORD_CACHE["key"] == (str(path), stamp):
            return _RECORD_CACHE["rows"]
    cols = [c for c in _RECORD_COLUMNS if c != "league"]
    df = pd.read_parquet(path)
    if "league" in df.columns:
        df = df[df["league"] == "serie_a"]
    df = df[[c for c in cols if c in df.columns]].copy()
    df = df[df["home_score"].notna() & df["away_score"].notna()]
    rows = []
    for r in df.to_dict("records"):
        row = {k: (None if _is_nan(v) else v) for k, v in r.items()}
        row["date"] = _day(row.pop("match_date", None))
        for k in ("home_score", "away_score", "home_ht_score", "away_ht_score", "matchweek"):
            if row.get(k) is not None:
                row[k] = int(row[k])
        rows.append(row)
    with _RECORD_LOCK:
        _RECORD_CACHE["key"], _RECORD_CACHE["rows"] = (str(path), stamp), rows
    return rows


def _is_nan(v: Any) -> bool:
    try:
        return v != v  # noqa: PLR0124 - NaN is the one value unequal to itself
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# The pick engine's line (G5) and the paper angles
# ---------------------------------------------------------------------------


def picks_entry(picks: dict | None, home: str, away: str, day: str) -> dict | None:
    """picks.json's line for this fixture: the two clubs AND the day."""
    for q in ((picks or {}).get("picks") or []) if isinstance(picks, dict) else []:
        if not isinstance(q, dict):
            continue
        if (
            q.get("home_team") == home
            and q.get("away_team") == away
            and _day(q.get("date") or q.get("kickoff_utc")) == day
        ):
            return q
    return None


def is_1x2(row: dict) -> bool:
    """The full-time 1X2 (display only): its bet type or its price market."""
    return (row.get("bet_type") or "") == "1x2 finale" or str(row.get("market_key") or "").lower() == "h2h"


def _angle_kind(row: dict) -> str:
    if is_1x2(row):
        return "1x2"
    if (row.get("bet_type") or "") == "Under/over" or str(row.get("market_key") or "").endswith("totals"):
        return "ou"
    return "other"


def paper_angles(entry: dict | None, now: datetime) -> list[dict]:
    """The pick engine's practice book for this match: its headline, then
    what the T-30 run journals on paper (``paper`` on the line:
    ``picks.paper_candidates`` over the whole ranked list, one line per player
    and count). A line built before that key existed is read as it was: every
    in-band alternative and exotic. Each is PAPER, with the price's day and
    whether it can be taken now. O/U first, the 1X2 last and labelled as the
    display model's."""
    from scripts.betting.betting_unified import price_is_takeable

    if not entry:
        return []
    rows: list[tuple[str, dict]] = []
    if entry.get("pick"):
        rows.append(("headline", entry["pick"]))
    if isinstance(entry.get("paper"), list):
        rows.extend(("paper", a) for a in entry["paper"] if isinstance(a, dict))
    else:
        for kind in ("alternatives", "exotic"):
            for a in entry.get(kind) or []:
                if isinstance(a, dict) and a.get("in_band"):
                    rows.append((kind, a))
    out, seen = [], set()
    for role, a in rows:
        key = (a.get("bet_type"), a.get("selection"), a.get("player"))
        if key in seen:
            continue
        seen.add(key)
        priced_at = a.get("priced_at") or ""
        takeable, why = price_is_takeable(priced_at, now, a.get("price_source") or "") if priced_at else (False, "")
        kind = _angle_kind(a)
        out.append(
            {
                "role": role,
                "kind": kind,
                "label": "1X2 · paper, display model" if kind == "1x2" else (a.get("bet_type") or ""),
                "bet_type": a.get("bet_type"),
                "selection": a.get("selection"),
                "player": a.get("player"),
                "tier": a.get("tier"),
                "probability_pct": a.get("probability_pct"),
                "implied_pct": a.get("implied_pct"),
                "edge_pct": a.get("edge_pct"),
                "odds": a.get("odds"),
                "n_books": a.get("n_books"),
                "price_source": a.get("price_source"),
                "priced_at": priced_at or None,
                "takeable": takeable,
                "why_not": None if takeable else (why or "the price carries no date"),
                "money": "paper",
            }
        )
    order = {"ou": 0, "other": 1, "1x2": 2}
    out.sort(key=lambda r: order[r["kind"]])
    return out


def headline_pick(entry: dict | None) -> dict | None:
    """The pick engine's label and reason for this match, as picks.json wrote
    them. The money verdict is the gate's; this is the practice book's."""
    if not entry:
        return None
    pick = entry.get("pick") or {}
    return {
        "label": entry.get("label"),
        "reason": entry.get("reason"),
        "selection": pick.get("selection"),
        "bet_type": pick.get("bet_type"),
        "kind": _angle_kind(pick) if pick else None,
        "lineup_state": entry.get("lineup_state"),
    }


# ---------------------------------------------------------------------------
# The goal picture and the measured markets (G4)
# ---------------------------------------------------------------------------


def goal_ladder(markets: list[dict]) -> list[dict]:
    """Over 0.5 to 4.5 from the O/U model's row (``ou_blend``), each with the
    tier the payload carries. The bet lines are marked; nothing is computed."""
    by_line: dict[float, dict] = {}
    for r in markets:
        if r.get("source") != "ou_blend" or not str(r.get("selection") or "").startswith("Over "):
            continue
        try:
            line = float(str(r["selection"]).split()[1])
        except (IndexError, ValueError):
            continue
        by_line[line] = r
    out = []
    for line in LADDER:
        r = by_line.get(line)
        if r is None or r.get("probability_pct") is None:
            continue
        out.append({"line": line, "p": r["probability_pct"], "tier": r.get("tier"), "bet_line": line in BET_LINES})
    return out


def _option_label(selection: str, home: str, away: str) -> str:
    s = str(selection or "")
    s = s.replace(" sì", "")
    s = re.sub(r"^Casa\b", home, s)
    s = re.sub(r"^Ospite\b", away, s)
    if s == "1":
        return home
    if s == "2":
        return away
    return s


def measured_families(
    markets: list[dict], players: list[dict], comparative: list[dict], home: str, away: str, tiers: dict
) -> list[dict]:
    """Every row measured above the base rate on held-out matches (tier A,
    read from each engine's walk-forward file by the builder), grouped by bet
    type. The 1X2 is display only and never listed here."""
    groups: dict[str, dict] = {}
    for r in markets:
        if r.get("tier") != "A" or is_1x2(r) or r.get("probability_pct") is None:
            continue
        bt = r.get("bet_type") or ""
        g = groups.setdefault(
            bt, {"family": FAMILY_NAMES.get(bt, bt), "bet_type": bt, "source": r.get("source"), "tier": "A", "rows": []}
        )
        g["rows"].append(
            {
                "label": _option_label(r.get("selection"), home, away),
                "selection": r.get("selection"),
                "p": r["probability_pct"],
                "skill": r.get("skill"),
            }
        )
    for r in players:
        if r.get("tier") != "A" or r.get("probability_pct") is None:
            continue
        bt = r.get("bet_type") or ""
        g = groups.setdefault(
            f"player:{bt}", {"family": bt, "bet_type": bt, "source": r.get("source"), "tier": "A", "rows": []}
        )
        g["rows"].append(
            {
                "label": f"{r.get('player')} {r.get('selection')}",
                "selection": r.get("selection"),
                "p": r["probability_pct"],
                "skill": r.get("skill"),
            }
        )
    out = list(groups.values())
    for c in comparative or []:
        if c.get("tier") != "A":
            continue
        label = str(c.get("label") or c.get("stat") or "")
        stat = {"shots_on_target_count": "shots on target", "corners": "corners", "fouls": "fouls"}.get(
            c.get("stat"), label.split(":")[0].lower()
        )
        rows = [
            {"label": home, "p": _pct(c.get("home_more")), "expected": c.get("exp_home")},
            {"label": "Level", "p": _pct(c.get("level"))},
            {"label": away, "p": _pct(c.get("away_more")), "expected": c.get("exp_away")},
        ]
        out.append(
            {
                "family": f"More {stat}",
                "bet_type": label,
                "source": "comparative",
                "tier": "A",
                "skill": c.get("skill"),
                "n": c.get("n"),
                "rows": [r for r in rows if r["p"] is not None],
            }
        )
    for g in out:
        g["desc"] = tiers.get("A") if isinstance(tiers, dict) else None
    return out


def _pct(x: Any) -> float | None:
    try:
        return round(float(x) * 100, 1)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# The 1X2 (display), prices, line-ups
# ---------------------------------------------------------------------------


def one_x_two(row: dict, markets: list[dict]) -> dict | None:
    """The served 1X2 and the legs graded beside it. Display only: no gap to
    the price is computed, and the price is one leg among the others."""
    probs = row.get("probabilities") or {}
    if not probs:
        return None
    cm = row.get("component_methods") or {}
    legs = {k: cm[k] for k in ("ml", "xg", "player_xg", "market") if isinstance(cm.get(k), dict)}
    tier_row = next((m for m in markets if is_1x2(m)), None)
    return {
        "home": probs.get("home"),
        "draw": probs.get("draw"),
        "away": probs.get("away"),
        "legs": legs,
        "drivers": ((row.get("ml_reasons") or {}).get("drivers") or [])[:5],
        "tier": (tier_row or {}).get("tier"),
        "skill": (tier_row or {}).get("skill"),
        "source": (tier_row or {}).get("source"),
    }


def prices(row: dict) -> dict | None:
    odds = row.get("odds") or {}
    h2h = odds.get("h2h") if isinstance(odds.get("h2h"), dict) else {}
    books = h2h.get("all_bookmakers") or []
    ba = row.get("bookmaker_analysis") or {}
    mv = row.get("odds_movement") or {}
    if not books and not ba and not mv:
        return None
    return {
        "n_books": len(books) or None,
        "best": {
            side: max((b.get(side) for b in books if isinstance(b.get(side), (int, float))), default=None)
            for side in ("home", "draw", "away")
        },
        "consensus": {k: ba.get(k) for k in ("sharp_consensus", "soft_consensus", "market_consensus") if ba.get(k)},
        "movement": {
            k: mv.get(k)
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
        if mv
        else None,
    }


def _formation_count(fm: dict) -> str | None:
    n = fm.get("based_on_matches")
    pred = fm.get("predicted")
    if not n or not pred:
        return None
    alt = next((a for a in fm.get("alternatives") or [] if a.get("formation") == pred), None)
    if alt and alt.get("count") is not None:
        return f"{alt['count']} of last {n}"
    return None


def lineups(row: dict) -> dict | None:
    """Confirmed sheets when on file, else the line-up model's predicted XI.
    A start % is shown only where the model wrote one (its gate may withhold it)."""
    cl = row.get("confirmed_lineups") or {}
    if cl.get("home_lineup") or cl.get("away_lineup"):
        return {
            "state": "confirmed",
            "home": {
                "formation": cl.get("home_formation"),
                "xi": [{"name": n} for n in cl.get("home_lineup") or []],
                "bench": cl.get("home_bench") or [],
            },
            "away": {
                "formation": cl.get("away_formation"),
                "xi": [{"name": n} for n in cl.get("away_lineup") or []],
                "bench": cl.get("away_bench") or [],
            },
        }
    lp = row.get("lineup_prediction") or {}
    if not (lp.get("home_lineup") or lp.get("away_lineup")):
        return None
    sides = {}
    for side in ("home", "away"):
        tl = lp.get(f"{side}_lineup") or {}
        fm = tl.get("formation") or {}
        sides[side] = {
            "formation": fm.get("predicted"),
            "formation_count": _formation_count(fm),
            "provisional": bool(tl.get("provisional")),
            "xi": [
                {
                    "name": p.get("name"),
                    "num": p.get("shirt_number"),
                    "pos": p.get("position_label") or p.get("position"),
                    "start_pct": p.get("start_pct"),
                    "status": p.get("status"),
                }
                for p in tl.get("predicted_xi") or []
            ],
            "out": [u.get("name") for u in tl.get("unavailable") or [] if u.get("name")],
        }
    return {"state": "predicted", **sides}


# ---------------------------------------------------------------------------
# This fixture's journal rows and the record after the whistle
# ---------------------------------------------------------------------------


def fixture_bets(rows: list[dict], match_key: str, day: str, book: str) -> list[dict]:
    """The journal rows of THIS fixture (the two clubs and the day; a
    superseded row was withdrawn before kickoff and is not a bet)."""
    from scripts.betting.live_bet_context import on_this_fixture

    out = []
    for b in rows:
        if not isinstance(b, dict) or str(b.get("status") or "") == "superseded":
            continue
        if not on_this_fixture(b, match_key, day):
            continue
        out.append(
            {
                "book": book,
                "money": "real" if book == "real" else "paper",
                "market": b.get("market"),
                "selection": b.get("selection"),
                "odds": b.get("odds"),
                "stake": b.get("stake"),
                "status": b.get("status"),
                "profit": b.get("profit"),
            }
        )
    return out


def journal_rows(path: Path) -> tuple[list[dict], str | None]:
    """Every row of a journal file, through the journal's own reader. A file
    that cannot be read says so, never "no bets"."""
    from scripts.betting.bet_journal import _load_journal

    if not path.exists():
        return [], None
    data = _load_journal(path)
    if (data.get("metadata") or {}).get("unreadable"):
        return [], f"{path.name} could not be read"
    bets = data.get("bets") or {}
    return (list(bets.values()) if isinstance(bets, dict) else list(bets)), None


def review(ledger_entry: dict | None, score: tuple[int, int] | None) -> dict | None:
    """What the models said at kickoff (the component ledger froze it) beside
    what happened. Facts only: a line landed or it did not."""
    if score is None:
        return None
    total = score[0] + score[1]
    lines = []
    ou = (ledger_entry or {}).get("ou") or {}
    for line in BET_LINES:
        said = (ou.get(str(line)) or {}).get("served")
        lines.append({"line": line, "over_landed": total > line, "model_over": said})
    ens = (ledger_entry or {}).get("ensemble") or {}
    outcome = "H" if score[0] > score[1] else ("A" if score[1] > score[0] else "D")
    return {
        "total_goals": total,
        "outcome": outcome,
        "lines": lines,
        "one_x_two": {"home": ens.get("home"), "draw": ens.get("draw"), "away": ens.get("away")} if ens else None,
        "frozen_at": (ledger_entry or {}).get("frozen_at"),
        "on_file": ledger_entry is not None,
    }


def state_of(clock_status: str | None, played: bool) -> str:
    if clock_status in LIVE_STATES:
        return "live"
    if played or clock_status == "completed":
        return "post"
    return "pre"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@match_page_bp.route("/match/<match_slug>")
def match_night_page(match_slug):
    """The page. An unknown slug still gets the page; the payload says why."""
    return render_template("match_night.html", section="", match_slug=match_slug)


@match_page_bp.route("/api/match-page/<match_slug>")
def api_match_page(match_slug):
    W = _host()
    now = datetime.now(UTC)
    problems: list[str] = []
    day = _parse_day(request.args.get("date"))

    dashboard = W._dashboard_payload()
    rows = [m for m in dashboard.get("matches") or [] if m.get("league", "serie_a") == "serie_a"]
    try:
        played = played_rows(W.DATA_DIR / "parsed" / "matches.parquet")
    except (OSError, ValueError) as e:
        played = []
        problems.append(f"the match record could not be read ({type(e).__name__})")
    found = resolve(match_slug, day, rows, played)
    if found is None:
        return jsonify(
            {"error": "no fixture of this pair on file", "match_slug": match_slug, "date": day, "problems": problems}
        ), 404

    fixture_day = found["date"]
    src = found["row"]
    home, away = src.get("home_team", ""), src.get("away_team", "")
    match_key = f"{home} vs {away}"
    record = next(
        (
            p
            for p in played
            if p.get("home_team") == home and p.get("away_team") == away and p.get("date") == fixture_day
        ),
        None,
    )

    clock_all = (W._match_clock_payload() or {}).get("matches") or {}
    clock = clock_all.get(match_key) if found["source"] == "fixture" else None
    if clock and found["source"] == "fixture":
        ko = _day(clock.get("kickoff_utc"))
        if ko and ko != fixture_day:
            clock = None
    state = state_of((clock or {}).get("status"), record is not None)

    standings = (W._get_standings("serie_a") or {}).get("standings") or {}
    standings = standings if isinstance(standings, dict) else {}

    def club(name: str) -> dict:
        from web import crests

        s = standings.get(name) or {}
        art = crests.art(name)
        return {
            "name": name,
            "crest": art["crest"],
            "color": art["color"],
            "position": s.get("position"),
            "points": s.get("points"),
            "gd": s.get("gd"),
            "form": s.get("form_last5"),
        }

    payload: dict[str, Any] = {
        "generated_at": now.isoformat(),
        "slug": match_slug,
        "date": fixture_day,
        "canonical": f"/match/{match_slug}?date={fixture_day}",
        "state": state,
        "fixture": {
            "match": match_key,
            "home": club(home),
            "away": club(away),
            "kickoff_utc": src.get("commence_time") or (clock or {}).get("kickoff_utc"),
            "venue": src.get("venue"),
            "matchweek": src.get("matchweek"),
        },
        "clock": {k: clock.get(k) for k in ("status", "clock", "minute", "period", "score", "kickoff_utc")}
        if clock
        else None,
        "problems": problems,
    }

    if found["source"] == "fixture":
        payload.update(_pre_match(W, dashboard, src, match_slug, home, away, fixture_day, now, problems))

    # the journal rows of this fixture, both books, every state
    from scripts.betting.bet_journal import JOURNAL_PATH
    from scripts.betting.picks import PICKS_JOURNAL_PATH

    bets: list[dict] = []
    for path, book in ((JOURNAL_PATH, "real"), (PICKS_JOURNAL_PATH, "paper")):
        rows_, why = journal_rows(path)
        if why:
            problems.append(why)
        bets.extend(fixture_bets(rows_, match_key, fixture_day, book))
    payload["bets"] = bets

    if record is not None:
        ledger = W._load_json(W.DATA_DIR / "predictions" / "component_ledger.json", default={})
        entry = (
            ((ledger or {}).get("matches") or {}).get(f"{fixture_day}_{home}_{away}")
            if isinstance(ledger, dict)
            else None
        )
        score = (record["home_score"], record["away_score"])
        payload["result"] = {
            "score": list(score),
            "ht": [record.get("home_ht_score"), record.get("away_ht_score")]
            if record.get("home_ht_score") is not None
            else None,
            "venue": record.get("venue"),
            "matchweek": record.get("matchweek"),
            "record_url": f"/api/match/{fixture_day}/{home}/{away}",
        }
        payload["review"] = review(entry, score)
        payload["fixture"]["venue"] = payload["fixture"]["venue"] or record.get("venue")
        if not payload["fixture"]["kickoff_utc"] and re.fullmatch(r"\d{2}:\d{2}", str(record.get("kickoff_time") or "")):
            # the record's kickoff is UTC (it matches the odds feed's commence_time)
            payload["fixture"]["kickoff_utc"] = f"{fixture_day}T{record['kickoff_time']}:00Z"
    return jsonify(payload)


def _pre_match(W, dashboard: dict, row: dict, slug: str, home: str, away: str, day: str, now: datetime, problems: list[str]) -> dict:
    """Everything a fixture on the dashboard carries: the money row, the goal
    picture, the measured markets, the practice book, line-ups, 1X2, prices."""
    from web import today as _today
    from web.advisor import _bet_markets_verdict

    ou = row.get("ou") or {}
    bet = ou.get("bet") or {}
    gates, gates_problem = _today.read_gate_file(W.BETTING_DIR / "risk_state.json")
    money = _today.money_state(
        _bet_markets_verdict(gates),
        gates,
        gates_problem,
        dashboard.get("odds_source") or "",
        dashboard.get("odds_fetched_at") or "",
        now,
    )
    totals = ((row.get("odds") or {}).get("totals") or []) if isinstance(row.get("odds"), dict) else []
    line_book = next((t for t in totals if t.get("line") == ou.get("line")), None) or {}
    takeable = money["prices"]["takeable"]
    price = {
        "odds": bet.get("best_odds"),
        "books": line_book.get("bookmakers_count"),
        "source": money["prices"]["source"],
        "priced_at": money["prices"]["priced_at"],
        "takeable": takeable,
        "why_not": money["prices"]["why_not"],
    }
    models = ((row.get("component_methods") or {}).get("over_under_ml")) or {}

    markets_payload: dict = {}
    try:
        resp = current_app.view_functions["api_match_markets"](slug)
        resp = resp[0] if isinstance(resp, tuple) else resp
        if getattr(resp, "status_code", 200) == 200:
            markets_payload = resp.get_json() or {}
        else:
            problems.append("the market rows are not on file for this match")
    except Exception as e:  # noqa: BLE001 - the rows are a section; the page still says the verdict
        problems.append(f"the market rows could not be built ({type(e).__name__})")
    markets = markets_payload.get("markets") or []
    players = markets_payload.get("players") or []
    comparative = W._comparative_rows(home, away, day)
    tiers = markets_payload.get("tiers") or {}
    counts = markets_payload.get("counts") or {}
    families = measured_families(markets, players, comparative, home, away, tiers)

    picks_file = W._load_json(W.UPCOMING_DIR / "picks.json", default={})
    picks_file = picks_file if isinstance(picks_file, dict) else {}
    entry = picks_entry(picks_file, home, away, day)
    weather = row.get("weather") or {}
    return {
        "money": {
            "ou": {k: ou.get(k) for k in ("line", "model_over", "market_over", "raw_edge_pct", "expected_total_goals")},
            "bet": bet,
            "price": price,
            "models": {str(k): v for k, v in models.items()},
            "lines": money["lines"],
            "risk": money["risk"],
            "stamps": {
                "slip": dashboard.get("slip_generated_at"),
                "candidates": dashboard.get("candidates_generated_at"),
                "predictions": dashboard.get("predictions_generated_at"),
            },
        },
        "goals": {
            "ladder": goal_ladder(markets),
            "expected_total": ou.get("expected_total_goals"),
            "home_xg": row.get("home_xg"),
            "away_xg": row.get("away_xg"),
        },
        "measured": {
            "families": families,
            "n_rows": sum(len(f["rows"]) for f in families),
            "n_all": (
                sum(v for v in counts.values() if isinstance(v, int))
                + sum(len(f["rows"]) for f in families if f["source"] == "comparative")
            )
            or None,
            "tiers": tiers,
            "excluded": markets_payload.get("excluded") or [],
        },
        "pick": headline_pick(entry),
        "paper_angles": paper_angles(entry, now),
        "picks_generated_at": None if entry is None else picks_file.get("generated_at"),
        "one_x_two": one_x_two(row, markets),
        "prices": prices(row),
        "lineups": lineups(row),
        "weather": {"labels": weather.get("labels") or [], "temperature": weather.get("temperature")}
        if weather
        else None,
        "h2h": (W._load_json(W.UPCOMING_DIR / "h2h_upcoming.json", default={}).get("h2h") or {}).get(
            f"{home} vs {away}"
        ),
        "markets_url": f"/api/match-markets/{slug}" if markets else None,
    }


# ------------------------------------------------------------ live engine ----
# The in-play engine (scripts/data/live_engine.py, inside the live loop's
# process) writes one file per fixture, many times a second while it moves.
# The page holds one stream per match: this process looks at the file every
# STREAM_LOOK_S and sends it the moment it changed. The stream is not counted
# as a request in hand (its request context ends when the view returns), so a
# restart for new code is never held up by an open page: the stream ends at
# its next look (``service_code.closing``) or after STREAM_MAX_S, and the
# browser's EventSource reconnects by itself (``retry`` below).

STREAM_LOOK_S = 0.05
STREAM_MAX_S = 300.0
STREAM_PING_S = 2.0  # the server's clock, sent this often: a page tells a stopped engine from a quiet match by it


def _engine_args() -> tuple[str, str, str] | None:
    home, away, day = (request.args.get(k, "") for k in ("home", "away", "date"))
    if not (home and away and _parse_day(day)):
        return None
    return home, away, day


@match_page_bp.route("/api/live/engine")
def api_live_engine():
    """The engine's file for one fixture (?home=&away=&date=), read as it is."""
    from scripts.data import live_engine

    args = _engine_args()
    if args is None:
        return jsonify({"error": "home, away and date (YYYY-MM-DD) are required"}), 400
    import time as _time

    state = live_engine.read_state(args[2], args[0], args[1])
    return jsonify({"found": state is not None, "state": state, "now_ms": int(_time.time() * 1000)})


def engine_stream(path: Path, *, now=None, wall=None, sleep=None, closing=None, max_s: float = STREAM_MAX_S):
    """Server-sent events of one engine file: every new version of it as
    ``{"now_ms": <this server's clock>, "state": <the file>}``, and the
    server's clock alone (``event: now``) every STREAM_PING_S, until max_s or
    the process closes. The engine writes at least once a second while it
    runs, so a page whose newest state is seconds behind the server's clock
    is looking at an engine that stopped (the file's own stamp cannot say:
    a dead engine's last file reads as fresh when it is sent). Pure in its
    collaborators (tests drive it)."""
    import time as _time

    from scripts.utils import service_code

    now = now or _time.monotonic
    wall = wall or (lambda: int(_time.time() * 1000))
    sleep = sleep or _time.sleep
    closing = closing or service_code.closing
    start = now()
    last_sig = None
    last_sent = start
    yield "retry: 500\n\n"
    while now() - start < max_s and not closing():
        try:
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        if sig is not None and sig != last_sig:
            try:
                body = path.read_text()
            except OSError:
                body = ""
            if body:
                last_sig = sig
                last_sent = now()
                yield f'data: {{"now_ms": {wall()}, "state": {body}}}\n\n'
                continue
        if now() - last_sent >= STREAM_PING_S:
            last_sent = now()
            yield f"event: now\ndata: {wall()}\n\n"
        sleep(STREAM_LOOK_S)


@match_page_bp.route("/api/live/engine/stream")
def api_live_engine_stream():
    from flask import Response

    from scripts.data import live_engine

    args = _engine_args()
    if args is None:
        return jsonify({"error": "home, away and date (YYYY-MM-DD) are required"}), 400
    path = live_engine.state_path(args[2], args[0], args[1])
    return Response(
        engine_stream(path),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
