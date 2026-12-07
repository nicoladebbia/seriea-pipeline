"""The Today page's payload, composed from the readers the other pages use.

Nothing here decides anything. Each part is the output of an existing reader,
cut to what the page shows:

- fixtures: ``_dashboard_payload`` rows (Serie A, not yet completed), with the
  O/U block exactly as ``_ou_signal`` wrote it, the match clock's state, the
  club's crest and colour (``web.crests``) and the table position. A row
  carries no 1X2 number at all (no probabilities, no predicted outcome, no 1X2
  pick): the 1X2 is display-only and lives on the match page.
- money_state: each bet line's money (``advisor._bet_markets_verdict``: the
  promotion gate AND the risk gates, asked through ``money_verdict``), whether
  the prices on file can be taken (``betting_unified.price_is_takeable``) and
  the stake level (ladder x cut).
- open_bets: the real journal's pending rows (``_open_bets_payload``).
- paper_angles: the pick engine's in-band LEANs that are not 1X2, still to be
  played, each with its price's takeability.
- last_settled: the latest settled real bet per bet line (the ledger's view).
- status: the one verdict the top bar's dot and /system show (``status_verdict``).

A GET of this payload writes nothing: the risk gates are read from the file
the engine last wrote (``read_gate_file``), never re-taken.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from web import crests

BET_LINES = ("O/U 1.5", "O/U 2.5")  # the only lines the engine bets, Over side
MONITOR_STALE_MIN = 90  # the monitor reports every 30 min: three missed reports


# ---------------------------------------------------------------------------
# The one status verdict (top-bar dot, /system)
# ---------------------------------------------------------------------------


def _parse_iso(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def status_verdict(
    monitor: dict | None, monitor_problem: str, freshness: dict | None, now: datetime | None = None
) -> dict:
    """One verdict from the monitor's report (``health_status.json``) and the
    table check (``/api/data-freshness``).

    ``level``: ok / warning / critical / unknown. ``headline`` is the first
    thing wrong in words, ``issues`` every line the two checks gave. A report
    that cannot be read, or none at all, is ``unknown``, never ok: "nobody
    looked" is not "nothing wrong". A report older than three monitor cycles
    is a warning of its own."""
    now = now or datetime.now(UTC)
    issues: list[dict] = []
    level = "ok"
    checked_at = None
    rank = {"ok": 0, "unknown": 1, "warning": 2, "critical": 3}

    def worse(a: str, b: str) -> str:
        return a if rank[a] >= rank[b] else b

    if monitor_problem:
        level = "unknown"
        issues.append({"level": "warning", "text": f"The health report could not be read: {monitor_problem}"})
    elif not monitor:
        level = "unknown"
        issues.append({"level": "warning", "text": "No health report on file yet"})
    else:
        checked_at = monitor.get("timestamp")
        overall = str(monitor.get("overall_status") or "").upper()
        level = {"HEALTHY": "ok", "OK": "ok", "WARNING": "warning", "CRITICAL": "critical"}.get(overall, "unknown")
        for item in monitor.get("issues") or []:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                lv, text = str(item[0]).lower(), str(item[1])
            else:
                lv, text = "warning", str(item)
            # "[odds_fetch] Last odds fetch 73h ago": the tag names the check, the rest is the finding
            text = text.split("] ", 1)[1] if text.startswith("[") and "] " in text else text
            issues.append({"level": "critical" if lv == "critical" else "warning", "text": text})
        stamp = _parse_iso(checked_at)
        if stamp is None:
            level = worse(level, "warning")
            issues.append({"level": "warning", "text": "The health report carries no time"})
        elif (now - stamp).total_seconds() > MONITOR_STALE_MIN * 60:
            level = worse(level, "warning")
            mins = int((now - stamp).total_seconds() // 60)
            issues.append({"level": "warning", "text": f"The health report is {mins} min old: the monitor has not run"})

    if freshness is not None and not freshness.get("ok", False):
        level = worse(level, "warning")
        issues.append({"level": "warning", "text": freshness.get("message") or "The league table is behind"})

    issues.sort(key=lambda i: 0 if i["level"] == "critical" else 1)
    headline = issues[0]["text"] if issues and level != "ok" else "All checks pass"
    return {"level": level, "headline": headline, "issues": issues, "checked_at": checked_at}


# ---------------------------------------------------------------------------
# Money: whose money each bet line is, can the prices be taken, stake level
# ---------------------------------------------------------------------------


def read_gate_file(path: Path) -> tuple[dict, str]:
    """(gates, problem) from the risk verdict the engine last wrote. No file
    or an unreadable one is closed gates: real stakes off, with the reason."""
    try:
        gates = json.loads(path.read_text())
    except FileNotFoundError:
        return {"allow_betting": False, "reason": "no risk verdict on file"}, "no risk verdict on file"
    except (OSError, ValueError) as e:
        why = f"{path.name} could not be read ({type(e).__name__})"
        return {"allow_betting": False, "reason": why}, why
    if not isinstance(gates, dict) or "allow_betting" not in gates:
        why = f"{path.name} holds no verdict"
        return {"allow_betting": False, "reason": why}, why
    return gates, ""


def _line_label(market: str) -> str:
    # "O/U 1.5 Over" -> "Over 1.5"
    parts = market.replace("O/U", "").split()
    line = next((p for p in parts if p.replace(".", "").isdigit()), "")
    side = next((p for p in parts if p in ("Over", "Under")), "Over")
    return f"{side} {line}".strip()


def money_state(
    verdict_rows: list[dict] | dict,
    gates: dict,
    gates_problem: str,
    odds_source: str,
    odds_priced_at: str,
    now: datetime | None = None,
) -> dict:
    """The parts of the money sentence, each from the reader that owns it."""
    from scripts.betting.betting_unified import price_is_takeable

    now = now or datetime.now(UTC)
    lines: list[dict] = []
    note = None
    if isinstance(verdict_rows, dict):  # no promotion state, or unreadable: every line is on paper
        note = verdict_rows.get("note")
        lines = [
            {"market": m, "label": f"Over {m.split()[-1]}", "money": "paper", "why": note, "stake_level": None}
            for m in BET_LINES
        ]
    else:
        for row in verdict_rows:
            market = str(row.get("market") or "")
            if not any(market.startswith(m) and market.endswith("Over") for m in BET_LINES):
                continue
            lines.append(
                {
                    "market": market,
                    "label": _line_label(market),
                    "money": row.get("money"),
                    "why": row.get("why"),
                    "risk_gates": row.get("risk_gates"),
                    "stake_level": row.get("stake_level"),
                    "stake_why": row.get("stake_why"),
                    "short_of_the_bar": row.get("short_of_the_bar"),
                }
            )
        lines.sort(key=lambda r: r["label"])
    takeable, why_not = (False, "no price on file")
    if odds_priced_at:
        takeable, why_not = price_is_takeable(odds_priced_at, now, odds_source)
    cut = float(gates.get("stake_multiplier") or 1.0) if gates.get("reduce_stakes") else 1.0
    return {
        "lines": lines,
        "any_real": any(r.get("money") == "real" for r in lines),
        "note": note,
        "prices": {
            "source": odds_source or None,
            "priced_at": odds_priced_at or None,
            "takeable": takeable,
            "why_not": None if takeable else why_not,
        },
        "risk": {
            "allow_betting": bool(gates.get("allow_betting")),
            "cut": cut,
            "reason": gates.get("reason") or None,
            "problem": gates_problem or None,
        },
    }


# ---------------------------------------------------------------------------
# Fixtures, angles, settled
# ---------------------------------------------------------------------------

_BET_KEYS = ("status", "selection", "market", "edge_pct", "min_edge", "max_edge", "best_odds", "stake_amount", "reason")


def _is_1x2(pick: dict) -> bool:
    text = f"{pick.get('bet_type') or ''} {pick.get('market_key') or ''}".lower()
    return "1x2" in text or "h2h" in text


def _club(name: str, standings: dict) -> dict:
    row = standings.get(name) or {}
    art = crests.art(name)
    return {
        "name": name,
        "crest": art["crest"],
        "color": art["color"],
        "position": row.get("position"),
        "points": row.get("points"),
    }


def fixture_rows(dashboard: dict, clock: dict, standings: dict, slug_of) -> list[dict]:
    """The Serie A fixtures still to finish, each cut to what Today shows."""
    clock_matches = (clock or {}).get("matches") or {}
    rows = []
    for m in dashboard.get("matches") or []:
        if m.get("league", "serie_a") != "serie_a" or m.get("status") == "completed":
            continue
        key = m.get("match") or f"{m.get('home_team')} vs {m.get('away_team')}"
        ou = m.get("ou") or {}
        bet = ou.get("bet") or {}
        c = clock_matches.get(key) or {}
        rows.append(
            {
                "match": key,
                "slug": slug_of(key),
                "home": _club(m.get("home_team", ""), standings),
                "away": _club(m.get("away_team", ""), standings),
                "kickoff_utc": m.get("commence_time") or c.get("kickoff_utc") or None,
                "date": m.get("date") or None,
                "venue": m.get("venue") or None,
                "status": c.get("status") or m.get("status") or "upcoming",
                "clock": {k: c.get(k) for k in ("clock", "minute", "period", "score")} if c else None,
                "ou": {
                    "line": ou.get("line"),
                    "model_over": ou.get("model_over"),
                    "market_over": ou.get("market_over"),
                    "raw_edge_pct": ou.get("raw_edge_pct"),
                    "expected_total_goals": ou.get("expected_total_goals"),
                    # the number on the art has no price behind it
                    "model_only": ou.get("market_over") is None,
                    "bet": {k: bet.get(k) for k in _BET_KEYS if k in bet},
                },
            }
        )
    rows.sort(key=lambda r: r["kickoff_utc"] or r["date"] or "9999")
    return rows


def paper_angles(picks: dict | None, slug_of, now: datetime | None = None) -> list[dict]:
    """The pick engine's in-band LEANs, without the 1X2 (display-only) and
    without a match already under way. Each is PAPER at the engine's flat
    stake, with whether its price can be taken."""
    from scripts.betting.betting_unified import price_is_takeable

    now = now or datetime.now(UTC)
    out = []
    for q in ((picks or {}).get("picks") or []) if isinstance(picks, dict) else []:
        pick = q.get("pick") or {}
        if q.get("label") != "LEAN" or not pick or _is_1x2(pick):
            continue
        ko = _parse_iso(q.get("kickoff_utc"))
        if ko is not None and ko <= now:
            continue
        priced_at = pick.get("priced_at") or ""
        takeable, why = price_is_takeable(priced_at, now, pick.get("price_source") or "") if priced_at else (False, "")
        out.append(
            {
                "match": q.get("match"),
                "slug": slug_of(q.get("match") or ""),
                "kickoff_utc": q.get("kickoff_utc"),
                "bet_type": pick.get("bet_type"),
                "selection": pick.get("selection"),
                "player": pick.get("player"),
                "tier": pick.get("tier"),
                "probability_pct": pick.get("probability_pct"),
                "implied_pct": pick.get("implied_pct"),
                "odds": pick.get("odds"),
                "price_source": pick.get("price_source"),
                "priced_at": priced_at or None,
                "takeable": takeable,
                "why_not": None if takeable else (why or "the price carries no date"),
                "money": "paper",
            }
        )
    return out


def last_settled(history: list[dict]) -> list[dict]:
    """The latest settled real bet on each bet line (O/U 1.5 / 2.5 Over),
    ordered by the match's day, not by when the row was settled."""
    best: dict[str, dict] = {}
    for b in history:
        market = str(b.get("market") or "")
        sel = str(b.get("selection") or "")
        if market not in BET_LINES or not sel.startswith("Over"):
            continue
        when = str(b.get("match_kickoff_at") or b.get("date") or "")
        if market not in best or when >= best[market]["_when"]:
            best[market] = {**b, "_when": when}
    out = []
    for market in BET_LINES:
        b = best.get(market)
        if not b:
            continue
        out.append(
            {
                "market": market,
                "selection": b.get("selection"),
                "match": b.get("match"),
                "date": b.get("date"),
                "status": b.get("status"),
                "profit": b.get("profit"),
                "stake": b.get("stake"),
                "odds": b.get("odds"),
            }
        )
    return out


def read_open_bets(reader) -> tuple[dict | None, str]:
    """(payload, problem): the real journal's open bets read STRICTLY.

    ``reader(strict=True)`` raises ``JournalUnreadable`` for a journal that is on
    disk and cannot be parsed; that is (None, why), never an empty list. The
    plain reader answers "no bets" for a damaged file, which put "Nothing
    staked" on the page over bets that were open."""
    from scripts.betting.bet_journal import JournalUnreadable

    try:
        return reader(strict=True), ""
    except JournalUnreadable as e:
        said = str(e)
        detail = said[said.find("(") + 1 : said.rfind(")")] if "(" in said and ")" in said else said
        return None, f"the bet journal could not be read ({detail})"


def open_bets_summary(payload: dict) -> dict:
    bets = payload.get("bets") or []
    return {
        "count": payload.get("count", len(bets)),
        "total_stake": payload.get("total_stake"),
        "total_to_win": payload.get("total_to_win"),
        "early_count": payload.get("early_count"),
        "bets": [
            {k: b.get(k) for k in ("match", "market", "selection", "odds", "stake", "to_win", "kickoff_at", "early")}
            for b in bets
        ],
        "candidates": len(payload.get("candidates") or []),
    }


def next_kickoff(fixtures: list[dict], now: datetime | None = None) -> dict | None:
    now = now or datetime.now(UTC)
    for f in fixtures:
        ko = _parse_iso(f.get("kickoff_utc"))
        if ko is not None and ko > now:
            return {"match": f["match"], "slug": f["slug"], "kickoff_utc": f["kickoff_utc"]}
    return None
