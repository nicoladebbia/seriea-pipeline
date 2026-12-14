"""Money (``/money``): what is staked, what may stake real money, the record.

Replaces /betting, /open-bets, /analytics and /track-record as one page
(docs/redesign/architecture.md, "Money"). ``/api/money`` composes the readers
those pages already use and decides nothing:

- money_state: ``web.today.money_state`` over ``advisor._bet_markets_verdict``
  (the promotion gate AND the risk gates through ``money_verdict``), the parts
  Today's sentence is built from, so the two pages say the same thing.
- stake_level: the ONE stake level. ``applied`` is the verdict's own
  ``stake_level`` of a line that stakes real money (ladder x risk cut, the
  multiplier ``_bet_markets_verdict`` computes); with no real line it is None
  and ``would_be`` says what a real stake would carry, factor by factor
  (ladder from the promotion state, cut from ``risk_controls.money_verdict``).
- open_bets: ``_open_bets_payload`` (the real journal's pending rows with the
  arithmetic that put each there).
- bankroll: the ledger's bankroll block, the risk limits the gates read
  (``risk_controls._limits``) and the drawdown gate's own message.
- curve / history: the ledger's history view (``ledger.get_history_view``),
  the bankroll after each settled bet in the order the ledger settled them.
- record / clv: ``ledger.get_metrics()``: ROI with its standard error, the
  market table, closing-line value with how many closes name a source.
- lines / paper_markets: the promotion state as ``/api/market-record`` serves
  it. The 1X2 paper markets (``h2h``, ``h2h_h1``) are left out: the 1X2 is
  display-only and never appears on Money.
- model_record: ``/api/track-record`` without its 1X2 rows.
- paper_board: ``priced_rows.board`` (every row the pick engine priced at T-30,
  graded: the player rows open now, each market's graded rows and policy
  returns beside its paper record against the bar), counted from the table at
  this request with the promotion state read above. No 1X2 market.

A GET writes nothing: the risk gates are the file the engine last wrote
(``today.read_gate_file``), never re-taken (``read_gates`` rewrites
``risk_state.json``).

The blueprint is bound to the app module that registers it (``bind``), so it
never imports ``web.app`` itself: the dashboard runs that file as ``__main__``
and a second import would load a second copy of it.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from types import ModuleType
from typing import Any

from flask import Blueprint, jsonify, render_template

from web import today

log = logging.getLogger(__name__)

bp = Blueprint("money_page", __name__)
_app: ModuleType | None = None

BET_MARKETS = ("O/U 1.5", "O/U 2.5")  # the only markets the engine bets (Over side)
ONE_X_TWO_MARKETS = ("h2h", "h2h_h1")  # 1X2 paper markets: display-only, never on Money
ONE_X_TWO_TRACK = ("1X2", "Double Chance")  # the 1X2 model's own rows in the model record
HISTORY_FIELDS = (
    "id",
    "date",
    "match",
    "league",
    "market",
    "selection",
    "odds",
    "stake",
    "status",
    "profit",
    "result",
    "closing_odds",
    "clv_pct",
    "closing_source",
    "match_kickoff_at",
    "settled_at",
)


def bind(app_module: ModuleType) -> Blueprint:
    """Hand the blueprint the module that holds the readers and return it."""
    global _app
    _app = app_module
    return bp


def _W() -> ModuleType:
    if _app is None:
        raise RuntimeError("money_page.bind(app module) was not called")
    return _app


# ---------------------------------------------------------------------------
# Parts (pure: tested on their own)
# ---------------------------------------------------------------------------


def stake_level(verdict_rows: list[dict] | dict, incumbents: list[dict], gates: dict) -> dict:
    """The one stake level, with its two factors named.

    ``applied``: the stake level of the lines that stake real money now, read
    from the verdict (None when no line is real: nothing is staked, so no level
    is being applied). ``would_be``: ladder x cut per bet line, what a real stake
    would carry; the same multiplication ``_bet_markets_verdict`` makes."""
    from scripts.betting.risk_controls import money_verdict

    rows = verdict_rows if isinstance(verdict_rows, list) else []
    real = {str(r.get("market")): r for r in rows if r.get("money") == "real"}
    lines = []
    for inc in incumbents:
        market = str(inc.get("market") or "")
        label = f"{market} {inc.get('side') or 'Over'}".strip()
        ladder = inc.get("stake_scale")
        _ok, cut, cut_why = money_verdict(gates, market)
        lines.append(
            {
                "market": label,
                "label": f"{inc.get('side') or 'Over'} {market.split()[-1]}" if market else label,
                "ladder": ladder,
                "ladder_why": inc.get("stake_reason") or None,
                "cut": cut,
                "cut_why": cut_why or None,
                "would_be": round(float(ladder) * cut, 4) if ladder is not None else None,
                "applied": (real.get(label) or {}).get("stake_level"),
                "money": "real" if label in real else "paper",
            }
        )
    applied = [ln["applied"] for ln in lines if ln["applied"] is not None]
    would = {ln["would_be"] for ln in lines if ln["would_be"] is not None}
    return {
        "applied": applied[0] if len(set(applied)) == 1 else None,
        "applies_to": [ln["label"] for ln in lines if ln["applied"] is not None],
        "would_be": would.pop() if len(would) == 1 else None,
        "lines": lines,
    }


def bankroll_view(metrics: dict, limits: dict, gates: dict) -> dict:
    """The ledger's bankroll beside the limits the gates hold it to. The
    thresholds are the yaml's percentages applied to the ledger's peak and
    starting balance, the way ``check_drawdown`` / ``check_bankroll_floor``
    read them."""
    b = (metrics or {}).get("bankroll") or {}
    peak, initial = b.get("peak"), b.get("initial")
    pause_pct, warn_pct = limits.get("max_drawdown_pct"), limits.get("warning_drawdown_pct")
    floor_pct = limits.get("min_bankroll_pct")

    def below_peak(pct: Any) -> float | None:
        return round(float(peak) * (1 - float(pct) / 100), 2) if peak is not None and pct is not None else None

    dd = ((gates or {}).get("checks") or {}).get("drawdown") or {}
    return {
        "current": b.get("current"),
        "initial": initial,
        "peak": peak,
        "lowest": b.get("lowest"),
        "drawdown_pct": b.get("drawdown_pct"),
        "max_drawdown_pct": b.get("max_drawdown_pct"),
        "growth_pct": b.get("bankroll_growth_pct"),
        "pending_stakes": b.get("pending_stakes"),
        "pending_n": b.get("pending_n"),
        "warn_drawdown_pct": warn_pct,
        "pause_drawdown_pct": pause_pct,
        "warn_at": below_peak(warn_pct),
        "pause_at": below_peak(pause_pct),
        "floor_pct": floor_pct,
        "floor_at": round(float(initial) * float(floor_pct) / 100, 2)
        if initial is not None and floor_pct is not None
        else None,
        "stress_multiplier": limits.get("stress_stake_multiplier"),
        "gate_status": dd.get("status"),
        "gate_message": dd.get("message"),
    }


def curve(history: list[dict], initial: float | None) -> list[dict]:
    """The bankroll after each settled bet, in the ledger's own order (the
    history view is settled_at order, the order ``get_peak`` and the drawdown
    gate walk), so the curve's highest point IS the peak the page names. A
    void is in it at zero profit."""
    if initial is None:
        return []
    out, bal = [], float(initial)
    for b in history:
        bal += float(b.get("profit") or 0)
        out.append(
            {
                "date": b.get("date"),
                "balance": round(bal, 2),
                "profit": b.get("profit"),
                "match": b.get("match"),
                "selection": b.get("selection"),
                "status": b.get("status"),
            }
        )
    return out


def record_view(metrics: dict) -> dict:
    """ROI with its standard error, the record and the table by market (every
    market of the record, so its rows add up to the total; the page opens on
    the bet markets)."""
    roi, rec = (metrics or {}).get("roi") or {}, (metrics or {}).get("record") or {}
    n = roi.get("all_time_n") or 0
    by_market = [
        {"market": k, "bet_market": k in BET_MARKETS, **v}
        for k, v in sorted(
            (roi.get("by_market") or {}).items(),
            key=lambda kv: (kv[0] not in BET_MARKETS, kv[0] if kv[0] in BET_MARKETS else "", -kv[1].get("n", 0)),
        )
    ]
    return {
        "n": n,
        "roi_pct": roi.get("all_time_pct") if n else None,
        "roi_se_pp": roi.get("all_time_se_pp") if n else None,
        "staked": roi.get("all_time_staked"),
        "profit": roi.get("all_time_profit"),
        "rolling_pct": roi.get("rolling_pct") if roi.get("rolling_n") else None,
        "rolling_n": roi.get("rolling_n"),
        "won": rec.get("won"),
        "lost": rec.get("lost"),
        "push": rec.get("push"),
        "voided": rec.get("voided"),
        "by_market": by_market,
        "by_league": (roi.get("by_league") or {}),
        "last_7_days": ((metrics or {}).get("periods") or {}).get("last_7_days"),
    }


def clv_view(metrics: dict) -> dict:
    c = (metrics or {}).get("clv") or {}
    n = c.get("n") or 0
    return {
        "n": n,
        "avg_pct": c.get("avg_pct") if n else None,
        "se_pp": c.get("se_pp") if n else None,
        "positive_n": c.get("positive_n"),
        "negative_n": c.get("negative_n"),
        "sourced_n": c.get("sourced_n"),
        "by_market": {
            k: {"n": v.get("n"), "avg_pct": v.get("avg_pct") if v.get("n") else None}
            for k, v in (c.get("by_market") or {}).items()
            if k in BET_MARKETS
        },
    }


def paper_markets(markets: list[dict]) -> tuple[list[dict], int]:
    """The promotion state's paper markets, without the 1X2 ones."""
    kept = [m for m in markets if m.get("key") not in ONE_X_TWO_MARKETS]
    return kept, len(markets) - len(kept)


def model_record(track: dict | None) -> dict:
    t = track or {}
    rows = [{k: v for k, v in m.items() if k != "matches"} for m in t.get("markets") or []]
    kept = [m for m in rows if m.get("market") not in ONE_X_TWO_TRACK]
    return {
        "markets": kept,
        "hidden_1x2": len(rows) - len(kept),
        "n_matches": t.get("n_matches"),
        "min_n": t.get("min_n"),
        "source": t.get("source"),
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


def paper_board(market_record: dict, now: datetime) -> tuple[dict | None, str | None]:
    """(board, problem). The board is ``priced_rows.board`` over the table on
    disk, with the promotion rows this request already holds (one reader of the
    state per request). A table that cannot be read is a board with ``problem``
    set and no rows, never an empty record."""
    from scripts.betting import priced_rows

    promo = {m["key"]: m for m in market_record.get("markets") or [] if isinstance(m, dict) and m.get("key")}
    try:
        board = priced_rows.board(now, promo_markets=promo, hide=ONE_X_TWO_MARKETS)
    except (OSError, ValueError, KeyError, TypeError) as e:
        log.error("The priced-row board could not be built: %s", e, exc_info=True)
        return None, f"the priced-row board could not be built ({type(e).__name__})"
    problem = f"the priced-row table could not be read ({board['problem']})" if board.get("problem") else None
    return board, problem


def _json_of(view) -> tuple[dict | None, str | None]:
    """A route's JSON (the route is the one reader of its file), or why not."""
    try:
        resp = view()
    except Exception as e:  # noqa: BLE001 - one block of the page, named on the page
        return None, f"{type(e).__name__}: {e}"
    status = 200
    if isinstance(resp, tuple):
        resp, status = resp[0], resp[1]
    data = resp.get_json(silent=True)
    if status != 200 or not isinstance(data, dict):
        return None, (data or {}).get("error") if isinstance(data, dict) else f"answered {status}"
    return data, None


@bp.route("/money")
def money_page():
    """Money: what is staked now, what may stake real money, the record."""
    return render_template("money.html", section="money")


@bp.route("/api/money")
def api_money():
    from scripts.betting.ledger import get_history_view, get_metrics
    from scripts.betting.risk_controls import _limits
    from web.advisor import _bet_markets_verdict

    W = _W()
    now = datetime.now(UTC)
    problems: dict[str, str] = {}

    gates, gates_problem = today.read_gate_file(W.BETTING_DIR / "risk_state.json")
    verdicts = _bet_markets_verdict(gates)  # gates handed in: the GET re-takes nothing
    dashboard = W._dashboard_payload()
    money = today.money_state(
        verdicts, gates, gates_problem, dashboard.get("odds_source") or "", dashboard.get("odds_fetched_at") or "", now
    )
    fixtures = today.fixture_rows(dashboard, {}, {}, W._match_slug)

    market_record, problem = _json_of(W.api_market_record)
    if problem:
        problems["market_record"] = f"the promotion state could not be read ({problem})"
    market_record = market_record or {}
    incumbents = market_record.get("incumbents") or []
    papers, hidden = paper_markets(market_record.get("markets") or [])

    try:
        # without the alerts: they re-take the risk gates (read_gates), which rewrites risk_state.json
        metrics = get_metrics(include_alerts=False)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.error("ledger.get_metrics() failed: %s", e)
        metrics = {}
    if not metrics:
        problems["ledger"] = "the ledger could not be computed: the bet journal may be unreadable"
    try:
        limits = _limits()
    except (OSError, ValueError, KeyError, TypeError) as e:
        limits, problems["limits"] = {}, f"the risk limits could not be read ({type(e).__name__})"
    try:
        history = get_history_view()
    except (OSError, ValueError) as e:
        history, problems["history"] = [], f"the bet journal could not be read ({type(e).__name__})"
    bank = bankroll_view(metrics, limits, gates)

    track, problem = _json_of(W.api_track_record)
    if problem:
        problems["model_record"] = f"the model record could not be built ({problem})"

    # null, with the reason, for a journal that cannot be read: what is on the
    # table is then not known, which is not "nothing"
    open_bets, problem = today.read_open_bets(W._open_bets_payload)
    if problem:
        problems["open_bets"] = problem

    board, problem = paper_board(market_record, now)
    if problem:
        problems["paper_board"] = problem

    return jsonify(
        {
            "generated_at": now.isoformat(),
            "tz": "Europe/Rome",
            "money_state": money,
            "stake_level": stake_level(verdicts, incumbents, gates),
            "next_kickoff": today.next_kickoff(fixtures, now),
            "open_bets": open_bets,
            "bankroll": bank,
            "curve": curve(history, bank.get("initial")),
            "record": record_view(metrics),
            "clv": clv_view(metrics),
            "lines": incumbents,
            "bars": {
                k: market_record.get(k)
                for k in (
                    "bar",
                    "full_stake_bar",
                    "demotion_bar",
                    "live_from",
                    "updated_at",
                    "promoted_kelly_scale",
                    "promoted_max_stake_pct",
                )
            },
            "paper_markets": papers,
            "paper_markets_hidden_1x2": hidden,
            "paper_board": board,
            "history": [
                {k: b.get(k) for k in HISTORY_FIELDS}
                for b in sorted(
                    history, key=lambda b: (str(b.get("date") or ""), str(b.get("settled_at") or "")), reverse=True
                )
            ],
            "model_record": model_record(track),
            "problems": problems,
            "status": W._status_verdict(),
            "computed_at": ((metrics.get("meta") or {}).get("computed_at")),
        }
    )
