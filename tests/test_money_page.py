"""/money and /api/money (docs/redesign/architecture.md, "Money").

The page is composed from the readers /betting, /open-bets, /analytics and
/track-record used. These tests hold it to them: one stake level, the same
number the verdict carries when a line stakes real money and no number shown
as applied while every line is on paper; the bankroll and the curve are the
ledger's; closing-line value says how many closes name a source; a missing
number is None, never 0; no 1X2 market or model row reaches the page; and a
GET re-takes no gate.
"""

from __future__ import annotations

import json

import pytest

import web.app as W
from web import money_page as M

GATES_CUT = {
    "allow_betting": True,
    "reduce_stakes": True,
    "stake_multiplier": 0.5,
    "stress_multiplier": 0.5,
    "reason": "Drawdown 18.7% approaching limit 25.0%. Stakes reduced by 50%.",
    "checks": {"drawdown": {"status": "WARNING", "message": "Drawdown 18.7% approaching limit 25.0%."}},
}


def _incumbent(market: str, real: bool, scale: float = 0.5) -> dict:
    return {
        "market": market,
        "side": "Over",
        "real_stakes": real,
        "real_stakes_reason": "real" if real else "paper: x",
        "stake_scale": scale,
        "stake_reason": "since go-live 0/30 settled",
        "real": {"n": 51, "z": 0.29},
    }


def _promotion_state(tmp_path, monkeypatch, incumbents: dict, markets: dict | None = None):
    from scripts.betting import market_promotion

    path = tmp_path / "market_promotion.json"
    path.write_text(json.dumps({"incumbents": incumbents, "markets": markets or {}}))
    monkeypatch.setattr(market_promotion, "STATE_PATH", path)


# ---------------------------------------------------------------------------
# One stake level
# ---------------------------------------------------------------------------


def test_the_applied_stake_level_is_the_verdicts_own_number(tmp_path, monkeypatch):
    from web.advisor import _bet_markets_verdict

    incs = {"ou_over_1_5": _incumbent("O/U 1.5", True), "ou_over_2_5": _incumbent("O/U 2.5", True)}
    _promotion_state(tmp_path, monkeypatch, incs)
    verdicts = _bet_markets_verdict(GATES_CUT)
    level = M.stake_level(verdicts, list(incs.values()), GATES_CUT)
    assert {v["stake_level"] for v in verdicts} == {0.25}
    assert level["applied"] == 0.25 and level["applies_to"] == ["Over 1.5", "Over 2.5"]
    line = level["lines"][0]
    assert (line["ladder"], line["cut"], line["would_be"]) == (0.5, 0.5, 0.25)
    assert "Drawdown" in line["cut_why"] and line["ladder_why"] == "since go-live 0/30 settled"


def test_no_stake_level_is_applied_while_every_line_is_on_paper(tmp_path, monkeypatch):
    """Audit I5: "Stake level 25%" beside two lines on paper. Nothing is staked,
    so nothing is applied; what a real stake would carry is said as such."""
    from web.advisor import _bet_markets_verdict

    incs = {"ou_over_1_5": _incumbent("O/U 1.5", False), "ou_over_2_5": _incumbent("O/U 2.5", False)}
    _promotion_state(tmp_path, monkeypatch, incs)
    level = M.stake_level(_bet_markets_verdict(GATES_CUT), list(incs.values()), GATES_CUT)
    assert level["applied"] is None and level["applies_to"] == []
    assert level["would_be"] == 0.25
    assert {ln["money"] for ln in level["lines"]} == {"paper"}


def test_a_pause_is_named_as_the_cut(tmp_path, monkeypatch):
    from web.advisor import _bet_markets_verdict

    incs = {"ou_over_1_5": _incumbent("O/U 1.5", True)}
    _promotion_state(tmp_path, monkeypatch, incs)
    paused = {"allow_betting": False, "reason": "drawdown 26% over the 25% limit", "stress_multiplier": 0.5}
    level = M.stake_level(_bet_markets_verdict(paused), list(incs.values()), paused)
    assert level["applied"] is None
    assert level["lines"][0]["cut_why"].startswith("risk pause")


# ---------------------------------------------------------------------------
# Bankroll, curve, record, closing prices
# ---------------------------------------------------------------------------


def test_the_thresholds_are_the_limits_applied_to_the_ledgers_peak():
    metrics = {
        "bankroll": {
            "current": 1019.19,
            "initial": 1000.0,
            "peak": 1253.62,
            "lowest": 946.08,
            "drawdown_pct": 18.7,
            "bankroll_growth_pct": 1.92,
        }
    }
    limits = {
        "max_drawdown_pct": 25.0,
        "warning_drawdown_pct": 15.0,
        "min_bankroll_pct": 50.0,
        "stress_stake_multiplier": 0.5,
    }
    b = M.bankroll_view(metrics, limits, GATES_CUT)
    assert b["pause_at"] == 940.21 and b["warn_at"] == 1065.58 and b["floor_at"] == 500.0
    assert b["gate_status"] == "WARNING" and b["gate_message"].startswith("Drawdown")
    # growth and ROI are different numbers, never one name
    assert b["growth_pct"] == 1.92 and "roi" not in json.dumps(b).lower()


def test_no_limits_on_file_is_no_threshold_not_zero():
    b = M.bankroll_view({"bankroll": {"current": 900.0, "initial": 1000.0, "peak": 1000.0}}, {}, {})
    assert b["pause_at"] is None and b["warn_at"] is None and b["floor_at"] is None


def test_the_curve_ends_on_the_ledgers_balance(ledger_in_tmp):
    from scripts.betting import ledger

    rows = {
        "a": {
            "bet_id": "a",
            "match": "Genoa vs Torino",
            "date": "2026-02-22",
            "market": "O/U 1.5",
            "selection": "Over 1.5",
            "odds": 1.4,
            "stake": 10.0,
            "status": "won",
            "profit": 4.0,
            "settled_at": "2026-02-22T22:00:00+00:00",
        },
        "b": {
            "bet_id": "b",
            "match": "Inter vs Milan",
            "date": "2026-03-08",
            "market": "O/U 2.5",
            "selection": "Over 2.5",
            "odds": 2.0,
            "stake": 10.0,
            "status": "lost",
            "profit": -10.0,
            "settled_at": "2026-03-08T22:00:00+00:00",
        },
        "c": {
            "bet_id": "c",
            "match": "Roma vs Lazio",
            "date": "2026-03-01",
            "market": "O/U 2.5",
            "selection": "Over 2.5",
            "odds": 1.9,
            "stake": 10.0,
            "status": "voided",
            "profit": 0.0,
            "settled_at": "2026-03-01T22:00:00+00:00",
        },
    }
    (ledger_in_tmp / "bet_journal.json").write_text(
        json.dumps({"metadata": {"initial_bankroll": 1000.0}, "bets": rows})
    )
    metrics = ledger.get_metrics()
    c = M.curve(ledger.get_history_view(), metrics["bankroll"]["initial"])
    assert [p["date"] for p in c] == ["2026-02-22", "2026-03-01", "2026-03-08"]  # the ledger's (settled) order
    assert c[-1]["balance"] == metrics["bankroll"]["current"] == 994.0
    # the curve's highest point is the peak the ledger names, so the chart and the number agree
    assert max([metrics["bankroll"]["initial"]] + [p["balance"] for p in c]) == metrics["bankroll"]["peak"] == 1004.0
    assert M.curve([], None) == []


def test_roi_carries_its_error_and_the_table_adds_up():
    metrics = {
        "roi": {
            "all_time_pct": 0.81,
            "all_time_se_pp": 10.2,
            "all_time_n": 3,
            "by_market": {
                "1X2": {"n": 1, "profit": -5.0},
                "O/U 2.5": {"n": 1, "profit": 2.0},
                "O/U 1.5": {"n": 1, "profit": 1.0},
            },
        },
        "record": {"won": 2, "lost": 1},
    }
    r = M.record_view(metrics)
    assert (r["roi_pct"], r["roi_se_pp"]) == (0.81, 10.2)
    assert [m["market"] for m in r["by_market"]][:2] == ["O/U 1.5", "O/U 2.5"]  # the bet markets first
    assert sum(m["n"] for m in r["by_market"]) == r["n"]
    assert M.record_view({})["roi_pct"] is None  # no bets: no ROI, never 0


def test_closing_prices_say_how_many_name_a_source():
    c = M.clv_view(
        {
            "clv": {
                "n": 174,
                "avg_pct": 4.95,
                "se_pp": 0.83,
                "sourced_n": 4,
                "by_market": {"O/U 1.5": {"n": 49, "avg_pct": 2.75}, "1X2": {"n": 20, "avg_pct": 1.0}},
            }
        }
    )
    assert c["sourced_n"] == 4 and c["n"] == 174
    assert set(c["by_market"]) == {"O/U 1.5"}  # no 1X2 on Money
    empty = M.clv_view({"clv": {"n": 0, "avg_pct": 0.0, "se_pp": 0.0}})
    assert empty["avg_pct"] is None and empty["se_pp"] is None


# ---------------------------------------------------------------------------
# No 1X2 on Money
# ---------------------------------------------------------------------------


def test_no_1x2_market_or_model_row_reaches_money():
    kept, hidden = M.paper_markets([{"key": "h2h"}, {"key": "h2h_h1"}, {"key": "totals"}, {"key": "player_shots"}])
    assert [m["key"] for m in kept] == ["totals", "player_shots"] and hidden == 2
    rec = M.model_record(
        {
            "markets": [
                {"market": "1X2", "matches": [1]},
                {"market": "Double Chance"},
                {"market": "BTTS (Poisson from xG)", "matches": [1, 2]},
            ]
        }
    )
    assert [m["market"] for m in rec["markets"]] == ["BTTS (Poisson from xG)"] and rec["hidden_1x2"] == 2
    assert "matches" not in rec["markets"][0]


# ---------------------------------------------------------------------------
# The route
# ---------------------------------------------------------------------------


def test_the_money_endpoint_composes_the_readers_and_writes_nothing(tmp_path, monkeypatch, ledger_in_tmp):
    from scripts.betting import risk_controls

    def no_retake(*a, **k):
        raise AssertionError("a GET of /api/money re-took the risk gates (which rewrites risk_state.json)")

    monkeypatch.setattr(risk_controls, "read_gates", no_retake)
    monkeypatch.setattr(risk_controls, "check_risk_gates", no_retake)
    _promotion_state(
        tmp_path,
        monkeypatch,
        {"ou_over_1_5": _incumbent("O/U 1.5", False)},
        {"h2h": {"status": "paper", "paper": {"n": 14}}, "totals": {"status": "paper", "paper": {"n": 37}}},
    )
    monkeypatch.setattr(
        W,
        "_dashboard_payload",
        lambda: {"matches": [], "odds_source": "football-data.co.uk", "odds_fetched_at": "2026-12-04T14:39:27+00:00"},
    )
    monkeypatch.setattr(W, "_open_bets_payload", lambda strict=False: {"count": 0, "bets": [], "candidates": []})
    monkeypatch.setattr(W, "_status_verdict", lambda: {"level": "ok", "headline": "All checks pass", "issues": []})
    monkeypatch.setattr(W, "api_track_record", lambda: W.jsonify({"markets": [{"market": "1X2", "n": 7}]}))
    (tmp_path / "risk_state.json").write_text(json.dumps(GATES_CUT))
    monkeypatch.setattr(W, "BETTING_DIR", tmp_path)
    (ledger_in_tmp / "bet_journal.json").write_text(json.dumps({"metadata": {"initial_bankroll": 1000.0}, "bets": {}}))
    before = (tmp_path / "risk_state.json").read_text()
    with W.app.test_client() as client:
        page = client.get("/money")
        d = client.get("/api/money").get_json()
    assert page.status_code == 200 and b'id="money"' in page.data
    assert (tmp_path / "risk_state.json").read_text() == before
    assert d["tz"] == "Europe/Rome" and d["problems"] == {}
    assert [m["key"] for m in d["paper_markets"]] == ["totals"] and d["paper_markets_hidden_1x2"] == 1
    assert d["model_record"]["markets"] == []
    assert d["stake_level"]["applied"] is None and d["stake_level"]["would_be"] == 0.25
    assert d["record"]["roi_pct"] is None and d["curve"] == [] and d["history"] == []
    assert {r["label"] for r in d["money_state"]["lines"]} == {"Over 1.5"}
    # no priced row on file yet: an empty board, not a problem and not a zero record
    board = d["paper_board"]
    assert (board["problem"], board["table"], board["open"], board["markets"]) == (None, None, [], [])


def test_a_journal_that_cannot_be_read_is_not_an_empty_table(tmp_path, monkeypatch, ledger_in_tmp):
    """Money said "Nothing on the table" for a damaged journal (the plain reader
    answers "no bets"). open_bets is null and the problem is named."""
    from scripts.betting import bet_journal

    path = ledger_in_tmp / "bet_journal.json"
    path.write_text('{"metadata": {"initial_bankroll": 1000.0}, "bets": {"a": {"status": "pen')
    monkeypatch.setattr(bet_journal, "JOURNAL_PATH", path)
    _promotion_state(tmp_path, monkeypatch, {"ou_over_1_5": _incumbent("O/U 1.5", False)})
    monkeypatch.setattr(W, "_dashboard_payload", lambda: {"matches": []})
    monkeypatch.setattr(W, "_status_verdict", lambda: {"level": "ok", "headline": "All checks pass", "issues": []})
    monkeypatch.setattr(W, "api_track_record", lambda: W.jsonify({"markets": []}))
    (tmp_path / "risk_state.json").write_text(json.dumps(GATES_CUT))
    monkeypatch.setattr(W, "BETTING_DIR", tmp_path)
    with W.app.test_client() as client:
        d = client.get("/api/money").get_json()
    assert d["open_bets"] is None
    assert d["problems"]["open_bets"].startswith("the bet journal could not be read")
    assert d["record"]["roi_pct"] is None, "the rest of the page is still built"


@pytest.mark.parametrize("route", ["/money"])
def test_the_page_uses_the_shell_and_marks_money(route):
    with W.app.test_client() as client:
        html = client.get(route).get_data(as_text=True)
    assert 'aria-current="page"' in html and "Money" in html
    for word in ("alert(", "confirm(", "prompt("):
        assert f"window.{word}" not in html and f" {word}" not in html.replace("N.confirm(", "")
