"""The risk gates are checked after every settlement that settled something.

Until 2026-12-05 the check sat behind a "live vs backtest" report whose
``run()`` returned None: ``recon.get(...)`` raised, the except logged
"Post-settlement analysis failed" and the gates were never reached. A drawdown
that pauses betting was announced by nobody.
"""

from __future__ import annotations

import logging

import pytest

import scripts.pipeline.scheduler as scheduler


@pytest.fixture
def cards(monkeypatch):
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(scheduler, "send_notification", lambda message, title="": sent.append((title, message)))
    return sent


def _gates(monkeypatch, verdict):
    import scripts.betting.risk_controls as rc

    def check_risk_gates(*args, **kwargs):
        if isinstance(verdict, Exception):
            raise verdict
        return verdict

    monkeypatch.setattr(rc, "check_risk_gates", check_risk_gates)


def test_a_gate_that_pauses_betting_is_announced(monkeypatch, cards, caplog):
    _gates(monkeypatch, {"allow_betting": False, "reason": "drawdown 21% from peak"})
    with caplog.at_level(logging.WARNING):
        out = scheduler._post_settlement_risk_check()
    assert out["allow_betting"] is False
    assert cards == [("RISK CONTROL: Betting Paused", "Post-settlement risk check: drawdown 21% from peak")]
    assert "drawdown 21% from peak" in caplog.text


def test_open_gates_send_nothing(monkeypatch, cards):
    _gates(monkeypatch, {"allow_betting": True, "reason": ""})
    assert scheduler._post_settlement_risk_check()["allow_betting"] is True
    assert cards == []


def test_a_check_that_cannot_run_says_so_and_does_not_stop_the_settlement(monkeypatch, cards, caplog):
    _gates(monkeypatch, RuntimeError("journal unreadable"))
    with caplog.at_level(logging.ERROR):
        assert scheduler._post_settlement_risk_check() == {}
    assert "Post-settlement risk check failed: journal unreadable" in caplog.text
    assert cards == []


@pytest.mark.parametrize("settled, checked", [(1, 1), (0, 0)])
def test_the_settlement_job_reaches_the_check_when_it_settled_something(monkeypatch, settled, checked):
    import ml.correction_layer as correction_layer
    import scripts.betting.auto_settle as auto_settle
    import scripts.betting.bet_journal as bet_journal
    import scripts.prediction.component_ledger as component_ledger

    class _Layer:
        active = False

        def load(self):
            return None

    calls: list[str] = []
    monkeypatch.setattr(scheduler, "_maybe_proof_of_edge", lambda: None)
    monkeypatch.setattr(scheduler, "is_match_day", lambda *a, **k: True)
    monkeypatch.setattr(scheduler, "_post_settlement_wrap", lambda result: None)
    monkeypatch.setattr(scheduler, "run_post_matchday_ingest", lambda: {})
    monkeypatch.setattr(scheduler, "_post_settlement_risk_check", lambda: calls.append("risk") or {})
    monkeypatch.setattr(component_ledger, "run", lambda: {})
    monkeypatch.setattr(correction_layer, "CorrectionLayer", _Layer)
    monkeypatch.setattr(bet_journal, "get_pending_bets", lambda *a, **k: [])
    monkeypatch.setattr(bet_journal, "get_journal_stats", lambda *a, **k: {"current_streak": 1})
    monkeypatch.setattr(
        auto_settle, "run", lambda days_from=3: {"settlement": {"settled": settled, "profit": 5.97}, "alerts": []}
    )

    assert scheduler.run_settle() is True
    assert len(calls) == checked
