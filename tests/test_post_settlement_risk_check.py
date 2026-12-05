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


@pytest.fixture
def settle_job(monkeypatch, tmp_path):
    """run_settle with everything around the after-settlement step stubbed: the
    journal's newest settlement stamp is ``state["newest"]``, this run's own
    count is ``state["settled"]``, the marker lives in tmp."""
    import ml.correction_layer as correction_layer
    import scripts.betting.auto_settle as auto_settle
    import scripts.betting.bet_journal as bet_journal
    import scripts.prediction.component_ledger as component_ledger

    class _Layer:
        active = False

        def load(self):
            return None

    state = {"newest": "", "settled": 0, "risk": 0, "match_day": True, "streak": 1, "streak_cards": []}
    monkeypatch.setattr(scheduler, "_RISK_CHECK_MARKER", tmp_path / "risk_check_state.json")
    monkeypatch.setattr(scheduler, "_newest_settlement", lambda: state["newest"])
    monkeypatch.setattr(scheduler, "_maybe_proof_of_edge", lambda: None)
    monkeypatch.setattr(scheduler, "is_match_day", lambda *a, **k: state["match_day"])
    monkeypatch.setattr(scheduler, "_post_settlement_wrap", lambda result: None)
    monkeypatch.setattr(scheduler, "run_post_matchday_ingest", lambda: {})
    monkeypatch.setattr(scheduler, "_post_settlement_risk_check", lambda: state.__setitem__("risk", state["risk"] + 1) or {})
    monkeypatch.setattr(component_ledger, "run", lambda: {})
    monkeypatch.setattr(correction_layer, "CorrectionLayer", _Layer)
    monkeypatch.setattr(bet_journal, "get_pending_bets", lambda *a, **k: [])
    monkeypatch.setattr(bet_journal, "get_journal_stats", lambda *a, **k: {"current_streak": state["streak"]})
    monkeypatch.setattr("scripts.pipeline.notify.notify_loss_streak",
                        lambda n, **k: state["streak_cards"].append(n))
    monkeypatch.setattr(
        auto_settle, "run",
        lambda days_from=3: {"settlement": {"settled": state["settled"], "profit": 5.97}, "alerts": []},
    )
    return state


def test_the_settlement_job_checks_the_gates_once_per_settlement_in_the_journal(settle_job):
    state = settle_job
    assert scheduler.run_settle() is True and state["risk"] == 0  # nothing settled, ever

    state.update(settled=1, newest="2026-12-05T21:40:00+00:00")  # this run settled one
    assert scheduler.run_settle() is True and state["risk"] == 1

    state["settled"] = 0  # the next ticks settle nothing and the journal has nothing new
    assert scheduler.run_settle() is True and scheduler.run_settle() is True
    assert state["risk"] == 1


def test_a_settlement_made_by_another_path_is_checked_too(settle_job):
    """The dashboard's button (pressed by an open betting page a minute after
    the whistle) settles the same journal. This job then settles nothing: until
    2026-12-05 that meant no risk check and no loss-streak card for that bet."""
    state = settle_job
    state.update(settled=0, newest="2026-12-05T21:40:00+00:00", streak=-5)
    assert scheduler.run_settle() is True
    assert state["risk"] == 1 and state["streak_cards"] == [5]
    assert scheduler.run_settle() is True
    assert state["risk"] == 1 and state["streak_cards"] == [5]  # once per settlement

    # and on a day with no match and nothing pending, where the job stops early
    state.update(match_day=False, newest="2026-12-06T10:00:00+00:00")
    assert scheduler.run_settle() is True
    assert state["risk"] == 2


def test_the_newest_settlement_is_read_from_the_journal_in_utc(monkeypatch):
    import scripts.betting.bet_journal as bet_journal

    monkeypatch.setattr(bet_journal, "get_settled_bets", lambda *a, **k: [
        {"settled_at": "2026-12-04T23:10:00+00:00"}, {"settled_at": None}, {"settled_at": "2026-12-05T22:40:00+01:00"},
    ])
    assert scheduler._newest_settlement() == "2026-12-05T21:40:00+00:00"
    monkeypatch.setattr(bet_journal, "get_settled_bets", lambda *a, **k: [])
    assert scheduler._newest_settlement() == ""
