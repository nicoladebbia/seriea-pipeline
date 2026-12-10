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
    (title, message), = cards
    assert title == "RISK CONTROL: Betting Paused"
    assert message.startswith("Post-settlement risk check: drawdown 21% from peak\n\n")
    assert "Real stakes are off; selections go on paper." in message and "config/bankroll.yaml" in message
    assert "drawdown 21% from peak" in caplog.text


def test_open_gates_send_nothing(monkeypatch, cards):
    _gates(monkeypatch, {"allow_betting": True, "reason": ""})
    assert scheduler._post_settlement_risk_check()["allow_betting"] is True
    assert cards == []


CUT = {"allow_betting": True, "reduce_stakes": True, "stake_multiplier": 0.5, "reason": "Drawdown 15.4% approaching limit 25.0%."}
FULL = {"allow_betting": True, "reduce_stakes": False, "stake_multiplier": 1.0, "reason": "All checks passed"}
PAUSED = {"allow_betting": False, "reduce_stakes": True, "stake_multiplier": 0.0, "reason": "Drawdown 26.9% exceeds limit 25.0%."}


def test_a_change_of_the_stake_level_is_announced_once(monkeypatch, cards):
    """A cut halves the money on the next slip and its end doubles it: the
    same reason the promotion gate announces its flips. Compared with the
    verdict of the last check, so a level that stands sends nothing."""
    _gates(monkeypatch, CUT)
    scheduler._post_settlement_risk_check(previous=FULL)
    assert cards == [("RISK CONTROL: Stakes x0.5",
                      "Stakes are at x0.5 of the usual size (were x1): Drawdown 15.4% approaching limit 25.0%.")]

    cards.clear()
    scheduler._post_settlement_risk_check(previous=CUT)
    assert cards == [], "the same level as last time"

    _gates(monkeypatch, FULL)
    scheduler._post_settlement_risk_check(previous=CUT)
    assert cards == [("RISK CONTROL: Stakes back to full", "Stakes are at x1 of the usual size (were x0.5): All checks passed")]

    cards.clear()
    scheduler._post_settlement_risk_check(previous=PAUSED)
    assert [title for title, _ in cards] == ["RISK CONTROL: Stakes back to full"], "a pause that lifted"


def test_a_cut_found_with_no_earlier_verdict_on_file_is_announced(monkeypatch, cards):
    _gates(monkeypatch, CUT)
    scheduler._post_settlement_risk_check()
    assert [title for title, _ in cards] == ["RISK CONTROL: Stakes x0.5"]
    cards.clear()
    _gates(monkeypatch, FULL)
    scheduler._post_settlement_risk_check()
    assert cards == [], "full stakes with nothing on file is the ordinary state"


def test_a_pause_is_announced_when_it_begins_not_at_every_settlement(monkeypatch, cards, caplog):
    """Bets already open go on settling during a pause, and each of them sent
    the same card again."""
    _gates(monkeypatch, PAUSED)
    scheduler._post_settlement_risk_check(previous=CUT)
    assert [title for title, _ in cards] == ["RISK CONTROL: Betting Paused"]

    cards.clear()
    with caplog.at_level(logging.WARNING):
        scheduler._post_settlement_risk_check(previous=PAUSED)
    assert cards == [] and "Drawdown 26.9% exceeds limit" in caplog.text, "still in the log, no second card"


OU_STOPPED = {**FULL, "checks": {"market_health": {"killed": {"O/U": "O/U (12 bets, -23.4% ROI)"}}}}


def test_a_stopped_market_family_is_announced_and_so_is_its_return(monkeypatch, cards):
    """A family's own stop moves no stake level: O/U (the one family that
    bets) lost its real stakes with no card, and "betting allowed" on the page."""
    _gates(monkeypatch, OU_STOPPED)
    kept = scheduler._risk_verdict_to_keep(scheduler._post_settlement_risk_check(previous=FULL))
    (title, message), = cards
    assert title == "RISK CONTROL: O/U stopped"
    assert message.startswith("Real stakes are off on O/U (12 bets, -23.4% ROI): its selections go on paper")
    assert kept["stopped"] == {"O/U": "O/U (12 bets, -23.4% ROI)"}

    cards.clear()
    scheduler._post_settlement_risk_check(previous=kept)
    assert cards == [], "a stop that stands"

    _gates(monkeypatch, FULL)
    scheduler._post_settlement_risk_check(previous=kept)
    assert cards == [("RISK CONTROL: O/U back on",
                      "O/U is back on real stakes (it was stopped: O/U (12 bets, -23.4% ROI)).")]


def test_a_stop_found_with_no_earlier_verdict_on_file_is_announced(monkeypatch, cards):
    _gates(monkeypatch, OU_STOPPED)
    scheduler._post_settlement_risk_check()
    assert [title for title, _ in cards] == ["RISK CONTROL: O/U stopped"]


def test_a_journal_that_cannot_be_read_is_announced_as_the_pause_it_is(monkeypatch, cards):
    """The engine reads the gates through read_gates: an unreadable journal is
    real stakes off there. This check asked check_risk_gates, got the raise,
    and said nothing."""
    _gates(monkeypatch, ValueError("Expecting value: line 1 column 1 (char 0)"))
    out = scheduler._post_settlement_risk_check(previous=FULL)
    assert out["allow_betting"] is False and out["unreadable"] is True
    (title, message), = cards
    assert title == "RISK CONTROL: Betting Paused"
    assert "risk gates unreadable (ValueError: Expecting value" in message


def test_the_marker_keeps_the_verdict_the_next_check_compares_with(monkeypatch, cards, tmp_path):
    import json

    import scripts.betting.bet_journal as bet_journal

    monkeypatch.setattr(scheduler, "_RISK_CHECK_MARKER", tmp_path / "risk_check_state.json")
    monkeypatch.setattr(bet_journal, "get_journal_stats", lambda *a, **k: {"current_streak": 0})
    stamps = iter(["2026-12-05T21:40:00+00:00", "2026-12-06T21:40:00+00:00", "2026-12-07T21:40:00+00:00"])
    monkeypatch.setattr(scheduler, "_newest_settlement", lambda: next(stamps))

    _gates(monkeypatch, CUT)
    assert scheduler._after_a_new_settlement() is True
    marker = json.loads((tmp_path / "risk_check_state.json").read_text())
    assert marker["verdict"] == {"allow_betting": True, "reduce_stakes": True, "stake_multiplier": 0.5, "stopped": {}}
    assert [title for title, _ in cards] == ["RISK CONTROL: Stakes x0.5"]

    assert scheduler._after_a_new_settlement() is True          # a second settlement, the same level
    assert len(cards) == 1

    _gates(monkeypatch, RuntimeError("journal unreadable"))     # a check that cannot run keeps the last verdict
    assert scheduler._after_a_new_settlement() is True
    assert json.loads((tmp_path / "risk_check_state.json").read_text())["verdict"]["stake_multiplier"] == 0.5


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
    import scripts.betting.auto_settle as auto_settle
    import scripts.betting.bet_journal as bet_journal
    import scripts.prediction.component_ledger as component_ledger

    state = {"newest": "", "settled": 0, "risk": 0, "match_day": True, "streak": 1, "streak_cards": [], "ingests": 0}
    monkeypatch.setattr(scheduler, "_RISK_CHECK_MARKER", tmp_path / "risk_check_state.json")
    monkeypatch.setattr(scheduler, "_newest_settlement", lambda: state["newest"])
    monkeypatch.setattr(scheduler, "_maybe_proof_of_edge", lambda: None)
    monkeypatch.setattr(scheduler, "is_match_day", lambda *a, **k: state["match_day"])
    monkeypatch.setattr(scheduler, "_post_settlement_wrap", lambda result: None)
    monkeypatch.setattr(scheduler, "run_post_matchday_ingest",
                        lambda: state.__setitem__("ingests", state["ingests"] + 1) or {})
    monkeypatch.setattr(scheduler, "_post_settlement_risk_check",
                        lambda previous=None: state.__setitem__("risk", state["risk"] + 1) or {})
    monkeypatch.setattr(component_ledger, "run", lambda: {})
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

    # and on a day with no match and nothing pending
    state.update(match_day=False, newest="2026-12-06T10:00:00+00:00")
    assert scheduler.run_settle() is True
    assert state["risk"] == 2


def test_the_settlement_tick_is_whole_on_a_day_with_no_match_and_nothing_pending(settle_job, monkeypatch):
    """The job returned before its ingest and the follow on such a day, and the
    branch was never taken: twelve superseded rows of last spring counted as
    pending bets. Everything keyed on "the settlement job's next tick" (a
    released model or a change under features/ followed within five minutes,
    also in a calendar break; a paper pick graded when its stats land the day
    after) held only while those rows stayed in the journal."""
    import scripts.betting.auto_settle as auto_settle

    state = settle_job
    settles = []
    monkeypatch.setattr(
        auto_settle, "run",
        lambda days_from=3: settles.append(days_from) or {"settlement": {"settled": 0, "profit": 0.0}, "alerts": []},
    )
    state.update(match_day=False)  # the fixture's journal holds no pending bet
    assert scheduler.run_settle() is True
    assert settles == [3], "a paper pick waiting for its player stats is graded on a day with no match too"
    assert state["ingests"] == 1, "the ingest and the follow did not run"


def test_the_newest_settlement_is_read_from_the_journal_in_utc(monkeypatch):
    import scripts.betting.bet_journal as bet_journal

    monkeypatch.setattr(bet_journal, "get_settled_bets", lambda *a, **k: [
        {"settled_at": "2026-12-04T23:10:00+00:00"}, {"settled_at": None}, {"settled_at": "2026-12-05T22:40:00+01:00"},
    ])
    assert scheduler._newest_settlement() == "2026-12-05T21:40:00+00:00"
    monkeypatch.setattr(bet_journal, "get_settled_bets", lambda *a, **k: [])
    assert scheduler._newest_settlement() == ""
