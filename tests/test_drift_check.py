"""The drift check reads the record of the models actually betting.

Until 2026-12-05 it read the last 50 settled bets whoever placed them, against
a typed-in backtest baseline (ROI 12.7%) and a rule that called a positive
price-vs-close "variance on intact edge". With the incumbents on paper the real
journal takes no bet, so the health check carried "Rolling ROI -6.5% ... intact
edge" about models retired in September, and nothing could ever clear it.
"""
from __future__ import annotations

import inspect

import pytest

import scripts.betting.auto_settle as auto_settle
import scripts.betting.bet_journal as bet_journal

LIVE = "2026-12-05T00:00:00+00:00"


def _bet(i, placed, status="lost", stake=10.0, odds=2.0, **extra):
    profit = stake * (odds - 1) if status == "won" else -stake if status == "lost" else 0.0
    return {"market": "O/U 2.5", "selection": "Over 2.5", "status": status, "stake": stake, "odds": odds,
            "profit": profit, "placed_at": placed, "settled_at": f"{placed[:10]}T23:{i % 60:02d}:00+00:00", **extra}


@pytest.fixture
def journal(monkeypatch):
    bets: list[dict] = []
    monkeypatch.setattr(bet_journal, "get_settled_bets", lambda journal_path=None: list(bets))
    monkeypatch.setattr(auto_settle, "_go_live", lambda: LIVE)
    return bets


def test_bets_of_the_retired_models_are_not_the_record(journal):
    """Fifty September losers and nothing since go-live: no record, no alert."""
    journal.extend(_bet(i, "2026-09-10T12:00:00+00:00") for i in range(50))
    rolling = auto_settle.compute_rolling_metrics()
    assert rolling["n_bets"] == 0 and rolling["since"] == LIVE
    alerts = auto_settle.check_performance_drift(rolling)
    assert [a["level"] for a in alerts] == ["INFO"]
    assert "Only 0 settled bets since go-live (2026-12-05)" in alerts[0]["message"]


def test_an_undated_bet_is_left_out_and_a_naive_stamp_is_read_as_utc(journal):
    journal.append(_bet(0, "2026-12-06T10:00:00+00:00") | {"placed_at": None})
    journal.append(_bet(1, "2026-12-06T10:00:00"))            # naive = UTC, the writers' convention
    journal.append(_bet(2, "2026-12-04T23:59:59"))            # the evening before go-live
    assert auto_settle.compute_rolling_metrics()["n_bets"] == 1


def test_a_losing_record_inside_noise_is_a_warning_with_its_z(journal):
    # 11 won at 2.0, 14 lost: ROI -12%, far from significant
    journal.extend(_bet(i, "2026-12-10T12:00:00+00:00", "won" if i < 11 else "lost") for i in range(25))
    rolling = auto_settle.compute_rolling_metrics()
    assert rolling["roi_pct"] == pytest.approx(-12.0) and -1.0 < rolling["roi_z"] < 0
    (roi,) = [a for a in auto_settle.check_performance_drift(rolling) if a["metric"] == "roi"]
    assert roi["level"] == "WARNING"
    assert "below break-even, inside noise" in roi["message"] and "since go-live (2026-12-05)" in roi["message"]
    assert "intact edge" not in roi["message"] and "baseline" not in roi["message"]


def test_a_losing_record_outside_noise_is_critical(journal):
    journal.extend(_bet(i, "2026-12-10T12:00:00+00:00", "won" if i < 6 else "lost") for i in range(40))
    rolling = auto_settle.compute_rolling_metrics()
    assert rolling["roi_z"] <= auto_settle.DRIFT_Z_CRITICAL
    (roi,) = [a for a in auto_settle.check_performance_drift(rolling) if a["metric"] == "roi"]
    assert roi["level"] == "CRITICAL" and "outside noise" in roi["message"]


def test_a_positive_price_against_the_close_never_softens_a_negative_record(journal):
    """The old rule: negative ROI + positive CLV = "variance on intact edge".
    clv_pct is our best-of-N price against one book's close: on the live
    journal it was positive on 86 of 86 bets, a property of price shopping."""
    journal.extend(_bet(i, "2026-12-10T12:00:00+00:00", "won" if i < 6 else "lost", clv_pct=3.2)
                   for i in range(40))
    alerts = auto_settle.check_performance_drift(auto_settle.compute_rolling_metrics())
    levels = {a["metric"]: a["level"] for a in alerts}
    assert levels["roi"] == "CRITICAL" and levels["clv"] == "INFO"
    (clv,) = [a for a in alerts if a["metric"] == "clv"]
    assert "not evidence of edge" in clv["message"] and "no same-book closing prices" in clv["message"]


def test_a_price_that_lost_to_the_close_is_a_warning_and_movement_is_named(journal):
    journal.extend(_bet(i, "2026-12-10T12:00:00+00:00", "won" if i % 2 else "lost", clv_pct=-1.5,
                        clv_move_pct=-0.8) for i in range(30))
    rolling = auto_settle.compute_rolling_metrics()
    assert rolling["avg_clv_move"] == pytest.approx(-0.8) and rolling["n_clv_move"] == 30
    (clv,) = [a for a in auto_settle.check_performance_drift(rolling) if a["metric"] == "clv"]
    assert clv["level"] == "WARNING" and "moved -0.80pp on 30 same-book bets" in clv["message"]


def test_a_winning_record_is_information_not_a_baseline_comparison(journal):
    journal.extend(_bet(i, "2026-12-10T12:00:00+00:00", "won" if i < 15 else "lost") for i in range(25))
    (roi,) = [a for a in auto_settle.check_performance_drift(auto_settle.compute_rolling_metrics())
              if a["metric"] == "roi"]
    assert roi["level"] == "INFO" and roi["actual"] == pytest.approx(20.0)


def test_no_typed_in_performance_baseline_is_left_in_the_module():
    code = "\n".join(line for line in inspect.getsource(auto_settle).splitlines()
                     if not line.lstrip().startswith("#"))          # the comment that tells the story may name them
    for stale in ("BASELINE_ROI", "BASELINE_ACCURACY", "12.7", "53.8", "expected ~46%", "intact edge"):
        assert stale not in code, stale
