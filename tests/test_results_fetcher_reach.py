"""The scores API reaches 3 days back. A superseded bet (replaced by a later
slip, no stake) older than that can never resolve through the settler: 12 of
them from Feb–Apr re-warned "No result found" every 15-min cycle for five
months. Pending bets keep the warning — an orphaned REAL bet must stay loud."""
import logging

import scripts.data.results_fetcher as rf


def test_unreachable_superseded_bets_are_skipped_but_pending_ones_still_warn(monkeypatch, caplog, ledger_in_tmp):
    # ledger_in_tmp: the settler always ends in ledger.rebuild_caches(). The
    # two rf stubs below cover only its FALLBACK writers, so this test used to
    # rebuild the real bankroll.json / history.json from the real journal.
    import scripts.betting.bet_journal as bj
    old_sup = {"bet_id": "2026-03-20_X", "match": "Cagliari vs Napoli", "date": "2026-03-20", "market": "1X2",
               "selection": "1", "odds": 2.0, "stake": 0.0, "status": "superseded"}
    old_pending = {"bet_id": "2026-04-19_Y", "match": "Verona vs Milan", "date": "2026-04-19", "market": "O/U 1.5",
                   "selection": "Over 1.5", "odds": 1.3, "stake": 5.0, "status": "pending"}
    monkeypatch.setattr(bj, "get_pending_bets", lambda *a, **k: [old_sup, old_pending])
    monkeypatch.setattr(rf, "_load_history", lambda: [])
    monkeypatch.setattr(rf, "_save_history", lambda h: None)
    monkeypatch.setattr(rf, "_rebuild_bankroll_from_history", lambda: None)
    monkeypatch.setattr(rf, "_load_bankroll", lambda: {"current_balance": 1000.0, "peak_balance": 1000.0, "lowest_balance": 1000.0})
    with caplog.at_level(logging.DEBUG, logger="scripts.data.results_fetcher"):
        out = rf._settle_bets_locked({})
    assert out["settled"] == 0
    warned = [r.getMessage() for r in caplog.records if "No result found" in r.getMessage()]
    assert any("Verona vs Milan" in w for w in warned)
    assert not any("Cagliari vs Napoli" in w for w in warned)
    assert any("Skipping 1 superseded" in r.getMessage() for r in caplog.records)


def _settle(monkeypatch, pending, history, results):
    import scripts.betting.bet_journal as bj

    settled = []
    monkeypatch.setattr(bj, "get_pending_bets", lambda *a, **k: pending)
    monkeypatch.setattr(bj, "settle_bet", lambda bet_id, **kw: settled.append((bet_id, kw["status"], kw["profit"])))
    monkeypatch.setattr(rf, "_load_history", lambda: history)
    monkeypatch.setattr(rf, "_save_history", lambda h: None)
    monkeypatch.setattr(rf, "_rebuild_bankroll_from_history", lambda: None)
    monkeypatch.setattr(rf, "_load_bankroll", lambda: {"current_balance": 1000.0, "peak_balance": 1000.0, "lowest_balance": 1000.0})
    return rf._settle_bets_locked(results), settled


_LAZIO_MILAN_2_2 = {"Lazio vs Milan": {"match": "Lazio vs Milan", "home_team": "Lazio", "away_team": "Milan",
                                       "home_score": 2, "away_score": 2, "result": "DRAW", "total_goals": 4,
                                       "btts": True, "commence_time": "2026-09-12T18:45:00Z", "day": "2026-09-12",
                                       "completed": True}}


def _over_1_5(day: str, status: str = "pending") -> dict:
    return {"bet_id": f"{day}_Lazio_vs_Milan_OU_1.5_OVER_1.5", "match": "Lazio vs Milan", "date": day,
            "market": "O/U 1.5", "selection": "Over 1.5", "odds": 1.42, "stake": 14.21, "status": status}


def test_last_seasons_settled_bet_does_not_keep_this_seasons_pending(monkeypatch, ledger_in_tmp):
    """The "already settled" key was match + market + selection. Lazio vs Milan
    Over 1.5 of 2026-09-12 finished 2-2 and sat pending for twelve weeks behind
    the same bet of 2026-03-15."""
    history = [{"id": "2026-03-15_Lazio_vs_Milan_OU_1.5_OVER_1.5", "match": "Lazio vs Milan", "date": "2026-03-15",
                "market": "O/U 1.5", "selection": "Over 1.5", "status": "lost"}]

    out, settled = _settle(monkeypatch, [_over_1_5("2026-09-12")], history, _LAZIO_MILAN_2_2)

    assert out["settled"] == 1 and out["won"] == 1
    assert settled == [("2026-09-12_Lazio_vs_Milan_OU_1.5_OVER_1.5", "won", 5.97)]


def test_an_entry_the_history_already_holds_is_not_settled_twice(monkeypatch, ledger_in_tmp):
    history = [{"id": "2026-09-12_Lazio_vs_Milan_OU_1.5_OVER_1.5", "match": "Lazio vs Milan", "date": "2026-09-12",
                "market": "O/U 1.5", "selection": "Over 1.5", "status": "won"}]
    out, settled = _settle(monkeypatch, [_over_1_5("2026-09-12")], history, _LAZIO_MILAN_2_2)
    assert out["settled"] == 0 and settled == []


def test_a_final_of_another_day_settles_nothing(monkeypatch, ledger_in_tmp):
    """Results are keyed "Home vs Away": next season's bet on the pairing must not take this one's score."""
    out, settled = _settle(monkeypatch, [_over_1_5("2027-03-07")], [], _LAZIO_MILAN_2_2)
    assert out["settled"] == 0 and settled == []


def test_the_paper_and_pick_graders_hold_a_final_to_the_bets_day(monkeypatch, tmp_path):
    import json

    import scripts.betting.bet_journal as bj
    import scripts.betting.picks as picks

    def journal(path, day):
        row = {**_over_1_5(day), "stake": 10.0, "league": "serie_a"}
        path.write_text(json.dumps({"metadata": {}, "bets": {row["bet_id"]: row}}))

    monkeypatch.setattr(bj, "PAPER_JOURNAL_PATH", tmp_path / "paper.json")
    monkeypatch.setattr(picks, "PICKS_JOURNAL_PATH", tmp_path / "picks.json")
    monkeypatch.setattr(picks, "_first_half_scores", lambda: {})
    monkeypatch.setattr(picks, "_timeline_match_ids", lambda: set())

    journal(bj.PAPER_JOURNAL_PATH, "2027-03-07")
    journal(picks.PICKS_JOURNAL_PATH, "2027-03-07")
    assert bj.settle_paper_bets(_LAZIO_MILAN_2_2)["settled"] == 0
    assert picks.settle_picks(_LAZIO_MILAN_2_2)["settled"] == 0

    journal(bj.PAPER_JOURNAL_PATH, "2026-09-12")
    assert bj.settle_paper_bets(_LAZIO_MILAN_2_2)["settled"] == 1


def test_a_voided_bet_is_neither_a_loss_nor_a_crash_in_the_roi_summary(monkeypatch):
    """history.json holds one voided row with profit None. Summing it raised, and the
    pipeline's results step (settlement print, CLV tracking) died on every run."""
    history = [
        {"market": "O/U 1.5", "status": "won", "stake": 10.0, "profit": 4.2},
        {"market": "O/U 1.5", "status": "lost", "stake": 10.0, "profit": -10.0},
        {"market": "1X2", "status": "voided", "stake": 5.32, "profit": None},
        {"market": "O/U 2.5", "status": "push", "stake": 8.0, "profit": 0.0},
    ]
    monkeypatch.setattr(rf, "_load_history", lambda: history)
    monkeypatch.setattr(rf, "_load_bankroll", lambda: {"current_balance": 994.2, "initial_balance": 1000.0})

    out = rf.get_roi_summary()

    assert (out["total_bets"], out["wins"], out["losses"], out["pushes"]) == (3, 1, 1, 1)
    assert out["total_staked"] == 28.0 and out["total_profit"] == -5.8
    assert "1X2" not in out["by_market"] and out["by_market"]["O/U 1.5"]["losses"] == 1
