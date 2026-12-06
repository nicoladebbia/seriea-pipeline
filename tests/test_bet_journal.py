"""Tests for the unified bet journal system."""

import json
import shutil
from datetime import datetime
from pathlib import Path

import pytest

from scripts.betting.bet_journal import (
    JOURNAL_PATH,
    _generate_bet_id,
    _load_journal,
    _save_journal,
    add_bet,
    get_journal_stats,
    get_pending_bets,
    get_settled_bets,
    generate_report,
    settle_bet,
    update_clv,
)


@pytest.fixture
def clean_journal(tmp_path, monkeypatch):
    """Redirect journal to a temp directory for isolated tests."""
    journal_path = tmp_path / "bet_journal.json"
    monkeypatch.setattr("scripts.betting.bet_journal.JOURNAL_PATH", journal_path)
    yield journal_path


@pytest.fixture
def sample_bet():
    """A single bet dict matching the journal schema."""
    return {
        "match": "Inter vs Milan",
        "date": "2026-02-15",
        "market": "1X2",
        "selection": "Draw",
        "model_prob": 0.35,
        "sharp_implied_prob": 0.30,
        "edge_pct": 8.5,
        "odds": 3.40,
        "bookmaker": "Bet365",
        "avg_odds": 3.30,
        "pinnacle_odds": 3.25,
        "stake": 25.0,
        "confidence": "MEDIUM",
        "factors": ["derby", "home_fav"],
        "placed_at": "2026-02-14T10:00:00",
    }


@pytest.fixture
def populated_journal(clean_journal, sample_bet):
    """Journal with a few bets already in it."""
    add_bet(sample_bet)
    add_bet({
        **sample_bet,
        "match": "Napoli vs Roma",
        "market": "DC",
        "selection": "1X (Home or Draw)",
        "odds": 1.39,
        "stake": 50.0,
        "confidence": "HIGH",
    })
    add_bet({
        **sample_bet,
        "match": "Genoa vs Napoli",
        "market": "O/U 2.5",
        "selection": "Over 2.5",
        "odds": 2.47,
        "stake": 29.4,
    })
    return clean_journal


# =============================================================================
# UNIT TESTS: bet_id generation
# =============================================================================

class TestBetIdGeneration:
    def test_deterministic(self):
        id1 = _generate_bet_id("2026-02-15", "Inter vs Milan", "1X2", "Draw")
        id2 = _generate_bet_id("2026-02-15", "Inter vs Milan", "1X2", "Draw")
        assert id1 == id2

    def test_different_bets_different_ids(self):
        id1 = _generate_bet_id("2026-02-15", "Inter vs Milan", "1X2", "Draw")
        id2 = _generate_bet_id("2026-02-15", "Inter vs Milan", "1X2", "Home")
        assert id1 != id2

    def test_spaces_normalized(self):
        bet_id = _generate_bet_id("2026-02-15", "Inter vs Milan", "O/U 2.5", "Over 2.5")
        assert " " not in bet_id

    def test_selection_uppercased(self):
        id1 = _generate_bet_id("2026-02-15", "Inter vs Milan", "1X2", "draw")
        id2 = _generate_bet_id("2026-02-15", "Inter vs Milan", "1X2", "DRAW")
        assert id1 == id2


# =============================================================================
# CRUD TESTS
# =============================================================================

class TestAddBet:
    def test_add_new_bet(self, clean_journal, sample_bet):
        bet_id = add_bet(sample_bet)
        assert bet_id
        journal = _load_journal()
        assert bet_id in journal["bets"]
        assert journal["bets"][bet_id]["status"] == "pending"
        assert journal["bets"][bet_id]["odds"] == 3.40
        assert journal["bets"][bet_id]["match"] == "Inter vs Milan"

    def test_dedup_same_bet(self, clean_journal, sample_bet):
        id1 = add_bet(sample_bet)
        id2 = add_bet(sample_bet)
        assert id1 == id2
        journal = _load_journal()
        assert len(journal["bets"]) == 1

    def test_update_pending_updates_odds_stake(self, clean_journal, sample_bet):
        """odds/stake SHOULD be updated on re-add (pipeline re-runs propagate config changes)."""
        add_bet(sample_bet)
        updated = {**sample_bet, "odds": 3.50, "stake": 30.0, "model_prob": 0.45}
        add_bet(updated)
        journal = _load_journal()
        bet = list(journal["bets"].values())[0]
        # odds and stake updated from latest pipeline run
        assert bet["odds"] == 3.50
        assert bet["stake"] == 30.0
        # model_prob also updated
        assert bet["model_prob"] == 0.45

    def test_no_overwrite_settled_bet(self, clean_journal, sample_bet):
        bet_id = add_bet(sample_bet)
        settle_bet(bet_id, "won", "2-1", profit=60.0)
        add_bet({**sample_bet, "odds": 5.0})
        journal = _load_journal()
        assert journal["bets"][bet_id]["odds"] == 3.40  # unchanged


class TestGetPendingBets:
    def test_all_pending(self, populated_journal):
        pending = get_pending_bets()
        assert len(pending) == 3

    def test_filter_by_date(self, populated_journal):
        pending = get_pending_bets(match_date="2026-02-15")
        assert len(pending) == 3  # all bets in fixture have same date

    def test_filter_excludes_other_dates(self, populated_journal):
        pending = get_pending_bets(match_date="2026-01-01")
        assert len(pending) == 0

    def test_excludes_settled(self, populated_journal):
        pending = get_pending_bets()
        bet_id = pending[0]["bet_id"]
        settle_bet(bet_id, "won", "2-1", profit=50.0)
        pending_after = get_pending_bets()
        assert len(pending_after) == 2


class TestSettleBet:
    def test_settle_won(self, clean_journal, sample_bet):
        bet_id = add_bet(sample_bet)
        result = settle_bet(bet_id, "won", "2-1", profit=60.0)
        assert result is True
        journal = _load_journal()
        bet = journal["bets"][bet_id]
        assert bet["status"] == "won"
        assert bet["profit"] == 60.0
        assert bet["result_score"] == "2-1"
        assert bet["settled_at"] is not None

    def test_settle_lost(self, clean_journal, sample_bet):
        bet_id = add_bet(sample_bet)
        result = settle_bet(bet_id, "lost", "0-1", profit=-25.0)
        assert result is True
        journal = _load_journal()
        assert journal["bets"][bet_id]["status"] == "lost"

    def test_settle_push(self, clean_journal, sample_bet):
        bet_id = add_bet(sample_bet)
        result = settle_bet(bet_id, "push", "0-0", profit=0.0)
        assert result is True
        journal = _load_journal()
        assert journal["bets"][bet_id]["status"] == "push"

    def test_settle_invalid_status(self, clean_journal, sample_bet):
        bet_id = add_bet(sample_bet)
        result = settle_bet(bet_id, "invalid")
        assert result is False

    def test_settle_nonexistent_bet(self, clean_journal):
        result = settle_bet("fake_id", "won")
        assert result is False

    def test_no_double_settle(self, clean_journal, sample_bet):
        bet_id = add_bet(sample_bet)
        settle_bet(bet_id, "won", "2-1", profit=60.0)
        result = settle_bet(bet_id, "lost", "0-1", profit=-25.0)
        assert result is False
        journal = _load_journal()
        assert journal["bets"][bet_id]["status"] == "won"  # unchanged


class TestUpdateCLV:
    def test_update_clv_manual(self, clean_journal, sample_bet):
        bet_id = add_bet(sample_bet)
        result = update_clv(bet_id, closing_odds=3.20, clv_pct=6.25)
        assert result is True
        journal = _load_journal()
        bet = journal["bets"][bet_id]
        assert bet["closing_odds"] == 3.20
        assert bet["clv_pct"] == 6.25

    def test_update_clv_auto_compute(self, clean_journal, sample_bet):
        bet_id = add_bet(sample_bet)
        # bet odds = 3.40, closing = 3.20 → CLV = (3.40/3.20)-1 = +6.25%
        result = update_clv(bet_id, closing_odds=3.20)
        assert result is True
        journal = _load_journal()
        bet = journal["bets"][bet_id]
        assert bet["closing_odds"] == 3.20
        assert abs(bet["clv_pct"] - 6.25) < 0.01

    def test_update_clv_nonexistent(self, clean_journal):
        result = update_clv("fake_id", 3.20)
        assert result is False


class TestGetSettledBets:
    def test_empty_initially(self, clean_journal):
        assert get_settled_bets() == []

    def test_returns_settled_only(self, populated_journal):
        pending = get_pending_bets()
        settle_bet(pending[0]["bet_id"], "won", "2-1", profit=50.0)
        settled = get_settled_bets()
        assert len(settled) == 1
        assert settled[0]["status"] == "won"


# =============================================================================
# STATISTICS TESTS
# =============================================================================

class TestJournalStats:
    def test_empty_journal(self, clean_journal):
        stats = get_journal_stats()
        assert stats["total_bets"] == 0

    def test_stats_with_settled_bets(self, populated_journal):
        pending = get_pending_bets()
        # Find specific bets by match name for deterministic assertions
        inter_bet = next(b for b in pending if b["match"] == "Inter vs Milan")
        napoli_bet = next(b for b in pending if b["match"] == "Napoli vs Roma")
        settle_bet(inter_bet["bet_id"], "won", "2-1", profit=60.0)
        settle_bet(napoli_bet["bet_id"], "lost", "0-1", profit=-50.0)

        stats = get_journal_stats()
        assert stats["total_bets"] == 3
        assert stats["settled"] == 2
        assert stats["pending"] == 1
        assert stats["won"] == 1
        assert stats["lost"] == 1
        assert stats["total_profit"] == 10.0
        assert stats["total_staked"] == 75.0  # 25 + 50
        assert stats["roi_pct"] == pytest.approx(13.33, abs=0.01)

    def test_stats_by_market(self, populated_journal):
        pending = get_pending_bets()
        inter_bet = next(b for b in pending if b["match"] == "Inter vs Milan")
        settle_bet(inter_bet["bet_id"], "won", "2-1", profit=60.0)

        stats = get_journal_stats()
        assert "1X2" in stats["by_market"]
        assert stats["by_market"]["1X2"]["wins"] == 1


# =============================================================================
# REPORT TESTS
# =============================================================================

class TestReport:
    def test_empty_report(self, clean_journal):
        report = generate_report()
        assert "No bets" in report

    def test_report_contains_bankroll(self, populated_journal, monkeypatch, tmp_path):
        # Redirect DATA_DIR, don't derive the path from JOURNAL_PATH: the name
        # imported into this module at line 10 is a *copy* that clean_journal's
        # monkeypatch (which sets the attribute on scripts.betting.bet_journal)
        # does not touch. Deriving from it wrote the REAL data/betting/
        # bankroll.json and overwrote the live ledger with this fixture.
        monkeypatch.setattr("scripts.betting.bet_journal.DATA_DIR", tmp_path)
        bankroll_path = tmp_path / "betting" / "bankroll.json"
        bankroll_path.parent.mkdir(parents=True, exist_ok=True)
        with open(bankroll_path, "w") as f:
            json.dump({"initial_balance": 1000.0, "current_balance": 1050.0}, f)

        report = generate_report()
        assert "BANKROLL" in report

    def test_report_contains_sections(self, populated_journal, monkeypatch, tmp_path):
        pending = get_pending_bets()
        settle_bet(pending[0]["bet_id"], "won", "2-1", profit=60.0)

        # See test_report_contains_bankroll: redirect DATA_DIR rather than
        # deriving from the module-level JOURNAL_PATH copy.
        monkeypatch.setattr("scripts.betting.bet_journal.DATA_DIR", tmp_path)
        bankroll_path = tmp_path / "betting" / "bankroll.json"
        bankroll_path.parent.mkdir(parents=True, exist_ok=True)
        with open(bankroll_path, "w") as f:
            json.dump({"initial_balance": 1000.0, "current_balance": 1060.0}, f)

        report = generate_report(days=30)
        assert "BY MARKET:" in report
        assert "BY CONFIDENCE:" in report
        assert "BY EDGE BUCKET:" in report


# =============================================================================
# JOURNAL I/O TESTS
# =============================================================================

class TestJournalIO:
    def test_atomic_save(self, clean_journal):
        journal = _load_journal()
        journal["bets"]["test"] = {"bet_id": "test", "status": "pending"}
        _save_journal(journal)

        # Verify no .tmp file left behind
        tmp_path = clean_journal.with_suffix(".tmp")
        assert not tmp_path.exists()

        # Verify journal is readable
        reloaded = _load_journal()
        assert "test" in reloaded["bets"]

    def test_metadata_updated_on_save(self, clean_journal):
        journal = _load_journal()
        _save_journal(journal)
        reloaded = _load_journal()
        assert "updated_at" in reloaded["metadata"]
        assert reloaded["metadata"]["total_bets"] == 0

    def test_load_corrupted_file(self, clean_journal):
        """If journal is corrupted, load returns empty journal."""
        clean_journal.parent.mkdir(parents=True, exist_ok=True)
        with open(clean_journal, "w") as f:
            f.write("{invalid json")
        journal = _load_journal()
        assert journal["bets"] == {}

    @pytest.mark.parametrize("damaged", ['{"bets": {"a": {"status": "won", "profit": 12.5},}}', "[1, 2]", ""])
    def test_a_journal_that_cannot_be_read_is_never_written_over(self, clean_journal, damaged):
        """A reader of a damaged journal gets "no bets". The next add_bet got
        the same, added its one and saved: the file (every settled bet in it,
        the whole bankroll history) replaced by a journal of one row. A comma
        left out in a hand edit was enough."""
        from scripts.betting.bet_journal import add_bet, get_pending_bets

        clean_journal.parent.mkdir(parents=True, exist_ok=True)
        clean_journal.write_text(damaged)
        assert get_pending_bets() == [], "a reader is still answered"
        with pytest.raises(ValueError, match="could not be read .* it is not written over"):
            add_bet({"match": "Roma vs Milan", "date": "2026-12-13", "market": "O/U 2.5", "selection": "Over 2.5",
                     "odds": 2.1, "stake": 10.0, "edge_pct": 8.0})
        with pytest.raises(ValueError, match="not written over"):
            _save_journal(_load_journal())
        assert clean_journal.read_text() == damaged, "the damaged file is as it was, for a person to mend"

        # no file at all is a first bet, as before
        clean_journal.unlink()
        assert add_bet({"match": "Roma vs Milan", "date": "2026-12-13", "market": "O/U 2.5", "selection": "Over 2.5",
                        "odds": 2.1, "stake": 10.0, "edge_pct": 8.0})
        assert len(get_pending_bets()) == 1


def test_last_seasons_settled_bet_never_blocks_this_seasons(tmp_path):
    """Serie A fixtures repeat every season. Until 2026-09-05 the
    match+selection duplicate guard was date-blind: the settled March
    'Lazio vs Milan Over 1.5' swallowed the September one (the T-30 run logged
    'recorded 1 bets', the journal took nothing). Same date + same selection
    under a market-name variant is still one bet."""
    import scripts.betting.bet_journal as BJ
    jp = tmp_path / "journal.json"
    base = {"match": "Lazio vs Milan", "market": "O/U 1.5", "selection": "Over 1.5",
            "odds": 1.3, "stake": 5.0, "edge_pct": 4.0}
    old = BJ.add_bet(dict(base, date="2026-03-15"), journal_path=jp)
    j = BJ._load_journal(jp)
    j["bets"][old]["status"] = "lost"
    BJ._save_journal(j, jp)
    new = BJ.add_bet(dict(base, date="2026-09-06"), journal_path=jp)
    assert new != old and new.startswith("2026-09-06")
    assert set(BJ._load_journal(jp)["bets"]) == {old, new}
    # same fixture, same date, market spelled differently -> the guard still holds
    variant = BJ.add_bet(dict(base, date="2026-09-06", market="OU_1.5"), journal_path=jp)
    assert variant == new and len(BJ._load_journal(jp)["bets"]) == 2


# =============================================================================
# CLV: beat-the-close vs the line actually MOVING (2026-09-08)
# =============================================================================

class TestCLVIsNotTheEntryEdge:
    """Until 2026-09-08 one field, `clv_pct`, held three different quantities:
    a probability difference against the closing line, a percent return against
    the closing line, and — when no closing line existed — the entry edge
    against Pinnacle, which contains no information about how the line moved.
    The incumbent stake ladder read that field."""

    def test_no_closing_line_means_no_CLV_only_an_entry_edge(self):
        from scripts.betting.bet_journal import _compute_clv
        bet = {"odds": 2.00, "sharp_implied_prob": 0.55, "closing_odds": None}
        _compute_clv(bet)
        # the true positive: the OLD rule wrote exactly this number into clv_pct
        assert bet["entry_edge_vs_sharp_pct"] == round((0.55 - 1 / 2.00) * 100, 2) == 5.0
        assert bet.get("clv_pct") is None, "an entry-time edge is not closing-line value"
        assert bet.get("clv_move_pct") is None

    def test_the_line_move_needs_the_SAME_book_at_both_ends(self):
        from scripts.betting.bet_journal import _compute_clv
        base = {"odds": 1.41, "pinnacle_odds": 1.38, "closing_odds": 1.34,
                "entry_sharp_odds": 1.38, "entry_sharp_book": "Pinnacle"}
        for source, why in (
            (None, "captured before the source was recorded"),
            ("totals.1.5.over (9 bm) [market_mean]", "a mean of many books is a different reference"),
            ("totals.1.5.over (summary)", "a summary field names no book"),
            ("totals.1.5.over (9 bm) [Bet365]", "a soft book is not the sharp line"),
        ):
            bet = dict(base, closing_source=source)
            _compute_clv(bet)
            assert bet.get("clv_move_pct") is None, why
            assert bet["clv_pct"] is not None, "beat-the-close still stands"

        # ...and the ENTRY side needs a named book too. Every legacy row carries
        # `pinnacle_odds` that is really the alt-totals market MEAN, so a Pinnacle
        # close against it is a change of reference, not a line that moved. The
        # true positive: the rule this replaces read exactly that field.
        no_entry_book = dict(base, closing_source="totals.1.5.over (9 bm) [Pinnacle]")
        no_entry_book.pop("entry_sharp_book"), no_entry_book.pop("entry_sharp_odds")
        _compute_clv(no_entry_book)
        assert no_entry_book["pinnacle_odds"] == 1.38, "the old rule's input is right there"
        assert no_entry_book.get("clv_move_pct") is None

        mismatched = dict(base, entry_sharp_book="Matchbook",
                          closing_source="totals.1.5.over (9 bm) [Pinnacle]")
        _compute_clv(mismatched)
        assert mismatched.get("clv_move_pct") is None, "two sharp books are still two books"

        bet = dict(base, closing_source="totals.1.5.over (9 bm) [Pinnacle]")
        _compute_clv(bet)
        assert bet["clv_move_pct"] == round((1 / 1.34 - 1 / 1.38) * 100, 2)
        # and it is a DIFFERENT number from beat-the-close, which also carries
        # the same-moment spread between our 1.41 and Pinnacle's 1.38
        assert bet["clv_move_pct"] != bet["clv_pct"]

    def test_the_move_is_negative_when_the_market_goes_against_us(self):
        from scripts.betting.bet_journal import _compute_clv
        bet = {"odds": 1.41, "pinnacle_odds": 1.38, "closing_odds": 1.45,
               "entry_sharp_odds": 1.38, "entry_sharp_book": "Pinnacle",
               "closing_source": "totals.1.5.over (9 bm) [Pinnacle]"}
        _compute_clv(bet)
        assert bet["clv_move_pct"] < 0
        # beat-the-close is negative here too — the point of the pair is that on
        # the live journal it almost never was, because we shop and the close is
        # one book. This asserts the sign logic, not the live distribution.
        assert bet["clv_pct"] < 0

    def test_backfill_relocates_an_old_entry_edge_and_leaves_a_real_CLV_alone(self, clean_journal, sample_bet):
        from scripts.betting.bet_journal import _load_journal, _save_journal, add_bet, backfill_clv, settle_bet
        bid = add_bet(sample_bet)
        settle_bet(bid, "won", result_score="1-1")
        j = _load_journal()
        # a row as the old rule left it: entry-vs-sharp value sitting in clv_pct
        j["bets"][bid].update(closing_odds=None, clv_pct=1.47, clv_move_pct=None,
                              entry_edge_vs_sharp_pct=None)
        j["bets"]["real"] = dict(j["bets"][bid], bet_id="real", clv_pct=2.4,
                                 closing_odds=3.20, pinnacle_odds=3.25,
                                 entry_sharp_odds=3.25, entry_sharp_book="Pinnacle",
                                 closing_source="h2h.draw (9 bookmakers) [Pinnacle]",
                                 clv_move_pct=None, entry_edge_vs_sharp_pct=None)
        _save_journal(j)

        backfill_clv()
        out = _load_journal()["bets"]
        assert out[bid].get("clv_pct") is None
        assert out[bid]["entry_edge_vs_sharp_pct"] == 1.47, "renamed, not recomputed"
        assert out["real"]["clv_pct"] == 2.4, "a displayed metric is never rewritten in place"
        assert out["real"]["clv_move_pct"] == round((1 / 3.20 - 1 / 3.25) * 100, 2)

    def _pending_with_a_close(self, clean_journal, when, monkeypatch):
        """A journalled bet that already carries a captured close, plus a fresh
        Pinnacle price for the same fixture kicking off at `when`."""
        from datetime import timedelta
        from scripts.betting import clv_capture
        from scripts.utils.match_timing import now_utc

        kickoff = now_utc() + timedelta(hours=when)
        add_bet({
            # the bet is on THIS kickoff: a close is matched on the clubs and the day
            "match": "Inter vs Milan", "date": kickoff.date().isoformat(), "market": "O/U 1.5",
            "selection": "Over 1.5", "model_prob": 0.74, "sharp_implied_prob": 0.7246,
            "edge_pct": 1.5, "odds": 1.41, "bookmaker": "Bet365", "avg_odds": 1.40,
            "pinnacle_odds": 1.38, "entry_sharp_odds": 1.38,
            "entry_sharp_book": "Pinnacle", "stake": 10.0, "confidence": "MEDIUM",
            "factors": [], "placed_at": (kickoff - timedelta(days=1)).isoformat(),
        })
        bet_id = next(iter(_load_journal()["bets"]))
        # the price the T-30 cycle read off the very snapshot the bet was priced on
        update_clv(bet_id, closing_odds=1.38, clv_pct=2.17,
                   closing_source="totals.1.5.over (9 bm) [Pinnacle]")
        ko = kickoff.isoformat().replace("+00:00", "Z")
        odds = {"Inter vs Milan": {
            "commence_time": ko,
            "totals": [{"line": 1.5, "all_bookmakers": [
                {"bookmaker": "Bet365", "over": 1.40},
                {"bookmaker": "Pinnacle", "over": 1.34},
            ]}],
        }}
        monkeypatch.setattr(clv_capture, "_load_cached_odds", lambda: odds)
        return bet_id

    def test_the_close_is_the_LAST_pre_kickoff_price_not_the_first(
        self, clean_journal, monkeypatch
    ):
        from scripts.betting.clv_capture import capture_clv
        bet_id = self._pending_with_a_close(clean_journal, when=+2, monkeypatch=monkeypatch)

        # the true positive: the rule this replaces skipped on exactly this state
        assert _load_journal()["bets"][bet_id]["clv_pct"] is not None

        summary = capture_clv(from_cache=True)
        bet = _load_journal()["bets"][bet_id]
        assert summary["captured"] == 1
        assert bet["closing_odds"] == 1.34, "kickoff is still ahead — the line moved, take it"
        assert bet["clv_move_pct"] == round((1 / 1.34 - 1 / 1.38) * 100, 2)
        assert bet["clv_pct"] == round((1.41 / 1.34 - 1) * 100, 2)

    def test_a_price_read_after_kickoff_never_overwrites_the_close(
        self, clean_journal, monkeypatch
    ):
        from scripts.betting.clv_capture import capture_clv
        bet_id = self._pending_with_a_close(clean_journal, when=-2, monkeypatch=monkeypatch)

        summary = capture_clv(from_cache=True)
        bet = _load_journal()["bets"][bet_id]
        assert summary["captured"] == 0 and summary["skipped"] == 1
        assert bet["closing_odds"] == 1.38, "in-play/stale quote is not a closing line"

    def test_another_meeting_of_the_same_clubs_is_not_this_bets_close(
        self, clean_journal, monkeypatch
    ):
        """The odds files are keyed "Home vs Away". On 2026-12-05 the journal's
        Genoa v Torino bet of 22 February (superseded, so still "pending" to the
        capture) carried the price of Genoa v Torino of 6 December as its close,
        rewritten at every cycle because that kickoff was still ahead."""
        from datetime import timedelta
        from scripts.betting import clv_capture
        from scripts.betting.clv_capture import capture_clv, is_the_bets_fixture
        from scripts.utils.match_timing import now_utc

        kickoff = now_utc() + timedelta(hours=2)
        last_season = (kickoff - timedelta(days=287)).date().isoformat()
        for day in (last_season, kickoff.date().isoformat()):
            add_bet({"match": "Genoa vs Torino", "date": day, "market": "1X2", "selection": "Draw",
                     "model_prob": 0.33, "edge_pct": 2.0, "odds": 3.15, "stake": 10.0,
                     "placed_at": f"{day}T08:00:00+00:00"})
        old_id, new_id = sorted(_load_journal()["bets"])
        update_clv(old_id, closing_odds=3.008, clv_pct=-2.59)

        odds = {"Genoa vs Torino": {
            "commence_time": kickoff.isoformat().replace("+00:00", "Z"),
            "h2h": {"all_bookmakers": [{"bookmaker": "Pinnacle", "home": 2.4, "draw": 3.105, "away": 3.2}]},
        }}
        monkeypatch.setattr(clv_capture, "_load_cached_odds", lambda: odds)
        summary = capture_clv(from_cache=True)

        bets = _load_journal()["bets"]
        assert summary["captured"] == 1 and summary["other_fixture"] == 1
        assert (bets[old_id]["closing_odds"], bets[old_id]["clv_pct"]) == (3.008, -2.59), "last season's row is left alone"
        assert bets[new_id]["closing_odds"] == 3.105 and bets[new_id]["closing_source"].endswith("[Pinnacle]")

        # the day either side is the same match (a UTC stamp against a calendar day)
        entry = odds["Genoa vs Torino"]
        for off, same in ((-1, True), (0, True), (1, True), (2, False), (-7, False)):
            day = (kickoff + timedelta(days=off)).date().isoformat()
            assert is_the_bets_fixture({"date": day}, entry) is same, off
        # nobody can date it: not shown to be the bet's match
        assert is_the_bets_fixture({"date": kickoff.date().isoformat()}, {"h2h": {}}) is False
        assert is_the_bets_fixture({"date": ""}, entry) is False
        assert is_the_bets_fixture({"date": "soon"}, entry) is False

        # an entry with no kickoff time (a match listed in the extra-markets
        # file alone) gives no close either, and the run says which that was
        del entry["commence_time"]
        summary = capture_clv(from_cache=True)
        assert (summary["captured"], summary["other_fixture"], summary["no_kickoff"]) == (0, 0, 2)
        assert _load_journal()["bets"][new_id]["closing_odds"] == 3.105

    def test_a_repriced_bet_takes_the_sharp_entry_price_of_its_new_price(self, clean_journal):
        """The movement leg is the sharp book's close against the same book's
        price when the bet was priced. A bet re-priced at T-30 on a fresh sheet
        keeps its id: the sharp entry moves with the price, a blank included,
        and a caller that does not carry the field leaves it alone."""
        row = {"match": "Inter vs Milan", "date": "2026-12-13", "market": "O/U 1.5",
               "selection": "Over 1.5", "model_prob": 0.74, "edge_pct": 5.5, "odds": 1.41,
               "stake": 10.0, "entry_sharp_odds": 1.38, "entry_sharp_book": "Pinnacle",
               "placed_at": "2026-12-13T16:30:00+00:00"}
        bet_id = add_bet(dict(row))
        assert _load_journal()["bets"][bet_id].get("entry_priced_at") is None

        add_bet({**row, "odds": 1.44, "entry_sharp_odds": 1.40, "placed_at": "2026-12-13T17:15:00+00:00"})
        bet = _load_journal()["bets"][bet_id]
        assert (bet["odds"], bet["entry_sharp_odds"], bet["entry_sharp_book"]) == (1.44, 1.40, "Pinnacle")
        assert bet["entry_priced_at"] == "2026-12-13T17:15:00+00:00"
        assert bet["placed_at"] == "2026-12-13T16:30:00+00:00"

        # the report path re-adds the bet without the field: nothing is wiped
        add_bet({k: v for k, v in row.items() if not k.startswith("entry_sharp")})
        assert _load_journal()["bets"][bet_id]["entry_sharp_odds"] == 1.40

        # re-priced on a snapshot with no sharp book: the old quote does not stay
        add_bet({**row, "odds": 1.45, "entry_sharp_odds": None, "entry_sharp_book": ""})
        bet = _load_journal()["bets"][bet_id]
        assert (bet["entry_sharp_odds"], bet["entry_sharp_book"]) == (None, "")

    def test_a_price_read_before_the_repricing_is_the_entry_not_a_close(self):
        from scripts.betting import clv_capture as clv

        entry = {clv.SNAPSHOT_AT: "2026-12-13T17:10:00+00:00"}
        source = "totals.2.5.over (3 bm) [Pinnacle]"
        placed = {"placed_at": "2026-12-13T16:30:00+00:00"}
        assert clv._snapshot_note(placed, entry, source) is None, "read after the bet was placed"
        repriced = {**placed, "entry_priced_at": "2026-12-13T17:15:00+00:00"}
        assert clv._snapshot_note(repriced, entry, source) == clv.ENTRY_SNAPSHOT_NOTE

    def test_an_unknown_kickoff_is_treated_as_past(self, clean_journal, monkeypatch):
        from scripts.betting.clv_capture import _is_pre_kickoff
        assert _is_pre_kickoff({}) is False
        assert _is_pre_kickoff({"commence_time": "not a date"}) is False

    def test_both_ends_pick_the_SAME_book_when_several_sharps_quote(self):
        """The entry price and the closing price are read by two different code
        paths. Picking "the first sharp book in this list" makes them agree only
        by luck: on the live 2026-09-08 cache the O/U 2.5 entry tagged Matchbook
        while the close would have tagged Pinnacle, and movement_pair() — working
        exactly as designed — would have returned nothing forever."""
        from scripts.betting.bet_journal import preferred_sharp
        from scripts.betting.clv_capture import _find_sharp_odds
        from scripts.betting.betting_unified import sharp_entry_price

        assert preferred_sharp(["Matchbook", "Pinnacle"]) == "Pinnacle"
        assert preferred_sharp(["Matchbook", "Bet365"]) == "Matchbook"
        assert preferred_sharp(["Bet365"]) is None

        # the two lists are ordered differently on purpose
        close_side = [{"bookmaker": "Pinnacle", "over": 2.25},
                      {"bookmaker": "Matchbook", "over": 2.32}]
        entry_side = [{"bookmaker": "Matchbook", "over": 2.32},
                      {"bookmaker": "Pinnacle", "over": 2.25}]
        assert _find_sharp_odds(close_side, "over") == (2.25, "Pinnacle")
        assert sharp_entry_price(entry_side, "over") == (2.25, "Pinnacle")

        # a book that quotes no price cannot be the reference
        assert sharp_entry_price(
            [{"bookmaker": "Pinnacle", "over": 0}, {"bookmaker": "Matchbook", "over": 2.32}],
            "over") == (2.32, "Matchbook")

    def test_the_close_for_OU_1_5_comes_from_alternate_totals(self):
        """The bulk feed's `totals` carries 2.0/2.25/2.5 only. O/U 1.5 — the line
        this system actually bets — is in alternate_totals, so a matcher that reads
        `totals` alone never matched the money market at all."""
        from scripts.betting.clv_capture import _alt_line, _match_bet_to_odds
        # the live feed writes "1.0" / "2.0"; "2" would be just as valid, so the
        # lookup matches the parsed value and never the string shape
        alt = {"1.0": {"n": 1}, "1.5": {"n": 2}, "2.0": {"n": 3}}
        assert (_alt_line(alt, 1.5), _alt_line(alt, 2.0), _alt_line(alt, 3.5)) == (
            {"n": 2}, {"n": 3}, None)
        assert _alt_line({"2": {"n": 4}}, 2.0) == {"n": 4}

        bet = {"match": "Lazio vs Milan", "market": "O/U 1.5", "selection": "Over 1.5"}
        headline_only = {"Lazio vs Milan": {"totals": [{"line": 2.5, "all_bookmakers": [
            {"bookmaker": "Pinnacle", "over": 1.90}]}]}}
        assert _match_bet_to_odds(bet, headline_only) is None, "1.5 is not 2.5"

        odds = {"Lazio vs Milan": {
            "totals": [{"line": 2.5, "all_bookmakers": [{"bookmaker": "Pinnacle", "over": 1.90}]}],
            "alternate_totals": {"1.5": {
                "over": 1.36, "best_over": 1.40, "bookmakers_count": 3,
                "all_bookmakers": [{"bookmaker": "Bet365", "over": 1.40},
                                   {"bookmaker": "Pinnacle", "over": 1.34}],
            }},
        }}
        closing, source = _match_bet_to_odds(bet, odds)
        assert closing == 1.34 and source.endswith("[Pinnacle]")

        # without per-book prices the line can still be read, but never as a book
        no_books = {"Lazio vs Milan": {"totals": [], "alternate_totals": {
            "1.5": {"over": 1.36, "best_over": 1.40, "bookmakers_count": 3}}}}
        closing, source = _match_bet_to_odds(bet, no_books)
        # the market MEAN, not best_over: a max over N books is an extreme, not a
        # line, and it would make our CLV negative by construction
        assert closing == 1.36 and source.endswith("(summary)")
        from scripts.betting.bet_journal import closing_book
        assert closing_book({"closing_source": source}) is None

    def test_a_settlement_time_writer_cannot_clobber_a_tagged_close(self, clean_journal):
        add_bet({
            "match": "Inter vs Milan", "date": "2026-02-15", "market": "O/U 1.5",
            "selection": "Over 1.5", "model_prob": 0.74, "sharp_implied_prob": 0.72,
            "edge_pct": 1.5, "odds": 1.41, "bookmaker": "Bet365", "avg_odds": 1.40,
            "pinnacle_odds": 1.38, "entry_sharp_odds": 1.38,
            "entry_sharp_book": "Pinnacle", "stake": 10.0, "confidence": "MEDIUM",
            "factors": [], "placed_at": "2026-02-14T10:00:00",
        })
        bet_id = next(iter(_load_journal()["bets"]))
        update_clv(bet_id, closing_odds=1.34,
                   closing_source="totals.1.5.over (9 bm) [Pinnacle]")
        assert _load_journal()["bets"][bet_id]["clv_move_pct"] is not None

        # A price with no book behind it must not displace the tagged one read
        # before kickoff: that would wipe the movement leg on exactly the settled
        # population the stake ladder scores. (The writer that did this, the
        # settlement-time clv_tracker, is deleted; the rule stays in update_clv.)
        update_clv(bet_id, closing_odds=1.36)
        bet = _load_journal()["bets"][bet_id]
        assert bet["closing_odds"] == 1.34
        assert bet["closing_source"].endswith("[Pinnacle]")
        assert bet["clv_move_pct"] == round((1 / 1.34 - 1 / 1.38) * 100, 2)

        # but an untagged price on a row that never had a tag is still taken, and it
        # yields no movement number
        add_bet({"match": "Roma vs Lazio", "date": "2026-02-16", "market": "O/U 1.5",
                 "selection": "Over 1.5", "model_prob": 0.74, "sharp_implied_prob": 0.72,
                 "edge_pct": 1.5, "odds": 1.41, "bookmaker": "Bet365", "avg_odds": 1.40,
                 "pinnacle_odds": 1.38, "entry_sharp_odds": 1.38,
            "entry_sharp_book": "Pinnacle", "stake": 10.0, "confidence": "MEDIUM",
                 "factors": [], "placed_at": "2026-02-15T10:00:00"})
        other = [b for b in _load_journal()["bets"] if "Roma" in b][0]
        update_clv(other, closing_odds=1.36)
        row = _load_journal()["bets"][other]
        assert row["closing_source"] is None and row["clv_move_pct"] is None
        assert row["clv_pct"] == round((1.41 / 1.36 - 1) * 100, 2)

    def test_capture_names_the_book_it_read_the_close_from(self):
        from scripts.betting.clv_capture import _find_sharp_odds, _match_bet_to_odds
        books = [{"bookmaker": "Bet365", "over": 1.44}, {"bookmaker": "Pinnacle", "over": 1.38}]
        assert _find_sharp_odds(books, "over") == (1.38, "Pinnacle")
        assert _find_sharp_odds([{"bookmaker": "Bet365", "over": 1.44}], "over") == (1.44, "market_mean")

        odds = {"Inter vs Milan": {"totals": [{"line": 1.5, "all_bookmakers": books}]}}
        got = _match_bet_to_odds({"match": "Inter vs Milan", "market": "O/U 1.5",
                                  "selection": "Over 1.5"}, odds)
        assert got[0] == 1.38 and got[1].endswith("[Pinnacle]")


# =============================================================================
# ONE RECORD OF A BET (2026-12-05)
# =============================================================================

def _kickoff(minutes: float, now=None) -> str:
    from datetime import UTC, timedelta

    return ((now or datetime.now(UTC)) + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _engine_bet(entry_sharp=(None, ""), *, match="Inter vs Milan", date="2026-12-13", kickoff_in=30, now=None):
    """An Over 2.5 the engine's own builder accepts (inside the line's band),
    half an hour from its kickoff unless the test says otherwise (None = the
    odds carried no kickoff time)."""
    from scripts.betting.betting_unified import UnifiedBettingEngine

    bet = UnifiedBettingEngine()._make_bet(
        match, date, "O/U 2.5", "Over 2.5", 0.483, 0.40,
        2.45, "Bet365", 2.45, 2.40, 5, min_edge_override=7.0, entry_sharp=entry_sharp,
    )
    assert bet is not None
    bet.kickoff = "" if kickoff_in is None else _kickoff(kickoff_in, now)
    return bet


def test_the_slips_journal_row_carries_the_sharp_entry_price(tmp_path, monkeypatch, clean_journal):
    """The stake ladder's movement leg is the sharp book's close against the
    same book's price at entry. `save_bet_slip` (the T-30 write) dropped the
    entry price on the way to the journal: the two real bets placed after the
    field shipped have a tagged close and no movement number."""
    import scripts.betting.betting_unified as BU

    monkeypatch.setattr(BU, "UPCOMING", tmp_path)
    monkeypatch.setattr(BU, "run_paper_track", lambda: 0)
    monkeypatch.setattr(BU, "journal_paper_bets", lambda *a, **k: 0)
    monkeypatch.setattr("scripts.betting.picks.build_picks", lambda *a, **k: None)

    bet = _engine_bet(entry_sharp=(2.12, "Pinnacle"))
    slip = BU.BetSlip(generated_at="2026-12-13T19:15:00+00:00", bankroll=1000.0, bets=[bet])
    assert BU.save_bet_slip(slip, [bet]) == tmp_path / "unified_bet_slip.json"

    (row,) = _load_journal()["bets"].values()
    assert (row["entry_sharp_odds"], row["entry_sharp_book"]) == (2.12, "Pinnacle")
    # and so the same book's close gives the movement the ladder reads
    update_clv(row["bet_id"], closing_odds=2.04, closing_source="totals.2.5.over (9 bm) [Pinnacle]")
    assert _load_journal()["bets"][row["bet_id"]]["clv_move_pct"] == round((1 / 2.04 - 1 / 2.12) * 100, 2)

    # a bet with no named sharp book at entry has no movement number, whatever the close
    assert _engine_bet().entry_sharp_odds is None


def test_a_journal_that_cannot_be_written_is_said(tmp_path, monkeypatch, clean_journal, caplog):
    """The slip was saved, the journal write raised, and the only trace was a
    debug line: the run's bets were on no record and nothing said so."""
    import logging

    import scripts.betting.betting_unified as BU

    monkeypatch.setattr(BU, "UPCOMING", tmp_path)
    monkeypatch.setattr(BU, "run_paper_track", lambda: 0)
    monkeypatch.setattr(BU, "journal_paper_bets", lambda *a, **k: 0)
    monkeypatch.setattr("scripts.betting.picks.build_picks", lambda *a, **k: None)
    pushed = []
    monkeypatch.setattr("scripts.pipeline.notify.notify_journal_rejected", lambda blocked, n: pushed.append((blocked, n)))

    def refuse(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("scripts.betting.bet_journal.add_bet", refuse)
    bet = _engine_bet()
    slip = BU.BetSlip(generated_at="2026-12-13T19:15:00+00:00", bankroll=1000.0, bets=[bet])
    with caplog.at_level(logging.ERROR, logger=BU.log.name):
        BU.save_bet_slip(slip, [bet])
    assert any("on no record" in r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)
    assert pushed == [(["the journal write failed: OSError: disk full"], 1)]


def _now():
    from datetime import UTC

    return datetime(2026, 12, 12, 16, 30, tzinfo=UTC)  # a Saturday, half an hour before the 18:00 (Rome) kickoff


def test_a_real_bet_is_journaled_by_its_own_matchs_run(ledger_in_tmp, clean_journal):
    """Every T-30 run prices the whole slate. The paper journal has taken a
    selection only inside three hours of its own kickoff since the rebuild; the
    real one took all of them, Sunday's on Saturday at Saturday's price."""
    from datetime import timedelta

    from scripts.betting.betting_unified import journal_real_bets

    now = _now()
    today = _engine_bet(match="Inter vs Milan", date="2026-12-12", kickoff_in=30, now=now)
    tomorrow = _engine_bet(match="Roma vs Lazio", date="2026-12-13", kickoff_in=27 * 60, now=now)
    kickoffs = {today.match: today.kickoff, tomorrow.match: tomorrow.kickoff}

    out = journal_real_bets([today, tomorrow], placed_at=now.isoformat(), kickoffs=kickoffs, now=now)
    assert (out["recorded"], out["blocked"], out["waiting"], out["withdrawn"]) == (1, [], 1, 0)
    (row,) = _load_journal()["bets"].values()
    assert (row["match"], row["status"], row["pipeline_status"]) == ("Inter vs Milan", "pending", "current")

    # its own run, the next day
    later = now + timedelta(hours=26, minutes=30)
    out = journal_real_bets([tomorrow], placed_at=later.isoformat(), kickoffs={tomorrow.match: tomorrow.kickoff}, now=later)
    assert (out["recorded"], out["waiting"]) == (1, 0)
    assert sorted(r["match"] for r in _load_journal()["bets"].values()) == ["Inter vs Milan", "Roma vs Lazio"]
    assert all(r["status"] == "pending" for r in _load_journal()["bets"].values())


def test_a_later_run_does_not_withdraw_a_bet_whose_match_has_kicked_off(ledger_in_tmp, clean_journal):
    """The pass this replaces withdrew every pending bet of a date the run
    selected on and no longer listed: the 20:45 match's run would have
    superseded the bet placed on the 18:00 match while it was being played,
    and a superseded bet is never settled."""
    from datetime import timedelta

    from scripts.betting.betting_unified import journal_real_bets

    now = _now()
    early = _engine_bet(match="Inter vs Milan", date="2026-12-12", kickoff_in=30, now=now)
    journal_real_bets([early], placed_at=now.isoformat(), kickoffs={early.match: early.kickoff}, now=now)

    # 2h15 later: the early match is in its second half, the late one is at T-30
    later = now + timedelta(hours=2, minutes=15)
    late = _engine_bet(match="Napoli vs Juventus", date="2026-12-12", kickoff_in=30, now=later)
    out = journal_real_bets(
        [late], placed_at=later.isoformat(), now=later,
        # with the kicked-off match still in the odds on disk, and without it
        kickoffs={early.match: early.kickoff, late.match: late.kickoff},
    )
    assert (out["recorded"], out["withdrawn"]) == (1, 0)
    rows = {r["match"]: r for r in _load_journal()["bets"].values()}
    assert rows["Inter vs Milan"]["status"] == "pending", "a placed bet was withdrawn after its kickoff"
    assert rows["Napoli vs Juventus"]["status"] == "pending"

    # and a selection on a match that has kicked off is not a bet: the row keeps its T-30 price
    again = _engine_bet(match="Inter vs Milan", date="2026-12-12", kickoff_in=-135, now=later)
    again.best_odds, again.stake_amount = 9.99, 99.0
    out = journal_real_bets([again], placed_at=later.isoformat(), kickoffs={again.match: again.kickoff}, now=later)
    assert (out["recorded"], out["waiting"]) == (0, 1)
    assert _load_journal()["bets"][rows["Inter vs Milan"]["bet_id"]]["odds"] == early.best_odds


def test_a_bet_the_run_no_longer_selects_is_withdrawn_before_kickoff_only(ledger_in_tmp, clean_journal):
    """Withdrawn: a pending engine bet on a match this run priced, still to kick
    off, that it no longer selects (the team sheet moved the number). Left
    alone: a match the run did not price, the same clubs on another day, and a
    row the engine did not write."""
    from datetime import timedelta

    from scripts.betting.betting_unified import journal_real_bets

    now = _now()
    placed = _engine_bet(match="Inter vs Milan", date="2026-12-12", kickoff_in=60, now=now)
    journal_real_bets([placed], placed_at=now.isoformat(), kickoffs={placed.match: placed.kickoff}, now=now)
    engine_id = next(iter(_load_journal()["bets"]))
    # the same clubs' return fixture, and a row somebody else put in the journal
    other_day = add_bet({"match": "Inter vs Milan", "date": "2027-04-18", "market": "O/U 2.5", "selection": "Over 2.5",
                         "odds": 1.9, "stake": 10.0, "pipeline_status": "current"})
    by_hand = add_bet({"match": "Inter vs Milan", "date": "2026-12-12", "market": "PARLAY", "selection": "2-leg parlay",
                       "odds": 3.4, "stake": 5.0})

    # a run that priced another match only: no opinion on this one
    at_t20 = now + timedelta(minutes=40)
    out = journal_real_bets([], placed_at=at_t20.isoformat(), kickoffs={"Roma vs Lazio": _kickoff(30, at_t20)}, now=at_t20)
    assert out["withdrawn"] == 0 and _load_journal()["bets"][engine_id]["status"] == "pending"
    # and one with no list of what it priced withdraws nothing
    assert journal_real_bets([], now=at_t20)["withdrawn"] == 0

    out = journal_real_bets([], placed_at=at_t20.isoformat(), kickoffs={placed.match: placed.kickoff}, now=at_t20)
    assert out["withdrawn"] == 1
    bets = _load_journal()["bets"]
    assert bets[engine_id]["status"] == "superseded"
    assert bets[engine_id]["superseded_reason"] == "no longer selected before kickoff"
    assert bets[other_day]["status"] == "pending" and bets[by_hand]["status"] == "pending"


def test_a_selection_with_no_kickoff_time_is_not_journaled(ledger_in_tmp, clean_journal, caplog):
    import logging

    import scripts.betting.betting_unified as BU

    undated = _engine_bet(kickoff_in=None)
    with caplog.at_level(logging.WARNING, logger=BU.log.name):
        out = BU.journal_real_bets([undated], kickoffs={undated.match: ""})
    assert (out["recorded"], out["waiting"]) == (0, 1) and _load_journal()["bets"] == {}
    assert any("no kickoff time" in r.getMessage() and "Inter vs Milan" in r.getMessage() for r in caplog.records)


def test_the_engines_bets_have_one_writer():
    """The runner journaled the slip's bets a second time after save_report had
    (fewer fields, its own withdrawal rule, a count of what it offered)."""
    root = Path(__file__).resolve().parent.parent
    runner = (root / "scripts" / "pipeline" / "run_full_pipeline.py").read_text()
    assert "_journal_current_bets" not in runner
    assert "add_bet" not in runner and "supersede_many" not in runner
    engine = (root / "scripts" / "betting" / "betting_unified.py").read_text()
    start = engine.index("def save_bet_slip(")
    slip_writer = engine[start:engine.index("\ndef ", start + 1)]
    assert "journal_real_bets(" in slip_writer and "journal_add_bet(" not in slip_writer


def test_no_second_record_of_a_bet_is_written_or_read():
    """The journal is the record. Four more files held bets or their closing
    prices, each with its own writer and its own lookup by club names:
    placed_bets_log.json (the analytics page counted its 21 never-settled rows),
    placed_bets.json and clv_history.json (a settlement-time CLV tracker that
    gave a February bet the price of December's fixture, and a "kill-switch"
    reading it that never fired), bet_history.json (settled by typing W / L)."""
    import re

    root = Path(__file__).resolve().parent.parent
    assert not (root / "scripts" / "betting" / "clv_tracker.py").exists()
    named = re.compile(r"placed_bets_log|placed_bets\.json|clv_history\.json|bet_history\.json|clv_tracker\b")
    offenders = []
    for folder in ("scripts", "web", "features", "ml", "config", "scraper"):
        for path in (root / folder).rglob("*.py"):
            code = "\n".join(line.split("#", 1)[0] for line in path.read_text().splitlines())
            # prose may say what stood here; code may not open it
            code = re.sub(r'"""(?:.|\n)*?"""', "", code)
            if named.search(code):
                offenders.append(str(path.relative_to(root)))
    assert offenders == []

    engine = (root / "scripts" / "betting" / "betting_unified.py").read_text()
    for gone in ("get_market_clv_gate", "def record_bets", "def update_results", "load_bet_history"):
        assert gone not in engine, gone
