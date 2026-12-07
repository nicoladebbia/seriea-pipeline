"""Live bet commentary + settlement against the REAL journal shapes.

The pre-2026-08-31 code compared market literals ('totals', 'btts') and bare
selection tokens ('yes', '1X') that NEVER matched what the journal actually
writes ('O/U 2.5', 'BTTS No', '1X (Home or Draw)', 'DNB Home', 'Away -0.2') —
so commentary fell through to 'in play' and check_bet_settlement returned None
for every real bet. These tests pin the real shapes.
"""

import json
from datetime import UTC, datetime

import pytest

from scripts.betting.live_bet_context import (
    _check_winning,
    _generate_commentary as g,
    get_match_bet_context,
    on_this_fixture,
    resolve_bet_line,
)
from scripts.data.live_monitor import _fixture_day, check_bet_settlement

# ─── Whose bets a live card names ────────────────────────────────────────────
#
# A fixture comes round every season. On 5-6 December 2026, with no bet placed
# since the rebuild, the live cards said "You have 3 bet(s) on this match"
# (Lazio v Atalanta), "Full time, bets won, +EUR 60.26" (Genoa v Torino) and
# "bets lost, EUR -9.43" (Milan v Parma): each one a bet on last season's
# meeting of the same two clubs, found by the clubs alone.


def _journal(tmp_path, monkeypatch, rows):
    from scripts.betting import bet_journal

    path = tmp_path / "bet_journal.json"
    path.write_text(json.dumps({"metadata": {}, "bets": {row["bet_id"]: row for row in rows}}))
    monkeypatch.setattr(bet_journal, "JOURNAL_PATH", path)
    return path


def _row(bet_id, date, status, **more):
    return {"bet_id": bet_id, "match": "Milan vs Parma", "date": date, "market": "BTTS", "selection": "BTTS Yes",
            "odds": 2.27, "stake": 9.43, "status": status, **more}


LAST_SEASONS = _row("2026-02-22_Milan_vs_Parma_BTTS_BTTS_YES", "2026-02-22", "lost", profit=-9.43)
SUPERSEDED = _row("2026-03-01_Milan_vs_Parma_OU_2.5_OVER_2.5", "2026-03-01", "superseded", market="O/U 2.5",
                  selection="Over 2.5")
KICKOFF = "2026-12-06T19:45:00Z"


def test_a_bet_on_last_seasons_meeting_is_not_a_bet_on_this_match(tmp_path, monkeypatch):
    _journal(tmp_path, monkeypatch, [LAST_SEASONS, SUPERSEDED])
    ctx = get_match_bet_context("Milan vs Parma", 1, 0, 90, match_day=KICKOFF)
    assert ctx["has_bets"] is False and ctx["bets"] == [] and ctx["total_stake"] == 0
    # the names as the feed spells them, and a day instead of a kickoff
    assert get_match_bet_context("AC Milan vs Parma", 1, 0, 90, match_day="2026-12-06")["has_bets"] is False


def test_this_matchs_own_bet_is_named_pending_or_already_settled(tmp_path, monkeypatch):
    mine = _row("2026-12-06_Milan_vs_Parma_OU_2.5_OVER_2.5", "2026-12-06", "pending", market="O/U 2.5",
                selection="Over 2.5", stake=5.0)
    _journal(tmp_path, monkeypatch, [LAST_SEASONS, SUPERSEDED, mine])
    ctx = get_match_bet_context("AC Milan vs Parma", 1, 0, 60, match_day=KICKOFF)
    assert [(b["market"], b["stake"]) for b in ctx["bets"]] == [("O/U 2.5", 5.0)] and ctx["total_stake"] == 5.0

    # the settlement job got there before the full-time card: the bet is still this match's
    _journal(tmp_path, monkeypatch, [LAST_SEASONS, dict(mine, status="lost", profit=-5.0)])
    ctx = get_match_bet_context("Milan vs Parma", 1, 0, 90, match_day=KICKOFF)
    assert [(b["market"], b["is_winning"]) for b in ctx["bets"]] == [("O/U 2.5", False)]


def test_the_day_rule_is_the_journals_and_fails_closed():
    mine = _row("x", "2026-12-06", "pending")
    assert on_this_fixture(mine, "Milan vs Parma", KICKOFF)
    assert on_this_fixture(mine, "Milan vs Parma", "2026-12-07T00:30:00Z"), "a kickoff past midnight UTC"
    assert not on_this_fixture(mine, "Parma vs Milan", KICKOFF), "the return match is another match"
    assert not on_this_fixture(mine, "Milan vs Parma", "2027-02-14T14:00:00Z")
    assert not on_this_fixture(dict(mine, date=None), "Milan vs Parma", KICKOFF), "a row that names no day"
    assert not on_this_fixture(mine, "Milan vs Parma", "kickoff unknown"), "a kickoff nobody can read"


def test_with_no_kickoff_on_the_entry_the_match_is_one_of_todays(tmp_path, monkeypatch):
    """The backup score feed gives a match no kickoff time. The match is being
    played now, so a bet dated today is its bet and last season's is not."""
    from scripts.utils.match_timing import now_utc

    assert _fixture_day({"commence_time": ""}) is None and _fixture_day(None) is None
    assert _fixture_day({"commence_time": KICKOFF}) == KICKOFF
    today = _row("today", now_utc().strftime("%Y-%m-%d"), "pending")
    never_settled = _row("old", "2026-02-22", "pending", stake=30.0)  # a row of last season left open
    _journal(tmp_path, monkeypatch, [LAST_SEASONS, never_settled, today])
    ctx = get_match_bet_context("Milan vs Parma", 0, 0, 10, match_day=_fixture_day({"commence_time": ""}))
    assert len(ctx["bets"]) == 1 and ctx["total_stake"] == 9.43


def test_a_bet_the_engine_withdrew_before_kickoff_is_not_a_bet_on_the_match(tmp_path, monkeypatch):
    """Over 1.5 withdrawn at T-30 and Over 2.5 ticketed in its place: one bet
    rides on the match. A superseded row has no stake and is never settled;
    the card counted both and added the withdrawn stake to the full-time P&L."""
    from scripts.data import live_monitor

    withdrawn = _row("w", "2026-12-06", "superseded", market="O/U 1.5", selection="Over 1.5", stake=7.0)
    ticket = _row("t", "2026-12-06", "pending", market="O/U 2.5", selection="Over 2.5", stake=5.0)
    _journal(tmp_path, monkeypatch, [withdrawn, ticket])
    ctx = get_match_bet_context("Milan vs Parma", 2, 0, 70, match_day=KICKOFF)
    assert [(b["market"], b["stake"]) for b in ctx["bets"]] == [("O/U 2.5", 5.0)] and ctx["total_stake"] == 5.0
    assert [b["bet_id"] for b in live_monitor._load_active_bets()] == ["t"], "the tracker reads the same rows"

    # with nothing else on the match there is no bet at all
    _journal(tmp_path, monkeypatch, [withdrawn])
    assert get_match_bet_context("Milan vs Parma", 2, 0, 70, match_day=KICKOFF)["has_bets"] is False


def test_a_tracked_row_with_no_bet_of_this_fixture_behind_it_is_dropped(tmp_path, monkeypatch):
    """/live "Your Bets", the chat's live answer and Telegram /live read
    ``bet_tracking``. The list was append-only: the rows written on 5-6 December
    for last season's bets stayed for the rest of the day."""
    from scripts.betting.live_bet_context import _fuzzy_match_key
    from scripts.data import live_monitor

    mine = _row("mine", "2026-12-06", "lost", market="O/U 2.5", selection="Over 2.5", profit=-5.0)
    still_open = _row("open", "2026-12-06", "pending", market="O/U 1.5", selection="Over 1.5")
    journal = _journal(tmp_path, monkeypatch, [LAST_SEASONS, SUPERSEDED, mine, still_open])
    decided = {"match": "Milan vs Parma", "market": "O/U 2.5", "selection": "Over 2.5", "status": "lost",
               "decided_at_minute": 90}
    riding = {"match": "Milan vs Parma", "market": "O/U 1.5", "selection": "Over 1.5", "status": "open"}
    matchday = {
        "matches": {"AC Milan vs Parma": {"commence_time": KICKOFF, "snapshots": [], "status": "completed"}},
        "bet_tracking": [
            {"match": "AC Milan vs Parma", "market": "BTTS", "selection": "BTTS Yes", "status": "lost"},
            dict(decided),
            dict(riding),
            {"match": "Roma vs Lazio", "market": "O/U 2.5", "selection": "Over 2.5", "status": "open"},
        ],
    }
    norm_map = {_fuzzy_match_key(k): k for k in matchday["matches"]}
    dropped = live_monitor._drop_rows_of_other_fixtures(matchday, norm_map, _fuzzy_match_key, on_this_fixture)
    # last season's BTTS bet and a match the loop does not track go; this
    # match's own bets stay, the open one and the one the settlement job
    # graded, as they were written
    assert dropped == 2
    assert matchday["bet_tracking"] == [decided, riding]


@pytest.mark.parametrize("damage", [
    '{"metadata": {}, "bets": {"mine": {"bet_id": "mine", "match": "Mil',  # cut off mid-write
    "[]",
    "",
    # it parses, and it is not a journal: a hand edit that leaves the wrong shape
    '{"metadata": {}, "bets": []}',
    '{"metadata": {}, "bets": {"mine": null}}',
    '{"metadata": [], "bets": {}}',
])
def test_a_journal_nobody_can_read_drops_no_tracked_row(tmp_path, monkeypatch, damage):
    """Through the journal's OWN reader, on a file as a cut-off write leaves it.

    The first version of the cut was tested on a stand-in reader that raised.
    The real one answers "no bets" for a damaged file and never raises, so
    every row had "no bet behind it": the next poll would have emptied /live
    "Your Bets", with the minute and the score each bet was decided at."""
    from scripts.betting import bet_journal
    from scripts.betting.live_bet_context import _fuzzy_match_key
    from scripts.data import live_monitor

    journal = _journal(tmp_path, monkeypatch, [])
    journal.write_text(damage)
    assert bet_journal.get_settled_bets() == [], "a plain reader is still answered"
    with pytest.raises(bet_journal.JournalUnreadable):
        bet_journal.get_settled_bets(strict=True)
    with pytest.raises(bet_journal.JournalUnreadable):
        bet_journal.get_pending_bets(strict=True)

    rows = [{"match": "Milan vs Parma", "market": "O/U 2.5", "selection": "Over 2.5", "status": "lost",
             "decided_at_minute": 90, "score_when_decided": "1-0"}]
    matchday = {"matches": {"AC Milan vs Parma": {"commence_time": KICKOFF, "snapshots": []}},
                "bet_tracking": [dict(row) for row in rows]}
    norm_map = {_fuzzy_match_key(k): k for k in matchday["matches"]}
    assert live_monitor._drop_rows_of_other_fixtures(matchday, norm_map, _fuzzy_match_key, on_this_fixture) == 0
    assert matchday["bet_tracking"] == rows

    # the whole tracker, as the poll calls it: no row lost, nothing raised
    assert live_monitor._track_bets(matchday, datetime.now(UTC)) == []
    assert matchday["bet_tracking"] == rows
    # and a writer does not save over the file
    with pytest.raises(bet_journal.JournalUnreadable):
        bet_journal._save_journal(bet_journal._load_journal())
    assert journal.read_text() == damage

    # no journal at all is an empty one: nothing stands behind the row
    journal.unlink()
    assert live_monitor._drop_rows_of_other_fixtures(matchday, norm_map, _fuzzy_match_key, on_this_fixture) == 1
    assert matchday["bet_tracking"] == []


def test_a_poll_whose_bet_tracker_raises_still_keeps_what_it_did(monkeypatch):
    """The cards a poll sends are latched on the matchday in memory and reach
    the disk at the poll's save. A tracker that raised skipped the save: the
    next poll loaded the matchday of before the cards and sent the full-time
    card again, and again at every poll while it went on raising."""
    from scripts.data import live_monitor as LM
    from scripts.pipeline import notify as N

    on_disk = {"date": "2026-12-06", "polls": 0, "api_calls": 0, "bet_tracking": [],
               "matches": {"Milan vs Parma": {"status": "completed", "final_score": [1, 0], "snapshots": [],
                                              "league": "serie_a", "commence_time": KICKOFF}}}
    sent: list[dict] = []

    def save(matchday):
        on_disk.clear()
        on_disk.update(json.loads(json.dumps(matchday)))

    monkeypatch.setattr(LM, "get_odds_api_key", lambda: "test-key")
    monkeypatch.setattr(LM, "load_matchday", lambda *a, **k: json.loads(json.dumps(on_disk)))
    monkeypatch.setattr(LM, "save_matchday", save)
    monkeypatch.setattr(LM, "fetch_live_scores_all_leagues", lambda *a, **k: [])
    monkeypatch.setattr(LM, "fetch_live_odds_all_leagues", lambda *a, **k: [])
    monkeypatch.setattr(LM, "espn_scores_all_leagues", lambda now: ([], True))
    monkeypatch.setattr(LM, "_fetch_footballdata_scores", lambda *a, **k: {})
    monkeypatch.setattr(LM, "_leagues_with_active_matches", lambda *a, **k: set())
    monkeypatch.setattr(LM, "_get_bet_context", lambda *a, **k: {"has_bets": False, "bets": []})
    monkeypatch.setattr(LM, "_goal_ping_mode", lambda: "serie_a")
    monkeypatch.setattr(N, "notify_full_time", lambda **kw: sent.append(kw) or {})

    def broken(matchday, now):
        raise RuntimeError("the tracker met something it cannot handle")

    monkeypatch.setattr(LM, "_track_bets", broken)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="cannot handle"):  # the poll still fails, and the loop logs it
            LM.poll_once()
    assert len(sent) == 1, "the full-time card went out once, not at every poll"
    assert on_disk["matches"]["Milan vs Parma"]["_ft_notified"] is True


def test_the_live_loop_asks_for_the_fixture_wherever_it_asks_for_bets():
    """Three cards and the bet tracker ask "which bets ride on this match":
    each passes the match's own kickoff, and nothing matches a bet by the two
    clubs alone again."""
    import inspect

    from scripts.betting import live_bet_context
    from scripts.data import live_monitor

    source = inspect.getsource(live_monitor)
    calls = [line.strip() for line in source.splitlines() if "_get_bet_context(" in line and "def " not in line]
    assert len(calls) == 3, calls
    blocks = source.split("_get_bet_context(")[2:]  # after the definition
    assert all("match_day=_fixture_day(" in block[:400] for block in blocks)
    assert "on_this_fixture(bet, mk_resolved, _fixture_day(match_entry))" in source
    assert "_drop_rows_of_other_fixtures(matchday, norm_map, _fuzzy_match_key" in inspect.getsource(
        live_monitor._track_bets)
    assert "_track_bets(matchday, now)" in inspect.getsource(live_monitor.poll_once)
    assert not hasattr(live_bet_context, "_find_match_bets")
    assert not hasattr(live_bet_context, "_load_match_bets_including_settled")


# ─── The user's worked example ───────────────────────────────────────────────

def test_over_25_at_1_0_says_two_more_goals():
    """'if we bet over 2.5, and we get 1-0 then it tells me hey, 2 goals remaining'"""
    out = g("O/U 2.5", "Over 2.5", 1, 0, 55)
    assert "needs 2 more goals" in out
    assert "35 min" in out  # 90 - 55


# ─── Totals commentary ───────────────────────────────────────────────────────

def test_over_covered():
    assert g("O/U 2.5", "Over 2.5", 2, 1, 70) == "COVERED"


def test_over_integer_line_push_zone():
    out = g("O/U 2.0", "Over 2.0", 1, 1, 60)
    assert "PUSH zone" in out and "stake refunded" in out


def test_under_integer_line_push_zone():
    out = g("O/U 2.0", "Under 2.0", 1, 1, 70)
    assert "PUSH zone" in out


def test_under_busted():
    assert g("O/U 2.5", "Under 2.5", 2, 1, 50) == "BUSTED"


def test_under_on_track_margin():
    out = g("O/U 3.5", "Under 3.5", 1, 0, 60)
    assert "ON TRACK" in out


def test_over_quarter_75_half_won():
    out = g("O/U 2.75", "Over 2.75", 2, 1, 60)
    assert "HALF WON" in out


def test_line_falls_back_to_market_string():
    # Selection without a number — line must come from the market
    out = g("O/U 2.5", "Over", 1, 0, 55)
    assert "needs 2 more goals" in out


# ─── 1X2 / DC / DNB / BTTS commentary (real selection strings) ───────────────

def test_1x2_home_winning():
    assert g("1X2", "Home", 2, 0, 80) == "WINNING"


def test_dc_real_selection_shape():
    assert "LOSING" in g("DC", "1X (Home or Draw)", 0, 1, 60)
    assert g("DC", "1X (Home or Draw)", 1, 0, 60) == "ON TRACK"


def test_dnb_draw_is_push_not_generic():
    out = g("DNB", "DNB Home", 1, 1, 80)
    assert "PUSH" in out and "refunded" in out
    assert _check_winning("DNB", "DNB Home", 1, 1) is None


def test_btts_real_selection_shape():
    assert "ON TRACK" in g("BTTS", "BTTS No", 1, 0, 30)
    assert g("BTTS", "BTTS No", 1, 1, 30) == "BUSTED"
    assert g("BTTS", "BTTS Yes", 1, 1, 30) == "HIT"


# ─── AH quarter lines (journal rounds the selection: 'AH 0.25' -> 'Away -0.2') ──

def test_ah_line_magnitude_from_market_sign_from_selection():
    assert resolve_bet_line("AH 0.25", "Away -0.2") == -0.25
    assert resolve_bet_line("AH 1.75", "Home +1.8") == 1.75
    assert resolve_bet_line("AH -1.0", "Away +1.0") == 1.0
    assert resolve_bet_line("spreads", "HOME +0") == 0.0


def test_ah_quarter_half_loss_position():
    out = g("AH 0.25", "Away -0.2", 1, 1, 50)
    assert "HALF LOSS" in out


def test_spreads_level_is_push_position():
    out = g("spreads", "HOME +0", 0, 0, 40)
    assert "PUSH" in out


# ─── Player props (structural — for when SoT/passes activate) ────────────────

_PS = {"home": [{"name": "Lautaro Martínez", "shots_on_target": 1}], "away": []}


def test_player_prop_live_stat_accent_insensitive():
    out = g("Shots on Target", "Lautaro Martinez Over 1.5", 0, 0, 30, player_stats=_PS)
    assert "needs 1 more" in out and "Martínez" in out


def test_player_prop_hit():
    ps = {"home": [{"name": "Lautaro Martínez", "shots_on_target": 3}], "away": []}
    out = g("Shots on Target", "Lautaro Martinez Over 1.5", 0, 0, 30, player_stats=ps)
    assert "HIT" in out


def test_player_prop_graceful_without_stats():
    out = g("Shots on Target", "Lautaro Martinez Over 1.5", 0, 0, 30)
    assert "not tracked yet" in out


# ─── check_bet_settlement with real journal shapes ───────────────────────────

@pytest.mark.parametrize("bet,score,completed,expected", [
    ({"market": "O/U 2.5", "selection": "Over 2.5"}, (2, 1), True, "won"),
    ({"market": "O/U 2.5", "selection": "Over 2.5"}, (1, 0), True, "lost"),
    ({"market": "O/U 2.0", "selection": "Under 2.0"}, (1, 1), True, "push"),
    ({"market": "O/U 2.75", "selection": "Over 2.75"}, (2, 1), True, "half_won"),
    ({"market": "O/U 2.75", "selection": "Under 2.75"}, (2, 1), True, "half_lost"),
    ({"market": "1X2", "selection": "Home"}, (2, 0), True, "won"),
    ({"market": "DC", "selection": "1X (Home or Draw)"}, (1, 1), True, "won"),
    ({"market": "DC", "selection": "1X (Home or Draw)"}, (0, 1), True, "lost"),
    ({"market": "DNB", "selection": "DNB Home"}, (1, 1), True, "push"),
    ({"market": "DNB", "selection": "DNB Home"}, (2, 1), True, "won"),
    ({"market": "BTTS", "selection": "BTTS No"}, (1, 0), True, "won"),
    ({"market": "BTTS", "selection": "BTTS No"}, (1, 1), True, "lost"),
    ({"market": "AH 0.25", "selection": "Away -0.2"}, (1, 1), True, "half_lost"),
    ({"market": "AH -1.0", "selection": "Away +1.0"}, (0, 1), True, "won"),
    ({"market": "spreads", "selection": "HOME +0"}, (1, 1), True, "push"),
])
def test_settlement_real_shapes(bet, score, completed, expected):
    assert check_bet_settlement(bet, score[0], score[1], 90, completed) == expected


def test_settlement_over_live_states():
    bet = {"market": "O/U 2.5", "selection": "Over 2.5"}
    # 3-0 live -> virtually won
    assert check_bet_settlement(bet, 3, 0, 60, False) == "virtually_won"
    # 0-0 at 86' needing 3 -> virtually lost
    assert check_bet_settlement(bet, 0, 0, 86, False) == "virtually_lost"
    # 1-0 at 86' needing 2 -> still open
    assert check_bet_settlement(bet, 1, 0, 86, False) is None


# ─── Goal-ping gating: bet-games only ────────────────────────────────────────

def _goal_event(minute=30):
    return {"type": "goal", "minute": minute, "player": "Someone",
            "is_home": True, "goal_type": "regular"}


def _run_notifications(monkeypatch, has_bets):
    import scripts.data.live_monitor as lm
    import scripts.pipeline.notify as notify_mod

    calls = []
    monkeypatch.setattr(notify_mod, "notify_goal",
                        lambda **kw: calls.append(("goal", kw)))
    monkeypatch.setattr(notify_mod, "notify",
                        lambda *a, **kw: calls.append(("notify", a, kw)))
    ctx = {"has_bets": has_bets, "total_stake": 5.0 if has_bets else 0.0,
           "bets": ([{"market": "O/U 2.5", "selection": "Over 2.5", "odds": 1.9,
                      "stake": 5.0, "commentary": "needs 2 more goals",
                      "is_winning": None}] if has_bets else [])}
    monkeypatch.setattr(lm, "_get_bet_context", lambda *a, **kw: ctx)
    # these tests describe the "bets" ping mode; the default has been "all"
    # since bee4aae (every tracked match pings) — test_live_fast_tick covers it
    monkeypatch.setattr(lm, "_goal_ping_mode", lambda: "bets")

    match_data = {"home_team": "Inter", "away_team": "Milan", "snapshots": []}
    lm._send_live_event_notifications("Inter vs Milan", match_data,
                                      old_events=[], new_events=[_goal_event()])
    return calls


def test_goal_ping_suppressed_without_bets(monkeypatch):
    assert _run_notifications(monkeypatch, has_bets=False) == []


def test_goal_ping_fires_with_bets(monkeypatch):
    calls = _run_notifications(monkeypatch, has_bets=True)
    assert any(c[0] == "goal" for c in calls)
