"""The live score check names the feeds it really compared.

The reconciler was rebuilt in July 2026 against 123 blocks of its lost
original's output stored in ``data/live/`` and this file replayed all of them.
Those files went with the 2026-12 rebuild, and the whole module had been
skipping ever since (one ``pytestmark`` over every test, the three that needed
no oracle included): the reconciler ran in the live loop with no test at all.
The rules the replay pinned are plain cases here, with no file to be missing.

Found the same day, on the first live matchday without an Odds API key: every
block said ``sources_checked: ["odds_api", "sofascore"]``, ``source:
"consensus"`` while both numbers were ESPN's (its scoreboard and its own event
list). The block names the provider each number came from, and says
"consensus" only when two different ones agree.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from scripts.data.live_reconciliation import reconcile_all_matches, reconcile_match


def _goal(minute, home, **extra):
    return {"type": "goal", "minute": minute, "is_home": home, **extra}


def _block(match):
    block = reconcile_match(match)
    assert block is not None
    return block


# --- who was compared ----------------------------------------------------------------


def test_one_provider_checked_against_itself_is_not_a_consensus():
    """The keyless live day: ESPN's scoreboard and ESPN's event list."""
    match = {
        "snapshots": [{"min": 90, "score": [2, 0], "status": "completed", "score_source": "espn"}],
        "live_events": [_goal(12, True), _goal(70, True)],
        "live_source": "espn",
    }
    block = _block(match)
    assert block["sources_checked"] == ["espn"]
    assert block["independent"] is False
    assert block["scores_agree"] is True
    assert block["score_used"] == {"home": 2, "away": 0, "source": "espn"}
    assert block["all_scores"] == {"espn_scoreboard": [2, 0], "espn_events": [2, 0]}
    assert "odds_api" not in str(block) and "sofascore" not in str(block)


def test_the_fast_tick_and_the_scoreboard_are_the_same_provider():
    match = {
        "snapshots": [{"min": 60, "score": [1, 1], "status": "second_half", "score_source": "espn_fast"}],
        "live_events": [_goal(10, True), _goal(50, False)],
        "live_source": "espn",
    }
    block = _block(match)
    assert block["sources_checked"] == ["espn"] and block["score_used"]["source"] == "espn"


def test_two_providers_that_agree_are_a_consensus():
    match = {
        "snapshots": [{"min": 60, "score": [1, 0], "status": "second_half", "score_source": "odds_api"}],
        "live_events": [_goal(10, True)],
        "live_source": "espn",
    }
    block = _block(match)
    assert block["sources_checked"] == ["odds_api", "espn"]
    assert block["independent"] is True
    assert block["score_used"]["source"] == "consensus"
    assert block["all_scores"] == {"odds_api": [1, 0], "espn": [1, 0]}


def test_a_match_from_before_the_source_fields_is_the_odds_api_and_sofascore():
    """What every stored block was fed by until September 2026."""
    match = {
        "snapshots": [{"min": 90, "score": [1, 1], "status": "completed"}],
        "live_events": [_goal(5, True), _goal(80, False)],
    }
    block = _block(match)
    assert block["sources_checked"] == ["odds_api", "sofascore"]
    assert block["score_used"] == {"home": 1, "away": 1, "source": "consensus"}
    assert block["all_scores"] == {"odds_api": [1, 1], "sofascore": [1, 1]}
    assert block["severity"] == "ok" and block["discrepancies"] == []


# --- the rules the replay pinned -------------------------------------------------------


def test_the_board_stays_primary_on_disagreement():
    match = {
        "snapshots": [{"min": 90, "score": [3, 3], "status": "completed"}],
        "live_events": [_goal(10, True)],
    }
    block = _block(match)
    assert block["score_used"] == {"home": 3, "away": 3, "source": "odds_api"}
    assert block["scores_agree"] is False
    assert block["severity"] == "critical"
    (item,) = block["discrepancies"]
    assert (item["type"], item["source"], item["reported"], item["expected"]) == (
        "score_mismatch",
        "sofascore",
        [1, 0],
        [3, 3],
    )
    assert item["message"] == "All sources disagree: sofascore reports 1-0, using odds_api 3-3 as primary"


def test_a_provider_that_contradicts_itself_is_said_as_that():
    match = {
        "snapshots": [{"min": 30, "score": [1, 0], "status": "first_half", "score_source": "espn"}],
        "live_events": [],
        "live_source": "espn",
    }
    assert _block(match)["discrepancies"] == []  # no events yet: nothing to compare
    match["live_events"] = [_goal(10, True), _goal(25, True)]
    block = _block(match)
    assert block["scores_agree"] is False and block["score_used"]["source"] == "espn"
    assert block["discrepancies"][0]["message"] == (
        "ESPN lists goals for 2-0 under its own score of 1-0: using the score"
    )


def test_an_own_goal_is_the_other_sides():
    """``is_home`` marks the scorer's side."""
    match = {
        "snapshots": [{"min": 40, "score": [0, 1], "status": "first_half"}],
        "live_events": [_goal(30, True, goal_type="ownGoal")],
    }
    block = _block(match)
    assert block["scores_agree"] is True and block["all_scores"]["sofascore"] == [0, 1]


def test_the_score_is_the_last_snapshot_that_carries_one():
    match = {
        "snapshots": [
            {"min": 10, "score": [0, 0], "status": "first_half"},
            {"min": 55, "score": [2, 1], "status": "second_half"},
            {"min": 56, "status": "second_half"},  # a snapshot with no score
        ]
    }
    assert _block(match)["score_used"] == {"home": 2, "away": 1, "source": "odds_api"}


def test_events_need_to_have_arrived_an_id_is_not_enough():
    match = {
        "snapshots": [{"min": 20, "score": [1, 0], "status": "first_half"}],
        "sofascore_id": 12345,
    }
    block = _block(match)
    assert block["sources_checked"] == ["odds_api"] and block["independent"] is False
    assert block["score_used"]["source"] == "odds_api"


def test_a_match_with_no_score_is_not_reconciled():
    assert reconcile_match({"snapshots": []}) is None
    assert reconcile_match({"snapshots": [{"min": 3, "status": "first_half"}]}) is None
    assert reconcile_match({}) is None


def test_an_event_past_the_half_says_the_status_is_behind_and_costs_no_agreement():
    """The one oracle case: 'first_half' on the board, events at 90'."""
    match = {
        "snapshots": [{"min": 44, "score": [1, 0], "status": "first_half", "score_source": "espn"}],
        "live_events": [_goal(20, True), {"type": "card", "minute": 90, "is_home": False}],
        "live_source": "espn",
    }
    block = _block(match)
    assert block["scores_agree"] is True and block["severity"] == "info"
    (item,) = block["discrepancies"]
    assert (item["type"], item["status"], item["status_source"], item["latest_event_minute"]) == (
        "status_mismatch",
        "first_half",
        "espn",
        90,
    )
    assert item["message"].startswith("ESPN says 'first_half' but ESPN has events at 90'")
    # second half has no bound: the same events are no finding there
    match["snapshots"][0]["status"] = "second_half"
    assert _block(match)["discrepancies"] == []


def test_checked_at_is_utc_aware():
    """Repo rule: all persisted timestamps are UTC-aware ISO strings."""
    block = _block({"snapshots": [{"min": 1, "score": [0, 0], "status": "first_half"}]})
    stamp = datetime.fromisoformat(block["checked_at"])
    assert stamp.tzinfo is not None and stamp.utcoffset() == timedelta(0)


def test_every_match_of_the_day_is_reconciled_and_the_items_are_counted():
    """The contract with live_monitor.poll_once: a count back, the day mutated,
    and one match that cannot be read does not sink the others."""
    matchday = {
        "matches": {
            "A vs B": {
                "snapshots": [{"min": 90, "score": [3, 3], "status": "completed"}],
                "live_events": [_goal(10, True)],
            },  # one mismatch
            "C vs D": {
                "snapshots": [{"min": 44, "score": [1, 0], "status": "first_half"}],
                "live_events": [_goal(20, True), _goal(90, False)],
            },  # mismatch + status
            "E vs F": {"snapshots": [{"min": 30, "score": [0, 0], "status": "first_half"}]},
            "G vs H": {"snapshots": []},  # nothing to reconcile
            "I vs J": {"snapshots": [{"min": 5, "score": ["x", 0]}]},  # unreadable
        }
    }
    assert reconcile_all_matches(matchday) == 3
    blocks = {key: "reconciliation" in match for key, match in matchday["matches"].items()}
    assert blocks == {"A vs B": True, "C vs D": True, "E vs F": True, "G vs H": False, "I vs J": False}
