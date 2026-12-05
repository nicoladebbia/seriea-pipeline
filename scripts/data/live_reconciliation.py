"""Reconciliation of a live match's score against its own goal events.

Compares the score on the board (the last scored snapshot; always the one
used) against the goals counted from the match's live events, and records the
outcome on each match under ``reconciliation``. Called by
``scripts/data/live_monitor.py`` once per polling cycle; the return value is
only logged, never gated on.

**The block names the feeds that really delivered the two numbers**
(2026-12-05). The snapshot carries ``score_source`` and the match
``live_source``; the block used to call them "odds_api" and "sofascore"
whoever they were. On the keyless profile both are ESPN (its scoreboard and
its match summary): every match of the first live day read "odds_api and
sofascore agree, consensus" over one provider checked against itself.
``independent`` says whether two different providers were compared, and
"consensus" is said only then. A snapshot or a match from before those fields
existed is the Odds API and Sofascore, which is what they were.

History: rebuilt 2026-07-16 against 123 output blocks of the original (lost)
module stored in ``data/live/*.json`` and replay-verified against all of them
(AUGUST_RUNBOOK.md 3b). Those files went with the 2026-12 rebuild, so the
replay cannot be run again; the rules it pinned are kept in
``tests/test_live_reconciliation.py`` as plain cases. Two deliberate deviations
from the recovered spec, both evidence-backed at the time:

* The board score is read from the **last scored snapshot**, not from
  ``_last_home_score``/``_last_away_score`` as the spec claimed. Those keys were
  absent from 45 of the 123 persisted blocks; the snapshot reproduced all 123.
* ``timing_mismatch`` is **not implemented**. Its trigger is unrecovered: two
  hypothesis families were swept against the oracle and both refuted (see
  ``_TIMING_MISMATCH_NOT_IMPLEMENTED``). It is ``info`` severity and does not
  affect ``scores_agree``, so omitting it is the safe default.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

log = logging.getLogger(__name__)

# Statuses that imply an upper bound on the match clock. An event past the
# bound means the status feed is lagging.
# Derived from a single oracle case (first_half + events at 90'); no stored block
# exercised any other status, so only these two are checked.
_STATUS_MAX_MINUTE = {"first_half": 45, "half_time": 45}

# What a snapshot / a match from before the source fields existed was fed by.
_LEGACY_SCORE_SOURCE = "odds_api"
_LEGACY_EVENTS_SOURCE = "sofascore"
_SOURCE_LABELS = {"odds_api": "Odds API", "sofascore": "Sofascore", "espn": "ESPN",
                  "football_data": "Football-Data", "fotmob": "FotMob"}

# Why timing_mismatch is absent, so nobody re-runs the search:
#   Truth flags 5 of 104 Sofascore goals in dual-source matches.
#   (1) "goal aligns if an odds_api score change falls within TOL minutes",
#       TOL swept 0..15: flags 98 at 0' and 26 at 15'. Wrong shape, not a mistuning.
#   (2) (1) plus a coverage guard skipping goals before the first snapshot minute
#       (motivated by Cagliari-Napoli: goal at 2', snapshots start at 9' with the
#       score already 0-1, and truth does NOT flag it): best case TOL=6 catches
#       5/5 but still drags in 39 false positives.
# Both refuted against the full oracle. Do not ship a tolerance window.
_TIMING_MISMATCH_NOT_IMPLEMENTED = True


def _provider(source: Any, default: str) -> str:
    """The provider behind a source tag: "espn_fast" and "espn" are both ESPN."""
    name = str(source or default)
    return "espn" if name.startswith("espn") else name


def _label(provider: str) -> str:
    return _SOURCE_LABELS.get(provider, provider)


def _board(match: dict[str, Any]) -> tuple[list[int], str] | None:
    """The score on the board and the provider it came from: the most recent
    snapshot carrying a score."""
    for snap in reversed(match.get("snapshots") or []):
        score = snap.get("score")
        if score:
            return [int(score[0]), int(score[1])], _provider(snap.get("score_source"), _LEGACY_SCORE_SOURCE)
    return None


def _board_status(match: dict[str, Any]) -> str | None:
    for snap in reversed(match.get("snapshots") or []):
        if snap.get("status"):
            return str(snap["status"])
    return match.get("status")


def _goal_events(match: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in (match.get("live_events") or []) if e.get("type") == "goal"]


def _events_score(match: dict[str, Any]) -> list[int]:
    """Goals counted from the live events, grouped by the side credited.

    ``is_home`` marks the *scorer's* side, so an own goal credits the opponent.
    """
    home = away = 0
    for event in _goal_events(match):
        credited_home = bool(event.get("is_home"))
        if event.get("goal_type") == "ownGoal":
            credited_home = not credited_home
        if credited_home:
            home += 1
        else:
            away += 1
    return [home, away]


def _latest_event_minute(match: dict[str, Any]) -> int:
    return max((e.get("minute") or 0) for e in (match.get("live_events") or [])) if match.get("live_events") else 0


def reconcile_match(match: dict[str, Any]) -> dict[str, Any] | None:
    """Build the reconciliation block for one match, or None if unreconcilable."""
    board = _board(match)
    if board is None:
        return None
    board_score, board_source = board

    sources = [board_source]
    all_scores: dict[str, list[int]] = {board_source: board_score}
    discrepancies: list[dict[str, Any]] = []

    # The events join the comparison only once a feed has actually delivered
    # some: a bare sofascore_id is not enough (2 oracle blocks had the id and no
    # events).
    if match.get("live_events"):
        events_source = _provider(match.get("live_source"), _LEGACY_EVENTS_SOURCE)
        same_provider = events_source == board_source
        events_score = _events_score(match)
        if same_provider:
            # One provider's scoreboard against its own event list: a check
            # that the two fit, not a second opinion.
            all_scores = {f"{board_source}_scoreboard": board_score, f"{events_source}_events": events_score}
        else:
            sources.append(events_source)
            all_scores[events_source] = events_score

        if events_score != board_score:
            if same_provider:
                message = (
                    f"{_label(events_source)} lists goals for {events_score[0]}-{events_score[1]} "
                    f"under its own score of {board_score[0]}-{board_score[1]}: using the score"
                )
            else:
                message = (
                    f"All sources disagree: {events_source} reports {events_score[0]}-{events_score[1]}, "
                    f"using {board_source} {board_score[0]}-{board_score[1]} as primary"
                )
            discrepancies.append({
                "type": "score_mismatch",
                "severity": "critical",
                "source": events_source,
                "reported": events_score,
                "expected": board_score,
                "message": message,
            })

        status = _board_status(match)
        max_minute = _STATUS_MAX_MINUTE.get(status or "")
        latest_minute = _latest_event_minute(match)
        if max_minute is not None and latest_minute > max_minute:
            discrepancies.append({
                "type": "status_mismatch",
                "severity": "info",
                "status": status,
                "status_source": board_source,
                "latest_event_minute": latest_minute,
                "message": (
                    f"{_label(board_source)} says '{status}' but {_label(events_source)} has events at "
                    f"{latest_minute}' — status may be lagging"
                ),
            })

    scores_agree = not any(d["type"] == "score_mismatch" for d in discrepancies)
    severities = {d["severity"] for d in discrepancies}
    severity = "critical" if "critical" in severities else "info" if severities else "ok"
    independent = len(sources) > 1

    return {
        "scores_agree": scores_agree,
        "sources_checked": sources,
        # True only when two different providers were compared.
        "independent": independent,
        "discrepancies": discrepancies,
        "score_used": {
            "home": board_score[0],
            "away": board_score[1],
            # The board's provider is primary on any disagreement; "consensus"
            # only when a second provider was checked and agreed.
            "source": "consensus" if independent and scores_agree else board_source,
        },
        "all_scores": all_scores,
        "severity": severity,
        "checked_at": datetime.now(UTC).isoformat(),
    }


def reconcile_all_matches(matchday: dict[str, Any]) -> int:
    """Reconcile every match in ``matchday`` in place.

    Returns the number of discrepancy *items* found (not the number of matches
    carrying them); the caller only logs it.
    """
    total = 0
    for key, match in (matchday.get("matches") or {}).items():
        try:
            block = reconcile_match(match)
        except Exception as exc:  # noqa: BLE001 - one bad match must not sink the cycle
            log.warning("Reconciliation failed for %s: %s", key, exc)
            continue
        if block is None:
            continue
        match["reconciliation"] = block
        total += len(block["discrepancies"])
    return total
