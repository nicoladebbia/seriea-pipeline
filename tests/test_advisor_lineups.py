"""What the advisor's model is told about a match's line-ups.

`_tool_get_match_prediction` handed the predicted line-up file's `formation`
through as it found it. The file's formation is a dict since the predictor was
rewritten (predicted shape, how often, the alternatives), so the model was
given a dict where a shape was meant, and every man of the eleven with twelve
fields it never needed.
"""

from __future__ import annotations

import json

import pytest

from web import advisor


def _man(pid: int, name: str, label: str, start_pct: float | None) -> dict:
    return {
        "name": name,
        "player_id": pid,
        "position": "M",
        "position_label": label,
        "shirt_number": pid,
        "start_pct": start_pct,
        "status": "certain" if start_pct else None,
        "started_last": True,
        "starts_last_5": 5,
        "season_minutes": 900,
        "season_goals": 1,
        "season_yellows": 2,
        "xg_per90": 0.2,
    }


def _club(team: str, shape: str, start_pct: float | None, unavailable: list[dict] | None = None) -> dict:
    return {
        "team": team,
        "formation": {"predicted": shape, "confidence": 0.8, "based_on_matches": 10, "alternatives": [], "history": []},
        "predicted_xi": [_man(i, f"{team} {i}", "CM", start_pct) for i in range(1, 12)],
        "bench": [],
        "unavailable": unavailable or [],
        "provisional": False,
    }


@pytest.fixture
def upcoming(tmp_path, monkeypatch):
    monkeypatch.setattr(advisor, "UPCOMING_DIR", tmp_path)
    (tmp_path / "predictions.json").write_text(
        json.dumps(
            {
                "predictions": [
                    {
                        "match": "Inter vs Torino",
                        "home_team": "Inter",
                        "away_team": "Torino",
                        "date": "2026-12-06",
                        "probabilities": {"home": 0.7, "draw": 0.2, "away": 0.1},
                    }
                ]
            }
        )
    )
    return tmp_path


def _lineups(upcoming, gate_passed: bool, start_pct: float | None) -> dict:
    banned = [
        {
            "name": "Inter 9",
            "player_id": 9,
            "position": "F",
            "reason": "Suspension",
            "description": "Yellow card no. 5 v Genoa",
            "type": "suspended",
            "expected_return": None,
            "source": "match record",
        }
    ]
    (upcoming / "lineup_predictions.json").write_text(
        json.dumps(
            {
                "gate": {"1": {"passed": gate_passed}},
                "matches": {
                    "Inter vs Torino": {
                        "match": "Inter vs Torino",
                        "home_lineup": _club("Inter", "3-5-2", start_pct, banned),
                        "away_lineup": _club("Torino", "4-2-3-1", start_pct),
                    }
                },
            }
        )
    )
    answer = json.loads(advisor._tool_get_match_prediction({"home_team": "Inter", "away_team": "Torino"}))
    return answer["lineups"]


def test_a_predicted_line_up_reaches_the_model_as_a_shape_eleven_men_and_who_is_out(upcoming):
    lineups = _lineups(upcoming, gate_passed=True, start_pct=93.0)
    assert lineups["source"] == "predicted" and lineups["start_pct_measured"] is True
    assert (lineups["home_formation"], lineups["away_formation"]) == ("3-5-2", "4-2-3-1")  # a shape, not the file's dict
    assert lineups["home_lineup"][0] == {"name": "Inter 1", "position": "CM", "start_pct": 93.0}
    assert len(lineups["home_lineup"]) == len(lineups["away_lineup"]) == 11
    assert lineups["home_unavailable"] == [
        {"name": "Inter 9", "reason": "Suspension", "detail": "Yellow card no. 5 v Genoa"}
    ]
    assert lineups["away_unavailable"] == []


def test_with_no_passed_gate_the_model_is_told_the_eleven_carries_no_start_probability(upcoming):
    lineups = _lineups(upcoming, gate_passed=False, start_pct=None)
    assert lineups["start_pct_measured"] is False
    assert {p["start_pct"] for p in lineups["home_lineup"]} == {None}


def test_a_team_sheet_is_the_matchs_for_half_a_day_and_never_another_days(upcoming):
    """The file keeps a sheet until a later run replaces it. Read by the two
    clubs' names alone it answered for the next meeting of the same pair, and
    for the return fixture (the names in the other order)."""
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    eleven = lambda club: [f"{club} {n}" for n in range(1, 12)]  # noqa: E731

    def sheets(confirmed_at: datetime, key: str = "Inter vs Torino") -> None:
        home, away = key.split(" vs ")
        (upcoming / "confirmed_lineups.json").write_text(
            json.dumps(
                {
                    "fetched_at": confirmed_at.isoformat(),
                    "matches": {
                        key: {
                            "home_team": home,
                            "away_team": away,
                            "confirmed_at": confirmed_at.isoformat(),
                            "home_lineup": eleven(home),
                            "away_lineup": eleven(away),
                            "home_formation": "3-5-2",
                            "away_formation": "4-2-3-1",
                        }
                    },
                }
            )
        )

    sheets(now - timedelta(minutes=40))
    lineups = _lineups(upcoming, gate_passed=True, start_pct=93.0)
    assert lineups["source"] == "confirmed" and lineups["home_lineup"] == eleven("Inter")
    assert lineups["away_formation"] == "4-2-3-1"

    sheets(now - timedelta(days=6))  # last round's, still on file: no run has replaced it
    assert _lineups(upcoming, gate_passed=True, start_pct=93.0)["source"] == "predicted"

    sheets(now - timedelta(minutes=40), key="Torino vs Inter")  # the return fixture is another match
    assert _lineups(upcoming, gate_passed=True, start_pct=93.0)["source"] == "predicted"
