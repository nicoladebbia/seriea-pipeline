"""What the advisor's tools hand the model is the measured engine's or the match record's.

Found on 2026-12-05 by calling every tool of `web/advisor.py` on this week's
fixtures:

- `get_match_scorers` ranked Mauro Icardi, Romelu Lukaku and Rodrigo Palacio
  among Inter's scorers for a match in December 2026. The numbers came from
  `scripts/betting/player_props.py`, a second player engine of typed constants
  (a first goal is 35% of an anytime goal, a card is 20% of the fouls) over an
  all-time profile file, "filtered" by `data/squads/current_squads.json`: a
  squad file whose two keyed sources were off and whose fallback copied the
  same all-time profiles (Inter: 139 men back to 2014). Both are deleted; the
  tool reads `player_predictions.match_player_floors`, the engine that is
  scored walk-forward, and says each number's tier.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from web import advisor

ROOT = Path(advisor.__file__).resolve().parent.parent


def _market(prob: float, source: str = "player") -> dict:
    return {"label": "x", "prob": prob, "odds_implied": round(1 / prob, 2), "source": source}


def _man(pid: int, name: str, team: str, role: str, goal: float, source: str = "player") -> dict:
    return {
        "player_name": name,
        "player_id": pid,
        "team": team,
        "position": "F",
        "role": role,
        "proj_minutes": 80.0,
        "lineup": "predicted",
        "start_prob": 0.9 if role == "mixed" else None,
        "markets": {
            "goalscorer": _market(goal, source),
            "assists": _market(0.1, source),
            "shots_o15": _market(0.5, source),
            "sot_o05": _market(0.4, source),
        },
    }


@pytest.fixture
def fixture_on_file(tmp_path, monkeypatch):
    """One fixture, a gate file and a player table in a temp tree."""
    monkeypatch.setattr(advisor, "UPCOMING_DIR", tmp_path)
    monkeypatch.setattr(advisor, "_PLAYER_GATE", tmp_path / "backtest.json")
    monkeypatch.setattr(advisor, "_PLAYER_TABLE", tmp_path / "player_match_stats.parquet")
    monkeypatch.setattr("config.settings.get_current_season", lambda: "2026-2027")
    (tmp_path / "predictions.json").write_text(
        json.dumps(
            {
                "predictions": [
                    {"match": "Inter vs Torino", "home_team": "Inter", "away_team": "Torino", "date": "2026-12-13"}
                ]
            }
        )
    )
    (tmp_path / "backtest.json").write_text(
        json.dumps(
            {
                "gate": {
                    "starter": {
                        "goalscorer": {"passed": True, "skill": 0.05},
                        "assists": {"passed": False, "skill": 0.01},
                    },
                    "sub": {"goalscorer": {"passed": False, "skill": 0.0}, "assists": {"passed": False, "skill": 0.0}},
                }
            }
        )
    )
    rows = []
    for i, (goals, shots) in enumerate([(1, 3), (0, 2), (2, 5), (1, 1)]):
        rows.append(("2026-2027", f"2026-09-{10 + i:02d}", "Inter", 1, 90.0, goals, 0, shots, 0.5))
    rows.append(("2025-2026", "2026-03-01", "Inter", 1, 90.0, 4, 1, 9, 2.0))  # last season: not this season's total
    rows.append(("2026-2027", "2026-09-10", "Inter", 2, 0.0, 0, 0, 0, 0.0))  # on the bench, never came on
    pd.DataFrame(
        rows, columns=["season", "date", "team", "player_id", "minutes", "goals", "assists", "total_shots", "xg"]
    ).to_parquet(tmp_path / "player_match_stats.parquet")
    return tmp_path


def test_scorers_are_the_measured_engines_with_their_tier(fixture_on_file, monkeypatch):
    asked = {}

    def engine(match_key, home, away, league, date=None):
        asked.update(match=match_key, date=date)
        return {
            "home_players": [
                _man(2, "Bench Man", "Inter", "mixed", 0.20),
                _man(1, "First Striker", "Inter", "starter", 0.40),
                _man(3, "New Signing", "Inter", "starter", 0.10, source="position_base"),
            ],
            "away_players": [_man(9, "Away Nine", "Torino", "starter", 0.25)],
        }

    monkeypatch.setattr("scripts.betting.player_predictions.match_player_floors", engine)
    out = json.loads(advisor._tool_get_match_scorers({"home_team": "Inter", "away_team": "Torino"}))

    # priced as of the fixture's own day (a played match stays on file for hours)
    assert asked == {"match": "Inter vs Torino", "date": "2026-12-13"}
    home = out["home_scorers"]
    assert [p["name"] for p in home] == ["First Striker", "Bench Man", "New Signing"]
    first, bench, new = home
    # the tier is the backtest file's: passed in this role, a blend, a base rate
    assert (first["goal_prob"], first["goal_tier"]) == (0.40, "A")
    assert first["assist_tier"] == "B"
    assert bench["goal_tier"] == "B"
    assert new["goal_tier"] == "C"
    # this season's totals at this club, from the record
    assert (first["season_matches"], first["season_goals"], first["season_shots"]) == (4, 4, 11)
    assert (first["last_3_goals"], first["last_3_shots"]) == (3, 8)
    # a man the record has no minute of this season has no total, not a zero
    assert "season_goals" not in bench and "season_goals" not in new
    assert out["top_scorer_overall"] == "First Striker"
    assert "tier" in out["_note"]


def test_a_match_nobody_can_price_says_so(fixture_on_file, monkeypatch):
    monkeypatch.setattr("scripts.betting.player_predictions.match_player_floors", lambda *a, **k: None)
    out = json.loads(advisor._tool_get_match_scorers({"home_team": "Inter", "away_team": "Torino"}))
    assert "error" in out and "home_scorers" not in out


def test_the_typed_in_scorer_engine_and_the_all_time_squad_file_are_gone():
    """`player_props.py` priced a goal from typed constants over every player a
    club has ever fielded; `squad_fetcher.py` wrote the squad file that was
    meant to prune them and copied the same list. Nothing reads either file."""
    for gone in ("scripts/betting/player_props.py", "scraper/squad_fetcher.py", "scripts/utils/squad_maintenance.py"):
        assert not (ROOT / gone).exists(), gone
    readers = []
    for folder in ("scripts", "web", "features", "scraper", "ml", "config"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix not in (".py", ".html", ".js") or "__pycache__" in path.parts:
                continue
            text = path.read_text(errors="ignore")
            if "player_props.json" in text or "current_squads.json" in text or "validate_against_squads" in text:
                readers.append(str(path.relative_to(ROOT)))
    assert readers == []


def test_the_betting_page_lists_the_predicted_forwards_and_no_typed_in_goal_chance():
    page = (ROOT / "web" / "templates" / "betting.html").read_text()
    assert "player_props" not in page
    assert "anytime_goal_prob" not in page
    assert "Likely Scorers" in page
