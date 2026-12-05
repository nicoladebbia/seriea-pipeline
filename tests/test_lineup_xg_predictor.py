"""LineupXGPredictor on the ESPN match record.

Until 2026-12-04 the team half of this model read Understat files that no
longer exist, so every team fell back to a 0.65 scale over the eleven best
xG+xA rates the club had ever had: Inter were priced at the 3.5 cap. These
tests pin the replacement: rates, default eleven and venue split all come
from the match record and the player stats on disk.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from features.player_xg_model import LineupXGPredictor, PlayerXGDatabase

SEASONS = ("2024-2025", "2025-2026", "2026-2027")


def _match_record(tmp_path: Path) -> Path:
    """Alfa create 2.0 and concede 1.0 at home (1.6 / 1.2 away) against Beta
    in the two newest seasons; in the oldest season the numbers are absurd,
    and Gamma (since relegated) appear only there."""
    rows = []
    for season, start in zip(SEASONS, ("2024-09-01", "2025-09-01", "2026-09-01")):
        old = season == SEASONS[0]
        for i in range(8):
            day = pd.Timestamp(start) + pd.Timedelta(days=7 * i)
            if i % 2 == 0:
                rows.append((season, day, "Alfa", "Beta", 9.0 if old else 2.0, 9.0 if old else 1.0))
            else:
                rows.append((season, day, "Beta", "Alfa", 9.0 if old else 1.2, 9.0 if old else 1.6))
        if old:
            for i in range(8):
                day = pd.Timestamp(start) + pd.Timedelta(days=7 * i + 3)
                rows.append((season, day, "Gamma", "Beta", 1.0, 1.0))
    path = tmp_path / "matches.parquet"
    pd.DataFrame(rows, columns=["season", "match_date", "home_team", "away_team", "home_xg", "away_xg"]).to_parquet(
        path
    )
    return path


def _player_stats(tmp_path: Path) -> Path:
    """Alfa's current eleven play every recent match; "Old Striker" scored
    for fun five seasons ago and left."""
    rows = []
    current = [f"Alfa Player {i}" for i in range(11)]
    for i in range(6):
        day = pd.Timestamp("2026-10-01") + pd.Timedelta(days=7 * i)
        for name in current:
            rows.append((day, "Alfa", name, 90, 1, 0.15))
        rows.append((day, "Alfa", "Alfa Sub", 20, 0, 0.05))
    for i in range(30):
        day = pd.Timestamp("2021-10-01") + pd.Timedelta(days=7 * i)
        rows.append((day, "Alfa", "Old Striker", 90, 1, 1.2))
    path = tmp_path / "player_match_stats.parquet"
    pd.DataFrame(rows, columns=["date", "team", "player_name", "minutes", "is_starter", "xg"]).to_parquet(path)
    return path


@pytest.fixture
def predictor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LineupXGPredictor:
    matches, stats = _match_record(tmp_path), _player_stats(tmp_path)
    db = PlayerXGDatabase()
    monkeypatch.setattr(db, "validate_against_squads", lambda *a, **k: 0)
    assert db.build_from_sofascore(stats)
    monkeypatch.setattr(LineupXGPredictor, "__init__", lambda self, player_db: None)
    p = LineupXGPredictor(db)
    p.player_db = db
    p.team_xg_per_match, p.team_xg_conceded_per_90, p.recent_xi = {}, {}, {}
    p.league_avg_xg_per_90, p.home_mult, p.away_mult = LineupXGPredictor.LEAGUE_AVG_SEED, 1.0, 1.0
    p._load_team_rates(matches)
    p._load_recent_xi(stats)
    return p


def test_team_rates_come_from_the_two_newest_seasons_of_the_match_record(predictor: LineupXGPredictor) -> None:
    # 16 matches in the window: 8 home at 2.0, 8 away at 1.6; the 9.0s of the
    # oldest season never enter
    assert predictor.team_xg_per_match["Alfa"] == pytest.approx(1.8)
    assert predictor.team_xg_conceded_per_90["Alfa"] == pytest.approx(1.1)
    assert predictor.league_avg_xg_per_90 == pytest.approx(1.45)
    # home sides created (2.0 + 1.2) / 2 = 1.6 against a league 1.45
    assert predictor.home_mult == pytest.approx(1.6 / 1.45)
    assert predictor.away_mult == pytest.approx(1.3 / 1.45)
    assert "Gamma" not in predictor.team_xg_per_match, "a side last seen three seasons ago has no current rate"


def test_the_default_eleven_is_who_played_lately_not_the_best_the_club_ever_had(predictor: LineupXGPredictor) -> None:
    xi = predictor.recent_xi["Alfa"]
    assert len(xi) == 11
    assert "Old Striker" not in xi
    assert "Alfa Sub" not in xi, "starts rank before minutes off the bench"

    out = predictor.predict_team_xg("Alfa")
    # eleven players at 0.15 xG/90 = 1.65, half of it with the team's 1.8
    assert out["players_used"] == 11
    assert out["predicted_xg"] == pytest.approx(0.5 * 1.65 + 0.5 * 1.8, abs=0.01)
    assert out["method"] == "lineup_based"


def test_known_starters_are_scaled_to_eleven(predictor: LineupXGPredictor) -> None:
    eight = predictor.recent_xi["Alfa"][:8] + ["New Signing A", "New Signing B", "New Signing C"]
    out = predictor.predict_team_xg("Alfa", lineup=eight)
    assert out["players_used"] == 8
    assert out["predicted_xg"] == pytest.approx(0.5 * 1.65 + 0.5 * 1.8, abs=0.01)


def test_too_few_known_starters_falls_back_to_the_team_rate_and_says_so(predictor: LineupXGPredictor) -> None:
    out = predictor.predict_team_xg("Alfa", lineup=predictor.recent_xi["Alfa"][:3])
    assert out["method"] == "team_rate"
    assert out["confidence"] == "low"
    assert out["predicted_xg"] == pytest.approx(1.8, abs=0.01)


def test_venue_and_opponent_move_the_number_in_the_right_direction(predictor: LineupXGPredictor) -> None:
    neutral = predictor.predict_team_xg("Alfa")["predicted_xg"]
    home = predictor.predict_team_xg("Alfa", is_home=True)["predicted_xg"]
    away = predictor.predict_team_xg("Alfa", is_home=False)["predicted_xg"]
    assert away < neutral < home

    # Beta concede 1.8 a match against a league 1.45: a leaky opponent
    vs_beta = predictor.predict_team_xg("Alfa", opponent="Beta")["predicted_xg"]
    assert vs_beta == pytest.approx(neutral * 1.8 / 1.45, abs=0.02)


def test_an_unknown_team_gets_the_league_average_never_a_literal(predictor: LineupXGPredictor) -> None:
    out = predictor.predict_team_xg("Nowhere FC")
    assert out["method"] == "league_average"
    assert out["predicted_xg"] == pytest.approx(1.45, abs=0.01)


def test_a_missing_match_record_leaves_the_seed_and_does_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = PlayerXGDatabase()
    monkeypatch.setattr(LineupXGPredictor, "__init__", lambda self, player_db: None)
    p = LineupXGPredictor(db)
    p.player_db = db
    p.team_xg_per_match, p.team_xg_conceded_per_90, p.recent_xi = {}, {}, {}
    p.league_avg_xg_per_90, p.home_mult, p.away_mult = LineupXGPredictor.LEAGUE_AVG_SEED, 1.0, 1.0
    p._load_team_rates(tmp_path / "absent.parquet")
    p._load_recent_xi(tmp_path / "absent.parquet")
    assert p.team_xg_per_match == {} and p.recent_xi == {}
    assert p.predict_team_xg("Alfa")["predicted_xg"] == pytest.approx(LineupXGPredictor.LEAGUE_AVG_SEED, abs=0.01)
