"""The team page reads the match's own numbers, for this season's squad.

Found 2026-12-05, once the page's script parsed again (see
test_page_scripts_parse): six stat tiles were dashes and the squad section was
missing on every club. The match history read `*_ss_roll_*` columns (rolling
averages of a Sofascore table that no longer exists) and the squad loader had
the season typed in ("2025-2026") and read a rating column the record does
not carry: KeyError, caught, logged, empty squad.
"""

from __future__ import annotations

import pandas as pd
import pytest

import web.app as W


@pytest.fixture
def club(monkeypatch, tmp_path):
    """Two Inter matches in the frame and two seasons of player rows, under tmp."""
    (tmp_path / "features").mkdir()
    frame = pd.DataFrame([
        {
            "match_date": "2026-11-28", "season": "2026-2027", "matchweek": 13, "home_team": "Inter", "away_team": "Genoa",
            "home_score": 4.0, "away_score": 0.0, "home_elo": 1708.5, "away_elo": 1480.0, "home_xg": 2.43, "away_xg": 0.82,
            "home_shots_on_target_total": 15.0, "home_shots_on_target_count": 4.0, "away_shots_on_target_total": 6.0,
            "away_shots_on_target_count": 1.0, "home_possession": 71.2, "away_possession": 28.8,
            "home_passing_accuracy": 93.6, "away_passing_accuracy": 78.0, "home_corners": 4.0, "away_corners": 2.0,
            "home_tackles": 12.0, "away_tackles": 20.0, "home_interceptions": 8.0, "away_interceptions": 11.0,
            "home_saves": 1.0, "away_saves": 0.0, "home_fouls": 6.0, "away_fouls": 15.0,
            "home_venue_roll_5_xg_for": 9.99, "home_venue_roll_5_xg_against": 9.99,
        },
        {
            "match_date": "2026-11-22", "season": "2026-2027", "matchweek": 12, "home_team": "Atalanta", "away_team": "Inter",
            "home_score": 4.0, "away_score": 4.0, "home_elo": 1650.0, "away_elo": 1713.1, "home_xg": 2.77, "away_xg": 2.95,
            "home_shots_on_target_total": 18.0, "home_shots_on_target_count": 7.0, "away_shots_on_target_total": 16.0,
            "away_shots_on_target_count": 6.0, "home_possession": 40.6, "away_possession": 59.4,
            "home_passing_accuracy": 80.1, "away_passing_accuracy": 89.2, "home_corners": 5.0, "away_corners": 6.0,
            "home_tackles": 18.0, "away_tackles": 15.0, "home_interceptions": 9.0, "away_interceptions": 11.0,
            "home_saves": 2.0, "away_saves": 3.0, "home_fouls": 12.0, "away_fouls": 10.0,
            "home_venue_roll_5_xg_for": 9.99, "home_venue_roll_5_xg_against": 9.99,
        },
    ])
    frame.to_parquet(tmp_path / "features" / "features.parquet", index=False)
    record = tmp_path / "external" / "sofascore"
    record.mkdir(parents=True)
    rows = []
    for season, name, goals in (("2026-2027", "Marcus Thuram", 2), ("2026-2027", "Marcus Thuram", 1),
                                ("2025-2026", "Sold Lastsummer", 9), ("2025-2026", "Sold Lastsummer", 9)):
        rows.append({"season": season, "team": "Inter", "player_name": name, "position": "F", "minutes": 90,
                     "goals": goals, "assists": 0, "xg": 0.6, "xa": 0.1, "total_shots": 4})
    pd.DataFrame(rows).to_parquet(record / "player_match_stats.parquet", index=False)
    monkeypatch.setattr(W, "DATA_DIR", tmp_path)
    monkeypatch.setattr(W, "get_current_season", lambda: "2026-2027")
    monkeypatch.setattr(W, "_SQUAD_CACHE", {})
    return tmp_path


def test_the_squad_is_this_seasons_and_survives_a_record_with_no_rating(club):
    roster = W._load_team_squad_roster("Inter")
    assert [p["name"] for p in roster] == ["Marcus Thuram"], "last season's squad, or none at all"
    (thuram,) = roster
    assert (thuram["matches"], thuram["minutes"], thuram["goals"], thuram["xg"]) == (2, 180, 3, 1.2)
    assert thuram["shots_per_match"] == 4.0
    assert thuram["rating"] is None and thuram["key_passes_per_match"] is None   # nobody measures them: blank, not 0


def test_a_match_in_the_history_carries_its_own_numbers(club):
    with W.app.test_client() as client:
        data = client.get("/api/team/Inter").get_json()
    home, away = data["match_history"][0], data["match_history"][1]
    assert (home["opponent"], home["goals_scored"], home["goals_conceded"]) == ("Genoa", 4, 0)
    # the match's xG, not a five-game venue average (9.99 in the fixture)
    assert (home["xg"], home["xg_against"]) == (2.43, 0.82)
    assert (home["shots"], home["shots_on_target"], home["possession"], home["pass_accuracy"]) == (15.0, 4.0, 71.2, 93.6)
    assert (home["corners"], home["fouls"], home["gk_saves"]) == (4.0, 6.0, 1.0)
    # away from home the club's numbers are the away side's
    assert (away["opponent"], away["xg"], away["xg_against"], away["shots"], away["possession"]) == (
        "Atalanta", 2.95, 2.77, 16.0, 59.4)

    stats = data["stats"]
    assert (stats["avg_shots"], stats["avg_shots_on_target"], stats["avg_possession"]) == (15.5, 5.0, 65.3)
    assert (stats["avg_xg"], stats["avg_corners"], stats["avg_fouls"], stats["avg_goals_scored"]) == (2.69, 5.0, 8.0, 4.0)
    for gone in ("avg_rating", "avg_big_chances", "avg_key_passes"):
        assert gone not in stats
    assert [p["name"] for p in data["squad"]["players"]] == ["Marcus Thuram"]


def test_every_tile_on_the_page_has_a_number_behind_it():
    from pathlib import Path

    page = (Path(W.__file__).parent / "templates" / "team.html").read_text()
    for dead in ("Big Chances", "Key Passes", "Avg Rating", "stat-avg-rating", "m.rating", "p.rating"):
        assert dead not in page, f"the team page still renders {dead!r}"
    for tile, field in (("stat-shots", "avg_shots"), ("stat-sot", "avg_shots_on_target"), ("stat-goals", "avg_goals_scored"),
                        ("stat-corners", "avg_corners"), ("stat-poss", "avg_possession"), ("stat-pass", "avg_pass_accuracy"),
                        ("stat-fouls", "avg_fouls"), ("stat-tackles", "avg_tackles")):
        assert f'id="{tile}"' in page and f"stats.{field}" in page, tile
