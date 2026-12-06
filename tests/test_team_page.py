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
    # the page also reads the slate's files (player analysis, predictions):
    # an empty folder, or the numbers asserted here depend on today's slate
    (tmp_path / "upcoming").mkdir()
    monkeypatch.setattr(W, "UPCOMING_DIR", tmp_path / "upcoming")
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


def test_a_player_nobody_measured_has_no_xg_rather_than_zero(club):
    path = club / "external" / "sofascore" / "player_match_stats.parquet"
    rows = pd.read_parquet(path)
    rows[["xg", "xa"]] = float("nan")
    rows.to_parquet(path, index=False)
    (thuram,) = W._load_team_squad_roster("Inter")
    assert thuram["xg"] is None and thuram["xa"] is None
    with W.app.test_client() as client:
        squad = client.get("/api/team/Inter").get_json()["squad"]
    assert squad["total_xg"] == 0   # the total of nothing measured still renders


# --- the other three readers of the dead rolling columns -------------------------

def test_the_teams_table_averages_each_matchs_own_xg(club, monkeypatch):
    """`/api/teams/overview` read `*_ss_roll_xg` (no longer built): xG, xGA and
    the xG-difference sort were a dash on all twenty clubs."""
    monkeypatch.setattr(W, "_get_standings", lambda league: {
        "current_matchweek": 13,
        "standings": [{"team": "Inter", "position": 1, "played": 2, "gf": 8, "ga": 4, "points": 4},
                      {"team": "Lecce", "position": 2, "played": 0, "gf": 0, "ga": 0, "points": 0}],
    })
    monkeypatch.setattr(W, "_load_json", lambda *a, **k: [])
    monkeypatch.setattr(W, "_get_commence_times", lambda: {})
    with W.app.test_client() as client:
        teams = {t["team"]: t for t in client.get("/api/teams/overview").get_json()["teams"]}
    inter = teams["Inter"]["stats"]
    # home 2.43 for / 0.82 against, away 2.95 for / 2.77 against
    assert (inter["avg_xg"], inter["avg_xga"], inter["xg_diff"]) == (2.69, 1.79, 0.9)
    # a club with no played match in the frame is blank, not 0.00
    lecce = teams["Lecce"]["stats"]
    assert (lecce["avg_xg"], lecce["avg_xga"], lecce["xg_diff"]) == (None, None, None)


def test_a_head_to_head_meeting_carries_its_own_xg(club):
    with W.app.test_client() as client:
        data = client.get("/api/teams/compare?a=Inter&b=Atalanta").get_json()
    (meeting,) = data["h2h"]
    assert (meeting["home"], meeting["score"], meeting["home_xg"], meeting["away_xg"]) == ("Atalanta", "4-4", 2.77, 2.95)


def test_the_match_page_reads_form_columns_the_frame_holds():
    from pathlib import Path

    import pyarrow.parquet as pq

    page = (Path(W.__file__).parent / "templates" / "match.html").read_text()
    source = Path(W.__file__).read_text()
    assert "ss_roll_" not in page, "the match page still reads a Sofascore rolling column"
    assert "Sofascore L5" not in page
    read = ("roll_5_xg_for", "roll_5_xg_against", "es_shots_5", "roll_5_possession", "roll_5_passing_accuracy")
    for column in read:
        for side in ("home", "away"):
            assert f"'{side}_{column}'" in page, f"{side}_{column} is not on the page"
            assert f'"{side}_{column}"' in source, f"the endpoint does not ask the frame for {side}_{column}"
    frame = W.DATA_DIR / "features" / "features.parquet"
    if not frame.exists():
        pytest.skip("no feature frame on this machine")
    held = set(pq.read_schema(frame).names)
    missing = [f"{side}_{column}" for column in read for side in ("home", "away") if f"{side}_{column}" not in held]
    assert not missing, f"the match page reads columns the frame does not hold: {missing}"


# --- the predicted line-up on the page ---------------------------------------------


def test_the_predicted_eleven_comes_with_what_its_start_probability_is_worth(club, tmp_path):
    """The page prints a start % beside each man. What that number has been
    worth (the predictor's own walk-forward gate, written into the file with
    the eleven) travels with it; a club the file does not hold has no card."""
    import json

    gate = {"passed": True, "skill": 0.39, "z": 47.8, "eleven_right": 8.6, "last_eleven_right": 8.2,
            "club_matches": 2544}
    lineup = {"team": "Inter", "formation": {"predicted": "3-5-2", "confidence": 0.8, "based_on_matches": 10},
              "predicted_xi": [{"name": "Marcus Thuram", "position_label": "RS", "start_pct": 85.5}]}
    (tmp_path / "upcoming" / "lineup_predictions.json").write_text(
        json.dumps({"gate": {"1": gate, "2": {"passed": False}}, "teams": {"Inter": lineup}})
    )
    W._json_cache.clear()
    with W.app.test_client() as client:
        said = client.get("/api/team/Inter").get_json()["lineup_prediction"]
        assert said["measured"] == gate and said["predicted_xi"] == lineup["predicted_xi"]
        assert "lineup_prediction" not in client.get("/api/team/Atalanta").get_json()

    # a file written before the gate was: the eleven is shown, nothing is claimed for its numbers
    (tmp_path / "upcoming" / "lineup_predictions.json").write_text(json.dumps({"teams": {"Inter": lineup}}))
    W._json_cache.clear()  # the page reads a file at most once a minute
    with W.app.test_client() as client:
        assert client.get("/api/team/Inter").get_json()["lineup_prediction"]["measured"] is None


def test_lineup_accuracy_is_the_backtest_file_or_says_there_is_none(tmp_path, monkeypatch):
    import json

    from scripts.prediction import lineup_predictor

    monkeypatch.setattr(lineup_predictor, "BACKTEST_PATH", tmp_path / "backtest.json")
    W._json_cache.clear()
    with W.app.test_client() as client:
        assert client.get("/api/lineup-accuracy").get_json() == {"record": "no_backtest", "horizons": {}, "gate": {}}
        (tmp_path / "backtest.json").write_text(
            json.dumps(
                {
                    "generated_at": "2026-12-05T20:00:00+00:00",
                    "horizons": {"1": {"n": 84595, "club_matches": 2544, "eleven_right": 8.6,
                                       "last_eleven_right": 8.225, "brier": 0.0988, "base_rate": 0.31}},
                    "gate": {"1": {"passed": True, "skill": 0.39, "z": 47.8}},
                    "formation": {"n": 7057, "hit_rate": 0.64},
                }
            )
        )
        said = client.get("/api/lineup-accuracy").get_json()
    assert said["record"] == "ok" and said["gate"]["1"]["passed"] is True
    assert said["horizons"]["1"]["eleven_right"] == 8.6 and said["horizons"]["1"]["last_eleven_right"] == 8.225
    assert "base_rate" not in said["horizons"]["1"] and said["formation"]["hit_rate"] == 0.64


def test_the_next_fixtures_over_2_5_is_the_ou_models_number_or_nothing(club, tmp_path):
    """The card said Over 2.5 YES / NO: "the xG models' two numbers add up to
    more than 2.5", a flag on the prediction row (`over_25`). That sum carries
    nothing about the total, and the card said NO beside the O/U model's 48%.
    It is the goal row's probability when a promoted model is behind it, and
    absent when none is: a Poisson ladder value is not shown as the model."""
    import json
    from dataclasses import asdict

    from scripts.models.over_under_model import predict_goals

    up = tmp_path / "upcoming"
    pred = {"match": "Inter vs Torino", "home_team": "Inter", "away_team": "Torino", "date": "2099-01-10",
            "predicted_outcome": "H", "probabilities": {"home": 0.6, "draw": 0.25, "away": 0.15},
            "home_xg": 1.9, "away_xg": 0.8, "expected_goals": 2.7}
    (up / "predictions.json").write_text(json.dumps({"predictions": [pred]}))

    def card(ml_over):
        row = asdict(predict_goals("Inter", "Torino", "2099-01-10", home_xg=1.9, away_xg=0.8, ml_over=ml_over))
        (up / "goal_predictions.json").write_text(json.dumps({"predictions": [row]}))
        W._json_cache.clear()
        with W.app.test_client() as client:
            return row, client.get("/api/team/Inter").get_json()["upcoming"]

    row, said = card({2.5: 0.48})
    assert said["over_2_5"] == 0.48 and said["expected_total_goals"] == row["expected_total_goals"]
    assert "over_25" not in said

    row, said = card({1.5: 0.80})                    # only the 1.5 model: the 2.5 is that model's Poisson ladder
    assert row["over_2_5"] is not None and said["over_2_5"] is None

    _, said = card(None)                             # no promoted model: nothing
    assert said["over_2_5"] is None and said["expected_total_goals"] is None


def test_the_prediction_row_carries_no_over_2_5_flag_and_no_second_scanner_reads_one():
    """`over_25` was a boolean on every 1X2 prediction row; a second edge
    scanner (`odds_edge_monitor`, reached by a GET on /api/edge-scan) read it
    as a PROBABILITY (True = 1.0, thrown away as "an edge above 50%"; False
    = fall back to a Poisson of the two xG numbers) and judged the unshrunk
    gap against the engine's band: Genoa v Torino Over 2.5 at 37.5% beside the
    engine's 48.4%, and a Telegram card at urgent priority when it "found"
    something. One engine prices a match; its near misses are the watchlist."""
    import importlib.util
    import inspect

    from scripts.prediction import ensemble_prediction_engine as engine

    assert importlib.util.find_spec("scripts.betting.odds_edge_monitor") is None
    assert '"over_25"' not in inspect.getsource(engine)
    routes = {r.rule for r in W.app.url_map.iter_rules()}
    assert not routes & {"/api/edge-scan", "/api/best-bets", "/api/odds-improved"}


def test_the_next_fixture_is_the_earliest_one_still_to_play(club, tmp_path, monkeypatch):
    """Predictions look two rounds ahead and the file is in no order a page can
    rely on. The card took the first row naming the club: Genoa's showed
    Atalanta away on the 14th the evening before Torino at home on the 6th.
    A match that has kicked off is never the next one."""
    import json

    def row(home, away, when):
        return {"match": f"{home} vs {away}", "home_team": home, "away_team": away, "date": when[:10],
                "commence_time": when, "predicted_outcome": "H"}

    rows = [row("Atalanta", "Inter", "2099-01-14T17:30:00Z"),        # the second round, listed first
            row("Inter", "Torino", "2099-01-06T11:30:00Z"),
            row("Inter", "Genoa", "2020-01-01T14:00:00Z")]           # played long ago, still in the file
    (tmp_path / "upcoming" / "predictions.json").write_text(json.dumps({"predictions": rows}))
    monkeypatch.setattr(W, "_next_fixture_for_team", lambda league, team: None)  # the calendar fallback: not this test
    W._json_cache.clear()
    with W.app.test_client() as client:
        assert client.get("/api/team/Inter").get_json()["upcoming"]["match"] == "Inter vs Torino"
        assert client.get("/api/team/Atalanta").get_json()["upcoming"]["match"] == "Atalanta vs Inter"
        assert not client.get("/api/team/Genoa").get_json().get("upcoming")
