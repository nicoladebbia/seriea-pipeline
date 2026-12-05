"""The match page reads the match record.

Found 2026-12-05 on Monza v Como, played that afternoon: the Stats tab had
five rows (shots, saves, fouls: sums of the player table), no possession, no
passing, no xG; Shot Map and Lineups said "no data"; the player table had
thirteen columns of which six were blank on every row. The page was built on
one Sofascore JSON file per match and those files stopped in September. The
record holds all of it (twenty team numbers split by half, every shot with
its place on the pitch, both line-ups with the formation), so the page reads
the record's tables.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import web.app as W

MATCH_ID = 401874975
TEMPLATE = Path(W.__file__).parent / "templates" / "match.html"


def _team_row(period: str, team: str, is_home: bool, **numbers) -> dict:
    return {
        "season": "2026-2027",
        "match_id": MATCH_ID,
        "date": "2026-12-05",
        "round": 14,
        "home_team": "Monza",
        "away_team": "Como",
        "home_score": 2,
        "away_score": 0,
        "period": period,
        "team": team,
        "opponent": "Como" if is_home else "Monza",
        "is_home": is_home,
        "source": "espn",
        **numbers,
    }


def _player_row(name: str, player_id: int, is_home: bool, position: str, starter: bool, minutes, **numbers) -> dict:
    row = {
        "season": "2026-2027",
        "match_id": MATCH_ID,
        "date": "2026-12-05",
        "round": 14,
        "home_team": "Monza",
        "away_team": "Como",
        "home_score": 2,
        "away_score": 0,
        "team": "Monza" if is_home else "Como",
        "is_home": is_home,
        "player_id": player_id,
        "player_name": name,
        "position": position,
        "position_detail": position,
        "shirt_number": player_id % 100,
        "is_starter": starter,
        "minutes": minutes,
        "goals": 0.0,
        "assists": 0.0,
        "total_shots": 0.0,
        "shots_on_target": 0.0,
        "fouls": 0.0,
        "was_fouled": 0.0,
        "offsides": 0.0,
        "saves": float("nan"),
        "yellow_cards": 0.0,
        "red_cards": 0.0,
        "own_goals": 0.0,
        "xg": 0.0,
        "xa": 0.0,
        "source": "espn",
    }
    row.update(numbers)
    return row


def _write_record(root: Path, players: list[dict]) -> None:
    sofa = root / "external" / "sofascore"
    sofa.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(players).to_parquet(sofa / "player_match_stats.parquet", index=False)


@pytest.fixture
def record(monkeypatch, tmp_path):
    """One match in every table of the record, under tmp."""
    whole = {
        "total_passes": float("nan"),
        "accurate_passes": float("nan"),
        "possession": float("nan"),
        "gk_saves": float("nan"),
    }
    team_stats = [
        _team_row(
            "ALL",
            "Monza",
            True,
            possession=32.7,
            total_shots=11.0,
            shots_on_target=4.0,
            corners=1.0,
            gk_saves=3.0,
            total_passes=323.0,
            accurate_passes=229.0,
            fouls=13.0,
            yellow_cards=1.0,
            xg=1.8725,
        ),
        _team_row(
            "ALL",
            "Como",
            False,
            possession=67.3,
            total_shots=14.0,
            shots_on_target=3.0,
            corners=5.0,
            gk_saves=2.0,
            total_passes=673.0,
            accurate_passes=589.0,
            fouls=9.0,
            yellow_cards=0.0,
            xg=0.9463,
        ),
        _team_row(
            "1ST",
            "Monza",
            True,
            total_shots=7.0,
            shots_on_target=3.0,
            corners=1.0,
            fouls=5.0,
            yellow_cards=0.0,
            xg=0.9794,
            **whole,
        ),
        _team_row(
            "1ST",
            "Como",
            False,
            total_shots=1.0,
            shots_on_target=1.0,
            corners=0.0,
            fouls=5.0,
            yellow_cards=0.0,
            xg=0.0138,
            **whole,
        ),
    ]
    players = [
        _player_row("Demba Thiam", 250420, True, "G", True, 90.0, saves=3.0),
        _player_row(
            "Ricardo Mangas",
            259807,
            True,
            "M",
            True,
            90.0,
            goals=1.0,
            assists=1.0,
            total_shots=3.0,
            shots_on_target=1.0,
            xg=0.5396,
            xa=0.5002,
        ),
        _player_row("Gustavo Varela", 384409, True, "F", True, 89.0, goals=1.0, total_shots=5.0, xg=0.83),
        _player_row("Patrick Cutrone", 238810, True, "F", False, 1.0),
        _player_row("Jean Butez", 300001, False, "G", True, 90.0, saves=2.0),
        _player_row("Nico Paz", 300010, False, "M", True, 90.0, total_shots=2.0, yellow_cards=1.0),
    ]
    incidents = pd.DataFrame(
        [
            {
                "match_id": MATCH_ID,
                "incident_type": "goal",
                "incident_class": "regular",
                "minute": 56,
                "added_time": 0,
                "player_name": "Ricardo Mangas",
                "player_id": "259807",
                "is_home": True,
                "player_in_name": None,
                "card_type": None,
                "goal_type": "regular",
                "assist_player": "Dany Mota",
                "source": "espn",
            },
            {
                "match_id": MATCH_ID,
                "incident_type": "goal",
                "incident_class": "regular",
                "minute": 29,
                "added_time": 0,
                "player_name": "Gustavo Varela",
                "player_id": "384409",
                "is_home": True,
                "player_in_name": None,
                "card_type": None,
                "goal_type": "regular",
                "assist_player": None,
                "source": "espn",
            },
            {
                "match_id": MATCH_ID,
                "incident_type": "card",
                "incident_class": "yellow",
                "minute": 65,
                "added_time": 0,
                "player_name": "Nico Paz",
                "player_id": "300010",
                "is_home": False,
                "player_in_name": None,
                "card_type": "yellow",
                "goal_type": None,
                "assist_player": None,
                "source": "espn",
            },
            {
                "match_id": MATCH_ID,
                "incident_type": "substitution",
                "incident_class": "regular",
                "minute": 90,
                "added_time": 1,
                "player_name": "Gustavo Varela",
                "player_id": "384409",
                "is_home": True,
                "player_in_name": "Patrick Cutrone",
                "card_type": None,
                "goal_type": None,
                "assist_player": None,
                "source": "espn",
            },
            {
                "match_id": 1,
                "incident_type": "goal",
                "incident_class": "regular",
                "minute": 3,
                "added_time": 0,
                "player_name": "Somebody Else",
                "player_id": "9",
                "is_home": True,
                "player_in_name": None,
                "card_type": None,
                "goal_type": "regular",
                "assist_player": None,
                "source": "espn",
            },
        ]
    )
    # the shots table types its match id as a string (build_espn_record.TABLES)
    shots = pd.DataFrame(
        [
            {
                "season": "2026-2027",
                "match_id": str(MATCH_ID),
                "is_home": True,
                "player_id": 384409,
                "player_name": "Gustavo Varela",
                "shot_x": 7.5,
                "shot_y": 55.3,
                "situation": "fast-break",
                "body_part": "left-foot",
                "shot_type": "goal",
                "xg": 0.5002,
                "is_goal": 1,
                "time": 29,
                "minute": 29,
                "added_time": 0,
                "zone": "the centre of the box",
                "source": "espn",
            },
            {
                "season": "2026-2027",
                "match_id": str(MATCH_ID),
                "is_home": False,
                "player_id": 300010,
                "player_name": "Nico Paz",
                "shot_x": 21.5,
                "shot_y": 20.8,
                "situation": "assisted",
                "body_part": "left-foot",
                "shot_type": "save",
                "xg": 0.0138,
                "is_goal": 0,
                "time": 90,
                "minute": 90,
                "added_time": 3,
                "zone": "long range on the right",
                "source": "espn",
            },
            {
                "season": "2026-2027",
                "match_id": "1",
                "is_home": True,
                "player_id": 9,
                "player_name": "Somebody Else",
                "shot_x": 10.0,
                "shot_y": 50.0,
                "situation": "regular",
                "body_part": "head",
                "shot_type": "miss",
                "xg": 0.1,
                "is_goal": 0,
                "time": 3,
                "minute": 3,
                "added_time": 0,
                "zone": None,
                "source": "espn",
            },
        ]
    )
    lineups = pd.DataFrame(
        [
            {
                "match_id": MATCH_ID,
                "team": team,
                "is_home": is_home,
                "formation": formation,
                "player_id": player_id,
                "player_name": name,
                "shirt_number": float(player_id % 100),
                "role": role,
                "position": position,
                "position_detail": detail,
                "formation_place": place,
                "source": "espn",
            }
            for team, is_home, formation, player_id, name, role, position, detail, place in [
                # written forwards-first: the page orders the eleven itself
                ("Monza", True, "3-4-2-1", 384409, "Gustavo Varela", "starter", "F", "F", 9.0),
                ("Monza", True, "3-4-2-1", 259807, "Ricardo Mangas", "starter", "M", "LM", 3.0),
                ("Monza", True, "3-4-2-1", 250420, "Demba Thiam", "starter", "G", "G", 1.0),
                ("Monza", True, "3-4-2-1", 238810, "Patrick Cutrone", "sub", "F", "SUB", 0.0),
                ("Monza", True, "3-4-2-1", 111111, "Yvan Maye", "sub", "M", "SUB", 0.0),
                ("Como", False, "4-2-3-1", 300001, "Jean Butez", "starter", "G", "G", 1.0),
                ("Como", False, "4-2-3-1", 300010, "Nico Paz", "starter", "M", "AM", 10.0),
            ]
        ]
    )
    _write_record(tmp_path, players)
    sofa = tmp_path / "external" / "sofascore"
    pd.DataFrame(team_stats).to_parquet(sofa / "match_team_stats.parquet", index=False)
    incidents.to_parquet(sofa / "match_incidents.parquet", index=False)
    shots.to_parquet(sofa / "all_shots_with_xg.parquet", index=False)
    (tmp_path / "external" / "espn").mkdir(parents=True)
    lineups.to_parquet(tmp_path / "external" / "espn" / "lineups.parquet", index=False)
    monkeypatch.setattr(W, "DATA_DIR", tmp_path)
    monkeypatch.setattr(W, "_sofascore_match_lookup", None)
    monkeypatch.setattr(W, "_parquet_cache", {})
    return tmp_path


def _page(record, url: str = "/api/match/2026-12-05/Monza/Como") -> dict:
    with W.app.test_client() as client:
        return client.get(url).get_json()


# --- team numbers -----------------------------------------------------------------


def test_the_stats_tab_has_every_number_the_record_holds(record):
    stats = _page(record)["team_stats"]
    rows = {row["key"]: row for row in stats["ALL"]}
    # in the page's own order, and nothing the fixture does not hold (no offsides, no tackles)
    assert [row["key"] for row in stats["ALL"]] == [
        "possession",
        "xg",
        "total_shots",
        "shots_on_target",
        "corners",
        "gk_saves",
        "passes",
        "accurate_passes",
        "fouls",
        "yellow_cards",
    ]
    assert (rows["possession"]["home_display"], rows["possession"]["away_display"]) == ("33%", "67%")
    assert (rows["possession"]["home_share"], rows["possession"]["away_share"]) == (32.7, 67.3)
    assert (rows["xg"]["home_display"], rows["xg"]["away_display"]) == ("1.87", "0.95")
    # a count's bar is the side's part of the two sides' total
    assert (
        rows["total_shots"]["home_display"],
        rows["total_shots"]["home_share"],
        rows["total_shots"]["away_share"],
    ) == ("11", 44.0, 56.0)
    # "made of attempted": the text says both, the bar is the accuracy
    assert rows["accurate_passes"]["home_display"] == "229/323 (71%)"
    assert rows["accurate_passes"]["away_display"] == "589/673 (88%)"
    assert (rows["accurate_passes"]["home_share"], rows["accurate_passes"]["away_share"]) == (70.9, 87.5)
    # nil-nil on a count draws no bar and divides by nothing
    assert (rows["yellow_cards"]["home_share"], rows["yellow_cards"]["away_share"]) == (100.0, 0.0)


def test_a_half_lists_only_what_the_record_splits_by_half(record):
    stats = _page(record)["team_stats"]
    assert [row["key"] for row in stats["1ST"]] == [
        "xg",
        "total_shots",
        "shots_on_target",
        "corners",
        "fouls",
        "yellow_cards",
    ]
    first = {row["key"]: row for row in stats["1ST"]}
    assert (first["xg"]["home_display"], first["xg"]["away_display"]) == ("0.98", "0.01")
    assert (first["corners"]["home_share"], first["corners"]["away_share"]) == (100.0, 0.0)
    # 0-0 in a half is a row with two empty bars, not a missing row
    assert (first["yellow_cards"]["home_display"], first["yellow_cards"]["home_share"]) == ("0", 0.0)
    assert "2ND" not in stats, "a half the record has no row for is not a tab"


def test_a_number_one_side_lacks_is_a_dash_not_a_zero(record):
    path = record / "external" / "sofascore" / "match_team_stats.parquet"
    rows = pd.read_parquet(path)
    rows.loc[(rows["period"] == "ALL") & (rows["team"] == "Como"), ["gk_saves", "accurate_passes"]] = float("nan")
    rows.to_parquet(path, index=False)
    W._parquet_cache.clear()
    stats = {row["key"]: row for row in _page(record)["team_stats"]["ALL"]}
    assert (stats["gk_saves"]["home_display"], stats["gk_saves"]["away"], stats["gk_saves"]["away_display"]) == (
        "3",
        None,
        "–",
    )
    assert (stats["accurate_passes"]["away_display"], stats["accurate_passes"]["away_share"]) == ("–", 0.0)


# --- the rest of the record ---------------------------------------------------------


def test_the_shot_map_finds_the_shots_under_their_string_id(record):
    shots = _page(record)["shots"]
    assert [(s["player_name"], s["is_home"], s["is_goal"], s["time"], s["added_time"]) for s in shots] == [
        ("Gustavo Varela", True, True, 29, 0),
        ("Nico Paz", False, False, 90, 3),
    ]
    goal = shots[0]
    assert (goal["shot_x"], goal["shot_y"], goal["xg"], goal["body_part"], goal["zone"]) == (
        7.5,
        55.3,
        0.5,
        "left-foot",
        "the centre of the box",
    )


def test_each_sides_shots_are_drawn_under_its_name_the_right_way_up():
    page = TEMPLATE.read_text()
    # the home side in the left half, the away side in the right half
    assert "const left = isHome ? s.shot_x : 100 - s.shot_x;" in page
    # shot_y < 50 is the shooter's right: the top of the picture facing the left goal, the bottom facing the right
    assert "const top = isHome ? s.shot_y : 100 - s.shot_y;" in page
    # the picture scales with the page: no pixel positions, no fixed width
    assert "left:${left}%;top:${top}%" in page
    assert "width:${W}px;height:${H}px" not in page


def test_the_line_ups_come_with_formation_order_and_minutes(record):
    lineups = _page(record)["lineups"]
    home = lineups["home"]
    assert home["formation"] == "3-4-2-1" and lineups["away"]["formation"] == "4-2-3-1"
    # keeper, midfield, attack: not the order of the file
    assert [(m["name"], m["position"], m["minutes"]) for m in home["starters"]] == [
        ("Demba Thiam", "G", 90),
        ("Ricardo Mangas", "M", 90),
        ("Gustavo Varela", "F", 89),
    ]
    bench = {m["name"]: m["minutes"] for m in home["bench"]}
    # a man the player table has no row for never came on: no minutes, not 0
    assert bench == {"Patrick Cutrone": 1, "Yvan Maye": None}
    assert home["starters"][0]["shirt_number"] == 20


def test_the_player_table_carries_what_the_record_counts_and_nothing_else(record):
    players = _page(record)["player_stats"]
    home = players["home"]
    assert [p["name"] for p in home] == ["Demba Thiam", "Ricardo Mangas", "Gustavo Varela", "Patrick Cutrone"]
    keeper, mangas = home[0], home[1]
    assert (keeper["saves"], mangas["saves"]) == (3, None), "an outfield player's saves are not held: None, not 0"
    assert (mangas["goals"], mangas["assists"], mangas["total_shots"], mangas["xg"], mangas["xa"]) == (
        1,
        1,
        3,
        0.54,
        0.5,
    )
    assert home[3]["is_starter"] is False and home[3]["minutes"] == 1
    assert players["away"][1]["yellow_cards"] == 1
    for unsourced in ("rating", "key_passes", "tackles", "duels_won", "big_chances_created", "xgot"):
        assert unsourced not in mangas, f"{unsourced} has no source and is back in the payload"


def test_the_timeline_is_the_records_and_in_order(record):
    events = _page(record)["events"]
    assert [(g["minute"], g["player"], g["assist"]) for g in events["goals"]] == [
        (29, "Gustavo Varela", ""),
        (56, "Ricardo Mangas", "Dany Mota"),
    ]
    assert events["cards"] == [
        {"minute": 65, "added_time": 0, "is_home": False, "player": "Nico Paz", "card_type": "yellow"}
    ]
    assert events["substitutions"] == [
        {"minute": 90, "added_time": 1, "is_home": True, "player_out": "Gustavo Varela", "player_in": "Patrick Cutrone"}
    ]


def test_the_page_finds_the_match_with_its_sides_the_other_way_round(record):
    data = _page(record, "/api/match/2026-12-05/Como/Monza")
    assert (data["match"]["home_team"], data["match"]["away_team"]) == ("Monza", "Como")
    assert (data["match"]["home_score"], data["match"]["away_score"]) == (2, 0)  # no frame row: the record's score
    assert data["team_stats"]["ALL"]


def test_a_match_the_record_does_not_hold_is_an_empty_page_not_an_error(record):
    data = _page(record, "/api/match/2008-02-03/Roma/Siena")
    assert data["team_stats"] == {} and data["shots"] == []
    assert data["player_stats"] == {"home": [], "away": []}
    assert data["events"] == {"goals": [], "cards": [], "substitutions": []}


def test_a_match_ingested_after_the_dashboard_started_has_a_page(record):
    """The id lookup was built once per process: a match played this afternoon
    had no detail page until somebody restarted the dashboard."""
    assert _page(record, "/api/match/2026-12-06/Lecce/Roma")["player_stats"]["home"] == []
    path = record / "external" / "sofascore" / "player_match_stats.parquet"
    rows = pd.read_parquet(path)
    late = _player_row("Wladimiro Falcone", 500001, True, "G", True, 90.0)
    late.update(match_id=401879999, date="2026-12-06", home_team="Lecce", away_team="Roma", team="Lecce")
    stamp = path.stat().st_mtime
    pd.concat([rows, pd.DataFrame([late])], ignore_index=True).to_parquet(path, index=False)
    import os

    os.utime(path, (stamp + 60, stamp + 60))  # the rewrite is a minute newer, whatever the filesystem's clock does
    W._parquet_cache.clear()  # the row cache has its own five-minute life
    data = _page(record, "/api/match/2026-12-06/Lecce/Roma")
    assert [p["name"] for p in data["player_stats"]["home"]] == ["Wladimiro Falcone"]


# --- the page ---------------------------------------------------------------------


def test_the_page_draws_one_bar_a_side_and_no_number_without_a_source():
    page = TEMPLATE.read_text()
    for dead in (
        "rating-badge",
        "ratingClass",
        "p.rating",
        "key_passes",
        "duels_won",
        "Sofascore",
        "bigChanceCreated",
        "touchesInOppBox",
        "stat-row__bars",
    ):
        assert dead not in page, f"the match page still carries {dead!r}"
    rows = page[page.index("function statRows(period)") : page.index("function showStatPeriod(period)")]
    # the old markup drew both sides' bars on both sides of the label
    assert rows.count("stat-row__bar--home") == 1 and rows.count("stat-row__bar--away") == 1
    assert "${r.home_display}" in rows and "${r.away_share}" in rows
    # every stat the endpoint can send is a column of the record's team table
    held = {
        "possession",
        "xg",
        "total_shots",
        "shots_on_target",
        "shots_off_target",
        "blocked_shots",
        "corners",
        "offsides",
        "gk_saves",
        "total_passes",
        "accurate_passes",
        "total_crosses",
        "accurate_crosses",
        "total_long_balls",
        "accurate_long_balls",
        "total_tackles",
        "tackles_won",
        "interceptions",
        "clearances",
        "fouls",
        "yellow_cards",
        "red_cards",
    }
    asked = set()
    for _key, _label, column, _kind in W._MATCH_STAT_ROWS:
        asked.update([column] if isinstance(column, str) else column)
    assert asked <= held, f"the Stats tab asks for columns the record does not write: {sorted(asked - held)}"


def test_the_live_team_table_holds_every_column_the_stats_tab_asks_for():
    path = W.DATA_DIR / "external" / "sofascore" / "match_team_stats.parquet"
    if not path.exists():
        pytest.skip("no match record on this machine")
    import pyarrow.parquet as pq

    columns = set(pq.read_schema(path).names)
    asked = set()
    for _key, _label, column, _kind in W._MATCH_STAT_ROWS:
        asked.update([column] if isinstance(column, str) else column)
    assert asked <= columns, f"the record's team table lost {sorted(asked - columns)}"
