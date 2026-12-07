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

- `get_player_stats` (820 lines, six sections) read four sources' files that
  have not existed since the rebuild, each inside a broad `except`. For Lautaro
  Martinez it returned no season goals or assists at all, a "Season 2025-26"
  block of 38 matches (a date literal that joined two seasons) with tackles 0,
  touches 0 and big chances 0 marked "Exact numbers", and a table of his
  matches with a rating of "-". Asked for "Martinez" at Inter it returned
  Lautaro's matches beside Josep Martinez's market value: its own name match,
  first row that fits.
- `get_match_players` answered every question with `{"error": "'rating'"}`: it
  sorted the team sheet by a column the record does not hold.
- `get_team_detail` had no scorers (the same dead file) and one "recent
  result", from the snapshot of the last results fetch.

They read the match record now, through the builders the pages use
(`web/match_record.py`), and say what happened when there is nothing to show.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from scripts.utils import match_timing
from tests.test_player_page import UNSOURCED, _row, pages  # noqa: F401 - `pages` is the player page's fixture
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


def _engine(match_key, home, away, league, date=None):
    return {
        "home_players": [
            _man(2, "Bench Man", "Inter", "mixed", 0.20),
            _man(1, "First Striker", "Inter", "starter", 0.40),
            _man(3, "New Signing", "Inter", "starter", 0.10, source="position_base"),
        ],
        "away_players": [_man(9, "Away Nine", "Torino", "starter", 0.25)],
    }


@pytest.fixture
def fixture_on_file(tmp_path, monkeypatch):
    """One fixture, a gate file and a player table in a temp tree."""
    monkeypatch.setattr(advisor, "UPCOMING_DIR", tmp_path)
    monkeypatch.setattr(advisor, "DATA_DIR", tmp_path)
    monkeypatch.setattr(match_timing, "DATA_DIR", tmp_path)  # the season's clubs: never the live tree's
    monkeypatch.setattr(match_timing, "get_current_season", lambda: "2026-2027")
    monkeypatch.setattr(advisor, "_PLAYER_GATE", tmp_path / "backtest.json")
    monkeypatch.setattr(advisor, "get_current_season", lambda: "2026-2027")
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
    rows.append(("2026-2027", "2026-09-10", "Torino", 9, 90.0, 1, None, 2, None))  # no assist count, no xG on file
    table = tmp_path / "external" / "sofascore"
    table.mkdir(parents=True)
    pd.DataFrame(
        rows, columns=["season", "date", "team", "player_id", "minutes", "goals", "assists", "total_shots", "xg"]
    ).to_parquet(table / "player_match_stats.parquet")
    return tmp_path


def test_scorers_are_the_measured_engines_with_their_tier(fixture_on_file, monkeypatch):
    asked = {}

    def engine(match_key, home, away, league, date=None):
        asked.update(match=match_key, date=date)
        return _engine(match_key, home, away, league, date)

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


def test_a_season_total_the_record_does_not_hold_is_none_not_zero(fixture_on_file, monkeypatch):
    """The season totals were `int(sum())` over the column: a man whose matches
    carry no xG had a season xG of 0.0, and no assist count read as 0 assists."""
    monkeypatch.setattr("scripts.betting.player_predictions.match_player_floors", _engine)
    out = json.loads(advisor._tool_get_match_scorers({"home_team": "Inter", "away_team": "Torino"}))
    nine = out["away_scorers"][0]
    assert (nine["season_matches"], nine["season_goals"], nine["season_shots"]) == (1, 1, 2)
    assert nine["season_xg"] is None and nine["season_assists"] is None


def test_scorers_say_when_the_season_totals_could_not_be_read(fixture_on_file, monkeypatch):
    monkeypatch.setattr("scripts.betting.player_predictions.match_player_floors", _engine)
    (fixture_on_file / "external" / "sofascore" / "player_match_stats.parquet").unlink()
    out = json.loads(advisor._tool_get_match_scorers({"home_team": "Inter", "away_team": "Torino"}))
    # the engine's numbers still stand; the totals are named as unread, not left out in silence
    assert out["home_scorers"][0]["goal_prob"] == 0.40
    assert "season_goals" not in out["home_scorers"][0]
    assert "player_match_stats.parquet is not on disk" in out["season_totals_detail"]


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


# --- the player, team and played-match tools read the match record ----------------


@pytest.fixture
def record(pages, tmp_path, monkeypatch):  # noqa: F811 - the imported fixture, asked for by name
    """The player page's small record (`tests/test_player_page.py::pages`) with
    the advisor reading the same tree, an away side for one match, that match's
    incidents and a match table. Returns the dashboard's test client."""
    monkeypatch.setattr(advisor, "DATA_DIR", tmp_path)
    monkeypatch.setattr(match_timing, "DATA_DIR", tmp_path)  # the season's clubs: never the live tree's
    monkeypatch.setattr(match_timing, "get_current_season", lambda: "2026-2027")
    monkeypatch.setattr(advisor, "UPCOMING_DIR", tmp_path / "upcoming")
    monkeypatch.setattr(advisor, "_PLAYER_GATE", tmp_path / "backtest.json")
    monkeypatch.setattr(advisor, "get_current_season", lambda: "2026-2027")
    (tmp_path / "upcoming").mkdir()

    table = tmp_path / "external" / "sofascore" / "player_match_stats.parquet"
    away = _row(
        "2026-2027",
        "2026-09-05",
        2,
        "Napoli",
        "Inter",
        50,
        "Away Striker",
        "F",
        goals=1.0,
        total_shots=2.0,
        shots_on_target=1.0,
        xg=0.76,
        home_team="Inter",
        away_team="Napoli",
        is_home=False,
    )
    others = [
        # came on in that match; the feed has no minutes for him (33 such rows in the record)
        _row("2026-2027", "2026-09-05", 2, "Inter", "Napoli", 51, "Home Sub", "M", starter=False, minutes=None),
        _row("2026-2027", "2026-09-12", 20, "Napoli", "Lecce", 60, "Rasmus Højlund", "F", goals=1.0, xg=0.6),
        # one surname, nobody of this season; the surname's first letter is one man's initial
        _row("2017-2018", "2018-02-11", 21, "Inter", "Bologna", 61, "Lisandro López", "D"),
        _row("2017-2018", "2018-03-04", 22, "Udinese", "Roma", 62, "Maxi López", "F", goals=1.0, xg=0.5),
        # a whole name that is one word of a later player's
        _row("2012-2013", "2013-04-07", 23, "Milan", "Genoa", 63, "Robinho", "F", goals=1.0, xg=0.3),
        _row("2026-2027", "2026-09-13", 24, "Genoa", "Como", 64, "Robinho Junior", "F"),
        # ... and of a later team-mate's, at the same club
        _row("2019-2020", "2019-11-03", 25, "Fiorentina", "Parma", 65, "Pedro", "F"),
        _row("2026-2027", "2026-09-13", 26, "Fiorentina", "Monza", 66, "Pedro Gonçalves", "M", goals=1.0, xg=0.2),
    ]
    pd.DataFrame([*pd.read_parquet(table).to_dict("records"), away, *others]).to_parquet(table)

    def incident(kind, minute, home, player, **more):
        row = {
            "match_id": 2,
            "incident_type": kind,
            "incident_class": more.pop("incident_class", None),
            "minute": minute,
            "added_time": more.pop("added_time", None),
            "player_name": player,
            "is_home": home,
            "player_in_name": None,
            "card_type": None,
            "goal_type": None,
            "assist_player": None,
            "source": "espn",
        }
        row.update(more)
        return row

    pd.DataFrame(
        [
            incident("goal", 70, True, "Lautaro Martínez", goal_type="regular"),
            incident("goal", 12, True, "Lautaro Martínez", goal_type="regular", assist_player="Home Winger"),
            incident("goal", 45, False, "Away Striker", goal_type="penalty", added_time=2),
            incident("card", 30, True, "Lautaro Martínez", card_type="yellow"),
            incident("substitution", 60, True, "Home Winger", player_in_name="Home Sub"),
            {**incident("goal", 5, True, "Somebody Else"), "match_id": 11},  # another match's goal
        ]
    ).to_parquet(tmp_path / "external" / "sofascore" / "match_incidents.parquet")

    def match(date, home, away_team, home_score, away_score, home_xg=None, away_xg=None):
        return {
            "match_id": f"{date}_{home}_{away_team}",
            "match_date": pd.Timestamp(date),
            "season": "2026-2027",
            "home_team": home,
            "away_team": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "home_xg": home_xg,
            "away_xg": away_xg,
        }

    (tmp_path / "parsed").mkdir()
    pd.DataFrame(
        [
            match("2026-08-23", "Milan", "Inter", 3.0, 1.0, 1.9, 0.8),
            match("2026-09-05", "Inter", "Napoli", 2.0, 1.0, 2.41, 0.76),
            match("2026-09-20", "Torino", "Inter", 0.0, 0.0),
            match("2026-10-10", "Inter", "Parma", 2.0, 1.0, 0.23, 1.1),
            match("2026-10-17", "Roma", "Lazio", 1.0, 0.0),
            match("2026-12-13", "Inter", "Torino", None, None),  # still to play: not a result
        ]
    ).to_parquet(tmp_path / "parsed" / "matches.parquet")
    return pages


def _stats(args: dict) -> dict:
    return json.loads(advisor._tool_get_player_stats(args))


def _page(client, team: str, name: str) -> dict:
    return client.get(f"/api/player/{team}/{name}").get_json()


def _leaves(value) -> list:
    """Every value a payload holds, at any depth."""
    if isinstance(value, dict):
        return [leaf for inner in value.values() for leaf in _leaves(inner)]
    if isinstance(value, list):
        return [leaf for inner in value for leaf in _leaves(inner)]
    return [value]


def test_a_players_numbers_are_his_pages(record):
    page = _page(record, "Inter", "Lautaro Martínez")
    out = _stats({"player": "lautaro martinez"})  # no accent, no capitals: a chat question

    assert (out["record"], out["transfermarkt"]) == ("ok", "ok")
    assert out["player"] == page["player"] and out["player"]["team"] == "Inter"
    assert out["season_stats"] == page["season_stats"]
    assert (out["season_stats"]["season"], out["played_this_season"]) == ("2026-2027", True)
    # the page's own sums: two matches this season, the third is last season's
    assert (out["season_stats"]["matches"], out["season_stats"]["goals"], out["season_stats"]["minutes"]) == (2, 2, 120)
    assert out["career"] == {key: value for key, value in page["career"].items() if key != "recent"}
    assert out["last_10_matches"]["goals"] == page["career"]["recent"]["goals"] == 3
    assert out["market_value_history"] == page["market_value_history"]
    # his last matches are the top of the page's log, number for number
    assert len(out["last_matches"]) == len(page["match_log"]) == 3
    for mine, his in zip(out["last_matches"], page["match_log"], strict=True):
        assert {key: value for key, value in mine.items() if key != "match"} == {
            key: his[key] for key in mine if key != "match"
        }
    assert out["last_matches"][0]["match"] == "Inter 2-1 Parma"
    # one line per season at each club, the page's rows
    assert [(club["team"], club["matches"]) for club in out["clubs"]] == [("Inter", 3)]
    by_season = page["career_history"][0]["by_season"]
    assert [(line["season"], line["goals"], line["xg"]) for line in out["clubs"][0]["seasons"]] == [
        (line["season"], line["goals"], line["xg"]) for line in by_season
    ]


def test_a_keepers_answer_carries_his_saves(record):
    page = _page(record, "Inter", "Josep Martínez")
    out = _stats({"player": "Josep Martinez"})
    assert out["player"]["is_gk"] is True
    assert (out["season_stats"]["saves"], out["last_matches"][0]["saves"]) == (3, 3)
    assert out["career"]["clean_sheets"] == page["career"]["clean_sheets"] == 1
    assert [club["team"] for club in out["clubs"]] == ["Inter", "Genoa"]
    # no league match of his in two seasons between Genoa and Inter: the record does not say why
    assert out["seasons_without_a_league_match"] == ["2024-2025", "2025-2026"]


def test_a_transfermarkt_number_is_the_players_own(record):
    """FAILS ON THE OLD TOOL: it matched the market block on its own, first row
    whose name fits, and put Josep Martinez's value and fee under Lautaro's
    matches."""
    lautaro = _stats({"player": "Lautaro Martinez"})
    assert lautaro["player"]["market_value_eur"] == 85_000_000
    arrival = lautaro["player"]["arrival"]
    assert (arrival["fee_eur"], arrival["from_club"], arrival["season"]) == (25_000_000, "Racing Club", "2018-2019")
    # nothing of his team-mate's (EUR 14M from Genoa, valued at 10M) is anywhere in the answer
    said = _leaves(lautaro)
    assert 14_000_000 not in said and 10_000_000 not in said and "Genoa" not in json.dumps(lautaro)

    josep = _stats({"player": "Josep Martinez"})["player"]
    assert (josep["market_value_eur"], josep["arrival"]["fee_eur"]) == (10_000_000, 14_000_000)


def test_a_surname_two_men_share_names_both_and_answers_with_neither(record):
    """FAILS ON THE OLD TOOL: "Martinez" at Inter came back as one payload,
    Lautaro's matches and Josep's market value."""
    out = _stats({"player": "Martinez", "team": "Inter"})
    assert out["record"] == "ambiguous"
    assert {(man["name"], man["team"]) for man in out["candidates"]} == {
        ("Lautaro Martínez", "Inter"),
        ("Josep Martínez", "Inter"),
    }
    assert "player" not in out and "season_stats" not in out and "market_value_eur" not in json.dumps(out)


def test_two_men_with_one_name_are_two_men(record):
    # by name alone the record cannot say which Danilo: both are named, with their clubs
    out = _stats({"player": "Danilo"})
    assert out["record"] == "ambiguous"
    assert [(man["team"], man["last_match"]) for man in out["candidates"]] == [
        ("Juventus", "2024-12-14"),
        ("Udinese", "2011-04-03"),
    ]
    # with his club he is one man: his own value from his own season's page, not the
    # 19-year-old Danilo's on another club's page this season
    juventus = _stats({"player": "Danilo", "team": "Juventus"})
    assert (juventus["record"], juventus["player"]["team"]) == ("ok", "Juventus")
    assert (juventus["player"]["market_value_eur"], juventus["player"]["market_value_season"]) == (
        3_500_000,
        "2024-2025",
    )
    assert "contract_until" not in juventus["player"]  # a contract on a page of seasons ago is history
    # his last league match is two seasons back: the answer says so
    assert (juventus["season_stats"]["season"], juventus["played_this_season"]) == ("2024-2025", False)


def test_a_shared_surname_is_never_answered_with_the_man_whose_initial_it_shares(record):
    """Found by the review of the first version, which asked the page's matcher:
    its last rule is "same last word, same first letter", and for a question of
    one word the first letter is the surname's own. "Lopez" came back as
    Lisandro López out of seven men, "Maggio" as Mattia and "Motta" as Marco."""
    out = _stats({"player": "Lopez"})
    assert out["record"] == "ambiguous"
    assert [(man["name"], man["team"]) for man in out["candidates"]] == [
        ("Maxi López", "Udinese"),
        ("Lisandro López", "Inter"),
    ]
    # an initial stands for a word of his name that begins with it, and for nothing else
    assert _stats({"player": "M. Lopez"})["player"]["name"] == "Maxi López"
    assert _stats({"player": "L. Martinez"})["player"]["name"] == "Lautaro Martínez"
    assert _stats({"player": "J. Martinez"})["player"]["name"] == "Josep Martínez"
    assert _stats({"player": "X. Martinez"})["record"] == "no_player"


def test_a_letter_no_accent_can_be_stripped_from_is_still_found(record):
    """The first version answered "The match record holds no player called
    'Hojlund'. Say so." for a man with a match that week: ø is not an o with an
    accent, and neither are ı, ł, đ or ß."""
    for asked in ("Hojlund", "rasmus hojlund", "Rasmus Højlund"):
        out = _stats({"player": asked})
        assert (out["record"], out["player"]["name"], out["player"]["team"]) == ("ok", "Rasmus Højlund", "Napoli")
    assert _stats({"player": "MBala Nzola"})["player"]["name"] == "M'Bala Nzola"  # the apostrophe is not a letter


def test_a_whole_name_is_not_hidden_behind_a_longer_one(record):
    """The first version looked at this season's men first and stopped there:
    "Robinho" was Robinho Junior and the man listed as Robinho was never offered."""
    out = _stats({"player": "Robinho"})
    assert out["record"] == "ambiguous"
    assert [(man["name"], man["team"]) for man in out["candidates"]] == [
        ("Robinho Junior", "Genoa"),
        ("Robinho", "Milan"),
    ]
    assert _stats({"player": "Robinho", "team": "Milan"})["season_stats"]["season"] == "2012-2013"
    assert _stats({"player": "Robinho Junior"})["player"]["team"] == "Genoa"
    # the same at ONE club: his name as the record writes it, with his club, is him
    pedro = _stats({"player": "Pedro", "team": "Fiorentina"})
    assert (pedro["player"]["name"], pedro["season_stats"]["season"], pedro["played_this_season"]) == (
        "Pedro",
        "2019-2020",
        False,
    )
    assert _stats({"player": "Pedro Goncalves"})["season_stats"]["season"] == "2026-2027"
    # one man of this season fits "Goncalves" and nobody is listed under that word alone: it is him
    assert _stats({"player": "Goncalves"})["player"]["name"] == "Pedro Gonçalves"


def test_every_man_of_the_record_is_reached_by_his_own_name_and_club(record, tmp_path):
    table = pd.read_parquet(tmp_path / "external" / "sofascore" / "player_match_stats.parquet")
    latest = table.sort_values("date").groupby("player_id").tail(1)
    assert len(latest) >= 15
    for row in latest.itertuples():
        out = _stats({"player": row.player_name, "team": row.team})
        assert (out["record"], out["player"]["name"], out["player"]["team"]) == ("ok", row.player_name, row.team)
        assert out["career"]["matches"] == int((table["player_id"] == row.player_id).sum())


def test_what_a_long_answer_loses_is_the_oldest_seasons(record):
    """Telegram cuts a tool answer at 6,000 characters from the end."""
    keys = list(_stats({"player": "Josep Martinez"}))
    assert keys[:4] == ["query", "record", "transfermarkt", "_note"]
    assert keys[-1] == "clubs" and keys.index("market_value_history") < keys.index("clubs")


def test_a_transfermarkt_page_that_cannot_be_read_is_said_not_shown_as_no_value(record, tmp_path):
    pages_dir = tmp_path / "external" / "transfermarkt"
    for transfers in pages_dir.glob("transfers_*.parquet"):
        _damage(transfers)
    out = _stats({"player": "Lautaro Martinez"})
    # the squad pages were read: his value stands; the fee could not be, and the answer says so
    assert (out["transfermarkt"], out["player"]["market_value_eur"]) == ("ok", 85_000_000)
    assert out["transfermarkt_arrival"] == "unreadable" and "arrival" not in out["player"]
    for squad in pages_dir.glob("market_values_*.parquet"):
        _damage(squad)
    out = _stats({"player": "Josep Martinez"})
    assert (out["record"], out["transfermarkt"]) == ("ok", "unreadable")
    assert "market_value_eur" not in out["player"] and out["market_value_history"] == []
    assert out["season_stats"]["saves"] == 3  # the record's numbers are untouched


def test_a_club_that_went_down_is_still_in_the_record(record):
    # Palermo is not one of this season's clubs; the record holds its matches
    out = _stats({"player": "Miccoli", "team": "Palermo"})
    assert (out["record"], out["player"]["name"], out["player"]["team"]) == ("ok", "Fabrizio Miccoli", "Palermo")
    # one of his two matches predates shot locations: the xG is the other's, and its rate too
    assert (out["career"]["matches"], out["career"]["xg_matches"], out["career"]["xg"]) == (2, 1, 0.4)
    assert out["last_matches"][-1]["xg"] is None
    assert out["seasons_without_a_league_match"] == ["2011-2012"]
    assert "error" in _stats({"player": "Miccoli", "team": "Atlantis"})


def test_a_player_the_record_does_not_hold_is_no_player(record):
    out = _stats({"player": "Zlatan Nobody"})
    assert out["record"] == "no_player" and "no player called 'Zlatan Nobody'" in out["record_detail"]
    assert "season_stats" not in out and "player" not in out
    # asked for at a club: still nobody, and no squad page names him either
    at_club = _stats({"player": "Zlatan Nobody", "team": "Inter"})
    assert (at_club["record"], at_club["transfermarkt"]) == ("no_player", "no_listing")
    assert at_club["player"] == {"name": "Zlatan Nobody", "team": "Inter"}
    assert "season_stats" not in at_club


def _delete(path: Path) -> None:
    path.unlink()


def _damage(path: Path) -> None:
    path.write_bytes(b"this is not a parquet file")


def _empty(path: Path) -> None:
    pd.read_parquet(path).head(0).to_parquet(path)


def _drop_player_id(path: Path) -> None:
    pd.read_parquet(path).drop(columns=["player_id"]).to_parquet(path)


@pytest.mark.parametrize(
    ("spoil", "reason"),
    [
        (_delete, "is not on disk"),
        (_damage, "could not be read"),
        (_empty, "holds no rows"),
        (_drop_player_id, "has no column player_id"),
    ],
)
def test_a_table_that_cannot_be_read_is_unreadable_not_no_player(record, tmp_path, spoil, reason):
    """FAILS ON THE OLD TOOL: every read sat inside `except Exception`, so a
    missing file was "no stats for this player"."""
    spoil(tmp_path / "external" / "sofascore" / "player_match_stats.parquet")
    for out in (
        _stats({"player": "Lautaro Martinez"}),
        json.loads(advisor._tool_get_match_players({"home": "Inter", "away": "Napoli"})),
    ):
        assert out["record"] == "unreadable"
        assert "data/external/sofascore/player_match_stats.parquet" in out["record_detail"]
        assert reason in out["record_detail"]
        assert "season_stats" not in out and "home_team_sheet" not in out
    team = json.loads(advisor._tool_get_team_detail({"team": "Inter"}))
    assert team["record"] == "unreadable" and "top_scorers" not in team
    assert f"scorers: data/external/sofascore/player_match_stats.parquet {reason}" in team["record_detail"]
    # the other table was read: its block is there
    assert len(team["recent_results"]) == 4


def test_the_team_tools_results_and_scorers_are_the_match_records(record, tmp_path):
    """FAILS ON THE OLD TOOL: recent results were the last results fetch's
    snapshot (one row on 2026-12-05) and the scorers a file that is gone."""
    (tmp_path / "upcoming" / "results.json").write_text(
        json.dumps(
            {
                "results": [
                    {"home_team": "Inter", "away_team": "Roma", "home_score": 9, "away_score": 9, "date": "2026-12-01"}
                ]
            }
        )
    )
    out = json.loads(advisor._tool_get_team_detail({"team": "Inter"}))
    assert out["record"] == "ok" and "record_detail" not in out
    # the match table's played rows, newest first; the fixture still to play is not one of them
    assert [(r["date"], r["match"], r["score"], r["venue"], r["outcome"]) for r in out["recent_results"]] == [
        ("2026-10-10", "Inter vs Parma", "2-1", "home", "win"),
        ("2026-09-20", "Torino vs Inter", "0-0", "away", "draw"),
        ("2026-09-05", "Inter vs Napoli", "2-1", "home", "win"),
        ("2026-08-23", "Milan vs Inter", "3-1", "away", "loss"),
    ]
    away_day = out["recent_results"][3]
    assert (away_day["xg_for"], away_day["xg_against"]) == (0.8, 1.9)
    # a match with no xG on file has none, not 0.0
    assert out["recent_results"][1]["xg_for"] is None
    # this season's scorers at the club, the player page's own totals
    assert out["scorers_season"] == "2026-2027"
    page = _page(record, "Inter", "Lautaro Martínez")["season_stats"]
    assert out["top_scorers"] == [
        {
            "player": "Lautaro Martínez",
            **{key: page[key] for key in ("matches", "starts", "minutes", "goals", "assists", "xg", "xa")},
            "total_shots": page["total_shots"],
            "goals_per_90": page["goals_per_90"],
        }
    ]
    assert [(man["player"], man["assists"]) for man in out["top_assisters"]] == [("Lautaro Martínez", 1)]


def test_a_played_matchs_team_sheets_and_events_are_the_records(record):
    """FAILS ON THE OLD TOOL: `{"error": "'rating'"}` for every match."""
    out = json.loads(advisor._tool_get_match_players({"home": "Napoli", "away": "Inter"}))  # either order
    assert (out["record"], out["match"], out["date"], out["score"]) == ("ok", "Inter vs Napoli", "2026-09-05", "2-1")
    home = out["home_team_sheet"].splitlines()
    assert home[0] == "### Inter"
    assert (
        home[1]
        == "| Player | Pos | XI | Min | G | A | Shots | SoT | xG | xA | Fouls | Fouled | Offside | YC | RC | Saves |"
    )
    # keeper first, the record's numbers; '-' where the record counts nothing for him
    assert home[3] == "| Josep Martínez | G | XI | 90 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0 | 0 | 0 | 0 | 0 | 3 |"
    assert home[4] == "| Lautaro Martínez | F | XI | 90 | 2 | 1 | 6 | 3 | 2.18 | 0.16 | 0 | 0 | 0 | 1 | 0 | - |"
    # minutes the record does not hold are a dash, not 0 (the page's payload said 0)
    assert home[5] == "| Home Sub | M | sub | - | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0 | 0 | 0 | 0 | 0 | - |"
    assert out["away_team_sheet"].splitlines()[3].startswith("| Away Striker | F | XI | 90 | 1 | 0 | 2 | 1 | 0.76 |")
    # the match's own incidents, in order, each with the side it counted for
    assert out["goals"] == [
        {"minute": "12'", "team": "Inter", "scorer": "Lautaro Martínez", "assist": "Home Winger"},
        {"minute": "45+2'", "team": "Napoli", "scorer": "Away Striker", "type": "penalty"},
        {"minute": "70'", "team": "Inter", "scorer": "Lautaro Martínez"},
    ]
    assert out["cards"] == [{"minute": "30'", "team": "Inter", "player": "Lautaro Martínez", "card": "yellow"}]
    assert out["substitutions"] == [{"minute": "60'", "team": "Inter", "on": "Home Sub", "off": "Home Winger"}]
    assert "not_yet_played" not in out


def test_a_fixture_still_to_play_is_not_the_match_on_the_sheet(record, tmp_path):
    (tmp_path / "upcoming" / "predictions.json").write_text(
        json.dumps({"predictions": [{"home_team": "Napoli", "away_team": "Inter", "date": "2027-01-17"}]})
    )
    out = json.loads(advisor._tool_get_match_players({"home": "Napoli", "away": "Inter"}))
    # the sheet is the last PLAYED meeting, and the answer says the fixture is another match
    assert (out["match"], out["date"]) == ("Inter vs Napoli", "2026-09-05")
    assert (out["not_yet_played"]["match"], out["not_yet_played"]["date"]) == ("Napoli vs Inter", "2027-01-17")


def test_a_match_the_record_does_not_hold_is_no_match(record, tmp_path):
    # in the match table with a score, but no player rows: the tool does not make a sheet up
    out = json.loads(advisor._tool_get_match_players({"home": "Torino", "away": "Inter"}))
    assert out["record"] == "no_match" and "home_team_sheet" not in out
    assert json.loads(advisor._tool_get_match_players({"home": "Inter", "date": "2026-09-06"}))["record"] == "no_match"
    # one club: its most recent match in the table
    assert json.loads(advisor._tool_get_match_players({"home": "Inter"}))["date"] == "2026-10-10"
    assert "error" in json.loads(advisor._tool_get_match_players({"home": "Inter", "away": "inter"}))
    # the sheets stand when the events cannot be read, and the answer says which is missing
    (tmp_path / "external" / "sofascore" / "match_incidents.parquet").unlink()
    out = json.loads(advisor._tool_get_match_players({"home": "Inter", "away": "Napoli"}))
    assert out["record"] == "ok" and "Lautaro" in out["home_team_sheet"]
    assert "goals" not in out and "match_incidents.parquet is not on disk" in out["events_detail"]


def _names(value) -> list[str]:
    """Every key of a payload and every heading of a table inside it."""
    if isinstance(value, dict):
        return [name for key, inner in value.items() for name in (str(key), *_names(inner))]
    if isinstance(value, list):
        return [name for inner in value for name in _names(inner)]
    if isinstance(value, str) and value.startswith("### "):
        return [cell.strip() for cell in value.splitlines()[1].strip("|").split("|")]
    return []


def test_no_tool_names_a_stat_the_record_does_not_hold(record, monkeypatch):
    """FAILS ON THE OLD TOOLS: Rating, KeyP, tackles, touches, duels and big
    chances were keys and table headings, every one a dash or a 0."""
    monkeypatch.setattr("scripts.betting.player_predictions.match_player_floors", _engine)
    payloads = [
        _stats({"player": "Lautaro Martinez"}),
        _stats({"player": "Josep Martinez"}),
        json.loads(advisor._tool_get_team_detail({"team": "Inter"})),
        json.loads(advisor._tool_get_match_players({"home": "Inter", "away": "Napoli"})),
        json.loads(advisor._tool_get_match_scorers({"home_team": "Inter", "away_team": "Torino"})),
    ]
    unsourced = (*UNSOURCED, "keyp", "tkl", "pass", "salary", "wage", "ppda")
    for payload in payloads:
        names = _names(payload)
        assert len(names) > 10  # the walk found the payload's keys
        assert [name for name in names if any(word in name.lower() for word in unsourced)] == []
    assert "Shots" in _names(payloads[3]) and "season_stats" in _names(payloads[0])


def test_the_advisor_reads_no_source_that_is_gone():
    """The tool descriptions and the prompt promised ratings, key passes, wages,
    a second xG feed and World Cup form; the code read their files."""
    source = (ROOT / "web" / "advisor.py").read_text().lower()
    for gone in (
        r"\bunderstat\b",
        "fbref",
        "capology",
        "worldcup",
        "world_cup",
        "intl_player",
        r"[^_]player_stats\.parquet",
        "current_squads",
    ):
        assert not re.search(gone, source), gone
    # the record's tables keep their old folder: the only lines that name it
    assert [line for line in source.splitlines() if "sofascore" in line and '"external", "sofascore"' not in line] == []
    described = {tool["name"]: tool["description"].lower() for tool in advisor.TOOL_DEFINITIONS}
    for tool in ("get_player_stats", "get_match_players", "get_team_detail"):
        assert "match record" in described[tool]
    for tool in ("get_player_stats", "get_match_players"):
        assert "no match rating" in described[tool]


# ─── The money record in the chat ────────────────────────────────────────────
#
# One count of the journal: the ledger's. Until 2026-12-06 three more stood
# beside it. A "Performance" page and a block of Telegram /bankroll split the
# record at 10 April ("Since Improvements"), listed typed claims of that month
# (an accuracy, "Monday+Friday blocked", "O/U 2.5 suspended") and advised on
# buckets of five bets ("DC performing well: consider increasing Kelly"); the
# chat's performance tool counted win rates by confidence label and edge size,
# joined each bet back to the journal by its clubs with no date, and the prompt
# had the model coach on them.


def _bet(bet_id, date, status, **more):
    row = {"bet_id": bet_id, "match": "Milan vs Parma", "date": date, "market": "O/U 2.5", "selection": "Over 2.5",
           "odds": 2.0, "stake": 10.0, "status": status, "league": "serie_a", "placed_at": f"{date}T12:00:00+00:00"}
    if status in ("won", "lost"):
        row.update(profit=10.0 if status == "won" else -10.0, settled_at=f"{date}T22:00:00+00:00")
    return {**row, **more}


@pytest.fixture
def money(ledger_in_tmp, monkeypatch):
    """A journal in tmp_path that the ledger, the journal's readers and the
    advisor all read, and no promotion state on file."""
    from scripts.betting import bet_journal, market_promotion

    path = ledger_in_tmp / "bet_journal.json"
    monkeypatch.setattr(bet_journal, "JOURNAL_PATH", path)
    monkeypatch.setattr(market_promotion, "STATE_PATH", ledger_in_tmp / "market_promotion.json")
    monkeypatch.setattr(advisor, "UPCOMING_DIR", ledger_in_tmp)

    def write(rows):
        path.write_text(json.dumps({"metadata": {}, "bets": {row["bet_id"]: row for row in rows}}))

    return write


def test_the_chats_record_is_the_ledgers_and_carries_no_bucket(money, tmp_path):
    from scripts.betting import ledger, market_promotion

    money([
        # the same two clubs a season apart, under different labels: the old
        # tool gave both the label of whichever row it read last
        _bet("a", "2026-02-22", "lost", confidence="HIGH", edge_pct=11.0),
        _bet("b", "2026-12-06", "won", confidence="MEDIUM", edge_pct=4.0),
        _bet("c", "2026-09-12", "won", match="Lazio vs Milan", market="O/U 1.5", selection="Over 1.5",
             settled_at="2026-12-05T03:00:00+00:00"),  # settled late by a repair: not the latest bet
        _bet("d", "2026-12-13", "pending", match="Inter vs Torino"),
        _bet("e", "2026-03-01", "superseded"),
    ])
    out = json.loads(advisor._tool_get_betting_performance({"days": 30}))
    m = ledger.get_metrics(include_alerts=False)

    assert out["record"] == {"settled": 3, "won": 2, "lost": 1, "push": 0, "voided": 0,
                             "win_rate_decisive_pct": m["record"]["win_rate_decisive"]}
    assert out["roi"]["all_time_pct"] == m["roi"]["all_time_pct"]
    assert out["roi"]["plus_or_minus_pp"] == m["roi"]["all_time_se_pp"]
    assert {k: v["n"] for k, v in out["by_market"].items()} == {"O/U 2.5": 2, "O/U 1.5": 1}
    assert [row["date"] for row in out["recent"]] == ["2026-12-06", "2026-09-12", "2026-02-22"]
    assert "reason to take or to skip a bet" in out["how_to_read"]
    for bucket in ("confidence_calibration", "edge_calibration", "best_pattern", "worst_pattern", "market_breakdown",
                   "trend_7d", "period_days"):
        assert bucket not in out, bucket
    assert "confidence" not in json.dumps(out["recent"])

    # the markets that bet: nothing evaluated, then the gate's own words, then a file nobody can read
    assert out["bet_markets"]["state"] == "not_evaluated"
    market_promotion.STATE_PATH.write_text(json.dumps({"incumbents": {"ou_over_2_5": {
        "market": "O/U 2.5", "side": "Over", "real_stakes": False, "real_stakes_reason": "paper: no edge over the price",
        "stake_scale": 0.5, "stake_reason": "since go-live 0/30 settled", "distance": "z 0.11 < 2.5",
        "real": {"n": 45, "won": 20, "roi_pct": 1.9, "z": 0.11}}}}))
    row = json.loads(advisor._tool_get_betting_performance({}))["bet_markets"][0]
    assert (row["market"], row["money"], row["why"]) == ("O/U 2.5 Over", "paper", "paper: no edge over the price")
    assert row["real_record"] == {"n": 45, "won": 20, "flat_stake_roi_pct": 1.9, "z": 0.11}
    market_promotion.STATE_PATH.write_text("{ cut off")
    assert json.loads(advisor._tool_get_betting_performance({}))["bet_markets"]["state"] == "unreadable"


def test_a_market_is_real_money_in_the_chat_only_when_the_risk_gates_say_so_too(money, monkeypatch):
    """`bet_markets[].money` is what the prompt tells the model to quote. It
    read the promotion state alone: with the book paused, or the market's own
    family stopped, it said "real" over selections that were all going to
    paper, and a stake level without the drawdown cut. It listed the engine's
    two lines only, never a pick market the gate had promoted."""
    from scripts.betting import market_promotion, risk_controls

    money([_bet("a", "2026-12-06", "won")])
    market_promotion.STATE_PATH.write_text(json.dumps({
        "incumbents": {"ou_over_1_5": {
            "market": "O/U 1.5", "side": "Over", "real_stakes": True, "real_stakes_reason": "beats the market",
            "stake_scale": 0.5, "stake_reason": "since go-live 0/30 settled", "distance": "z 0.29 < 2.5",
            "real": {"n": 51, "won": 37, "roi_pct": 2.6, "z": 0.29}}},
        "markets": {
            "player_shots": {"status": "promoted", "reason": "promoted: 61 settled, z 2.7", "distance": "promoted",
                             "real": {"n": 4, "won": 2, "roi_pct": 1.0, "z": 0.1}},
            "h2h": {"status": "paper", "distance": "14/50 settled", "real": None},
        },
    }))

    def markets(gates):
        monkeypatch.setattr(risk_controls, "read_gates", lambda: gates)
        rows = json.loads(advisor._tool_get_betting_performance({}))["bet_markets"]
        return {row["market"]: row for row in rows}

    open_gates = {"allow_betting": True, "reduce_stakes": False, "stake_multiplier": 1.0, "stress_multiplier": 1.0,
                  "reason": "", "checks": {}}
    rows = markets(open_gates)
    assert list(rows) == ["O/U 1.5 Over", "player_shots (promoted pick market)"], "a paper pick market stakes nothing"
    line = rows["O/U 1.5 Over"]
    assert (line["money"], line["why"], line["risk_gates"], line["stake_level"]) == (
        "real", "beats the market", None, 0.5)
    promoted = rows["player_shots (promoted pick market)"]
    assert (promoted["money"], promoted["stake_level"], promoted["short_of_the_bar"]) == ("real", 0.5, None)
    assert promoted["why"] == "promoted: 61 settled, z 2.7" and promoted["real_record"]["n"] == 4

    # a drawdown cut: still real money, at the ladder's scale times the cut, and the note names both
    cut = markets({**open_gates, "reduce_stakes": True, "stake_multiplier": 0.5, "reason": "drawdown 18.7%"})
    line = cut["O/U 1.5 Over"]
    assert (line["money"], line["stake_level"]) == ("real", 0.25)
    assert line["risk_gates"] == "stake x0.5: drawdown 18.7%"
    assert line["stake_why"] == "since go-live 0/30 settled; stake x0.5: drawdown 18.7%"

    # a pause: nothing stakes real money, and the reason is the pause's
    paused = markets({**open_gates, "allow_betting": False, "reason": "drawdown 31% from the peak"})
    for row in paused.values():
        assert (row["money"], row["stake_level"]) == ("paper", None)
        assert row["why"] == "risk pause: drawdown 31% from the peak" == row["risk_gates"]

    # the O/U family's own stop: its line goes to paper, the promoted prop market does not
    stopped = markets({**open_gates, "checks": {"market_health": {"killed": {"O/U": "O/U (12 bets, -23.4% ROI)"}}}})
    assert stopped["O/U 1.5 Over"]["money"] == "paper"
    assert stopped["O/U 1.5 Over"]["why"] == "risk stop on this market: O/U (12 bets, -23.4% ROI)"
    assert stopped["player_shots (promoted pick market)"]["money"] == "real"

    # a line the record keeps on paper says the record's reason, whatever the risk gates add
    state = json.loads(market_promotion.STATE_PATH.read_text())
    state["incumbents"]["ou_over_1_5"].update(real_stakes=False, real_stakes_reason="paper: no price evidence")
    market_promotion.STATE_PATH.write_text(json.dumps(state))
    held = markets({**open_gates, "allow_betting": False, "reason": "drawdown 31% from the peak"})["O/U 1.5 Over"]
    assert (held["money"], held["why"]) == ("paper", "paper: no price evidence")
    assert held["risk_gates"] == "risk pause: drawdown 31% from the peak"


def test_a_result_carries_the_bets_of_its_own_match_not_of_last_seasons(money):
    """`get_results` attached every settled bet whose two clubs were those of a
    listed result. A fixture comes round every season: this week's Milan v
    Parma carried February's bet on the same pair, and the chat could say
    "you bet on that match and won" about a match of last season. The sixth
    lookup by the clubs alone; the day must agree, by the settlement's rule."""
    money([
        _bet("last", "2026-02-22", "won"),
        _bet("mine", "2026-12-06", "lost", market="O/U 1.5", selection="Over 1.5"),
        _bet("other", "2026-12-06", "won", match="Roma vs Lazio"),
    ])
    results = {
        "Milan vs Parma": {"match": "Milan vs Parma", "home_team": "Milan", "away_team": "Parma", "home_score": 1,
                           "away_score": 0, "result": "HOME", "commence_time": "2026-12-06T19:45:00Z",
                           "day": "2026-12-06", "completed": True},
        # a result nobody can date is the result of no bet
        "Genoa vs Torino": {"match": "Genoa vs Torino", "home_team": "Genoa", "away_team": "Torino", "home_score": 2,
                            "away_score": 1, "result": "HOME", "completed": True},
    }
    (advisor.UPCOMING_DIR / "results.json").write_text(json.dumps({"fetched_at": "x", "results": results}))
    money_rows = json.loads(advisor._tool_get_results({}))["settled_bets"]
    assert [(b["match"], b["market"], b["status"]) for b in money_rows] == [("Milan vs Parma", "O/U 1.5", "lost")]

    # a bet dated the evening before in another timezone is still this match's
    money([_bet("eve", "2026-12-05", "won"), _bet("gen", "2026-12-06", "won", match="Genoa vs Torino")])
    assert [b["match"] for b in json.loads(advisor._tool_get_results({}))["settled_bets"]] == ["Milan vs Parma"]

    # a result the record wrote with its day and no kickoff time is dated by the day
    results["Genoa vs Torino"].update(day="2026-12-06", commence_time="")
    (advisor.UPCOMING_DIR / "results.json").write_text(json.dumps({"fetched_at": "x", "results": results}))
    out = json.loads(advisor._tool_get_results({}))
    assert {r["match"]: r["date"] for r in out["results"]}["Genoa vs Torino"] == "2026-12-06"
    assert sorted(b["match"] for b in out["settled_bets"]) == ["Genoa vs Torino", "Milan vs Parma"]
    assert [r["match"] for r in json.loads(advisor._tool_get_results({"date": "2026-12-06"}))["results"]] == [
        "Milan vs Parma", "Genoa vs Torino"]

    # asked for a day: that day's bets, by the MATCH's day
    money([_bet("last", "2026-02-22", "won"), _bet("late", "2026-09-12", "won", settled_at="2026-12-06T03:00:00+00:00")])
    assert json.loads(advisor._tool_get_results({"date": "2026-12-06"}))["settled_bets"] == []
    feb = json.loads(advisor._tool_get_results({"date": "2026-02-22"}))["settled_bets"]
    assert [b["status"] for b in feb] == ["won"]


def test_the_greeting_counts_open_bets_from_the_journal_and_calls_paper_paper(money):
    """It read `pending_bets.json`, a file nothing writes, so the reminder never
    showed; it called every selection of the slip a "value play" and wrote a
    euro balance beside a dollar profit."""
    money([_bet("d", "2026-12-13", "pending", match="Inter vs Torino"), _bet("e", "2026-03-01", "superseded")])
    (advisor.UPCOMING_DIR / "results.json").write_text(json.dumps({"results": {}}))
    (advisor.UPCOMING_DIR / "unified_bet_slip.json").write_text(json.dumps({
        "selected_bets": [],
        "paper_bets": [{"match": "Inter vs Torino", "selection": "Over 2.5", "edge_pct": 7.5,
                        "paper_reason": "paper: no edge over the price"}]}))
    said = advisor._build_greeting()["content"]
    assert "**1 pending bet**" in said, "the withdrawn row is not an open bet"
    assert "Nothing stakes real money right now. 1 selection is on paper (paper: no edge over the price)." in said
    assert "value play" not in said and "$" not in said

    (advisor.UPCOMING_DIR / "unified_bet_slip.json").write_text(json.dumps({
        "selected_bets": [{"match": "Inter vs Torino", "selection": "Over 2.5", "edge_pct": 7.5, "best_odds": 1.9}]}))
    assert "The engine's slip has **Inter vs Torino** — Over 2.5 at 1.9, edge **7.5%**" in advisor._build_greeting()["content"]


def test_no_second_count_of_the_journal_is_a_page_a_card_or_a_prompt():
    import importlib.util

    from web.app import app

    assert importlib.util.find_spec("scripts.betting.benchmark_tracker") is None
    assert not (ROOT / "web" / "templates" / "performance.html").exists()
    client = app.test_client()
    assert client.get("/performance").status_code == 404 and client.get("/api/performance").status_code == 404
    assert "/performance" not in (ROOT / "web" / "templates" / "base.html").read_text()
    bot = (ROOT / "scripts" / "pipeline" / "telegram_bot.py").read_text()
    assert "benchmark" not in bot and "Since Improvements" not in bot

    source = (ROOT / "web" / "advisor.py").read_text()
    for typed in ("PROACTIVE COACHING", "sweet spot", "68%", "72%", "65% accurate", "7889", '"pending_bets.json"',
                  "journal_lookup", "Positive CLV = sustainable edge"):
        assert typed not in source, typed
    schema = next(tool for tool in advisor.TOOL_DEFINITIONS if tool["name"] == "get_betting_performance")
    assert schema["input_schema"]["properties"] == {} and "ledger" in schema["description"]


# ---------------------------------------------------------------------------
# The match-context tool: the files' own match lists, and no typed signal
# ---------------------------------------------------------------------------
#
# Until 2026-12-07 get_match_context looked for the fixture among the TOP-LEVEL
# keys of weather.json and odds_movement.json ("fetched_at", "matches"), and for
# the books under a key the odds file does not have: it never returned weather,
# movement or a price. What it did return was `cross_market_signals`, typed
# thresholds over the day's raw prices ("offensive dominance", strength 1.0),
# which fired on half of all priced matches and said what the price says.


@pytest.fixture
def context_files(tmp_path, monkeypatch):
    monkeypatch.setattr(advisor, "UPCOMING_DIR", tmp_path)
    monkeypatch.setattr(advisor, "_season_clubs", lambda: ["Inter", "Milan", "Torino", "Genoa"])
    key = "Inter vs Milan"
    files = {
        "weather.json": {"fetched_at": "2026-12-07T08:00:00+00:00", "matches": {key: {
            "city": "Milan", "temperature": 4.1, "precipitation": 0.0, "wind_speed": 6.0,
            "conditions": {"is_cold": True}, "labels": ["cold"]}}},
        "odds_movement.json": {"analyzed_at": "2026-12-07T08:00:00+00:00", "summary": {}, "matches": {key: {
            "match": key, "opening_home": 1.80, "current_home": 1.72, "opening_draw": 3.60, "current_draw": 3.70,
            "opening_away": 4.60, "current_away": 5.00, "direction": "home_strengthening",
            "is_line_move": True, "is_steam_move": False, "snapshots_count": 9, "hours_tracked": 40.0}}},
        "bookmaker_analysis.json": {"analyzed_at": "2026-12-07T08:00:00+00:00", "matches": {key: {
            "match": key, "bookmakers_total": 8, "sharp_direction": "home", "divergence": 0.012,
            "sharp_consensus": {"prob_H": 0.56, "prob_D": 0.26, "prob_A": 0.18, "source_count": 1},
            "soft_consensus": {"prob_H": 0.55, "prob_D": 0.26, "prob_A": 0.19, "source_count": 4},
            "market_consensus": {"prob_H": 0.55, "prob_D": 0.26, "prob_A": 0.19}}}},
        "odds_full.json": {"source": "football-data.co.uk", "priced_at": "2026-12-04T14:39:27+00:00", "matches": {key: {
            "home_team": "Inter", "away_team": "Milan", "commence_time": "2026-12-13T19:45:00Z",
            "source": "football-data.co.uk", "priced_at": "2026-12-04T14:39:27+00:00",
            "h2h": {"home": 1.72, "draw": 3.70, "away": 5.00, "best_home": 1.76, "best_draw": 3.80, "best_away": 5.20,
                    "bookmakers_count": 8, "all_bookmakers": [{"bookmaker": "Bet365", "home": 1.70, "draw": 3.75, "away": 5.0}]},
            "totals": [{"line": 2.5, "over": 1.80, "under": 2.05, "best_over": 1.84, "best_under": 2.10,
                        "bookmakers_count": 3, "all_bookmakers": [{"bookmaker": "Bet365", "over": 1.8, "under": 2.05}]}]}}},
        # the reverse fixture is a different match: it must never answer for this one
        "cross_market_signals.json": {"matches": {key: {"offensive_dominance": {"detected": True, "strength": 1.0}}}},
    }
    for name, body in files.items():
        (tmp_path / name).write_text(json.dumps(body))
    return tmp_path


def _context(home: str, away: str) -> dict:
    return json.loads(advisor._tool_get_match_context({"home_team": home, "away_team": away}))


def test_the_match_context_is_the_fixtures_own_entry_of_each_file(context_files):
    out = _context("Inter", "Milan")
    assert out["weather"] == {"city": "Milan", "temperature": 4.1, "precipitation": 0.0, "wind_speed": 6.0,
                              "labels": ["cold"]}
    move = out["price_movement"]
    assert (move["opening_home"], move["current_home"], move["hours_tracked"]) == (1.80, 1.72, 40.0)
    assert out["books"]["sharp_consensus"]["prob_H"] == 0.56 and out["books"]["gap"] == 0.012
    prices = out["prices"]
    assert prices["source"] == "football-data.co.uk" and prices["priced_at"] == "2026-12-04T14:39:27+00:00"
    assert prices["takeable"] is False, "a free file's price of three days ago is nobody's to take"
    assert prices["h2h"]["best_home"] == 1.76 and prices["totals"][0]["line"] == 2.5
    assert out["missing"] == []


def test_the_match_context_carries_no_typed_signal(context_files):
    said = json.dumps(_context("Inter", "Milan"))
    for typed in ("cross_market", "offensive_dominance", "composite_score", "market_confidence", "sharp_direction",
                  "is_steam_move", "is_line_move", "goals_adj", "impact"):
        assert typed not in said, typed
    source = Path(advisor.__file__).read_text()
    assert "cross_market_signals" not in source and "market_intelligence" not in source


def test_a_fixture_is_not_answered_with_its_return_match(context_files):
    out = _context("Milan", "Inter")
    assert sorted(out["missing"]) == ["books", "price_movement", "prices", "weather"]
    assert not {"weather", "price_movement", "books", "prices"} & set(out)


def test_a_fixture_with_nothing_on_file_says_what_is_missing(context_files):
    out = _context("Torino", "Genoa")
    assert out["home_team"] == "Torino" and sorted(out["missing"]) == ["books", "price_movement", "prices", "weather"]


def test_the_prediction_tool_reads_no_books_block_of_its_own():
    """get_match_prediction looked for the fixture in a LIST of matches; the
    file holds a dict, so the block never appeared. The books are the context
    tool's."""
    import inspect

    assert "bookmaker_analysis" not in inspect.getsource(advisor._tool_get_match_prediction)


# ---------------------------------------------------------------------------
# A bet in an answer is the engine's (2026-12-07)
# ---------------------------------------------------------------------------
# Asked "How is inter doing ?" the Telegram chat closed on "take Under on
# totals" for a club whose away matches averaged 4.4 goals. The prompt asked
# for it: a verdict on every question, a "hidden insights mandate" ("the model
# gives 60%, I'd price it closer to 50%"), edge thresholds of its own ("under
# 3% skip, above 6% clear value"), "Under is more likely. Check Under line for
# value", "BTTS No is the play". And the tools handed over the slip's real
# selections alone: on a day with none, which is most days, the model held no
# verdict of the engine's and wrote its own.

from datetime import datetime, timezone  # noqa: E402

VERDICTS_NOW = datetime(2026, 12, 7, 16, 0, tzinfo=timezone.utc)


def _slip_row(match: str, day: str, **over) -> dict:
    row = {"match": match, "date": day, "market": "O/U 2.5", "selection": "Over 2.5", "model_prob": 0.61,
           "edge_pct": 8.2, "best_odds": 1.95, "best_bookmaker": "Pinnacle", "stake_pct": 0.47, "stake_amount": 4.8,
           "stake_note": "ladder x0.5 · drawdown x0.5", "paper_reason": "", "kickoff": f"{day}T19:45:00+00:00"}
    return {**row, **over}


def _refused(match: str, day: str, edge: float) -> dict:
    return {"match": match, "date": day, "market": "O/U 2.5", "selection": "Over 2.5", "model_prob": 0.517,
            "edge_pct": edge, "min_edge": 7.0, "max_edge": 10.0, "gap_pp": max(0.0, 7.0 - edge), "reason": "below_min_edge"}


def _pick_row(match: str, day: str, label: str, *, source: str = "the-odds-api.com",
              priced_at: str = "2026-12-07T15:30:00+00:00", slip: dict | None = None,
              candidates: dict | None = None) -> dict:
    """A line of picks.json as the pick engine writes it: `build_match_pick` on
    one priced row, then the day and kickoff `build_picks` stamps on the line.
    (Typed by hand, the row had a price stamp on a VALUE pick, which the writer
    never puts there: the reader called the engine's own bet a price nobody can take.)"""
    from scripts.betting import picks as pick_engine

    home, away = match.split(" vs ")
    model_pct = 40.0 if label == "NO_EDGE" else 51.3  # against 2.14: under the price, or 9.8% over it
    rows = [{"group": "g", "bet_type": "Under/over", "selection": "Under 2.5", "probability_pct": model_pct,
             "tier": "B", "source": "s"}]
    book = {("totals", "under", 2.5, None): {"odds": 2.14, "book": "Pinnacle", "avg": 2.1, "n_books": 9,
                                             "source": source, "priced_at": priced_at}}
    line = pick_engine.build_match_pick(match, rows, book, slip=slip or {}, candidates=candidates or {}, band=(4.5, 10.0))
    assert line["label"] == label, line
    line.update({"date": day, "kickoff_utc": f"{day}T19:45:00+00:00", "league": "serie_a",
                 "home_team": home, "away_team": away})
    return line


@pytest.fixture
def engine_files(tmp_path, monkeypatch):
    """A slip and a picks file as the engines write them, at a fixed hour."""
    monkeypatch.setattr(advisor, "UPCOMING_DIR", tmp_path)
    monkeypatch.setattr(advisor, "_season_clubs", lambda: ["Inter", "Torino", "Fiorentina", "Cagliari", "Milan", "Parma"])
    monkeypatch.setattr(advisor, "now_utc", lambda: VERDICTS_NOW)
    monkeypatch.setattr(advisor, "now_local", lambda: VERDICTS_NOW)

    def write(slip: dict | None = None, picks: list[dict] | None = None, picks_at: str = "2026-12-07T15:40:00+00:00"):
        if slip is not None:
            (tmp_path / "unified_bet_slip.json").write_text(json.dumps({"generated_at": "2026-12-07T15:45:00+00:00", **slip}))
        if picks is not None:
            (tmp_path / "picks.json").write_text(json.dumps({"generated_at": picks_at, "picks": picks}))

    return write


def _bets() -> dict:
    return json.loads(advisor._tool_get_value_bets({}))


def test_the_chat_is_handed_what_the_engine_decided_whatever_it_was(engine_files):
    engine_files(
        slip={
            "selected_bets": [_slip_row("Inter vs Torino", "2026-12-07")],
            "paper_bets": [_slip_row("Fiorentina vs Cagliari", "2026-12-08", market="O/U 1.5", selection="Over 1.5",
                                     paper_reason="no price evidence yet for O/U 1.5")],
            "near_misses": [_refused("Milan vs Parma", "2026-12-08", 3.1), _refused("Cagliari vs Milan", "2026-12-08", -3.25),
                            _refused("Parma vs Inter", "2026-12-06", 5.0)],
        },
        picks=[_pick_row("Fiorentina vs Cagliari", "2026-12-08", "LEAN")],
    )
    out = _bets()
    assert [(b["match"], b["odds"], b["bookmaker"], b["stake_note"]) for b in out["today_bets"]] == [
        ("Inter vs Torino", 1.95, "Pinnacle", "ladder x0.5 · drawdown x0.5")]
    assert out["future_bets"] == [] and out["total_bets"] == 1
    assert [(b["match"], b["selection"], b["paper_reason"]) for b in out["paper_bets"]] == [
        ("Fiorentina vs Cagliari", "Over 1.5", "no price evidence yet for O/U 1.5")]
    # a rejection is a near miss only at a positive edge: the gate's own number, as on the dashboard's pill
    assert [(r["match"], r["edge_pct"], r["min_edge"], r["verdict"]) for r in out["rejected"]] == [
        ("Milan vs Parma", 3.1, 7.0, "near_miss"), ("Cagliari vs Milan", -3.25, 7.0, "no_edge")]
    assert out["rejected_count"] == 2, "yesterday's match is not on the slate"
    assert out["near_miss_count"] == 1
    assert [(a["match"], a["label"], a["selection"], a["money"], a["takeable_price"]) for a in out["paper_angles"]] == [
        ("Fiorentina vs Cagliari", "LEAN", "Under 2.5", "paper", True)]
    assert "not a bet" in out["_note"]


def test_a_day_with_nothing_selected_still_has_the_engines_answer(engine_files):
    """The slip of 2026-12-07: no bet, two lines priced and refused under the price."""
    engine_files(slip={"selected_bets": [], "paper_bets": [], "near_misses": [
        _refused("Fiorentina vs Cagliari", "2026-12-07", -3.25), _refused("Milan vs Parma", "2026-12-07", -5.45)]})
    out = _bets()
    assert out["today_bets"] == [] and out["paper_bets"] == []
    assert {r["verdict"] for r in out["rejected"]} == {"no_edge"} and out["rejected_count"] == 2
    assert out["paper_angles"] == [] and out["paper_angles_file"] == "no_file"


def test_the_dashboard_and_the_chat_call_a_rejection_the_same_thing():
    from scripts.betting.betting_unified import rejection_kind
    from web import app as dashboard

    for edge, kind in ((3.1, "near_miss"), (0.0, "no_edge"), (-20.9, "no_edge"), (None, "near_miss")):
        entry = {"market": "O/U 2.5", "selection": "Over 2.5", "edge_pct": edge}
        assert rejection_kind(entry) == kind
        pill = dashboard._ou_signal("A vs B", "serie_a", {"over_2_5": 0.5}, [], None, entry, True)
        assert pill["bet"]["status"] == kind


def test_a_paper_angle_says_when_its_price_is_nobodys_to_take(engine_files):
    engine_files(slip={}, picks=[
        _pick_row("Inter vs Torino", "2026-12-08", "LEAN"),
        _pick_row("Fiorentina vs Cagliari", "2026-12-08", "LEAN", source="football-data.co.uk",
                  priced_at="2026-12-04T14:39:27+00:00"),
        _pick_row("Milan vs Parma", "2026-12-08", "NO_EDGE"),
        _pick_row("Parma vs Inter", "2026-12-06", "LEAN"),
    ])
    angles = {a["match"]: a for a in _bets()["paper_angles"]}
    assert sorted(angles) == ["Fiorentina vs Cagliari", "Inter vs Torino"], "no NO_EDGE line and no played match on the slate"
    assert angles["Inter vs Torino"]["takeable_price"] is True
    assert angles["Fiorentina vs Cagliari"]["takeable_price"] is False


def test_the_engines_own_bet_is_never_called_a_price_nobody_can_take(engine_files):
    """A VALUE line is the betting engine's verdict copied into the pick file,
    with no price stamp of its own. Read like a LEAN it came out as
    `takeable_price: false` beside the real bet, and the prompt says of that
    "the price is indicative: nobody can take it now"."""
    selected = _slip_row("Inter vs Torino", "2026-12-08")
    morning = {"candidates": [_slip_row("Milan vs Parma", "2026-12-08", market="O/U 1.5", selection="Over 1.5")]}
    engine_files(slip={"selected_bets": [selected], "paper_bets": [], "near_misses": []}, picks=[
        _pick_row("Inter vs Torino", "2026-12-08", "VALUE", slip={"selected_bets": [selected]}),
        _pick_row("Milan vs Parma", "2026-12-08", "VALUE", candidates=morning),
    ])
    out = _bets()
    on_slip, candidate = out["paper_angles"]
    assert (on_slip["label"], on_slip["stage"], on_slip["selection"], on_slip["odds"]) == ("VALUE", "selected", "Over 2.5", 1.95)
    assert on_slip["money"].startswith("real") and "takeable_price" not in on_slip
    # the pick engine's own angle rides beside it, on paper, with its own price stamp
    beside = on_slip["paper_angle_beside_it"]
    assert (beside["selection"], beside["money"], beside["takeable_price"]) == ("Under 2.5", "paper", True)
    # a morning candidate is not on the slip and stakes nothing yet
    assert (candidate["stage"], candidate["selection"]) == ("candidate", "Over 1.5")
    assert candidate["money"].startswith("none yet") and "takeable_price" not in candidate
    assert [bet["match"] for bet in out["today_bets"] + out["future_bets"]] == ["Inter vs Torino"]


def test_a_row_nobody_can_date_is_no_fixtures(engine_files, tmp_path):
    engine_files(slip={"selected_bets": [_slip_row("Inter vs Torino", "")], "paper_bets": [], "near_misses": []}, picks=[])
    (tmp_path / "predictions.json").write_text(json.dumps({"predictions": [{
        "match": "Inter vs Torino", "home_team": "Inter", "away_team": "Torino", "date": "2026-12-13",
        "probabilities": {"home": 0.62, "draw": 0.22, "away": 0.16}}]}))
    engine = json.loads(advisor._tool_get_match_prediction({"home_team": "Inter", "away_team": "Torino"}))["engine"]
    assert engine["real"] == [], "the same two clubs meet every season: a bet with no day is not this match's"


@pytest.mark.parametrize(("picks_at", "state"), [("2026-12-04T10:00:00+00:00", "stale"), ("", "stale")])
def test_an_old_picks_file_is_no_angle(engine_files, picks_at, state):
    engine_files(slip={}, picks=[_pick_row("Inter vs Torino", "2026-12-08", "LEAN")], picks_at=picks_at)
    out = _bets()
    assert out["paper_angles"] == [] and out["paper_angles_file"] == state


def test_with_no_slip_on_file_the_answer_says_so(engine_files):
    out = _bets()
    assert out["today_bets"] == [] and "no slip on file" in out["slip"]


def test_a_matchs_verdict_is_the_fixtures_own_and_reaches_the_prediction_tool(engine_files, tmp_path):
    engine_files(
        slip={
            "selected_bets": [_slip_row("Inter vs Torino", "2026-12-13"), _slip_row("Torino vs Inter", "2026-12-13"),
                              _slip_row("Inter vs Torino", "2027-12-12")],
            "paper_bets": [],
            "near_misses": [_refused("Inter vs Torino", "2026-12-13", -2.0), _refused("Milan vs Parma", "2026-12-13", 3.0)],
        },
        picks=[_pick_row("Inter vs Torino", "2026-12-13", "NO_EDGE"), _pick_row("Milan vs Parma", "2026-12-13", "LEAN")],
    )
    (tmp_path / "predictions.json").write_text(json.dumps({"predictions": [{
        "match": "Inter vs Torino", "home_team": "Inter", "away_team": "Torino", "date": "2026-12-13",
        "probabilities": {"home": 0.62, "draw": 0.22, "away": 0.16}, "one_x_two_source": "model"}]}))
    out = json.loads(advisor._tool_get_match_prediction({"home_team": "Inter", "away_team": "Torino"}))
    engine = out["engine"]
    assert [(b["match"], b["date"]) for b in engine["real"]] == [("Inter vs Torino", "2026-12-13")], (
        "not the return match, and not the same two clubs a season on"
    )
    assert [(r["match"], r["verdict"]) for r in engine["rejected"]] == [("Inter vs Torino", "no_edge")]
    assert [(a["match"], a["label"]) for a in engine["paper_angles"]] == [("Inter vs Torino", "NO_EDGE")]
    assert "value_bets" not in out
    assert "slip" not in engine

    # a match the slip holds nothing on says so, in words
    (tmp_path / "unified_bet_slip.json").write_text(json.dumps({"generated_at": "x", "selected_bets": [], "near_misses": []}))
    engine = json.loads(advisor._tool_get_match_prediction({"home_team": "Inter", "away_team": "Torino"}))["engine"]
    assert engine["real"] == [] and "holds nothing on this match" in engine["slip"]


def test_the_prompt_names_only_the_engines_fields_as_bets(engine_files, tmp_path):
    """Every field Rule 7 points at is one the tools return, and nothing the
    prompt says invites a bet of the model's own."""
    engine_files(slip={"selected_bets": [], "paper_bets": [], "near_misses": []}, picks=[])
    prompt = advisor._build_system_prompt()
    rule = prompt[prompt.index("### Rule 7"):prompt.index("## PERSONALITY")]
    slate = _bets()
    (tmp_path / "predictions.json").write_text(json.dumps({"predictions": [{
        "match": "Inter vs Torino", "home_team": "Inter", "away_team": "Torino", "date": "2026-12-13",
        "probabilities": {"home": 0.62, "draw": 0.22, "away": 0.16}}]}))
    match = json.loads(advisor._tool_get_match_prediction({"home_team": "Inter", "away_team": "Torino"}))
    for name in re.findall(r"`([a-z_.]+)`", rule):
        if name.startswith("engine."):
            assert name.split(".", 1)[1] in match["engine"], name
        elif name in ("verdict", "min_edge", "paper_reason", "takeable_price", "label", "stage", "money"):
            continue  # a field of a row: asserted on real rows by the tests above
        else:
            assert name in slate, name

    for stale in (
        "Hidden Insights", "hidden insight", "What Most People Miss", "Challenge the model", "I'd price it",
        "Under is more likely", "Check Under line", "If you can find odds above", "Clear value. Kelly",
        "Marginal value, small stake", "Give a clear VERDICT on every", "Say \"I'd back this\"",
        "Best anytime goalscorer bet", "Hot teams", "Cold teams", "the model doesn't weight these enough",
    ):
        assert stale not in prompt, stale
    # what replaced them: the direction of a comparison is checked, and a football question gets no tip
    assert "xg_for above xg_against" in prompt and "A question about a team or a player" in prompt
    tools = {tool["name"]: tool["description"] for tool in advisor.TOOL_DEFINITIONS}
    assert "paper_angles" in tools["get_value_bets"] and "`engine`" in tools["get_match_prediction"]


def test_the_team_tool_hands_over_the_form_counts_without_the_files_labels(record, tmp_path):
    """Handed `home_form_status: "hot"`, the chat wrote "home form is tagged hot"."""
    (advisor.UPCOMING_DIR / "current_form.json").write_text(json.dumps({"teams": {"Inter": {
        "team": "Inter", "last_n": 5, "total_points": 8, "total_matches": 5, "home_points": 12, "home_matches": 4,
        "form_status": "normal", "home_form_status": "hot", "away_form_status": "normal"}}}))
    form = json.loads(advisor._tool_get_team_detail({"team": "Inter"}))["form"]
    assert (form["total_points"], form["home_points"], form["home_matches"]) == (8, 12, 4)
    assert not [key for key in form if key.endswith("form_status")] and "hot" not in json.dumps(form)
    assert "different set" in form["_note"]


# ---- the /bets card reads the same verdicts ---------------------------------
# For one afternoon the card read a key the tool no longer returned and said "No
# value bets right now. Market is efficient today." over a slip with a real bet
# on it: the command the keyboard's Bets button sends, and the one the note
# under a made-up tip points at. No test had ever called it.


@pytest.fixture
def bets_card(engine_files, tmp_path, monkeypatch):
    from scripts.betting import bet_journal
    from scripts.pipeline import telegram_bot

    monkeypatch.setattr(bet_journal, "JOURNAL_PATH", tmp_path / "bet_journal.json")
    monkeypatch.setattr(telegram_bot, "now_local", lambda: VERDICTS_NOW)

    def card(slip: dict | None = None, journal: dict | None = None) -> str:
        engine_files(slip=slip)
        if journal is not None:
            (tmp_path / "bet_journal.json").write_text(json.dumps({"bets": journal, "metadata": {}}))
        return telegram_bot._handle_bets()

    return card


def test_the_bets_card_lists_the_slips_real_bet(bets_card):
    card = bets_card(slip={"selected_bets": [_slip_row("Inter vs Torino", "2026-12-07"),
                                             _slip_row("Milan vs Parma", "2026-12-08", edge_pct=None, stake_amount=None)],
                           "paper_bets": [], "near_misses": [_refused("Fiorentina vs Cagliari", "2026-12-08", -3.0)]})
    assert "<b>Slip</b> (2 bets)" in card and "No bet to take" not in card
    first, second = card.index("Inter vs Torino"), card.index("Milan vs Parma")
    assert first < second, "today's bet first"
    today_block = card[first:second]
    for shown in ("today", "Over 2.5", "Odds: <b>1.95</b> (Pinnacle)", "Edge: <b>+8.2%</b>", "Stake: \u20ac4.80", "ladder x0.5"):
        assert shown in today_block, shown
    # a number the row does not hold is left out, never a 0
    later = card[second:]
    assert "2026-12-08" in later and "Edge" not in later and "Stake" not in later and "0.0" not in later
    assert "Slip written 15 min ago" in card


def test_the_bets_card_says_what_the_engine_did_on_a_day_with_no_bet(bets_card):
    card = bets_card(slip={"selected_bets": [], "near_misses": [
        _refused("Fiorentina vs Cagliari", "2026-12-07", 3.1), _refused("Milan vs Parma", "2026-12-07", -5.45)],
        "paper_bets": [_slip_row("Inter vs Torino", "2026-12-08", paper_reason="no price evidence yet for O/U 2.5")]})
    assert "No bet to take right now." in card
    assert "priced 2 lines and took none: 1 close to its bar, 1 with no edge" in card
    assert "<b>On paper</b> (1)" in card and "no price evidence yet for O/U 2.5" in card
    assert "Market is efficient" not in card


def test_the_bets_card_tells_no_slip_from_an_empty_one_and_counts_the_journals_open_bets(bets_card):
    assert "No slip on file" in bets_card()
    open_bet = {"bet_id": "b1", "status": "pending", "match": "Inter vs Torino", "date": "2026-12-07", "stake": 10.0}
    settled = {"bet_id": "b0", "status": "won", "match": "Genoa vs Torino", "date": "2026-12-06", "stake": 12.0}
    card = bets_card(slip={"selected_bets": [], "paper_bets": [], "near_misses": []}, journal={"b1": open_bet, "b0": settled})
    assert "No bet to take right now." in card and "priced" not in card
    assert "Open on the journal: <b>1</b> (\u20ac10.00 staked)" in card


def test_the_bets_card_says_when_the_journal_cannot_be_read(bets_card, tmp_path):
    (tmp_path / "bet_journal.json").write_text('{"bets": {"b1": {"status": "pend')
    card = bets_card(slip={"selected_bets": [], "paper_bets": [], "near_misses": []})
    assert "the journal cannot be read" in card

