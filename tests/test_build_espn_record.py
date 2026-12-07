"""Building the pipeline's match tables from a small ESPN archive.

The archive is built under ``tmp_path`` from the two real specimens in
``tests/fixtures/espn/`` (README there) plus a copy of the first one filed as a
2024-25 match, so three finished matches in three seasons, and one fixture
still to be played. Every path the builder writes is redirected into
``tmp_path`` and every write is trip-wired: a path outside it fails the test.

The xG model is a hand-written ``model.json`` (a fit needs 20,000 shots), so
the shots are priced without a fit and the numbers can be recomputed here.
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from scraper import espn_archive as ea
from scripts.data import build_espn_record as br
from scripts.data import espn_record as er
from scripts.models import shot_xg as sx

FIXTURES = Path(__file__).parent / "fixtures" / "espn"

OLD: dict[str, Any] = {"season": "2025-2026", "event_id": 736891, "day": "20251109", "date": "2025-11-09"}
NEW: dict[str, Any] = {"season": "2026-2027", "event_id": 401874980, "day": "20261027", "date": "2026-10-27"}
# The 2025-26 specimen filed again as a match played a year earlier.
CLONE: dict[str, Any] = {"season": "2024-2025", "event_id": 700001, "day": "20241110", "date": "2024-11-10"}
UNPLAYED_ID = 401879999

PENALTY_XG = 0.77
MODEL_INTERCEPT, MODEL_DIST, MODEL_HEADER = 0.2, -0.11, -0.5

# data/parsed/matches.parquet as it is on disk (75 columns, 2026-12-04).
_TEXT = ["match_id", "season", "league", "league_name", "kickoff_time", "home_team", "away_team", "venue", "referee"]
_TEXT += ["home_formation", "away_formation", "data_source"]
_NEVER_FILLED = ["home_manager", "away_manager", "home_captain", "away_captain", "home_cards", "away_cards"]
_NEVER_FILLED += ["home_touches", "away_touches", "home_aerials_won", "away_aerials_won", "home_goal_kicks"]
_NEVER_FILLED += ["away_goal_kicks", "home_throw_ins", "away_throw_ins", "home_saves_count", "home_saves_total"]
_NEVER_FILLED += ["away_saves_count", "away_saves_total"]
_NUMBERS = ["home_score", "away_score", "attendance"]
for _stem in ("fouls", "corners", "yellow_cards", "red_cards"):
    _NUMBERS += [f"home_{_stem}", f"away_{_stem}"]
_NUMBERS += ["home_shots_on_target_total", "home_shots_on_target_count", "away_shots_on_target_total"]
_NUMBERS += ["away_shots_on_target_count", "home_shots_on_target", "away_shots_on_target"]
for _stem in ("ht_score", "xg", "possession", "passing_accuracy", "saves", "crosses", "tackles", "interceptions"):
    _NUMBERS += [f"home_{_stem}", f"away_{_stem}"]
for _stem in ("clearances", "offsides", "long_balls"):
    _NUMBERS += [f"home_{_stem}", f"away_{_stem}"]
_NUMBERS += ["home_passing_accuracy_count", "home_passing_accuracy_total"]
_NUMBERS += ["away_passing_accuracy_count", "away_passing_accuracy_total"]
GROUND_TRUTH_COLUMNS = [*_TEXT, "match_date", "matchweek", *_NEVER_FILLED, *_NUMBERS]


def _ground_truth(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame([{**dict.fromkeys(GROUND_TRUTH_COLUMNS), **row} for row in rows], columns=GROUND_TRUTH_COLUMNS)
    for col in _NUMBERS:
        frame[col] = frame[col].astype("float64")
    for col in [*_TEXT, *_NEVER_FILLED]:
        frame[col] = frame[col].astype(object)
    frame["matchweek"] = frame["matchweek"].astype("int64")
    frame["match_date"] = pd.to_datetime(frame["match_date"])
    return frame


def _imported_row(match_id: str, season: str, home: str, away: str, **cells) -> dict:
    """A row as football-data.co.uk leaves it: the result and the counts, nothing ESPN adds."""
    row = {
        "match_id": match_id,
        "season": season,
        "league": "serie_a",
        "league_name": "Serie A",
        "match_date": match_id[:10],
        "kickoff_time": "14:00",
        "matchweek": 11,
        "home_team": home,
        "away_team": away,
        "home_score": 2.0,
        "away_score": 2.0,
        "home_ht_score": 1.0,
        "away_ht_score": 1.0,
        "home_fouls": 21.0,
        "away_fouls": 14.0,
        "home_corners": 4.0,
        "away_corners": 6.0,
        "home_yellow_cards": 2.0,
        "away_yellow_cards": 3.0,
        "home_red_cards": 0.0,
        "away_red_cards": 0.0,
        "home_shots_on_target_total": 12.0,
        "home_shots_on_target_count": 5.0,
        "away_shots_on_target_total": 8.0,
        "away_shots_on_target_count": 3.0,
        "home_shots_on_target": 41.7,
        "away_shots_on_target": 37.5,
        "data_source": "football-data.co.uk",
    }
    row.update(cells)
    return row


def _box(summary: dict, side: str) -> dict[str, float]:
    """The boxscore as ESPN wrote it, read here without the parser."""
    team = next(t for t in summary["boxscore"]["teams"] if t["homeAway"] == side)
    return {s["name"]: float(s["displayValue"]) for s in team["statistics"]}


def _fixture_summary(spec: dict) -> dict:
    source = OLD if spec is CLONE else spec
    return ea.read_gz(FIXTURES / f"archive_summary_{source['season']}_{source['event_id']}.json.gz")


def _fixture_board(spec: dict) -> dict:
    return ea.read_gz(FIXTURES / f"archive_scoreboard_{spec['season']}_{spec['day']}.json.gz")


def _event(event_id: int, when: str, home: str, away: str, status: str = "STATUS_FULL_TIME", score=(1, 0)) -> dict:
    return {
        "id": str(event_id),
        "date": when,
        "status": {"type": {"name": status, "completed": status == "STATUS_FULL_TIME"}},
        "competitions": [
            {
                "venue": {"fullName": f"{home} ground"},
                "competitors": [
                    {"homeAway": "home", "score": str(score[0]), "team": {"id": "1", "displayName": home}},
                    {"homeAway": "away", "score": str(score[1]), "team": {"id": "2", "displayName": away}},
                ],
            }
        ],
    }


@dataclass
class World:
    root: Path
    sofa: Path
    tables: dict[str, Path]  # the five merged tables, the index and the shot aggregate
    matches: Path
    model: Path
    unused_default: Path

    def frames(self) -> dict[str, pd.DataFrame]:
        return {name: pd.read_parquet(path) for name, path in self.tables.items()}

    def summary(self, spec: dict) -> Path:
        return ea.summary_path(spec["season"], str(spec["event_id"]), self.root)

    def build(self, **kwargs) -> dict:
        return br.build(root=self.root, **kwargs)


def _write_model(path: Path) -> None:
    coef = [0.0] * len(sx.FEATURES)
    coef[sx.FEATURES.index("dist_m")] = MODEL_DIST
    coef[sx.FEATURES.index("header")] = MODEL_HEADER
    model = {
        "seasons": [],  # three matches complete no season, so the stored model is current and no fit is tried
        "metrics": {"shots": 0, "goals": 0, "penalties": 0},  # what a model of no season was fitted on
        "features": list(sx.FEATURES),
        "folds": {},
        "all": {"mean": [0.0] * len(coef), "std": [1.0] * len(coef), "coef": coef, "intercept": MODEL_INTERCEPT},
        "penalty_rate": {"all": PENALTY_XG},
        "zones": {"*": [15.0, 50.0]},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model))


def _write_archive(root: Path) -> None:
    for spec in (OLD, NEW):
        ea.write_gz(ea.scoreboard_path(spec["season"], spec["day"], root), _fixture_board(spec))
        ea.write_gz(ea.summary_path(spec["season"], str(spec["event_id"]), root), _fixture_summary(spec))
    board = _fixture_board(OLD)
    board["events"][0]["id"] = str(CLONE["event_id"])
    board["events"][0]["date"] = "2024-11-10T14:00Z"
    ea.write_gz(ea.scoreboard_path(CLONE["season"], CLONE["day"], root), board)
    ea.write_gz(ea.summary_path(CLONE["season"], str(CLONE["event_id"]), root), _fixture_summary(CLONE))
    unplayed = _event(UNPLAYED_ID, "2027-03-07T14:00Z", "Lazio", "Sassuolo", status="STATUS_SCHEDULED")
    ea.write_gz(ea.scoreboard_path(NEW["season"], "20270307", root), {"events": [unplayed]})


def _write_ground_truth(path: Path) -> None:
    rows = [
        _imported_row(
            "2024-11-10_Genoa_Fiorentina",
            CLONE["season"],
            "Genoa",
            "Fiorentina",
            referee="",  # an empty string is a missing referee
        ),
        _imported_row("2025-11-08_Torino_Udinese", OLD["season"], "Torino", "Udinese"),
        _imported_row(
            "2025-11-09_Genoa_Fiorentina",
            OLD["season"],
            "Genoa",
            "Fiorentina",
            # cells somebody already filled, each one a value ESPN also has an opinion on
            home_possession=12.3,
            away_crosses=99.0,
            home_passing_accuracy_total=1.0,
            attendance=1.0,
            referee="Sentinel Referee",
            away_formation="9-9-9",
            away_xg=9.99,
            # cells ESPN knows but does not own in an imported row
            home_fouls=None,
            away_corners=None,
            home_shots_on_target_total=None,
        ),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    _ground_truth(rows).to_parquet(path)


@pytest.fixture
def world(tmp_path, monkeypatch) -> Iterator[World]:
    root, sofa = tmp_path / "archive", tmp_path / "sofascore"
    unused = tmp_path / "default-archive-must-stay-empty"
    tables = {
        "players": sofa / "player_match_stats.parquet",
        "team_stats": sofa / "match_team_stats.parquet",
        "incidents": sofa / "match_incidents.parquet",
        "shots": sofa / "all_shots_with_xg.parquet",
        "lineups": root / "lineups.parquet",
    }
    assert set(tables) == set(br.TABLES)
    monkeypatch.setattr(br, "TABLES", {name: (path, br.TABLES[name][1]) for name, path in tables.items()})
    monkeypatch.setattr(br, "SOFA_DIR", sofa)
    monkeypatch.setattr(br, "MATCHES_PATH", tmp_path / "parsed" / "matches.parquet")
    monkeypatch.setattr(br, "INDEX_PATH", root / "matches.parquet")
    monkeypatch.setattr(br, "LINEUPS_PATH", tables["lineups"])
    monkeypatch.setattr(br, "SHOTMAP_PATH", sofa / "shotmap_stats.parquet")
    monkeypatch.setattr(br, "PLAYER_DIR_PATH", root / "players.parquet")
    monkeypatch.setattr(br, "EUROPEAN_PATH", tmp_path / "parsed" / "european_matches.json")
    monkeypatch.setattr(br, "COPPA_PATH", tmp_path / "parsed" / "coppa_italia_matches.json")
    monkeypatch.setattr(br, "CALENDARS_PATH", tmp_path / "parsed" / "club_calendars.json")
    monkeypatch.setattr(br, "CUP_LINEUPS_PATH", root / "cup_lineups.parquet")
    monkeypatch.setattr(br, "MAPPING_PATH", tmp_path / "parsed" / "match_id_mapping.parquet")
    monkeypatch.setattr(br, "ARCHIVE_DIR", unused)
    monkeypatch.setattr(ea, "ARCHIVE_DIR", unused)
    monkeypatch.setattr(sx, "MODEL_PATH", tmp_path / "models" / "shot_xg" / "model.json")
    monkeypatch.setattr(sx, "SHOTS_PATH", tables["shots"])

    def _guard(module, name: str) -> None:
        real = getattr(module, name)

        def guarded(path, *args, **kwargs):
            assert tmp_path in Path(path).parents, f"write outside tmp_path: {path}"
            return real(path, *args, **kwargs)

        monkeypatch.setattr(module, name, guarded)

    _guard(br, "atomic_write_parquet")
    _guard(br, "atomic_write_json")
    _guard(sx, "atomic_write_json")

    _write_archive(root)
    _write_model(sx.MODEL_PATH)
    _write_ground_truth(br.MATCHES_PATH)
    made = World(
        root=root,
        sofa=sofa,
        tables={**tables, "index": br.INDEX_PATH, "shotmap": br.SHOTMAP_PATH},
        matches=br.MATCHES_PATH,
        model=sx.MODEL_PATH,
        unused_default=unused,
    )
    yield made
    assert not unused.exists()  # `root` was honoured everywhere


def _parsed(spec: dict) -> dict:
    """What the parser makes of one archived match (pinned in test_espn_record.py)."""
    board = _fixture_board(OLD if spec is CLONE else spec)
    if spec is CLONE:
        board["events"][0]["id"] = str(CLONE["event_id"])
        board["events"][0]["date"] = "2024-11-10T14:00Z"
    match = er.match_from_event(board["events"][0], spec["season"])
    assert match is not None
    return er.parse_summary(_fixture_summary(spec), match)


def _rows_of(frame: pd.DataFrame, event_id: int) -> pd.DataFrame:
    key = "event_id" if "event_id" in frame else "match_id"
    return frame[frame[key].astype(int) == event_id]


def _without(frame: pd.DataFrame, event_id: int) -> pd.DataFrame:
    key = "event_id" if "event_id" in frame else "match_id"
    return frame[frame[key].astype(int) != event_id].reset_index(drop=True)


def _counts(frame: pd.DataFrame) -> dict[int, int]:
    key = "event_id" if "event_id" in frame else "match_id"
    return {int(cast(Any, k)): int(v) for k, v in frame.groupby(frame[key].astype(int)).size().items()}


def _rewrite(path: Path, edit) -> None:
    """A re-download: new content, later mtime."""
    summary = ea.read_gz(path)
    edit(summary)
    stamp = path.stat().st_mtime_ns + 60_000_000_000
    ea.write_gz(path, summary)
    os.utime(path, ns=(stamp, stamp))


def _correct_the_home_side(summary: dict) -> None:
    """What ESPN does in the hours after the whistle: a count and a position change."""
    home = next(t for t in summary["boxscore"]["teams"] if t["homeAway"] == "home")
    corners = next(s for s in home["statistics"] if s["name"] == "wonCorners")
    corners["displayValue"] = str(int(corners["displayValue"]) + 3)
    typed = [
        e for e in summary["commentary"] if ((e.get("play") or {}).get("type") or {}).get("text") == "Goal - Header"
    ]
    assert len(typed) == 1
    typed[0]["play"]["fieldPositionX"], typed[0]["play"]["fieldPositionY"] = 0.6, 0.5  # -> (30.0, 50.0)


# ---------------------------------------------------------------------------
# the calendar
# ---------------------------------------------------------------------------


def _matches(events: list[dict], season: str = "2025-2026") -> list[er.EspnMatch]:
    out = [er.match_from_event(e, season) for e in events]
    assert all(m is not None for m in out)
    return out  # type: ignore[return-value]


def test_matchweek_is_the_home_sides_nth_match_of_the_season():
    matches = _matches(
        [
            _event(1, "2025-08-23T16:30Z", "Genoa", "Lazio"),
            _event(2, "2025-08-24T16:30Z", "Torino", "Udinese"),
            _event(3, "2025-08-30T16:30Z", "Lazio", "Torino"),
            _event(4, "2025-09-13T16:30Z", "Udinese", "Genoa", status="STATUS_POSTPONED"),
            _event(5, "2025-09-20T16:30Z", "Genoa", "Torino"),
            _event(6, "2025-09-27T16:30Z", "Torino", "Genoa", status="STATUS_CANCELED"),
            _event(7, "2025-10-04T16:30Z", "Udinese", "Lazio"),
            _event(8, "2025-10-18T16:30Z", "Torino", "Lazio", status="STATUS_SCHEDULED"),
        ]
    )
    weeks = br.matchweeks(matches)
    assert weeks[1] == 1 and weeks[2] == 1 and weeks[3] == 2
    # Genoa's 2nd match, Torino's 3rd: the HOME side's count is the matchweek
    assert weeks[5] == 2
    # the postponed and the cancelled fixture are no matchweek and did not advance anybody
    assert 4 not in weeks and 6 not in weeks
    assert weeks[7] == 2  # Udinese: Torino away, then this one
    # a fixture still to be played has its place in the calendar: Torino's 4th
    assert weeks[8] == 4
    assert set(weeks) == {1, 2, 3, 5, 7, 8}

    # the same calendar with those two fixtures played: everyone after them moves up
    played = _matches(
        [
            _event(1, "2025-08-23T16:30Z", "Genoa", "Lazio"),
            _event(2, "2025-08-24T16:30Z", "Torino", "Udinese"),
            _event(3, "2025-08-30T16:30Z", "Lazio", "Torino"),
            _event(4, "2025-09-13T16:30Z", "Udinese", "Genoa"),
            _event(5, "2025-09-20T16:30Z", "Genoa", "Torino"),
            _event(6, "2025-09-27T16:30Z", "Torino", "Genoa"),
            _event(7, "2025-10-04T16:30Z", "Udinese", "Lazio"),
        ]
    )
    with_them = br.matchweeks(played)
    assert with_them[4] == 2 and with_them[5] == 3 and with_them[6] == 4 and with_them[7] == 3


def test_the_calendar_keeps_one_entry_per_pairing_and_prefers_the_match_that_was_played(tmp_path):
    root = tmp_path / "archive"
    season = "2025-2026"
    ea.write_gz(
        ea.scoreboard_path(season, "20250913", root),
        {
            "events": [
                _event(10, "2025-09-13T16:30Z", "Udinese", "Genoa", status="STATUS_POSTPONED"),
                _event(11, "2025-09-13T18:45Z", "Lazio", "Torino", score=(2, 1)),
                # twice still to be played: the later date is the one that stands
                _event(12, "2025-09-13T13:00Z", "Bologna", "Parma", status="STATUS_SCHEDULED"),
            ]
        },
    )
    ea.write_gz(
        ea.scoreboard_path(season, "20251022", root),
        {
            "events": [
                _event(20, "2025-10-22T16:30Z", "Udinese", "Genoa", score=(0, 3)),
                _event(21, "2025-10-22T18:45Z", "Lazio", "Torino", status="STATUS_POSTPONED"),
                _event(22, "2025-10-22T13:00Z", "Bologna", "Parma", status="STATUS_SCHEDULED"),
                _event(23, "2025-10-22T19:00Z", "Genoa", "Udinese", status="STATUS_SCHEDULED"),  # the return leg
                {"id": "24", "date": "2025-10-22T19:00Z", "competitions": []},  # not a fixture
            ]
        },
    )
    bad = ea.scoreboard_path(season, "20251101", root)
    bad.write_bytes(b"not gzip at all")  # an unreadable day is skipped, the season is not lost
    (root / "scoreboards" / "notes.txt").write_text("not a season directory")

    calendar = br.load_calendar(root)
    assert list(calendar) == [season]
    by_pair = {(m.home_team, m.away_team): m for m in calendar[season]}
    assert len(by_pair) == len(calendar[season]) == 4
    # played beats postponed, whichever file comes first
    assert by_pair[("Udinese", "Genoa")].event_id == 20 and by_pair[("Udinese", "Genoa")].home_score == 0
    assert by_pair[("Lazio", "Torino")].event_id == 11 and by_pair[("Lazio", "Torino")].status == "finished"
    assert by_pair[("Bologna", "Parma")].event_id == 22
    assert by_pair[("Genoa", "Udinese")].event_id == 23  # home and away are two pairings
    assert [m.event_id for m in calendar[season]] == [11, 22, 20, 23]  # by kickoff
    assert br.load_calendar(tmp_path / "nothing-here") == {}


def test_a_play_off_between_the_same_two_clubs_does_not_replace_their_league_match(tmp_path):
    """ESPN files the 2022-23 relegation play-off (670116, Spezia 1-3 Verona on 2023-06-11, neutral ground)
    under the league, with the pairing of the league match of 2023-03-05 (644865, 0-0). The calendar is keyed
    on the pairing and keeps the later finished event: until ``er.is_league_match`` the play-off replaced the
    league match, whose rows never reached the tables, and both clubs' matchweeks after March were one short."""
    root = tmp_path / "archive"
    season = "2022-2023"
    league = _event(644865, "2023-03-05T11:30Z", "Spezia", "Hellas Verona", score=(0, 0))
    league["season"] = {"year": 2022, "type": 11193, "slug": "regular-season"}
    later = _event(650001, "2023-05-13T13:00Z", "Spezia", "AC Milan", score=(2, 0))
    later["season"] = {"year": 2022, "type": 11193, "slug": "regular-season"}
    play_off = _event(670116, "2023-06-11T18:45Z", "Spezia", "Hellas Verona", score=(1, 3))
    play_off["season"] = {"year": 2022, "type": 11813, "slug": "relegation-playoff"}
    ea.write_gz(ea.scoreboard_path(season, "20230305", root), {"events": [league]})
    ea.write_gz(ea.scoreboard_path(season, "20230513", root), {"events": [later]})
    ea.write_gz(ea.scoreboard_path(season, "20230611", root), {"events": [play_off]})

    matches = br.load_calendar(root)[season]
    kept = {m.event_id: m for m in matches}
    assert 650001 in kept and kept[650001].away_team == "Milan"  # the calendar was read
    assert 644865 in kept and (kept[644865].home_score, kept[644865].away_score) == (0, 0)
    assert 670116 not in kept
    assert br.matchweeks(matches)[650001] == 2  # Spezia's second league match, not its first


def test_fixture_files_carry_the_matchweek_and_the_half_time_score(tmp_path):
    calendar = {
        "2025-2026": _matches(
            [
                _event(1, "2025-08-23T16:30Z", "Genoa", "Lazio", score=(2, 1)),
                _event(2, "2025-08-30T16:30Z", "Lazio", "Genoa", status="STATUS_SCHEDULED"),
            ]
        ),
        "2024-2025": _matches([_event(3, "2024-08-24T16:30Z", "Torino", "Udinese")], season="2024-2025"),
    }
    written = br.write_fixtures(calendar, {1: (1, 0)}, tmp_path / "out")
    assert written == 3
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "fixtures_2024_2025.json",
        "fixtures_2025_2026.json",
    ]
    payload = json.loads((tmp_path / "out" / "fixtures_2025_2026.json").read_text())
    assert [p["id"] for p in payload] == [1, 2]
    assert payload[0]["roundInfo"] == {"round": 1} and payload[1]["roundInfo"] == {"round": 2}
    assert payload[0]["homeScore"] == {"current": 2, "period1": 1} and payload[0]["awayScore"]["period1"] == 0
    assert payload[0]["status"] == {"type": "finished"} and payload[1]["status"] == {"type": "notstarted"}
    assert payload[1]["homeScore"] == {} and payload[1]["homeTeam"]["name"] == "Lazio"


# ---------------------------------------------------------------------------
# the first build
# ---------------------------------------------------------------------------


def test_the_first_build_writes_every_table_from_the_archive(world):
    report = world.build()
    expected = {name: sum(len(_parsed(spec)[name]) for spec in (OLD, NEW, CLONE)) for name in br.TABLES}
    assert report["seasons"] == 3 and report["finished"] == 3 and report["parsed_now"] == 3
    assert report["fixtures"] == 4  # the three results and the fixture still to be played
    assert report["rows"] == expected and min(expected.values()) >= 18

    frames = world.frames()
    ids = {OLD["event_id"], NEW["event_id"], CLONE["event_id"]}
    for name in br.TABLES:
        frame = frames[name]
        assert len(frame) == expected[name], name
        assert (frame["source"] == "espn").all(), name
        assert set(frame["match_id"].astype(int)) == ids, name
    assert frames["shots"]["match_id"].map(type).eq(str).all()  # the shot table types it as text
    for name in ("players", "team_stats", "incidents", "lineups"):
        assert pd.api.types.is_integer_dtype(frames[name]["match_id"]), name
    # each table holds the parser's rows for each match, not somebody else's
    for spec in (OLD, NEW, CLONE):
        parsed = _parsed(spec)
        for name in br.TABLES:
            assert len(_rows_of(frames[name], spec["event_id"])) == len(parsed[name]), (name, spec["event_id"])
            if name != "incidents":  # the incident table has no season: its readers join it in from the mapping
                assert set(_rows_of(frames[name], spec["event_id"])["season"]) == {spec["season"]}
    assert "season" not in frames["incidents"].columns

    index = frames["index"]
    assert list(index["event_id"]) == [CLONE["event_id"], OLD["event_id"], NEW["event_id"]]  # by kickoff
    assert list(index["date"]) == [CLONE["date"], OLD["date"], NEW["date"]]
    assert list(index["matchweek"]) == [1, 1, 1]  # each is its home side's first match in its own tiny season
    assert str(index["kickoff_utc"].dt.tz) == "UTC"
    for spec in (OLD, NEW, CLONE):
        row = _rows_of(index, spec["event_id"]).iloc[0]
        assert row["source_mtime"] == world.summary(spec).stat().st_mtime
        raw = _fixture_summary(spec)
        for side in ("home", "away"):
            box = _box(raw, side)
            assert row[f"{side}_possession"] == box["possessionPct"]
            assert row[f"{side}_shots"] == box["totalShots"] and row[f"{side}_corners"] == box["wonCorners"]
            assert row[f"{side}_passes"] == box["totalPasses"]
            assert row[f"{side}_accurate_passes"] == box["accuratePasses"]
    old = _rows_of(index, OLD["event_id"]).iloc[0]
    assert (old["home_team"], old["away_team"], old["home_score"], old["away_score"]) == ("Genoa", "Fiorentina", 2, 2)
    assert (old["home_ht_score"], old["away_ht_score"]) == (1, 1)
    assert old["referee"] == "Marco Guida" and old["attendance"] == 31449 and old["city"] == "Genova"
    new = _rows_of(index, NEW["event_id"]).iloc[0]
    assert (new["home_score"], new["away_score"], new["home_ht_score"], new["away_ht_score"]) == (2, 6, 2, 4)
    assert new["referee"] is None and pd.isna(new["attendance"]) and new["home_red_cards"] == 1

    names = sorted(p.name for p in world.sofa.glob("fixtures_*.json"))
    assert names == ["fixtures_2024_2025.json", "fixtures_2025_2026.json", "fixtures_2026_2027.json"]
    season = json.loads((world.sofa / "fixtures_2026_2027.json").read_text())
    assert [f["id"] for f in season] == [NEW["event_id"], UNPLAYED_ID]
    assert season[0]["homeScore"] == {"current": 2, "period1": 2} and season[0]["awayScore"] == {
        "current": 6,
        "period1": 4,
    }
    assert season[1]["status"] == {"type": "notstarted"} and season[1]["homeScore"] == {}
    assert season[1]["roundInfo"] == {"round": 2} and season[1]["homeTeam"]["name"] == "Lazio"
    assert not list(world.root.rglob("*.tmp")) and not list(world.sofa.rglob("*.tmp"))


def test_a_match_without_a_summary_and_a_fixture_not_yet_played_are_not_parsed(world):
    world.summary(CLONE).unlink()
    report = world.build()
    assert report["finished"] == 3 and report["parsed_now"] == 2
    frames = world.frames()
    assert set(frames["index"]["event_id"]) == {OLD["event_id"], NEW["event_id"]}
    for name in br.TABLES:
        present = set(frames[name]["match_id"].astype(int))
        assert present == {OLD["event_id"], NEW["event_id"]}, name
        assert UNPLAYED_ID not in present
    # the calendar still lists all four
    assert report["fixtures"] == 4

    # the summary arrives: only that match is parsed, and it joins the others
    ea.write_gz(world.summary(CLONE), _fixture_summary(CLONE))
    again = world.build()
    assert again["parsed_now"] == 1
    assert set(world.frames()["index"]["event_id"]) == {OLD["event_id"], NEW["event_id"], CLONE["event_id"]}


def test_no_archive_builds_nothing(world, tmp_path):
    assert br.build(root=tmp_path / "empty") == {"seasons": 0}
    assert not world.sofa.exists() and not br.INDEX_PATH.exists()
    untouched = pd.read_parquet(world.matches)
    pd.testing.assert_frame_equal(untouched, pd.read_parquet(world.matches))
    assert len(untouched) == 3


# ---------------------------------------------------------------------------
# expected goals and what is rolled up from it
# ---------------------------------------------------------------------------


def _model_xg(shot_x: float, shot_y: float, header: int) -> float:
    """The hand-written model, recomputed from the pitch dimensions."""
    dist = max(math.hypot(shot_x * 1.05, (shot_y - 50.0) * 0.68), 0.5)
    return 1.0 / (1.0 + math.exp(-(MODEL_INTERCEPT + MODEL_DIST * dist + MODEL_HEADER * header)))


def test_every_shot_is_priced_and_the_price_is_rolled_up_per_side_half_and_player(world):
    world.build()
    frames = world.frames()
    shots, team_stats, players, index = frames["shots"], frames["team_stats"], frames["players"], frames["index"]
    assert len(shots) == 17 + 25 + 17 and shots["xg"].notna().all()
    assert shots["xg"].equals(shots["xg_predicted"])
    penalties = shots[shots["is_penalty"] == 1]
    assert len(penalties) == 6 and (penalties["xg"] == PENALTY_XG).all()
    open_play = shots[(shots["is_penalty"] == 0) & shots["shot_x"].notna()]
    recomputed = [_model_xg(r.shot_x, r.shot_y, r.is_header) for r in open_play.itertuples()]
    assert open_play["xg"].to_numpy() == pytest.approx(np.round(recomputed, 4), abs=1e-9)
    assert open_play["xg"].nunique() > 30  # a real spread, not one number
    # a shot read from a line with no play behind it has no position: it is priced from where the model
    # puts a shot it cannot locate (the fixture model knows one place, 15 / 50)
    nowhere = shots[shots["shot_x"].isna()]
    assert list(nowhere["player_name"]) == ["Patrizio Masini"] * 2
    assert set(nowhere["match_id"].astype(int)) == {OLD["event_id"], CLONE["event_id"]}
    assert (nowhere["xg"] == round(_model_xg(15.0, 50.0, 0), 4)).all()

    for spec in (OLD, NEW, CLONE):
        mid = spec["event_id"]
        match_shots = _rows_of(shots, mid)
        stats = _rows_of(team_stats, mid)
        squad = _rows_of(players, mid)
        row = _rows_of(index, mid).iloc[0]
        for is_home, side in ((True, "home"), (False, "away")):
            side_shots = match_shots[match_shots["is_home"] == is_home]
            total = side_shots["xg"].sum()
            assert total > 0.3
            whole = stats[(stats["period"] == "ALL") & (stats["is_home"] == is_home)]["xg"].iloc[0]
            assert whole == pytest.approx(total, abs=1e-4)
            assert row[f"{side}_xg"] == whole
            halves = stats[(stats["period"] != "ALL") & (stats["is_home"] == is_home)].set_index("period")["xg"]
            assert halves["1ST"] == pytest.approx(side_shots[side_shots["period"] == 1]["xg"].sum(), abs=1e-4)
            assert halves["2ND"] == pytest.approx(side_shots[side_shots["period"] == 2]["xg"].sum(), abs=1e-4)
            assert halves.sum() == pytest.approx(whole, abs=2e-4)

            side_players = squad[squad["is_home"] == is_home]
            assert side_players["xg"].sum() == pytest.approx(total, abs=2e-3)
            by_shooter = side_shots.groupby("player_id")["xg"].sum()
            for player_id, value in by_shooter.items():
                assert side_players.set_index("player_id").loc[player_id, "xg"] == pytest.approx(value, abs=1e-4)
            assisted = side_shots[side_shots["assist_player_id"].notna()]
            assert len(assisted) >= 3
            assert side_players["xa"].sum() == pytest.approx(assisted["xg"].sum(), abs=2e-3)
            # a player who took no shot was worth exactly nothing, and that is a number
            no_shot = side_players[side_players["total_shots"] == 0]
            assert len(no_shot) >= 5 and (no_shot["xg"] == 0.0).all()
            assert side_players["xa"].notna().all()

    # Masini took one shot (his own stat line says so) that ESPN attached no play to: it is read from
    # the commentary line, so his xG is that shot's
    for mid in (OLD["event_id"], CLONE["event_id"]):
        masini = _rows_of(players, mid).set_index("player_name").loc["Patrizio Masini"]
        assert masini["total_shots"] == 1 and masini["xg"] == pytest.approx(_model_xg(15.0, 50.0, 0), abs=1e-4)
    # the assist is credited to the man who gave it
    old_shots = _rows_of(shots, OLD["event_id"])
    header = old_shots[(old_shots["player_name"] == "Leo Østigard") & (old_shots["is_goal"] == 1)].iloc[0]
    martin = _rows_of(players, OLD["event_id"]).set_index("player_name").loc["Aarón Martín"]
    assert header["assist_player_name"] == "Aarón Martín" and martin["xa"] >= header["xg"] > 0


def test_the_shot_aggregate_has_two_rows_a_match_built_from_the_priced_shots(world):
    world.build()
    frames = world.frames()
    aggregate, shots = frames["shotmap"], frames["shots"]
    assert len(aggregate) == 6 and (aggregate["source"] == "espn").all()
    for spec in (OLD, NEW, CLONE):
        rows = _rows_of(aggregate, spec["event_id"])
        assert sorted(rows["is_home"]) == [False, True]
        for row in rows.itertuples():
            side = _rows_of(shots, spec["event_id"])
            side = side[side["is_home"] == row.is_home]
            assert row.shots_total == len(side) and row.goals_from_shots == side["is_goal"].sum()
            assert row.total_xg == pytest.approx(side["xg"].sum(), abs=1e-3) and row.total_xg > 0
            assert row.max_shot_xg == side["xg"].max()
            assert row.shots_penalty == side["is_penalty"].sum()
            assert row.shots_header == side["is_header"].sum()
    new_home = _rows_of(aggregate, NEW["event_id"]).set_index("is_home").loc[True]
    assert new_home["team"] == "Sassuolo" and new_home["opponent"] == "Lazio" and new_home["shots_total"] == 9


def test_without_a_model_and_without_enough_shots_to_fit_one_xg_stays_empty(world):
    world.model.unlink()
    report = world.build()
    assert report["parsed_now"] == 3
    frames = world.frames()
    assert not world.model.exists()  # three matches are not a training set: nothing was fitted
    assert frames["shots"]["xg"].isna().all() and frames["shots"]["xg_predicted"].isna().all()
    assert frames["team_stats"]["xg"].isna().all() and frames["players"]["xg"].isna().all()
    assert "home_xg" not in frames["index"] or frames["index"]["home_xg"].isna().all()
    # everything that does not need the model is there all the same
    assert len(frames["shots"]) == 59 and frames["shots"]["shot_x"].notna().sum() == 57
    truth = pd.read_parquet(world.matches).set_index("match_id")
    assert pd.isna(truth.loc["2025-11-09_Genoa_Fiorentina", "home_xg"])
    assert truth.loc["2025-11-09_Genoa_Fiorentina", "away_xg"] == 9.99
    assert truth.loc["2025-11-09_Genoa_Fiorentina", "away_possession"] == 58.7

    # the model arrives; the next match to be parsed brings xG to every shot on record
    _write_model(world.model)
    assert world.build()["parsed_now"] == 0
    assert world.frames()["shots"]["xg"].isna().all()  # nothing was parsed, so nothing was rewritten
    _rewrite(world.summary(NEW), lambda summary: None)
    assert world.build()["parsed_now"] == 1
    after = world.frames()
    assert after["shots"]["xg"].notna().all() and len(after["shots"]) == 59
    assert after["index"]["home_xg"].notna().all()
    assert pd.read_parquet(world.matches).set_index("match_id").loc["2025-11-09_Genoa_Fiorentina", "home_xg"] > 0


# ---------------------------------------------------------------------------
# incremental: by what the file holds now, not by "is it in the parquet"
# ---------------------------------------------------------------------------


def test_a_second_build_over_an_unchanged_archive_parses_nothing_and_rewrites_nothing(world):
    first = world.build()
    assert first["parsed_now"] == 3
    before = world.frames()
    stamps = {name: path.stat().st_mtime_ns for name, path in world.tables.items()}
    fixtures = {p.name: p.read_bytes() for p in world.sofa.glob("fixtures_*.json")}
    assert len(before) == 7 and len(fixtures) == 3

    second = world.build()
    assert second["parsed_now"] == 0
    assert second["rows"] == first["rows"] and second["finished"] == 3 and second["fixtures"] == 4
    after = world.frames()
    for name in world.tables:
        pd.testing.assert_frame_equal(after[name], before[name], obj=name)
        assert world.tables[name].stat().st_mtime_ns == stamps[name], name  # not even rewritten
    assert {p.name: p.read_bytes() for p in world.sofa.glob("fixtures_*.json")} == fixtures
    assert second["matches_parquet"]["new_rows"] == 0
    assert not world.model.read_text() == ""  # the model was read, not refitted or removed


def test_a_corrected_summary_is_parsed_again_and_its_rows_are_replaced_not_added(world):
    world.build()
    world.build()
    before = world.frames()
    counts = {name: _counts(frame) for name, frame in before.items()}
    mid = OLD["event_id"]
    old_mtime = _rows_of(before["index"], mid)["source_mtime"].iloc[0]
    assert not ((before["shots"]["shot_x"] == 30.0) & (before["shots"]["shot_y"] == 50.0)).any()

    _rewrite(world.summary(OLD), _correct_the_home_side)
    report = world.build()
    assert report["parsed_now"] == 1  # exactly the match whose file moved
    after = world.frames()

    for name in world.tables:
        # replaced, not appended: the same number of rows for every match in every table
        assert _counts(after[name]) == counts[name], name
        # and nothing that belongs to another match moved at all
        pd.testing.assert_frame_equal(_without(after[name], mid), _without(before[name], mid), obj=name)

    # the correction itself arrived, everywhere it should
    row, was = _rows_of(after["index"], mid).iloc[0], _rows_of(before["index"], mid).iloc[0]
    assert row["home_corners"] == was["home_corners"] + 3 == 6 and row["away_corners"] == was["away_corners"]
    assert row["source_mtime"] == world.summary(OLD).stat().st_mtime > old_mtime
    stats = _rows_of(after["team_stats"], mid)
    assert stats[(stats["period"] == "ALL") & stats["is_home"]]["corners"].iloc[0] == 6
    moved = _rows_of(after["shots"], mid)
    moved = moved[(moved["shot_x"] == 30.0) & (moved["shot_y"] == 50.0)]
    assert len(moved) == 1 and moved["player_name"].iloc[0] == "Leo Østigard"
    was_shot = _rows_of(before["shots"], mid)
    was_shot = was_shot[(was_shot["player_name"] == "Leo Østigard") & (was_shot["is_goal"] == 1)].iloc[0]
    assert moved["xg"].iloc[0] < was_shot["xg"] - 0.05  # priced again from where it now is
    assert row["home_xg"] == pytest.approx(was["home_xg"] - (was_shot["xg"] - moved["xg"].iloc[0]), abs=1e-3)
    assert row["away_xg"] == was["away_xg"]
    # the copy of this match filed under 2024-25 is another file: it kept the first reading
    clone = _rows_of(after["index"], CLONE["event_id"]).iloc[0]
    assert clone["home_corners"] == 3 and clone["home_xg"] == was["home_xg"]

    # and then it is quiet again
    assert world.build()["parsed_now"] == 0


def test_a_full_rebuild_parses_everything_and_ends_with_the_same_tables(world):
    world.build()
    before = world.frames()
    report = br.build(full=True, root=world.root)
    assert report["parsed_now"] == 3
    after = world.frames()
    for name in world.tables:
        key = "event_id" if name == "index" else "match_id"
        assert _counts(after[name]) == _counts(before[name]), name
        order = [c for c in (key, "is_home", "period", "player_id", "minute", "added_time") if c in after[name]]
        left = after[name].sort_values(order, kind="stable").reset_index(drop=True)
        right = before[name].sort_values(order, kind="stable").reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right, obj=name, check_dtype=False)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("left_behind", ["nothing", "half a gzip"])
def test_an_unreadable_re_download_does_not_delete_the_rows_already_on_record(world, full, left_behind):
    """`replaced` counted every PENDING match as re-parsed, but parse_events skips a summary it cannot read.
    _merge then removed that match's rows from all five tables and its index row was dropped, with nothing to
    put back: an unreadable re-download deleted the good first reading (and report['parsed_now'] said 1)."""
    world.build()
    before = world.frames()
    mid = OLD["event_id"]
    assert all(len(_rows_of(before[name], mid)) > 0 for name in world.tables)

    path = world.summary(OLD)
    stamp = path.stat().st_mtime_ns + 60_000_000_000
    whole = path.read_bytes()
    # what a failed download leaves behind; a gzip cut short raises EOFError, which no reader here caught
    path.write_bytes(b"" if left_behind == "nothing" else whole[: len(whole) // 2])
    os.utime(path, ns=(stamp, stamp))
    truth = pd.read_parquet(world.matches)
    report = br.build(full=full, root=world.root)  # must not raise: the reader logs and skips an unreadable file
    assert report["parsed_now"] == (2 if full else 0)  # the file that could not be read was not parsed
    after = world.frames()
    for name in world.tables:
        assert len(_rows_of(after[name], mid)) == len(_rows_of(before[name], mid)), name
    # the index row is the one the first reading wrote, so the match is still due on the next run
    pd.testing.assert_frame_equal(
        _plain(_rows_of(after["index"], mid)), _plain(_rows_of(before["index"], mid)), check_like=True
    )
    assert len(after["index"]) == len(before["index"]) == 3
    pd.testing.assert_frame_equal(pd.read_parquet(world.matches), truth)

    # the file is downloaded again, whole: that match alone is parsed and its rows are replaced, not doubled
    ea.write_gz(path, _fixture_summary(OLD))
    later = stamp + 60_000_000_000
    os.utime(path, ns=(later, later))
    assert world.build()["parsed_now"] == 1
    healed = world.frames()
    for name in world.tables:
        assert len(_rows_of(healed[name], mid)) == len(_rows_of(before[name], mid)), name


# ---------------------------------------------------------------------------
# rows another source wrote
# ---------------------------------------------------------------------------


def _plain(frame: pd.DataFrame) -> pd.DataFrame:
    """Values only: one spelling for "empty", so None and NaN compare as the same nothing."""
    return frame.astype(object).where(frame.notna(), cast(Any, None)).reset_index(drop=True)


def _foreign_rows(match_id: int) -> dict[str, pd.DataFrame]:
    """One match as another feed would have written it: its own id, its own xG."""
    parsed = _parsed(NEW)
    out = {}
    for name in ("players", "team_stats", "incidents", "shots"):
        rows = copy.deepcopy(parsed[name])
        for row in rows:
            row["source"] = "sofascore"
            row["match_id"] = str(match_id) if name == "shots" else match_id
            if "xg" in row:
                row["xg"] = 0.777
        out[name] = pd.DataFrame(rows)
    return out


def test_rows_another_source_wrote_are_left_exactly_as_they_were(world):
    foreign = _foreign_rows(55_555_555)
    for name, frame in foreign.items():
        world.tables[name].parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(world.tables[name])

    world.build()
    _rewrite(world.summary(OLD), _correct_the_home_side)
    world.build()
    br.build(full=True, root=world.root)

    frames = world.frames()
    for name, original in foreign.items():
        kept = frames[name][frames[name]["source"] == "sofascore"].reset_index(drop=True)
        assert len(kept) == len(original) > 0, name
        pd.testing.assert_frame_equal(_plain(kept[list(original.columns)]), _plain(original), obj=name)
        assert (frames[name]["source"] == "espn").sum() == sum(len(_parsed(s)[name]) for s in (OLD, NEW, CLONE))
    assert (frames["shots"][frames["shots"]["source"] == "sofascore"]["xg"] == 0.777).all()
    assert frames["shots"][frames["shots"]["source"] == "espn"]["xg"].ne(0.777).all()
    # only ESPN matches are in the ESPN index and in the ESPN-built aggregate
    assert 55_555_555 not in set(frames["index"]["event_id"])
    assert 55_555_555 not in set(frames["shotmap"]["match_id"].astype(int))


def test_a_foreign_row_that_shares_an_espn_event_id_survives_a_re_parse(world):
    """An id is only ever compared within one source."""
    mid = OLD["event_id"]
    foreign = _foreign_rows(mid)
    for name in ("players", "incidents"):
        world.tables[name].parent.mkdir(parents=True, exist_ok=True)
        foreign[name].to_parquet(world.tables[name])
    world.build()
    _rewrite(world.summary(OLD), _correct_the_home_side)
    assert world.build()["parsed_now"] == 1
    frames = world.frames()
    for name in ("players", "incidents"):
        table = _rows_of(frames[name], mid)
        assert (table["source"] == "sofascore").sum() == len(foreign[name]) > 0, name
        assert (table["source"] == "espn").sum() == len(_parsed(OLD)[name]), name
    theirs = frames["players"][frames["players"]["source"] == "sofascore"]
    assert (theirs["xg"] == 0.777).all() and set(theirs["team"]) == {"Sassuolo", "Lazio"}


def test_a_foreign_team_stat_row_under_the_same_id_does_not_reach_the_index(world):
    """The index took its xG from the ALL team-stat rows by (match_id, is_home) with no source filter, so a
    non-ESPN row under the same id made the lookup return two values and the index's home_xg / away_xg cells
    held a Series (the parquet write then failed). _merge and apply_xg both keep to ESPN rows. No non-ESPN row
    was in the tables on disk on 2026-12-04, so this was latent."""
    mid = OLD["event_id"]
    foreign = _foreign_rows(mid)["team_stats"]
    world.tables["team_stats"].parent.mkdir(parents=True, exist_ok=True)
    foreign.to_parquet(world.tables["team_stats"])
    world.build()
    frames = world.frames()
    ours = _rows_of(frames["team_stats"], mid)
    ours = ours[(ours["source"] == "espn") & (ours["period"] == "ALL")].set_index("is_home")["xg"]
    row = _rows_of(frames["index"], mid).iloc[0]
    assert row["home_xg"] == ours[True] and row["away_xg"] == ours[False]
    assert ours[True] != 0.777


# ---------------------------------------------------------------------------
# substitutes' positions
# ---------------------------------------------------------------------------


def _lineup(player_id: int, date: str, role: str, position: str | None) -> dict:
    return {"player_id": player_id, "date": date, "role": role, "position": position}


def test_a_substitute_gets_the_group_he_starts_in_elsewhere():
    lineups = pd.DataFrame(
        [
            _lineup(1, "2025-01-05", "starter", "D"),
            _lineup(1, "2025-01-12", "starter", "D"),
            _lineup(1, "2025-01-19", "starter", "M"),
            _lineup(1, "2025-01-26", "sub", None),
            _lineup(2, "2025-01-05", "sub", None),  # never started anywhere
            _lineup(2, "2025-01-12", "sub", None),
            _lineup(3, "2025-01-05", "starter", "G"),
        ]
    )
    players = pd.DataFrame(
        [
            {"player_id": 1, "position": None},
            {"player_id": 1, "position": "M"},  # a position on record is never overwritten
            {"player_id": 2, "position": None},
            {"player_id": 3, "position": None},
            {"player_id": 99, "position": None},  # not in any lineup
        ]
    )
    br.fill_positions(players, lineups)
    assert lineups["position"].fillna("-").tolist() == ["D", "D", "M", "D", "-", "-", "G"]
    assert players["position"].fillna("-").tolist() == ["D", "M", "-", "G", "-"]

    # nobody started anywhere: nothing to learn, nothing changed
    only_subs = pd.DataFrame([_lineup(5, "2025-01-05", "sub", None)])
    untouched = pd.DataFrame([{"player_id": 5, "position": None}])
    br.fill_positions(untouched, only_subs)
    assert only_subs["position"].isna().all() and untouched["position"].isna().all()


def test_a_tie_between_two_groups_goes_to_the_one_he_started_in_most_recently():
    """The docstring said a tie between two groups is 'broken by the most recent' start; sorting by date and
    taking `value_counts().index[0]` kept the group seen FIRST, i.e. the oldest. On the lineups on disk 19 of
    1,654 players had such a tie and the pick differed from the most recent start for 18 of them."""
    lineups = pd.DataFrame(
        [
            _lineup(7, "2021-09-01", "starter", "D"),  # a full-back four years ago
            _lineup(7, "2025-09-01", "starter", "M"),  # a midfielder now
            _lineup(7, "2025-09-08", "sub", None),
            _lineup(8, "2021-09-01", "starter", "M"),  # the mirror image, so the answer is not alphabetical
            _lineup(8, "2025-09-01", "starter", "D"),
            _lineup(8, "2025-09-08", "sub", None),
            # three groups, two of them level: the lone start in goal is the most recent and is not the answer
            _lineup(9, "2025-09-15", "starter", "G"),
            _lineup(9, "2021-09-01", "starter", "F"),
            _lineup(9, "2023-09-01", "starter", "M"),
            _lineup(9, "2024-09-01", "starter", "M"),
            _lineup(9, "2025-09-01", "starter", "F"),
            _lineup(9, "2025-09-08", "sub", None),
        ]
    )
    players = pd.DataFrame([{"player_id": pid, "position": None} for pid in (7, 8, 9)])
    br.fill_positions(players, lineups)
    assert list(players["position"]) == ["M", "D", "F"]


# ---------------------------------------------------------------------------
# the ground truth: matches.parquet
# ---------------------------------------------------------------------------


def test_matches_parquet_is_filled_where_it_was_empty_and_only_there(world):
    original = pd.read_parquet(world.matches)
    report = world.build()["matches_parquet"]
    assert report["new_rows"] == 1 and report["filled_cells"] > 40
    truth = pd.read_parquet(world.matches)
    assert list(truth.columns) == [*original.columns, "result"]  # the one column the writer derives itself
    by_id = truth.set_index("match_id")
    index = world.frames()["index"].set_index("event_id")
    home, away = _box(_fixture_summary(OLD), "home"), _box(_fixture_summary(OLD), "away")

    row = by_id.loc["2025-11-09_Genoa_Fiorentina"]
    # every cell somebody had already filled is exactly as it was
    assert row["home_possession"] == 12.3 != home["possessionPct"]
    assert row["away_crosses"] == 99.0 != away["totalCrosses"]
    assert row["home_passing_accuracy_total"] == 1.0 != home["totalPasses"]
    assert row["attendance"] == 1.0 and row["referee"] == "Sentinel Referee"
    assert row["away_formation"] == "9-9-9"
    # xG is the one cell with a single owner on every row: the shot model's number for the shots on record
    assert row["away_xg"] == index.loc[OLD["event_id"], "away_xg"] != 9.99
    assert row["data_source"] == "football-data.co.uk" and row["kickoff_time"] == "14:00"
    # the empty cells next to them were filled from ESPN
    assert row["away_possession"] == away["possessionPct"] == 58.7
    assert row["home_crosses"] == home["totalCrosses"] == 22.0
    assert row["home_saves"] == home["saves"] and row["away_saves"] == away["saves"] == 4.0
    assert row["home_tackles"] == home["totalTackles"] and row["home_interceptions"] == home["interceptions"]
    assert row["home_clearances"] == home["effectiveClearance"] and row["home_long_balls"] == home["totalLongBalls"]
    assert row["home_offsides"] == 0.0  # a real zero from ESPN is a value, and it is written
    assert row["home_passing_accuracy_count"] == home["accuratePasses"] == 214.0
    assert row["away_passing_accuracy_total"] == away["totalPasses"] == 418.0
    assert row["home_passing_accuracy"] == round(100.0 * 214 / 281, 1)
    assert row["away_passing_accuracy"] == round(100.0 * 343 / 418, 1)
    assert row["home_formation"] == "3-5-2"
    assert row["home_xg"] == index.loc[OLD["event_id"], "home_xg"] > 0
    # shots, fouls and corners belong to the importer: empty stays empty there
    assert pd.isna(row["home_fouls"]) and pd.isna(row["away_corners"]) and pd.isna(row["home_shots_on_target_total"])
    assert row["away_fouls"] == 14.0 != away["foulsCommitted"]
    assert row["venue"] is None and row["home_score"] == 2.0

    # a row with nothing in it takes everything ESPN has; "" counted as empty
    clone = by_id.loc["2024-11-10_Genoa_Fiorentina"]
    assert clone["referee"] == "Marco Guida" and clone["attendance"] == 31449.0
    assert clone["home_possession"] == home["possessionPct"] == 41.3 and clone["away_crosses"] == away["totalCrosses"]
    assert (clone["home_formation"], clone["away_formation"]) == ("3-5-2", "3-5-2")
    assert clone["home_xg"] == index.loc[CLONE["event_id"], "home_xg"]
    assert clone["away_xg"] == index.loc[CLONE["event_id"], "away_xg"]

    # a match ESPN has nothing on is the same row it was, plus who won it
    pd.testing.assert_series_equal(
        by_id.loc["2025-11-08_Torino_Udinese"].drop("result"),
        original.set_index("match_id").loc["2025-11-08_Torino_Udinese"],
    )
    assert by_id.loc["2025-11-08_Torino_Udinese", "result"] in ("H", "D", "A")
    # columns nobody fills are still empty everywhere
    assert truth[_NEVER_FILLED].isna().all().all()


def test_a_finished_match_the_importer_has_not_published_is_appended_once(world):
    world.build()
    truth = pd.read_parquet(world.matches)
    assert len(truth) == 4 and truth["match_id"].is_unique
    assert list(truth["match_id"]) == sorted(truth["match_id"])  # by date, then id
    row = truth.set_index("match_id").loc["2026-10-27_Sassuolo_Lazio"]
    home, away = _box(_fixture_summary(NEW), "home"), _box(_fixture_summary(NEW), "away")
    assert row["data_source"] == "espn" and row["season"] == NEW["season"]
    assert row["league"] == "serie_a" and row["league_name"] == "Serie A"
    assert row["match_date"] == pd.Timestamp("2026-10-27") and row["matchweek"] == 1
    assert (row["home_team"], row["away_team"]) == ("Sassuolo", "Lazio")
    assert (row["home_score"], row["away_score"], row["home_ht_score"], row["away_ht_score"]) == (2, 6, 2, 4)
    assert row["venue"] == "Mapei Stadium, Sassuolo"  # the importer's name for the ground
    assert (row["home_formation"], row["away_formation"]) == ("4-2-3-1", "4-3-3")
    assert pd.isna(row["attendance"]) and row["referee"] is None  # ESPN had neither: empty, not 0 and not ""
    # the importer's shot columns: total, on target, and the share on target
    assert row["home_shots_on_target_total"] == home["totalShots"] == 9.0
    assert row["home_shots_on_target_count"] == home["shotsOnTarget"] == 1.0
    assert row["home_shots_on_target"] == round(100.0 * 1 / 9, 1)
    assert row["away_shots_on_target_total"] == 16.0 and row["away_shots_on_target"] == 50.0
    assert row["home_fouls"] == home["foulsCommitted"] and row["away_corners"] == away["wonCorners"]
    assert row["home_red_cards"] == 1.0 and row["away_red_cards"] == 0.0
    assert row["home_possession"] == 42.1 and row["away_possession"] == 57.9
    assert row["home_xg"] == world.frames()["index"].set_index("event_id").loc[NEW["event_id"], "home_xg"] > 0
    # one appended row does not retype the table (result is the writer's own column)
    assert truth.drop(columns="result").dtypes.equals(_ground_truth([]).dtypes)

    # run again, re-parse it, rebuild in full: it is still one row
    world.build()
    _rewrite(world.summary(NEW), lambda summary: None)
    assert world.build()["matches_parquet"]["new_rows"] == 0
    br.build(full=True, root=world.root)
    again = pd.read_parquet(world.matches)
    assert len(again) == 4 and again["match_id"].is_unique
    assert (again["data_source"] == "espn").sum() == 1
    # the fixture still to be played never becomes a row
    assert not again["home_team"].eq("Lazio").any()


def test_every_played_row_says_who_won_and_the_grader_reads_the_table(world, monkeypatch, tmp_path):
    """The rebuilt table had no ``result`` column. The prediction grader asked
    for it by name, its read failed, and Track Record, Analytics and the
    learning loop graded nothing while saying "no archived prediction joined a
    result" (found 2026-12-05). It is derived on every write (the component
    ledger and the shadow-log settlement read it), and the grader is run here
    on the table exactly as the builder writes it."""
    world.build()
    table = pd.read_parquet(world.matches)
    played = table["home_score"].notna() & table["away_score"].notna()
    assert played.any() and table.loc[played, "result"].isin(["H", "D", "A"]).all()
    assert table.loc[~played, "result"].isna().all()
    for row in table[played].itertuples():
        expected = "H" if row.home_score > row.away_score else "A" if row.home_score < row.away_score else "D"
        assert row.result == expected, (row.home_team, row.away_team, row.home_score, row.away_score)

    # the grader, on the table as the builder writes it
    import json

    from scripts.analysis import feedback_analyzer as fa

    first = table[played].iloc[0]
    archive = tmp_path / "predictions_archive.json"
    archive.write_text(json.dumps({"one": {
        "match": f"{first.home_team} vs {first.away_team}", "home_team": first.home_team,
        "away_team": first.away_team, "date": str(first.match_date)[:10], "predicted_outcome": "HOME",
        "probabilities": {"home": 0.5, "draw": 0.3, "away": 0.2}}}))
    monkeypatch.setattr(fa, "ARCHIVE_PATH", archive)
    monkeypatch.setattr(fa, "MATCHES_PATH", world.matches)
    graded = fa.match_predictions_to_results(league=None)
    assert len(graded) == 1
    assert graded[0]["actual_outcome"] == {"H": "HOME", "D": "DRAW", "A": "AWAY"}[first.result]


def test_an_unplayed_match_has_no_result_not_a_draw():
    frame = pd.DataFrame({"home_score": [2, 1, 0, None, 3.0, "1"], "away_score": [1, 1, 4, None, None, "0"]})
    assert [None if pd.isna(v) else v for v in br.match_results(frame)] == ["H", "D", "A", None, None, "H"]


def test_text_is_never_written_into_a_numeric_column(world):
    world.build()
    index = world.frames()["index"]
    truth = _ground_truth([_imported_row("2025-11-09_Genoa_Fiorentina", OLD["season"], "Genoa", "Fiorentina")])
    truth["home_formation"] = np.nan  # an all-empty column that came back from disk as numbers
    truth["referee"] = np.nan
    path = world.matches.parent / "retyped.parquet"
    truth.to_parquet(path)
    report = br.update_matches(index[index["event_id"] == OLD["event_id"]], shots_ready=True, path=path)
    after = pd.read_parquet(path)
    assert report["new_rows"] == 0 and report["filled_cells"] > 20
    assert after["home_formation"].isna().all() and after["referee"].isna().all()
    assert after["away_formation"].iloc[0] == "3-5-2" and after["home_possession"].iloc[0] == 41.3


def test_update_matches_without_an_index_or_without_a_file_does_nothing(world, tmp_path):
    world.build()
    index = world.frames()["index"]
    nothing = {"filled_cells": 0, "new_rows": 0, "unmatched": 0}
    assert br.update_matches(index, True, tmp_path / "missing.parquet") == nothing
    assert not (tmp_path / "missing.parquet").exists()
    before = world.matches.read_bytes()
    assert br.update_matches(index.iloc[0:0], True, world.matches) == nothing
    assert world.matches.read_bytes() == before


def test_a_second_build_changes_nothing_in_matches_parquet(world):
    """_new_match_row left passing_accuracy, passing_accuracy_count and passing_accuracy_total empty on the row
    it appended, although the index it is built from has them; the NEXT build found the row and filled those
    six cells (filled_cells == 6 on a run with parsed_now == 0). So a build was not idempotent on
    matches.parquet and a freshly appended match had no passing data until something else triggered a rebuild."""
    first = world.build()
    assert first["matches_parquet"]["new_rows"] == 1  # the first run did its work
    before = pd.read_parquet(world.matches)
    appended = before.set_index("match_id").loc["2026-10-27_Sassuolo_Lazio"]
    home = _box(_fixture_summary(NEW), "home")
    assert appended["home_passing_accuracy_total"] == home["totalPasses"] > 100
    assert appended["home_passing_accuracy_count"] == home["accuratePasses"] > 100
    assert appended["home_passing_accuracy"] == round(100.0 * home["accuratePasses"] / home["totalPasses"], 1)
    assert 50 < appended["away_passing_accuracy"] < 100
    second = world.build()
    assert second["parsed_now"] == 0
    after = pd.read_parquet(world.matches)
    assert second["matches_parquet"] == {"filled_cells": 0, "new_rows": 0, "unmatched": 0}
    pd.testing.assert_frame_equal(after, before)


def test_an_appended_row_carries_the_kickoff_in_the_importers_clock(world):
    """_new_match_row stamped kickoff_time in ROME time; every imported row carries football-data.co.uk's
    `Time`, which is UK time (on disk: 0 of 3,133 imported rows equal the Rome kickoff, 88.4% equal the UK
    one, and the single ESPN-appended row read 20:45 where the importer writes 19:45 for that slot).
    features/build.py turns the column into kickoff_hour, so an appended match sat an hour late."""
    world.build()
    truth = pd.read_parquet(world.matches).set_index("match_id")
    # the importer's own row for the 2025-11-09 15:00 CET kickoff says 14:00 (verified on disk)
    assert truth.loc["2025-11-09_Genoa_Fiorentina", "kickoff_time"] == "14:00"
    # Sassuolo-Lazio kicked off 17:30 UTC = 18:30 in Rome = 17:30 in the UK
    assert truth.loc["2026-10-27_Sassuolo_Lazio", "kickoff_time"] == "17:30"


def test_a_correction_reaches_the_ground_truth_row_espn_wrote_itself(world):
    """update_matches filled empty cells only, also on the row ESPN itself appended (data_source == 'espn'),
    where no other source owns anything. The module re-parses a corrected summary so that 'the first draft' is
    not kept 'forever'; the five tables and the index followed the correction, the ground-truth row built
    from the draft did not."""
    world.build()
    whole = pd.read_parquet(world.matches)
    before = whole.set_index("match_id").loc["2026-10-27_Sassuolo_Lazio"]
    assert before["data_source"] == "espn" and before["home_corners"] == 2.0
    _rewrite(world.summary(NEW), _correct_the_home_side_of_the_new_match)
    report = world.build()
    assert report["parsed_now"] == 1
    assert world.frames()["index"].set_index("event_id").loc[NEW["event_id"], "home_corners"] == 5  # the tables moved
    table = pd.read_parquet(world.matches)
    after = table.set_index("match_id").loc["2026-10-27_Sassuolo_Lazio"]
    assert after["home_corners"] == 5.0
    # one cell was corrected and counted; nothing else in the table moved, and it kept its types
    assert report["matches_parquet"] == {"filled_cells": 1, "new_rows": 0, "unmatched": 0}
    same = (table == whole) | (table.isna() & whole.isna())
    assert int((~same).to_numpy().sum()) == 1 and table.dtypes.equals(whole.dtypes)
    assert world.build()["matches_parquet"] == {"filled_cells": 0, "new_rows": 0, "unmatched": 0}


def test_the_match_tables_xg_is_the_records_on_every_row_also_after_a_refit(world):
    """xG is nobody's but the shot model's, and the model is fitted again whenever the shots of its training
    seasons change (and once a season, when a new one joins them): every shot, every side and the index take
    the new number. The match table filled its empty cells once and kept them, so on 2026-12-06 its xG was an
    earlier fit's on 5,442 of the 5,454 rows that have one (mean 1.40 a home side where the record says 1.47),
    and the present fit's on the eight matches played since: the rolling xG the models read was one model's
    for training and, a match at a time, another's when served."""
    world.build()
    index = world.frames()["index"]
    refit = index.copy()
    refit["home_xg"] = (refit["home_xg"] + 0.25).round(4)   # what a new fit says of every match
    refit["away_xg"] = None                                 # and a side it has nothing for
    was = pd.read_parquet(world.matches).set_index("match_id")
    report = br.update_matches(refit, shots_ready=True, path=world.matches)
    after = pd.read_parquet(world.matches).set_index("match_id")
    by_event = refit.set_index("event_id")
    imported, appended = "2025-11-09_Genoa_Fiorentina", "2026-10-27_Sassuolo_Lazio"
    assert was.loc[imported, "data_source"] == "football-data.co.uk" and was.loc[appended, "data_source"] == "espn"
    assert after.loc[imported, "home_xg"] == by_event.loc[OLD["event_id"], "home_xg"] != was.loc[imported, "home_xg"]
    assert after.loc[appended, "home_xg"] == by_event.loc[NEW["event_id"], "home_xg"]
    # a number is corrected, never erased
    assert after.loc[imported, "away_xg"] == was.loc[imported, "away_xg"] > 0
    # and nothing but the xG of the matches the index holds moved
    moved = ~((after == was.loc[after.index]) | (after.isna() & was.loc[after.index].isna()))
    assert set(moved.columns[moved.any()]) == {"home_xg"} and report["filled_cells"] == int(moved.to_numpy().sum()) == 3
    # an index with no xG in it (no shot model on file) takes nothing back out
    blank = refit.copy()
    blank["home_xg"] = None
    assert br.update_matches(blank, shots_ready=False, path=world.matches)["filled_cells"] == 0
    pd.testing.assert_frame_equal(pd.read_parquet(world.matches).set_index("match_id"), after)


def test_a_correction_never_erases_a_cell_and_never_touches_a_row_espn_does_not_own(world):
    world.build()
    index = world.frames()["index"]
    truth = pd.read_parquet(world.matches)
    ours = truth.index[truth["match_id"] == "2026-10-27_Sassuolo_Lazio"][0]
    truth.at[ours, "referee"] = "Somebody Else Filled This"  # ESPN names no referee for this match
    truth.to_parquet(world.matches)
    moved = index.copy()
    moved["home_possession"] = 1.5  # what a "correction" would say about every match
    moved["away_formation"] = None  # and a value ESPN no longer has
    report = br.update_matches(moved, shots_ready=True, path=world.matches)
    after = pd.read_parquet(world.matches).set_index("match_id")
    # the row ESPN wrote follows the index where the index has a value, and keeps what it has where it has none
    assert after.loc["2026-10-27_Sassuolo_Lazio", "home_possession"] == 1.5
    assert after.loc["2026-10-27_Sassuolo_Lazio", "away_formation"] == "4-3-3"
    assert after.loc["2026-10-27_Sassuolo_Lazio", "referee"] == "Somebody Else Filled This"
    # the importer's rows are filled where empty and nowhere else: their possession is not ESPN's to correct
    assert after.loc["2025-11-09_Genoa_Fiorentina", "home_possession"] == 12.3
    assert after.loc["2024-11-10_Genoa_Fiorentina", "home_possession"] == 41.3
    assert report == {"filled_cells": 1, "new_rows": 0, "unmatched": 0}


def _leave_the_away_boxscore_unfilled(summary: dict) -> None:
    away = next(t for t in summary["boxscore"]["teams"] if t["homeAway"] == "away")
    for stat in away["statistics"]:
        stat["displayValue"] = "0"


def test_the_zeros_of_a_boxscore_espn_did_not_fill_in_are_taken_back_out_of_the_ground_truth(world):
    """Until 2026-12 a boxscore ESPN served with every stat 0 was read as a measurement and filled into
    matches.parquet: possession 0, tackles 0, passes 0 on 195 sides of 99 imported rows (96 matches on both
    sides, 3 on one). The parser now reads such a side as not recorded, but a build that only fills empty
    cells would have left those zeros in the ground truth, and in every rolling mean, for good."""
    stems = list(br._BOX_TO_MATCHES.values())
    assert len(stems) == 10 and "possession" in stems
    truth = pd.read_parquet(world.matches)
    by_id = {match_id: pos for pos, match_id in zip(truth.index, truth["match_id"], strict=True)}
    # what the old reading left behind: the away side of one match, every cell this module fills at 0
    for stem in stems:
        truth.at[by_id["2024-11-10_Genoa_Fiorentina"], f"away_{stem}"] = 0.0
    # zeros that are nobody's mistake: a side ESPN did record, and a match ESPN has nothing on
    truth.at[by_id["2025-11-09_Genoa_Fiorentina"], "away_possession"] = 0.0
    truth.at[by_id["2025-11-09_Genoa_Fiorentina"], "away_tackles"] = 0.0
    truth.at[by_id["2025-11-08_Torino_Udinese"], "home_possession"] = 0.0
    truth.at[by_id["2025-11-08_Torino_Udinese"], "home_saves"] = 0.0
    truth.to_parquet(world.matches)
    _rewrite(world.summary(CLONE), _leave_the_away_boxscore_unfilled)

    report = world.build()["matches_parquet"]
    assert report["cleared_cells"] == 10
    after = pd.read_parquet(world.matches)
    assert after.drop(columns="result").dtypes.equals(truth.dtypes) and len(after) == len(truth) + 1
    rows = after.set_index("match_id")
    clone = rows.loc["2024-11-10_Genoa_Fiorentina"]
    assert all(pd.isna(clone[f"away_{stem}"]) for stem in stems)
    assert pd.isna(clone["away_passing_accuracy"])
    # the side ESPN did record is filled as ever, its real zero included
    home = _box(_fixture_summary(OLD), "home")
    assert clone["home_possession"] == home["possessionPct"] == 41.3 and clone["home_offsides"] == 0.0
    assert clone["home_tackles"] == home["totalTackles"] > 0
    # and the zeros that were never this boxscore's are where they were
    assert rows.loc["2025-11-09_Genoa_Fiorentina", "away_possession"] == 0.0
    assert rows.loc["2025-11-09_Genoa_Fiorentina", "away_tackles"] == 0.0
    assert rows.loc["2025-11-08_Torino_Udinese", "home_possession"] == 0.0
    assert rows.loc["2025-11-08_Torino_Udinese", "home_saves"] == 0.0

    # nothing is left to take back, and nothing is filled back in
    assert world.build()["matches_parquet"] == {"filled_cells": 0, "new_rows": 0, "unmatched": 0}
    assert world.build(full=True)["matches_parquet"] == {"filled_cells": 0, "new_rows": 0, "unmatched": 0}
    pd.testing.assert_frame_equal(pd.read_parquet(world.matches), after)


def test_a_full_rebuild_starts_over_an_index_it_cannot_read(world):
    """The full build is the way out of a damaged table. It reads the index to keep the row of a match whose
    summary it cannot read this time; an index that is itself unreadable must not stop it."""
    world.build()
    good = world.frames()["index"]
    world.tables["index"].write_bytes(b"not a parquet file")
    with pytest.raises((OSError, ValueError)):
        world.build()  # the daily build has nothing to compare the archive with: it says so
    assert world.tables["index"].read_bytes() == b"not a parquet file"

    report = world.build(full=True)
    assert report["parsed_now"] == 3
    rebuilt = world.frames()["index"]
    pd.testing.assert_frame_equal(
        rebuilt.sort_values("event_id").reset_index(drop=True),
        good.sort_values("event_id").reset_index(drop=True),
        check_dtype=False,
    )


def _correct_the_home_side_of_the_new_match(summary: dict) -> None:
    home = next(t for t in summary["boxscore"]["teams"] if t["homeAway"] == "home")
    corners = next(s for s in home["statistics"] if s["name"] == "wonCorners")
    corners["displayValue"] = str(int(corners["displayValue"]) + 3)


# ---------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------


def test_main_builds_from_the_default_archive_and_reports_an_empty_one(world, monkeypatch, tmp_path):
    monkeypatch.setattr(br, "ARCHIVE_DIR", world.root)
    monkeypatch.setattr(ea, "ARCHIVE_DIR", world.root)
    monkeypatch.setattr("sys.argv", ["build_espn_record"])
    assert br.main() == 0
    assert len(world.frames()["index"]) == 3
    stamp = world.tables["shots"].stat().st_mtime_ns
    assert br.main() == 0 and world.tables["shots"].stat().st_mtime_ns == stamp  # nothing new: not rewritten
    monkeypatch.setattr("sys.argv", ["build_espn_record", "--full"])
    assert br.main() == 0 and world.tables["shots"].stat().st_mtime_ns > stamp

    monkeypatch.setattr(br, "ARCHIVE_DIR", tmp_path / "empty")
    assert br.main() == 1
    # hand the default back so the fixture's own check sees it unused
    monkeypatch.setattr(br, "ARCHIVE_DIR", world.unused_default)
    monkeypatch.setattr(ea, "ARCHIVE_DIR", world.unused_default)


# ---------------------------------------------------------------------------
# the round, the player directory, the cups, the daily refresh
# ---------------------------------------------------------------------------


def _mapping(world) -> pd.DataFrame:
    return pd.read_parquet(br.MAPPING_PATH)


def test_every_match_row_gets_the_event_id_of_its_match(world):
    report = world.build()
    mapping = _mapping(world)
    assert list(mapping.columns) == br.MAPPING_COLUMNS
    truth = pd.read_parquet(world.matches)
    assert list(mapping["match_id"]) == list(truth["match_id"])  # one row per match row, same order
    by_id = dict(zip(mapping["match_id"], mapping["sofascore_id"], strict=True))
    assert by_id["2024-11-10_Genoa_Fiorentina"] == str(CLONE["event_id"])
    assert by_id["2025-11-09_Genoa_Fiorentina"] == str(OLD["event_id"])
    # the 2026-27 match had no row: the build appended it, and the mapping holds it the same run
    appended = truth[truth["season"] == NEW["season"]]["match_id"].tolist()
    assert len(appended) == 1 and by_id[appended[0]] == str(NEW["event_id"])
    # a match of the importer's that the archive does not hold has a row and no event id
    assert by_id["2025-11-08_Torino_Udinese"] is None
    assert mapping["sofascore_id"].dropna().map(type).eq(str).all()
    assert set(mapping["league"]) == {"serie_a"}
    assert report["id_mapping"] == {"rows": 4, "with_event_id": 3, "finished_without_row": 0}
    # every table's rows find their canonical match through it
    for name in ("players", "team_stats", "incidents", "shots", "lineups"):
        ids = set(world.frames()[name]["match_id"].astype(str))
        assert ids <= set(mapping["sofascore_id"].dropna()), name


def test_the_two_feeds_dating_a_match_a_day_apart_is_still_one_match(world):
    """football-data.co.uk has Roma v Inter on 2012-02-04, ESPN on the 5th."""
    truth = pd.read_parquet(world.matches)
    pos = truth.index[truth["match_id"] == "2025-11-09_Genoa_Fiorentina"][0]
    truth.at[pos, "match_id"] = "2025-11-08_Genoa_Fiorentina"
    truth.at[pos, "match_date"] = pd.Timestamp("2025-11-08")
    truth.to_parquet(world.matches)

    world.build()
    by_id = dict(zip(_mapping(world)["match_id"], _mapping(world)["sofascore_id"], strict=True))
    assert by_id["2025-11-08_Genoa_Fiorentina"] == str(OLD["event_id"])
    assert "2025-11-09_Genoa_Fiorentina" not in by_id  # and no second row under ESPN's date


def test_an_unchanged_mapping_is_not_rewritten_and_a_stale_one_is_replaced(world):
    world.build()
    stamp = br.MAPPING_PATH.stat().st_mtime_ns
    good = _mapping(world)
    world.build()
    assert br.MAPPING_PATH.stat().st_mtime_ns == stamp

    # the file as the retired weekly script left it: built before the archive reached back,
    # most matches without an event id, two columns nobody fills any more
    stale = good.copy()
    stale.loc[stale["season"] != NEW["season"], "sofascore_id"] = None
    stale["fbref_hash"] = None
    stale["understat_id"] = None
    stale.to_parquet(br.MAPPING_PATH)
    report = world.build()
    assert report["parsed_now"] == 0  # nothing new in the archive: the mapping is rebuilt regardless
    pd.testing.assert_frame_equal(_mapping(world), good)


def test_a_finished_match_with_no_row_to_carry_its_event_id_is_counted(world):
    truth = pd.read_parquet(world.matches)
    truth = truth[truth["match_id"] != "2024-11-10_Genoa_Fiorentina"]
    truth.to_parquet(world.matches)
    calendar = br.load_calendar(world.root)
    # straight on the function: a build would append the missing row first
    report = br.write_match_id_mapping(calendar)
    assert report == {"rows": 2, "with_event_id": 1, "finished_without_row": 2}  # the 2024-25 and 2026-27 matches


def test_no_match_table_writes_no_mapping(world, tmp_path):
    report = br.write_match_id_mapping(br.load_calendar(world.root), matches_path=tmp_path / "absent.parquet")
    assert report == {"rows": 0, "with_event_id": 0, "finished_without_row": 0}
    assert not br.MAPPING_PATH.exists()


def test_every_row_carries_the_round_the_calendar_gives_its_match(world):
    """The summary does not name the round (the parser writes None, pinned in test_espn_record.py)."""
    world.build()
    frames = world.frames()
    week = frames["index"].set_index("event_id")["matchweek"]
    stamped = [name for name in br.TABLES if "round" in frames[name].columns]
    assert {"players", "team_stats"} <= set(stamped)  # the tables whose rows start from match.base()
    for name in stamped:
        frame = frames[name]
        assert frame["round"].notna().all(), name
        assert (frame["round"].astype(int) == frame["match_id"].astype(int).map(week).astype(int)).all(), name


def test_the_player_directory_has_one_row_per_squad_member_and_his_profile_when_there_is_one(world):
    report = world.build()
    frames = world.frames()
    lineups, players = frames["lineups"], frames["players"]
    directory = pd.read_parquet(br.PLAYER_DIR_PATH)
    assert len(directory) == lineups["player_id"].nunique() == report["players_known"] > 60
    assert directory["player_id"].is_unique and list(directory["player_id"]) == sorted(directory["player_id"])
    # no profile on disk yet: every row says so, and nothing is made up
    assert report["players_with_profile"] == 0 and not directory["has_profile"].any()
    assert directory[["date_of_birth", "height_cm", "weight_kg", "citizenship"]].isna().all().all()

    # what the record holds of a man is the player table's own sums
    by_id = directory.set_index("player_id")
    twice = players.groupby("player_id")["match_id"].nunique()
    one = int(twice[twice == 2].index[0])  # the old specimen is archived under two seasons
    own = players[players["player_id"] == one]
    assert by_id.loc[one, "appearances"] == 2 and by_id.loc[one, "squads"] == 2 and by_id.loc[one, "clubs"] == 1
    assert by_id.loc[one, "minutes"] == own["minutes"].sum() and by_id.loc[one, "goals"] == own["goals"].sum()
    assert by_id.loc[one, "starts"] == own["is_starter"].sum()
    assert by_id.loc[one, "first_date"] == CLONE["date"] and by_id.loc[one, "last_date"] == OLD["date"]
    assert by_id.loc[one, "last_team"] == own["team"].iloc[0]
    # a man named in the squad who never came on is in the directory without a career
    unused = sorted(set(lineups["player_id"]) - set(players["player_id"]))
    assert unused and by_id.loc[unused, "appearances"].isna().all()

    two, three = (int(p) for p in by_id.index[by_id.index != one][:2])
    ea.write_gz(
        ea.athlete_path(one, world.root),
        {
            "dateOfBirth": "1988-12-17T08:00Z",
            "height": 72.0,  # inches
            "weight": 174.0,  # pounds
            "citizenship": "Switzerland",
            "position": {"abbreviation": "G"},
        },
    )
    ea.write_gz(ea.athlete_path(two, world.root), {"_archive": {"missing": True}})  # ESPN has no such player
    ea.write_gz(ea.athlete_path(three, world.root), {"height": 0, "weight": 0, "citizenship": ""})

    again = world.build()
    assert again["parsed_now"] == 0  # nothing new to parse, and the directory is rebuilt all the same
    assert again["players_known"] == report["players_known"] and again["players_with_profile"] == 2
    by_id = pd.read_parquet(br.PLAYER_DIR_PATH).set_index("player_id")
    row = by_id.loc[one]
    assert row["has_profile"] and row["date_of_birth"] == "1988-12-17" and row["citizenship"] == "Switzerland"
    assert row["height_cm"] == 182.9 and row["weight_kg"] == 78.9
    assert row["listed_position"] == er.position_group("G") == "G"
    assert not by_id.loc[two, "has_profile"] and pd.isna(by_id.loc[two, "date_of_birth"])
    # ESPN writes 0 for "not recorded": no height, not a player 0 cm tall
    assert by_id.loc[three, "has_profile"] and pd.isna(by_id.loc[three, "height_cm"])
    assert pd.isna(by_id.loc[three, "weight_kg"]) and pd.isna(by_id.loc[three, "citizenship"])
    assert by_id["has_profile"].sum() == 2


_CALENDAR_STATES = {
    "post": {"completed": True, "state": "post", "name": "STATUS_FULL_TIME"},
    "pre": {"completed": False, "state": "pre", "name": "STATUS_SCHEDULED"},
    "in": {"completed": False, "state": "in", "name": "STATUS_SECOND_HALF"},
    "postponed": {"completed": False, "state": "post", "name": "STATUS_POSTPONED"},
    "tbd": {"completed": False, "state": "pre", "name": "STATUS_CANCELED"},
}


def _cup_event(event_id: int, when: str, home: str, away: str, slug: str, state: str = "post") -> dict:
    event = _event(event_id, when, home, away)
    event["league"] = {"slug": slug}
    event["competitions"][0]["status"] = {"type": dict(_CALENDAR_STATES[state])}
    return event


def test_cup_and_european_matches_are_listed_once_with_the_date_in_italy(world, tmp_path):
    season = "2025-2026"
    champions = _cup_event(501, "2025-10-21T22:30Z", "Internazionale", "Real Madrid", "uefa.champions")
    derby = _cup_event(502, "2025-12-03T20:00Z", "Internazionale", "AC Milan", "ita.coppa_italia")
    super_cup = _cup_event(506, "2025-01-06T19:00Z", "AC Milan", "Internazionale", "ita.super_cup")
    inter = [
        champions,
        derby,
        super_cup,
        _cup_event(503, "2025-11-02T14:00Z", "Internazionale", "Genoa", "ita.1"),  # the league is the frame itself
        _cup_event(504, "2025-07-20T17:00Z", "Internazionale", "Monaco", "club.friendly"),
        _cup_event(505, "2026-02-18T20:00Z", "Internazionale", "Arsenal", "uefa.champions", state="pre"),
        _cup_event(507, "2026-01-28T20:00Z", "Internazionale", "Benfica", "uefa.champions", state="postponed"),
        _cup_event(508, "2026-02-04T20:00Z", "Internazionale", "Lazio", "ita.coppa_italia", state="tbd"),
    ]
    listed = "2025-12-04T08:00:00+00:00"
    ea.write_gz(
        ea.schedule_path(season, "110", world.root),
        {"team": {"id": "110", "displayName": "Internazionale"}, "events": inter, "_archive": {"fetched_at": listed}},
    )
    # the tie again, in the other club's file, listed before it was played: the played copy is the row
    stale_derby = _cup_event(502, "2025-12-03T20:00Z", "Internazionale", "AC Milan", "ita.coppa_italia", state="pre")
    ea.write_gz(ea.schedule_path(season, "103", world.root), {"events": [stale_derby, super_cup]})
    unreadable = ea.schedule_path(season, "999", world.root)
    unreadable.write_bytes(b"not gzip")

    rows = br.cup_matches(world.root)
    assert set(rows) == {"european", "coppa"}
    assert rows["european"] == [
        {
            "event_id": "501",
            "date": "2025-10-22",  # 22:30 UTC is half past midnight in Italy
            "home_team": "Inter",
            "away_team": "Real Madrid",
            "competition": "uefa.champions",
            "season": season,
            "played": True,
            "source": "espn",
        },
        {   # still to play: the fixture row served the week before is trained with this night in it
            "event_id": "505",
            "date": "2026-02-18",
            "home_team": "Inter",
            "away_team": "Arsenal",
            "competition": "uefa.champions",
            "season": season,
            "played": False,
            "source": "espn",
        },
    ]  # the postponed night is not a match of its day
    assert [(r["event_id"], r["date"], r["competition"], r["played"]) for r in rows["coppa"]] == [
        ("506", "2025-01-06", "ita.super_cup", True),
        ("502", "2025-12-03", "ita.coppa_italia", True),
    ]  # by date, each tie once, and not the cancelled one
    assert (rows["coppa"][1]["home_team"], rows["coppa"][1]["away_team"]) == ("Inter", "Milan")

    assert not br.EUROPEAN_PATH.exists() and not br.COPPA_PATH.exists()
    assert br.write_cup_matches(world.root) == {"european": 2, "coppa": 2}
    assert json.loads(br.EUROPEAN_PATH.read_text()) == rows["european"]
    assert json.loads(br.COPPA_PATH.read_text()) == rows["coppa"]
    # ... and which club's calendar they were read from: a club with no cup row
    # either played none or has no calendar on file, and only this list says which.
    # Milan's file names no club (its matches carry other ids): not counted as on file.
    assert br.calendar_coverage(world.root) == {season: {"Inter": listed}}
    assert json.loads(br.CALENDARS_PATH.read_text()) == {"seasons": {season: {"Inter": listed}}}
    # the build writes them too, and reports the counts
    assert world.build()["cup_matches"] == {"european": 2, "coppa": 2}

    # The served fixture rows are built again when a cup file is newer than
    # they are: the same matches written again leave the file as it was ...
    import os

    long_ago = 1_600_000_000
    for path in (br.EUROPEAN_PATH, br.COPPA_PATH):
        os.utime(path, (long_ago, long_ago))
    br.write_cup_matches(world.root)
    assert br.EUROPEAN_PATH.stat().st_mtime == long_ago and br.COPPA_PATH.stat().st_mtime == long_ago
    # ... and a night that has since been played rewrites its file, not the other
    inter[5] = _cup_event(505, "2026-02-18T20:00Z", "Internazionale", "Arsenal", "uefa.champions")
    ea.write_gz(
        ea.schedule_path(season, "110", world.root),
        {"team": {"id": "110", "displayName": "Internazionale"}, "events": inter, "_archive": {"fetched_at": listed}},
    )
    br.write_cup_matches(world.root)
    assert br.EUROPEAN_PATH.stat().st_mtime > long_ago and br.COPPA_PATH.stat().st_mtime == long_ago
    rows = br.cup_matches(world.root)
    assert [r["played"] for r in rows["european"]] == [True, True]

    # an archive with no calendars is "nothing fetched yet", not "no cup matches": the files stay
    empty = tmp_path / "an-archive-without-schedules"
    assert br.cup_matches(empty) == {"european": [], "coppa": []}
    assert br.write_cup_matches(empty) == {"european": 0, "coppa": 0}
    assert json.loads(br.EUROPEAN_PATH.read_text()) == rows["european"]
    assert json.loads(br.COPPA_PATH.read_text()) == rows["coppa"]
    assert json.loads(br.CALENDARS_PATH.read_text()) == {"seasons": {season: {"Inter": listed}}}


def test_a_clubs_matches_are_every_competition_played_and_to_play_and_no_friendly(world):
    season = "2025-2026"
    listed = "2025-12-04T08:00:00+00:00"
    events = [
        _cup_event(503, "2025-11-02T14:00Z", "Internazionale", "Genoa", "ita.1"),
        _cup_event(501, "2025-10-21T22:30Z", "Internazionale", "Real Madrid", "uefa.champions"),
        _cup_event(502, "2025-12-03T20:00Z", "Internazionale", "AC Milan", "ita.coppa_italia"),
        _cup_event(504, "2025-07-20T17:00Z", "Internazionale", "Monaco", "club.friendly"),
        _cup_event(505, "2026-02-18T20:00Z", "Internazionale", "Arsenal", "uefa.champions", state="pre"),
        _cup_event(506, "2026-01-11T14:00Z", "Internazionale", "Lecce", "ita.1", state="postponed"),
    ]
    events[1]["league"]["shortName"] = "UEFA Champions League"
    ea.write_gz(
        ea.schedule_path(season, "110", world.root),
        {"team": {"id": "110", "displayName": "Internazionale"}, "events": events, "_archive": {"fetched_at": listed}},
    )
    # another season's calendar of the same club is not this season's matches
    ea.write_gz(
        ea.schedule_path("2024-2025", "110", world.root),
        {"team": {"id": "110", "displayName": "Internazionale"},
         "events": [_cup_event(401, "2025-05-25T18:45Z", "Como", "Internazionale", "ita.1")]},
    )

    matches = br.club_matches(season, world.root)
    assert set(matches) == {"Inter"}
    assert matches["Inter"]["listed"] == listed
    stamp = lambda when: pd.Timestamp(when).timestamp()  # noqa: E731
    assert matches["Inter"]["matches"] == [  # oldest first; no friendly, no postponed match
        {"ts": stamp("2025-10-21T22:30Z"), "competition": "UEFA Champions League", "played": True},
        {"ts": stamp("2025-11-02T14:00Z"), "competition": "ita.1", "played": True},
        {"ts": stamp("2025-12-03T20:00Z"), "competition": "ita.coppa_italia", "played": True},
        {"ts": stamp("2026-02-18T20:00Z"), "competition": "uefa.champions", "played": False},
    ]
    assert br.club_matches("2019-2020", world.root) == {}



def test_a_calendar_with_no_team_of_its_own_is_named_by_the_side_that_carries_its_id(world):
    """ESPN's payload names the club; a file without that block is still the
    calendar of the side whose id is the file's."""
    event = _cup_event(601, "2025-10-21T19:00Z", "Internazionale", "Real Madrid", "uefa.champions")
    event["competitions"][0]["competitors"][0]["team"]["id"] = "110"
    ea.write_gz(ea.schedule_path("2025-2026", "110", world.root), {"events": [event]})
    assert br.calendar_coverage(world.root) == {"2025-2026": {"Inter": None}}


def test_a_match_under_a_club_name_nobody_knows_is_not_added_to_the_ground_truth(world):
    """ESPN's "Chievo Verona" once added 27 fixtures next to the importer's "Chievo" rows."""
    world.build()
    before = pd.read_parquet(world.matches)
    index = world.frames()["index"]
    known = index[index["event_id"] == int(NEW["event_id"])].copy()
    known[["home_team", "away_team"]] = ["Lazio", "Sassuolo"]  # a pairing the file has no row for
    stranger = known.copy()
    stranger["home_team"] = "Atletico Nessuno"
    assert "Atletico Nessuno" not in set(br.TEAM_NAME_MAP.values()) and "Lazio" in set(br.TEAM_NAME_MAP.values())

    report = br.update_matches(pd.concat([known, stranger], ignore_index=True), shots_ready=True)
    assert report["new_rows"] == 1 and report["unmatched"] == 1
    assert report["unknown_teams"] == ["Atletico Nessuno"]
    after = pd.read_parquet(world.matches)
    assert len(after) == len(before) + 1
    added = after[~after["match_id"].isin(before["match_id"])]
    assert list(added["match_id"]) == ["2026-10-27_Lazio_Sassuolo"]
    assert "Atletico Nessuno" not in set(after["home_team"])
    # a run with nothing unknown says nothing about unknown clubs
    clean = br.update_matches(known, shots_ready=True)
    assert clean["unmatched"] == 0 and "unknown_teams" not in clean and clean["new_rows"] == 0


class _Recorder:
    """Stands in for the three downloads ``refresh`` makes, in the order it makes them."""

    def __init__(self, monkeypatch, fail_at: str | None = None, profiles: int = 0, on_athletes=None) -> None:
        self.calls: list[tuple] = []
        self.fail_at, self.profiles, self.on_athletes = fail_at, profiles, on_athletes
        monkeypatch.setattr(ea, "archive_season", self._season)
        monkeypatch.setattr(ea, "archive_schedules", self._schedules)
        monkeypatch.setattr(ea, "archive_athletes", self._athletes)

    def _maybe_fail(self, step: str) -> None:
        if self.fail_at == step:
            raise ea.EspnRefused("HTTP 403")

    def _season(self, client, season, root=None):
        self.calls.append(("season", client, season, root))
        self._maybe_fail("season")
        return {"summaries_fetched": 0}

    def _schedules(self, client, seasons, root=None):
        self.calls.append(("schedules", client, tuple(seasons), root))
        self._maybe_fail("schedules")
        return {"fetched": 0}

    def _athletes(self, client, ids, root=None):
        self.calls.append(("athletes", client, tuple(ids), root))
        self._maybe_fail("athletes")
        if self.on_athletes:
            self.on_athletes(ids)
        return {"players": len(ids), "fetched": self.profiles, "missing": 0}


def _count_builds(monkeypatch) -> list[dict]:
    real, seen = br.build, []

    def counted(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(br, "build", counted)
    return seen


def test_the_daily_refresh_fetches_then_builds_then_profiles_the_players_it_saw(world, monkeypatch):
    builds = _count_builds(monkeypatch)
    recorder = _Recorder(monkeypatch)
    out = br.refresh(season=NEW["season"], root=world.root, client="the client")
    assert out["source"] == "espn" and out["season"] == NEW["season"] and out["fetch_error"] is None
    assert [call[0] for call in recorder.calls] == ["season", "schedules", "athletes"]
    assert recorder.calls[0] == ("season", "the client", NEW["season"], world.root)
    assert recorder.calls[1] == ("schedules", "the client", (NEW["season"],), world.root)
    # the players asked for are the ones the build just wrote into the line-up table
    squad = sorted(int(p) for p in pd.read_parquet(world.tables["lineups"])["player_id"].unique())
    assert recorder.calls[2] == ("athletes", "the client", tuple(squad), world.root) and len(squad) > 60
    assert out["new_matches"] == 3 and out["matches_added"] == 1 and out["record"]["parsed_now"] == 3
    # the cells written into rows that were already there: what the frame is behind by, new match or not
    assert out["cells_changed"] == out["record"]["matches_parquet"]["filled_cells"] > 40
    assert len(builds) == 1  # no new profile: nothing to re-read


def test_a_new_player_s_profile_reaches_the_directory_in_the_same_refresh(world, monkeypatch):
    builds = _count_builds(monkeypatch)

    def _save_one(ids) -> None:
        ea.write_gz(ea.athlete_path(ids[0], world.root), {"dateOfBirth": "1999-05-05T07:00Z", "height": 70.0})

    _Recorder(monkeypatch, profiles=1, on_athletes=_save_one)
    out = br.refresh(season=NEW["season"], root=world.root, client="the client")
    assert len(builds) == 2 and out["record"]["parsed_now"] == 0  # the second build is a re-read
    assert out["new_matches"] == 3  # and the count of new matches is the first build's
    directory = pd.read_parquet(br.PLAYER_DIR_PATH)
    assert out["record"]["players_with_profile"] == 1 and directory["has_profile"].sum() == 1
    assert directory.loc[directory["has_profile"], "date_of_birth"].iloc[0] == "1999-05-05"


@pytest.mark.parametrize("step", ["season", "schedules", "athletes"])
def test_a_refusal_stops_the_fetch_and_never_the_build(world, monkeypatch, step):
    builds = _count_builds(monkeypatch)
    recorder = _Recorder(monkeypatch, fail_at=step, profiles=1)
    out = br.refresh(season=NEW["season"], root=world.root, client="the client")
    assert out["fetch_error"] == "EspnRefused: HTTP 403"
    # what is on disk was parsed all the same
    assert len(builds) == 1 and out["record"]["parsed_now"] == 3 and out["new_matches"] == 3
    assert len(world.frames()["index"]) == 3
    # and ESPN was not asked for anything else after it said no
    asked = [call[0] for call in recorder.calls]
    assert asked == ["season", "schedules", "athletes"][: asked.index(step) + 1]


def test_main_refresh_fails_when_the_fetch_did_and_succeeds_when_it_did_not(world, monkeypatch):
    monkeypatch.setattr("sys.argv", ["build_espn_record", "--refresh"])
    monkeypatch.setattr(br, "build", lambda **kwargs: pytest.fail("--refresh must go through refresh()"))
    monkeypatch.setattr(br, "refresh", lambda: {"record": {"seasons": 3}, "fetch_error": None})
    assert br.main() == 0
    monkeypatch.setattr(br, "refresh", lambda: {"record": {"seasons": 3}, "fetch_error": "EspnRefused: HTTP 403"})
    assert br.main() == 1
    monkeypatch.setattr(br, "refresh", lambda: {"record": {}, "fetch_error": None})
    assert br.main() == 1


# ---------------------------------------------------------------------------
# the team sheets outside the league
# ---------------------------------------------------------------------------


def _cup_summary(event_id: int, slug: str = "uefa.champions") -> dict:
    """The 2026-27 specimen filed as a match outside the league."""
    summary = _fixture_summary(NEW)
    summary["header"]["id"] = str(event_id)
    summary["_archive"] = {"season": NEW["season"], "event_id": str(event_id), "slug": slug}
    return summary


def test_a_match_outside_the_league_is_a_sheet_per_side_with_the_minutes_each_man_played():
    rows = pd.DataFrame(br.cup_lineup_rows(_cup_summary(9001)))
    league = _parsed(NEW)
    assert set(rows["match_id"]) == {9001} and set(rows["competition"]) == {"uefa.champions"}
    assert rows["team"].nunique() == 2 and set(rows["season"]) == {NEW["season"]}
    for _team, side in rows.groupby("team"):
        assert (side["role"] == "starter").sum() == 11
        assert side["is_home"].nunique() == 1 and side["opponent"].nunique() == 1
        assert side["player_id"].is_unique
    # the same men, roles and minutes the league parser reads from the same summary
    sheet = pd.DataFrame(league["lineups"])
    assert sorted(rows["player_id"]) == sorted(sheet["player_id"])
    played = pd.DataFrame(league["players"]).set_index("player_id")["minutes"]
    on = rows[rows["player_id"].isin(played.index)].set_index("player_id")["minutes"]
    assert (on == played.reindex(on.index)).all()
    # a man named on the bench who never came on played 0 minutes, not "unknown"
    unused = rows[~rows["player_id"].isin(played.index)]
    assert len(unused) and (unused["role"] == "sub").all() and (unused["minutes"] == 0).all()


def test_a_side_listed_with_fewer_than_eleven_starters_has_no_sheet():
    summary = _cup_summary(9002)
    home = next(r for r in summary["rosters"] if r["homeAway"] == "home")
    dropped = 0
    for man in home["roster"]:
        if man.get("starter") and dropped < 2:
            man["starter"] = False
            man["subbedIn"] = False
            dropped += 1
    rows = pd.DataFrame(br.cup_lineup_rows(summary))
    assert rows["team"].nunique() == 1 and (rows["is_home"] == False).all()  # noqa: E712
    # a summary that names no two sides, or no date, is nobody's sheet
    assert br.cup_lineup_rows({"header": {"id": "1", "competitions": [{"date": "not a date"}]}}) == []
    assert br.cup_lineup_rows({}) == []


def test_the_cup_table_parses_a_summary_once_and_replaces_its_rows_when_the_file_changes(world):
    out = br.CUP_LINEUPS_PATH
    ea.write_gz(ea.cup_summary_path(NEW["season"], "9001", world.root), _cup_summary(9001))
    empty = _cup_summary(9003, "club.friendly")
    empty["rosters"] = []
    ea.write_gz(ea.cup_summary_path(NEW["season"], "9003", world.root), empty)

    first = br.write_cup_lineups(world.root)
    assert first["summaries"] == 2 and first["parsed_now"] == 2 and first["no_sheet"] == 1
    table = pd.read_parquet(out)
    assert list(table.columns) == br.CUP_LINEUP_COLUMNS
    assert first["rows"] == int(table["player_id"].notna().sum()) > 22
    assert table.loc[table["match_id"] == 9003, "player_id"].isna().all()  # the marker of a summary with no sheet

    stamp = out.stat().st_mtime_ns
    second = br.write_cup_lineups(world.root)
    assert second["parsed_now"] == 0 and second["rows"] == first["rows"] and out.stat().st_mtime_ns == stamp

    # the feed corrects the sheet: the file is rewritten, its rows are replaced, not added
    corrected = _cup_summary(9001)
    away = next(r for r in corrected["rosters"] if r["homeAway"] == "away")
    away["roster"] = [man for man in away["roster"] if man.get("starter")]
    path = ea.cup_summary_path(NEW["season"], "9001", world.root)
    ea.write_gz(path, corrected)
    later = out.stat().st_mtime + 5
    os.utime(path, (later, later))
    third = br.write_cup_lineups(world.root)
    assert third["parsed_now"] == 1
    again = pd.read_parquet(out)
    assert len(again[again["match_id"] == 9001]) == len(table[table["match_id"] == 9001]) - (
        len(table[(table["match_id"] == 9001) & (table["is_home"] == False) & (table["role"] == "sub")])  # noqa: E712
    )
    assert again.groupby(["match_id", "team"])["player_id"].apply(lambda s: s.dropna().is_unique).all()


def test_the_build_writes_the_cup_sheets_and_a_full_build_parses_every_one_again(world):
    ea.write_gz(ea.cup_summary_path(NEW["season"], "9001", world.root), _cup_summary(9001))
    report = world.build()
    assert report["cup_lineups"]["parsed_now"] == 1 and br.CUP_LINEUPS_PATH.exists()
    assert world.build()["cup_lineups"]["parsed_now"] == 0
    assert world.build(full=True)["cup_lineups"]["parsed_now"] == 1
