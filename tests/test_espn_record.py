"""The ESPN match record parser, against two real archived matches.

Specimens (``tests/fixtures/espn/README.md`` says how they were cut):

* ``old`` — Genoa 2-2 Fiorentina, 2025-11-09 (event 736891): coordinates in the
  0-1 encoding, header goal, penalty scored, penalty saved, yellow cards, eight
  substitutions, referee in the pre-2026 officials shape.
* ``new`` — Sassuolo 2-6 Lazio, 2026-10-27 (event 401874980): coordinates in
  the 0-100 encoding, an own goal, a straight red at 31', half-time
  substitutions, two saved penalties, no officials listed.

Every number pinned here was read off the payloads, not off the parser: the
final score and half-time score from the header, the shot totals from the
boxscore, the minutes from the substitution and card events.

The last four tests pin defects measured on the whole archive on 2026-12-04
and fixed the same day; each docstring says what was counted.
"""

from __future__ import annotations

import copy
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scraper.espn_archive import read_gz
from scripts.data import espn_record as er
from scripts.data import live_espn as le

FIXTURES = Path(__file__).parent / "fixtures" / "espn"

SPECIMENS = {
    "old": {
        "season": "2025-2026",
        "event_id": 736891,
        "day": "20251109",
        "home": "Genoa",
        "away": "Fiorentina",
        "home_espn_id": "3263",
        "away_espn_id": "109",
        "kickoff": datetime(2025, 11, 9, 14, 0, tzinfo=UTC),
        "date": "2025-11-09",
        "score": (2, 2),
        "half_time": (1, 1),
        "own_goals_for": (0, 0),  # own goals CREDITED to (home, away)
        "box_shots": (10, 7),  # one of Genoa's ten is a line ESPN attached no play to
        "venue": "Stadio Luigi Ferraris",
        "city": "Genova",
        "attendance": 31449,
        "referee": "Marco Guida",
        "formations": ("3-5-2", "3-5-2"),
        "penalties": 2,
    },
    "new": {
        "season": "2026-2027",
        "event_id": 401874980,
        "day": "20261027",
        "home": "Sassuolo",
        "away": "Lazio",
        "home_espn_id": "3997",
        "away_espn_id": "112",
        "kickoff": datetime(2026, 10, 27, 17, 30, tzinfo=UTC),
        "date": "2026-10-27",
        "score": (2, 6),
        "half_time": (2, 4),
        "own_goals_for": (1, 0),
        "box_shots": (9, 16),
        "venue": "Mapei Stadium",
        "city": "Reggio Emilia",
        "attendance": None,  # ESPN wrote 0
        "referee": None,  # gameInfo has no officials
        "formations": ("4-2-3-1", "4-3-3"),
        "penalties": 2,
    },
}


def _load(key: str) -> tuple[dict, er.EspnMatch]:
    spec = SPECIMENS[key]
    summary = read_gz(FIXTURES / f"archive_summary_{spec['season']}_{spec['event_id']}.json.gz")
    board = read_gz(FIXTURES / f"archive_scoreboard_{spec['season']}_{spec['day']}.json.gz")
    match = er.match_from_event(board["events"][0], str(spec["season"]))
    assert match is not None
    return summary, match


@pytest.fixture(scope="module")
def specimens() -> dict[str, tuple[dict, er.EspnMatch, dict]]:
    out = {}
    for key in SPECIMENS:
        summary, match = _load(key)
        out[key] = (summary, match, er.parse_summary(summary, match))
    return out


BOTH = pytest.mark.parametrize("key", ["old", "new"])


def _side(rows: list[dict], is_home: bool) -> list[dict]:
    return [r for r in rows if r["is_home"] is is_home]


# ---------------------------------------------------------------------------
# coordinates
# ---------------------------------------------------------------------------


def test_the_penalty_spot_is_the_same_point_in_both_encodings():
    assert er.shot_xy(0.23, 0.5) == pytest.approx((11.5, 50.0))
    assert er.shot_xy(88.5, 50.0) == pytest.approx((11.5, 50.0))


@pytest.mark.parametrize(
    ("x", "y"),
    [(0, 0), (0.0, 0.0), ("0", "0"), (None, None), (None, 50.0), (88.5, None), ("", ""), ("n/a", 3)],
)
def test_no_position_is_none_never_the_corner_flag(x, y):
    assert er.shot_xy(x, y) == (None, None)


def test_shot_x_is_the_distance_from_the_attacked_goal_line_in_both_encodings():
    # new: raw Opta, x grows toward the attacked goal
    near, far = er.shot_xy(96.0, 50.0), er.shot_xy(70.0, 50.0)
    assert near[0] == pytest.approx(4.0) and far[0] == pytest.approx(30.0)
    # old: x is already a distance, over HALF the pitch
    near_old, far_old = er.shot_xy(0.08, 0.5), er.shot_xy(0.60, 0.5)
    assert near_old[0] == pytest.approx(4.0) and far_old[0] == pytest.approx(30.0)
    # the edge of the penalty area sits at 17 in the shot tables
    assert er.shot_xy(83.0, 50.0)[0] == pytest.approx(17.0)
    assert er.shot_xy(0.34, 0.5)[0] == pytest.approx(17.0)


def test_shot_y_runs_across_the_pitch_and_the_old_encoding_is_mirrored():
    # "the left side of the box" has a median y of 68 (new) and 0.32 (old)
    assert er.shot_xy(88.0, 68.0)[1] == pytest.approx(68.0)
    assert er.shot_xy(0.24, 0.32)[1] == pytest.approx(68.0)
    # the centre line stays the centre line
    assert er.shot_xy(80.0, 50.0)[1] == pytest.approx(50.0)
    assert er.shot_xy(0.4, 0.5)[1] == pytest.approx(50.0)
    # only 0 / 0 means "no position": one zero coordinate is still a place
    assert er.shot_xy(0.0, 0.5) == pytest.approx((0.0, 50.0))


@BOTH
def test_coordinates_agree_with_the_zone_the_commentary_names(specimens, key):
    """The scale and the mirror, checked on real shots against ESPN's own words."""
    shots = specimens[key][2]["shots"]
    # every play ESPN attached carries a position; the one line with no play behind it has none to give
    nowhere = [s for s in shots if s["shot_x"] is None]
    assert [s["player_name"] for s in nowhere] == (["Patrizio Masini"] if key == "old" else [])
    assert all(s["shot_y"] is None and s["distance"] is None and s["angle"] is None for s in nowhere)
    assert all(s["zone"] == "the centre of the box" for s in nowhere)  # the wording still says where he stood
    located = [s for s in shots if s["shot_x"] is not None]
    assert len(located) == len(shots) - len(nowhere)
    lefts = [s for s in located if s["zone"] and "left" in s["zone"]]
    rights = [s for s in located if s["zone"] and "right" in s["zone"]]
    centre_box = [s for s in located if s["zone"] == "the centre of the box"]
    outside = [s for s in located if s["zone"] == "outside the box"]
    assert lefts and rights and len(centre_box) >= 5 and len(outside) >= 3
    assert all(s["shot_y"] > 50.0 for s in lefts)
    assert all(s["shot_y"] < 50.0 for s in rights)
    assert all(s["shot_x"] <= 17.0 for s in centre_box)
    assert all(s["shot_x"] > 17.0 for s in outside)
    assert all(0.0 < s["shot_x"] < 50.0 and 0.0 < s["shot_y"] < 100.0 for s in located)


@BOTH
def test_every_penalty_is_taken_from_the_spot(specimens, key):
    pens = [s for s in specimens[key][2]["shots"] if s["is_penalty"] == 1]
    assert len(pens) == SPECIMENS[key]["penalties"]
    for pen in pens:
        assert (pen["shot_x"], pen["shot_y"]) == pytest.approx((11.5, 50.0))
        assert pen["situation"] == "penalty" and pen["zone"] is None
        assert pen["distance"] == pytest.approx(11.5) and pen["angle"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# formation slot -> position group
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slot", "group"),
    [
        ("G", "G"),
        ("GK", "G"),
        ("CD", "D"),
        ("CD-L", "D"),
        ("CD-R", "D"),
        ("RCD", "D"),
        ("LB", "D"),
        ("RB", "D"),
        ("LWB", "D"),
        ("RWB", "D"),
        ("SW", "D"),
        ("AM", "M"),
        ("AM-L", "M"),
        ("CM", "M"),
        ("LCM", "M"),
        ("CM-R", "M"),
        ("DM", "M"),
        ("LM", "M"),
        ("RM", "M"),
        ("M", "M"),
        ("F", "F"),
        ("RCF", "F"),
        ("CF-L", "F"),
        ("LF", "F"),
        ("RF", "F"),
        ("LW", "F"),
        ("ST", "F"),
        ("SS", "F"),
        ("cf-r", "F"),
        # a substitute is "SUB" whatever he plays: None, and above all not "D" for the trailing B
        ("SUB", None),
        ("", None),
        (None, None),
        ("??", None),
    ],
)
def test_position_group(slot, group):
    assert er.position_group(slot) == group


@BOTH
def test_every_starter_has_a_group_and_every_substitute_none(specimens, key):
    lineups = specimens[key][2]["lineups"]
    starters = [r for r in lineups if r["role"] == "starter"]
    subs = [r for r in lineups if r["role"] == "sub"]
    assert len(starters) == 22 and len(subs) > 20
    assert all(r["position"] in ("G", "D", "M", "F") for r in starters)
    assert Counter(r["position"] for r in starters)["G"] == 2
    assert all(r["position"] is None and r["position_detail"] == "SUB" for r in subs)


# ---------------------------------------------------------------------------
# scoreboard event -> calendar entry
# ---------------------------------------------------------------------------


@BOTH
def test_match_from_event_reads_the_real_scoreboard(key):
    spec = SPECIMENS[key]
    _, match = _load(key)
    assert match.event_id == spec["event_id"] and match.season == spec["season"]
    assert match.kickoff == spec["kickoff"] and match.kickoff.tzinfo is not None
    assert (match.home_team, match.away_team) == (spec["home"], spec["away"])
    assert (match.home_espn_id, match.away_espn_id) == (spec["home_espn_id"], spec["away_espn_id"])
    assert (match.home_score, match.away_score) == spec["score"]
    assert match.status == "finished" and match.venue == spec["venue"]
    assert match.date == spec["date"]
    base = match.base()
    assert base["match_id"] == spec["event_id"] and base["date"] == spec["date"] and base["round"] is None


def _event(**over) -> dict:
    event = {
        "id": "9001",
        "date": "2026-01-10T19:45Z",
        "status": {"type": {"name": "STATUS_FULL_TIME", "state": "post", "completed": True}},
        "competitions": [
            {
                "venue": {"fullName": "San Siro"},
                "competitors": [
                    {"homeAway": "home", "score": "3", "team": {"id": "110", "displayName": "Internazionale"}},
                    {"homeAway": "away", "score": "1", "team": {"id": "103", "displayName": "AC Milan"}},
                ],
            }
        ],
    }
    event.update(over)
    return event


def test_match_from_event_normalises_names_and_keeps_ids_as_strings():
    match = er.match_from_event(_event(), "2025-2026")
    assert (match.home_team, match.away_team) == ("Inter", "Milan")
    assert (match.home_espn_id, match.away_espn_id) == ("110", "103")
    assert (match.home_score, match.away_score, match.status) == (3, 1, "finished")


@pytest.mark.parametrize(
    ("season", "league_match"),
    [
        ({"year": 2022, "slug": "relegation-playoff"}, False),  # Spezia - Verona, 2023-06-11
        ({"year": 2022, "slug": "Relegation-Play-Off "}, False),
        ({"year": 2022, "slug": "regular-season"}, True),
        ({"year": 2023, "slug": "2023-24-italian-serie-a"}, True),
        ({"year": 2025}, True),
        (None, True),
    ],
)
def test_a_play_off_filed_under_the_league_is_not_a_league_match(season, league_match):
    event = _event(season=season) if season is not None else _event()
    assert er.is_league_match(event) is league_match
    match = er.match_from_event(event, "2022-2023")
    # the same event is a fixture or nothing: only the slug decides
    assert (match is not None) is league_match
    if league_match:
        assert (match.home_team, match.away_team, match.event_id) == ("Inter", "Milan", 9001)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ({"name": "STATUS_FULL_TIME"}, "finished"),
        ({"name": "STATUS_FINAL_AET"}, "finished"),
        ({"name": "STATUS_SCHEDULED"}, "notstarted"),
        ({"name": "STATUS_DELAYED"}, "notstarted"),
        ({"name": "STATUS_POSTPONED"}, "postponed"),
        ({"name": "STATUS_SUSPENDED"}, "postponed"),
        ({"name": "STATUS_CANCELED"}, "canceled"),
        ({"name": "STATUS_ABANDONED"}, "canceled"),
        ({"name": "STATUS_SOMETHING_NEW", "completed": True}, "finished"),
        ({"name": "STATUS_FIRST_HALF", "state": "in"}, "inprogress"),
        ({"name": "STATUS_SOMETHING_NEW", "state": "pre"}, "notstarted"),
        ({}, "notstarted"),
    ],
)
def test_status_vocabulary(status, expected):
    match = er.match_from_event(_event(status={"type": status}), "2025-2026")
    assert match.status == expected
    # a score is a fact only once the match is over: a live 3-1 is not a result
    assert (match.home_score, match.away_score) == ((3, 1) if expected == "finished" else (None, None))


@pytest.mark.parametrize(
    "broken",
    [
        {"id": None},
        {"id": "not-a-number"},
        {"date": None},
        {"date": "next tuesday"},
        {"competitions": []},
        {"competitions": [{"competitors": [{"homeAway": "home", "team": {"displayName": "Inter"}}]}]},
    ],
)
def test_an_event_that_is_not_a_fixture_is_none(broken):
    assert er.match_from_event(_event(), "2025-2026") is not None  # the unbroken event parses
    assert er.match_from_event(_event(**broken), "2025-2026") is None


def test_the_match_date_is_the_calendar_date_in_italy():
    late = er.match_from_event(_event(date="2026-01-10T23:30Z"), "2025-2026")  # 00:30 in Rome
    evening = er.match_from_event(_event(date="2026-01-10T19:45Z"), "2025-2026")
    assert late.date == "2026-01-11" and evening.date == "2026-01-10"
    assert late.kickoff == datetime(2026, 1, 10, 23, 30, tzinfo=UTC)


def test_fixture_payload_is_the_sofascore_event_shape():
    finished = er.match_from_event(_event(), "2025-2026")
    payload = er.fixture_payload(finished, matchweek=20, half_time=(1, 0))
    assert payload["id"] == 9001 and payload["source"] == "espn"
    assert payload["homeTeam"] == {"name": "Inter", "id": "110"}
    assert payload["awayTeam"] == {"name": "Milan", "id": "103"}
    assert payload["startTimestamp"] == int(datetime(2026, 1, 10, 19, 45, tzinfo=UTC).timestamp())
    assert payload["status"] == {"type": "finished"} and payload["roundInfo"] == {"round": 20}
    assert payload["homeScore"] == {"current": 3, "period1": 1}
    assert payload["awayScore"] == {"current": 1, "period1": 0}

    unplayed = er.match_from_event(_event(status={"type": {"name": "STATUS_SCHEDULED"}}), "2025-2026")
    upcoming = er.fixture_payload(unplayed)
    assert upcoming["homeScore"] == {} and upcoming["awayScore"] == {}
    assert upcoming["status"] == {"type": "notstarted"} and upcoming["roundInfo"] == {"round": None}


# ---------------------------------------------------------------------------
# the real matches: goals
# ---------------------------------------------------------------------------


@BOTH
def test_goal_incidents_per_side_equal_the_final_score(specimens, key):
    goals = [r for r in specimens[key][2]["incidents"] if r["incident_type"] == "goal"]
    assert (len(_side(goals, True)), len(_side(goals, False))) == SPECIMENS[key]["score"]


@BOTH
def test_shot_goals_per_side_are_the_score_minus_the_own_goals_it_was_given(specimens, key):
    spec = SPECIMENS[key]
    shots = specimens[key][2]["shots"]
    home = sum(s["is_goal"] for s in _side(shots, True))
    away = sum(s["is_goal"] for s in _side(shots, False))
    assert (home, away) == (spec["score"][0] - spec["own_goals_for"][0], spec["score"][1] - spec["own_goals_for"][1])
    assert sum(s["shot_type"] == "goal" for s in shots) == home + away


def test_an_own_goal_is_credited_to_the_side_it_counts_for_and_is_not_a_shot(specimens):
    summary, match, parsed = specimens["new"]
    own = [r for r in parsed["incidents"] if r["goal_type"] == "ownGoal"]
    assert len(own) == 1
    row = own[0]
    # Josip Sutalo plays for Lazio (away); the goal counts for Sassuolo (home)
    assert row["player_name"] == "Josip Sutalo" and row["minute"] == 7
    assert row["is_home"] is True and row["incident_class"] == "ownGoal"
    scorer = next(p for p in parsed["players"] if p["player_name"] == "Josip Sutalo")
    assert scorer["is_home"] is False and scorer["team"] == "Lazio"
    assert scorer["own_goals"] == 1 and scorer["goals"] == 0
    assert row["player_id"] == str(scorer["player_id"])
    assert not [s for s in parsed["shots"] if s["player_name"] == "Josip Sutalo"]
    assert not [s for s in parsed["shots"] if s["minute"] == 7 and s["is_goal"] == 1]
    # the other specimen has none, so the count above is not an artefact of the parser
    assert not [r for r in specimens["old"][2]["incidents"] if r["goal_type"] == "ownGoal"]


@BOTH
def test_half_time_comes_from_the_header_and_agrees_with_the_goal_minutes(specimens, key):
    summary, _, parsed = specimens[key]
    assert er.half_time(summary) == SPECIMENS[key]["half_time"]
    first_half = [r for r in parsed["incidents"] if r["incident_type"] == "goal" and r["minute"] <= 45]
    assert (len(_side(first_half, True)), len(_side(first_half, False))) == SPECIMENS[key]["half_time"]


def test_half_time_is_none_without_linescores(specimens):
    summary = copy.deepcopy(specimens["old"][0])
    assert er.half_time(summary) == (1, 1)
    for side in summary["header"]["competitions"][0]["competitors"]:
        side.pop("linescores")
    assert er.half_time(summary) is None
    assert er.half_time({}) is None


def test_a_header_and_a_penalty_are_recognised(specimens):
    shots = specimens["old"][2]["shots"]
    header = next(s for s in shots if s["player_name"] == "Leo Østigard" and s["is_goal"] == 1)
    assert header["body_part"] == "head" and header["is_header"] == 1 and header["minute"] == 15
    assert header["is_home"] is True and header["from_cross"] == 1
    assert header["assist_player_name"] == "Aarón Martín" and header["assist_player_id"] == 242007
    scored = next(s for s in shots if s["is_penalty"] == 1 and s["is_goal"] == 1)
    assert scored["player_name"] == "Albert Gudmundsson" and scored["body_part"] == "right-foot"
    assert scored["is_home"] is False and scored["minute"] == 20 and scored["shot_type"] == "goal"
    saved = next(s for s in shots if s["is_penalty"] == 1 and s["is_goal"] == 0)
    assert saved["player_name"] == "Lorenzo Colombo" and saved["shot_type"] == "save" and saved["period"] == 2
    penalty_goal = next(r for r in specimens["old"][2]["incidents"] if r["goal_type"] == "penalty")
    assert penalty_goal["player_name"] == "Albert Gudmundsson" and penalty_goal["is_home"] is False


# ---------------------------------------------------------------------------
# the real matches: squads and minutes
# ---------------------------------------------------------------------------


@BOTH
def test_eleven_starters_a_side_and_the_whole_squad_in_the_lineups(specimens, key):
    summary, _, parsed = specimens[key]
    for is_home in (True, False):
        players = _side(parsed["players"], is_home)
        assert sum(p["is_starter"] for p in players) == 11
        squad = _side(parsed["lineups"], is_home)
        assert sum(r["role"] == "starter" for r in squad) == 11
        assert {p["player_id"] for p in players} <= {r["player_id"] for r in squad}
        assert len(players) < len(squad)  # unused substitutes are in the squad, not in the stats
    listed = sum(len(team["roster"]) for team in summary["rosters"])
    assert listed > 44 and len(parsed["lineups"]) == listed
    formations = {r["is_home"]: r["formation"] for r in parsed["lineups"]}
    assert (formations[True], formations[False]) == SPECIMENS[key]["formations"]


@BOTH
def test_minutes_follow_the_substitutions_and_the_cards(specimens, key):
    parsed = specimens[key][2]
    players = parsed["players"]
    assert all(isinstance(p["minutes"], int) and 1 <= p["minutes"] <= 90 for p in players)
    full_match = [p for p in players if p["is_starter"] and p["minutes"] == 90]
    came_on = [p for p in players if not p["is_starter"]]
    assert len(full_match) >= 10 and len(came_on) >= 8
    assert max(p["minutes"] for p in came_on) < 90

    by_id = {str(p["player_id"]): p for p in players}
    subs = [r for r in parsed["incidents"] if r["incident_type"] == "substitution"]
    assert len(subs) == len(came_on)
    for sub in subs:
        off, on = by_id[sub["player_id"]], by_id[sub["player_in_id"]]
        assert off["is_starter"] and not on["is_starter"] and off["is_home"] is on["is_home"] is sub["is_home"]
        assert off["minutes"] == sub["minute"] and on["minutes"] == 90 - sub["minute"]

    reds = [r for r in parsed["incidents"] if r["incident_type"] == "card" and r["card_type"] in ("red", "yellowRed")]
    for is_home in (True, False):
        lost = sum(90 - r["minute"] for r in _side(reds, is_home))
        assert sum(p["minutes"] for p in _side(players, is_home)) == 11 * 90 - lost


def test_a_sent_off_player_stops_at_his_card_and_half_time_changes_split_the_match(specimens):
    parsed = specimens["new"][2]
    by_name = {p["player_name"]: p for p in parsed["players"]}
    sent_off = by_name["Kristian Thorstvedt"]
    assert sent_off["is_starter"] and sent_off["minutes"] == 31 and sent_off["red_cards"] == 1
    assert sum(p["minutes"] for p in _side(parsed["players"], True)) == 990 - 59
    assert sum(p["minutes"] for p in _side(parsed["players"], False)) == 990
    # the 45' changes: 45 for the man off, 45 for the man on
    assert by_name["Kenneth Taylor"]["minutes"] == 45 and by_name["Fisayo Dele-Bashiru"]["minutes"] == 45
    assert by_name["Darryl Bakola"]["minutes"] == 45 and by_name["Sulemana"]["minutes"] == 45
    # nobody was sent off in the other specimen, so both of its sides play the full 990
    old = specimens["old"][2]["players"]
    assert sum(p["minutes"] for p in _side(old, True)) == sum(p["minutes"] for p in _side(old, False)) == 990


@pytest.mark.parametrize(
    ("starter", "came_on", "went_off", "sent_off", "minutes"),
    [
        (True, None, None, None, 90),
        (True, None, 67, None, 67),
        (True, None, None, 31, 31),
        (True, None, 80, 31, 31),
        (False, 67, None, None, 23),
        (False, 46, 80, None, 34),
        (False, 60, None, 75, 15),
        (False, 90, None, None, 1),  # a stoppage-time substitute still played
        (False, None, None, None, 0),  # never came on
    ],
)
def test_minutes_arithmetic(starter, came_on, went_off, sent_off, minutes):
    assert er._minutes(starter, came_on, went_off, sent_off) == minutes


def test_a_substitute_with_no_substitution_event_has_unknown_minutes_not_zero(specimens):
    summary, match, parsed = specimens["old"]
    assert next(p for p in parsed["players"] if p["player_name"] == "Edin Dzeko")["minutes"] == 16
    broken = copy.deepcopy(summary)
    broken["keyEvents"] = [
        e
        for e in broken["keyEvents"]
        if not (
            (e.get("type") or {}).get("type") == "substitution"
            and (e["participants"][0]["athlete"]["displayName"] == "Edin Dzeko")
        )
    ]
    assert len(broken["keyEvents"]) == len(summary["keyEvents"]) - 1
    players, _ = er.squad_rows(broken, match)
    dzeko = next(p for p in players if p["player_name"] == "Edin Dzeko")
    assert dzeko["minutes"] is None and dzeko["is_starter"] is False
    # everybody else is untouched, except the man he replaced, who now reads as playing on
    untouched = {p["player_name"]: p["minutes"] for p in players if p["player_name"] not in ("Edin Dzeko",)}
    before = {p["player_name"]: p["minutes"] for p in parsed["players"]}
    changed = {name for name, mins in untouched.items() if before[name] != mins}
    assert changed == {"Albert Gudmundsson"}


# --- a roster that contradicts itself ---------------------------------------
#
# The shapes below are the feed's own (Roma v Bari 2010, Cagliari v Lazio 2010,
# Fiorentina v Inter 2024), cut down to the fields the rule reads.


def _man(
    athlete_id: int,
    name: str,
    slot: str,
    *,
    starter: bool = True,
    subbed_in: bool = False,
    subbed_out: bool = False,
    appearances: float | None = 1.0,
) -> dict:
    stats = [] if appearances is None else [{"name": "appearances", "value": appearances}]
    return {
        "athlete": {"id": str(athlete_id), "displayName": name},
        "starter": starter,
        "subbedIn": subbed_in,
        "subbedOut": subbed_out,
        "position": {"abbreviation": slot},
        "stats": stats,
    }


_SLOTS = ("G", "CD-L", "CD-R", "LB", "RB", "DM", "LM", "RM", "AM", "CF-L", "CF-R")


def _eleven() -> list[dict]:
    return [_man(i, f"Starter {slot}", slot) for i, slot in enumerate(_SLOTS, start=1)]


def _started(entries: list[tuple[dict, bool]]) -> list[str]:
    return [e["athlete"]["displayName"] for e, started in entries if started]


def test_an_athlete_listed_twice_is_one_man():
    roster = [*_eleven(), _man(1, "Starter G", "SUB", starter=False), _man(50, "Bench", "SUB", starter=False)]
    got = er.roster_entries(roster, {}, {})
    assert [e["athlete"]["id"] for e, _ in got] == [str(i) for i in range(1, 12)] + ["50"]
    assert len(_started(got)) == 11
    # the listing kept for a starter is the eleven's, with his place in the formation
    assert got[0][0]["position"]["abbreviation"] == "G" and got[0][1] is True


def test_a_starter_a_substitution_brought_on_is_a_substitute_when_the_side_is_over_eleven():
    late = _man(20, "Late Man", "CF-R", subbed_in=True)
    roster = [*_eleven(), late, _man(20, "Late Man", "SUB", starter=False, subbed_in=True)]
    got = er.roster_entries(roster, {"late man": 81}, {"starter cf-r": 81})
    assert len(_started(got)) == 11 and "Late Man" not in _started(got)
    entry = next(e for e, _ in got if e["athlete"]["id"] == "20")
    # a man on the bench is read from his bench listing
    assert entry["position"]["abbreviation"] == "SUB" and entry["subbedIn"] is True


def test_a_listed_starter_who_did_not_play_is_dropped_and_one_who_was_replaced_is_not():
    # thirteen listed: a second keeper with no stats at all, a twelfth man who
    # played, and a striker whose appearance count is 0 although a substitution
    # took him off (Matri, sold in January, at Cagliari v Chievo). The keeper
    # goes; a man somebody replaced was on the pitch, whatever his count says.
    roster = _eleven()
    roster[9] = _man(10, "Starter CF-L", "CF-L", appearances=0.0, subbed_out=True)
    roster.insert(1, _man(30, "Second Keeper", "G", appearances=None))
    roster.append(_man(40, "Twelfth Man", "CM"))
    for went_off in ({"starter cf-l": 78}, {}):  # the event, or the flag alone
        started = _started(er.roster_entries(roster, {}, went_off))
        assert "Second Keeper" not in started and "Starter CF-L" in started
        assert len(started) == 12
    roster[9]["subbedOut"] = False
    assert "Starter CF-L" in _started(er.roster_entries(roster, {}, {"starter cf-l": 78}))


def test_with_more_idle_men_than_places_over_the_ones_sharing_a_place_are_dropped():
    # thirteen listed, three with no appearance: two share a place with a man
    # who played, the third holds his place alone and played ninety minutes
    roster = _eleven()
    roster[9] = _man(10, "Lone Striker", "CF-L", appearances=0.0)
    roster += [
        _man(31, "Second Left Back", "LB", appearances=0.0),
        _man(32, "Second Right Back", "RB", appearances=None),
    ]
    got = er.roster_entries(roster, {}, {})
    started = _started(got)
    assert len(started) == 11 and "Lone Striker" in started
    assert "Second Left Back" not in started and "Second Right Back" not in started


def test_a_side_listed_with_eleven_is_left_as_the_feed_has_it():
    # a match stopped and finished another day: two of the eleven went off at
    # 16' and are named coming back on (Fiorentina v Inter, 2024-12-01)
    roster = _eleven()
    roster[7] = _man(8, "Starter RM", "RM", subbed_in=True, subbed_out=True)
    roster[8] = _man(9, "Starter AM", "AM", subbed_in=True, subbed_out=True)
    came_on = {"starter rm": 90, "starter am": 88}
    went_off = {"starter rm": 16, "starter am": 16}
    assert len(_started(er.roster_entries(roster, came_on, went_off))) == 11
    # and with no earlier exit on file either: eleven listed is eleven
    assert len(_started(er.roster_entries(roster, came_on, {}))) == 11


def test_a_man_who_went_off_before_he_came_on_started_even_in_a_side_over_eleven():
    roster = _eleven()
    roster[7] = _man(8, "Starter RM", "RM", subbed_in=True, subbed_out=True)
    roster.append(_man(33, "Phantom", "RM", appearances=None))
    got = er.roster_entries(roster, {"starter rm": 73}, {"starter rm": 17})
    assert len(_started(got)) == 11 and "Starter RM" in _started(got) and "Phantom" not in _started(got)


def test_twelve_different_men_who_all_played_stay_twelve():
    # six sides of 2016-17: nothing in the summary says which one did not start
    roster = [*_eleven(), _man(40, "Twelfth Man", "CM")]
    assert len(_started(er.roster_entries(roster, {}, {}))) == 12


def test_evidence_that_would_leave_fewer_than_eleven_is_not_believed():
    # twelve listed, two of them named coming on: one too many for the count
    roster = [*_eleven(), _man(40, "Twelfth Man", "CM", subbed_in=True)]
    roster[10] = _man(11, "Starter CF-R", "CF-R", subbed_in=True)
    got = er.roster_entries(roster, {"twelfth man": 60, "starter cf-r": 70}, {})
    assert len(_started(got)) == 12


def test_an_idle_man_is_not_dropped_into_a_place_the_men_brought_on_already_account_for():
    # twelve listed: one came on at 81'. A real starter has no appearance on
    # file and shares his place in the formation with another. One place over,
    # one man brought on: the idle man stays, and the substitute does not
    # become a starter again because the count went under eleven.
    roster = _eleven()
    roster[1] = _man(2, "Starter CD-L", "CD-L", appearances=None)
    roster[2] = _man(3, "Other CD-L", "CD-L")
    roster.append(_man(20, "Late Man", "CF-R", subbed_in=True))
    started = _started(er.roster_entries(roster, {"late man": 81}, {"starter cf-r": 81}))
    assert len(started) == 11 and "Late Man" not in started and "Starter CD-L" in started


def test_idle_men_the_summary_cannot_choose_between_are_all_kept():
    # thirteen listed, one brought on: one place left over and two men with no
    # appearance who both share the left back's place. Nothing says which of
    # them: neither is dropped, and the man brought on still is.
    roster = _eleven()
    roster[4] = _man(5, "Third Left Back", "LB", appearances=None)
    roster += [
        _man(20, "Late Man", "CF-R", subbed_in=True),
        _man(31, "Second Left Back", "LB", appearances=0.0),
    ]
    started = _started(er.roster_entries(roster, {"late man": 60}, {}))
    assert "Late Man" not in started
    assert {"Second Left Back", "Third Left Back"} <= set(started) and len(started) == 12


def test_squad_rows_has_one_row_a_man_and_eleven_starters_for_an_over_full_side(specimens):
    summary, match, parsed = specimens["old"]
    broken = copy.deepcopy(summary)
    block = next(b for b in broken["rosters"] if b.get("homeAway") == "home")
    first = block["roster"][0]
    bench = next(e for e in block["roster"] if not e.get("starter") and not e.get("subbedIn"))
    # the feed's two faults at once: a starter listed again on the bench, and
    # an unused substitute flagged as a twelfth starter with no stats
    block["roster"].append({**copy.deepcopy(first), "starter": False, "position": {"abbreviation": "SUB"}})
    bench["starter"] = True
    bench["stats"] = []
    players, lineups = er.squad_rows(broken, match)
    home = [row for row in lineups if row["is_home"]]
    assert len({row["player_id"] for row in home}) == len(home)
    assert sum(1 for row in home if row["role"] == "starter") == 11
    assert {(p["player_id"], p["minutes"]) for p in players} == {
        (p["player_id"], p["minutes"]) for p in parsed["players"]
    }


@BOTH
def test_a_stat_espn_does_not_carry_is_none_never_zero(specimens, key):
    players = specimens[key][2]["players"]
    keepers = [p for p in players if p["position"] == "G"]
    outfield = [p for p in players if p["is_starter"] and p["position"] != "G"]
    assert len(keepers) == 2 and len(outfield) == 20
    # ESPN lists `saves` for goalkeepers only and `offsides` for outfield players only
    assert all(p["saves"] is None for p in outfield)
    assert all(p["saves"] is not None for p in keepers)
    assert all(p["offsides"] is None for p in keepers)
    assert all(p["offsides"] is not None for p in outfield)
    assert all(p["goals_conceded"] is None and p["shots_faced"] is None for p in outfield)
    assert all(p["goals_conceded"] is not None for p in keepers)
    # nothing here knows the xG: the model fills it later
    assert all(p["xg"] is None and p["xa"] is None for p in players)
    conceded = {p["is_home"]: p["goals_conceded"] for p in keepers}
    assert (conceded[False], conceded[True]) == SPECIMENS[key]["score"]


@BOTH
def test_player_stats_add_up_to_the_score(specimens, key):
    spec, players = SPECIMENS[key], specimens[key][2]["players"]
    for is_home, idx in ((True, 0), (False, 1)):
        side = _side(players, is_home)
        assert sum(p["goals"] for p in side) == spec["score"][idx] - spec["own_goals_for"][idx]
    # an own goal is in the stats of the side that scored it against itself
    assert sum(p["own_goals"] for p in _side(players, False)) == spec["own_goals_for"][0]
    assert sum(p["own_goals"] for p in _side(players, True)) == spec["own_goals_for"][1]


# ---------------------------------------------------------------------------
# the real matches: team stats, identity, provenance
# ---------------------------------------------------------------------------


@BOTH
def test_team_stats_all_row_is_the_boxscore_and_the_halves_are_the_plays(specimens, key):
    summary, match, parsed = specimens[key]
    spec = SPECIMENS[key]
    rows = parsed["team_stats"]
    assert [(r["period"], r["is_home"]) for r in rows] == [
        ("ALL", True),
        ("ALL", False),
        ("1ST", True),
        ("1ST", False),
        ("2ND", True),
        ("2ND", False),
    ]
    box = le.boxscore_by_side(summary["boxscore"])
    for is_home, side, idx in ((True, "home", 0), (False, "away", 1)):
        whole = next(r for r in rows if r["period"] == "ALL" and r["is_home"] is is_home)
        assert whole["total_shots"] == box[side]["totalShots"] == spec["box_shots"][idx]
        assert whole["shots_on_target"] == box[side]["shotsOnTarget"]
        assert whole["possession"] == box[side]["possessionPct"]
        assert whole["corners"] == box[side]["wonCorners"] and whole["fouls"] == box[side]["foulsCommitted"]
        assert whole["team"] == (match.home_team if is_home else match.away_team)
        assert whole["opponent"] == (match.away_team if is_home else match.home_team)
        assert whole["xg"] is None
        assert (
            whole["shots_off_target"] == whole["total_shots"] - whole["shots_on_target"] - whole["blocked_shots"] >= 0
        )
        halves = [r for r in rows if r["period"] != "ALL" and r["is_home"] is is_home]
        in_table = len(_side(parsed["shots"], is_home))
        # the halves count the shots the shot table holds, and both count what ESPN's boxscore counts
        assert sum(r["total_shots"] for r in halves) == in_table == spec["box_shots"][idx]
        # a half row carries what the plays can count and nothing it cannot
        assert all("possession" not in r and "total_passes" not in r for r in halves)
    both = [r for r in rows if r["period"] == "ALL"]
    assert sum(r["possession"] for r in both) == pytest.approx(100.0, abs=0.2)
    reds = sum(r["red_cards"] for r in rows if r["period"] != "ALL")
    assert reds == sum(r["red_cards"] for r in both) == (1 if key == "new" else 0)


def test_without_a_boxscore_and_without_typed_plays_there_are_no_rows(specimens):
    summary, match, _ = specimens["old"]
    assert len(er.team_stat_rows(summary, match)) == 6
    no_box = {**summary, "boxscore": {}}
    assert [r["period"] for r in er.team_stat_rows(no_box, match)] == ["1ST", "1ST", "2ND", "2ND"]
    no_plays = {**summary, "commentary": []}
    assert er.period_counts(no_plays, match) is None  # a half with nothing counted is not a half with no shots
    assert [r["period"] for r in er.team_stat_rows(no_plays, match)] == ["ALL", "ALL"]
    assert er.team_stat_rows({**no_box, "commentary": []}, match) == []
    assert er.shot_rows(no_plays, match) == []


@BOTH
def test_rows_say_where_they_came_from_and_which_match_they_belong_to(specimens, key):
    parsed, event_id = specimens[key][2], SPECIMENS[key]["event_id"]
    for table in ("team_stats", "players", "lineups", "incidents", "shots"):
        rows = parsed[table]
        assert rows, table
        assert all(r["source"] == "espn" for r in rows), table
        if table == "incidents":
            # its readers join the season in from the id mapping; a second "season" broke that join
            assert not any("season" in r for r in rows)
        else:
            assert all(r["season"] == SPECIMENS[key]["season"] for r in rows), table
    for table in ("team_stats", "players", "lineups", "incidents"):
        assert all(r["match_id"] == event_id for r in parsed[table]), table
    assert all(r["match_id"] == str(event_id) for r in parsed["shots"])  # the shot table types it as text
    assert set(parsed) == {"facts", "team_stats", "players", "lineups", "incidents", "shots"}


@BOTH
def test_names_in_the_plays_resolve_to_athlete_ids(specimens, key):
    """Commentary and key events name players without an id; the squad list has it."""
    summary, _, parsed = specimens[key]
    squad_ids = {r["player_id"] for r in parsed["lineups"]}
    shots = parsed["shots"]
    assert shots and all(s["player_id"] in squad_ids for s in shots)
    assisted = [s for s in shots if s["assist_player_name"]]
    assert len(assisted) >= 5 and all(s["assist_player_id"] in squad_ids for s in assisted)
    incidents = parsed["incidents"]
    assert incidents and all(r["player_id"] and int(r["player_id"]) in squad_ids for r in incidents)
    subs = [r for r in incidents if r["incident_type"] == "substitution"]
    assert subs and all(int(r["player_in_id"]) in squad_ids for r in subs)
    assert not [r for r in incidents if str(r["player_id"]).startswith("espn:")]


def test_a_name_two_athletes_share_resolves_to_neither(specimens):
    summary = copy.deepcopy(specimens["old"][0])
    ids = er.athlete_ids(summary)
    assert ids[er.fold("Edin Dzeko")] == 102337
    assert ids[er.fold("Leo Østigard")] == 281736 and er.fold("Dodô") == "dodo"
    clash = summary["rosters"][1]["roster"][-1]["athlete"]
    clash["displayName"] = "Edin Dzeko"
    assert clash["id"] != "102337"
    again = er.athlete_ids(summary)
    assert er.fold("Edin Dzeko") not in again
    assert again[er.fold("Leo Østigard")] == 281736


@BOTH
def test_match_facts(specimens, key):
    spec, facts = SPECIMENS[key], specimens[key][2]["facts"]
    assert facts["venue"] == spec["venue"] and facts["city"] == spec["city"]
    assert facts["attendance"] == spec["attendance"]
    assert facts["referee"] == spec["referee"]
    assert (facts["home_formation"], facts["away_formation"]) == spec["formations"]
    assert facts["half_time"] == spec["half_time"]
    assert facts["boxscore"]["home"]["totalShots"] == spec["box_shots"][0]
    assert facts["boxscore"]["away"]["totalShots"] == spec["box_shots"][1]


def test_an_attendance_of_zero_is_not_recorded(specimens):
    summary = specimens["new"][0]
    assert summary["gameInfo"]["attendance"] == 0
    assert er.match_facts(summary)["attendance"] is None
    assert er.match_facts(specimens["old"][0])["attendance"] == 31449


@BOTH
def test_shot_rows_carry_the_period_the_minute_and_the_build_up(specimens, key):
    shots = specimens[key][2]["shots"]
    assert all(s["period"] == (1 if s["minute"] <= 45 else 2) for s in shots)
    assert all(s["time"] == min(s["minute"], 90) for s in shots)
    assert [(s["minute"], s["added_time"]) for s in shots] == sorted((s["minute"], s["added_time"]) for s in shots)
    assert {s["shot_type"] for s in shots} <= {"goal", "save", "miss", "block", "post"}
    assert {s["situation"] for s in shots} <= {
        "penalty",
        "free-kick",
        "corner",
        "set-piece",
        "fast-break",
        "assisted",
        "regular",
    }
    for s in shots:
        assert s["is_header"] == int(s["body_part"] == "head")
        assert s["is_penalty"] == int(s["situation"] == "penalty")
        assert s["is_goal"] == int(s["shot_type"] == "goal")
        assert s["xg"] is None and s["xg_predicted"] is None and s["gm_x"] is None
    stoppage = [s for s in shots if s["added_time"] > 0]
    assert stoppage and all(s["minute"] in (45, 90) for s in stoppage)


@pytest.mark.parametrize(
    ("text", "play_type", "situation", "body", "zone"),
    [
        (
            "Attempt missed. Pablo Marí (Fiorentina) left footed shot from the left side of the box is too high. "
            "Assisted by Luca Ranieri following a corner.",
            "Shot Off Target",
            "corner",
            "left-foot",
            "the left side of the box",
        ),
        (
            "Goal! Genoa 1, Fiorentina 1. Albert Gudmundsson (Fiorentina) converts the penalty with a right footed "
            "shot to the top right corner.",
            "Penalty - Scored",
            "penalty",
            "right-foot",
            None,
        ),
        (
            "Attempt missed. Kristian Thorstvedt (Sassuolo) left footed shot from the centre of the box misses to "
            "the left. Assisted by Josh Doig following a fast break.",
            "Shot Off Target",
            "fast-break",
            "left-foot",
            "the centre of the box",
        ),
        (
            "Attempt saved. Leo Østigard (Genoa) header from the left side of the six yard box is saved. "
            "Assisted by Morten Thorsby.",
            "Shot On Target",
            "assisted",
            "head",
            "the left side of the six yard box",
        ),
        (
            "Attempt missed. Armand Laurienté (Sassuolo) right footed shot from outside the box is too high from a "
            "direct free kick.",
            "Shot Off Target",
            "free-kick",
            "right-foot",
            "outside the box",
        ),
        ("Goal! X (Y) from a free kick.", "Goal - Free-kick", "free-kick", "other", None),
        (
            "Attempt blocked. Darryl Bakola (Sassuolo) right footed shot from outside the box is blocked.",
            "Shot Blocked",
            "regular",
            "right-foot",
            "outside the box",
        ),
        (
            "Attempt missed. A (B) right footed shot from a difficult angle and long range on the left misses "
            "following a set piece situation.",
            "Shot Off Target",
            "set-piece",
            "right-foot",
            "a difficult angle and long range on the left",
        ),
        ("Goal! A (B) with an attempt from very close range.", "Goal", "regular", "other", "very close range"),
    ],
)
def test_commentary_wording(text, play_type, situation, body, zone):
    assert er.shot_situation(text, play_type) == situation
    assert er.shot_body_part(text, play_type) == body
    assert er.shot_zone(text) == zone


# ---------------------------------------------------------------------------
# the referee, in every shape the archive holds
# ---------------------------------------------------------------------------


def _officials(officials) -> dict:
    return {"gameInfo": {"officials": officials}}


def test_referee_new_shape_is_the_official_whose_position_is_referee():
    officials = [
        {"fullName": "Filippo Meli", "position": {"name": "Assistant Referee"}, "order": 2},
        {"fullName": "Davide Massa", "displayName": "Davide Massa", "position": {"name": "Referee"}, "order": 1},
        {"fullName": "Aleandro Di Paolo", "position": {"name": "Video Assistant Referee"}, "order": 5},
    ]
    assert le.referee_from_summary(_officials(officials)) == "Davide Massa"
    # the position decides, not the list order and not `order`
    reordered = [{**o, "order": n} for n, o in enumerate(reversed(officials), 1)]
    assert le.referee_from_summary(_officials(reordered)) == "Davide Massa"


def test_referee_old_shape_is_the_only_official_with_order_one():
    old = [{"fullName": "Maria Ferrieri Caputi", "displayName": "Maria Ferrieri Caputi", "order": 1}]
    assert le.referee_from_summary(_officials(old)) == "Maria Ferrieri Caputi"
    # three 2024-25 summaries list a second official: order 1 is still the referee
    two = [
        {"fullName": "Livio Marinelli", "order": 2},
        {"fullName": "Federico La Penna", "displayName": "Federico La Penna", "order": 1},
    ]
    assert le.referee_from_summary(_officials(two)) == "Federico La Penna"
    assert le.referee_from_summary(_officials([{"displayName": "  Marco Guida ", "order": 1}])) == "Marco Guida"


def test_referee_positions_present_but_none_is_the_referee_answers_none():
    officials = [
        {"fullName": "Filippo Meli", "position": {"name": "Assistant Referee"}, "order": 1},
        {"fullName": "Aleandro Di Paolo", "position": {"name": "Video Assistant Referee"}, "order": 2},
    ]
    assert le.referee_from_summary(_officials(officials)) is None
    # one positioned official is enough to switch the old-shape reading off
    mixed = [{"fullName": "Somebody Else", "order": 1}, officials[1]]
    assert le.referee_from_summary(_officials(mixed)) is None
    # the same names with the position removed ARE the old shape
    stripped = [{k: v for k, v in o.items() if k != "position"} for o in officials]
    assert le.referee_from_summary(_officials(stripped)) == "Filippo Meli"


@pytest.mark.parametrize(
    "summary",
    [
        None,
        {},
        {"gameInfo": None},
        {"gameInfo": {}},
        {"gameInfo": {"officials": None}},
        {"gameInfo": {"officials": []}},
        {"gameInfo": {"officials": [{"fullName": "No Order Given"}]}},
        {"gameInfo": {"officials": [{"fullName": "Second Only", "order": 2}]}},
        {"gameInfo": {"officials": [{"fullName": "   ", "order": 1}]}},
        {"gameInfo": {"officials": [{"fullName": "", "position": {"name": "Referee"}}]}},
    ],
)
def test_referee_empty_or_unusable_is_none(summary):
    assert le.referee_from_summary(summary) is None


def test_referee_on_the_real_specimens(specimens):
    old, new = specimens["old"][0], specimens["new"][0]
    assert old["gameInfo"]["officials"] == [{"fullName": "Marco Guida", "displayName": "Marco Guida", "order": 1}]
    assert le.referee_from_summary(old) == "Marco Guida"
    # 81 of the 131 archived 2026-27 summaries carry no officials at all
    assert "officials" not in new["gameInfo"] and le.referee_from_summary(new) is None


# ---------------------------------------------------------------------------
# defects measured on the archive on 2026-12-04 and fixed the same day
# ---------------------------------------------------------------------------


def _play(text: str, play_type: str, team: str, player: str, minute: str, x: float, y: float) -> dict:
    """A commentary entry in the shape the 2025-26 archive files carry."""
    return {
        "time": {"displayValue": minute},
        "text": text,
        "play": {
            "type": {"text": play_type},
            "text": text,
            "period": {"number": 2},
            "clock": {"displayValue": minute},
            "team": {"displayName": team},
            "participants": [{"athlete": {"displayName": player}}],
            "fieldPositionX": x,
            "fieldPositionY": y,
        },
    }


def _zero_the_boxscore(summary: dict, sides: tuple[str, ...] = ("home", "away")) -> dict:
    zeroed = copy.deepcopy(summary)
    for team in zeroed["boxscore"]["teams"]:
        if team["homeAway"] in sides:
            for stat in team["statistics"]:
                stat["displayValue"] = "0"
    return zeroed


def test_an_all_zero_boxscore_is_not_recorded_not_a_match_without_a_shot(specimens):
    """ESPN serves a boxscore whose every stat is 0 for 93 of 2,286 archived matches (38 of 380 in 2022-23,
    36 of 380 in 2023-24). The parser wrote those zeros as measurements: possession 0, shots 0, passes 0 in a
    4-1 match with 19 shots in the commentary. They reached the index (86 rows with possession 0/0 on disk),
    matches.parquet through update_matches, and every es_ rolling mean. Such a boxscore is 'not recorded',
    like an attendance of 0."""
    summary, match, parsed = specimens["old"]
    zeroed = _zero_the_boxscore(summary)
    rows = er.team_stat_rows(zeroed, match)
    # the plays still say 17 shots were taken: this is the same match
    assert sum(r["total_shots"] for r in rows if r["period"] != "ALL") == 17
    claimed = [r for r in rows if r["period"] == "ALL" and (r["total_shots"] == 0 or r["possession"] == 0)]
    assert claimed == []
    box = er.match_facts(zeroed)["boxscore"]
    assert not [side for side in ("home", "away") if box[side].get("possessionPct") == 0]
    # the two ALL rows are still there for the match's xG to be rolled up onto, with no stat in them
    whole = [r for r in rows if r["period"] == "ALL"]
    assert [r["is_home"] for r in whole] == [True, False] and box == {"home": {}, "away": {}}
    measured = ("possession", "total_shots", "shots_on_target", "shots_off_target", "total_passes", "corners", "fouls")
    assert all(r[name] is None for r in whole for name in measured)
    # the real boxscore of the same match is read as before, its true zeros included
    real = er.match_facts(summary)["boxscore"]
    assert real["home"]["possessionPct"] == 41.3 and real["home"]["offsides"] == 0


@pytest.mark.parametrize(("blank", "kept"), [("home", "away"), ("away", "home")])
def test_a_boxscore_zeroed_on_one_side_only_blanks_that_side_alone(specimens, blank, kept):
    """Three archived matches (644644, 644888, 679124): one side all zeros, the other side's real numbers."""
    summary, match, parsed = specimens["old"]
    rows = er.team_stat_rows(_zero_the_boxscore(summary, (blank,)), match)
    whole = {("home" if r["is_home"] else "away"): r for r in rows if r["period"] == "ALL"}
    before = {("home" if r["is_home"] else "away"): r for r in parsed["team_stats"] if r["period"] == "ALL"}
    assert whole[blank]["possession"] is None and whole[blank]["total_shots"] is None
    assert whole[kept] == before[kept] and whole[kept]["possession"] > 40
    box = er.match_facts(_zero_the_boxscore(summary, (blank,)))["boxscore"]
    assert box[blank] == {} and box[kept]["totalShots"] == before[kept]["total_shots"]


def test_a_shot_espn_left_untyped_is_still_a_shot(specimens):
    """A commentary entry with no typed play was skipped even when its text is 'Attempt saved/missed/blocked
    ...': 1,475 such shots in the archive. In this match ESPN's boxscore and Masini's own roster line (1 shot,
    1 on target) both count the shot; the shot table had 9 of Genoa's 10."""
    summary, _, parsed = specimens["old"]
    untyped = [
        e["text"] for e in summary["commentary"] if e["text"].startswith("Attempt") and not (e.get("play") or {})
    ]
    assert untyped == [
        "Attempt saved. Patrizio Masini (Genoa) right footed shot from the centre of the box is saved in the "
        "centre of the goal by David de Gea (Fiorentina)."
    ]
    masini = next(p for p in parsed["players"] if p["player_name"] == "Patrizio Masini")
    assert masini["total_shots"] == 1 and masini["shots_on_target"] == 1
    genoa = _side(parsed["shots"], True)
    assert [s for s in genoa if s["player_name"] == "Patrizio Masini"]
    assert len(genoa) == SPECIMENS["old"]["box_shots"][0]
    # read from the line: who, when and how, and no position because the line has none
    shot = next(s for s in genoa if s["player_name"] == "Patrizio Masini")
    assert shot["player_id"] == masini["player_id"] and shot["shot_type"] == "save" and shot["is_goal"] == 0
    assert (shot["minute"], shot["added_time"], shot["period"], shot["time"]) == (90, 1, 2, 90)
    assert shot["body_part"] == "right-foot" and shot["situation"] == "regular"
    assert shot["shot_x"] is None and shot["assist_player_id"] is None and shot["assist_player_name"] is None
    # and the half it was taken in counts it
    second_half = next(r for r in parsed["team_stats"] if r["period"] == "2ND" and r["is_home"])
    without = {**summary, "commentary": [e for e in summary["commentary"] if e["text"] != untyped[0]]}
    counted = er.period_counts(without, specimens["old"][1])
    assert counted is not None
    assert second_half["total_shots"] == counted[(2, True)]["total_shots"] + 1
    assert second_half["shots_on_target"] == counted[(2, True)]["shots_on_target"] + 1


def _line(text: str, minute: str) -> dict:
    """A commentary entry with no play attached, as ESPN leaves some."""
    return {"time": {"displayValue": minute}, "text": text}


def test_an_untyped_line_names_the_man_who_set_the_shot_up_when_the_squad_list_knows_him(specimens):
    summary, match, parsed = specimens["old"]
    extra = [
        _line(
            "Attempt missed. Albert Gudmundsson (Fiorentina) left footed shot from outside the box misses to the "
            "left. Assisted by Edin Dzeko with a headed pass following a corner.",
            "52'",
        ),
        _line(
            "Attempt blocked. Edin Dzeko (Fiorentina) header from very close range is blocked. Assisted by N.", "53'"
        ),
        # a club that is not playing, and a line that is no attempt: neither is a shot
        _line("Attempt saved. Somebody Else (Roma) right footed shot from the centre of the box is saved.", "54'"),
        _line("Corner, Fiorentina. Conceded by Aaron Martin.", "55'"),
    ]
    shots = er.shot_rows({**summary, "commentary": [*summary["commentary"], *extra]}, match)
    assert len(shots) == len(parsed["shots"]) + 2
    first, second = shots[-2], shots[-1]
    assert (first["player_id"], first["is_home"], first["shot_type"]) == (224044, False, "miss")
    assert (first["assist_player_id"], first["assist_player_name"]) == (102337, "Edin Dzeko")
    assert first["situation"] == "corner" and first["from_headed_pass"] == 1 and first["period"] == 2
    assert (second["player_id"], second["shot_type"], second["body_part"]) == (102337, "block", "head")
    # a name the squad list does not have is not kept: it was cut out of running text
    assert second["assist_player_id"] is None and second["assist_player_name"] is None


def test_a_commentary_with_no_typed_plays_gives_no_shot_rows(specimens):
    """2010-11 and 2011-12 are text only. Their goals are worded another way ('Goal! Roma 1, Bari 0. ...'), so
    the attempts alone would be a shot table in which nobody ever scores, and 52 lines of one 2011-12 file
    belong to FC St. Pauli: nothing is read from such a commentary."""
    summary, match, parsed = specimens["old"]
    text_only = {**summary, "commentary": [_line(e["text"], e["time"]["displayValue"]) for e in summary["commentary"]]}
    assert sum(1 for e in text_only["commentary"] if e["text"].startswith("Attempt ")) >= 9
    assert er.shot_rows(text_only, match) == []
    assert er.period_counts(text_only, match) is None
    assert [r["period"] for r in er.team_stat_rows(text_only, match)] == ["ALL", "ALL"]


def test_a_saved_direct_free_kick_is_a_shot(specimens):
    """ESPN types a direct free kick that does not score as 'Free Kick' (text 'Attempt saved/missed/blocked
    ...'), which is not a shot outcome, while 'Goal - Free-kick' is. 879 such shots were dropped, so the
    free-kick rows left in the shot table scored 39-61% of the time in the 2021-25 training seasons and the
    xG model priced a 2026-27 free kick at 0.36 (5 of 33 scored)."""
    summary, match, parsed = specimens["old"]
    # specimen 2025-26 Roma-Pisa, 42': the same play, moved onto this match's squad
    extra = _play(
        "Attempt saved. Albert Gudmundsson (Fiorentina) left footed shot from outside the box is saved in the "
        "top right corner by Nicola Leali (Genoa).",
        "Free Kick",
        "Fiorentina",
        "Albert Gudmundsson",
        "70'",
        0.524,
        0.765,
    )
    with_free_kick = {**summary, "commentary": [*summary["commentary"], extra]}
    shots = er.shot_rows(with_free_kick, match)
    assert len(shots) == len(parsed["shots"]) + 1
    added = shots[-1]
    assert added["player_id"] == 224044 and added["is_home"] is False
    assert added["shot_type"] == "save" and added["is_goal"] == 0 and added["situation"] == "free-kick"
    assert (added["shot_x"], added["shot_y"]) == pytest.approx((26.2, 23.5))
    assert added["is_freekick"] == 1 and added["is_set_piece"] == 1 and added["period"] == 2
    # the half counts it, on target
    before, after = er.period_counts(summary, match), er.period_counts(with_free_kick, match)
    assert before is not None and after is not None
    assert after[(2, False)]["total_shots"] == before[(2, False)]["total_shots"] + 1
    assert after[(2, False)]["shots_on_target"] == before[(2, False)]["shots_on_target"] + 1


def test_a_free_kick_play_that_is_not_an_attempt_is_not_a_shot(specimens):
    """The same play type is the award of a free kick and an offside (130 such plays from 2014-15 on)."""
    summary, match, parsed = specimens["old"]
    award = _play(
        "Offside, Fiorentina. Edin Dzeko is caught offside.", "Free Kick", "Genoa", "Edin Dzeko", "71'", 0.3, 0.5
    )
    # the line says Fiorentina shot, the play attached to it is Genoa's: that play is another event
    crossed = _play(
        "Attempt saved. Albert Gudmundsson (Fiorentina) left footed shot from outside the box is saved.",
        "Free Kick",
        "Genoa",
        "Morten Thorsby",
        "72'",
        0.4,
        0.5,
    )
    shots = er.shot_rows({**summary, "commentary": [*summary["commentary"], award, crossed]}, match)
    assert shots == parsed["shots"]


_HEADER = "Attempt missed. Albert Gudmundsson (Fiorentina) header from the left side of the box is just a bit too high."


def _hung(minute: str = "63'", player: str = "Albert Gudmundsson") -> dict:
    """A shot's play on a line about something else, as 2012-13 Juventus-Parma (352086, 18') has it."""
    return _play("Hand ball by Aaron Martin (Genoa).", "Shot Off Target", "Fiorentina", player, minute, 0.9, 0.4)


@pytest.mark.parametrize("line_first", [False, True])
def test_a_shot_whose_play_hangs_on_another_line_is_one_shot_not_two(specimens, line_first):
    """In 2012-13 and 2013-14 ESPN hung many plays on a neighbouring line: the shot's play sits on a line about
    something else and the line that describes the shot has no play. Reading the wording of the bare lines
    counted those shots twice: 222 of the 473 worded lines of 2012-13 and 143 of the 355 of 2013-14 (sides
    above ESPN's own boxscore 46 -> 106 and 33 -> 80), none from 2014-15 on."""
    summary, match, parsed = specimens["old"]
    pair = [_line(_HEADER, "63'"), _hung()] if line_first else [_hung(), _line(_HEADER, "63'")]
    paired = {**summary, "commentary": [*summary["commentary"], *pair]}
    shots = er.shot_rows(paired, match)
    assert len(shots) == len(parsed["shots"]) + 1
    kept = shots[-1]
    # the play is the shot: it has the man's id, the outcome and the position
    assert (kept["player_id"], kept["is_home"], kept["shot_type"]) == (224044, False, "miss")
    assert kept["shot_x"] is not None and (kept["minute"], kept["period"]) == (63, 2)
    before, after = er.period_counts(summary, match), er.period_counts(paired, match)
    assert before is not None and after is not None
    assert after[(2, False)]["total_shots"] == before[(2, False)]["total_shots"] + 1


def test_only_the_line_of_the_same_man_and_minute_goes_with_a_hung_play(specimens):
    summary, match, parsed = specimens["old"]
    base = len(parsed["shots"])

    def count(*extra: dict) -> int:
        return len(er.shot_rows({**summary, "commentary": [*summary["commentary"], *extra]}, match))

    blocked = "Attempt blocked. Albert Gudmundsson (Fiorentina) right footed shot from outside the box is blocked."
    # one hung play takes one line with it: a second attempt by the same man in that minute is a second shot
    assert count(_hung(), _line(_HEADER, "63'"), _line(blocked, "63'")) == base + 2
    # another minute, another man: each line is its own shot
    assert count(_hung(), _line(_HEADER, "64'")) == base + 2
    assert count(_hung(player="Edin Dzeko"), _line(_HEADER, "63'")) == base + 2
    # a play on its own line is not hung: the man shooting twice in a minute is two shots, and ESPN's own
    # boxscore counts both (up to 17 such pairs a season from 2018-19 on)
    own = _play(_HEADER, "Shot Off Target", "Fiorentina", "Albert Gudmundsson", "63'", 0.9, 0.4)
    assert count(own, _line(blocked, "63'")) == base + 2
    assert count(own, _line(_HEADER, "63'")) == base + 2


def test_a_penalty_against_the_post_is_a_missed_penalty(specimens):
    """'Penalty - Hit Woodwork' was not a shot type, so a penalty against the post was neither a shot nor a
    penalty. 24 of 767 penalties in the archive: the stored penalty rate was 0.806 where 600 / 767 = 0.782."""
    summary, match, parsed = specimens["old"]
    # specimen 2025-26 Pisa-Milan, 56' (Füllkrug), moved onto this match's squad
    extra = _play(
        "Penalty missed! Still Genoa 2, Fiorentina 2. Roberto Piccoli (Fiorentina) hits the left post with a "
        "right footed shot.",
        "Penalty - Hit Woodwork",
        "Fiorentina",
        "Roberto Piccoli",
        "80'",
        0.23,
        0.5,
    )
    shots = er.shot_rows({**summary, "commentary": [*summary["commentary"], extra]}, match)
    assert len(shots) == len(parsed["shots"]) + 1
    added = shots[-1]
    assert added["is_penalty"] == 1 and added["is_goal"] == 0 and added["shot_type"] == "post"
    assert (added["shot_x"], added["shot_y"]) == pytest.approx((11.5, 50.0))
    assert sum(s["is_penalty"] for s in shots) == SPECIMENS["old"]["penalties"] + 1
    assert added["situation"] == "penalty" and added["body_part"] == "right-foot" and added["zone"] is None


def _with_the_red_card_reworded(summary: dict, text: str) -> dict:
    out = copy.deepcopy(summary)
    card = next(ke for ke in out["keyEvents"] if (ke.get("type") or {}).get("type") == "red-card")
    card["text"] = text
    return out


def test_a_sending_off_for_two_cautions_is_told_from_a_straight_red_by_the_events_wording(specimens):
    """ESPN gives both the slug ``red-card``; only the text says "Second yellow
    card to ...". Every card in the incidents table was "red", so nothing could
    tell which sendings-off leave the season's caution count alone (340 of the
    778 red cards from 2017-18 on)."""
    summary, match, parsed = specimens["new"]
    straight = next(r for r in parsed["incidents"] if r["incident_type"] == "card" and r["card_type"] != "yellow")
    assert (straight["player_name"], straight["card_type"]) == ("Kristian Thorstvedt", "red")
    assert {p["second_yellow"] for p in parsed["players"]} == {0}

    twice = er.parse_summary(
        _with_the_red_card_reworded(summary, "Second yellow card to Kristian Thorstvedt (Sassuolo) for a bad foul."),
        match,
    )
    card = next(r for r in twice["incidents"] if r["incident_type"] == "card" and r["card_type"] != "yellow")
    assert (card["player_name"], card["card_type"], card["incident_class"]) == (
        "Kristian Thorstvedt",
        "yellowRed",
        "yellowRed",
    )
    flagged = [p["player_name"] for p in twice["players"] if p["second_yellow"]]
    assert flagged == ["Kristian Thorstvedt"]
    sent_off = next(p for p in twice["players"] if p["player_name"] == "Kristian Thorstvedt")
    assert sent_off["minutes"] == 31 and sent_off["red_cards"] == 1  # still a sending-off for the clock


def test_with_no_key_events_nobody_can_say_how_a_man_was_sent_off(specimens):
    summary, match, _ = specimens["new"]
    bare = copy.deepcopy(summary)
    bare["keyEvents"] = []
    assert {p["second_yellow"] for p in er.parse_summary(bare, match)["players"]} == {None}


# ---------------------------------------------------------------- one reader of the shot sentence


def test_a_shot_row_holds_what_the_one_reader_of_its_sentence_said(specimens, monkeypatch):
    """The live goal card says how a goal was scored from the same sentence
    (``live_cards.goal_wording``): both go through ``shot_wording``, so the
    card and the shot table cannot read one sentence two ways."""
    summary, match, _ = specimens["new"]
    read: list[dict] = []
    real = er.shot_wording

    def recording(text: str, play_type: str) -> dict:
        out = real(text, play_type)
        read.append(out)
        return out

    monkeypatch.setattr(er, "shot_wording", recording)
    rows = er.shot_rows(summary, match)
    assert rows and len(read) == len(rows)

    def of_row(row: dict) -> tuple:
        return (row["situation"], row["body_part"], row["zone"], row["from_cross"], row["from_through_ball"],
                row["from_headed_pass"], row["is_fast_break"])  # fmt: skip

    def of_reading(w: dict) -> tuple:
        return (w["situation"], w["body_part"], w["zone"], int(w["from_cross"]), int(w["from_through_ball"]),
                int(w["from_headed_pass"]), int(w["is_fast_break"]))  # fmt: skip

    assert Counter(of_row(r) for r in rows) == Counter(of_reading(w) for w in read)


def test_shot_wording_reads_the_pass_and_the_man_who_made_it():
    """ESPN's own sentences (Serie A 2026-27)."""
    cross = er.shot_wording(
        "Goal! Fiorentina 1, Cagliari 1. Mateo Pellegrino (Fiorentina) header from the centre of the box to the "
        "bottom left corner. Assisted by Álex Jiménez with a cross.Goal confirmed following VAR Review.",
        "Goal - Header",
    )
    assert cross == {
        "situation": "assisted",
        "body_part": "head",
        "zone": "the centre of the box",
        "from_cross": True,
        "from_through_ball": False,
        "from_headed_pass": False,
        "is_fast_break": False,
        "assist": "Álex Jiménez",
    }
    counter = er.shot_wording(
        "Goal! Udinese 1, Como 0. Hassane Kamara (Udinese) left footed shot from the centre of the box to the bottom "
        "right corner. Assisted by Jurgen Ekkelenkamp with a through ball following a fast break.",
        "Goal",
    )
    assert (counter["situation"], counter["is_fast_break"], counter["from_through_ball"]) == ("fast-break", True, True)
    assert counter["assist"] == "Jurgen Ekkelenkamp"
    alone = er.shot_wording(
        "Goal! Monza 2, Sassuolo 1. Vasilije Adzic (Sassuolo) from a free kick with a right footed shot to the top "
        "left corner.",
        "Goal - Free-kick",
    )
    assert (alone["situation"], alone["body_part"], alone["assist"]) == ("free-kick", "right-foot", None)
