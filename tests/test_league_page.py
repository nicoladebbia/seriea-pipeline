"""The League pages (web/league_page.py): what each payload carries and what it never does."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from web import league_page as L

ART = {"Inter": {"crest": "inter.png", "color": "#00239c"}, "Torino": {"crest": "torino.png", "color": "#8a1e03"}}


def test_the_table_carries_no_1x2_number():
    overview = {
        "teams": [
            {
                "team": "Inter",
                "standing": {"position": 3, "points": 33, "played": 14},
                "upcoming": {
                    "opponent": "Torino",
                    "is_home": True,
                    "match": "Inter vs Torino",
                    "predicted_outcome": "H",
                    "home_win_prob": 0.7,
                },
            }
        ]
    }
    rows = L.table_rows(overview, ART)
    flat = repr(rows)
    assert "predicted_outcome" not in flat and "home_win_prob" not in flat and "0.7" not in flat
    assert rows[0]["next"]["slug"] == L.slug("Inter vs Torino")
    assert rows[0]["next"]["opponent_crest"] == "torino.png"


def test_a_count_the_overview_does_not_carry_is_none_not_zero():
    rows = L.table_rows({"teams": [{"team": "Inter", "standing": {"position": 1}}]}, ART)
    assert rows[0]["xg"] is None and rows[0]["elo"] is None


def _event(rnd, home, away, ts, status="notstarted", hs=None, as_=None):
    return {
        "roundInfo": {"round": rnd},
        "homeTeam": {"name": home},
        "awayTeam": {"name": away},
        "startTimestamp": ts,
        "status": {"type": status},
        "homeScore": {"current": hs} if hs is not None else {},
        "awayScore": {"current": as_} if as_ is not None else {},
    }


def test_results_say_where_a_score_comes_from_and_what_is_still_owed():
    now = datetime(2026, 12, 7, 12, tzinfo=UTC)
    past, future = now.timestamp() - 86400, now.timestamp() + 86400
    cal = [
        _event(14, "Inter", "Torino", past, "finished", 2, 0),  # in the record
        _event(14, "Milan", "Parma", past, "finished", 1, 1),  # calendar only
        _event(14, "Roma", "Lazio", past - 3600),  # kicked off, no result
        _event(15, "Torino", "Inter", future),
    ]
    played = {
        "matchweeks": [
            {
                "matches": [
                    {
                        "home_team": "Inter",
                        "away_team": "Torino",
                        "home_score": 3,
                        "away_score": 0,
                        "home_xg": 2.1,
                        "away_xg": 0.4,
                        "scorers": [{"name": "Thuram", "team": "Inter", "goals": 2}],
                    }
                ]
            }
        ]
    }
    out = L.results_rounds(cal, played, ART, now=now)
    r14 = {m["match"]: m for m in out["rounds"][0]["matches"]}
    assert r14["Inter vs Torino"]["score"] == [3, 0] and r14["Inter vs Torino"]["score_source"] == "record"
    assert r14["Inter vs Torino"]["scorers"][0]["side"] == "home"
    assert r14["Milan vs Parma"]["score_source"] == "calendar" and r14["Milan vs Parma"]["xg"] is None
    assert r14["Roma vs Lazio"]["status"] == "awaiting" and r14["Roma vs Lazio"]["score"] is None
    assert out["current"] == 14 and out["rounds"][0]["played"] == 2 and out["rounds"][1]["played"] == 0


def test_a_move_between_two_serie_a_clubs_is_listed_once_and_kinds_come_from_the_fee_text():
    row = {"player": "Mario Gila", "from_club": "Lazio", "to_club": "Milan", "fee_eur": 30e6, "fee_text": "€30.00m"}
    transfers = {
        "season": "2026-2027",
        "clubs": {
            "Lazio": {
                "out": [row],
                "in": [{"player": "X", "from_club": "Genoa", "to_club": "Lazio", "fee_text": "End of loan"}],
            },
            "Milan": {
                "in": [dict(row)],
                "out": [
                    {
                        "player": "Y",
                        "from_club": "Milan",
                        "to_club": "Pisa",
                        "is_loan": True,
                        "fee_text": "Loan fee: €1.00m",
                        "fee_eur": 1e6,
                    }
                ],
            },
        },
    }
    out = L.window_moves(transfers, ART)
    assert out["count"] == 3
    kinds = {m["player"]: m["kind"] for m in out["moves"]}
    assert kinds == {"Mario Gila": "transfer", "X": "loan_end", "Y": "loan"}
    assert [m["player"] for m in out["top"]] == ["Mario Gila"]  # a loan fee is not a transfer fee
    assert next(m for m in out["moves"] if m["player"] == "X")["fee"] is None
    assert L.move_kind({"fee_text": "free transfer"}) == "free" and L.move_kind({"fee_text": "?"}) == "unknown"


def _lineup(passed):
    return {
        "predicted_xi": [{"name": "Thuram", "shirt_number": 9, "position": "F", "start_pct": 86.0}],
        "measured": {"passed": passed, "skill": 0.39},
        "formation": {
            "predicted": "3-5-2",
            "based_on_matches": 10,
            "alternatives": [{"formation": "3-5-2", "count": 8}],
        },
    }


def test_a_start_percentage_is_shown_only_while_the_line_up_gate_passes():
    assert L.predicted_xi(_lineup(True))["xi"][0]["start_pct"] == 86.0
    failed = L.predicted_xi(_lineup(False))
    assert failed["xi"][0]["start_pct"] is None and failed["gate_passed"] is False
    assert failed["formation_count"] == 8 and failed["formation_of"] == 10
    assert L.predicted_xi({}) is None


PRESS = {
    "source": "gazzetta.it",
    "captured_at": "2026-12-04T17:45:00+00:00",
    "hours_before_kickoff": 26.0,
    "formation": "3-5-2",
    "same_as_predicted": 1,
    "in_the_model": False,
    "out_rule": True,
    "eleven": [
        {"name": "Thuram", "player_id": 9, "in_predicted": True},
        {"name": "<b>Taremi</b>", "player_id": None, "in_predicted": False},
        {"name": "Frattesi", "player_id": 16, "in_predicted": False},
        {"player_id": 3, "in_predicted": False},  # a row with no name is no man of the page's eleven
    ],
}


def test_the_press_eleven_and_the_ties_before_the_match_reach_the_page_as_the_file_wrote_them():
    lineup = _lineup(True) | {
        "provisional": True,
        "ties_before": [{"date": "2026-12-09", "competition": "Champions League"}, "not a tie"],
        "press": PRESS,
    }
    out = L.predicted_xi(lineup)
    assert out["provisional"] is True
    assert out["ties_before"] == [{"date": "2026-12-09", "competition": "Champions League"}]
    assert out["press"] == {
        "served_at": [],
        "not_at_this_distance": False,
        "hours_before_kickoff": 26.0,
        "measured": None,  # this eleven was not made by the model that reads the page
        "source": "gazzetta.it",
        "captured_at": "2026-12-04T17:45:00+00:00",
        "formation": "3-5-2",
        "same": 1,
        "of": 3,
        "theirs_not_ours": ["<b>Taremi</b>", "Frattesi"],
        "in_the_model": False,  # the predictor's file says whether anything served reads the page
        "out_rule": True,
    }
    plain = L.predicted_xi(_lineup(True))
    assert plain["press"] is None and plain["ties_before"] == [] and plain["provisional"] is False
    for nothing in (None, "gazzetta", {"eleven": []}, {"eleven": [{"player_id": 1}]}):
        assert L.predicted_xi(_lineup(True) | {"press": nothing})["press"] is None

    # what reading the page is worth is what the predictor measured AT THIS CAPTURE'S DISTANCE from the kickoff
    # (it wrote it into the club's own block), never the gate's headline, which scores each match on its last
    # capture; and only beside an eleven that model made
    gate = {
        "ships": True, "ships_leads": [[18.0, 42.0], [42.0, 90.0]],
        "club_matches": 236, "eleven_right": 9.013, "record_model_eleven_right": 8.602,
    }  # fmt: skip
    at_26h = {"hours": [18.0, 42.0], "club_matches": 122, "eleven_right": 8.885, "record_model_eleven_right": 8.508}
    made = PRESS | {"in_the_model": True, "measured": at_26h}
    read = L.predicted_xi(lineup | {"press": made, "press_measured": gate})["press"]
    assert read["measured"] == {"club_matches": 122, "eleven_right": 8.885, "record_model_eleven_right": 8.508}
    assert read["served_at"] == [[18.0, 42.0], [42.0, 90.0]] and read["not_at_this_distance"] is False
    # the model is in use and did not make this eleven: the page was read at another distance, nearer or farther
    beside = L.predicted_xi(lineup | {"press": PRESS | {"measured": at_26h}, "press_measured": gate})["press"]
    assert beside["measured"] is None and beside["not_at_this_distance"] is True
    # in use at no distance, or not at all: nothing is said about distances
    for nowhere in (gate | {"ships_leads": []}, gate | {"ships": False}, gate | {"ships_leads": "18-42h"}, None):
        view = L.predicted_xi(lineup | {"press_measured": nowhere})["press"]
        assert view["not_at_this_distance"] is False and view["served_at"] == []
    # an eleven the model made with no measurement written beside it quotes none (never the headline's)
    bare = L.predicted_xi(lineup | {"press": PRESS | {"in_the_model": True}, "press_measured": gate})["press"]
    assert bare["measured"] is None


def test_the_next_match_carries_the_ou_model_and_nothing_of_the_1x2():
    up = {"match": "Inter vs Torino", "is_home": True, "over_2_5": 0.54, "home_win_prob": 0.7, "predicted_outcome": "H"}
    n = L.next_match("Inter", up, ART)
    assert n["over_2_5"] == 0.54 and n["opponent"]["name"] == "Torino"
    assert "home_win_prob" not in repr(n) and "predicted_outcome" not in repr(n)
    assert L.next_match("Inter", {}, ART) is None


def test_a_leader_needs_a_count_above_zero():
    out = L.leaders([{"name": "A", "goals": 0, "minutes": 90}, {"name": "B", "goals": None, "minutes": 100}])
    assert [(x["key"], x["name"]) for x in out] == [("minutes", "B")]


def test_form_is_newest_first():
    hist = [
        {"match_date": "2026-11-01", "opponent": "Torino", "result": "W"},
        {"match_date": "2026-12-01", "opponent": "Torino", "result": "L"},
    ]
    assert [r["result"] for r in L.form_rows(hist, ART)] == ["L", "W"]


# --- the endpoints, on the data the worktree holds (read only) -------------


@pytest.fixture(scope="module")
def client():
    from web import app as W

    return W.app.test_client()


def test_an_unknown_club_is_a_404_not_an_empty_page(client):
    r = client.get("/api/league/club/Nowhere%20FC")
    assert r.status_code == 404 and "Nowhere" in r.get_json()["error"]


def test_the_pages_render(client):
    for path in ("/league", "/league/results", "/league/window", "/league/Inter", "/league/Inter/Marcus%20Thuram"):
        assert client.get(path).status_code == 200, path


def test_the_table_endpoint_never_names_a_1x2_field(client):
    r = client.get("/api/league/table")
    if r.status_code != 200:
        pytest.skip("no overview on file")
    text = r.get_data(as_text=True)
    for word in ("predicted_outcome", "home_win_prob", "draw_prob", "away_win_prob"):
        assert word not in text


def test_only_this_seasons_clubs_are_marked_for_a_link():
    art = {**ART, "Frosinone": {"crest": "f.png", "color": "#ffff00"}}
    transfers = {
        "clubs": {
            "Inter": {
                "in": [
                    {"player": "Z", "from_club": "Frosinone", "to_club": "Inter", "fee_text": "€5.00m", "fee_eur": 5e6}
                ]
            }
        }
    }
    out = L.window_moves(transfers, art)
    assert out["art"]["Inter"]["league"] is True and out["art"]["Frosinone"]["league"] is False
    detail = {"player": {"team": "Inter"}, "career_history": [{"team": "Frosinone"}], "match_log": []}
    paid = L.player_payload(detail, art, "2026-2027", {"Inter"})
    assert paid["art"]["Frosinone"]["league"] is False and paid["art"]["Inter"]["league"] is True
