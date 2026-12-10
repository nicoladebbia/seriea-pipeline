"""/match/<slug> and /api/match-page/<slug> (web/match_page.py).

The Match page is cut from the readers the other pages use. These tests hold it
to the rules it was built on: a slug names the fixture still to play, else the
latest played meeting, and ``?date=`` pins one; the pick engine's line is
picks.json's, found by the clubs and the day (G5); the measured list is one
list with no 1X2 in it (G4); the practice book is paper, its 1X2 rows last and
named as the display model's; a played match shows the bets of THAT day only,
never a superseded row; the review states what happened beside the numbers the
ledger froze. Nothing here writes data/ or opens the network.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pandas as pd
import pytest

import web.app as W
from web import match_page as M

NOW = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Which fixture a slug is
# ---------------------------------------------------------------------------

FIXTURES = [
    {"match": "Milan vs Parma", "home_team": "Milan", "away_team": "Parma", "commence_time": "2027-04-18T18:45:00Z"},
    {"match": "Milan vs Parma", "home_team": "Milan", "away_team": "Parma", "commence_time": "2027-04-11T13:00:00Z"},
]
PLAYED = [
    {"home_team": "Milan", "away_team": "Parma", "date": "2025-12-06"},
    {"home_team": "Milan", "away_team": "Parma", "date": "2026-12-06"},
    {"home_team": "Parma", "away_team": "Milan", "date": "2026-04-01"},
]


def test_a_slug_is_the_next_fixture_of_the_pair_then_the_latest_meeting():
    found = M.resolve("milan-vs-parma", None, FIXTURES, PLAYED)
    assert found["source"] == "fixture" and found["date"] == "2027-04-11"
    found = M.resolve("milan-vs-parma", None, [], PLAYED)
    assert found == {"source": "record", "row": PLAYED[1], "date": "2026-12-06"}
    # the pair the other way round is another fixture
    assert M.resolve("parma-vs-milan", None, FIXTURES, PLAYED)["date"] == "2026-04-01"
    assert M.resolve("inter-vs-genoa", None, FIXTURES, PLAYED) is None


def test_a_date_pins_the_meeting_and_a_date_with_none_finds_nothing():
    assert M.resolve("milan-vs-parma", "2025-12-06", FIXTURES, PLAYED)["row"] is PLAYED[0]
    assert M.resolve("milan-vs-parma", "2027-04-18", FIXTURES, PLAYED)["source"] == "fixture"
    assert M.resolve("milan-vs-parma", "2024-01-01", FIXTURES, PLAYED) is None
    assert M._parse_day("2026-12-6x") is None and M._parse_day("2026-12-06") == "2026-12-06"


# ---------------------------------------------------------------------------
# G5: the pick engine's line is picks.json's, by the clubs and the day
# ---------------------------------------------------------------------------


def _angle(bet_type, selection, **kw):
    return {"bet_type": bet_type, "selection": selection, "probability_pct": 55.0, "odds": 2.1, **kw}


PICKS = {
    "picks": [
        {
            "home_team": "Venezia",
            "away_team": "Sassuolo",
            "date": "2026-04-30",
            "label": "LEAN",
            "pick": _angle("1x2 finale", "1"),
        },
        {
            "home_team": "Venezia",
            "away_team": "Sassuolo",
            "date": "2026-12-07",
            "label": "LEAN",
            "reason": "the most measured angle",
            "pick": _angle("Under/over", "Under 2.5", market_key="totals"),
            "alternatives": [
                _angle("1x2 finale", "2", market_key="h2h", in_band=True),
                _angle("Primo tempo / Finale", "X/2", in_band=True),
                _angle("Under/over", "Under 2.5", market_key="totals", in_band=True),  # the headline again
                _angle("Under/over", "Over 3.5", in_band=False),
            ],
            "exotic": [
                _angle(
                    "Tiri in porta",
                    "Over 0.5",
                    player="Berardi",
                    in_band=True,
                    price_source="the-odds-api.com",
                    priced_at="2026-12-07T14:30:00+00:00",
                )
            ],
        },
    ]
}


def test_the_headline_is_picks_json_for_this_day_not_another_meeting():
    entry = M.picks_entry(PICKS, "Venezia", "Sassuolo", "2026-12-07")
    head = M.headline_pick(entry)
    assert head["label"] == "LEAN" and head["selection"] == "Under 2.5" and head["kind"] == "ou"
    assert M.picks_entry(PICKS, "Venezia", "Sassuolo", "2026-12-08") is None
    assert M.picks_entry(PICKS, "Sassuolo", "Venezia", "2026-12-07") is None


def test_the_practice_book_is_paper_o_u_first_and_its_1x2_last_and_named():
    rows = M.paper_angles(M.picks_entry(PICKS, "Venezia", "Sassuolo", "2026-12-07"), NOW)
    kinds = [r["kind"] for r in rows]
    assert kinds == sorted(kinds, key={"ou": 0, "other": 1, "1x2": 2}.get)
    assert kinds[-1] == "1x2" and rows[-1]["label"] == "1X2 · paper, display model"
    # out of band rows are not in it, and the headline is not listed twice
    sels = [(r["bet_type"], r["selection"]) for r in rows]
    assert ("Under/over", "Over 3.5") not in sels
    assert sels.count(("Under/over", "Under 2.5")) == 1
    assert {r["money"] for r in rows} == {"paper"}
    by_player = {r["player"]: r for r in rows}
    # a live capture half an hour old can be taken; an undated price cannot, and says why
    assert by_player["Berardi"]["takeable"] is True and by_player["Berardi"]["why_not"] is None
    assert by_player[None]["takeable"] is False and by_player[None]["why_not"]


# ---------------------------------------------------------------------------
# G4: one measured list, tier A only, no 1X2
# ---------------------------------------------------------------------------


def test_the_measured_list_is_tier_a_with_the_who_makes_more_rows_and_no_1x2():
    markets = [
        {"bet_type": "1x2 finale", "selection": "1", "probability_pct": 48.0, "tier": "A", "source": "ensemble"},
        {"bet_type": "Vince o quasi", "selection": "Casa 1x", "probability_pct": 46.0, "tier": "A"},
        {"bet_type": "Vince o quasi", "selection": "Ospite 2x", "probability_pct": 47.0, "tier": "A"},
        {"bet_type": "Minuti", "selection": "Gol 0-15", "probability_pct": 30.0, "tier": "B"},
    ]
    comparative = [
        {"stat": "corners", "label": "Corners", "tier": "A", "home_more": 0.55, "level": 0.1, "away_more": 0.35, "n": 2020},
        {"stat": "yellow_cards", "label": "Yellow cards", "tier": "B", "home_more": 0.4, "level": 0.2, "away_more": 0.4},
    ]
    fams = M.measured_families(markets, [], comparative, "Venezia", "Sassuolo", {"A": "measured"})
    names = [f["family"] for f in fams]
    assert names == ["Win or almost", "More corners"]
    assert all(f["tier"] == "A" for f in fams)
    flat = [r for f in fams for r in f["rows"]]
    assert all("1x2" not in str(f["bet_type"]).lower() for f in fams)
    assert [r["label"] for r in fams[0]["rows"]] == ["Venezia 1x", "Sassuolo 2x"]
    assert [r["p"] for r in fams[1]["rows"]] == [55.0, 10.0, 35.0] and len(flat) == 5


def test_the_goal_ladder_is_the_o_u_models_rows_with_the_bet_lines_marked():
    markets = [
        {"source": "ou_blend", "selection": f"Over {line}", "probability_pct": p, "tier": "B"}
        for line, p in ((0.5, 93.0), (1.5, 69.0), (2.5, 49.0), (3.5, 27.0))
    ] + [{"source": "poisson", "selection": "Over 4.5", "probability_pct": 12.0}]
    ladder = M.goal_ladder(markets)
    assert [r["line"] for r in ladder] == [0.5, 1.5, 2.5, 3.5]  # 4.5 from another source is not the model's
    assert [r["line"] for r in ladder if r["bet_line"]] == [1.5, 2.5]


# ---------------------------------------------------------------------------
# After the whistle: this fixture's bets, and what happened
# ---------------------------------------------------------------------------


def test_a_played_matchs_bets_are_that_days_and_never_a_superseded_row():
    rows = [
        {"match": "Milan vs Parma", "date": "2026-12-06", "market": "O/U 1.5", "selection": "Over 1.5", "status": "lost"},
        {"match": "Milan vs Parma", "date": "2026-12-06", "market": "O/U 2.5", "selection": "Over 2.5", "status": "superseded"},
        {"match": "Milan vs Parma", "date": "2025-12-06", "market": "O/U 1.5", "selection": "Over 1.5", "status": "won"},
        {"match": "Milan vs Parma", "market": "O/U 1.5", "selection": "Over 1.5", "status": "won"},  # no date: nobody's
        {"match": "Inter vs Parma", "date": "2026-12-06", "market": "O/U 1.5", "selection": "Over 1.5", "status": "won"},
    ]
    out = M.fixture_bets(rows, "Milan vs Parma", "2026-12-06", "real")
    assert [(b["selection"], b["status"], b["money"]) for b in out] == [("Over 1.5", "lost", "real")]


def test_the_review_states_what_landed_beside_the_frozen_numbers():
    entry = {"ou": {"1.5": {"served": 0.738}, "2.5": {"served": 0.532}}, "ensemble": {"home": 0.84, "draw": 0.09, "away": 0.07}}
    r = M.review(entry, (1, 0))
    assert r["total_goals"] == 1 and r["outcome"] == "H" and r["on_file"] is True
    assert [(x["line"], x["over_landed"], x["model_over"]) for x in r["lines"]] == [(1.5, False, 0.738), (2.5, False, 0.532)]
    nothing = M.review(None, (2, 1))
    assert nothing["on_file"] is False and nothing["one_x_two"] is None
    assert [x["over_landed"] for x in nothing["lines"]] == [True, True]
    assert all(x["model_over"] is None for x in nothing["lines"])  # missing is None, never 0
    assert M.review(entry, None) is None


def test_the_state_follows_the_clock_then_the_record():
    assert M.state_of("live", False) == "live" and M.state_of("half_time", False) == "live"
    assert M.state_of(None, True) == "post" and M.state_of("completed", False) == "post"
    assert M.state_of("upcoming", False) == "pre" and M.state_of(None, False) == "pre"


def test_a_journal_that_cannot_be_read_is_said_never_no_bets(tmp_path):
    p = tmp_path / "bet_journal.json"
    p.write_text('{"bets": {"a": {"match": "Milan vs Parma"')  # cut off mid-write
    rows, why = M.journal_rows(p)
    assert rows == [] and why and "could not be read" in why
    assert M.journal_rows(tmp_path / "absent.json") == ([], None)


# ---------------------------------------------------------------------------
# The routes, on a tree in tmp_path
# ---------------------------------------------------------------------------


@pytest.fixture
def played_tree(tmp_path, monkeypatch):
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    pd.DataFrame(
        [
            {
                "match_date": d,
                "league": "serie_a",
                "home_team": "Milan",
                "away_team": "Parma",
                "home_score": hs,
                "away_score": as_,
                "home_ht_score": 0,
                "away_ht_score": 0,
                "kickoff_time": "19:45",
                "venue": "San Siro",
                "matchweek": 14,
                "season": s,
            }
            for d, hs, as_, s in (("2025-12-06", 3, 2, "2025-2026"), ("2026-12-06", 1, 0, "2026-2027"))
        ]
    ).to_parquet(parsed / "matches.parquet")
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions" / "component_ledger.json").write_text(
        json.dumps({"matches": {"2026-12-06_Milan_Parma": {"ou": {"1.5": {"served": 0.738}}}}})
    )
    journal = tmp_path / "bet_journal.json"
    journal.write_text(json.dumps({"bets": {
        "a": {"match": "Milan vs Parma", "date": "2026-12-06", "market": "O/U 1.5", "selection": "Over 1.5", "status": "lost", "stake": 10, "profit": -10},
        "b": {"match": "Milan vs Parma", "date": "2025-12-06", "market": "O/U 1.5", "selection": "Over 1.5", "status": "won"},
    }}))
    import scripts.betting.bet_journal as BJ
    import scripts.betting.picks as P

    monkeypatch.setattr(W, "DATA_DIR", tmp_path)
    monkeypatch.setattr(BJ, "JOURNAL_PATH", journal)
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", tmp_path / "picks_journal.json")
    monkeypatch.setattr(W, "_dashboard_payload", lambda: {"matches": []})
    monkeypatch.setattr(W, "_match_clock_payload", lambda: {"matches": {}})
    monkeypatch.setattr(W, "_get_standings", lambda league: {"standings": {"Milan": {"position": 4, "points": 33}}})
    M._RECORD_CACHE.update({"key": None, "rows": []})
    yield tmp_path
    M._RECORD_CACHE.update({"key": None, "rows": []})


def test_a_played_meeting_is_served_with_its_result_review_and_own_bets(played_tree):
    r = W.app.test_client().get("/api/match-page/milan-vs-parma")
    assert r.status_code == 200
    d = r.get_json()
    assert d["state"] == "post" and d["date"] == "2026-12-06"
    assert d["canonical"] == "/match/milan-vs-parma?date=2026-12-06"
    assert d["result"]["score"] == [1, 0] and d["result"]["record_url"] == "/api/match/2026-12-06/Milan/Parma"
    assert d["review"]["lines"][0]["model_over"] == 0.738 and d["review"]["lines"][1]["model_over"] is None
    assert [(b["selection"], b["status"]) for b in d["bets"]] == [("Over 1.5", "lost")]
    assert d["fixture"]["home"]["position"] == 4 and d["fixture"]["away"]["position"] is None
    assert d["fixture"]["kickoff_utc"] == "2026-12-06T19:45:00Z"
    assert "money" not in d and "paper_angles" not in d  # nothing of a fixture still to play


def test_a_date_serves_last_seasons_meeting_with_last_seasons_bets(played_tree):
    d = W.app.test_client().get("/api/match-page/milan-vs-parma?date=2025-12-06").get_json()
    assert d["result"]["score"] == [3, 2] and d["review"]["on_file"] is False
    assert [b["status"] for b in d["bets"]] == ["won"]


def test_an_unknown_pair_is_a_page_and_a_404_payload_that_says_so(played_tree):
    c = W.app.test_client()
    page = c.get("/match/nobody-vs-nothing")
    assert page.status_code == 200 and b"/api/match-page/" in page.data
    r = c.get("/api/match-page/nobody-vs-nothing")
    assert r.status_code == 404 and r.get_json()["error"] == "no fixture of this pair on file"


def test_the_match_link_every_page_draws_opens_this_page():
    from pathlib import Path

    js = (Path(W.__file__).parent / "static" / "js" / "notturna.js").read_text()
    assert "match: (slug) => `/match/${encodeURIComponent(slug)}`" in js
    assert "/match/<match_slug>" in {r.rule for r in W.app.url_map.iter_rules()}


def test_a_fixture_is_served_from_the_readers_and_a_get_writes_nothing(tmp_path, monkeypatch):
    """The money row is the gate's O/U verdict, the headline is picks.json's
    (never the per-request pick of /api/match-markets), the measured list
    holds no 1X2, and serving the page re-takes no gate and writes no file."""
    from scripts.betting import risk_controls
    from web import crests

    def no_retake(*a, **k):
        raise AssertionError("a GET of the match page re-took the risk gates")

    monkeypatch.setattr(risk_controls, "read_gates", no_retake)
    monkeypatch.setattr(risk_controls, "check_risk_gates", no_retake)
    monkeypatch.setattr(crests, "art", lambda club: {"crest": None, "color": None})
    row = {
        "match": "Venezia vs Sassuolo",
        "home_team": "Venezia",
        "away_team": "Sassuolo",
        "league": "serie_a",
        "commence_time": "2026-12-07T17:30:00Z",
        "probabilities": {"home": 0.48, "draw": 0.21, "away": 0.31},
        "ou": {"line": 2.5, "model_over": 0.493, "market_over": 0.541, "bet": {"status": "no_edge", "edge_pct": -5.45}},
        "component_methods": {"over_under_ml": {"1.5": 0.69, "2.5": 0.493}},
    }
    monkeypatch.setattr(W, "_dashboard_payload", lambda: {"matches": [row]})
    monkeypatch.setattr(W, "_match_clock_payload", lambda: {"matches": {}})
    monkeypatch.setattr(W, "_get_standings", lambda league: {"standings": {}})
    monkeypatch.setattr(W, "_comparative_rows", lambda h, a, d: [])
    markets = {
        "markets": [
            {"bet_type": "1x2 finale", "selection": "1", "probability_pct": 48.0, "tier": "A", "source": "ensemble"},
            {"bet_type": "Under/over", "selection": "Over 2.5", "probability_pct": 49.3, "tier": "B", "source": "ou_blend"},
            {"bet_type": "Vince o quasi", "selection": "Casa 1x", "probability_pct": 46.0, "tier": "A"},
        ],
        "pick": {"label": "VALUE", "selection": "a per-request pick"},
        "tiers": {"A": "measured"},
        "counts": {"markets": 3},
    }
    monkeypatch.setitem(W.app.view_functions, "api_match_markets", lambda slug: W.jsonify(markets))
    (tmp_path / "upcoming").mkdir()
    (tmp_path / "upcoming" / "picks.json").write_text(json.dumps({"generated_at": "2026-12-07T12:00:00+00:00", **PICKS}))
    (tmp_path / "parsed").mkdir()
    monkeypatch.setattr(W, "DATA_DIR", tmp_path)
    monkeypatch.setattr(W, "UPCOMING_DIR", tmp_path / "upcoming")
    monkeypatch.setattr(W, "BETTING_DIR", tmp_path)
    import scripts.betting.bet_journal as BJ
    import scripts.betting.picks as P

    monkeypatch.setattr(BJ, "JOURNAL_PATH", tmp_path / "bet_journal.json")
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", tmp_path / "picks_journal.json")
    M._RECORD_CACHE.update({"key": None, "rows": []})
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    d = W.app.test_client().get("/api/match-page/venezia-vs-sassuolo").get_json()
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before
    assert d["state"] == "pre" and d["date"] == "2026-12-07"
    assert d["money"]["ou"]["line"] == 2.5 and d["money"]["bet"]["status"] == "no_edge"
    assert "probabilities" not in json.dumps(d["money"]) and "1x2" not in json.dumps(d["money"]).lower()
    assert d["pick"]["selection"] == "Under 2.5" and "per-request" not in json.dumps(d)
    assert [f["family"] for f in d["measured"]["families"]] == ["Win or almost"]
    assert [r["line"] for r in d["goals"]["ladder"]] == [2.5]
    assert d["paper_angles"][-1]["kind"] == "1x2"
    assert d["one_x_two"]["home"] == 0.48 and d["picks_generated_at"] == "2026-12-07T12:00:00+00:00"
    M._RECORD_CACHE.update({"key": None, "rows": []})
