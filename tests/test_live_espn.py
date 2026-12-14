"""ESPN live fallback — parsed against real specimens (tests/fixtures/espn/, 2026-09-05).

* scoreboard_ita1_2026-09-05.json — three Serie A fixtures, one in play.
* summary_401874939.json — Fiorentina 1-2 Torino (goals with assists, subs, HT/FT).
* summary_401874937.json — Inter vs Napoli (adds a yellow card).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.data import live_espn
from scripts.data.live_espn import find_event, parse_boxscore, parse_key_events

FIXTURES = Path(__file__).parent / "fixtures" / "espn"


def _load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def board():
    return _load("scoreboard_ita1_2026-09-05.json")


@pytest.fixture
def fio_tor():
    return _load("summary_401874939.json")


@pytest.fixture
def inter_napoli():
    return _load("summary_401874937.json")


# ---------------------------------------------------------------- lookup

def test_odds_api_names_find_the_espn_event(board):
    ev = find_event("AS Roma", "Atalanta BC", board)
    assert ev and ev["id"] == "401874781"


def test_pipeline_names_find_the_same_event(board):
    assert find_event("Roma", "Atalanta", board)["id"] == "401874781"


def test_reversed_fixture_is_not_a_match(board):
    assert find_event("Atalanta BC", "AS Roma", board) is None


def test_unknown_fixture_is_none(board):
    assert find_event("Milan", "Como", board) is None


# ---------------------------------------------------------------- events

def _home_id(summary):
    comps = summary["header"]["competitions"][0]["competitors"]
    return next(c["team"]["id"] for c in comps if c["homeAway"] == "home")


def test_events_are_newest_first_and_noise_is_dropped(fio_tor):
    ev = parse_key_events(fio_tor["keyEvents"], _home_id(fio_tor))
    types = [e["type"] for e in ev]
    assert "kickoff" not in types and "start-delay" not in types
    assert ev[0] == {"type": "period", "period": "ft", "minute": 90, "added_time": 5, "is_home": None}
    assert ev[-1]["type"] == "substitution" and ev[-1]["minute"] == 24


def test_goal_carries_scorer_assist_side_and_type(fio_tor):
    goals = [e for e in parse_key_events(fio_tor["keyEvents"], _home_id(fio_tor)) if e["type"] == "goal"]
    assert [g["minute"] for g in goals] == [82, 74, 47]  # newest first, from the specimen
    first = goals[-1]
    assert first["player"] == "Mateo Pellegrino" and first["assist"] == "Radu Dragusin"
    assert first["is_home"] is True and first["goal_type"] == "regular"
    volley = goals[0]
    assert volley["player"] == "Ch\u00e9 Adams" and volley["is_home"] is False


def test_substitution_order_is_in_then_out(fio_tor):
    sub = [e for e in parse_key_events(fio_tor["keyEvents"], _home_id(fio_tor)) if e["type"] == "substitution"][-1]
    assert sub["player_in"] == "Cher Ndour"
    assert sub["player_out"] == "Christ Inao Oula\u00ef"


def test_yellow_card(inter_napoli):
    cards = [e for e in parse_key_events(inter_napoli["keyEvents"], _home_id(inter_napoli)) if e["type"] == "card"]
    assert cards and all(c["card_type"] == "yellow" for c in cards)
    assert any(c["player"] == "Antonio Vergara" and c["is_home"] is False for c in cards)


def test_half_time_marker_and_stoppage_minute(fio_tor):
    ht = [e for e in parse_key_events(fio_tor["keyEvents"], _home_id(fio_tor)) if e.get("period") == "ht"][0]
    assert (ht["minute"], ht["added_time"]) == (45, 5)


def test_minute_parser_forms():
    assert live_espn._minute({"displayValue": "45'+5'"}) == (45, 5)
    assert live_espn._minute({"displayValue": "47'"}) == (47, 0)
    assert live_espn._minute({"displayValue": "", "value": 2819.0}) == (46, 0)
    assert live_espn._minute(None) == (0, 0)


# ---------------------------------------------------------------- stats

def test_boxscore_maps_every_card_stat_with_numbers(fio_tor):
    st = parse_boxscore(fio_tor["boxscore"])
    for key in ("possession", "shots", "shots_on_target", "blocked_shots", "corners",
                "fouls", "saves", "tackles", "clearances", "yellow_cards", "red_cards"):
        assert key in st, key
        assert isinstance(st[key]["home"], (int, float)) and isinstance(st[key]["away"], (int, float)), key
    assert st["possession"]["home"] + st["possession"]["away"] in (99, 100, 101)


def test_boxscore_absent_stats_are_omitted():
    assert parse_boxscore({"teams": [{"homeAway": "home", "statistics": [{"name": "saves", "displayValue": "2"}]},
                                     {"homeAway": "away", "statistics": []}]}) == {"saves": {"home": 2, "away": None}}


# ---------------------------------------------------------------- fetch shape

def test_fetch_returns_monitor_shape_without_network(monkeypatch, board, fio_tor):
    monkeypatch.setattr(live_espn, "_scoreboard", lambda slug, date=None: board if slug == "ita.1" else None)
    monkeypatch.setattr(live_espn, "_get_json", lambda url: fio_tor if "summary" in url else None)
    out = live_espn.fetch_live_data_for_match("Fiorentina", "Torino")
    assert out["source"] == "espn" and out["espn_id"] == "401874939"
    assert out["fetched"] == {"events": True, "statistics": True, "player_stats": False}
    assert out["events"][0]["type"] == "period" and out["statistics"]["shots"]["home"] > 0
    assert live_espn.fetch_live_data_for_match("Milan", "Como") is None


# ---------------------------------------------------------------- score / clock

def test_summary_carries_score_and_clock(monkeypatch, board, fio_tor):
    monkeypatch.setattr(live_espn, "_scoreboard", lambda slug, date=None: board if slug == "ita.1" else None)
    monkeypatch.setattr(live_espn, "_get_json", lambda url: fio_tor if "summary" in url else None)
    out = live_espn.fetch_live_data_for_match("Fiorentina", "Torino")
    assert out["score"] == [1, 2] and out["clock"] == "FT" and out["state"] == "post"


def test_refusal_pauses_every_espn_call(monkeypatch):
    class Resp:
        status_code = 429
        def json(self): return {}
    monkeypatch.setattr(live_espn, "_backoff_until", 0.0)
    monkeypatch.setattr(live_espn.cffi_requests, "get", lambda *a, **k: Resp())
    assert live_espn._get_json("https://x/1") is None
    calls = []
    monkeypatch.setattr(live_espn.cffi_requests, "get", lambda *a, **k: calls.append(1))
    assert live_espn._get_json("https://x/2") is None
    assert calls == []  # paused: no request was made


# ---------------------------------------------------------------- own goals, penalties, score

def _ke(slug, team_id, players=(), clock="60'"):
    return {"type": {"type": slug}, "clock": {"displayValue": clock}, "team": {"id": team_id},
            "participants": [{"athlete": {"displayName": p}} for p in players]}


def test_own_goal_is_stored_on_the_scorers_side_so_the_opponent_is_credited():
    # Specimen: "Own Goal by Redouane Halhal, Venezia." carries team=AC Milan (home, id 1)
    ev = parse_key_events([_ke("own-goal", "1", ["Redouane Halhal"])], home_id="1")[0]
    assert ev["goal_type"] == "ownGoal" and ev["is_home"] is False  # scorer plays for the away side
    assert live_espn.score_from_events([ev]) == [1, 0]                # ...and the home side is credited


def test_penalty_scored_is_a_goal_and_missed_is_not():
    evs = parse_key_events([_ke("penalty---scored", "1", ["A"]), _ke("penalty---missed", "1", ["B"])], home_id="1")
    assert [e["type"] for e in evs] == ["goal"] and evs[0]["goal_type"] == "penalty"


def test_red_card():
    ev = parse_key_events([_ke("red-card", "2", ["João Gomes"])], home_id="1")[0]
    assert ev == {"type": "card", "minute": 60, "added_time": 0, "is_home": False, "player": "João Gomes", "card_type": "red",
                  "clock": "60'"}


def test_score_never_trails_the_goal_events(monkeypatch, board):
    """Header still says 1-1 while keyEvents already carry the 89' goal → board shows 2-1."""
    summary = {"header": {"competitions": [{"competitors": [
                   {"homeAway": "home", "team": {"id": "1"}, "score": "1"},
                   {"homeAway": "away", "team": {"id": "2"}, "score": "1"}],
                   "status": {"type": {"detail": "89'", "state": "in"}}}]},
               "keyEvents": [_ke("goal", "2", ["X"], "47'"), _ke("goal", "1", ["Y"], "60'"), _ke("goal---header", "1", ["Z"], "89'")],
               "boxscore": {"teams": []}}
    monkeypatch.setattr(live_espn, "_scoreboard", lambda slug, date=None: board if slug == "ita.1" else None)
    monkeypatch.setattr(live_espn, "_get_json", lambda url: summary if "summary" in url else None)
    out = live_espn.fetch_live_data_for_match("AS Roma", "Atalanta BC")
    assert out["score"] == [2, 1] and out["state"] == "in"


# ---------------------------------------------------------------- per-player (rosters)

@pytest.fixture
def roma():
    return _load("summary_401874781.json")


def test_rosters_give_both_sides_with_sofascore_key_names(roma):
    ps = live_espn.parse_rosters(roma["rosters"], parse_key_events(roma["keyEvents"], "104"), 90)
    assert len(ps["home"]) == 23 and len(ps["away"]) == 23
    svilar = next(p for p in ps["home"] if p["name"] == "Mile Svilar")
    assert svilar["position"] == "G" and svilar["substitute"] is False and svilar["saves"] == 1
    assert svilar["goals_conceded"] == 1 and "passes" not in svilar  # absent stats stay absent
    castro = next(p for p in ps["home"] if p["name"] == "Santiago Castro")
    assert castro["substitute"] is True and castro["subbed_in"] is True and castro["shots"] == 4


def test_minutes_are_derived_from_substitutions_and_the_clock(roma):
    home_id = next(c["team"]["id"] for c in roma["header"]["competitions"][0]["competitors"] if c["homeAway"] == "home")
    events = parse_key_events(roma["keyEvents"], home_id)
    ps = live_espn.parse_rosters(roma["rosters"], events, 90)
    by = {live_espn._fold(p["name"]): p for side in ps.values() for p in side}
    assert by["mile svilar"]["minutes_played"] == 90                  # starter, never subbed
    assert by["evan ndicka"]["minutes_played"] == 67                  # off at 67'
    assert by["leonardo balerdi"]["minutes_played"] == 90 - 67        # on at 67'
    assert by["rodrigo mora"]["minutes_played"] == 54                 # off at 54' (Soulé on)
    assert by["matias soule"]["minutes_played"] == 90 - 54
    unused = [p for p in ps["home"] if p["substitute"] and not p["subbed_in"]]
    assert unused and all(p["minutes_played"] == 0 for p in unused)


def test_accent_variants_between_roster_and_events_still_join():
    # roster "Matìas Soulè" / events "Matias Soulè" (real ESPN inconsistency, 2026-09-05)
    player = {"name": "Matìas Soulè", "substitute": True, "subbed_in": True, "subbed_out": False}
    events = [{"type": "substitution", "minute": 54, "player_in": "Matias Soulè", "player_out": "Rodrigo Mora"}]
    assert live_espn._minutes_played(player, events, 80) == 26


def test_fetch_carries_player_stats_and_flags_them(monkeypatch, board, roma):
    monkeypatch.setattr(live_espn, "_scoreboard", lambda slug, date=None: board if slug == "ita.1" else None)
    monkeypatch.setattr(live_espn, "_get_json", lambda url: roma if "summary" in url else None)
    out = live_espn.fetch_live_data_for_match("AS Roma", "Atalanta BC")
    assert out["fetched"]["player_stats"] is True and len(out["player_stats"]["away"]) == 23


def test_running_clock_minutes_on_a_real_in_progress_specimen():
    # Sporting CP vs Nacional captured live at 84' (2026-09-05): 9 substitutions in.
    s = _load("summary_401885449_live84.json")
    comp = s["header"]["competitions"][0]
    home_id = next(c["team"]["id"] for c in comp["competitors"] if c["homeAway"] == "home")
    events = parse_key_events(s["keyEvents"], home_id)
    ps = live_espn.parse_rosters(s["rosters"], events, 84)
    by = {live_espn._fold(p["name"]): p for side in ps.values() for p in side}
    assert by["maxi araujo"]["minutes_played"] == 78 and by["maxi araujo"]["subbed_out"]
    assert by["georgios vagiannidis"]["minutes_played"] == 84 - 78 and by["georgios vagiannidis"]["subbed_in"]
    assert by["leo santos"]["minutes_played"] == 45
    starters = [p for p in ps["home"] if not p["substitute"] and not p["subbed_out"]]
    assert starters and all(p["minutes_played"] == 84 for p in starters)
    unused = [p for p in ps["away"] if p["substitute"] and not p["subbed_in"]]
    assert unused and all(p["minutes_played"] == 0 for p in unused)


def test_a_sent_off_player_stops_at_the_card(roma):
    # Gaetano's red came at 90'+7' — stoppage is ignored, so the fixture caps at 90 ...
    home_id = next(c["team"]["id"] for c in roma["header"]["competitions"][0]["competitors"] if c["homeAway"] == "home")
    events = parse_key_events(roma["keyEvents"], home_id)
    red = next(e for e in events if e["type"] == "card" and e["card_type"] == "red")
    ps = live_espn.parse_rosters(roma["rosters"], events, 90)
    by = {live_espn._fold(p["name"]): p for side in ps.values() for p in side}
    assert red["minute"] == 90 and by[live_espn._fold(red["player"])]["minutes_played"] == 90
    # ... and a mid-match red stops the clock for a starter and for a sub alike.
    starter = {"name": "Gianluca Gaetano", "substitute": False, "subbed_in": False, "subbed_out": False}
    early = [{"type": "card", "card_type": "red", "minute": 61, "player": "Gianluca Gaetano"}]
    assert live_espn._minutes_played(starter, early, 88) == 61
    sub = {"name": "Santiago Castro", "substitute": True, "subbed_in": True, "subbed_out": False}
    sub_events = [{"type": "substitution", "minute": 63, "player_in": "Santiago Castro", "player_out": "X"},
                  {"type": "card", "card_type": "red", "minute": 75, "player": "Santiago Castro"}]
    assert live_espn._minutes_played(sub, sub_events, 88) == 12


# ─── referee from the summary ────────────────────────────────────────────────

def test_referee_from_summary_names_the_referee_only_after_the_match():
    """Specimen 2026-09-05: gameInfo.officials carries the Referee once the match
    is post; pre-kickoff it is empty; other officials (VAR, assistants) are not
    the referee."""
    post = {"gameInfo": {"officials": [
        {"fullName": "Marco Guida", "position": {"name": "Assistant Referee"}},
        {"fullName": "Davide Massa", "displayName": "Davide Massa", "position": {"name": "Referee"}}]}}
    assert live_espn.referee_from_summary(post) == "Davide Massa"
    assert live_espn.referee_from_summary({"gameInfo": {"officials": []}}) is None
    assert live_espn.referee_from_summary({}) is None
    assert live_espn.referee_from_summary(None) is None
    assert live_espn.referee_from_summary({"gameInfo": {"officials": [{"fullName": "  ", "position": {"name": "Referee"}}]}}) is None


def test_match_referee_walks_scoreboard_event_summary(monkeypatch, board):
    calls = []
    monkeypatch.setattr(live_espn, "_scoreboard", lambda slug, date=None: calls.append(("board", slug, date)) or board)
    monkeypatch.setattr(live_espn, "_get_json", lambda url: calls.append(("json", url)) or {
        "gameInfo": {"officials": [{"fullName": "Simone Sozza", "position": {"name": "Referee"}}]}})
    ev = board["events"][0]
    comp = ev["competitions"][0]
    home = next(c for c in comp["competitors"] if c["homeAway"] == "home")["team"]["displayName"]
    away = next(c for c in comp["competitors"] if c["homeAway"] == "away")["team"]["displayName"]
    assert live_espn.match_referee("serie_a", "2026-09-05", home, away) == "Simone Sozza"
    assert calls[0] == ("board", "ita.1", "20260905") and f"event={ev['id']}" in calls[1][1]
    # unknown league, unknown fixture, no date: None without a request
    assert live_espn.match_referee("ligue_1", "2026-09-05", home, away) is None
    assert live_espn.match_referee("serie_a", "2026-09-05", "Nowhere", "Nobody") is None
    assert live_espn.match_referee("serie_a", "", home, away) is None


# ─── first-half score from the summary ───────────────────────────────────────

def _h1_summary(state, key_events):
    return {"header": {"competitions": [{"status": {"type": {"state": state}},
                                         "competitors": [{"homeAway": "home", "team": {"id": "109"}},
                                                         {"homeAway": "away", "team": {"id": "239"}}]}]},
            "keyEvents": key_events}


def _h1_ke(slug, clock, team_id):
    return {"type": {"type": slug}, "clock": {"displayValue": clock}, "team": {"id": team_id}, "participants": []}


def test_first_half_from_summary_counts_goals_up_to_45_plus_stoppage_and_only_when_post():
    events = [_h1_ke("goal", "12'", "109"),          # home, 1H
              _h1_ke("goal", "45'+3'", "239"),       # away, 1H stoppage
              _h1_ke("own-goal", "30'", "239"),      # ESPN's team is the BENEFICIARY (away): an away goal
              _h1_ke("goal", "47'", "109"),          # 2H
              _h1_ke("yellow-card", "20'", "239")]
    assert live_espn.first_half_from_summary(_h1_summary("post", events)) == (1, 2)
    assert live_espn.first_half_from_summary(_h1_summary("in", events)) is None
    assert live_espn.first_half_from_summary(_h1_summary("post", [])) == (0, 0)
    assert live_espn.first_half_from_summary(None) is None
    assert live_espn.first_half_from_summary({"header": {"competitions": [{"status": {"type": {"state": "post"}}}]}}) is None


# --- post-match record: incidents + team stats for the matchday updater ----

def _pm_ke(slug, clock, team_id, *names):
    return {"type": {"type": slug}, "clock": {"displayValue": clock}, "team": {"id": team_id},
            "participants": [{"athlete": {"displayName": n}} for n in names]}


def _pm_summary(state, key_events, linescores=((1, 2), (3, 1))):
    (h1, h2), (a1, a2) = linescores
    return {"header": {"competitions": [{"status": {"type": {"state": state}},
                                         "competitors": [
                                             {"homeAway": "home", "team": {"id": "109"},
                                              "linescores": [{"displayValue": str(h1)}, {"displayValue": str(h2)}]},
                                             {"homeAway": "away", "team": {"id": "239"},
                                              "linescores": [{"displayValue": str(a1)}, {"displayValue": str(a2)}]}]}]},
            "keyEvents": key_events,
            "boxscore": {"teams": [
                {"homeAway": "home", "statistics": [{"name": "possessionPct", "displayValue": "37.6"},
                                                    {"name": "totalShots", "displayValue": "11"}]},
                {"homeAway": "away", "statistics": [{"name": "possessionPct", "displayValue": "62.4"},
                                                    {"name": "totalShots", "displayValue": "20"}]}]}}


def test_incident_rows_from_summary_use_the_sofascore_schema_and_credit_own_goals_to_the_beneficiary():
    """A Sofascore goal row's is_home is the side CREDITED (verified on the
    parquet: Comuzzo's own goal for Fiorentina at home is is_home=False).
    parse_key_events stores the scorer's side for the live card; the parquet
    row must flip it back. Player ids are name-derived so the bench-goal join
    (goal player_id == sub player_in_id) still works and never joins on ''."""
    events = [_pm_ke("goal", "19'", "109", "Milutin Osmajic", "Lorenzo Colombo"),
              _pm_ke("own-goal", "30'", "239", "Leo Østigard"),           # home defender, credited to away
              _pm_ke("penalty---scored", "45'+2'", "239", "Nico Paz"),
              _pm_ke("yellow-card", "36'", "109", "Djibril Sow"),
              _pm_ke("red-card", "70'", "239", "Martin Baturina"),
              _pm_ke("substitution", "66'", "239", "Moise Kean", "Anastasios Douvikas"),
              _pm_ke("halftime", "45'", "")]
    rows = live_espn.incident_rows_from_summary(_pm_summary("post", events), 16285001)
    by = {(r["incident_type"], r["player_name"]): r for r in rows}
    assert len(rows) == 6 and all(r["source"] == "espn" and r["match_id"] == 16285001 for r in rows)
    g = by[("goal", "Milutin Osmajic")]
    assert g["is_home"] is True and g["goal_type"] == "regular" and g["incident_class"] == "regular"
    assert g["assist_player"] == "Lorenzo Colombo" and g["player_id"] == "espn:milutin osmajic"
    og = by[("goal", "Leo Østigard")]
    assert og["is_home"] is False and og["goal_type"] == "ownGoal"      # credited side, like Sofascore
    pen = by[("goal", "Nico Paz")]
    assert pen["goal_type"] == "penalty" and pen["minute"] == 45 and pen["added_time"] == 2
    assert by[("card", "Djibril Sow")]["card_type"] == "yellow" and by[("card", "Martin Baturina")]["card_type"] == "red"
    sub = by[("substitution", "Anastasios Douvikas")]                   # player_name = the player OFF
    assert sub["player_in_name"] == "Moise Kean" and sub["player_in_id"] == "espn:moise kean"
    assert sub["incident_class"] == "regular" and sub["player_id"] == "espn:anastasios douvikas"
    assert live_espn.incident_rows_from_summary(_pm_summary("in", events), 1) == []
    assert live_espn.incident_rows_from_summary(None, 1) == []


def test_half_time_and_boxscore_read_the_post_match_summary():
    s = _pm_summary("post", [], linescores=((1, 0), (3, 1)))
    assert live_espn.half_time_from_summary(s) == (1, 3)
    assert live_espn.half_time_from_summary(_pm_summary("in", [])) is None
    no_lines = _pm_summary("post", [_pm_ke("goal", "12'", "109", "X")])
    for c in no_lines["header"]["competitions"][0]["competitors"]:
        c.pop("linescores")
    assert live_espn.half_time_from_summary(no_lines) == (1, 0)          # counted from the goals
    box = live_espn.boxscore_by_side(s["boxscore"])
    assert box["home"]["possessionPct"] == 37.6 and box["away"]["totalShots"] == 20


def test_post_match_summary_caches_only_finished_matches(monkeypatch):
    calls = []
    state = {"v": "in"}
    monkeypatch.setattr(live_espn, "_summary_for", lambda *a: (calls.append(a), _pm_summary(state["v"], []))[1])
    live_espn._POST_SUMMARIES.clear()
    assert live_espn.post_match_summary("serie_a", "2026-09-04", "Genoa", "Como") is None
    state["v"] = "post"
    assert live_espn.post_match_summary("serie_a", "2026-09-04", "Genoa", "Como") is not None
    assert live_espn.post_match_summary("serie_a", "2026-09-04", "Genoa", "Como") is not None
    assert len(calls) == 2                                               # in-play never cached, post cached
    live_espn._POST_SUMMARIES.clear()


# ---------------------------------------------------------------------------
# The monitor's slow cycle: one call for every match on the pitch
# ---------------------------------------------------------------------------


def _payload(home, away, date=None):
    return {"espn_id": "1", "events": [{"type": "goal"}], "statistics": {"shots": {"home": 3, "away": 1}},
            "player_stats": {}, "fetched": {"events": True, "statistics": True, "player_stats": False},
            "source": "espn", "fetched_at": "y"}


def test_no_match_keys_makes_no_request(monkeypatch):
    import scripts.data.live_espn as mod

    def boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("asked ESPN with no match on the pitch")

    monkeypatch.setattr(mod, "fetch_live_data_for_match", boom)
    assert mod.fetch_live_data_for_matches([]) == {} and mod.LAST_ERRORS == {}


def test_a_match_espn_does_not_answer_for_is_omitted_with_a_reason_not_blanked(monkeypatch):
    """The monitor overwrites live events only for keys present in the result:
    an omission keeps the match's last good data, and the reason is on file."""
    import scripts.data.live_espn as mod

    monkeypatch.setattr(mod, "fetch_live_data_for_match",
                        lambda home, away, date=None: _payload(home, away) if home == "Roma" else None)
    monkeypatch.setattr(mod, "_backoff_until", 0.0)
    out = mod.fetch_live_data_for_matches(["Milan vs Como", "Roma vs Lazio", "not a match key"])
    assert list(out) == ["Roma vs Lazio"] and out["Roma vs Lazio"]["source"] == "espn"
    assert mod.LAST_ERRORS == {"Milan vs Como": "ESPN: no such match today",
                               "not a match key": "not a 'Home vs Away' key"}

    # while the client is paused after a refusal, the reason says so
    monkeypatch.setattr(mod, "_backoff_until", mod.time.monotonic() + 60)
    mod.fetch_live_data_for_matches(["Milan vs Como"])
    assert mod.LAST_ERRORS == {"Milan vs Como": "ESPN paused after a refusal"}


def test_one_bad_match_does_not_sink_the_cycle(monkeypatch):
    import scripts.data.live_espn as mod

    def flaky(home, away, date=None):
        if home == "Milan":
            raise RuntimeError("boom")
        return _payload(home, away)

    monkeypatch.setattr(mod, "fetch_live_data_for_match", flaky)
    out = mod.fetch_live_data_for_matches(["Milan vs Como", "Roma vs Lazio"])
    assert list(out) == ["Roma vs Lazio"]
    assert mod.LAST_ERRORS == {"Milan vs Como": "ESPN error: boom"}


def test_no_live_path_imports_the_sofascore_client():
    """The live loop asked ``api.sofascore.com/event/<ESPN id>/incidents`` on
    every live window until 2026-12-05 (every id on file is ESPN's since the
    rebuild): a 403 from this machine, and another match's events had it
    answered."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for rel in ("scripts/data/live_monitor.py", "scripts/data/live_espn.py", "scripts/data/live_reconciliation.py"):
        tree = ast.parse((root / rel).read_text())
        named = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                named |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                named |= {node.module or ""} | {f"{node.module}.{alias.name}" for alias in node.names}
        # the calendar's path helper is named after the folder it reads, not the site
        clients = [name for name in named if name.startswith("scraper.sofascore") or "live_sofascore" in name]
        assert not clients, rel
    assert not (root / "scripts" / "data" / "live_sofascore.py").exists()


# ---------------------------------------------------------------- what the live cards read
#
# Specimens under fixtures/espn/live_cards/ are ESPN's own summaries of played
# Serie A matches, cut to the keys the live path reads (README there).


def _gz(name):
    import gzip

    return json.loads(gzip.decompress((FIXTURES / name).read_bytes()))


def _events(summary):
    return parse_key_events(summary["keyEvents"], live_espn.match_teams(summary)["home"]["id"])


@pytest.fixture
def fio_cag():
    return _gz("live_cards/summary_401875107.json.gz")  # Fiorentina 3-1 Cagliari, 2026-12-07


@pytest.fixture
def fio_bol():
    return _gz("live_cards/summary_736855.json.gz")  # Fiorentina 2-2 Bologna, 2025-10-26


@pytest.fixture
def pisa_milan():
    return _gz("live_cards/summary_737028.json.gz")  # Pisa 1-2 AC Milan, 2026-02-13


def test_an_event_keeps_the_feeds_id_its_clock_its_sentence_and_when_it_happened(fio_cag):
    """The card says how a goal was scored from the sentence, shows the minute
    as the feed writes it, and is sent once per ESPN id."""
    goal = next(e for e in _events(fio_cag) if e.get("id") == "56210326")
    assert {k: v for k, v in goal.items() if k != "text"} == {
        "type": "goal",
        "minute": 90,
        "added_time": 2,
        "is_home": True,
        "player": "Christ Inao Oulaï",
        "assist": "Beto",
        "goal_type": "regular",
        "id": "56210326",
        "clock": "90'+2'",
        "play_type": "Goal",
        "at": "2026-12-07T21:41:20Z",
        "player_id": "386989",
    }
    assert goal["text"].startswith("Goal! Fiorentina 3, Cagliari 1. Christ Inao Oulaï (Fiorentina) right footed shot")
    header = next(e for e in _events(fio_cag) if e.get("id") == "56206839")
    assert header["play_type"] == "Goal - Header" and "Assisted by Álex Jiménez with a cross" in header["text"]


def test_an_event_with_no_id_or_sentence_carries_neither():
    """An older feed, a stand-in: no key is made up for what was not given."""
    event = live_espn._parse_key_event(_ke("goal", "1", ("A",)), "1")
    assert not {"id", "text", "at", "player_id", "play_type"} & set(event)
    assert event["clock"] == "60'"


def test_a_straight_red_and_a_second_yellow_are_told_apart(fio_cag, fio_bol, pisa_milan):
    """ESPN gives both the slug ``red-card``: the sentence says which."""
    reds = {
        e["player"]: (e["card_type"], e["clock"])
        for summary in (fio_cag, fio_bol, pisa_milan)
        for e in _events(summary)
        if e["type"] == "card" and e["card_type"] != "yellow"
    }
    assert reds == {
        "Paul Mendy": ("red", "87'"),
        "Emil Holm": ("yellowRed", "83'"),
        "Adrien Rabiot": ("yellowRed", "90'+1'"),
    }


def test_the_two_clubs_as_the_feed_names_them(fio_cag):
    teams = live_espn.match_teams(fio_cag)
    assert teams["home"] == {
        "id": "109",
        "name": "Fiorentina",
        "short": "Fiorentina",
        "location": "Fiorentina",
        "abbreviation": "FIO",
        "color": "4c1d84",
        "alternate": "ffffff",
        "logo": "https://a.espncdn.com/i/teamlogos/soccer/500/109.png",
    }
    assert (teams["away"]["id"], teams["away"]["name"]) == ("2925", "Cagliari")
    assert (
        live_espn.match_teams({}) == {"home": {}, "away": {}} or live_espn.match_teams({})["home"].get("id", "") == ""
    )


def test_added_time_is_read_from_the_fourth_officials_line(fio_cag, fio_bol):
    def boards(summary):
        return [
            (n["key"], n["half"], n["minutes"], n["clock"])
            for n in live_espn.parse_notices(summary)
            if n["kind"] == "added_time"
        ]

    assert boards(fio_cag) == [("added_time:1", 1, 2, "45'+1'"), ("added_time:2", 2, 4, "90'+1'")]
    assert boards(fio_bol) == [("added_time:1", 1, 2, "45'+2'"), ("added_time:2", 2, 6, "90'+2'")]
    # recorded live on 2026-12-14: a half can be given none
    live = _gz("live_cards/live_401874783_half_time.json.gz")
    assert boards(live) == [("added_time:1", 1, 0, "45'")]


def test_a_penalty_is_read_with_who_won_it_who_gave_it_away_and_whether_the_var_gave_it(fio_bol, pisa_milan):
    def awards(summary):
        return [n for n in live_espn.parse_notices(summary) if n["kind"] == "penalty_awarded"]

    won, conceded = awards(pisa_milan), awards(fio_bol)
    assert won == [
        {
            "kind": "penalty_awarded",
            "key": "penalty:away:54",
            "side": "away",
            "minute": 54,
            "clock": "54'",
            "player": "Strahinja Pavlovic",
            "conceded_by": "Felipe Loyola",
            "reason": "foul",
            "var": False,
            "cancelled": False,
        }
    ]
    assert [(n["key"], n["clock"], n["conceded_by"], n["reason"], n["var"]) for n in conceded] == [
        ("penalty:home:72", "72'", "Lewis Ferguson", "handball", False),
        ("penalty:home:90", "90'+1'", "Federico Bernardeschi", "handball", True),
    ]


def test_a_penalty_not_scored_says_how_and_by_whom(pisa_milan):
    def misses(summary):
        return [
            (n["key"], n["outcome"], n["player"], n["side"], n["keeper"], n["clock"])
            for n in live_espn.parse_notices(summary)
            if n["kind"] == "penalty_missed"
        ]

    assert misses(pisa_milan) == [("penalty_missed:46975318", "woodwork", "Niclas Füllkrug", "away", "", "56'")]
    sas_laz = _gz("archive_summary_2026-2027_401874980.json.gz")
    assert misses(sas_laz) == [
        ("penalty_missed:54385969", "saved", "Mattia Zaccagni", "away", "Stefano Turati", "50'"),
        ("penalty_missed:54386391", "saved", "Davide Frattesi", "away", "Stefano Turati", "61'"),
    ]
    # a penalty not scored is not a goal: the score does not move
    assert not [e for e in _events(pisa_milan) if e["type"] == "goal" and e.get("clock") == "56'"]


def test_what_the_video_referee_takes_back_is_read_from_its_own_lines(fio_bol):
    """A goal ruled out names the play the feed deleted (the goal's own id,
    1,275 of 1,275 archived goals share the commentary's id space) and the
    man; a penalty taken back names the side it had been given to."""
    notices = {n["kind"]: n for n in live_espn.parse_notices(fio_bol) if "cancelled" in n["kind"]}
    assert notices["goal_cancelled"] == {
        "kind": "goal_cancelled",
        "key": "goal_cancelled:46247856",
        "goal_id": "46247856",
        "player": "Thijs Dallinga",
        "side": "away",
        "clock": "66'",
        "text": "GOAL OVERTURNED BY VAR: Thijs Dallinga (Bologna) scores but the goal is ruled out after a VAR review.",
    }
    assert notices["penalty_cancelled"] == {
        "kind": "penalty_cancelled",
        "key": "penalty_cancelled:home:47",
        "side": "home",
        "minute": 47,
        "clock": "47'",
    }
    # a goal the video referee CONFIRMS is no notice at all
    confirmed = _gz("archive_summary_2026-2027_401874980.json.gz")
    assert "Goal confirmed following VAR Review" in next(
        e["text"] for e in _events(confirmed) if e.get("clock") == "2'"
    )
    assert not [n for n in live_espn.parse_notices(confirmed) if n["kind"] == "goal_cancelled"]


def test_a_club_named_inside_another_clubs_name_is_not_taken_for_it():
    """ "Inter Milan" holds "Milan": in a derby the line "Penalty Inter Milan."
    fitted both clubs by containment. The feed's own names are asked first."""
    teams = {
        "home": {"name": "AC Milan", "short": "Milan", "location": "AC Milan", "abbreviation": "MIL"},
        "away": {"name": "Internazionale", "short": "Inter", "location": "Inter Milan", "abbreviation": "INT"},
    }
    assert live_espn._side_of("Inter Milan", teams) == "away"
    assert live_espn._side_of("AC Milan", teams) == "home"
    assert live_espn._side_of("Juventus", teams) is None


def test_no_commentary_means_no_notices():
    assert live_espn.parse_notices({}) == []
    assert live_espn.parse_notices({"commentary": [{"text": "", "time": {}}]}) == []


def test_shirt_numbers_come_from_the_team_sheet(fio_cag):
    shirts = live_espn.shirt_numbers(fio_cag["rosters"])
    assert shirts["312757"] == "32"  # Mateo Pellegrino
    assert live_espn.shirt_numbers([]) == {} and live_espn.shirt_numbers([{"roster": [{"athlete": {}}]}]) == {}


def test_the_fetch_hands_the_cards_what_they_read(monkeypatch, fio_cag):
    comp = fio_cag["header"]["competitions"][0]
    board = {"events": [{"id": fio_cag["header"]["id"], "competitions": [comp]}]}
    monkeypatch.setattr(live_espn, "_get_json", lambda url: fio_cag if "summary" in url else board)
    monkeypatch.setattr(live_espn, "_scoreboards", {})
    data = live_espn.fetch_live_data_for_match("Fiorentina", "Cagliari")
    assert data["header_score"] == [3, 1] and data["score"] == [3, 1] and data["state"] == "post"
    assert [n["key"] for n in data["notices"]] == ["added_time:1", "added_time:2"]
    assert data["teams"]["home"]["id"] == "109"
    shirts = {e["player"]: e.get("shirt") for e in data["events"] if e["type"] == "goal"}
    assert shirts == {"Christ Inao Oulaï": "42", "Mateo Pellegrino": "32", "Michel Adopo": "8"}


def test_a_line_the_cards_cannot_read_does_not_cost_the_score(monkeypatch, fio_cag, caplog):
    """The commentary is read for the cards alone, on the tick that reads the
    score of every match on the pitch. A line that breaks its reader is said
    in the log; the events and the score go on."""
    import logging

    comp = fio_cag["header"]["competitions"][0]
    board = {"events": [{"id": fio_cag["header"]["id"], "competitions": [comp]}]}
    monkeypatch.setattr(live_espn, "_get_json", lambda url: fio_cag if "summary" in url else board)
    monkeypatch.setattr(live_espn, "_scoreboards", {})

    def broken(summary):
        raise KeyError("a shape nobody has seen")

    monkeypatch.setattr(live_espn, "parse_notices", broken)
    with caplog.at_level(logging.ERROR):
        data = live_espn.fetch_live_data_for_match("Fiorentina", "Cagliari")
    assert data["score"] == [3, 1] and len([e for e in data["events"] if e["type"] == "goal"]) == 4
    assert data["notices"] == [] and data["teams"]["home"]["id"] == "109"  # read before the line that broke
    assert "could not be read for the cards" in caplog.text


def test_a_copy_of_the_feed_says_how_far_it_has_got(monkeypatch, fio_cag):
    """ESPN's edge can hand out a copy a few seconds older than the one just
    read, with the same minute on top. The commentary is written line after
    line: of two copies of one minute, the one whose last line carries the
    lower number is the older (the live cards read nothing off it)."""
    lines = fio_cag["commentary"]
    whole = live_espn.feed_position(fio_cag)
    assert whole == max(line["sequence"] for line in lines) > 50
    earlier = live_espn.feed_position({"commentary": lines[:40]})
    assert earlier == max(line["sequence"] for line in lines[:40]) < whole
    # lines that carry no number are counted; no commentary says nothing
    assert live_espn.feed_position({"commentary": [{"text": "a"}, {"text": "b"}]}) == 2
    assert live_espn.feed_position({}) is None and live_espn.feed_position({"commentary": []}) is None

    comp = fio_cag["header"]["competitions"][0]
    board = {"events": [{"id": fio_cag["header"]["id"], "competitions": [comp]}]}
    monkeypatch.setattr(live_espn, "_get_json", lambda url: fio_cag if "summary" in url else board)
    monkeypatch.setattr(live_espn, "_scoreboards", {})
    assert live_espn.fetch_live_data_for_match("Fiorentina", "Cagliari")["position"] == whole
