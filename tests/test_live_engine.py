"""The in-play engine: exact fair price, the feeds as they really arrive, and the page's stream.

Every feed test reads a recording of Fiorentina v Cagliari, 7 December 2026
(tests/fixtures/live_markets/): ESPN's scoreboard at 84' 2-1, Polymarket's
game and totals events, its order-book socket (``book`` + ``price_change``)
and sports socket through the final whistle, Kalshi's events and markets
(active, then ``determined`` / ``finalized``)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from scripts.data import live_engine as le
from scripts.models import goal_process as gp

FIX = Path(__file__).parent / "fixtures" / "live_markets"
KICKOFF = datetime(2026, 12, 7, 19, 45, tzinfo=UTC)


def _load(name: str):
    return json.loads((FIX / name).read_text())


@pytest.fixture
def prof() -> dict:
    p = gp.default_profile()
    p["state_mult"] = {
        "home": {"trail": 0.99, "level": 1.0, "lead": 1.05},
        "away": {"trail": 0.99, "level": 1.0, "lead": 1.11},
    }
    p["red_mult"] = {"short": 0.58, "opp": 1.63}
    p["total"] = {"mu": 2.7, "beta": 0.1, "xt_mean": 2.68}
    return p


# ------------------------------------------------------------- the exact engine
@pytest.mark.parametrize(
    "minute,score,red,period",
    [(1, (0, 0), (0, 0), "1H"), (30, (1, 0), (0, 0), "1H"), (60, (0, 2), (1, 0), "2H"), (85, (2, 1), (0, 1), "2H")],
)
def test_the_exact_engine_is_the_simulators_process_without_its_noise(prof, minute, score, red, period):
    ex = gp.exact_from_state(1.4, 1.1, score, prof, k=1.05, red=red, period=period, minute=minute)
    sim = gp.simulate_from_state(1.4, 1.1, minute, score, prof, k=1.05, n=200_000, seed=3, red=red)
    mp = gp.market_probs(sim)
    tot = sim["home_final"] + sim["away_final"]
    se = 4 * np.sqrt(0.25 / 200_000)
    assert abs(ex["1x2"]["home"] - mp["home_win"]) < se
    assert abs(ex["1x2"]["draw"] - mp["draw"]) < se
    assert abs(ex["totals"]["2.5"] - float((tot > 2.5).mean())) < se
    assert abs(sum(ex["1x2"].values()) - 1) < 1e-9
    assert abs(sum(ex["next_goal"].values()) - 1) < 1e-9


def test_the_exact_engine_gives_one_number_for_one_state(prof):
    a = gp.exact_from_state(1.3, 1.2, (1, 1), prof, period="2H", minute=70)
    b = gp.exact_from_state(1.3, 1.2, (1, 1), prof, period="2H", minute=70)
    assert a == b


def test_time_inside_the_minute_moves_the_price_toward_the_leader(prof):
    early = gp.exact_from_state(1.3, 1.2, (1, 0), prof, period="2H", minute=80, seconds_into_minute=0)
    late = gp.exact_from_state(1.3, 1.2, (1, 0), prof, period="2H", minute=80, seconds_into_minute=59)
    assert late["1x2"]["home"] > early["1x2"]["home"]
    assert late["goals_to_come"] < early["goals_to_come"]


def test_half_time_leaves_no_first_half_goal_to_come(prof):
    """The simulator, handed "HT" as 45' with no added time, still played the
    45th minute and the whole first-half stoppage."""
    ht = gp.exact_from_state(1.3, 1.2, (0, 0), prof, period="HT")
    w, _ = gp.remaining_hazard(prof, "HT")
    assert w[: gp.BIN_1H_STOPPAGE + 1].sum() == 0
    second = gp.exact_from_state(1.3, 1.2, (0, 0), prof, period="2H", minute=46)
    assert abs(ht["goals_to_come"] - second["goals_to_come"]) < 1e-9


def test_full_time_is_the_score(prof):
    ft = gp.exact_from_state(1.3, 1.2, (2, 1), prof, period="FT")
    assert ft["1x2"]["home"] == pytest.approx(1.0)
    assert ft["next_goal"]["none"] == pytest.approx(1.0)


STOPPAGE = {  # the 2nd half as measured on 2023-24 to 2026-27 (goal_process.measure_stoppage)
    "matches": 1277,
    "goals": [32, 43, 35, 36, 33, 22, 3, 5, 3, 3, 1, 0, 3, 1, 0],
    "reached": [1273, 1264, 1241, 1186, 1008, 685, 365, 190, 80, 43, 26, 19, 13, 7, 3],
}


def test_a_long_stoppage_still_has_goals_to_come(prof):
    """The first curve divided the goals still to come by every match: a match
    still running at +7' had a 0.9% chance of another goal. Once the clock
    reads 90'+a' the match is known to be on."""
    prof = dict(prof, stoppage={"1h": None, "2h": STOPPAGE})
    p7 = 1 - gp.exact_from_state(1.3, 1.2, (1, 1), prof, period="2H", minute=90, added_time=7)["next_goal"]["none"]
    assert 0.03 < p7 < 0.08
    p15 = 1 - gp.exact_from_state(1.3, 1.2, (1, 1), prof, period="2H", minute=90, added_time=15)["next_goal"]["none"]
    assert p15 > 0.03  # past the measured minutes, the last one with 30 matches is held
    full = gp.remaining_hazard(prof, "2H", 90, 1)[0][gp.BIN_2H_STOPPAGE]
    later = gp.remaining_hazard(prof, "2H", 90, 3)[0][gp.BIN_2H_STOPPAGE]
    later_half_gone = gp.remaining_hazard(prof, "2H", 90, 3, seconds_into_minute=30)[0][gp.BIN_2H_STOPPAGE]
    assert full > later > later_half_gone > 0
    w, how = gp.remaining_hazard(dict(prof, stoppage=None), "2H", 90, 3)
    assert how == "unmeasured" and w[gp.BIN_2H_STOPPAGE] == pytest.approx(gp.remaining_hazard(prof, "2H", 90, 3)[0][gp.BIN_2H_STOPPAGE] / gp.stoppage_remaining(STOPPAGE, 3))


def test_stoppage_remaining_is_one_at_the_first_added_minute_of_an_average_stoppage():
    assert gp.stoppage_remaining(STOPPAGE, 1) == pytest.approx(1.0, abs=0.01)
    assert gp.stoppage_remaining(STOPPAGE, 99) == gp.stoppage_remaining(STOPPAGE, 10)


def test_a_red_card_moves_the_price_against_the_ten(prof):
    eleven = gp.exact_from_state(1.3, 1.2, (0, 0), prof, period="1H", minute=20)
    ten = gp.exact_from_state(1.3, 1.2, (0, 0), prof, period="1H", minute=20, red=(1, 0))
    assert ten["1x2"]["home"] < eleven["1x2"]["home"]
    assert ten["next_goal"]["away"] > eleven["next_goal"]["away"]


# ------------------------------------------------------------------ the feeds
def test_espn_scoreboard_gives_score_minute_period_and_reds():
    rows = {
        (r["home"], r["away"]): r for r in le.parse_espn_scoreboard(_load("espn_scoreboard_ita1_2026-12-07_live.json"))
    }
    fio = rows[("Fiorentina", "Cagliari")]
    assert fio["score"] == [2, 1] and fio["period"] == "2H" and fio["minute"] == 84
    ven = rows[("Venezia", "Sassuolo")]
    assert ven["period"] == "FT" and ven["red"] == [0, 1]  # Sassuolo's 18' red, on the details with its team id


def test_the_sports_socket_reads_score_minute_and_the_whistle():
    msgs = [le.parse_poly_sports(x["raw"]) for x in _load("polymarket_sports_ws_2026-12-07.json")]
    assert msgs[0]["home"] == "Fiorentina" and msgs[0]["away"] == "Cagliari"
    assert [m["score"] for m in msgs][-2:] == [[3, 1], [3, 1]]
    assert msgs[-1]["period"] == "FT"
    assert le.parse_poly_sports('{"leagueAbbreviation":"epl","gameId":1}') is None


def test_polymarket_events_are_found_by_the_clubs_own_names():
    found = le.find_poly_events(_load("polymarket_events_sea_2026-12-07.json"), "Fiorentina", "Cagliari", KICKOFF)
    assert found["event"] == "sea-fio-cag-2026-12-07"
    assert set(found["tokens"]) >= {"home", "draw", "away"}
    assert set(found["totals"]) >= {"1.5", "2.5", "3.5"}
    assert (
        le.find_poly_events(_load("polymarket_events_sea_2026-12-07.json"), "Cagliari", "Fiorentina", KICKOFF) is None
    )


def test_kalshi_events_are_found_by_title_and_day_and_totals_read_from_the_rules():
    found = le.find_kalshi_event(
        _load("kalshi_events_game_2026-12-07.json")["events"], "Fiorentina", "Cagliari", KICKOFF
    )
    assert found == {"game": "KXSERIEAGAME-26DEC07FIOCAG", "totals": "KXSERIEATOTAL-26DEC07FIOCAG"}
    other_day = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)
    assert (
        le.find_kalshi_event(_load("kalshi_events_game_2026-12-07.json")["events"], "Fiorentina", "Cagliari", other_day)
        is None
    )
    game = next(
        e for e in _load("kalshi_events_game_2026-12-07.json")["events"] if e["event_ticker"].endswith("FIOCAG")
    )
    parsed = le.parse_kalshi_markets(
        game["markets"] + _load("kalshi_markets_total_fio_cag.json")["markets"], "Fiorentina", "Cagliari"
    )
    assert set(parsed["1x2"]) == {"home", "draw", "away"}
    assert parsed["totals"]["3.5"]["ask"] == pytest.approx(0.96)
    settled = [
        k["market"]["market"] for k in _load("kalshi_2026-12-07.json") if k["market"]["market"]["status"] != "active"
    ]
    assert settled and le.parse_kalshi_markets(settled, "Fiorentina", "Cagliari") == {"1x2": {}, "totals": {}}


def _replay_books(me: le.MatchEngine) -> int:
    owners = {}
    for k in ("home", "draw", "away"):
        owners[me.poly["tokens"][k]] = me
    eng = le.LiveEngine(fetch=lambda url: {})
    n = 0
    for x in _load("polymarket_market_ws_2026-12-07.json"):
        msgs = json.loads(x["raw"])
        for m in msgs if isinstance(msgs, list) else [msgs]:
            eng._apply_book(m, owners, x["recv_ms"])
            n += 1
    return n


def test_the_book_socket_replays_into_a_top_of_book():
    me = le.MatchEngine("2026-12-07", "Fiorentina", "Cagliari", KICKOFF)
    me.poly = le.find_poly_events(_load("polymarket_events_sea_2026-12-07.json"), "Fiorentina", "Cagliari", KICKOFF)
    assert _replay_books(me) > 100
    top = me.poly_1x2()
    assert set(top) == {"home", "draw", "away"}
    for t in top.values():
        assert t["bid"] is None or t["ask"] is None or t["bid"] < t["ask"]
    assert 0.85 < le.mid(top["home"]) < 1.0  # 2-1 up at 87', as the exchange priced it


# ------------------------------------------------------------- the state file
def _engine(tmp_path, monkeypatch, prof) -> le.MatchEngine:
    monkeypatch.setattr(le, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(le, "HISTORY_DIR", tmp_path / "hist")
    me = le.MatchEngine("2026-12-07", "Fiorentina", "Cagliari", KICKOFF)
    me.baseline = {"xg_h": 1.5, "xg_a": 1.0, "k": 1.0, "h2h_source": "test"}
    return me


def test_the_newest_score_change_wins_and_a_disagreement_is_said(tmp_path, monkeypatch, prof):
    me = _engine(tmp_path, monkeypatch, prof)
    me.sources["espn"].update(1_000, [1, 0], "2H", 60, 0, [0, 0])
    me.sources["polymarket_sports"].update(1_000, [1, 0], "2H", 60, 0)
    me.sources["polymarket_sports"].update(5_000, [2, 0], "2H", 60, 0)  # a goal, seen on the socket first
    out = me.compute(5_100, prof)
    assert out["state"]["score"] == [2, 0] and out["state"]["score_source"] == "polymarket_sports"
    assert out["fair_status"] == "disagree" and out["fair"] is None  # one feed is behind: no number
    me.sources["espn"].update(9_000, [1, 0], "2H", 61, 0, [0, 0])
    me.sources["polymarket_sports"].update(9_000, [1, 0], "2H", 61, 0)  # the goal taken back
    out = me.compute(9_100, prof)
    assert out["state"]["score"] == [1, 0] and out["fair_status"] == "ok"


def test_a_market_jump_with_no_score_change_holds_our_number(tmp_path, monkeypatch, prof):
    me = _engine(tmp_path, monkeypatch, prof)
    me.sources["espn"].update(0, [0, 0], "2H", 60, 0, [0, 0])
    me.mids.append((10_000, (0.40, 0.30, 0.30)))
    me.mids.append((15_000, (0.70, 0.20, 0.10)))  # the exchange saw something
    out = me.compute(15_000, prof)
    assert out["fair_status"] == "waiting_for_feed" and out["fair"] is None
    me.sources["espn"].update(40_000, [1, 0], "2H", 61, 0, [0, 0])  # the feed shows the goal
    out = me.compute(40_000, prof)
    assert out["fair_status"] == "ok" and out["state"]["score"] == [1, 0]


def test_a_quiet_feed_is_stale_and_no_number_is_given(tmp_path, monkeypatch, prof):
    me = _engine(tmp_path, monkeypatch, prof)
    me.sources["espn"].update(0, [0, 0], "1H", 10, 0, [0, 0])
    out = me.compute(int(le.STALE_S["espn"] * 1000) + 1_000, prof)
    assert out["fair_status"] == "stale" and out["fair"] is None


def test_the_seconds_inside_the_minute_are_known_once_the_minute_turned(tmp_path, monkeypatch, prof):
    me = _engine(tmp_path, monkeypatch, prof)
    me.sources["espn"].update(0, [0, 0], "2H", 70, 0, [0, 0])
    assert me.compute(10_000, prof)["state"]["clock_exact"] is False
    me.sources["espn"].update(12_000, [0, 0], "2H", 71, 0, [0, 0])
    st = me.compute(32_000, prof)["state"]
    assert st["clock_exact"] is True and st["seconds_into_minute"] == pytest.approx(20.0)


def test_the_file_and_the_history_are_written(tmp_path, monkeypatch, prof):
    me = _engine(tmp_path, monkeypatch, prof)
    me.sources["espn"].update(0, [1, 1], "2H", 75, 0, [0, 0])
    payload = me.write(100, prof, force=True)
    on_disk = json.loads((tmp_path / "state" / f"{me.key}.json").read_text())
    assert on_disk["fair"]["1x2"] == payload["fair"]["1x2"] and on_disk["paper"] is True
    hist = (tmp_path / "hist" / "2026-12-07" / f"{me.key}.jsonl").read_text().splitlines()
    assert len(hist) == 1 and json.loads(hist[0])["score"] == [1, 1]
    assert me.write(120, prof) is None  # nothing moved, under a second


def test_the_clock_is_espns_while_it_is_fresh_and_never_moves_back(tmp_path, monkeypatch, prof):
    """Review finding: the feed that saw its minute turn LAST was taken, which
    is the more lagged one (the sports socket at 84 beside ESPN at 85)."""
    me = _engine(tmp_path, monkeypatch, prof)
    me.sources["espn"].update(900_000, [0, 0], "2H", 84, 0, [0, 0])
    me.sources["polymarket_sports"].update(905_000, [0, 0], "2H", 83, 0)
    me.sources["espn"].update(1_000_000, [0, 0], "2H", 85, 0, [0, 0])
    me.sources["polymarket_sports"].update(1_010_000, [0, 0], "2H", 84, 0)
    st = me.compute(1_020_000, prof)["state"]
    assert st["minute"] == 85 and st["clock_source"] == "espn" and st["seconds_into_minute"] == pytest.approx(20.0)
    me.sources["polymarket_sports"].update(1_100_000, [0, 0], "2H", 86, 0)  # ESPN gone quiet
    st = me.compute(1_000_000 + int(le.STALE_S["espn"] * 1000) + 5_000, prof)["state"]
    assert st["clock_source"] == "polymarket_sports" and st["clock_exact"] is False


def test_a_red_card_on_the_feed_releases_the_hold(tmp_path, monkeypatch, prof):
    me = _engine(tmp_path, monkeypatch, prof)
    me.sources["espn"].update(0, [0, 0], "2H", 60, 0, [0, 0])
    me.compute(1_000, prof)
    me.mids.append((10_000, (0.40, 0.30, 0.30)))
    me.mids.append((15_000, (0.25, 0.30, 0.45)))
    assert me.compute(15_000, prof)["fair_status"] == "waiting_for_feed"
    me.sources["espn"].update(30_000, [0, 0], "2H", 60, 0, [1, 0])
    out = me.compute(30_000, prof)
    assert out["fair_status"] == "ok" and out["state"]["red"] == [1, 0]


def test_a_book_tick_does_not_compute_the_price_again(tmp_path, monkeypatch, prof):
    me = _engine(tmp_path, monkeypatch, prof)
    me.sources["espn"].update(0, [1, 0], "2H", 59, 0, [0, 0])
    me.sources["espn"].update(50, [1, 0], "2H", 60, 0, [0, 0])  # a minute turn: the seconds inside it are known
    calls = []
    real = le.MatchEngine._exact
    monkeypatch.setattr(le.MatchEngine, "_exact", staticmethod(lambda *a: calls.append(1) or real(*a)))
    for t in (100, 200, 300, 400):
        me.compute(t, prof)
    assert len(calls) == 1
    me.compute(1_500, prof)  # a second later: the seconds inside the minute moved
    assert len(calls) == 2


def test_the_pre_match_books_are_kept_only_before_the_kickoff(tmp_path, monkeypatch, prof):
    me = _engine(tmp_path, monkeypatch, prof)
    ko = int(KICKOFF.timestamp() * 1000)
    assert me.before_kickoff(ko - 60_000)
    assert not me.before_kickoff(ko + 1_000)  # a stale "PRE" after the whistle is not enough
    me.sources["polymarket_sports"].update(ko - 30_000, [0, 0], "1H", 1, 0)
    assert not me.before_kickoff(ko - 20_000)  # a feed says it is on


def test_a_finished_match_is_dropped_and_not_followed_again(tmp_path, monkeypatch, prof):
    me = _engine(tmp_path, monkeypatch, prof)
    ko = int(KICKOFF.timestamp() * 1000)
    me.sources["espn"].update(ko + 6_000_000, [2, 1], "FT", 90, 0, [0, 0])
    me.compute(ko + 6_000_000, prof)
    assert not me.finished(ko + 6_000_000 + 60_000)
    assert me.finished(ko + 6_000_000 + le.FINISHED_AFTER_S * 1000 + 1)
    eng = le.LiveEngine(fetch=lambda url: {})
    eng.dropped.add(me.key)
    row = {"kickoff": KICKOFF.isoformat(), "home": "Fiorentina", "away": "Cagliari", "period": "2H"}
    assert eng._match_for(row, ko) is None


def test_live_key_is_the_day_and_the_record_names():
    assert le.live_key("2026-12-07", "ACF Fiorentina", "Cagliari Calcio") == "2026-12-07_fiorentina_cagliari"


# ------------------------------------------------------------------- the page
def test_the_stream_sends_each_new_version_and_ends_when_the_process_closes(tmp_path):
    from web.match_page import engine_stream

    path = tmp_path / "x.json"
    clock = iter(range(0, 1000))
    closing = {"now": False}
    writes = iter(['{"a":1}', '{"a":2}'])

    def sleep(_s):
        try:
            nxt = next(writes)
        except StopIteration:
            closing["now"] = True
            return
        import os

        path.write_text(nxt)
        st = path.stat()
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    gen = engine_stream(
        path, now=lambda: next(clock), wall=lambda: 7, sleep=sleep, closing=lambda: closing["now"], max_s=500
    )
    out = list(gen)
    assert out[0].startswith("retry:")
    sent = [json.loads(x[len("data: "):]) for x in out if x.startswith("data:")]
    assert sent == [{"now_ms": 7, "state": {"a": 1}}, {"now_ms": 7, "state": {"a": 2}}]


def test_the_stream_sends_the_servers_clock_while_the_file_does_not_move(tmp_path):
    """A stopped engine's last file read as fresh: its stamp was the only clock the page had."""
    from web.match_page import STREAM_PING_S, engine_stream

    path = tmp_path / "x.json"
    path.write_text('{"a":1}')
    t = {"v": 0.0}

    def sleep(_s):
        t["v"] += 0.5

    out = list(engine_stream(path, now=lambda: t["v"], wall=lambda: 99, sleep=sleep, closing=lambda: False, max_s=10))
    pings = [x for x in out if x.startswith("event: now")]
    assert len(pings) >= int(10 / STREAM_PING_S) - 1 and pings[0] == "event: now\ndata: 99\n\n"


def test_the_health_check_names_a_stopped_engine(tmp_path):
    import time as _t

    from scripts.pipeline.health_check import check_live_engine

    f = tmp_path / "2026-12-07_fiorentina_cagliari.json"
    f.write_text(json.dumps({"home": "Fiorentina", "away": "Cagliari", "fair_status": "ok"}))
    now = _t.time()
    armed = {"alive": True, "active": True}
    assert check_live_engine(now=now, loop=armed, state_dir=tmp_path)["status"] == "OK"
    late = check_live_engine(now=now + 60, loop=armed, state_dir=tmp_path)
    assert late["status"] == "WARNING" and "stopped" in late["detail"]
    assert check_live_engine(now=now + 60, loop={"alive": True, "active": False}, state_dir=tmp_path)["status"] == "OK"
    f.write_text(json.dumps({"home": "Fiorentina", "away": "Cagliari", "fair_status": "no_baseline", "fair_note": "x"}))
    assert "no live number" in check_live_engine(now=_t.time(), loop=armed, state_dir=tmp_path)["detail"]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "written no match" in check_live_engine(now=now, loop=armed, state_dir=empty)["detail"]


def test_the_live_loop_runs_the_engine_while_armed_and_stops_it_after(monkeypatch):
    from scripts.data import live_monitor as lm

    monkeypatch.setattr(lm, "live_window_open", lambda **k: True)
    monkeypatch.setattr(lm, "_read_request", lambda: None)
    monkeypatch.setattr(lm, "write_live_loop_status", lambda st, now: None)
    monkeypatch.setattr(lm, "poll_once", lambda: {"has_live_matches": False})
    monkeypatch.setattr(lm, "refresh_live_fast", lambda: {"has_live_matches": False})
    calls = []

    class Eng:
        def control(self, active):
            calls.append(active)

    t = iter(range(0, 100_000, 400))  # every tick is a new poll: four empty ones stop the loop
    lm.run_live_loop(
        sleep=lambda s: None,
        clock=lambda: float(next(t)),
        max_ticks=8,
        code_behind=lambda: [],
        restarts=lambda: True,
        ending=lambda b: "stay",
        engine=Eng(),
    )
    assert calls[0] is True  # armed on the kickoff window: the engine runs
    assert calls[-1] is False  # stopped after the empty polls: so is the engine


def test_the_panel_renders_a_real_state_in_node(tmp_path, monkeypatch, prof):
    """The page's own engine section, run in node on a file the engine wrote."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    me = _engine(tmp_path, monkeypatch, prof)
    me.poly = le.find_poly_events(_load("polymarket_events_sea_2026-12-07.json"), "Fiorentina", "Cagliari", KICKOFF)
    _replay_books(me)
    me.mids.clear()  # the recording's own clock is not this test's: no jump to hold on
    me.sources["espn"].update(0, [2, 1], "2H", 86, 0, [0, 0])
    me.sources["espn"].update(1_000, [2, 1], "2H", 87, 0, [0, 0])
    live = me.write(5_000, prof, force=True)
    stopped = dict(live, server_ms=live["server_ms"] - 60_000)
    html = (Path(__file__).parents[1] / "web" / "templates" / "match_night.html").read_text()
    start = html.index("// ---------------------------------------------------------------- in-play engine")
    section = html[start : html.index("let LIVE_DATA = null;")]
    stub = """
const out = {};
const N = {has: v => v !== null && v !== undefined && !(typeof v === 'number' && Number.isNaN(v)),
  esc: s => String(s).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';'),
  $: sel => ({sel, querySelectorAll: () => []}), patch: (el, h) => { out[el.sel] = h; }};
const document = {querySelectorAll: () => []};
"""
    run = f"""{stub}{section}
const states = {json.dumps([live, stopped])};
const res = [];
for (const E of states) {{ ENG_OFFSET = {live["server_ms"]} - Date.now(); ENG = E; renderEngine(); res.push(out['#m-engine']); }}
console.log(JSON.stringify(res));"""
    (tmp_path / "p.js").write_text(run)
    got = json.loads(subprocess.run([node, str(tmp_path / "p.js")], capture_output=True, text=True, check=True).stdout)
    assert "Live price" in got[0] and "2–1" in got[0] and "Polymarket ask" in got[0]
    assert "@" in got[0] and "Over 3.5" in got[0] and "Next goal" in got[0]
    assert "Over 2.5" not in got[0]  # three goals in already: a line that is settled is not listed
    assert "not running" not in got[0] and "Not a bet" not in got[0] and "Paper" in got[0]
    assert "The engine is not running" in got[1]
