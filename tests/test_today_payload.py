"""/api/today and its parts (docs/redesign/architecture.md section 4, G1 G2 G3 G6).

The Today page is composed from the readers the other pages use. These tests
hold the parts to what they read: the crest is the ESPN calendar's own field,
an unpriced fixture still carries the model's number but never a verdict of its
own, a bet line is paper when either gate says so, no 1X2 number reaches the
page, the status dot and /system show one verdict, and a GET writes nothing.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

import web.app as W
from scraper.espn_archive import schedule_path, write_gz
from web import crests, today
from web.app import _ou_signal

NOW = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# G2: the crest is the club calendar's own field
# ---------------------------------------------------------------------------


def _calendar(root, season, team_id, name, color="0fa653", logo=True):
    team = {"id": team_id, "displayName": name, "color": color}
    if logo:
        team["logo"] = f"https://a.espncdn.com/i/teamlogos/soccer/500/{team_id}.png"
    write_gz(schedule_path(season, team_id, root), {"team": team, "events": []})


def test_a_clubs_crest_and_colour_are_read_from_its_calendar(tmp_path):
    _calendar(tmp_path, "2025-2026", "3997", "Sassuolo", color="00ff00")
    _calendar(tmp_path, "2026-2027", "3997", "Sassuolo", color="0FA653")
    _calendar(tmp_path, "2026-2027", "110", "Internazionale", color="00239c")
    art = crests.club_art(tmp_path)
    assert art["Sassuolo"] == {
        "espn_id": "3997",
        "crest": "https://a.espncdn.com/i/teamlogos/soccer/500/3997.png",
        "color": "#0fa653",  # the newest season's, lower case
    }
    # ESPN's "Internazionale" is the record's "Inter"
    assert crests.crest("Inter", tmp_path).endswith("/110.png")


def test_a_club_with_no_calendar_has_no_crest_and_a_new_calendar_is_read(tmp_path):
    _calendar(tmp_path, "2026-2027", "3997", "Sassuolo")
    assert crests.crest("Pisa", tmp_path) is None
    assert crests.art("Pisa", tmp_path) == {"crest": None, "color": None}
    _calendar(tmp_path, "2026-2027", "3956", "Pisa", logo=False)
    # a calendar with no logo field is no crest, never a URL built from the id
    assert crests.art("Pisa", tmp_path) == {"crest": None, "color": "#0fa653"}


# ---------------------------------------------------------------------------
# G3: an unpriced fixture carries the model's Over, its verdict stays no_odds
# ---------------------------------------------------------------------------

GP = {"match": "A vs B", "over_1_5": 0.80, "over_2_5": 0.56, "expected_total_goals": 3.1}


def test_an_unpriced_fixture_shows_the_models_over_at_the_2_5_line():
    s = _ou_signal("A vs B", "serie_a", GP, [], None, None, True)
    assert s["bet"] == {"status": "no_odds"}
    assert (s["line"], s["model_over"]) == (2.5, 0.56)
    assert s["market_over"] is None and s["raw_edge_pct"] is None


def test_an_unpriced_fixture_falls_to_1_5_when_only_that_model_answered():
    s = _ou_signal("A vs B", "serie_a", {"over_1_5": 0.71, "over_2_5": None}, [], None, None, True)
    assert (s["line"], s["model_over"], s["bet"]["status"]) == (1.5, 0.71, "no_odds")


def test_an_unpriced_fixture_keeps_the_line_the_slip_names():
    sel = {"match": "A vs B", "market": "O/U 1.5", "selection": "Over 1.5", "edge_pct": 6.0}
    s = _ou_signal("A vs B", "serie_a", GP, [], sel, None, True)
    assert (s["line"], s["model_over"], s["bet"]["status"]) == (1.5, 0.80, "selected")


def test_a_fixture_with_no_model_has_no_number_to_show():
    s = _ou_signal("A vs B", "serie_a", {"over_1_5": None, "over_2_5": None}, [], None, None, True)
    assert s["bet"]["status"] == "no_model" and s["model_over"] is None and s["line"] is None


# ---------------------------------------------------------------------------
# The status verdict: one function for the dot and /system
# ---------------------------------------------------------------------------

FRESH = {"ok": True, "severity": "ok", "message": "ok"}


def _monitor(status="HEALTHY", issues=(), age_min=10):
    return {
        "timestamp": (NOW - timedelta(minutes=age_min)).isoformat(),
        "overall_status": status,
        "issues": [list(i) for i in issues],
    }


def test_a_healthy_fresh_report_is_ok():
    v = today.status_verdict(_monitor(), "", FRESH, NOW)
    assert v["level"] == "ok" and v["headline"] == "All checks pass" and v["issues"] == []


def test_the_monitors_warning_is_the_headline_in_words():
    v = today.status_verdict(
        _monitor("CRITICAL", [("WARNING", "[odds] old"), ("CRITICAL", "[journal] unreadable")]), "", FRESH, NOW
    )
    assert v["level"] == "critical" and v["headline"] == "unreadable"
    assert [i["level"] for i in v["issues"]] == ["critical", "warning"]


@pytest.mark.parametrize(
    "monitor, problem, freshness, level",
    [
        (None, "", FRESH, "unknown"),  # nobody looked is not "nothing wrong"
        (None, "health_status.json is not valid JSON", FRESH, "unknown"),
        (_monitor(age_min=200), "", FRESH, "warning"),  # the monitor stopped
        (_monitor(), "", {"ok": False, "message": "The table is behind the fixture calendar"}, "warning"),
    ],
)
def test_what_is_not_known_or_behind_is_never_ok(monitor, problem, freshness, level):
    v = today.status_verdict(monitor, problem, freshness, NOW)
    assert v["level"] == level and v["headline"] != "All checks pass"


def test_the_dot_and_the_system_page_show_one_verdict(monkeypatch):
    said = {"level": "warning", "headline": "x", "issues": [], "checked_at": None}
    monkeypatch.setattr(W, "_status_verdict", lambda: said)
    monkeypatch.setattr(W, "_dashboard_payload", lambda: {"matches": []})
    with W.app.test_client() as client:
        bar = client.get("/api/status").get_json()
        system = client.get("/api/system").get_json()
    assert bar["status"] == said == system["status"]


# ---------------------------------------------------------------------------
# G6: money_state
# ---------------------------------------------------------------------------


def _verdict_rows(money="paper", why="paper: no prices"):
    return [
        {"market": "O/U 1.5 Over", "money": money, "why": why, "stake_level": 0.25 if money == "real" else None},
        {"market": "O/U 2.5 Over", "money": "paper", "why": why, "stake_level": None},
        {"market": "Player Shots (promoted pick market)", "money": "real", "why": "", "stake_level": 0.5},
    ]


def test_money_state_lists_the_two_bet_lines_in_words():
    m = today.money_state(
        _verdict_rows(), {"allow_betting": True}, "", "football-data.co.uk", "2026-12-04T14:39:27+00:00", NOW
    )
    assert [(r["label"], r["money"]) for r in m["lines"]] == [("Over 1.5", "paper"), ("Over 2.5", "paper")]
    assert m["any_real"] is False
    # the free file is a published sample: never takeable, and it says why
    assert m["prices"]["takeable"] is False and m["prices"]["why_not"].startswith("paper:")


def test_a_live_price_inside_the_window_can_be_taken():
    m = today.money_state(
        _verdict_rows("real", ""),
        {"allow_betting": True, "reduce_stakes": True, "stake_multiplier": 0.5},
        "",
        "the-odds-api.com",
        (NOW - timedelta(minutes=20)).isoformat(),
        NOW,
    )
    assert m["prices"] == {
        "source": "the-odds-api.com",
        "priced_at": (NOW - timedelta(minutes=20)).isoformat(),
        "takeable": True,
        "why_not": None,
    }
    assert m["any_real"] is True and m["risk"]["cut"] == 0.5


def test_no_promotion_state_puts_every_line_on_paper():
    m = today.money_state({"state": "not_evaluated", "note": "no promotion state on file"}, {}, "", "", "", NOW)
    assert {r["money"] for r in m["lines"]} == {"paper"} and len(m["lines"]) == 2
    assert m["prices"]["takeable"] is False


def test_a_risk_pause_puts_a_promoted_line_on_paper(tmp_path, monkeypatch):
    """Both gates: a line its record has promoted is still paper while the book is paused."""
    from scripts.betting import market_promotion
    from web.advisor import _bet_markets_verdict

    state = {
        "incumbents": {
            "ou_over_1_5": {
                "market": "O/U 1.5",
                "side": "Over",
                "real_stakes": True,
                "real_stakes_reason": "real",
                "stake_scale": 0.5,
                "real": {},
            }
        }
    }
    path = tmp_path / "market_promotion.json"
    path.write_text(json.dumps(state))
    monkeypatch.setattr(market_promotion, "STATE_PATH", path)
    paused = {"allow_betting": False, "reason": "drawdown 26% over the 25% limit"}
    m = today.money_state(_bet_markets_verdict(paused), paused, "", "", "", NOW)
    assert m["lines"][0]["money"] == "paper" and "drawdown" in m["lines"][0]["why"]
    m = today.money_state(_bet_markets_verdict({"allow_betting": True}), {"allow_betting": True}, "", "", "", NOW)
    assert m["lines"][0]["money"] == "real" and m["lines"][0]["stake_level"] == 0.5


def test_a_missing_or_broken_gate_file_is_closed_gates(tmp_path):
    gates, problem = today.read_gate_file(tmp_path / "risk_state.json")
    assert gates["allow_betting"] is False and problem
    (tmp_path / "risk_state.json").write_text("{not json")
    gates, problem = today.read_gate_file(tmp_path / "risk_state.json")
    assert gates["allow_betting"] is False and "could not be read" in problem


# ---------------------------------------------------------------------------
# Fixtures, angles, settled
# ---------------------------------------------------------------------------


def _row(home, away, **kw):
    return {
        "match": f"{home} vs {away}",
        "home_team": home,
        "away_team": away,
        "league": "serie_a",
        "status": "upcoming",
        "commence_time": "2026-12-07T17:30:00Z",
        "date": "2026-12-07",
        "probabilities": {"home": 0.5},
        "predicted_outcome": "HOME",
        "market_edge": 0.1,
        "ou": {"line": 2.5, "model_over": 0.49, "market_over": None, "bet": {"status": "no_odds"}},
        **kw,
    }


def test_a_fixture_row_carries_no_1x2_number(monkeypatch):
    monkeypatch.setattr(crests, "art", lambda club: {"crest": f"https://x/{club}.png", "color": "#000000"})
    dash = {
        "matches": [
            _row("Venezia", "Sassuolo"),
            _row("Arsenal", "Chelsea", league="premier_league"),
            _row("Milan", "Parma", status="completed"),
        ]
    }
    rows = today.fixture_rows(dash, {}, {"Venezia": {"position": 20, "points": 7}}, W._match_slug)
    assert [r["match"] for r in rows] == ["Venezia vs Sassuolo"]
    r = rows[0]
    assert r["slug"] == "venezia-vs-sassuolo" and r["home"]["crest"] == "https://x/Venezia.png"
    assert r["home"]["position"] == 20 and r["away"]["position"] is None  # no row: empty, never 0
    assert r["ou"]["model_only"] is True and r["ou"]["bet"] == {"status": "no_odds"}
    text = json.dumps(rows)
    for word in ("probabilities", "predicted_outcome", "market_edge", "1x2"):
        assert word not in text


def _pick(match, bet_type, selection, kickoff, label="LEAN"):
    return {
        "match": match,
        "label": label,
        "kickoff_utc": kickoff,
        "pick": {
            "bet_type": bet_type,
            "selection": selection,
            "market_key": "totals" if "Under" in bet_type else "h2h",
            "odds": 2.1,
            "price_source": "football-data.co.uk",
            "priced_at": "2026-12-04T14:39:27+00:00",
            "probability_pct": 51.3,
            "implied_pct": 46.7,
        },
    }


def test_paper_angles_drop_the_1x2_and_a_match_under_way():
    picks = {
        "picks": [
            _pick("Milan vs Parma", "1x2 finale", "1", "2026-12-08T19:45:00+00:00"),
            _pick("Venezia vs Sassuolo", "Under/over", "Under 2.5", "2026-12-07T17:30:00+00:00"),
            _pick("Lazio vs Roma", "Under/over", "Under 2.5", "2026-12-07T11:30:00+00:00"),  # kicked off
            _pick("Como vs Bologna", "Under/over", "Over 2.5", "2026-12-12T19:45:00+00:00", label="NO_EDGE"),
        ]
    }
    angles = today.paper_angles(picks, W._match_slug, NOW)
    assert [a["match"] for a in angles] == ["Venezia vs Sassuolo"]
    assert angles[0]["money"] == "paper" and angles[0]["takeable"] is False and angles[0]["why_not"]


def test_last_settled_is_the_latest_match_per_bet_line():
    history = [
        {
            "market": "O/U 2.5",
            "selection": "Over 2.5",
            "match": "Parma vs Genoa",
            "date": "2026-09-20",
            "status": "won",
            "profit": 9.96,
            "settled_at": "2026-09-20T22:00:00",
        },
        {
            "market": "O/U 2.5",
            "selection": "Over 2.5",
            "match": "Lazio vs Milan",
            "date": "2026-09-12",
            "status": "lost",
            "profit": -5.0,
            "settled_at": "2026-12-05T03:53:00",
        },  # re-settled later
        {"market": "1X2", "selection": "Home", "match": "Inter vs Roma", "date": "2026-10-01", "status": "won"},
        {"market": "O/U 2.5", "selection": "Under 2.5", "match": "X vs Y", "date": "2026-10-01", "status": "won"},
    ]
    out = today.last_settled(history)
    assert [(r["market"], r["match"]) for r in out] == [("O/U 2.5", "Parma vs Genoa")]


# ---------------------------------------------------------------------------
# The endpoint
# ---------------------------------------------------------------------------


def test_the_today_endpoint_composes_the_readers_and_writes_nothing(monkeypatch, tmp_path):
    from scripts.betting import risk_controls

    def no_retake(*a, **k):
        raise AssertionError("a GET of /api/today re-took the risk gates (which rewrites risk_state.json)")

    monkeypatch.setattr(risk_controls, "read_gates", no_retake)
    monkeypatch.setattr(risk_controls, "check_risk_gates", no_retake)
    monkeypatch.setattr(crests, "art", lambda club: {"crest": None, "color": None})
    monkeypatch.setattr(
        W,
        "_dashboard_payload",
        lambda: {
            "matches": [_row("Venezia", "Sassuolo")],
            "odds_source": "football-data.co.uk",
            "odds_fetched_at": "2026-12-04T14:39:27+00:00",
            "predictions_generated_at": "2026-12-07T13:00:00+00:00",
        },
    )
    monkeypatch.setattr(W, "_match_clock_payload", lambda: {"matches": {}})
    monkeypatch.setattr(W, "_open_bets_payload", lambda strict=False: {"count": 0, "bets": [], "candidates": []})
    monkeypatch.setattr(W, "_status_verdict", lambda: {"level": "ok", "headline": "All checks pass", "issues": []})
    gate_file = tmp_path / "risk_state.json"
    gate_file.write_text(json.dumps({"allow_betting": True, "reduce_stakes": True, "stake_multiplier": 0.5}))
    monkeypatch.setattr(W, "BETTING_DIR", tmp_path)
    with W.app.test_client() as client:
        d = client.get("/api/today").get_json()
    assert d["tz"] == "Europe/Rome"
    assert [f["match"] for f in d["fixtures"]] == ["Venezia vs Sassuolo"]
    assert d["next_kickoff"] is None or d["next_kickoff"]["slug"] == "venezia-vs-sassuolo"
    assert {r["label"] for r in d["money_state"]["lines"]} <= {"Over 1.5", "Over 2.5"}
    assert d["money_state"]["risk"]["cut"] == 0.5
    assert d["status"]["level"] == "ok"
    assert "probabilities" not in json.dumps(d) and "predicted_outcome" not in json.dumps(d)
    for a in d["paper_angles"]:
        assert "1x2" not in (a["bet_type"] or "").lower()


def _today_over_a_journal(monkeypatch, tmp_path, journal_text):
    from scripts.betting import bet_journal

    path = tmp_path / "bet_journal.json"
    path.write_text(journal_text)
    monkeypatch.setattr(bet_journal, "JOURNAL_PATH", path)
    monkeypatch.setattr(crests, "art", lambda club: {"crest": None, "color": None})
    monkeypatch.setattr(W, "_dashboard_payload", lambda: {"matches": [_row("Venezia", "Sassuolo")]})
    monkeypatch.setattr(W, "_match_clock_payload", lambda: {"matches": {}})
    monkeypatch.setattr(W, "_status_verdict", lambda: {"level": "ok", "headline": "All checks pass", "issues": []})
    monkeypatch.setattr(W, "BETTING_DIR", tmp_path)
    (tmp_path / "risk_state.json").write_text(json.dumps({"allow_betting": True}))
    with W.app.test_client() as client:
        return client.get("/api/today").get_json()


def test_a_journal_that_cannot_be_read_is_not_nothing_staked(monkeypatch, tmp_path):
    """The plain reader answers "no bets" for a damaged journal, so Today said
    "Nothing staked" over bets that were open. The page is told open_bets is
    null, with the reason, and says so."""
    d = _today_over_a_journal(monkeypatch, tmp_path, '{"metadata": {}, "bets": {"2026-12-07_a": {"status": "pend')
    assert d["open_bets"] is None
    assert d["open_bets_problem"].startswith("the bet journal could not be read")
    assert "bet_journal.json" in d["open_bets_problem"]


def test_a_journal_that_can_be_read_gives_the_count_and_no_problem(monkeypatch, tmp_path):
    bet = {
        "bet_id": "2026-12-07_a", "status": "pending", "match": "Venezia vs Sassuolo", "date": "2026-12-07",
        "market": "O/U 2.5", "selection": "Over 2.5", "odds": 1.9, "stake": 10.0, "league": "serie_a",
        "pipeline_status": "current",
    }
    d = _today_over_a_journal(monkeypatch, tmp_path, json.dumps({"metadata": {}, "bets": {bet["bet_id"]: bet}}))
    assert d["open_bets_problem"] == ""
    assert d["open_bets"]["count"] == 1 and d["open_bets"]["bets"][0]["selection"] == "Over 2.5"
    empty = _today_over_a_journal(monkeypatch, tmp_path, json.dumps({"metadata": {}, "bets": {}}))
    assert empty["open_bets"]["count"] == 0 and empty["open_bets_problem"] == ""


def test_today_is_the_front_page_and_the_old_dashboard_is_gone():
    from pathlib import Path

    with W.app.test_client() as client:
        old = client.get("/old")
        front = client.get("/")
    assert old.status_code == 301 and old.headers["Location"].endswith("/")
    assert front.status_code == 200 and 'id="today"' in front.get_data(as_text=True)
    assert not (Path(W.__file__).parent / "templates" / "dashboard.html").exists()


def test_the_new_pages_know_every_status_the_endpoint_can_send():
    """Today names every verdict _ou_signal can send, in the shared helper, and
    the shell is the page's base. A status the helper does not know falls to
    "not scanned yet", which would hide a real verdict."""
    from pathlib import Path

    import web.app as wa

    root = Path(wa.__file__).parent
    js = (root / "static" / "js" / "notturna.js").read_text()
    for status in ("selected", "candidate", "near_miss", "no_edge", "gated", "no_odds", "no_model", "none"):
        assert f"case '{status}':" in js or f'case "{status}":' in js, status
    page = (root / "templates" / "today.html").read_text()
    assert '{% extends "shell.html" %}' in page
    assert "N.verdict(" in page
    # the 1X2 never reaches Today: no 1X2 probability or pick is read by the page
    for word in ("home_win", "away_win", "prob_home", "prob_draw", "one_x_two"):
        assert word not in page.lower(), word


def test_a_match_in_play_reaches_the_page_as_live_with_its_score(monkeypatch):
    """The page keys on status 'live' / 'half_time' and reads clock.score as
    [home, away]: the match clock's own words (web/app.py::_match_clock_payload).
    Any other spelling would leave a countdown frozen at 0 on a match in play."""
    monkeypatch.setattr(crests, "art", lambda club: {"crest": None, "color": None})
    dash = {"matches": [_row("Venezia", "Sassuolo"), _row("Inter", "Torino")]}
    clock = {"matches": {
        "Venezia vs Sassuolo": {"status": "live", "clock": "63'", "minute": 63, "period": "2H", "score": [1, 0]},
        "Inter vs Torino": {"status": "half_time", "clock": "HT", "minute": None, "period": "HT", "score": [0, 0]},
    }}
    rows = {r["match"]: r for r in today.fixture_rows(dash, clock, {}, W._match_slug)}
    assert rows["Venezia vs Sassuolo"]["status"] == "live"
    assert rows["Venezia vs Sassuolo"]["clock"] == {"clock": "63'", "minute": 63, "period": "2H", "score": [1, 0]}
    assert rows["Inter vs Torino"]["status"] == "half_time"
    from pathlib import Path

    page = (Path(W.__file__).parent / "templates" / "today.html").read_text()
    assert "f.status === 'live' || f.status === 'half_time'" in page


def test_every_link_today_draws_opens_a_page():
    """Posters, rail cards, ribbon marks and ⌘K open N.url.match(slug)."""
    import re
    from pathlib import Path

    js = (Path(W.__file__).parent / "static" / "js" / "notturna.js").read_text()
    m = re.search(r"match: \(slug\) => `([^$]+)\$\{", js)
    assert m, "N.url.match not found"
    rule = [r.rule for r in W.app.url_map.iter_rules() if r.rule.startswith(m.group(1))]
    assert rule and rule[0].count("<") == 1, (m.group(1), rule)
