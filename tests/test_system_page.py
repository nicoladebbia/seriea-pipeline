"""/api/system/overview: the System page's one payload (web/system_page.py)."""

from __future__ import annotations

from datetime import UTC
from zoneinfo import ZoneInfo

from flask import jsonify

import web.app as W
from web import system_page as SP

NY = ZoneInfo("America/New_York")


def test_a_server_stamp_becomes_an_instant_in_its_own_zone():
    # 09:00 in New York in December is 14:00 UTC (15:00 in Rome)
    assert SP.local_stamp_to_utc("2026-12-07 09:00", NY) == "2026-12-07T14:00:00+00:00"
    assert SP.local_stamp_to_utc("2026-07-07 09:00", NY) == "2026-07-07T13:00:00+00:00"
    for nothing in (None, "", "never", "12:30"):
        assert SP.local_stamp_to_utc(nothing, NY) is None


def test_a_stage_label_is_minutes_from_kickoff():
    assert SP.stage_minutes("T-55") == -55
    assert SP.stage_minutes("T+120") == 120
    for unreadable in (None, "", "T55", "kickoff", "T-"):
        assert SP.stage_minutes(unreadable) is None


def test_every_stamp_is_handed_on_as_an_instant_and_each_kickoff_carries_its_stages():
    sched = {
        "launchd_jobs": [
            {"name": "morning", "loaded": True, "last_run": "2026-12-07 09:00"},
            {"name": "evening", "loaded": False, "last_run": None},
        ],
        "automations": [{"name": "odds", "last": "2026-12-07 10:30"}],
        "match_clock_stages": {
            "lineup_fetch": "T-55",
            "prediction_update": "T-30",
            "settlement_check": "T+120",
            "something_else": "T-10",
            "broken": "soon",
        },
        "match_windows": [
            {"match": "Venezia vs Sassuolo", "kickoff_utc": "2026-12-07T17:30:00+00:00"},
            {"match": "No time", "kickoff_utc": None},
        ],
    }
    out = SP.with_instants(sched, NY)
    assert out["launchd_jobs"][0]["last_run_utc"] == "2026-12-07T14:00:00+00:00"
    assert out["launchd_jobs"][1]["last_run_utc"] is None
    assert out["automations"][0]["last_utc"] == "2026-12-07T15:30:00+00:00"
    assert out["stage_offsets"] == {"lineups": -55, "bets": -30, "settle": 120}
    assert out["match_windows"][0]["stages_utc"] == {
        "lineups": "2026-12-07T16:35:00+00:00",
        "bets": "2026-12-07T17:00:00+00:00",
        "settle": "2026-12-07T19:30:00+00:00",
    }
    # a kickoff with no time is placed nowhere, never at "now"
    assert out["match_windows"][1]["stages_utc"] == {}
    assert sched["launchd_jobs"][0].get("last_run_utc") is None, "the scheduler's own payload is not changed"


def _view(payload, code=200):
    def view():
        return jsonify(payload), code

    return view


def test_the_overview_composes_the_readers_and_names_a_part_that_failed(monkeypatch):
    views = dict(W.app.view_functions)
    status = {
        "level": "warning",
        "headline": "1 issue",
        "issues": [{"level": "warning", "text": "odds old"}],
        "checked_at": "2026-12-07T16:09:00+00:00",
    }
    gate = {"allow_betting": True, "reduce_stakes": True, "stake_multiplier": 0.5, "reason": "drawdown", "stopped": []}
    monkeypatch.setitem(W.app.view_functions, "api_status", _view({"status": status, "next_kickoff": None}))
    monkeypatch.setitem(
        W.app.view_functions,
        "api_scheduler_status",
        _view(
            {
                "launchd_jobs": [],
                "automations": [],
                "match_windows": [],
                "match_clock_stages": {"prediction_update": "T-30"},
            }
        ),
    )
    monkeypatch.setitem(W.app.view_functions, "api_credits", _view({"error": "boom"}, 500))
    monkeypatch.setitem(
        W.app.view_functions,
        "api_live",
        _view(
            {"auto_poll_active": False, "live_goal_pings": "serie_a", "matches": {"a": {}, "b": {}}, "secret_extra": 1}
        ),
    )
    monkeypatch.setitem(W.app.view_functions, "api_system", _view({"risk_gate": gate, "risk_gate_problem": ""}))
    monkeypatch.setattr(SP, "last_run", lambda: {"at": None, "status": None, "problem": ""})
    try:
        with W.app.test_client() as client:
            body = client.get("/api/system/overview").get_json()
    finally:
        W.app.view_functions.clear()
        W.app.view_functions.update(views)
    assert body["status"] == status, "the verdict is /api/status's, read as it is"
    assert body["risk_gate"] == gate and body["risk_gate_problem"] == ""
    assert body["credits"] is None and body["problems"] == {"credits": "api_credits answered 500: boom"}
    assert body["live"] == {"auto_poll_active": False, "live_goal_pings": "serie_a", "tracked": 2}
    assert body["clock"]["stage_offsets"] == {"bets": -30}
    assert body["tz"] == "Europe/Rome"


def test_a_risk_gate_that_could_not_be_read_is_named_not_dropped(monkeypatch):
    def broken():
        raise OSError("disk")

    monkeypatch.setitem(W.app.view_functions, "api_system", broken)
    with W.app.test_client() as client:
        body = client.get("/api/system/overview").get_json()
    assert body["risk_gate"] is None
    assert body["risk_gate_problem"] == "api_system failed (OSError: disk)"


def test_the_instants_are_utc():
    out = SP.local_stamp_to_utc("2026-12-07 09:00", UTC)
    assert out == "2026-12-07T09:00:00+00:00"
