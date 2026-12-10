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


def test_a_get_of_the_system_routes_writes_nothing_and_re_takes_no_gate(tmp_path, monkeypatch, ledger_in_tmp):
    """The page polls /api/system every minute. Its bankroll block is the ledger's
    metrics, and with the alerts those re-take the risk gates (read_gates), which
    REWRITE data/betting/risk_state.json: the file the page then reads as "the
    engine's verdict" had been stamped by a GET."""
    import json
    import os

    from scripts.betting import risk_controls

    def no_retake(*a, **k):
        raise AssertionError("a GET of the System page re-took the risk gates (which rewrites risk_state.json)")

    monkeypatch.setattr(risk_controls, "read_gates", no_retake)
    monkeypatch.setattr(risk_controls, "check_risk_gates", no_retake)
    monkeypatch.setattr(risk_controls, "_save_risk_state", no_retake)
    renamed: list[str] = []
    real_replace, real_rename = os.replace, os.rename
    monkeypatch.setattr(os, "replace", lambda a, b, *x, **k: renamed.append(str(b)) or real_replace(a, b, *x, **k))
    monkeypatch.setattr(os, "rename", lambda a, b, *x, **k: renamed.append(str(b)) or real_rename(a, b, *x, **k))

    gate_file = tmp_path / "risk_state.json"
    gate_file.write_text(json.dumps({"allow_betting": True, "reduce_stakes": True, "stake_multiplier": 0.5}))
    monkeypatch.setattr(W, "BETTING_DIR", tmp_path)
    (ledger_in_tmp / "bet_journal.json").write_text(json.dumps({"metadata": {"initial_bankroll": 1000.0}, "bets": {}}))

    def tree():
        return {str(f): (f.stat().st_mtime_ns, f.stat().st_size) for f in tmp_path.rglob("*") if f.is_file()}

    before = tree()
    with W.app.test_client() as client:
        system = client.get("/api/system")
        overview = client.get("/api/system/overview")
    assert system.status_code == 200 and overview.status_code == 200
    assert system.get_json()["risk_gate"]["stake_multiplier"] == 0.5, "the gate is the file the engine wrote"
    assert tree() == before, "a GET changed, added or removed a file"
    assert renamed == [], f"a GET moved a file into place: {renamed}"


def test_the_ledger_metrics_a_page_reads_are_kept_apart_from_the_ones_with_alerts(monkeypatch):
    seen = []

    def fake(journal=None, now=None, include_alerts=True):
        seen.append(include_alerts)
        return {"alerts": ["risk"] if include_alerts else []}

    monkeypatch.setattr(W.betting_ledger, "get_metrics", fake)
    W._LEDGER_METRICS_CACHE.clear()
    try:
        assert W._get_ledger_metrics() == {"alerts": []}
        assert W._get_ledger_metrics(include_alerts=True) == {"alerts": ["risk"]}
        assert W._get_ledger_metrics() == {"alerts": []}
        assert seen == [False, True], "each payload is computed once and never answers for the other"
    finally:
        W._LEDGER_METRICS_CACHE.clear()


# ---------------------------------------------------------------------------
# the notification controls
# ---------------------------------------------------------------------------


def test_the_status_the_page_polls_asks_telegram_nothing(monkeypatch, tmp_path):
    """/api/notifications/status is polled every minute and used to call
    Telegram's getMe each time: another site opened by a poll. It reads the
    configuration; ?check=1 (the person's button) is what asks."""
    from scripts.pipeline import notify as N

    calls: list[str] = []

    class _Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": true, "result": {"username": "serieai_bot"}}'

    def urlopen(req, timeout=None):
        calls.append(req.full_url.rsplit("/", 1)[-1])
        return _Reply()

    monkeypatch.setattr(N, "_telegram_configured", lambda: True)
    monkeypatch.setattr(N, "_load_env_key", lambda name: "123:abc")
    monkeypatch.setattr(N, "_HISTORY_PATH", tmp_path / "history.jsonl")
    monkeypatch.setattr(N.urllib.request, "urlopen", urlopen)
    with W.app.test_client() as client:
        polled = client.get("/api/notifications/status").get_json()
        assert calls == [], "a poll opened another site"
        tg = polled["channels"]["telegram"]
        assert tg["configured"] is True and tg["connection"] == "not_checked" and "bot_username" not in tg
        checked = client.get("/api/notifications/status?check=1").get_json()
    assert calls == ["getMe"]
    assert checked["channels"]["telegram"]["connection"] == "ok"
    assert checked["channels"]["telegram"]["bot_username"] == "serieai_bot"


def test_a_preferences_update_names_only_the_kinds_and_channels_there_are(monkeypatch, tmp_path):
    from scripts.pipeline import notify as N

    path = tmp_path / "prefs.json"
    monkeypatch.setattr(N, "_PREFS_PATH", path)
    hostile = "x');alert(document.cookie);('"
    with W.app.test_client() as client:
        for body in (
            {"categories": {hostile: {"macos": True}}},
            {"categories": {"live": {"fax": True}}},
            {"categories": {"live": {"macos": "yes"}}},
            {"categories": {"live": "all"}},
            {"categories": ["live"]},
            {"channels": {"carrier-pigeon": True}},
        ):
            refused = client.post("/api/notifications/preferences", json=body)
            assert refused.status_code == 400 and refused.get_json()["ok"] is False, body
        assert not path.exists(), "a refused update writes nothing"
        done = client.post("/api/notifications/preferences", json={"categories": {"live": {"telegram": False}}})
        assert done.status_code == 200 and done.get_json()["ok"] is True
        saved = client.get("/api/notifications/preferences").get_json()["preferences"]
    assert saved["categories"]["live"] == {"macos": True, "telegram": False}
    assert set(saved["categories"]) == set(N.VALID_CATEGORIES)


# ---------------------------------------------------------------------------
# the extra-markets job has a status of its own
# ---------------------------------------------------------------------------


class _InlineThread:
    def __init__(self, target=None, **kwargs):
        self._target = target

    def start(self):
        self._target()


def _extra_markets_world(monkeypatch, *, raw, boom=None):
    from types import SimpleNamespace

    from scripts.data import odds_fetcher

    def fetch(use_cache=False):
        if boom:
            raise RuntimeError(boom)
        return raw

    monkeypatch.setattr(odds_fetcher, "is_lean", lambda: False)
    monkeypatch.setattr(odds_fetcher, "fetch_extra_markets_per_event", fetch)
    monkeypatch.setattr(odds_fetcher, "process_extra_markets", lambda r: {k: {} for k in r})
    monkeypatch.setattr(odds_fetcher, "save_extra_markets", lambda p: None)
    monkeypatch.setattr(W, "threading", SimpleNamespace(Thread=_InlineThread))
    monkeypatch.setattr(W, "_extra_markets_running", False)
    monkeypatch.setattr(W, "_extra_markets_result", {})


def test_the_extra_markets_status_is_the_sweeps_own_flag_and_result(monkeypatch):
    _extra_markets_world(monkeypatch, raw={"a": 1, "b": 2})
    with W.app.test_client() as client:
        assert client.get("/api/refresh/extra-markets/status").get_json() == {"running": False, "result": {}}
        assert client.post("/api/refresh/extra-markets").get_json()["ok"] is True
        assert client.get("/api/refresh/extra-markets/status").get_json() == {
            "running": False,
            "result": {"ok": True, "matches": 2},
        }
        monkeypatch.setattr(W, "_extra_markets_running", True)
        assert client.get("/api/refresh/extra-markets/status").get_json()["running"] is True


def test_an_extra_markets_sweep_that_fails_or_returns_nothing_says_so(monkeypatch):
    _extra_markets_world(monkeypatch, raw={})
    with W.app.test_client() as client:
        client.post("/api/refresh/extra-markets")
        empty = client.get("/api/refresh/extra-markets/status").get_json()
        assert empty["running"] is False and empty["result"]["ok"] is False and empty["result"]["error"]
        _extra_markets_world(monkeypatch, raw=None, boom="quota exhausted")
        client.post("/api/refresh/extra-markets")
        broke = client.get("/api/refresh/extra-markets/status").get_json()
    assert broke["result"] == {"ok": False, "error": "quota exhausted"}
