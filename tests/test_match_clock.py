"""/api/match-clock hands the dashboard the live monitor's OWN key.

The dashboard row is keyed by the pipeline name ("Roma vs Atalanta"); the /live
card id is derived from the Odds API name ("AS Roma vs Atalanta BC"). A row that
is on the pitch links to /live#match-<slug(live_key)> — without live_key the
link would be built from the wrong name and land nowhere.
"""

from datetime import datetime, timedelta, timezone

import web.app as appmod


def _fake_loader(live_status):
    ko = (datetime.now(timezone.utc) - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    files = {
        "predictions.json": {"predictions": [{"match": "Roma vs Atalanta", "home_team": "Roma", "away_team": "Atalanta", "league": "serie_a"}]},
        "odds_full.json": {"matches": {"Roma vs Atalanta": {"commence_time": ko}}},
    }
    live = {"matches": {"AS Roma vs Atalanta BC": {
        "home_team": "AS Roma", "away_team": "Atalanta BC", "status": live_status,
        "snapshots": [{"score": [1, 0], "min": 26, "avg_odds": {}}],
        "final_score": [1, 0] if live_status == "completed" else None,
    }}}

    def fake(path, default=None):
        name = getattr(path, "name", str(path))
        if name in files:
            return files[name]
        if name.endswith(".json") and name[:4].isdigit():  # data/live/<date>.json
            return live
        return default if default is not None else {}

    return fake


def _clock(monkeypatch, status):
    monkeypatch.setattr(appmod, "_load_json", _fake_loader(status))
    r = appmod.app.test_client().get("/api/match-clock")
    assert r.status_code == 200
    return r.get_json()["matches"]["Roma vs Atalanta"]


def test_live_row_carries_the_live_monitor_key(monkeypatch):
    info = _clock(monkeypatch, "first_half")
    assert info["status"] == "live"
    assert info["clock"] == "26'"
    assert info["live_key"] == "AS Roma vs Atalanta BC"


def test_completed_row_carries_the_live_monitor_key(monkeypatch):
    info = _clock(monkeypatch, "completed")
    assert info["status"] == "completed"
    assert info["live_key"] == "AS Roma vs Atalanta BC"


def _clock_for(monkeypatch, prediction, odds):
    files = {"predictions.json": {"predictions": [prediction]}, "odds_full.json": {"matches": odds}}

    def fake(path, default=None):
        name = getattr(path, "name", str(path))
        return files.get(name, default if default is not None else {})

    monkeypatch.setattr(appmod, "_load_json", fake)
    r = appmod.app.test_client().get("/api/match-clock")
    assert r.status_code == 200
    return r.get_json()["matches"]


def test_a_match_the_odds_file_does_not_list_counts_down_to_its_own_kickoff(monkeypatch):
    """The free odds file prices one round and predictions look two ahead.
    The clock asked the odds file alone and otherwise assumed 19:45 UTC: every
    match of the second round counted down to the same evening slot."""
    kickoff = (datetime.now(timezone.utc) + timedelta(days=6, hours=10)).replace(microsecond=0)
    row = {"match": "Cagliari vs Venezia", "home_team": "Cagliari", "away_team": "Venezia",
           "date": kickoff.strftime("%Y-%m-%d"), "commence_time": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ")}
    info = _clock_for(monkeypatch, row, {})["Cagliari vs Venezia"]
    assert info["status"] == "upcoming" and info["kickoff_utc"] == kickoff.isoformat()
    assert abs(info["secs_until"] - (6 * 86400 + 10 * 3600)) < 60
    assert info["clock"].startswith("in 6d 9h") or info["clock"].startswith("in 6d 10h")


def test_the_odds_files_kickoff_is_read_first(monkeypatch):
    row_time = datetime.now(timezone.utc) + timedelta(hours=30)
    listed = (datetime.now(timezone.utc) + timedelta(hours=5)).replace(microsecond=0)
    row = {"match": "Roma vs Lecce", "home_team": "Roma", "away_team": "Lecce",
           "commence_time": row_time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    odds = {"Roma vs Lecce": {"commence_time": listed.strftime("%Y-%m-%dT%H:%M:%SZ")}}
    assert _clock_for(monkeypatch, row, odds)["Roma vs Lecce"]["kickoff_utc"] == listed.isoformat()


def test_a_match_nobody_gave_a_time_for_has_no_clock(monkeypatch):
    """Not 19:45 UTC on its date: a lunchtime match would read "upcoming"
    for eight hours into its evening."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    row = {"match": "Parma vs Como", "home_team": "Parma", "away_team": "Como", "date": today}
    assert _clock_for(monkeypatch, row, {}) == {}
    assert appmod._parse_kickoff("") is None and appmod._parse_kickoff("soon") is None
