"""The lineup source chain can never fail silently again.

2026-09-05: Sofascore answered 403 "challenge" on every API endpoint, football-data.org
had no key, API-Football's free plan refused the season — and the scheduler, which
runs the fetcher in a subprocess with its output captured, logged only
"Lineup NOT confirmed". Player props were then priced off a predicted XI that
contained a player who was not in the squad.
"""

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import scraper.lineup_fetcher as lf


def _in_the_window(monkeypatch):
    """The chain asks a backup source only for a match inside the lineup window."""
    import scripts.utils.match_timing as mt

    monkeypatch.setattr(mt, "classify_match_window", lambda ct, now=None: "imminent")


def test_chain_status_names_every_dead_source(tmp_path, monkeypatch, caplog):
    import scraper.espn_lineups as es
    import scraper.footballdata_lineups as fd

    monkeypatch.setattr(lf, "LINEUP_CHAIN_FILE", tmp_path / "lineup_chain_status.json")
    monkeypatch.setattr(lf, "DATA_DIR", tmp_path)
    _in_the_window(monkeypatch)
    monkeypatch.setattr(es, "fetch_lineups_espn", lambda *a, **k: {})
    monkeypatch.setattr(fd, "fetch_lineups_footballdata", lambda *a, **k: {})
    monkeypatch.delenv("FOOTBALLDATA_KEY", raising=False)
    monkeypatch.delenv("APIFOOTBALL_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)  # the real .env must not leak keys in

    kickoff = (datetime.now(UTC) + timedelta(minutes=10)).isoformat()
    with caplog.at_level(logging.WARNING):
        out = lf.fetch_and_save_lineups({"Roma vs Atalanta": {"commence_time": kickoff}}, deadline_sec=0)
    assert out == {}
    rep = json.loads((tmp_path / "lineup_chain_status.json").read_text())
    assert rep["confirmed"] == [] and rep["n_matches"] == 1
    assert set(rep["sources"]) == {"espn", "football_data", "api_football"}
    assert "Sofascore" not in rep["reason"]
    assert "ESPN: XI non ancora pubblicata" in rep["reason"]
    assert "FOOTBALLDATA_KEY non impostata" in rep["reason"]
    assert "APIFOOTBALL_KEY non impostata" in rep["reason"]
    assert any("No lineup source produced a team sheet for Roma vs Atalanta" in r.getMessage()
               for r in caplog.records)
    assert not (tmp_path / "upcoming" / "confirmed_lineups.json").exists()


def test_a_run_hours_before_kickoff_has_nothing_to_warn_about(tmp_path, monkeypatch, caplog):
    """The evening run of 2026-12-05 asked for nine fixtures of a round nine hours
    away and logged a WARNING naming three sources that had done nothing wrong: a
    sheet is published about an hour before kickoff. The run still writes its
    chain report; it warns only for a match whose sheet is due."""
    import scraper.espn_lineups as es

    monkeypatch.setattr(lf, "LINEUP_CHAIN_FILE", tmp_path / "lineup_chain_status.json")
    monkeypatch.setattr(lf, "DATA_DIR", tmp_path)
    monkeypatch.setattr(es, "fetch_lineups_espn", lambda *a, **k: {})
    monkeypatch.delenv("FOOTBALLDATA_KEY", raising=False)
    monkeypatch.delenv("APIFOOTBALL_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)

    now = datetime.now(UTC)
    slate = {
        "Genoa vs Torino": {"commence_time": (now + timedelta(hours=9)).isoformat()},
        "Inter vs Como": {"commence_time": (now + timedelta(minutes=50)).isoformat()},
    }
    with caplog.at_level(logging.INFO):
        assert lf.fetch_and_save_lineups(slate, deadline_sec=0) == {}
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], [r.getMessage() for r in caplog.records]
    assert any("No team sheet yet for 2 match(es)" in r.getMessage() for r in caplog.records)
    assert json.loads((tmp_path / "lineup_chain_status.json").read_text())["n_matches"] == 2


def test_a_sheet_is_due_from_25_minutes_before_kickoff_until_the_match_is_over():
    now = datetime(2026, 12, 6, 11, 0, tzinfo=UTC)

    def at(minutes):
        return {"commence_time": (now + timedelta(minutes=minutes)).isoformat()}

    slate = {"far": at(300), "an hour out": at(60), "due": at(20), "being played": at(-90),
             "over": at(-200), "has its sheet": at(10), "no time": {}, "unreadable": {"commence_time": "soon"}}
    assert lf.sheets_due(slate, {"has its sheet"}, now) == ["being played", "due"]
    assert lf.sheets_due({}, set(), now) == []


def test_a_sheet_an_earlier_run_delivered_is_not_owed_by_this_one(tmp_path, monkeypatch, caplog):
    """A run is asked only for the matches still to kick off. The run before
    the 18:00 kickoff of 2026-12-06 logged "No lineup source produced a team
    sheet for Lazio vs Atalanta": a match in its second half whose sheet had
    been fetched at T-40 and was on file."""
    import scraper.espn_lineups as es

    monkeypatch.setattr(lf, "LINEUP_CHAIN_FILE", tmp_path / "lineup_chain_status.json")
    monkeypatch.setattr(lf, "DATA_DIR", tmp_path)
    monkeypatch.delenv("FOOTBALLDATA_KEY", raising=False)
    monkeypatch.delenv("APIFOOTBALL_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    now = datetime.now(UTC)
    sheet = {"home_team": "Lazio", "away_team": "Atalanta", "home_lineup": ["a"] * 11, "away_lineup": ["b"] * 11,
             "source_api": "espn", "confirmed_at": (now - timedelta(hours=2, minutes=40)).isoformat()}
    on_file = tmp_path / "upcoming" / "confirmed_lineups.json"
    on_file.parent.mkdir(parents=True)
    on_file.write_text(json.dumps({"fetched_at": sheet["confirmed_at"], "matches": {"Lazio vs Atalanta": sheet}}))
    slate = {
        "Lazio vs Atalanta": {"commence_time": (now - timedelta(hours=2)).isoformat()},   # being played
        "Milan vs Parma": {"commence_time": (now + timedelta(hours=3)).isoformat()},      # not due yet
    }
    monkeypatch.setattr(es, "fetch_lineups_espn", lambda *a, **k: {})  # nothing new: the next match is hours away
    with caplog.at_level(logging.INFO):
        assert lf.fetch_and_save_lineups(slate, deadline_sec=0) == {}
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], [r.getMessage() for r in caplog.records]
    assert json.loads(on_file.read_text())["matches"].keys() == {"Lazio vs Atalanta"}  # and it is still there

    # the same run with no sheet on file for the match being played does say so
    on_file.unlink()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        lf.fetch_and_save_lineups(slate, deadline_sec=0)
    assert any("No lineup source produced a team sheet for Lazio vs Atalanta" in r.getMessage() for r in caplog.records)


def test_chain_status_is_clean_when_a_source_delivers(tmp_path, monkeypatch):
    import scraper.espn_lineups as es

    monkeypatch.setattr(lf, "LINEUP_CHAIN_FILE", tmp_path / "lineup_chain_status.json")
    monkeypatch.setattr(lf, "DATA_DIR", tmp_path)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("APIFOOTBALL_KEY", raising=False)
    sheet = {"home_team": "Roma", "away_team": "Atalanta", "home_lineup": ["a"] * 11, "away_lineup": ["b"] * 11,
             "source_api": "espn"}
    monkeypatch.setattr(es, "fetch_lineups_espn", lambda *a, **k: {"Roma vs Atalanta": sheet})
    out = lf.fetch_and_save_lineups({"Roma vs Atalanta": {"commence_time": "2026-09-05T18:45:00Z"}},
                                    deadline_sec=0)
    assert set(out) == {"Roma vs Atalanta"}
    rep = json.loads((tmp_path / "lineup_chain_status.json").read_text())
    assert rep["reason"] is None and rep["confirmed"] == ["Roma vs Atalanta"]
    assert rep["sources"]["espn"]["n"] == 1
    saved = json.loads((tmp_path / "upcoming" / "confirmed_lineups.json").read_text())
    assert "Roma vs Atalanta" in saved["matches"]


def test_reason_reads_the_plan_error_when_the_key_exists():
    chain = {"espn": {"n": 0},
             "football_data": {"key_set": True, "n": 0, "no_lineup_field": True},
             "api_football": {"key_set": True, "n": 0,
                              "error": "{'plan': 'Free plans do not have access to this season'}"}}
    r = lf.lineup_chain_reason(chain)
    assert r.startswith("ESPN: XI non ancora pubblicata")
    assert "football-data.org: piano free senza formazioni" in r
    assert "Free plans do not have access" in r


def test_the_chain_opens_no_module_that_asks_sofascore():
    """Sofascore was the first link until 2026-12-05. Every match id on file is
    ESPN's since the rebuild, so the request it made was for another match's
    sheet (``/event/401875023/lineups``, an ESPN id), and the refusal parked
    the shared client for an hour on every run."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(lf))
    imported = {
        (node.module or "") if isinstance(node, ast.ImportFrom) else alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    } | {
        f"{node.module}.{alias.name}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
        for alias in node.names
    }
    assert not [name for name in imported if name.startswith("scraper.sofascore")]
    assert not (Path(lf.__file__).parent / "sofascore_lineups.py").exists()


def test_espn_is_asked_first_and_a_backup_only_for_what_is_still_missing(tmp_path, monkeypatch):
    import scraper.espn_lineups as es
    import scraper.footballdata_lineups as fd

    monkeypatch.setattr(lf, "LINEUP_CHAIN_FILE", tmp_path / "lineup_chain_status.json")
    monkeypatch.setattr(lf, "DATA_DIR", tmp_path)
    _in_the_window(monkeypatch)
    sheet = {"home_team": "Roma", "away_team": "Atalanta", "home_lineup": ["a"] * 11, "away_lineup": ["b"] * 11,
             "home_bench": [], "away_bench": [], "source_api": "espn", "lineup_source": "confirmed"}
    asked: list[tuple[str, list[str]]] = []

    def espn(odds, **_k):
        asked.append(("espn", sorted(odds)))
        return {"Roma vs Atalanta": sheet}

    def football_data(odds, **_k):
        asked.append(("football_data", sorted(odds)))
        return {}

    monkeypatch.setattr(es, "fetch_lineups_espn", espn)
    monkeypatch.setattr(fd, "fetch_lineups_footballdata", football_data)
    monkeypatch.delenv("APIFOOTBALL_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)

    one = {"Roma vs Atalanta": {"commence_time": "2026-09-05T18:45:00Z"}}
    out = lf.fetch_and_save_lineups(one, deadline_sec=0)
    assert out["Roma vs Atalanta"]["source_api"] == "espn"
    assert asked == [("espn", ["Roma vs Atalanta"])]          # everything confirmed: the backup is not asked
    rep = json.loads((tmp_path / "lineup_chain_status.json").read_text())
    assert rep["sources"]["espn"]["n"] == 1 and rep["reason"] is None
    assert "skipped" in rep["sources"]["football_data"]

    asked.clear()
    two = {**one, "Milan vs Parma": {"commence_time": "2026-09-05T18:45:00Z"}}
    lf.fetch_and_save_lineups(two, deadline_sec=0)
    assert asked == [("espn", ["Milan vs Parma", "Roma vs Atalanta"]), ("football_data", ["Milan vs Parma"])]


def test_espn_parser_on_the_roma_atalanta_specimen(monkeypatch):
    """Shape verified live 2026-09-05 (event 401874781, ita.1): rosters[*].roster[*]
    with `starter`, `athlete.displayName`, `formation`; ESPN spells without
    diacritics (Pasalic). A side whose roster is not released yet is dropped."""
    import scraper.espn_lineups as es

    places = ["G", "CD-L", "CD-R", "LB", "RB", "CM", "LM", "RM", "F", "LF", "RF"]  # ESPN's order of a 4-3-3

    def roster(team, xi, bench, formation):
        return {"team": {"displayName": team}, "formation": formation,
                "roster": [{"starter": True, "athlete": {"displayName": n}, "position": {"abbreviation": place}}
                           for n, place in zip(xi, places)]
                + [{"starter": False, "athlete": {"displayName": n}, "position": {"abbreviation": "SUB"}} for n in bench]}
    summary = {"rosters": [roster("AS Roma", [f"R{i}" for i in range(11)], ["Matìas Soulè"], "3-4-1-2"),
                           roster("Atalanta", ["Marco Carnesecchi", "Éderson"] + [f"A{i}" for i in range(9)],
                                  ["Mario Pasalic", "Giacomo Raspadori"], "4-3-3")]}
    parsed = es.parse_summary_rosters(summary)
    assert set(parsed) == {"Roma", "Atalanta"}          # canonical names, not ESPN's
    assert "Mario Pasalic" in parsed["Atalanta"]["bench"] and parsed["Atalanta"]["formation"] == "4-3-3"
    # each starter's own place, in the order of the eleven: the list is not in the order of the shape
    assert parsed["Atalanta"]["slots"] == places and parsed["Atalanta"]["xi"][8] == "A6"
    partial = {"rosters": [roster("AS Roma", ["R1"], [], "")]}
    assert es.parse_summary_rosters(partial) == {}

    board = {"events": [{"id": "401874781", "competitions": [{"competitors": [
        {"homeAway": "home", "team": {"displayName": "AS Roma"}},
        {"homeAway": "away", "team": {"displayName": "Atalanta"}}]}]}]}
    calls = []

    def fake_get(url, params, timeout=15.0):
        calls.append((url.rsplit("/", 1)[-1], params))
        return board if url.endswith("scoreboard") else summary
    monkeypatch.setattr(es, "_get", fake_get)
    from datetime import UTC, datetime
    odds = {"Roma vs Atalanta": {"commence_time": "2026-09-05T18:45:00Z"},
            "Como vs Parma": {"commence_time": "2026-09-14T16:30:00Z"}}     # far: never queried
    out = es.fetch_lineups_espn(odds, now=datetime(2026, 9, 5, 17, 50, tzinfo=UTC))
    assert set(out) == {"Roma vs Atalanta"}
    sheet = out["Roma vs Atalanta"]
    assert sheet["source_api"] == "espn" and sheet["away_lineup"][1] == "Éderson" and len(sheet["away_bench"]) == 2
    assert sheet["home_slots"] == places and sheet["away_slots"] == places  # kept with the sheet, a place per man
    assert calls == [("scoreboard", {"dates": "20260905"}), ("summary", {"event": "401874781"})]
    assert es.fetch_lineups_espn(odds, league="ligue_1") == {}   # no ESPN code mapped: nothing, no error


def _health_env(tmp_path, monkeypatch, kickoff_iso, chain=None, sheets=(), sheets_at="2026-09-06T15:05:00+00:00"):
    import scripts.pipeline.health_check as hc
    up = tmp_path / "upcoming"
    up.mkdir(parents=True, exist_ok=True)
    (up / "odds_full.json").write_text(json.dumps({"matches": {"Bologna vs Sassuolo": {"commence_time": kickoff_iso}}}))
    if chain is not None:
        (up / "lineup_chain_status.json").write_text(json.dumps(chain))
    if sheets:
        (up / "confirmed_lineups.json").write_text(
            json.dumps({"fetched_at": sheets_at, "matches": {k: {"home_lineup": ["a"] * 11} for k in sheets}})
        )
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    return hc


def test_health_is_quiet_when_no_matchday_is_near(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    hc = _health_env(tmp_path, monkeypatch, "2026-09-13T16:00:00Z")
    out = hc.check_lineup_sources(now=datetime(2026, 9, 6, 8, 0, tzinfo=UTC),
                                  probe=lambda: (_ for _ in ()).throw(AssertionError("no probe off-matchday")))
    assert out["status"] == "OK" and out["matchday_near"] is False


def test_health_probes_espn_before_the_sheet_is_due(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    hc = _health_env(tmp_path, monkeypatch, "2026-09-06T16:00:00Z")
    now = datetime(2026, 9, 6, 8, 0, tzinfo=UTC)          # 8h out: probe, nothing due yet
    assert hc.check_lineup_sources(now=now, probe=lambda: 200)["status"] == "OK"
    bad = hc.check_lineup_sources(now=now, probe=lambda: 403)
    assert bad["status"] == "CRITICAL" and "ESPN scoreboard -> 403" in bad["reason"]
    err = hc.check_lineup_sources(now=now, probe=lambda: (_ for _ in ()).throw(OSError("dns")))
    assert err["status"] == "CRITICAL" and "error: dns" in err["reason"]


def test_health_flags_a_due_match_without_a_sheet_with_the_chain_reason(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    chain = {"confirmed": [], "reason": "Sofascore: HTTP 403 (challenge/ban) · ESPN: XI non ancora pubblicata"}
    hc = _health_env(tmp_path, monkeypatch, "2026-09-06T16:00:00Z", chain=chain)
    now = datetime(2026, 9, 6, 15, 40, tzinfo=UTC)         # T-20: due (T-40 is not: sheets drop ~T-60..T-50, retries run)
    early = hc.check_lineup_sources(now=datetime(2026, 9, 6, 15, 20, tzinfo=UTC), probe=lambda: 200)
    assert early["status"] == "OK" and early["missing_sheets"] == []
    out = hc.check_lineup_sources(now=now, probe=lambda: 200)
    assert out["status"] == "CRITICAL" and out["missing_sheets"] == ["Bologna vs Sassuolo"]
    assert "ESPN: XI non ancora pubblicata" in out["reason"]
    # still flagged 2h after kickoff (the sheet never came), quiet after 3h
    assert hc.check_lineup_sources(now=datetime(2026, 9, 6, 18, 0, tzinfo=UTC), probe=lambda: 200)["status"] == "CRITICAL"
    assert hc.check_lineup_sources(now=datetime(2026, 9, 6, 19, 30, tzinfo=UTC), probe=lambda: 200)["status"] == "OK"
    # a sheet on disk (either file) clears it
    hc2 = _health_env(tmp_path, monkeypatch, "2026-09-06T16:00:00Z", chain=chain, sheets=("Bologna vs Sassuolo",))
    assert hc2.check_lineup_sources(now=now, probe=lambda: 200)["status"] == "OK"


def test_health_names_a_fetcher_that_never_ran(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    hc = _health_env(tmp_path, monkeypatch, "2026-09-06T16:00:00Z")   # no chain file at all
    out = hc.check_lineup_sources(now=datetime(2026, 9, 6, 15, 45, tzinfo=UTC), probe=lambda: 200)
    assert out["status"] == "CRITICAL" and "no fetch run on file" in out["reason"]


def test_health_counts_a_sheet_an_earlier_run_delivered(tmp_path, monkeypatch):
    """Frosinone v Inter, 2026-12-05: its sheet came at T-55; the run for the
    next kickoff returned that match's sheet only, and from then on the report
    said CRITICAL "no team sheet" for a match being played on its sheet."""
    from datetime import UTC, datetime
    later_run = {"checked_at": "2026-09-06T17:06:00+00:00", "confirmed": ["Napoli vs Lecce"], "reason": None}
    now = datetime(2026, 9, 6, 17, 20, tzinfo=UTC)          # 80 minutes after kickoff
    hc = _health_env(tmp_path, monkeypatch, "2026-09-06T16:00:00Z", chain=later_run,
                     sheets=("Bologna vs Sassuolo", "Napoli vs Lecce"))
    out = hc.check_lineup_sources(now=now, probe=lambda: 200)
    assert out["status"] == "OK" and out["missing_sheets"] == []
    # without it the match IS missing, and the reason is not "no run": a run happened
    hc = _health_env(tmp_path, monkeypatch, "2026-09-06T16:00:00Z", chain=later_run, sheets=("Napoli vs Lecce",))
    out = hc.check_lineup_sources(now=now, probe=lambda: 200)
    assert out["status"] == "CRITICAL" and out["missing_sheets"] == ["Bologna vs Sassuolo"]
    assert "2026-09-06T17:06Z, had sheets for other matches only" in out["reason"]


def test_health_does_not_count_a_sheet_from_another_day_or_one_nobody_can_date(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    now = datetime(2026, 9, 6, 15, 45, tzinfo=UTC)
    stale = _health_env(tmp_path, monkeypatch, "2026-09-06T16:00:00Z", sheets=("Bologna vs Sassuolo",),
                        sheets_at="2026-09-05T15:05:00+00:00")
    assert stale.check_lineup_sources(now=now, probe=lambda: 200)["status"] == "CRITICAL"
    undated = _health_env(tmp_path, monkeypatch, "2026-09-06T16:00:00Z", sheets=("Bologna vs Sassuolo",), sheets_at=None)
    assert undated.check_lineup_sources(now=now, probe=lambda: 200)["status"] == "CRITICAL"
    fresh = _health_env(tmp_path, monkeypatch, "2026-09-06T16:00:00Z", sheets=("Bologna vs Sassuolo",))
    assert fresh.check_lineup_sources(now=now, probe=lambda: 200)["status"] == "OK"


def _sheet(home: str, away: str) -> dict:
    return {"home_team": home, "away_team": away, "home_lineup": ["a"] * 11, "away_lineup": ["b"] * 11,
            "home_bench": [], "away_bench": [], "source_api": "espn", "lineup_source": "confirmed"}


def test_a_later_run_keeps_the_sheet_of_the_match_that_kicked_off_before(tmp_path, monkeypatch):
    import scraper.espn_lineups as es

    monkeypatch.setattr(lf, "LINEUP_CHAIN_FILE", tmp_path / "lineup_chain_status.json")
    monkeypatch.setattr(lf, "DATA_DIR", tmp_path)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    odds = {"Frosinone vs Inter": {"commence_time": "2026-12-05T17:00:00Z"},
            "Napoli vs Lecce": {"commence_time": "2026-12-05T19:45:00Z"}}
    path = tmp_path / "upcoming" / "confirmed_lineups.json"

    monkeypatch.setattr(es, "fetch_lineups_espn", lambda *a, **k: {"Frosinone vs Inter": _sheet("Frosinone", "Inter")})
    assert set(lf.fetch_and_save_lineups(odds, deadline_sec=0)) == {"Frosinone vs Inter"}
    first = json.loads(path.read_text())["matches"]["Frosinone vs Inter"]["confirmed_at"]

    # the run for the next kickoff: the source returns that match alone
    monkeypatch.setattr(es, "fetch_lineups_espn", lambda *a, **k: {"Napoli vs Lecce": _sheet("Napoli", "Lecce")})
    assert set(lf.fetch_and_save_lineups(odds, deadline_sec=0)) == {"Napoli vs Lecce"}   # the run's own sheets
    saved = json.loads(path.read_text())
    assert set(saved["matches"]) == {"Frosinone vs Inter", "Napoli vs Lecce"}
    assert saved["matches"]["Frosinone vs Inter"]["confirmed_at"] == first
    assert saved["matches"]["Frosinone vs Inter"]["home_lineup"] == ["a"] * 11
    # and the run's status still says what THIS run confirmed
    assert json.loads((tmp_path / "lineup_chain_status.json").read_text())["confirmed"] == ["Napoli vs Lecce"]

    # a sheet returned again keeps the time it was first seen
    monkeypatch.setattr(es, "fetch_lineups_espn", lambda *a, **k: {"Frosinone vs Inter": _sheet("Frosinone", "Inter")})
    lf.fetch_and_save_lineups(odds, deadline_sec=0)
    assert json.loads(path.read_text())["matches"]["Frosinone vs Inter"]["confirmed_at"] == first


def test_merge_drops_a_sheet_older_than_half_a_day_and_one_nobody_can_date(tmp_path):
    from datetime import UTC, datetime
    now = datetime(2026, 12, 6, 14, 0, tzinfo=UTC)
    path = tmp_path / "confirmed_lineups.json"
    path.write_text(json.dumps({
        "fetched_at": "2026-12-06T13:10:00+00:00",
        "matches": {
            "Yesterday vs Match": {"confirmed_at": "2026-12-05T16:05:00+00:00"},      # 22h: history
            "Lunch vs Kickoff": {"confirmed_at": "2026-12-06T10:35:00+00:00"},        # 3.5h: being played
            "Written vs Before": {},                                                  # no stamp: the file's
            "From vs Tomorrow": {"confirmed_at": "2026-12-07T10:00:00+00:00"},        # a clock that is wrong
        },
    }))
    assert set(lf.fresh_sheets(path, now)) == {"Lunch vs Kickoff", "Written vs Before"}
    merged = lf.merge_sheets({"Genoa vs Torino": {"home_lineup": []}}, lf.fresh_sheets(path, now), now)
    assert set(merged) == {"Lunch vs Kickoff", "Written vs Before", "Genoa vs Torino"}
    assert merged["Genoa vs Torino"]["confirmed_at"] == now.isoformat()
    # no file, a broken file, a file with no date at all: nothing is counted
    assert lf.fresh_sheets(tmp_path / "absent.json", now) == {}
    path.write_text("{not json")
    assert lf.fresh_sheets(path, now) == {}
    path.write_text(json.dumps({"matches": {"Nobody vs Knows": {}}}))
    assert lf.fresh_sheets(path, now) == {}


def test_a_clubs_official_eleven_is_its_fresh_sheets_side_and_nothing_older_or_partial(tmp_path):
    """The one reader for "the official eleven": a sheet of another day is not
    answered (the file keeps it until a later run replaces it, and the same
    two clubs meet again), and a roster half released is not a team sheet."""
    from datetime import UTC, datetime
    now = datetime(2026, 12, 7, 19, 30, tzinfo=UTC)
    names = lambda club: [f"{club} {n}" for n in range(1, 12)]  # noqa: E731
    path = tmp_path / "confirmed_lineups.json"
    path.write_text(json.dumps({
        "fetched_at": "2026-12-07T18:50:00+00:00",
        "matches": {
            "Fiorentina vs Cagliari": {
                "home_team": "Fiorentina", "away_team": "Cagliari", "confirmed_at": "2026-12-07T18:47:00+00:00",
                "home_lineup": names("Viola"), "away_lineup": names("Casteddu"), "home_formation": "4-3-3",
                "away_formation": "4-3-2-1", "home_bench": ["Viola 12", "", None], "source_api": "espn",
                "home_slots": ["G", *["CD"] * 4, *["CM"] * 3, *["F"] * 3], "away_slots": ["G", "CD"],  # one short list
            },
            "Milan vs Parma": {  # last night's: history
                "home_team": "Milan", "away_team": "Parma", "confirmed_at": "2026-12-06T18:47:00+00:00",
                "home_lineup": names("Milan"), "away_lineup": names("Parma"),
            },
            "Roma vs Lazio": {  # the roster is out for one side only
                "home_team": "Roma", "away_team": "Lazio", "confirmed_at": "2026-12-07T19:00:00+00:00",
                "home_lineup": names("Roma"), "away_lineup": names("Lazio")[:8],
            },
        },
    }))
    home = lf.official_side("Fiorentina", path, now)
    assert home == {
        "match": "Fiorentina vs Cagliari", "is_home": True, "opponent": "Cagliari", "formation": "4-3-3",
        "eleven": names("Viola"), "bench": ["Viola 12"], "confirmed_at": "2026-12-07T18:47:00+00:00", "source": "espn",
        "slots": ["G", *["CD"] * 4, *["CM"] * 3, *["F"] * 3],
    }
    away = lf.official_side("Cagliari", path, now)
    assert away["is_home"] is False and away["eleven"] == names("Casteddu") and away["formation"] == "4-3-2-1"
    assert away["opponent"] == "Fiorentina" and away["bench"] == []
    assert away["slots"] is None  # a place for two men of eleven is no place per man
    assert lf.official_side("Milan", path, now) is None and lf.official_side("Parma", path, now) is None
    assert lf.official_side("Roma", path, now)["eleven"] == names("Roma")
    assert lf.official_side("Roma", path, now)["slots"] is None  # a sheet kept before sheets carried them
    assert lf.official_side("Lazio", path, now) is None  # eight names are not an eleven
    assert lf.official_side("Inter", path, now) is None
    # half a day after it was confirmed the sheet is history for this reader too
    assert lf.official_side("Fiorentina", path, datetime(2026, 12, 8, 7, 0, tzinfo=UTC)) is None
    assert lf.official_side("Fiorentina", tmp_path / "absent.json", now) is None


def test_late_sheet_retriggers_the_prediction_update():
    from scripts.pipeline.scheduler import _sheet_landed_after_prediction as f
    assert f({"stages": {"prediction_update": {"triggered_at": "x"}, "lineup_fetch": {"needs_retry": True}}})
    assert not f({"stages": {"lineup_fetch": {"needs_retry": True}}})            # T-30 not run yet: nothing to redo
    assert not f({"stages": {"prediction_update": {"triggered_at": "x"}, "lineup_fetch": {}}})  # sheet was already in
    assert not f({})


def test_every_espn_serie_a_name_maps_to_a_canonical_team():
    """Pinned from ESPN's /ita.1/teams on 2026-09-05 (20 clubs). A rename on
    ESPN's side or a promoted club missing from config/team_names must fail here,
    not silently drop a match from the lineup chain."""
    from config.team_names import normalize_team
    espn = {"AC Milan": "Milan", "AS Roma": "Roma", "Atalanta": "Atalanta", "Bologna": "Bologna",
            "Cagliari": "Cagliari", "Como": "Como", "Fiorentina": "Fiorentina", "Frosinone": "Frosinone",
            "Genoa": "Genoa", "Internazionale": "Inter", "Juventus": "Juventus", "Lazio": "Lazio",
            "Lecce": "Lecce", "Monza": "Monza", "Napoli": "Napoli", "Parma": "Parma", "Sassuolo": "Sassuolo",
            "Torino": "Torino", "Udinese": "Udinese", "Venezia": "Venezia"}
    assert {k: normalize_team(k) for k in espn} == espn


def test_player_stats_coverage_flags_a_finished_match_with_no_stats(tmp_path, monkeypatch):
    """Sofascore challenged -> the evening ingest silently writes nothing ->
    player-prop paper picks never grade. Fixture kickoffs (cached, known ahead)
    vs the MATCH IDS present in player_match_stats.parquet — per match since
    2026-09-06 (one ingested match on a three-match day used to cover the
    other two); a stand-in row (fotmob / espn) counts but is a WARNING."""
    from datetime import UTC, datetime

    import pandas as pd

    import scripts.pipeline.health_check as hc
    import scripts.utils.match_timing as mt
    fx = tmp_path / "fixtures.json"
    monkeypatch.setattr(mt, "_sofascore_fixture_files", lambda: [(fx, "serie_a"), (tmp_path / "x.json", "premier_league")])
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    ko = lambda s: int(datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp())  # noqa: E731
    fx.write_text(json.dumps([
        {"id": 1, "startTimestamp": ko("2026-09-04T18:45:00"), "status": {"type": "finished"},
         "homeTeam": {"name": "Como"}, "awayTeam": {"name": "Genoa"}},
        {"id": 2, "startTimestamp": ko("2026-09-05T18:45:00"), "status": {"type": "finished"},
         "homeTeam": {"name": "Roma"}, "awayTeam": {"name": "Atalanta"}},
        {"id": 3, "startTimestamp": ko("2026-09-05T13:00:00"), "status": {"type": "finished"},
         "homeTeam": {"name": "Fiorentina"}, "awayTeam": {"name": "Torino"}},
        {"id": 4, "startTimestamp": ko("2026-09-05T13:00:00"), "status": {"type": "postponed"},
         "homeTeam": {"name": "X"}, "awayTeam": {"name": "Y"}},
        {"id": 5, "startTimestamp": ko("2026-09-13T18:45:00"), "status": {"type": "notstarted"},
         "homeTeam": {"name": "Lazio"}, "awayTeam": {"name": "Milan"}},
    ]))
    pms = tmp_path / "external" / "sofascore" / "player_match_stats.parquet"
    pms.parent.mkdir(parents=True)
    pd.DataFrame({"match_id": [1], "date": ["2026-09-04"], "source": [None]}).to_parquet(pms)
    # 6h after the Roma match: inside the grace window, only Friday is due -> OK
    assert hc.check_player_stats_coverage(now=datetime(2026, 9, 6, 0, 45, tzinfo=UTC))["status"] == "OK"
    # next morning: Saturday's two matches are due and missing -> CRITICAL, postponed fixture ignored
    out = hc.check_player_stats_coverage(now=datetime(2026, 9, 6, 9, 0, tzinfo=UTC))
    assert out["status"] == "CRITICAL" and len(out["missing"]) == 2 and "2 finished" in out["detail"]
    # one of the two lands from Sofascore: the OTHER is still named (per match, not per date)
    pd.DataFrame({"match_id": [1, 2], "date": ["2026-09-04", "2026-09-05"], "source": [None, "sofascore"]}).to_parquet(pms)
    out = hc.check_player_stats_coverage(now=datetime(2026, 9, 6, 9, 0, tzinfo=UTC))
    assert out["status"] == "CRITICAL" and out["missing"] == ["2026-09-05 Fiorentina v Torino"]
    # the record chain fills it from FotMob: present, graded, but a WARNING that names the stand-in
    pd.DataFrame({"match_id": [1, 2, 3], "date": ["2026-09-04", "2026-09-05", "2026-09-05"],
                  "source": [None, "sofascore", "fotmob"]}).to_parquet(pms)
    out = hc.check_player_stats_coverage(now=datetime(2026, 9, 6, 9, 0, tzinfo=UTC))
    assert out["status"] == "WARNING" and out["stand_ins"] == ["2026-09-05 Fiorentina v Torino (fotmob)"]
    # Sofascore answers: its rows replace the stand-in -> OK
    pd.DataFrame({"match_id": [1, 2, 3], "date": ["2026-09-04", "2026-09-05", "2026-09-05"],
                  "source": [None, "sofascore", "sofascore"]}).to_parquet(pms)
    assert hc.check_player_stats_coverage(now=datetime(2026, 9, 6, 9, 0, tzinfo=UTC))["status"] == "OK"
    # the match record itself (ESPN since the 2026-12 rebuild) is not a stand-in:
    # every match of the week used to be named here, on every run
    pd.DataFrame({"match_id": [1, 2, 3], "date": ["2026-09-04", "2026-09-05", "2026-09-05"],
                  "source": ["espn", "espn", "espn"]}).to_parquet(pms)
    out = hc.check_player_stats_coverage(now=datetime(2026, 9, 6, 9, 0, tzinfo=UTC))
    assert out["status"] == "OK" and "stand_ins" not in out


def test_picks_journal_activity_warns_when_a_kickoff_passed_with_nothing_journaled(tmp_path, monkeypatch):
    """The first T-30 of 2026-09-05 journaled nothing (monitor running stale
    code) and nothing said so. Fixture kickoffs vs dated picks_journal entries;
    30-minute grace so the T-30 run has happened; WARNING, never CRITICAL."""
    from datetime import UTC, datetime

    import scripts.pipeline.health_check as hc
    import scripts.utils.match_timing as mt
    fx = tmp_path / "fixtures.json"
    monkeypatch.setattr(mt, "_sofascore_fixture_files", lambda: [(fx, "serie_a")])
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    ko = lambda s: int(datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp())  # noqa: E731
    fx.write_text(json.dumps([
        {"startTimestamp": ko("2026-09-05T18:45:00"), "status": {"type": "inprogress"},
         "homeTeam": {"name": "Roma"}, "awayTeam": {"name": "Atalanta"}},
        {"startTimestamp": ko("2026-09-05T13:00:00"), "status": {"type": "postponed"},
         "homeTeam": {"name": "X"}, "awayTeam": {"name": "Y"}},
        {"startTimestamp": ko("2026-09-06T16:00:00"), "status": {"type": "notstarted"},
         "homeTeam": {"name": "Bologna"}, "awayTeam": {"name": "Sassuolo"}},
    ]))
    # 5 minutes after kickoff: inside the grace window, nothing due yet
    assert hc.check_picks_journal_activity(now=datetime(2026, 9, 5, 18, 50, tzinfo=UTC))["status"] == "OK"
    # 45 minutes in, no journal file at all -> WARNING naming the date and the kickstart remedy
    out = hc.check_picks_journal_activity(now=datetime(2026, 9, 5, 19, 30, tzinfo=UTC))
    assert out["status"] == "WARNING" and out["dates"] == ["2026-09-05"] and out["n_matches"] == 1
    assert "pipeline.log" in out["detail"]
    # a paper entry dated that day -> OK
    pj = tmp_path / "betting" / "picks_journal.json"
    pj.parent.mkdir(parents=True)
    pj.write_text(json.dumps({"bets": {"abc": {"date": "2026-09-05", "match": "Roma vs Atalanta", "status": "pending"}}}))
    out = hc.check_picks_journal_activity(now=datetime(2026, 9, 5, 19, 30, tzinfo=UTC))
    assert out["status"] == "OK" and out["n_journaled"] == 1
    # entries for another day do not cover this one
    pj.write_text(json.dumps({"bets": {"abc": {"date": "2026-09-04", "status": "won"}}}))
    assert hc.check_picks_journal_activity(now=datetime(2026, 9, 5, 19, 30, tzinfo=UTC))["status"] == "WARNING"
    # Sunday's Bologna kickoff is inside 24h next morning (still WARNING); two days on nothing is due
    assert hc.check_picks_journal_activity(now=datetime(2026, 9, 7, 9, 0, tzinfo=UTC))["dates"] == ["2026-09-06"]
    assert hc.check_picks_journal_activity(now=datetime(2026, 9, 8, 12, 0, tzinfo=UTC))["status"] == "OK"


def test_referee_coverage_flags_a_finished_match_with_no_referee(tmp_path, monkeypatch):
    """Every 2026-27 row carried "" for two weeks and nothing looked. Fixture
    kickoffs (Sofascore names) vs matches.parquet (normalised names) referee."""
    from datetime import UTC, datetime

    import pandas as pd

    import scripts.pipeline.health_check as hc
    import scripts.utils.match_timing as mt
    fx = tmp_path / "fixtures.json"
    monkeypatch.setattr(mt, "_sofascore_fixture_files", lambda: [(fx, "serie_a")])
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    ko = lambda s: int(datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp())  # noqa: E731
    fx.write_text(json.dumps([
        {"startTimestamp": ko("2026-09-04T18:45:00"), "status": {"type": "finished"},
         "homeTeam": {"name": "Genoa"}, "awayTeam": {"name": "Como"}},
        {"startTimestamp": ko("2026-09-05T18:45:00"), "status": {"type": "finished"},
         "homeTeam": {"name": "AS Roma"}, "awayTeam": {"name": "Atalanta"}},
    ]))
    gt = tmp_path / "parsed" / "matches.parquet"
    gt.parent.mkdir(parents=True)
    pd.DataFrame({"match_date": pd.to_datetime(["2026-09-04", "2026-09-05"]), "home_team": ["Genoa", "Roma"],
                  "away_team": ["Como", "Atalanta"], "referee": ["Marco Guida", ""], "league": ["serie_a"] * 2}).to_parquet(gt)
    # Saturday still inside the grace window: only Friday is due and it is named
    assert hc.check_referee_coverage(now=datetime(2026, 9, 6, 0, 45, tzinfo=UTC))["status"] == "OK"
    out = hc.check_referee_coverage(now=datetime(2026, 9, 6, 9, 0, tzinfo=UTC))
    assert out["status"] == "WARNING" and out["missing"] == ["AS Roma vs Atalanta (2026-09-05)"] and "backfill-referees" in out["detail"]
    pd.DataFrame({"match_date": pd.to_datetime(["2026-09-04", "2026-09-05"]), "home_team": ["Genoa", "Roma"],
                  "away_team": ["Como", "Atalanta"], "referee": ["Marco Guida", "Davide Massa"], "league": ["serie_a"] * 2}).to_parquet(gt)
    assert hc.check_referee_coverage(now=datetime(2026, 9, 6, 9, 0, tzinfo=UTC))["status"] == "OK"

    # Both unnamed, and the last referee on record was named a week before: the
    # source still names them, so this is an ingest that missed. WARNING.
    def _record(last_named: str):
        pd.DataFrame({"match_date": pd.to_datetime([last_named, "2026-09-04", "2026-09-05"]),
                      "home_team": ["Lecce", "Genoa", "Roma"], "away_team": ["Pisa", "Como", "Atalanta"],
                      "referee": ["Marco Guida", "", None], "league": ["serie_a"] * 3}).to_parquet(gt)

    _record("2026-08-29")
    out = hc.check_referee_coverage(now=datetime(2026, 9, 6, 9, 0, tzinfo=UTC))
    assert out["status"] == "WARNING" and len(out["missing"]) == 2

    # The source has named nobody for three matchweeks (ESPN, from October 2026):
    # a warning that can never clear is a watch, and it says what it is.
    _record("2026-08-15")
    out = hc.check_referee_coverage(now=datetime(2026, 9, 6, 9, 0, tzinfo=UTC))
    assert out["status"] == "OK" and out["watch"] is True and len(out["missing"]) == 2
    assert out["detail"].startswith("watch, not gating: the match record's source has named no Serie A referee since 2026-08-15")
    assert (datetime(2026, 9, 6).date() - datetime(2026, 8, 15).date()).days >= hc.REFEREE_SOURCE_SILENT_DAYS


def test_match_record_completeness_flags_missing_incidents_and_score_only_rows(tmp_path, monkeypatch):
    """Nine of 21 finished matches had no incident rows and six rows no team
    stats for days, and the health page was green. Fixture ids vs the
    incidents parquet; fixture names (Sofascore) vs matches.parquet (normalised)."""
    from datetime import UTC, datetime

    import pandas as pd

    import scripts.pipeline.health_check as hc
    import scripts.utils.match_timing as mt
    fx = tmp_path / "fixtures.json"
    monkeypatch.setattr(mt, "_sofascore_fixture_files", lambda: [(fx, "serie_a")])
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    ko = lambda s: int(datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp())  # noqa: E731
    fx.write_text(json.dumps([
        {"id": 1, "startTimestamp": ko("2026-09-04T18:45:00"), "status": {"type": "finished"},
         "homeTeam": {"name": "Genoa"}, "awayTeam": {"name": "Como"}},
        {"id": 2, "startTimestamp": ko("2026-09-04T16:30:00"), "status": {"type": "finished"},
         "homeTeam": {"name": "AS Roma"}, "awayTeam": {"name": "Atalanta"}},
        {"id": 3, "startTimestamp": ko("2026-09-04T16:30:00"), "status": {"type": "finished"},
         "homeTeam": {"name": "Inter"}, "awayTeam": {"name": "Napoli"}},
        {"id": 4, "startTimestamp": ko("2026-09-06T16:30:00"), "status": {"type": "finished"},
         "homeTeam": {"name": "Lazio"}, "awayTeam": {"name": "Milan"}},          # inside the grace
    ]))
    (tmp_path / "external" / "sofascore").mkdir(parents=True)
    pd.DataFrame({"match_id": [1, 3], "incident_type": ["goal", "card"]}).to_parquet(
        tmp_path / "external" / "sofascore" / "match_incidents.parquet")
    (tmp_path / "parsed").mkdir()
    pd.DataFrame({"match_date": pd.to_datetime(["2026-09-04", "2026-09-04"]), "home_team": ["Genoa", "Inter"],
                  "away_team": ["Como", "Napoli"], "league": ["serie_a"] * 2, "home_score": [1, 2],
                  "home_possession": [None, 55.0]}).to_parquet(tmp_path / "parsed" / "matches.parquet")
    now = datetime(2026, 9, 6, 12, 0, tzinfo=UTC)
    r = hc.check_match_record_completeness(now=now)
    assert r["status"] == "WARNING" and r["count"] == 2
    assert r["matches"] == ["Genoa-Como 2026-09-04 (no team stats)",
                            "Roma-Atalanta 2026-09-04 (no incidents, no ground-truth row)"]
    assert "heal-espn" in r["detail"]
    pd.DataFrame({"match_id": [1, 2, 3], "incident_type": ["goal"] * 3}).to_parquet(
        tmp_path / "external" / "sofascore" / "match_incidents.parquet")
    pd.DataFrame({"match_date": pd.to_datetime(["2026-09-04"] * 3), "home_team": ["Genoa", "Inter", "Roma"],
                  "away_team": ["Como", "Napoli", "Atalanta"], "league": ["serie_a"] * 3, "home_score": [1, 2, 0],
                  "home_possession": [40.0, 55.0, 61.0]}).to_parquet(tmp_path / "parsed" / "matches.parquet")
    assert hc.check_match_record_completeness(now=now)["status"] == "OK"
