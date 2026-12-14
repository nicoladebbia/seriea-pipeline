"""The weekly job runs only steps that can succeed from this machine.

Until 2026-12-05 it ran the pre-rebuild schedule (FBref, Sofascore, Understat,
worldfootball): every source refuses this machine, so the job exited 1 every
Monday, and a Sofascore scrape that answered would have written its rows over
the ESPN record. These tests hold the step list, what makes each step fail,
and that the exit code and the card follow the steps and nothing else.

Nothing here reaches a network or the repo's ``data/`` / ``logs/``.
"""

from __future__ import annotations

import ast
import logging
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

import scripts.pipeline.refresh_weekly_data as rwd
from scripts.pipeline.refresh_weekly_data import StepResult

OK = StepResult(True, "fine")


# ---------------------------------------------------------------------------
# the step list
# ---------------------------------------------------------------------------


def test_the_job_is_exactly_these_steps_in_this_order():
    assert [name for name, _ in rwd.STEPS] == [
        "espn_record",
        "football_data",
        "weather",
        "id_mapping",
        "player_floors",
        "lineup_gate",
        "who_makes_more",
        "goal_timing",
        "count_totals",
    ]


def test_no_step_reaches_for_a_source_that_refuses_this_machine():
    """Imports and subprocess module names, not prose: the docstring says why they went."""
    tree = ast.parse(Path(rwd.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    strings = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("scripts.")
    }
    named = imported | strings
    for refused in ("sofascore", "fbref", "understat", "referee", "fotmob"):
        assert not [m for m in named if refused in m.lower()], refused
    assert "subprocess" not in imported  # every step runs in-process, where a test can see it


# ---------------------------------------------------------------------------
# orchestration, exit code, card
# ---------------------------------------------------------------------------


STEP_NAMES = [name for name, _ in rwd.STEPS]
N_STEPS = len(STEP_NAMES)


def _steps(monkeypatch, **outcomes) -> list[str]:
    """Replace every step; a value that is an exception is raised by its step."""
    ran: list[str] = []

    def make(name):
        def step():
            ran.append(name)
            outcome = outcomes.get(name, OK)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return step

    monkeypatch.setattr(rwd, "STEPS", tuple((name, make(name)) for name, _ in rwd.STEPS))
    return ran


@pytest.fixture
def card(tmp_path, monkeypatch) -> Iterator[list[dict]]:
    import scripts.pipeline.notify as notify

    sent: list[dict] = []
    monkeypatch.setattr(notify, "notify_scheduler_run", lambda **kw: sent.append(kw))
    monkeypatch.setattr(rwd, "LOG_PATH", tmp_path / "logs" / "weekly-data-refresh.log")
    before = list(logging.getLogger().handlers)
    yield sent
    for handler in list(logging.getLogger().handlers):
        if handler not in before:
            logging.getLogger().removeHandler(handler)
            handler.close()


def test_a_step_that_raises_has_failed_and_the_steps_after_it_still_run(monkeypatch):
    ran = _steps(monkeypatch, football_data=RuntimeError("socket closed"))
    results = rwd.run_steps()
    assert ran == STEP_NAMES
    assert results["football_data"] == StepResult(False, "RuntimeError: socket closed")
    assert [name for name, r in results.items() if r.ok] == [n for n in STEP_NAMES if n != "football_data"]


def test_every_step_ok_exits_zero_with_a_success_card(monkeypatch, card):
    _steps(monkeypatch)
    assert rwd.main() == 0
    assert len(card) == 1
    assert card[0]["name"] == "weekly-data-refresh" and card[0]["status"] == "success"
    assert card[0]["details"] == {"Steps OK": f"{N_STEPS}/{N_STEPS}"} and card[0]["error"] is None


@pytest.mark.parametrize("failing", STEP_NAMES)
def test_any_one_step_failing_moves_the_exit_code_and_is_named_on_the_card(monkeypatch, card, failing):
    """Differential: the same run with one step's outcome changed."""
    _steps(monkeypatch)
    assert rwd.main() == 0
    _steps(monkeypatch, **{failing: StepResult(False, "the reason")})
    assert rwd.main() == 1
    good, bad = card
    assert good["status"] == "success"
    assert bad["status"] == "warn" and bad["error"] == f"1 step(s) failed: {failing}"
    assert bad["details"] == {"Steps OK": f"{N_STEPS - 1}/{N_STEPS}", failing: "the reason"}


def test_every_step_failing_is_a_fail_card(monkeypatch, card):
    _steps(monkeypatch, **{name: StepResult(False, "down") for name, _ in rwd.STEPS})
    assert rwd.main() == 1
    assert card[0]["status"] == "fail" and card[0]["details"]["Steps OK"] == f"0/{N_STEPS}"


def test_a_card_that_cannot_be_sent_does_not_change_the_exit_code(monkeypatch, card):
    import scripts.pipeline.notify as notify

    def boom(**_):
        raise RuntimeError("telegram down")

    monkeypatch.setattr(notify, "notify_scheduler_run", boom)
    _steps(monkeypatch)
    assert rwd.main() == 0


# ---------------------------------------------------------------------------
# each step
# ---------------------------------------------------------------------------


def _espn(monkeypatch, out: dict) -> None:
    import scripts.data.build_espn_record as ber

    monkeypatch.setattr(ber, "refresh", lambda *a, **k: out)


def test_the_espn_step_reports_the_record_and_fails_on_what_would_leave_it_behind(monkeypatch):
    record = {"seasons": 17, "finished": 6211, "matches_parquet": {"new_rows": 2, "unmatched": 0}}
    _espn(monkeypatch, {"fetch_error": None, "new_matches": 3, "record": record})
    assert rwd.step_espn_record() == StepResult(True, "6211 matches on record, 3 new")

    _espn(monkeypatch, {"fetch_error": "EspnRefused: 403", "new_matches": 0, "record": record})
    assert rwd.step_espn_record() == StepResult(False, "ESPN could not be read: EspnRefused: 403")

    _espn(monkeypatch, {"fetch_error": None, "new_matches": 0, "record": {"seasons": 0}})
    assert rwd.step_espn_record() == StepResult(False, "no ESPN archive on disk")

    unknown = {**record, "matches_parquet": {"unmatched": 1, "unknown_teams": ["Chievo Verona"]}}
    _espn(monkeypatch, {"fetch_error": None, "new_matches": 1, "record": unknown})
    assert rwd.step_espn_record() == StepResult(False, "club name(s) not in config/team_names.py: Chievo Verona")


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ({"status": "updated", "rows_after": 140}, StepResult(True, "updated, 140 matches with prices")),
        ({"status": "unchanged", "rows_after": 130}, StepResult(True, "unchanged, 130 matches with prices")),
        (
            {"status": "failed", "error": "ConnectionError: x", "rows_after": 130},
            StepResult(False, "failed: ConnectionError: x"),
        ),
        (
            {"status": "rejected", "error": "the download holds 0 matches", "rows_after": 130},
            StepResult(False, "rejected: the download holds 0 matches"),
        ),
        # asked with max_age_hours=0, "fresh" cannot come back: if it does, nobody looked
        ({"status": "fresh", "rows_after": 130}, StepResult(False, "fresh: no file")),
    ],
    ids=["updated", "unchanged", "failed", "rejected", "not-asked"],
)
def test_the_football_data_step_asks_whatever_the_files_age(monkeypatch, report, expected):
    import scraper.odds as so

    asked = []

    def refresh_season_file(season=None, league=None, max_age_hours=None):
        asked.append(max_age_hours)
        return {"season": "2026-2027", "rows_before": 130, **report}

    monkeypatch.setattr(so, "refresh_season_file", refresh_season_file)
    assert rwd.step_football_data() == expected
    assert asked == [0]


def _weather(monkeypatch, tmp_path, stats: dict) -> list[pd.DataFrame]:
    import scraper.weather as wx

    (tmp_path / "parsed").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"match_id": ["played-1", "played-2", "to-come"], "home_score": [1.0, 0.0, None], "venue": ["A", "B", "C"]}
    ).to_parquet(tmp_path / "parsed" / "matches.parquet")
    monkeypatch.setattr(rwd, "DATA_DIR", tmp_path)
    given: list[pd.DataFrame] = []

    def fetch(frame):
        given.append(frame)
        wx.LAST_RUN_STATS.clear()
        wx.LAST_RUN_STATS.update(stats)
        return pd.DataFrame()

    monkeypatch.setattr(wx, "fetch_weather_for_matches", fetch)
    return given


def test_the_weather_step_asks_for_played_matches_only_and_waiting_on_the_archive_is_not_a_failure(
    monkeypatch, tmp_path
):
    import scraper.weather as wx

    given = _weather(monkeypatch, tmp_path, {"written": 9, "deferred_archive_lag": 1, "fetch_failed": 0})
    result = rwd.step_weather()
    assert list(given[0]["match_id"]) == ["played-1", "played-2"]
    assert result == StepResult(True, f"9 written, 1 waiting on the archive (~{wx.ARCHIVE_LAG_DAYS} days behind)")


@pytest.mark.parametrize(
    ("stats", "said"),
    [
        ({"fetch_failed": 2}, "2 request(s) failed"),
        ({"unresolved_city": 1}, "1 match(es) at a ground with no coordinates"),
        ({"fetch_failed": 1, "unresolved_city": 3}, "1 request(s) failed; 3 match(es) at a ground with no coordinates"),
    ],
)
def test_a_failed_request_or_a_ground_with_no_coordinates_fails_the_weather_step(monkeypatch, tmp_path, stats, said):
    _weather(monkeypatch, tmp_path, {"written": 0, "deferred_archive_lag": 0, **stats})
    result = rwd.step_weather()
    assert not result.ok and result.detail.startswith(said)


def test_the_mapping_step_fails_on_a_match_of_the_record_the_mapping_does_not_hold(monkeypatch, tmp_path):
    monkeypatch.setattr(rwd, "DATA_DIR", tmp_path)
    (tmp_path / "parsed").mkdir()
    (tmp_path / "external" / "espn").mkdir(parents=True)
    pd.DataFrame({"event_id": [1, 2], "season": ["2025-2026", "2026-2027"]}).to_parquet(
        tmp_path / "external" / "espn" / "matches.parquet"
    )
    mapping = tmp_path / "parsed" / "match_id_mapping.parquet"

    pd.DataFrame({"match_id": ["a", "b"], "sofascore_id": ["1", "2"]}).to_parquet(mapping)
    assert rwd.step_id_mapping() == StepResult(True, "2 matches joined to the record")

    pd.DataFrame({"match_id": ["a", "b"], "sofascore_id": ["1", None]}).to_parquet(mapping)
    result = rwd.step_id_mapping()
    assert not result.ok and result.detail.startswith("1 of 2 matches of the ESPN record (2026-2027)")

    mapping.unlink()
    assert rwd.step_id_mapping() == StepResult(False, "match_id_mapping.parquet missing")


# ---------------------------------------------------------------------------
# the dashboard's refresh button and its row on the System page
# ---------------------------------------------------------------------------


@pytest.fixture
def system_page(monkeypatch, tmp_path):
    """web.app reading an empty data directory, with the ingest subprocess recorded, not run."""
    import subprocess
    import threading

    import web.app as wa

    monkeypatch.setattr(wa, "DATA_DIR", tmp_path)
    monkeypatch.setattr(wa, "get_current_season", lambda: "2026-2027")
    monkeypatch.setattr(wa, "_match_record_running", False)
    monkeypatch.setattr(wa, "_match_record_status", {"message": "", "started_at": ""})
    commands: list[list[str]] = []
    outcome = {"returncode": 0, "stderr": ""}

    def run(cmd, **kwargs):
        commands.append(list(cmd))
        return subprocess.CompletedProcess(cmd, outcome["returncode"], stdout="", stderr=outcome["stderr"])

    class _Inline(threading.Thread):
        def start(self):  # the refresh thread runs before the request returns
            self.run()

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(wa.threading, "Thread", _Inline)
    return wa, commands, outcome, tmp_path


def test_the_refresh_button_runs_the_espn_ingest_and_no_scraper(system_page):
    import sys

    wa, commands, _, _ = system_page
    client = wa.app.test_client()
    body = client.post("/api/match-record/refresh").get_json()
    assert body == {"ok": True, "message": "Match record refresh started"}
    assert commands == [[sys.executable, "-m", "scripts.data.build_espn_record", "--refresh"]]
    status = client.get("/api/match-record/status").get_json()
    assert status["running"] is False and status["status"]["message"] == "Complete"
    assert status["data"] == {"exists": False}


def test_a_failed_ingest_is_reported_with_its_last_log_line_and_a_second_click_is_refused_while_one_runs(system_page):
    wa, commands, outcome, _ = system_page
    client = wa.app.test_client()
    outcome.update(returncode=1, stderr="INFO parsing\nWARNING ESPN fetch stopped (EspnRefused: 403)\n")
    client.post("/api/match-record/refresh")
    said = client.get("/api/match-record/status").get_json()["status"]["message"]
    assert said == "Error: WARNING ESPN fetch stopped (EspnRefused: 403)"

    wa._match_record_running = True
    body = client.post("/api/match-record/refresh").get_json()
    assert body == {"ok": False, "message": "Match record refresh already running"}
    assert len(commands) == 1


def test_the_retired_scrape_endpoints_are_gone(system_page):
    wa, commands, _, _ = system_page
    client = wa.app.test_client()
    for url in ("/api/sofascore/scrape", "/api/understat/scrape"):
        assert client.post(url).status_code == 404, url
    for url in ("/api/sofascore/status", "/api/understat/status"):
        assert client.get(url).status_code == 404, url
    assert commands == []
    page = (Path(wa.__file__).parent / "templates" / "system.html").read_text()
    assert "/api/match-record/refresh" in page
    assert "sofascore/scrape" not in page and "understat" not in page.lower()


def test_the_system_page_row_is_the_last_ingest_run_not_the_last_match_played(system_page):
    """The record's tables are rewritten only when a match is new: by their
    mtime every international break read "stale". The calendar file is
    rewritten by every ingest run."""
    import os
    import time

    wa, _, _, data_dir = system_page
    cached = {
        "understat_ppda": {"fresh": False, "error": "no_data"},
        "sofascore": {"fresh": False},
        "injuries": {"fresh": True},
    }
    assert set(wa._live_data_freshness(cached)) >= {"injuries"}
    assert not {"understat_ppda", "sofascore", "match_record"} & set(wa._live_data_freshness(cached))

    sofa = data_dir / "external" / "sofascore"
    sofa.mkdir(parents=True)
    tables = sofa / "player_match_stats.parquet"
    tables.write_bytes(b"")
    calendar = sofa / "fixtures_2026_2027.json"
    calendar.write_text("[]")
    two_weeks, an_hour = time.time() - 14 * 86400, time.time() - 3600
    os.utime(tables, (two_weeks, two_weeks))  # no match for a fortnight
    os.utime(calendar, (an_hour, an_hour))  # the ingest ran an hour ago

    row = wa._live_data_freshness(cached)["match_record"]
    assert row["fresh"] is True and 0.9 <= row["age_hours"] <= 1.1

    stale = time.time() - (wa.MATCH_RECORD_FRESH_HOURS + 1) * 3600
    os.utime(calendar, (stale, stale))
    assert wa._live_data_freshness(cached)["match_record"]["fresh"] is False


# ---------------------------------------------------------------------------
# player_floors: the evidence behind a player row's tier, measured again
# ---------------------------------------------------------------------------


def _floors(monkeypatch, *, starter_gate: dict, sub_gate: dict, halves_gate: dict, seasons=("2024-2025", "2025-2026")):
    from scripts.betting import player_predictions as floors

    calls: list[str] = []

    def train(*_a, **_k):
        calls.append("train")
        return {
            "backtest": {
                "test_seasons": list(seasons),
                "markets": {"starter": dict(starter_gate), "sub": dict(sub_gate)},
                "gate": {"starter": starter_gate, "sub": sub_gate},
            },
            "halves": {"gate": halves_gate},
            "model": {"trained_through": "2026-05-24"},
        }

    monkeypatch.setattr(floors, "train", train)
    return calls


def test_player_floors_fits_the_model_once_and_says_what_passed(monkeypatch):
    yes, no = {"passed": True, "skill": 0.05}, {"passed": False, "skill": 0.001}
    calls = _floors(
        monkeypatch,
        starter_gate={"shots_o05": yes, "assists": no},
        sub_gate={"shots_o05": no},
        halves_gate={"shots_o05": yes},
    )
    result = rwd.step_player_floors()
    assert calls == ["train"]
    assert result == StepResult(
        True,
        "seasons 2024-2025 to 2025-2026: 1/2 markets pass for a starter, 0/1 for a substitute, 1/1 per half; "
        "fitted through 2026-05-24",
    )


def test_player_floors_with_nothing_scored_has_failed(monkeypatch):
    _floors(monkeypatch, starter_gate={}, sub_gate={}, halves_gate={}, seasons=())
    result = rwd.step_player_floors()
    assert not result.ok and "enough starters" in result.detail


def test_a_fit_that_is_not_a_model_fails_the_step_and_says_the_old_one_stays(monkeypatch):
    from scripts.betting import player_predictions as floors

    def train(*_a, **_k):
        raise floors.PlayerModelUnfit("the starter model of goals has 3 trees")

    monkeypatch.setattr(floors, "train", train)
    result = rwd.step_player_floors()
    assert not result.ok and "stays in use" in result.detail and "3 trees" in result.detail


def test_goal_timing_retakes_the_simulators_files_and_fails_when_the_gate_cannot_be_taken(monkeypatch):
    """A market under the bar is a measurement. A gate that could not be taken
    (a model in use with no out-of-fold file) leaves every simulator row
    unmeasured: that is a failed step, with the backtest's own reason."""
    from scripts.models import goal_process

    def retake(gate):
        return lambda: {"timeline_rebuilt": False, "profile_matches": 6215, "red_card_matches": 1202,
                        "rare_events": 7, "gate": gate}

    monkeypatch.setattr(goal_process, "retake", retake({
        "unmeasured": None, "n_matches": 1520,
        "gate": {"home_win": {"passed": True}, "ht_home": {"passed": True}, "goal_0_15": {"passed": False}}}))
    assert rwd.step_goal_timing() == StepResult(
        True, "profile on 6215 matches, red cards on 1202, 7 rare-event rates; 2 of 3 markets pass on 1520 matches")

    monkeypatch.setattr(goal_process, "retake", retake({
        "unmeasured": "the O/U 2.5 model in use has no out-of-fold probabilities of its own on file",
        "n_matches": 0, "gate": {}}))
    result = rwd.step_goal_timing()
    assert not result.ok and "could not be taken" in result.detail and "O/U 2.5" in result.detail
