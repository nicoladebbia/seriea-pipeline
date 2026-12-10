"""The injury list is a day's list.

Until 2026-12-05 ``get_current_injuries(auto_scrape=True)`` took a snapshot
only when no file of the last seven days existed: one list a week. The line-up
predictor drops a list more than two days old, so for four days of seven nobody
was left out of an eleven for injury, and the daily archive that is to bring
the injury columns back into the frame grew one file a week.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from scraper import injuries as inj

COLUMNS = ["player_name", "team", "injury_type", "start_date", "expected_return", "is_currently_out", "source", "scraped_at"]


def _list(*names: str) -> pd.DataFrame:
    return pd.DataFrame([[name, "Inter", "Knock", None, None, True, "transfermarkt", "now"] for name in names], columns=COLUMNS)


@pytest.fixture
def lists(tmp_path, monkeypatch):
    """The snapshot folder in tmp, and a scrape that answers from a queue and counts its calls."""
    monkeypatch.setattr(inj, "INJURIES_DIR", tmp_path)
    state = {"calls": 0, "answers": []}

    def scrape(delay: float = 2.5, league: str = "serie_a") -> pd.DataFrame:
        state["calls"] += 1
        frame = state["answers"].pop(0) if state["answers"] else pd.DataFrame()
        if not frame.empty:  # the real one writes the day's file when it has rows
            frame.to_parquet(tmp_path / f"injuries_{date.today().isoformat()}.parquet")
        return frame

    monkeypatch.setattr(inj, "scrape_all_injuries", scrape)
    return state, tmp_path


def _on_file(folder, days_ago: int, *names: str) -> None:
    day = date.today() - timedelta(days=days_ago)
    _list(*names).to_parquet(folder / f"injuries_{day.isoformat()}.parquet")


def test_yesterdays_list_on_file_does_not_stand_in_for_todays(lists):
    state, folder = lists
    _on_file(folder, 1, "Yesterday's Man")
    state["answers"] = [_list("Today's Man")]
    assert list(inj.get_current_injuries(auto_scrape=True)["player_name"]) == ["Today's Man"]
    assert state["calls"] == 1
    # the day's list is on file now: no second request that day, from any run
    assert list(inj.get_current_injuries(auto_scrape=True)["player_name"]) == ["Today's Man"]
    assert state["calls"] == 1


def test_a_reader_on_a_request_path_never_asks(lists):
    state, folder = lists
    assert inj.get_current_injuries().empty and state["calls"] == 0
    _on_file(folder, 2, "Two Days Ago")
    assert list(inj.get_current_injuries()["player_name"]) == ["Two Days Ago"]
    assert state["calls"] == 0


def test_a_list_that_could_not_be_taken_is_not_asked_for_by_every_run(lists):
    """The morning, evening and incremental runs all ask; a refusing site gets
    one request, then the newest list on file is used until the retry is due."""
    state, folder = lists
    _on_file(folder, 1, "Yesterday's Man")
    assert list(inj.get_current_injuries(auto_scrape=True)["player_name"]) == ["Yesterday's Man"]
    assert list(inj.get_current_injuries(auto_scrape=True)["player_name"]) == ["Yesterday's Man"]
    assert state["calls"] == 1

    # the retry comes due: asked again, and this time it answers
    import json

    attempts = folder / inj.ATTEMPT_FILE
    was = json.loads(attempts.read_text())
    stale = (inj.now_utc() - timedelta(hours=inj.SCRAPE_RETRY_HOURS, minutes=1)).isoformat()
    attempts.write_text(json.dumps({**was, "serie_a": stale}))
    state["answers"] = [_list("Today's Man")]
    assert list(inj.get_current_injuries(auto_scrape=True)["player_name"]) == ["Today's Man"]
    assert state["calls"] == 2


def test_a_list_a_week_old_is_nobodys_list(lists):
    _state, folder = lists
    _on_file(folder, 7, "Long Ago")
    assert inj.get_current_injuries().empty
