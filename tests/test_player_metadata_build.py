"""Tests for scripts/data/build_player_metadata.py.

The bio file is built from the ESPN player directory and keyed by the match
record's own player ids. Until 2026-12 the builder walked Sofascore match JSONs
that no longer exist: it found nobody, refused to write, and the player pages
had no bios.

Every test redirects ``DIRECTORY_PATH`` and ``OUT_PATH``; the real
``data/features/player_metadata.json`` must never be touched by a test run.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from scripts.data import build_player_metadata as bpm


def _directory(path, rows: list[dict]) -> None:
    blank = {
        "player_name": None,
        "position": None,
        "date_of_birth": None,
        "height_cm": np.nan,
        "citizenship": None,
        "last_team": None,
        "appearances": np.nan,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**blank, **row} for row in rows]).to_parquet(path)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(bpm, "DIRECTORY_PATH", tmp_path / "external" / "espn" / "players.parquet")
    monkeypatch.setattr(bpm, "OUT_PATH", tmp_path / "features" / "player_metadata.json")
    return tmp_path


def test_a_player_of_the_directory_gets_his_bio_under_his_record_id(env):
    _directory(
        bpm.DIRECTORY_PATH,
        [
            {
                "player_id": 45843,
                "player_name": "Gianluigi Buffon",
                "position": "G",
                "date_of_birth": "1978-01-28",
                "height_cm": 191.8,
                "citizenship": "Italy",
                "last_team": "Parma",
            },
        ],
    )

    meta = bpm.build()

    assert set(meta) == {"45843"}  # the id player_match_stats carries, as text
    rec = meta["45843"]
    assert rec["name"] == "Gianluigi Buffon" and rec["position"] == "G" and rec["team"] == "Parma"
    assert rec["date_of_birth"] == "1978-01-28"
    assert rec["height"] == 192 and isinstance(rec["height"], int)
    assert rec["nationality"] == "Italy"
    assert rec["age"] == bpm._age_from_dob("1978-01-28")
    assert "market_value" not in rec  # ESPN has none; nothing is invented


def test_what_espn_does_not_record_is_absent_not_zero(env):
    """ESPN writes a height of 0 for "not recorded"; a youth player often has no profile at all."""
    _directory(
        bpm.DIRECTORY_PATH,
        [
            {"player_id": 5335014, "player_name": "Niccolò Turnone", "position": "D", "last_team": "Fiorentina"},
            {
                "player_id": 7,
                "player_name": "No Height",
                "date_of_birth": "2001-05-05",
                "height_cm": 0.0,
                "citizenship": "",
            },
            {"player_id": 8, "player_name": "Bad Date", "date_of_birth": "not-a-date"},
        ],
    )

    meta = bpm.build()

    assert meta["5335014"] == {"name": "Niccolò Turnone", "position": "D", "team": "Fiorentina"}
    assert "height" not in meta["7"] and "nationality" not in meta["7"] and meta["7"]["date_of_birth"] == "2001-05-05"
    assert "date_of_birth" not in meta["8"] and "age" not in meta["8"]


def test_age_is_derived_not_frozen(env):
    """Age must track the calendar. The first version of this file stored an int and rotted."""
    assert bpm._age_from_dob("2000-06-15", on=date(2026, 6, 14)) == 25
    assert bpm._age_from_dob("2000-06-15", on=date(2026, 6, 15)) == 26
    assert bpm._age_from_dob("2000-06-15", on=date(2027, 6, 15)) == 27
    assert bpm._age_from_dob("not-a-date") is None


def test_the_file_follows_the_directory(env):
    """A second run after the directory changed writes the change; the same directory writes the same file."""
    _directory(bpm.DIRECTORY_PATH, [{"player_id": 5, "player_name": "B", "height_cm": 175.0}])
    assert bpm.main() == 0
    first = json.loads(bpm.OUT_PATH.read_text())
    assert bpm.main() == 0 and json.loads(bpm.OUT_PATH.read_text()) == first

    _directory(
        bpm.DIRECTORY_PATH,
        [{"player_id": 5, "player_name": "B", "height_cm": 181.0}, {"player_id": 6, "player_name": "C"}],
    )
    assert bpm.main() == 0
    second = json.loads(bpm.OUT_PATH.read_text())
    assert second["5"]["height"] == 181 and set(second) == {"5", "6"}


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_refuses_to_overwrite_with_an_empty_result(env, state):
    """No directory, or one with nobody in it, must not blank the file every consumer reads."""
    out = bpm.OUT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"1": {"name": "Existing"}}))
    if state == "empty":
        _directory(bpm.DIRECTORY_PATH, [{"player_id": 1}])
        pd.read_parquet(bpm.DIRECTORY_PATH).iloc[0:0].to_parquet(bpm.DIRECTORY_PATH)

    assert bpm.main() == 1, "must exit non-zero when nothing was extracted"
    assert json.loads(out.read_text()) == {"1": {"name": "Existing"}}, "file must be untouched"


def test_on_the_record_on_disk_the_players_of_the_latest_matches_have_bios():
    """The ids must be the ones the player pages look up: a bio keyed by another source's id is no bio."""
    from storage.paths import DATA_DIR

    stats_path = DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet"
    if not (bpm.DIRECTORY_PATH.exists() and stats_path.exists()):
        pytest.skip("no match record on disk")
    stats = pd.read_parquet(stats_path, columns=["player_id", "date"])
    days = pd.to_datetime(stats["date"], errors="coerce")
    latest = stats[days >= days.max() - pd.Timedelta(30, unit="D")]
    ids = {str(int(p)) for p in latest["player_id"].dropna()}
    assert len(ids) > 100

    meta = bpm.build()

    assert len(ids - set(meta)) == 0
    with_birth = sum(1 for p in ids if meta[p].get("date_of_birth"))
    assert with_birth / len(ids) > 0.9
