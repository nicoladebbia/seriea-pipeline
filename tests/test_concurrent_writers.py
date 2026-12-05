"""Two scheduled jobs writing the same file at the same moment.

2026-12-05, 10:50: the weekly data job and the settlement ingest rebuilt the
ESPN record in the same second. Every table was written through one shared
``<name>.parquet.tmp``; one process renamed it into place and the other's
rename found nothing (``[Errno 2] ... 'players.parquet.tmp'``). The same
interleave can also rename a file the other process is still writing.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pandas as pd

from config import settings
from scraper import espn_archive as ea
from scripts.data import build_espn_record as br


def test_a_second_writer_mid_write_does_not_take_the_first_writers_temp_file(tmp_path, monkeypatch):
    """Writer A has written its temp file and not yet renamed it when writer B
    writes and renames the same table. With a shared temp name A's rename
    raises FileNotFoundError; with its own, both complete."""
    target = tmp_path / "players.parquet"
    first = pd.DataFrame({"player_id": [1, 2, 3]})
    second = pd.DataFrame({"player_id": [9]})
    real = pd.DataFrame.to_parquet
    nested = {"done": False}

    def interleaved(self, path, *args, **kwargs):
        real(self, path, *args, **kwargs)
        if not nested["done"]:
            nested["done"] = True
            settings.atomic_write_parquet(target, second)  # B: start to finish, inside A's window

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interleaved)
    settings.atomic_write_parquet(target, first)
    monkeypatch.undo()

    assert nested["done"]
    assert pd.read_parquet(target)["player_id"].tolist() == [1, 2, 3], "the last rename wins, whole"
    assert [p.name for p in tmp_path.iterdir()] == ["players.parquet"], "no temp file is left behind"


def test_every_temp_name_is_its_own_and_sits_beside_the_target(tmp_path):
    target = tmp_path / "matches.parquet"
    names = {settings.unique_tmp_path(target) for _ in range(50)}
    assert len(names) == 50
    assert {n.parent for n in names} == {tmp_path}, "same directory: the rename never crosses a filesystem"
    assert all(n.name.startswith(".") and n.suffix == ".tmp" for n in names)
    assert not list(tmp_path.glob("*.parquet")), "and no table glob reads a leftover"


def test_a_failed_write_leaves_neither_a_temp_file_nor_a_half_table(tmp_path, monkeypatch):
    target = tmp_path / "matches.parquet"
    settings.atomic_write_parquet(target, pd.DataFrame({"a": [1]}))

    def broken(self, path, *args, **kwargs):
        Path(path).write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken)
    try:
        settings.atomic_write_parquet(target, pd.DataFrame({"a": [2]}))
    except OSError:
        pass
    monkeypatch.undo()
    assert pd.read_parquet(target)["a"].tolist() == [1]
    assert [p.name for p in tmp_path.iterdir()] == ["matches.parquet"]


def test_the_raw_archive_writer_has_its_own_temp_file_too(tmp_path):
    path = tmp_path / "summaries" / "401.json.gz"
    ea.write_gz(path, {"id": 401})
    assert ea.read_gz(path)["id"] == 401
    assert [p.name for p in path.parent.iterdir()] == ["401.json.gz"]


def test_the_scheduled_writers_share_no_fixed_temp_name():
    """The record, the raw archive, the feature store, the served rows and the
    football-data season file are each written by more than one launchd job."""
    root = Path(settings.__file__).resolve().parent.parent
    for rel in ("config/settings.py", "scraper/espn_archive.py", "scraper/odds.py", "features/build.py"):
        source = (root / rel).read_text()
        fixed = [line.strip() for line in source.splitlines()
                 if "tmp =" in line and ("with_suffix(" in line or "with_name(" in line) and "getpid" not in line]
        assert fixed == [], (rel, fixed)


def test_two_refreshes_of_the_record_never_run_at_the_same_time(tmp_path, monkeypatch):
    """The second caller waits for the first, then does its own (empty) pass."""
    inside = {"now": 0, "most": 0, "runs": 0}
    guard = threading.Lock()

    def one_refresh(season, root, client):
        with guard:
            inside["now"] += 1
            inside["most"] = max(inside["most"], inside["now"])
            inside["runs"] += 1
        time.sleep(0.15)
        with guard:
            inside["now"] -= 1
        return {"source": "espn"}

    monkeypatch.setattr(br, "_refresh", one_refresh)
    threads = [threading.Thread(target=br.refresh, kwargs={"root": tmp_path}) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert inside["runs"] == 3 and inside["most"] == 1


def test_a_refresh_that_fails_releases_the_lock(tmp_path, monkeypatch):
    def boom(season, root, client):
        raise RuntimeError("parse failed")

    monkeypatch.setattr(br, "_refresh", boom)
    try:
        br.refresh(root=tmp_path)
    except RuntimeError:
        pass
    monkeypatch.setattr(br, "_refresh", lambda season, root, client: {"source": "espn"})
    done: list[dict] = []
    t = threading.Thread(target=lambda: done.append(br.refresh(root=tmp_path)))
    t.start()
    t.join(timeout=5)
    assert done == [{"source": "espn"}]
