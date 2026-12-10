"""The football-data.co.uk file of the season in play is refreshed; a finished one is not.

``download_odds`` reads the copy on disk when there is one. Until 2026-12-05
nothing ever asked the site again, so the current season's file was the first
download for ever: no match played after it had a closing price in the feature
frame. ``refresh_season_file`` is the fetch. No test here touches the network
or the repo's ``data/``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import requests

from scraper import odds

SEASON = "2026-2027"
HEADER = "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5"
ROUND_1 = "I1,22/08/2026,19:45,Udinese,Como,1,0,H,2.4,3.2,3.1,2.1,1.75"
ROUND_2 = "I1,29/08/2026,17:30,Como,Milan,0,2,A,3.4,3.3,2.2,1.95,1.9"


def _csv(*rows: str, trailing_blank: bool = True) -> str:
    body = "\n".join([HEADER, *rows]) + "\n"
    return body + (",,,,,,,,,,,,\n" if trailing_blank else "")


class _Site:
    """football-data.co.uk, answering from a script and counting the asks."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.urls: list[str] = []

    def get(self, url, timeout=None):
        self.urls.append(url)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        response = requests.Response()
        response.status_code = answer[0]
        response._content = answer[1].encode()
        response.encoding = "utf-8"
        return response


@pytest.fixture
def season_file(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(odds, "ODDS_DIR", tmp_path / "odds")
    monkeypatch.setattr(odds, "get_current_season", lambda: SEASON)
    (tmp_path / "odds").mkdir()
    return tmp_path / "odds" / "I1_2627.csv"


def _use(monkeypatch, site: _Site) -> _Site:
    monkeypatch.setattr("scraper.odds.requests.get", site.get)
    return site


def _age(path: Path, hours: float) -> None:
    then = time.time() - hours * 3600
    os.utime(path, (then, then))


def test_a_copy_younger_than_the_limit_is_not_asked_for_again(season_file, monkeypatch):
    season_file.write_text(_csv(ROUND_1))
    _age(season_file, odds.SEASON_FILE_MAX_AGE_H - 1)
    site = _use(monkeypatch, _Site())

    report = odds.refresh_season_file(SEASON)

    assert report == {"season": SEASON, "status": "fresh", "rows_before": 1, "rows_after": 1}
    assert site.urls == []


def test_an_old_copy_is_replaced_by_the_file_with_the_new_round(season_file, monkeypatch):
    season_file.write_text(_csv(ROUND_1))
    _age(season_file, odds.SEASON_FILE_MAX_AGE_H + 1)
    site = _use(monkeypatch, _Site((200, _csv(ROUND_1, ROUND_2))))

    report = odds.refresh_season_file(SEASON)

    assert report == {"season": SEASON, "status": "updated", "rows_before": 1, "rows_after": 2}
    assert site.urls == ["https://www.football-data.co.uk/mmz4281/2627/I1.csv"]
    assert season_file.read_text() == _csv(ROUND_1, ROUND_2)
    assert not list(season_file.parent.glob("*.tmp"))
    # and the reader, which never asks the site, now sees the new match
    assert list(odds.download_odds(SEASON)["HomeTeam"].dropna()) == ["Udinese", "Como"]
    assert len(site.urls) == 1


def test_no_copy_at_all_is_a_first_download(season_file, monkeypatch):
    _use(monkeypatch, _Site((200, _csv(ROUND_1))))
    report = odds.refresh_season_file(SEASON)
    assert report == {"season": SEASON, "status": "updated", "rows_before": None, "rows_after": 1}
    assert season_file.read_text() == _csv(ROUND_1)


def test_an_identical_file_is_not_rewritten_and_is_not_asked_for_again_the_same_day(season_file, monkeypatch):
    season_file.write_text(_csv(ROUND_1))
    _age(season_file, 48)
    site = _use(monkeypatch, _Site((200, _csv(ROUND_1))))

    report = odds.refresh_season_file(SEASON)

    assert report["status"] == "unchanged" and report["rows_after"] == 1
    assert time.time() - season_file.stat().st_mtime < 60  # looked at now
    assert odds.refresh_season_file(SEASON)["status"] == "fresh"
    assert len(site.urls) == 1


@pytest.mark.parametrize(
    "answer",
    [requests.ConnectionError("no route"), (503, "busy"), (403, "refused")],
    ids=["unreachable", "server-error", "refused"],
)
def test_a_failed_download_leaves_the_copy_on_disk_as_it_was(season_file, monkeypatch, answer):
    season_file.write_text(_csv(ROUND_1))
    _age(season_file, 48)
    stamp = season_file.stat().st_mtime_ns
    _use(monkeypatch, _Site(answer))

    report = odds.refresh_season_file(SEASON)

    assert report["status"] == "failed" and report["error"]
    assert (report["rows_before"], report["rows_after"]) == (1, 1)
    assert season_file.read_text() == _csv(ROUND_1) and season_file.stat().st_mtime_ns == stamp


@pytest.mark.parametrize(
    "body",
    ["<html><body>Service unavailable</body></html>", HEADER + "\n", _csv(ROUND_1)],
    ids=["an-error-page", "a-header-and-no-match", "one-match-fewer"],
)
def test_a_download_with_fewer_matches_than_the_copy_on_disk_is_refused(season_file, monkeypatch, body):
    season_file.write_text(_csv(ROUND_1, ROUND_2))
    _age(season_file, 48)
    stamp = season_file.stat().st_mtime_ns
    _use(monkeypatch, _Site((200, body)))

    report = odds.refresh_season_file(SEASON)

    assert report["status"] == "rejected" and "copy on disk 2" in report["error"]
    assert report["rows_after"] == 2
    assert season_file.read_text() == _csv(ROUND_1, ROUND_2) and season_file.stat().st_mtime_ns == stamp


def test_an_error_page_is_never_a_first_download(season_file, monkeypatch):
    _use(monkeypatch, _Site((200, "<html><body>Not found</body></html>")))
    assert odds.refresh_season_file(SEASON)["status"] == "rejected"
    assert not season_file.exists()


def test_a_finished_season_is_never_refreshed(season_file, monkeypatch):
    finished = season_file.with_name("I1_2526.csv")
    finished.write_text(_csv(ROUND_1))
    _age(finished, 24 * 400)
    site = _use(monkeypatch, _Site())

    report = odds.refresh_season_file("2025-2026")

    assert report["status"] == "not_current" and site.urls == []
    assert finished.read_text() == _csv(ROUND_1)


def test_an_unreadable_copy_is_replaced_by_a_good_download(season_file, monkeypatch):
    season_file.write_bytes(b"\xff\xfe\x00 not a csv \x00")
    _use(monkeypatch, _Site((200, _csv(ROUND_1))))
    report = odds.refresh_season_file(SEASON)
    assert report["status"] == "updated" and report["rows_before"] is None and report["rows_after"] == 1
    assert season_file.read_text() == _csv(ROUND_1)


def test_the_default_season_is_the_one_being_played(season_file, monkeypatch):
    site = _use(monkeypatch, _Site((200, _csv(ROUND_1))))
    assert odds.refresh_season_file()["season"] == SEASON
    assert site.urls == ["https://www.football-data.co.uk/mmz4281/2627/I1.csv"]


def test_the_odds_columns_come_out_in_the_same_order_on_every_build():
    """ODDS_COLUMNS is a set: iterating it put the same columns in a different
    order in every process, so two builds of the same inputs differed by
    position (found comparing two frames cell for cell, 2026-12-05). The
    copy-dedup keeps the earlier of two equal columns, so order is not free."""
    import pandas as pd

    from scraper.odds import merge_odds_with_matches

    books = ["B365H", "B365D", "B365A", "PSH", "PSD", "PSA", "MaxH", "MaxD", "MaxA", "AvgH", "AvgD", "AvgA",
             "B365>2.5", "B365<2.5", "Avg>2.5", "Avg<2.5", "AHh"]
    odds = pd.DataFrame([{"Date": "05/12/2026", "HomeTeam": "Inter", "AwayTeam": "Milan",
                          **{b: 2.0 + i / 10 for i, b in enumerate(books)}}])
    matches = pd.DataFrame([{"match_date": "2026-12-05", "home_team": "Inter", "away_team": "Milan"}])
    out = merge_odds_with_matches(matches, odds)
    cols = [c for c in out.columns if c.startswith("odds_")]
    assert len(cols) == len(books) and cols == sorted(cols)
    assert out.loc[0, "odds_B365H"] == 2.0
