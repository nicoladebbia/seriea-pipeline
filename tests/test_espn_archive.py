"""The ESPN archive downloader, against a fake ESPN that serves two real matches.

No request leaves the machine: ``EspnClient`` is given a fake session (so its
own status handling runs for real), ``requests`` itself is trip-wired, the
retry pauses are zero and every file lands under ``tmp_path``.

The fake serves the scoreboard day and the summary of the two archived
specimens in ``tests/fixtures/espn/`` (see the README there) and counts every
request by kind, which is what "resumable" is measured against.
"""

from __future__ import annotations

import copy
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import requests

from scraper import espn_archive as ea

FIXTURES = Path(__file__).parent / "fixtures" / "espn"

OLD = {"season": "2025-2026", "event_id": "736891", "day": "20251109"}
NEW = {"season": "2026-2027", "event_id": "401874980", "day": "20261027"}
KICKOFF_OLD = datetime(2025, 11, 9, 14, 0, tzinfo=UTC)
# A moment after both specimens were played.
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


def _fixture_board(spec: dict) -> dict:
    board = ea.read_gz(FIXTURES / f"archive_scoreboard_{spec['season']}_{spec['day']}.json.gz")
    board.pop("_archive")  # ESPN does not send our stamp
    return board


def _fixture_summary(spec: dict) -> dict:
    summary = ea.read_gz(FIXTURES / f"archive_summary_{spec['season']}_{spec['event_id']}.json.gz")
    summary.pop("_archive")
    return summary


class _Response:
    def __init__(self, status: int, payload=None, bad_json: bool = False) -> None:
        self.status_code = status
        self._payload = payload
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._payload


class FakeEspn:
    """Stands in for ``requests.Session``: answers the three requests the archive makes."""

    def __init__(self) -> None:
        self.calendars: dict[str, list[str]] = {}  # probe date (yyyy1015) -> calendar entries
        self.boards: dict[str, dict] = {}  # yyyymmdd -> scoreboard payload
        self.summaries: dict[str, dict] = {}  # event id -> summary payload
        self.answers: dict[tuple[str, str], list] = {}  # (kind, key) -> queued statuses / exceptions
        self.calls: list[tuple[str, str]] = []

    def serve(self, spec: dict) -> None:
        board = _fixture_board(spec)
        probe = f"{spec['season'][:4]}1015"
        self.calendars.setdefault(probe, []).append(f"{spec['day'][:4]}-{spec['day'][4:6]}-{spec['day'][6:]}T08:00Z")
        self.boards[spec["day"]] = board
        summary = _fixture_summary(spec)
        # what the real payload also carries and the archive is meant to drop
        summary.update({"news": {"articles": ["x"] * 3}, "videos": [{"id": 1}], "article": {"h": 1}, "broadcasts": []})
        self.summaries[spec["event_id"]] = summary

    def count(self, kind: str, key: str | None = None) -> int:
        return sum(1 for k, v in self.calls if k == kind and (key is None or v == key))

    def get(self, url: str, params: dict | None = None, timeout: float | None = None) -> _Response:
        assert url.startswith(ea.BASE_URL + "/ita.1/"), url
        assert timeout == ea.TIMEOUT_S
        params = params or {}
        if url.endswith("/summary"):
            kind, key = "summary", params["event"]
        elif params["dates"] in self.calendars:
            kind, key = "calendar", params["dates"]
        else:
            kind, key = "day", params["dates"]
        self.calls.append((kind, key))
        queued = self.answers.get((kind, key))
        if queued:
            answer = queued.pop(0) if len(queued) > 1 else queued[0]
            if isinstance(answer, Exception):
                raise answer
            if answer == "bad-json":
                return _Response(200, bad_json=True)
            if answer != 200:
                return _Response(answer)
        if kind == "calendar":
            return _Response(200, {"leagues": [{"calendar": list(self.calendars[key])}], "events": []})
        if kind == "day":
            return _Response(200, copy.deepcopy(self.boards.get(key, {"events": []})))
        if key not in self.summaries:
            return _Response(404)
        return _Response(200, copy.deepcopy(self.summaries[key]))


@pytest.fixture(autouse=True)
def _no_network_no_sleep_no_real_archive(monkeypatch, tmp_path):
    def _trip(*args, **kwargs):
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(requests.sessions.Session, "request", _trip)
    monkeypatch.setattr(ea, "RETRY_PAUSES_S", (0, 0, 0))
    monkeypatch.setattr(ea, "ARCHIVE_DIR", tmp_path / "default-archive-must-stay-empty")
    yield
    assert not (tmp_path / "default-archive-must-stay-empty").exists()


@pytest.fixture
def espn() -> FakeEspn:
    fake = FakeEspn()
    fake.serve(OLD)
    return fake


def _client(fake: FakeEspn) -> ea.EspnClient:
    return ea.EspnClient(interval_s=0, session=fake)  # type: ignore[arg-type]


def _run(fake: FakeEspn, root: Path, season: str = OLD["season"], now: datetime = NOW) -> dict[str, int]:
    return ea.archive_season(_client(fake), season, root=root, now=now)


def _second_event(board: dict, event_id: str, completed: bool) -> dict:
    """A copy of the day's real event under another id, finished or still to be played."""
    event = copy.deepcopy(board["events"][0])
    event["id"] = event_id
    event["status"]["type"].update(
        {
            "name": "STATUS_FULL_TIME" if completed else "STATUS_SCHEDULED",
            "state": "post" if completed else "pre",
            "completed": completed,
        }
    )
    return event


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------


def test_paths_follow_the_documented_layout(tmp_path):
    assert ea.summary_path("2025-2026", "736891", tmp_path) == tmp_path / "summaries" / "2025-2026" / "736891.json.gz"
    assert (
        ea.scoreboard_path("2025-2026", "20251109", tmp_path)
        == tmp_path / "scoreboards" / "2025-2026" / "20251109.json.gz"
    )
    # without a root they sit under the module's archive directory, read at call time
    assert ea.summary_path("2025-2026", "1") == ea.ARCHIVE_DIR / "summaries" / "2025-2026" / "1.json.gz"
    assert ea.scoreboard_path("2025-2026", "20250101").parent == ea.ARCHIVE_DIR / "scoreboards" / "2025-2026"


def test_gzip_json_round_trip_keeps_the_text(tmp_path):
    path = tmp_path / "deep" / "er" / "x.json.gz"
    payload = {"name": "Leo Østigard", "n": [1, 2.5, None], "nested": {"ok": True}}
    ea.write_gz(path, payload)
    assert ea.read_gz(path) == payload
    assert path.read_bytes()[:2] == b"\x1f\x8b"  # really gzip, not JSON with a .gz name


def test_a_failed_write_leaves_the_previous_file_whole(tmp_path):
    path = tmp_path / "summaries" / "2025-2026" / "1.json.gz"
    ea.write_gz(path, {"version": 1})
    with pytest.raises(TypeError):
        ea.write_gz(path, {"version": 2, "unserialisable": {1, 2}})
    assert ea.read_gz(path) == {"version": 1}
    assert [p.name for p in path.parent.glob("*.json.gz")] == ["1.json.gz"]
    # and a later good write replaces it
    ea.write_gz(path, {"version": 3})
    assert ea.read_gz(path) == {"version": 3}


def test_seasons_between():
    assert ea.seasons_between("2023-2024", "2025-2026") == ["2023-2024", "2024-2025", "2025-2026"]
    assert ea.seasons_between("2025-2026", "2025-2026") == ["2025-2026"]
    assert ea.seasons_between("2026-2027", "2025-2026") == []


# ---------------------------------------------------------------------------
# the client
# ---------------------------------------------------------------------------


def test_client_returns_the_payload_and_counts_the_request(espn):
    client = _client(espn)
    board = client.get("ita.1/scoreboard", {"dates": OLD["day"]})
    assert [e["id"] for e in board["events"]] == [OLD["event_id"]]
    assert client.requests_made == 1 and espn.calls == [("day", OLD["day"])]


@pytest.mark.parametrize("status", [400, 404])
def test_client_answers_none_when_espn_says_there_is_no_such_thing(espn, status):
    espn.answers[("summary", "1")] = [status]
    client = _client(espn)
    assert client.get("ita.1/summary", {"event": "1"}) is None
    assert client.requests_made == 1


@pytest.mark.parametrize("status", [403, 429])
def test_a_refusal_is_never_retried(espn, status):
    espn.answers[("summary", OLD["event_id"])] = [status]
    client = _client(espn)
    with pytest.raises(ea.EspnRefused):
        client.get("ita.1/summary", {"event": OLD["event_id"]})
    assert client.requests_made == 1 and espn.count("summary") == 1
    # the same request on a healthy server goes through: the refusal came from the status, not the fake
    del espn.answers[("summary", OLD["event_id"])]
    assert _client(espn).get("ita.1/summary", {"event": OLD["event_id"]})["header"]["id"] == OLD["event_id"]


@pytest.mark.parametrize("failure", [500, 503, "bad-json", requests.ConnectionError("reset"), requests.Timeout("slow")])
def test_a_server_error_is_retried_and_then_the_run_stops(espn, failure):
    key = ("summary", OLD["event_id"])
    espn.answers[key] = [failure]
    client = _client(espn)
    with pytest.raises(ea.EspnUnavailable):
        client.get("ita.1/summary", {"event": OLD["event_id"]})
    assert client.requests_made == 1 + len(ea.RETRY_PAUSES_S) == 4
    # one bad answer, then a good one: the caller never sees the failure
    espn.calls.clear()
    espn.answers[key] = [failure, 200]
    recovered = _client(espn)
    assert recovered.get("ita.1/summary", {"event": OLD["event_id"]})["header"]["id"] == OLD["event_id"]
    assert recovered.requests_made == 2


# ---------------------------------------------------------------------------
# the season calendar
# ---------------------------------------------------------------------------


def test_season_calendar_reads_the_real_calendar_shape():
    real = ea.read_gz(FIXTURES / f"archive_scoreboard_{OLD['season']}_{OLD['day']}.json.gz")["leagues"][0]["calendar"]
    assert len(real) == 132 and real[0] == "2025-08-23T07:00Z"
    fake = FakeEspn()
    fake.calendars["20251015"] = list(reversed(real)) + real[:3]  # unordered, with repeats
    days = ea.season_calendar(_client(fake), "2025-2026")
    assert len(days) == 132 and days == sorted(days)
    assert days[0] == "20250823" and OLD["day"] in days
    assert all(len(d) == 8 and d.isdigit() for d in days)
    # one request: a mid-October day of the season's first year
    assert fake.calls == [("calendar", "20251015")]


def test_season_calendar_accepts_dated_entries_and_ignores_junk():
    fake = FakeEspn()
    fake.calendars["20251015"] = [{"startDate": "2025-09-01T07:00Z"}, "2025-09-02T07:00Z", None, "", {"label": "x"}]
    assert ea.season_calendar(_client(fake), "2025-2026") == ["20250901", "20250902"]


def test_no_calendar_means_no_days_and_no_files(tmp_path):
    fake = FakeEspn()
    fake.calendars["20251015"] = []
    assert ea.season_calendar(_client(fake), "2025-2026") == []
    stats = _run(fake, tmp_path / "archive")
    assert stats == {
        "days": 0,
        "days_fetched": 0,
        "matches_finished": 0,
        "summaries_fetched": 0,
        "summaries_missing": 0,
    }
    assert not (tmp_path / "archive").exists()
    fake.answers[("calendar", "20251015")] = [404]
    assert ea.season_calendar(_client(fake), "2025-2026") == []


# ---------------------------------------------------------------------------
# one season, end to end
# ---------------------------------------------------------------------------


def test_first_run_saves_the_day_and_the_finished_match(espn, tmp_path):
    started = datetime.now(UTC)
    stats = _run(espn, tmp_path)
    assert stats == {
        "days": 1,
        "days_fetched": 1,
        "matches_finished": 1,
        "summaries_fetched": 1,
        "summaries_missing": 0,
    }
    assert espn.calls == [("calendar", "20251015"), ("day", OLD["day"]), ("summary", OLD["event_id"])]

    board = ea.read_gz(ea.scoreboard_path(OLD["season"], OLD["day"], tmp_path))
    assert [e["id"] for e in board["events"]] == [OLD["event_id"]]
    assert board["_archive"] == {"fetched_at": NOW.isoformat(), "season": OLD["season"], "day": OLD["day"]}

    summary = ea.read_gz(ea.summary_path(OLD["season"], OLD["event_id"], tmp_path))
    assert summary["_archive"]["season"] == OLD["season"] and summary["_archive"]["event_id"] == OLD["event_id"]
    fetched = datetime.fromisoformat(summary["_archive"]["fetched_at"])
    assert fetched.tzinfo is not None and fetched >= started
    # the record is kept whole, the media blocks are not
    assert set(espn.summaries[OLD["event_id"]]) >= set(ea.DROPPED_KEYS)
    assert not set(summary) & set(ea.DROPPED_KEYS)
    for kept in ("boxscore", "rosters", "keyEvents", "commentary", "gameInfo", "header"):
        assert summary[kept] == espn.summaries[OLD["event_id"]][kept], kept
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["20251109.json.gz", "736891.json.gz"]


def test_a_second_run_over_an_unchanged_espn_asks_for_nothing_but_the_calendar(espn, tmp_path):
    first = _run(espn, tmp_path)
    assert espn.count("summary") == 1 and espn.count("day") == 1 and first["summaries_fetched"] == 1
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json.gz")}
    assert len(before) == 2

    espn.calls.clear()
    second = _run(espn, tmp_path)
    assert espn.count("summary") == 0 and espn.count("day") == 0
    assert espn.calls == [("calendar", "20251015")]
    assert second == {
        "days": 1,
        "days_fetched": 0,
        "matches_finished": 1,
        "summaries_fetched": 0,
        "summaries_missing": 0,
    }
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.json.gz")} == before


def test_a_match_that_is_not_finished_is_not_fetched_until_it_is(espn, tmp_path):
    board = espn.boards[OLD["day"]]
    board["events"].append(_second_event(board, "999001", completed=False))
    espn.summaries["999001"] = {"header": {"id": "999001"}}

    stats = _run(espn, tmp_path)
    assert stats["matches_finished"] == 1 and stats["summaries_fetched"] == 1
    assert espn.count("summary", OLD["event_id"]) == 1 and espn.count("summary", "999001") == 0
    assert not ea.summary_path(OLD["season"], "999001", tmp_path).exists()

    # the day is not final while a match on it is open: it is listed again, the saved match is not
    espn.calls.clear()
    _run(espn, tmp_path)
    assert espn.count("day", OLD["day"]) == 1 and espn.count("summary") == 0

    board["events"][1] = _second_event(board, "999001", completed=True)
    espn.calls.clear()
    stats = _run(espn, tmp_path)
    assert stats["matches_finished"] == 2 and stats["summaries_fetched"] == 1
    assert espn.count("summary", "999001") == 1 and espn.count("summary", OLD["event_id"]) == 0
    assert ea.read_gz(ea.summary_path(OLD["season"], "999001", tmp_path))["header"]["id"] == "999001"

    # and now the day is final
    espn.calls.clear()
    _run(espn, tmp_path)
    assert espn.calls == [("calendar", "20251015")]


def test_a_summary_espn_does_not_have_is_counted_and_the_run_goes_on(espn, tmp_path):
    board = espn.boards[OLD["day"]]
    board["events"].insert(0, _second_event(board, "999002", completed=True))  # no summary served for it
    stats = _run(espn, tmp_path)
    assert stats["matches_finished"] == 2 and stats["summaries_missing"] == 1 and stats["summaries_fetched"] == 1
    assert not ea.summary_path(OLD["season"], "999002", tmp_path).exists()
    assert ea.summary_path(OLD["season"], OLD["event_id"], tmp_path).exists()


def test_a_day_espn_cannot_list_is_skipped_without_a_file(espn, tmp_path):
    espn.calendars["20251015"].insert(0, "2025-11-02T08:00Z")
    espn.answers[("day", "20251102")] = [404]
    stats = _run(espn, tmp_path)
    assert stats["days"] == 2 and stats["days_fetched"] == 1 and stats["summaries_fetched"] == 1
    assert not ea.scoreboard_path(OLD["season"], "20251102", tmp_path).exists()
    assert ea.scoreboard_path(OLD["season"], OLD["day"], tmp_path).exists()


def test_seasons_are_archived_newest_first_into_their_own_directories(tmp_path, monkeypatch):
    fake = FakeEspn()
    fake.serve(OLD)
    fake.serve(NEW)
    client = _client(fake)  # the real class, built before the name is swapped
    monkeypatch.setattr(ea, "EspnClient", lambda interval_s=0.0: client)
    report = ea.archive([OLD["season"], NEW["season"]], root=tmp_path, interval_s=0)
    assert list(report) == [NEW["season"], OLD["season"]]
    assert all(r["summaries_fetched"] == 1 and r["matches_finished"] == 1 for r in report.values())
    assert [k for k, _ in fake.calls].index("summary") < fake.calls.index(("calendar", "20251015"))
    for spec in (OLD, NEW):
        saved = ea.read_gz(ea.summary_path(spec["season"], spec["event_id"], tmp_path))
        assert saved["header"]["id"] == spec["event_id"] and saved["_archive"]["season"] == spec["season"]
    assert not ea.summary_path(OLD["season"], NEW["event_id"], tmp_path).exists()


# ---------------------------------------------------------------------------
# refusals and failures
# ---------------------------------------------------------------------------


def _two_finished_matches(espn: FakeEspn) -> None:
    board = espn.boards[OLD["day"]]
    board["events"].append(_second_event(board, "999003", completed=True))
    espn.summaries["999003"] = {"header": {"id": "999003"}, "boxscore": {}}


def _assert_no_debris(root: Path) -> None:
    assert not [p for p in root.rglob("*") if p.is_file() and not p.name.endswith(".json.gz")]
    files = list(root.rglob("*.json.gz"))
    assert files
    for path in files:
        assert isinstance(ea.read_gz(path), dict), path  # every file on disk is a whole payload


def test_a_refused_summary_stops_the_run_and_leaves_nothing_half_written(espn, tmp_path):
    _two_finished_matches(espn)
    espn.answers[("summary", "999003")] = [403]
    with pytest.raises(ea.EspnRefused):
        _run(espn, tmp_path)
    assert espn.count("summary", "999003") == 1  # asked once, not again
    assert ea.summary_path(OLD["season"], OLD["event_id"], tmp_path).exists()
    assert not ea.summary_path(OLD["season"], "999003", tmp_path).exists()
    _assert_no_debris(tmp_path)

    # the next run picks up exactly where the refusal stopped it
    del espn.answers[("summary", "999003")]
    espn.calls.clear()
    stats = _run(espn, tmp_path)
    assert stats["summaries_fetched"] == 1 and espn.count("summary") == 1
    assert espn.count("summary", "999003") == 1 and espn.count("day") == 0
    assert ea.read_gz(ea.summary_path(OLD["season"], "999003", tmp_path))["header"]["id"] == "999003"
    _assert_no_debris(tmp_path)


def test_a_refused_day_stops_the_run_before_any_match_is_asked_for(espn, tmp_path):
    espn.answers[("day", OLD["day"])] = [429]
    with pytest.raises(ea.EspnRefused):
        _run(espn, tmp_path)
    assert espn.count("day") == 1 and espn.count("summary") == 0
    assert not list(tmp_path.rglob("*.json.gz")) and not list(tmp_path.rglob("*.tmp"))
    # nothing was saved, so the healthy run starts from the top
    del espn.answers[("day", OLD["day"])]
    assert _run(espn, tmp_path)["summaries_fetched"] == 1


def test_a_server_that_keeps_failing_stops_the_run_with_the_earlier_files_intact(espn, tmp_path):
    _two_finished_matches(espn)
    espn.answers[("summary", "999003")] = [502]
    with pytest.raises(ea.EspnUnavailable):
        _run(espn, tmp_path)
    assert espn.count("summary", "999003") == 4  # the first try and three retries
    assert not ea.summary_path(OLD["season"], "999003", tmp_path).exists()
    _assert_no_debris(tmp_path)
    assert ea.read_gz(ea.summary_path(OLD["season"], OLD["event_id"], tmp_path))["header"]["id"] == OLD["event_id"]


def test_main_reports_a_refusal_and_an_outage_with_different_exit_codes(monkeypatch):
    monkeypatch.setattr("sys.argv", ["espn_archive", "--season", "2025-2026", "--interval", "0"])
    seen: list[list[str]] = []

    def _ok(seasons, interval_s):
        seen.append(seasons)
        return {s: {"summaries_fetched": 2} for s in seasons}

    monkeypatch.setattr(ea, "archive", _ok)
    assert ea.main() == 0 and seen == [["2025-2026"]]

    def _refused(seasons, interval_s):
        raise ea.EspnRefused("HTTP 403")

    monkeypatch.setattr(ea, "archive", _refused)
    assert ea.main() == 2

    def _down(seasons, interval_s):
        raise ea.EspnUnavailable("HTTP 503")

    monkeypatch.setattr(ea, "archive", _down)
    assert ea.main() == 1


# ---------------------------------------------------------------------------
# when a cached day is final
# ---------------------------------------------------------------------------


def _day_file(tmp_path: Path, day: str, events: list[dict], fetched_at: datetime | None) -> Path:
    path = ea.scoreboard_path("2025-2026", day, tmp_path)
    payload: dict = {"events": events}
    if fetched_at is not None:
        payload["_archive"] = {"fetched_at": fetched_at.isoformat()}
    ea.write_gz(path, payload)
    return path


def _ev(completed: bool) -> dict:
    return {"id": "1", "status": {"type": {"completed": completed}}}


def test_a_day_is_final_once_every_match_on_it_has_finished(tmp_path):
    now = datetime(2025, 11, 20, 9, 0, tzinfo=UTC)
    missing = ea.scoreboard_path("2025-2026", "20251101", tmp_path)
    assert ea._day_needs_fetch(missing, "20251101", now) is True
    done = _day_file(tmp_path, "20251102", [_ev(True), _ev(True)], now - timedelta(days=10))
    assert ea._day_needs_fetch(done, "20251102", now) is False
    # one open match keeps a past day open, however long ago it was listed
    open_day = _day_file(tmp_path, "20251103", [_ev(True), _ev(False)], now - timedelta(days=10))
    assert ea._day_needs_fetch(open_day, "20251103", now) is True
    # today, with matches still to play
    today = _day_file(tmp_path, "20251120", [_ev(False)], now - timedelta(minutes=5))
    assert ea._day_needs_fetch(today, "20251120", now) is True


def test_a_future_day_is_listed_again_only_after_a_day(tmp_path):
    now = datetime(2025, 11, 20, 9, 0, tzinfo=UTC)
    assert ea.FUTURE_DAY_TTL_H == 24
    fresh = _day_file(tmp_path, "20251201", [_ev(False)], now - timedelta(hours=23, minutes=59))
    assert ea._day_needs_fetch(fresh, "20251201", now) is False
    edge = _day_file(tmp_path, "20251202", [_ev(False)], now - timedelta(hours=24))
    assert ea._day_needs_fetch(edge, "20251202", now) is False  # "after this long": 24h exactly is not yet
    stale = _day_file(tmp_path, "20251203", [_ev(False)], now - timedelta(hours=24, seconds=1))
    assert ea._day_needs_fetch(stale, "20251203", now) is True
    unstamped = _day_file(tmp_path, "20251204", [_ev(False)], None)
    assert ea._day_needs_fetch(unstamped, "20251204", now) is True


def test_an_empty_past_day_is_kept_once_it_was_seen_after_the_day_ended(tmp_path):
    now = datetime(2025, 11, 20, 9, 0, tzinfo=UTC)
    same_day = _day_file(tmp_path, "20251105", [], datetime(2025, 11, 5, 23, 0, tzinfo=UTC))
    assert ea._day_needs_fetch(same_day, "20251105", now) is True  # matches could still have been added
    before = _day_file(tmp_path, "20251106", [], datetime(2025, 11, 1, 8, 0, tzinfo=UTC))
    assert ea._day_needs_fetch(before, "20251106", now) is True
    after = _day_file(tmp_path, "20251107", [], datetime(2025, 11, 8, 0, 5, tzinfo=UTC))
    assert ea._day_needs_fetch(after, "20251107", now) is False
    unstamped = _day_file(tmp_path, "20251108", [], None)
    assert ea._day_needs_fetch(unstamped, "20251108", now) is True


@pytest.mark.parametrize("content", [b"", b"not gzip at all"])
def test_an_unreadable_file_is_fetched_again(tmp_path, content):
    day = ea.scoreboard_path("2025-2026", "20251102", tmp_path)
    summary = ea.summary_path("2025-2026", "1", tmp_path)
    for path in (day, summary):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    assert ea._day_needs_fetch(day, "20251102", NOW) is True
    assert ea._summary_needs_fetch(summary, KICKOFF_OLD) is True


# ---------------------------------------------------------------------------
# when a saved summary is fetched once more
# ---------------------------------------------------------------------------


def _summary_file(tmp_path: Path, fetched_at: datetime | None, event_id: str = OLD["event_id"]) -> Path:
    path = ea.summary_path(OLD["season"], event_id, tmp_path)
    payload: dict = {"header": {"id": event_id}, "draft": True}
    if fetched_at is not None:
        payload["_archive"] = {"fetched_at": fetched_at.isoformat(), "season": OLD["season"], "event_id": event_id}
    ea.write_gz(path, payload)
    return path


def test_the_settle_rule_and_its_boundary(tmp_path):
    assert ea.SETTLE_HOURS == 12
    settle = timedelta(hours=ea.SETTLE_HOURS)
    missing = ea.summary_path(OLD["season"], "nope", tmp_path)
    assert ea._summary_needs_fetch(missing, KICKOFF_OLD) is True
    assert ea._summary_needs_fetch(missing, None) is True

    early = _summary_file(tmp_path, KICKOFF_OLD + timedelta(hours=3))
    assert ea._summary_needs_fetch(early, KICKOFF_OLD) is True
    just_inside = _summary_file(tmp_path, KICKOFF_OLD + settle - timedelta(seconds=1))
    assert ea._summary_needs_fetch(just_inside, KICKOFF_OLD) is True
    on_the_line = _summary_file(tmp_path, KICKOFF_OLD + settle)
    assert ea._summary_needs_fetch(on_the_line, KICKOFF_OLD) is False  # "less than" SETTLE_HOURS
    settled = _summary_file(tmp_path, KICKOFF_OLD + timedelta(days=30))
    assert ea._summary_needs_fetch(settled, KICKOFF_OLD) is False

    # with no kickoff to measure against, or no stamp, a saved file is kept
    assert ea._summary_needs_fetch(early, None) is False
    unstamped = _summary_file(tmp_path, None)
    assert ea._summary_needs_fetch(unstamped, KICKOFF_OLD) is False


def test_a_summary_saved_too_soon_after_kickoff_is_fetched_once_more(espn, tmp_path):
    draft = _summary_file(tmp_path, KICKOFF_OLD + timedelta(hours=3))
    assert ea.read_gz(draft)["draft"] is True

    stats = _run(espn, tmp_path)
    assert stats["summaries_fetched"] == 1 and espn.count("summary", OLD["event_id"]) == 1
    saved = ea.read_gz(draft)
    assert "draft" not in saved and saved["boxscore"] == espn.summaries[OLD["event_id"]]["boxscore"]

    # the new stamp is well past the settle window (the match is a year old): not fetched again
    espn.calls.clear()
    assert _run(espn, tmp_path)["summaries_fetched"] == 0 and espn.count("summary") == 0

    # differential: the same file stamped after the window is never touched at all
    other = tmp_path / "other"
    settled = _summary_file(other, KICKOFF_OLD + timedelta(hours=ea.SETTLE_HOURS))
    espn.calls.clear()
    assert _run(espn, other)["summaries_fetched"] == 0 and espn.count("summary") == 0
    assert ea.read_gz(settled)["draft"] is True


class _Clock(datetime):
    """``datetime`` whose ``now()`` is set by the test (the module calls ``datetime.now(UTC)``)."""

    current: datetime = NOW

    @classmethod
    def now(cls, tz=None):
        return cls.current


def test_a_match_is_fetched_once_and_then_once_more_however_often_the_job_runs(espn, tmp_path, monkeypatch):
    """The rule only asked whether the SAVED copy was taken inside the settle window, so every run inside the
    window re-downloaded every match of the day and stamped it inside the window again: with a run every two
    hours a match was fetched four times (K+3h, K+5h, K+7h, K+13h), and the count grew with how often the job
    runs. The window must also be over now."""
    monkeypatch.setattr(ea, "datetime", _Clock)
    fetched_at = []
    for hours in (3, 5, 7, 13, 14, 30):
        _Clock.current = KICKOFF_OLD + timedelta(hours=hours)
        before = espn.count("summary", OLD["event_id"])
        ea.archive_season(_client(espn), OLD["season"], root=tmp_path, now=_Clock.current)
        if espn.count("summary", OLD["event_id"]) > before:
            fetched_at.append(hours)
    assert fetched_at[0] == 3  # saved by the first run after the whistle
    assert fetched_at[-1] == 13  # the last copy is taken after the window
    assert len(fetched_at) == 2, fetched_at


def test_the_second_fetch_waits_for_the_window_to_be_over(tmp_path):
    settle = timedelta(hours=ea.SETTLE_HOURS)
    draft = _summary_file(tmp_path, KICKOFF_OLD + timedelta(hours=3))
    assert ea._summary_needs_fetch(draft, KICKOFF_OLD, KICKOFF_OLD + timedelta(hours=5)) is False
    assert ea._summary_needs_fetch(draft, KICKOFF_OLD, KICKOFF_OLD + settle - timedelta(seconds=1)) is False
    assert ea._summary_needs_fetch(draft, KICKOFF_OLD, KICKOFF_OLD + settle) is True
    # a file that is not there, or cannot be read, is fetched whatever the hour
    missing = ea.summary_path(OLD["season"], "nope", tmp_path)
    assert ea._summary_needs_fetch(missing, KICKOFF_OLD, KICKOFF_OLD + timedelta(hours=1)) is True
    draft.write_bytes(b"not gzip at all")
    assert ea._summary_needs_fetch(draft, KICKOFF_OLD, KICKOFF_OLD + timedelta(hours=1)) is True


@pytest.mark.parametrize(("damage", "raised"), [("truncated", EOFError), ("corrupt", zlib.error)])
def test_a_damaged_gzip_is_fetched_again_like_any_other_unreadable_file(tmp_path, damage, raised):
    """Every caller of read_gz catches (OSError, ValueError). A gzip cut short raises EOFError and one with
    damaged bytes zlib.error, which are neither, so one such file stopped every later run with a traceback
    instead of being fetched again (the same handlers are in build_espn_record)."""
    whole = (FIXTURES / f"archive_summary_{OLD['season']}_{OLD['event_id']}.json.gz").read_bytes()
    broken = whole[: len(whole) // 2] if damage == "truncated" else whole[:200] + b"\x00" * 50 + whole[250:]
    summary = ea.summary_path(OLD["season"], OLD["event_id"], tmp_path)
    day = ea.scoreboard_path(OLD["season"], OLD["day"], tmp_path)
    for path in (summary, day):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(broken)
    assert ea._summary_needs_fetch(summary, KICKOFF_OLD) is True
    assert ea._day_needs_fetch(day, OLD["day"], NOW) is True
    # read_gz reports the damage as the OSError its callers handle, and keeps what gzip said
    with pytest.raises(OSError, match="damaged gzip") as caught:
        ea.read_gz(summary)
    assert isinstance(caught.value, ea.gzip.BadGzipFile) and isinstance(caught.value.__cause__, raised)


# ---------------------------------------------------------------------------
# player profiles and club calendars
# ---------------------------------------------------------------------------


class _Scripted:
    """Stands in for ``requests.Session`` on the two other endpoints: answers by the end of the URL."""

    def __init__(self, answers: dict[str, object]) -> None:
        self.answers = answers  # url ending -> payload, or a status code
        self.urls: list[tuple[str, dict]] = []

    def get(self, url: str, params: dict | None = None, timeout: float | None = None) -> _Response:
        assert timeout == ea.TIMEOUT_S
        self.urls.append((url, dict(params or {})))
        answer = self.answers.get(url.rsplit("/", 2)[-2] + "/" + url.rsplit("/", 1)[-1], 404)
        return _Response(answer) if isinstance(answer, int) else _Response(200, copy.deepcopy(answer))


SOMMER = {
    "id": "93197",
    "dateOfBirth": "1988-12-17T08:00Z",
    "height": 72.0,
    "weight": 174.0,
    "citizenship": "Switzerland",
}


def test_a_player_profile_is_fetched_once_and_a_player_espn_does_not_know_is_not_asked_for_again(tmp_path):
    session = _Scripted({"athletes/93197": SOMMER})
    client = ea.EspnClient(interval_s=0, session=session)  # type: ignore[arg-type]
    stats = ea.archive_athletes(client, [93197, 555], root=tmp_path)
    assert stats == {"players": 2, "fetched": 1, "missing": 1}
    # the profile lives on the core API, not on the site API the matches come from
    assert [url for url, _ in session.urls] == [
        f"{ea.CORE_URL}/ita.1/athletes/555",
        f"{ea.CORE_URL}/ita.1/athletes/93197",
    ]
    assert ea.CORE_URL != ea.BASE_URL

    saved = ea.read_gz(ea.athlete_path(93197, tmp_path))
    assert saved["dateOfBirth"] == SOMMER["dateOfBirth"] and saved["height"] == 72.0
    assert saved["_archive"]["player_id"] == 93197 and "missing" not in saved["_archive"]
    assert datetime.fromisoformat(saved["_archive"]["fetched_at"]).tzinfo is not None
    marker = ea.read_gz(ea.athlete_path(555, tmp_path))
    assert marker == {"_archive": {**marker["_archive"], "missing": True, "player_id": 555}}

    # a second run asks for neither: one is on disk, the other is known to be unknown
    again = ea.archive_athletes(client, [555, 93197, 93197], root=tmp_path)
    assert (again["fetched"], again["missing"]) == (0, 0) and len(session.urls) == 2
    assert client.requests_made == 2


@pytest.mark.parametrize(("status", "error"), [(403, ea.EspnRefused), (429, ea.EspnRefused), (503, ea.EspnUnavailable)])
def test_a_refused_profile_stops_the_run_and_leaves_no_file_for_that_player(tmp_path, status, error):
    session = _Scripted({"athletes/1": SOMMER, "athletes/2": status, "athletes/3": SOMMER})
    client = ea.EspnClient(interval_s=0, session=session)  # type: ignore[arg-type]
    with pytest.raises(error):
        ea.archive_athletes(client, [1, 2, 3], root=tmp_path)
    assert ea.athlete_path(1, tmp_path).exists()  # what was fetched before it is kept
    assert not ea.athlete_path(2, tmp_path).exists() and not ea.athlete_path(3, tmp_path).exists()
    assert not list(tmp_path.rglob("*.tmp"))
    # the player is asked for again next time: a refusal is not "ESPN has no such player"
    session.answers["athletes/2"] = SOMMER
    assert ea.archive_athletes(client, [1, 2, 3], root=tmp_path)["fetched"] == 2


def _archive_boards(root: Path) -> dict[str, list[str]]:
    ids: dict[str, list[str]] = {}
    for spec in (OLD, NEW):
        board = _fixture_board(spec)
        ea.write_gz(ea.scoreboard_path(spec["season"], spec["day"], root), board)
        sides = board["events"][0]["competitions"][0]["competitors"]
        ids[spec["season"]] = sorted(str(side["team"]["id"]) for side in sides)
    return ids


def test_the_clubs_of_a_season_are_read_from_its_archived_scoreboards(tmp_path):
    ids = _archive_boards(tmp_path)
    assert len(ids[OLD["season"]]) == 2 and set(ids[OLD["season"]]).isdisjoint(ids[NEW["season"]])
    assert ea.season_team_ids(OLD["season"], tmp_path) == ids[OLD["season"]]
    assert ea.season_team_ids(NEW["season"], tmp_path) == ids[NEW["season"]]
    assert ea.season_team_ids("2019-2020", tmp_path) == []
    # a day that cannot be read is skipped, the others still count
    broken = ea.scoreboard_path(OLD["season"], "20251110", tmp_path)
    broken.write_bytes(b"not gzip")
    assert ea.season_team_ids(OLD["season"], tmp_path) == ids[OLD["season"]]


class _Calendars(_Scripted):
    """A club's calendar is two listings at one URL: the matches played, and
    with ``fixture=true`` the ones still to play (answers keyed "<team>/fixtures")."""

    def get(self, url: str, params: dict | None = None, timeout: float | None = None) -> _Response:
        if (params or {}).get("fixture") != "true":
            return super().get(url, params, timeout)
        assert timeout == ea.TIMEOUT_S
        self.urls.append((url, dict(params or {})))
        answer = self.answers.get(url.rsplit("/", 2)[-2] + "/fixtures", 404)
        return _Response(answer) if isinstance(answer, int) else _Response(200, copy.deepcopy(answer))


def _asked(session: _Calendars) -> list[tuple[str, str, bool]]:
    return [(url.rsplit("/", 2)[-2], params["season"], params.get("fixture") == "true") for url, params in session.urls]


def test_a_finished_season_s_club_calendar_is_fetched_once_and_the_current_one_again_after_a_day(tmp_path, monkeypatch):
    monkeypatch.setattr(ea, "get_current_season", lambda: NEW["season"])
    ids = _archive_boards(tmp_path)
    calendars: dict = {f"{team}/schedule": {"events": [{"id": f"e{team}"}]} for teams in ids.values() for team in teams}
    calendars.update({f"{team}/fixtures": {"events": [{"id": f"f{team}"}]} for team in ids[NEW["season"]]})
    lost = ids[OLD["season"]][0]
    calendars[f"{lost}/schedule"] = 404  # ESPN has no calendar for this club
    session = _Calendars(calendars)
    client = ea.EspnClient(interval_s=0, session=session)  # type: ignore[arg-type]

    first = ea.archive_schedules(client, [OLD["season"], NEW["season"]], root=tmp_path, now=NOW)
    assert first == {"clubs": 4, "fetched": 3, "missing": 1}
    # the current season first, its played matches and then the ones to play;
    # a finished season has nothing to play and is asked once
    assert _asked(session) == [
        ask for t in ids[NEW["season"]] for ask in ((t, "2026", False), (t, "2026", True))
    ] + [(t, "2025", False) for t in ids[OLD["season"]]]
    assert all(url.startswith(f"{ea.BASE_URL}/all/teams/") for url, _ in session.urls)
    kept = ids[OLD["season"]][1]
    saved = ea.read_gz(ea.schedule_path(OLD["season"], kept, tmp_path))
    assert saved["events"] == [{"id": f"e{kept}"}]
    assert saved["_archive"] == {"fetched_at": NOW.isoformat(), "season": OLD["season"], "team_id": kept}
    assert not ea.schedule_path(OLD["season"], lost, tmp_path).exists()

    # the same day: only the club without a file is asked for again
    session.urls.clear()
    second = ea.archive_schedules(client, [OLD["season"], NEW["season"]], root=tmp_path, now=NOW + timedelta(hours=23))
    assert second == {"clubs": 4, "fetched": 0, "missing": 1}
    assert [url.rsplit("/", 2)[-2] for url, _ in session.urls] == [lost]

    # more than a day later: the season being played is listed again, the finished one is final
    session.urls.clear()
    third = ea.archive_schedules(client, [OLD["season"], NEW["season"]], root=tmp_path, now=NOW + timedelta(hours=25))
    assert third == {"clubs": 4, "fetched": 2, "missing": 1}
    assert [team for team, _, coming in _asked(session) if not coming] == [*ids[NEW["season"]], lost]
    stamp = ea.read_gz(ea.schedule_path(NEW["season"], ids[NEW["season"]][0], tmp_path))["_archive"]["fetched_at"]
    assert stamp == (NOW + timedelta(hours=25)).isoformat()


def test_the_current_calendar_holds_the_matches_played_and_the_ones_still_to_play(tmp_path, monkeypatch):
    """A fixture row is served days before the cup night that precedes it and
    trained after it. The listing of played matches alone said "no cup match
    this week" until the night itself."""
    monkeypatch.setattr(ea, "get_current_season", lambda: NEW["season"])
    ids = _archive_boards(tmp_path)
    one, two = ids[NEW["season"]]
    played = [{"id": "p1", "date": "2026-12-05T17:00Z"}, {"id": "p2", "date": "2026-11-29T14:00Z"}]
    coming = [{"id": "p1", "date": "2026-12-05T17:00Z"}, {"id": "c1", "date": "2026-12-09T20:00Z"}]  # p1 in both
    session = _Calendars({
        f"{one}/schedule": {"team": {"id": one}, "events": played},
        f"{one}/fixtures": {"events": coming},
        f"{two}/schedule": {"events": [{"id": "x1"}]},
        f"{two}/fixtures": 404,  # ESPN lists none for this club
    })
    client = ea.EspnClient(interval_s=0, session=session)  # type: ignore[arg-type]

    assert ea.archive_schedules(client, [NEW["season"]], root=tmp_path, now=NOW) == {"clubs": 2, "fetched": 1, "missing": 1}
    saved = ea.read_gz(ea.schedule_path(NEW["season"], one, tmp_path))
    assert [event["id"] for event in saved["events"]] == ["p1", "p2", "c1"]  # each match once
    assert saved["team"] == {"id": one}
    assert saved["_archive"] == {"fetched_at": NOW.isoformat(), "season": NEW["season"], "team_id": one, "fixtures": True}
    # half a calendar is not written: it would read as "nothing coming" for a day
    assert not ea.schedule_path(NEW["season"], two, tmp_path).exists()
    # ... and the club is asked again at the next run, the complete one is not
    session.urls.clear()
    session.answers[f"{two}/fixtures"] = {"events": []}
    assert ea.archive_schedules(client, [NEW["season"]], root=tmp_path, now=NOW + timedelta(hours=1))["fetched"] == 1
    assert {team for team, _, _ in _asked(session)} == {two}
    assert ea.read_gz(ea.schedule_path(NEW["season"], two, tmp_path))["events"] == [{"id": "x1"}]

    # a refusal on the second listing stops the fetch (like any refusal) and leaves the file as it was
    before = ea.read_gz(ea.schedule_path(NEW["season"], one, tmp_path))
    session.answers[f"{one}/fixtures"] = 503
    session.answers[f"{one}/schedule"] = {"events": [{"id": "p9"}]}
    with pytest.raises(ea.EspnUnavailable):
        ea.archive_schedules(client, [NEW["season"]], root=tmp_path, now=NOW + timedelta(hours=30))
    assert ea.read_gz(ea.schedule_path(NEW["season"], one, tmp_path)) == before


def test_a_calendar_file_without_a_readable_stamp_is_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setattr(ea, "get_current_season", lambda: NEW["season"])
    path = ea.schedule_path(NEW["season"], "110", tmp_path)
    assert ea._schedule_needs_fetch(path, NEW["season"], NOW) is True  # no file
    ea.write_gz(path, {"events": []})  # no stamp at all
    assert ea._schedule_needs_fetch(path, NEW["season"], NOW) is True
    # listed before the matches still to play were asked for: not a day's wait, now
    ea.write_gz(path, {"events": [], "_archive": {"fetched_at": NOW.isoformat()}})
    assert ea._schedule_needs_fetch(path, NEW["season"], NOW + timedelta(minutes=5)) is True
    ea.write_gz(path, {"events": [], "_archive": {"fetched_at": NOW.isoformat(), "fixtures": True}})
    assert ea._schedule_needs_fetch(path, NEW["season"], NOW + timedelta(hours=24)) is False  # exactly a day: not yet
    assert ea._schedule_needs_fetch(path, NEW["season"], NOW + timedelta(hours=24, seconds=1)) is True
    # the same file under a finished season is final whatever its age
    old = ea.schedule_path(OLD["season"], "110", tmp_path)
    ea.write_gz(old, {"events": []})
    assert ea._schedule_needs_fetch(old, OLD["season"], NOW + timedelta(days=400)) is False


def test_the_players_to_profile_are_the_ones_in_the_line_up_table(tmp_path):
    import pandas as pd

    assert ea._roster_player_ids(tmp_path) == []  # no table yet
    pd.DataFrame({"player_id": [300.0, 7.0, 300.0, None], "team": ["a", "b", "a", "c"]}).to_parquet(
        tmp_path / "lineups.parquet"
    )
    ids = ea._roster_player_ids(tmp_path)
    assert ids == [7, 300] and all(type(i) is int for i in ids)


def test_main_runs_the_profiles_or_the_calendars_when_asked_and_reports_how_it_went(tmp_path, monkeypatch):
    import pandas as pd

    called: list[tuple] = []
    monkeypatch.setattr(ea, "archive", lambda *a, **k: pytest.fail("the match archive ran"))
    monkeypatch.setattr(ea, "EspnClient", lambda interval_s: ("client", interval_s))
    monkeypatch.setattr(ea, "get_current_season", lambda: NEW["season"])

    # --athletes with no line-up table: nothing to ask for, and that is an error
    monkeypatch.setattr(ea, "ARCHIVE_DIR", tmp_path)
    monkeypatch.setattr("sys.argv", ["espn_archive", "--athletes", "--interval", "0"])
    monkeypatch.setattr(ea, "archive_athletes", lambda client, ids: called.append(("athletes", client, ids)) or {})
    assert ea.main() == 1 and called == []
    pd.DataFrame({"player_id": [7, 300]}).to_parquet(tmp_path / "lineups.parquet")
    assert ea.main() == 0 and called == [("athletes", ("client", 0.0), [7, 300])]

    def _refused(*args, **kwargs):
        raise ea.EspnRefused("HTTP 403")

    def _down(*args, **kwargs):
        raise ea.EspnUnavailable("HTTP 503")

    monkeypatch.setattr(ea, "archive_athletes", _refused)
    assert ea.main() == 2
    monkeypatch.setattr(ea, "archive_athletes", _down)
    assert ea.main() == 1

    # --schedules takes the same season arguments as the match archive
    monkeypatch.setattr("sys.argv", ["espn_archive", "--schedules", "--from", OLD["season"]])
    monkeypatch.setattr(ea, "archive_schedules", lambda client, seasons: called.append(("schedules", seasons)) or {})
    assert ea.main() == 0 and called[-1] == ("schedules", [OLD["season"], NEW["season"]])
    monkeypatch.setattr(ea, "archive_schedules", _refused)
    assert ea.main() == 2
    monkeypatch.setattr(ea, "archive_schedules", _down)
    assert ea.main() == 1


# ---------------------------------------------------------------------------
# the team sheets outside the league
# ---------------------------------------------------------------------------


def _calendar_event(event_id: str, slug: str, when: str, completed: bool = True) -> dict:
    return {
        "id": event_id,
        "date": when,
        "league": {"slug": slug},
        "competitions": [{"status": {"type": {"completed": completed}}}],
    }


class _Summaries(_Scripted):
    """``all/summary?event=`` answered per event id."""

    def get(self, url: str, params: dict | None = None, timeout: float | None = None) -> _Response:
        assert url == f"{ea.BASE_URL}/all/summary" and timeout == ea.TIMEOUT_S
        event = (params or {})["event"]
        self.urls.append((url, dict(params or {})))
        answer = self.answers.get(event, 404)
        return _Response(answer) if isinstance(answer, int) else _Response(200, copy.deepcopy(answer))


def _two_calendars(root: Path) -> None:
    """Two clubs' calendars of one season: a league match each, the cup tie they
    played against each other, one European night and a friendly still to play."""
    season = NEW["season"]
    tie = _calendar_event("9001", "ita.coppa_italia", "2026-12-01T20:00Z")
    ea.write_gz(
        ea.schedule_path(season, "110", root),
        {
            "events": [
                _calendar_event("1", "ita.1", "2026-11-28T14:00Z"),
                tie,
                _calendar_event("9002", "uefa.champions", "2026-11-25T20:00Z"),
            ]
        },
    )
    ea.write_gz(
        ea.schedule_path(season, "111", root),
        {"events": [tie, _calendar_event("9003", "club.friendly", "2026-12-20T15:00Z", completed=False)]},
    )


def test_a_match_outside_the_league_is_listed_once_whoever_s_calendar_names_it(tmp_path):
    _two_calendars(tmp_path)
    events = ea.cup_events([NEW["season"]], tmp_path)
    assert set(events) == {"9001", "9002", "9003"}  # the league match is the season archive's
    assert events["9001"] == {
        "season": NEW["season"],
        "slug": "ita.coppa_italia",
        "kickoff": datetime(2026, 12, 1, 20, 0, tzinfo=UTC),
        "completed": True,
    }
    assert events["9003"]["completed"] is False
    assert ea.cup_events(["2019-2020"], tmp_path) == {}
    # a calendar that cannot be read is skipped, the other still counts
    ea.schedule_path(NEW["season"], "110", tmp_path).write_bytes(b"not gzip")
    assert set(ea.cup_events([NEW["season"]], tmp_path)) == {"9001", "9003"}


def test_a_finished_cup_tie_s_summary_is_fetched_once_and_one_taken_inside_the_window_once_more(tmp_path):
    _two_calendars(tmp_path)
    summary = _fixture_summary(NEW) | {"news": {"articles": ["x"]}, "videos": [{"id": 1}]}
    session = _Summaries({"9001": summary})  # ESPN has no summary for the European night
    client = ea.EspnClient(interval_s=0, session=session)  # type: ignore[arg-type]
    soon_after = datetime(2026, 12, 1, 23, 0, tzinfo=UTC)  # three hours after the tie: inside the settle window

    first = ea.archive_cup_summaries(client, [NEW["season"]], root=tmp_path, now=soon_after)
    assert first == {"listed": 3, "finished": 2, "fetched": 1, "missing": 1}
    saved = ea.read_gz(ea.cup_summary_path(NEW["season"], "9001", tmp_path))
    assert saved["_archive"]["slug"] == "ita.coppa_italia" and saved["_archive"]["event_id"] == "9001"
    assert saved["_archive"]["season"] == NEW["season"] and "news" not in saved and "videos" not in saved
    assert saved["rosters"] == summary["rosters"]
    assert not ea.cup_summary_path(NEW["season"], "9003", tmp_path).exists()  # not played: not asked for
    assert [params["event"] for _url, params in session.urls] == ["9002", "9001"]
    # the match ESPN has no summary of leaves an empty one, dated: it is not asked for at every run for good
    nothing = ea.read_gz(ea.cup_summary_path(NEW["season"], "9002", tmp_path))
    assert nothing["_archive"]["missing"] is True and set(nothing) == {"_archive"}

    # the copy on disk says when it was taken: stamp it inside the window, as a run that night would have
    saved["_archive"]["fetched_at"] = soon_after.isoformat()
    ea.write_gz(ea.cup_summary_path(NEW["season"], "9001", tmp_path), saved)
    session.urls.clear()
    same_night = ea.archive_cup_summaries(client, [NEW["season"]], root=tmp_path, now=soon_after + timedelta(hours=2))
    assert same_night["fetched"] == 0 and same_night["missing"] == 0 and session.urls == []

    # the window over: fetched once more (the feed corrects a sheet after the match), and then left alone
    next_day = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
    again = ea.archive_cup_summaries(client, [NEW["season"]], root=tmp_path, now=next_day)
    assert again["fetched"] == 1 and again["missing"] == 0 and [p["event"] for _u, p in session.urls] == ["9001"]
    session.urls.clear()
    later = ea.archive_cup_summaries(client, [NEW["season"]], root=tmp_path, now=next_day + timedelta(days=3))
    assert later["fetched"] == 0 and later["missing"] == 0 and session.urls == []

    # the empty one keeps to the same rule: one taken the night of its match is asked for once more, and that is all
    nothing["_archive"]["fetched_at"] = "2026-11-25T23:00:00+00:00"
    ea.write_gz(ea.cup_summary_path(NEW["season"], "9002", tmp_path), nothing)
    once = ea.archive_cup_summaries(client, [NEW["season"]], root=tmp_path, now=next_day + timedelta(days=4))
    assert once["missing"] == 1 and once["fetched"] == 0 and [p["event"] for _u, p in session.urls] == ["9002"]
    session.urls.clear()
    after = ea.archive_cup_summaries(client, [NEW["season"]], root=tmp_path, now=next_day + timedelta(days=5))
    assert after["missing"] == 0 and session.urls == []


def test_the_command_line_fetches_the_cup_summaries_and_says_when_espn_refuses(monkeypatch):
    called: list = []
    monkeypatch.setattr("sys.argv", ["espn_archive", "--cups", "--from", NEW["season"]])
    monkeypatch.setattr(ea, "archive_cup_summaries", lambda client, seasons: called.append(seasons) or {})
    assert ea.main() == 0 and called == [[NEW["season"]]]

    def _refused(client, seasons):
        raise ea.EspnRefused("403")

    monkeypatch.setattr(ea, "archive_cup_summaries", _refused)
    assert ea.main() == 2
