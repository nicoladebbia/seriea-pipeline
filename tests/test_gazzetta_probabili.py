"""The press's probable line-ups: the page as dated captures and as rows.

What these hold, each found while it was built (2026-12-07):

- both layouts the page has had parse into the same thing: two elevens with
  shirt numbers, the bench, who is out and why, who is banned, and the open
  choices with each man's share (the specimens are two matches cut from real
  captures of 2024 and 2026);
- a match whose two elevens are not both there is not a row, and a name the
  page joins with the hyphen a surname can hold is cut where the page's own
  names say;
- the table parses a capture once; the live page is asked at most once in the
  gap, kept only when it says something new, and a refusal is on file;
- the archive is asked slowly and left alone after a refusal for as long as it
  asks; the captures that say most are asked for first.

No test opens the network: every fetch is a stand-in.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from scraper import gazzetta_probabili as gz

SPECIMENS = Path(__file__).parent / "fixtures" / "gazzetta"
NEW = (SPECIMENS / "prob_form_2026_layout.html").read_text()
OLD = (SPECIMENS / "prob_form_2024_layout.html").read_text()


# --- the page -----------------------------------------------------------------


def test_the_2026_layout_is_two_elevens_a_bench_and_the_lists():
    first, second = gz.parse(NEW)
    assert (first["home"], first["away"]) == ("Bologna", "Roma")
    assert first["updated"].startswith("Ultimo aggiornamento: 2 dicembre 2026")
    assert "20:45" in first["when"]
    for match in (first, second):
        for side in ("home", "away"):
            block = match["sides"][side]
            assert len(block["starters"]) == 11
            assert all(isinstance(man["number"], int) and man["name"] for man in block["starters"])
            assert block["formation"] and block["coach"]
    como = second["sides"]["away"]
    assert (second["home"], second["away"]) == ("Monza", "Como")
    assert como["formation"] == "4-2-3-1" and como["coach"] == "Fabregas"
    assert como["starters"][0] == {"name": "Butez", "number": 1}
    assert {"name": "Vigorito", "number": 22} in como["bench"] and len(como["bench"]) == 13
    assert {"name": "Rodríguez", "note": "Rientro alla 17"} in como["out"]
    assert {"name": "Kean", "note": "Da valutare"} in como["out"]


def test_the_2024_layout_is_the_same_thing_with_the_choices_and_the_bans():
    first, second = gz.parse(OLD)
    assert (first["home"], first["away"]) == ("Bologna", "Lecce")
    assert first["sides"]["away"]["banned"] == [{"name": "Gendrey", "note": "1"}]
    assert (second["home"], second["away"]) == ("Cagliari", "Lazio")
    cagliari, lazio = second["sides"]["home"], second["sides"]["away"]
    assert cagliari["formation"] == "4-3-1-2" and cagliari["coach"] == "Ranieri"
    assert cagliari["starters"][0] == {"name": "SCUFFET", "number": 22} and len(cagliari["starters"]) == 11
    assert cagliari["ballots"] == [
        {"names": ["Azzi", "Obert"], "pcts": [60, 40]},
        {"names": ["Viola", "Gaetano"], "pcts": [80, 20]},
    ]
    assert {"name": "Oristanio", "note": "20 giorni"} in cagliari["out"]
    assert lazio["banned"] == [{"name": "Rovella", "note": "1"}]
    assert {"names": ["Vecino", "Luis Alberto"], "pcts": [60, 40]} in lazio["ballots"]
    # each match carries its own "last updated" line in this layout
    assert first["updated"] != second["updated"]


def test_a_match_with_an_eleven_missing_a_man_is_not_a_row():
    short = NEW.replace('<li class="lineup-team__player">', "<li>", 1)  # the first starter is no longer one
    assert [m["home"] for m in gz.parse(short)] == ["Monza"]
    assert gz.parse("<html><body>consent wall</body></html>") == []


def test_a_choice_between_two_men_is_cut_where_the_pages_own_names_say():
    known = {"loftus-cheek", "fofana", "castro", "malen"}
    assert gz._ballots("Loftus-Cheek-Fofana 60-40%, Malen-Castro 55-45%", known) == [
        {"names": ["Loftus-Cheek", "Fofana"], "pcts": [60, 40]},
        {"names": ["Malen", "Castro"], "pcts": [55, 45]},
    ]
    assert gz._ballots("Gallo - Dorgu 60% - 40%", set()) == [{"names": ["Gallo", "Dorgu"], "pcts": [60, 40]}]
    assert gz._ballots("Nessuno", known) == [] and gz._ballots("Malen-Castro", known) == []
    # shares that are not shares of one place are not read as a choice
    assert gz._ballots("Malen-Castro 60-80%", known) == []


def test_a_capture_is_a_row_per_man_named_with_his_role_and_his_share():
    taken = datetime(2024, 2, 9, 19, 13, tzinfo=UTC)
    rows = pd.DataFrame(gz.capture_rows(OLD, taken))
    assert set(rows["role"]) >= {"starter", "bench", "out", "banned"}
    cagliari = rows[(rows["team"] == "Cagliari")]
    assert (cagliari["home"] == "Cagliari").all() and (cagliari["away"] == "Lazio").all() and cagliari["is_home"].all()
    assert (cagliari["role"] == "starter").sum() == 11 and (cagliari["captured_at"] == taken).all()
    # the two men of an open choice carry their share and each other's name, whatever the case the page writes them in
    azzi = cagliari[cagliari["name"].str.lower() == "azzi"].iloc[0]
    obert = cagliari[cagliari["name"].str.lower() == "obert"].iloc[0]
    assert {azzi["ballot_pct"], obert["ballot_pct"]} == {60, 40}
    assert azzi["ballot_with"].lower() == "obert" and obert["ballot_with"].lower() == "azzi"
    assert cagliari.loc[cagliari["role"] == "out", "note"].notna().all()
    assert cagliari["warned"].sum() >= 1 and rows["team"].nunique() == 4


# --- the table ----------------------------------------------------------------


def test_the_table_parses_a_capture_once(tmp_path):
    root, table = tmp_path / "snapshots", tmp_path / "probabili.parquet"
    gz.write_snapshot(gz.snapshot_path("20240209191300", root), OLD.encode())
    first = gz.build_table(root, table)
    assert first["captures"] == 1 and first["parsed_now"] == 1 and first["empty"] == 0
    rows = pd.read_parquet(table)
    assert list(rows.columns) == list(gz.TABLE_COLUMNS) and len(rows) == first["rows"]
    assert rows["captured_at"].dt.tz is not None

    again = gz.build_table(root, table)
    assert again["parsed_now"] == 0 and again["rows"] == first["rows"]

    gz.write_snapshot(gz.snapshot_path("20261203004425", root), NEW.encode())
    gz.write_snapshot(gz.snapshot_path("20261204000000", root), b"<html>no line-ups here</html>")
    third = gz.build_table(root, table)
    assert third["captures"] == 3 and third["parsed_now"] == 2 and third["empty"] == 1
    assert pd.read_parquet(table)["captured_at"].nunique() == 2


# --- the live page ------------------------------------------------------------


class Answer:
    def __init__(self, status: int, text: str = "", headers: dict | None = None) -> None:
        self.status_code, self.text, self.content = status, text, text.encode()
        self.headers = headers or {}


class Site:
    """Stands in for the network: hands back the answers it was given, in order."""

    def __init__(self, *answers: Answer) -> None:
        self.answers, self.asked = list(answers), []

    def get(self, url, **kw):
        self.asked.append(url)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def test_the_live_page_is_kept_when_it_says_something_new_and_asked_once_in_the_gap(tmp_path):
    root = tmp_path / "snapshots"
    now = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)
    site = Site(Answer(200, NEW))
    written = gz.fetch_live(root, now=now, session=site)
    assert written is not None and written.name == "20261203090000.html.gz"
    assert gz.live_state(root)["outcome"] == "new"

    # inside the gap the page is not asked at all
    assert gz.fetch_live(root, now=now + timedelta(minutes=30), session=site) is None and len(site.asked) == 1

    # after it, the same content is asked for, answered, and not kept twice
    later = now + timedelta(hours=3)
    assert gz.fetch_live(root, now=later, session=site) is None and len(site.asked) == 2
    state = gz.live_state(root)
    assert state["outcome"] == "unchanged" and state["answered_at"] == later.isoformat()
    assert len(gz.snapshots(root)) == 1


def test_an_unchanged_page_is_kept_again_once_its_capture_is_too_old_to_stand_for_the_reading(tmp_path):
    """A capture's distance from the kickoff is when the page was read. A page
    that says on Saturday what it said on Thursday is a Saturday reading: with
    no capture of it the fixture was served, and later trained, at Thursday's
    distance."""
    root = tmp_path / "snapshots"
    thursday = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)
    site = Site(Answer(200, NEW))
    gz.fetch_live(root, now=thursday, session=site)
    # the same page five hours later: asked, answered, and the capture on disk still stands for it
    assert gz.fetch_live(root, now=thursday + timedelta(hours=5), session=site) is None
    # seven hours later it does not: kept again under the time it was read, and the page still "unchanged"
    kept = gz.fetch_live(root, now=thursday + timedelta(hours=7), session=site)
    assert kept is not None and kept.name == "20261203160000.html.gz"
    assert gz.live_state(root)["outcome"] == "unchanged" and len(gz.snapshots(root)) == 2
    # ... and the clock runs from that capture, not from the first
    assert gz.fetch_live(root, now=thursday + timedelta(hours=10), session=site) is None

    # on a kickoff's eve the caller asks hourly and keeps every reading
    eve = {"min_gap_h": gz.LIVE_EVE_GAP_H, "keep_unchanged_h": gz.LIVE_EVE_GAP_H}
    asked = len(site.asked)
    assert gz.fetch_live(root, now=thursday + timedelta(hours=10, minutes=30), session=site, **eve) is None
    assert len(site.asked) == asked  # inside the hour the page is not asked at all
    hourly = gz.fetch_live(root, now=thursday + timedelta(hours=11), session=site, **eve)
    assert hourly is not None and len(gz.snapshots(root)) == 3
    # the kept readings are the same page: the table holds a row set per reading, each under its own time
    table = tmp_path / "probabili.parquet"
    gz.build_table(root, table)
    import pandas as pd

    assert pd.read_parquet(table)["captured_at"].nunique() == 3


def test_a_refused_live_page_is_said_and_keeps_when_it_last_answered(tmp_path):
    root = tmp_path / "snapshots"
    now = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)
    gz.fetch_live(root, now=now, session=Site(Answer(200, NEW)))
    later = now + timedelta(hours=5)
    with pytest.raises(gz.GazzettaRefused):
        gz.fetch_live(root, now=later, session=Site(Answer(403)))
    state = gz.live_state(root)
    assert state["outcome"] == "refused" and state["asked_at"] == later.isoformat()
    assert state["answered_at"] == now.isoformat()  # the page's age is when it last ANSWERED

    wall = Site(Answer(200, "<html>accept our cookies</html>"))
    assert gz.fetch_live(root, now=later + timedelta(hours=5), session=wall) is None
    assert gz.live_state(root)["outcome"] == "no_lineups" and len(gz.snapshots(root)) == 1


def test_a_page_up_with_no_line_ups_between_two_rounds_is_not_a_warning_and_has_not_answered(tmp_path, caplog):
    """From a round's last kickoff until the next round's elevens are written
    the page is up and empty (seen 2026-12-07, 21:48 UTC, during the round's
    last match). The page is read from the match clock: a WARNING for it was
    one every two hours of every gap between rounds. It has still not
    ANSWERED: a page that stays empty is named by the age of its last answer."""
    import logging

    root = tmp_path / "snapshots"
    now = datetime(2026, 12, 7, 18, 47, tzinfo=UTC)
    gz.fetch_live(root, now=now, session=Site(Answer(200, NEW)))
    later = now + timedelta(hours=3)
    with caplog.at_level(logging.INFO, logger=gz.log.name):
        assert gz.fetch_live(root, now=later, session=Site(Answer(200, "<html><h1>14° Giornata</h1></html>"))) is None
    said = [r for r in caplog.records if "no line-ups" in r.getMessage()]
    assert [r.levelno for r in said] == [logging.INFO]
    state = gz.live_state(root)
    assert state["outcome"] == "no_lineups" and state["answered_at"] == now.isoformat()
    assert len(gz.snapshots(root)) == 1  # an empty page is not a capture

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=gz.log.name):  # a page that is not served at all is a warning still
        assert gz.fetch_live(root, now=later + timedelta(hours=3), session=Site(Answer(503, "down"))) is None
    assert [r.levelno for r in caplog.records if "no line-ups" in r.getMessage()] == [logging.WARNING]


def test_a_page_the_parser_cannot_read_has_not_answered_and_one_specimen_of_it_is_kept(tmp_path):
    """The layout changes: the page still carries the class names it is known
    by and parses into no match. Kept as "new" every two hours it left no row,
    no eleven for any later fixture, and a health report that said the page
    had been read an hour ago."""
    root = tmp_path / "snapshots"
    now = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)
    gz.fetch_live(root, now=now, session=Site(Answer(200, NEW)))
    moved = '<html><div class="lineup-team__name">Inter</div> a layout the parser has never seen</html>'
    assert gz._is_the_page(moved) and gz.parse(moved) == []

    later = now + timedelta(hours=3)
    assert gz.fetch_live(root, now=later, session=Site(Answer(200, moved))) is None
    state = gz.live_state(root)
    assert state["outcome"] == "unparsed" and state["asked_at"] == later.isoformat()
    assert state["answered_at"] == now.isoformat()  # it has not ANSWERED since the last page that parsed
    assert len(gz.snapshots(root)) == 2  # the specimen, for whoever mends the parser

    # the next look finds the same thing: nothing more is kept (the advert in the markup changed, not the layout)
    again = later + timedelta(hours=3)
    assert gz.fetch_live(root, now=again, session=Site(Answer(200, moved + "<!-- advert 2 -->"))) is None
    assert gz.live_state(root)["outcome"] == "unparsed" and len(gz.snapshots(root)) == 2
    assert gz.live_state(root)["answered_at"] == now.isoformat()
    # ... and the page that parses again is a capture like any other
    back = again + timedelta(hours=3)
    assert gz.fetch_live(root, now=back, session=Site(Answer(200, NEW))) is not None
    assert gz.live_state(root)["outcome"] == "new" and gz.live_state(root)["answered_at"] == back.isoformat()


# --- the archive --------------------------------------------------------------


def _entry(stamp: str) -> dict[str, str]:
    return {"timestamp": stamp, "original": gz.URL, "digest": stamp}


def test_one_capture_before_each_round_comes_first():
    saturday = datetime(2026, 11, 28, 14, 0, tzinfo=UTC)
    kickoffs = [saturday, saturday + timedelta(hours=27), saturday + timedelta(days=7)]
    assert gz.round_openers(kickoffs) == [saturday, saturday + timedelta(days=7)]
    index = [
        _entry("20261125080000"),  # three days before the round
        _entry("20261127180000"),  # the eve: the last one before the round's first kickoff
        _entry("20261128200000"),  # between the round's two matches
        _entry("20261204200000"),  # the eve of the next round
    ]
    order = [e["timestamp"] for e in gz.capture_order(index, kickoffs)]
    assert set(order[:2]) == {"20261127180000", "20261204200000"}  # one per round, twenty elevens each
    assert order[2] == "20261128200000"  # then the last one before each later kickoff
    assert order[3] == "20261125080000"


def test_a_newer_seasons_eve_comes_before_an_older_seasons_round():
    """The archive answers a few captures an hour. A season further back is one
    step less urgent for each year, a later mark before the kickoff two: this
    season's rounds, last season's rounds, this season's eves beside the rounds
    of two seasons ago, and so on; what nobody asked for comes last."""

    def weekend(year: int, month: int, day: int) -> list[datetime]:
        saturday = datetime(year, month, day, 14, 0, tzinfo=UTC)
        return [saturday, saturday + timedelta(hours=27)]

    kickoffs = weekend(2024, 11, 30) + weekend(2025, 11, 29) + weekend(2026, 11, 28)
    index = [
        _entry("20241129180000"),  # two seasons ago: the round's capture
        _entry("20241201120000"),  # two seasons ago: the eve of the round's second match
        _entry("20251128180000"),  # last season: the round's capture
        _entry("20251130120000"),  # last season: the second match's eve
        _entry("20261120080000"),  # this season, a week before the round: nobody's mark
        _entry("20261127180000"),  # this season: the round's capture
        _entry("20261129120000"),  # this season: the second match's eve
    ]
    order = [e["timestamp"] for e in gz.capture_order(index, kickoffs)]
    assert order == [
        "20261127180000",  # step 0: this season's round
        "20251128180000",  # step 1: last season's round
        "20261129120000",  # step 2: this season's eve, newest first ...
        "20241129180000",  # ... beside the round of two seasons ago
        "20251130120000",  # step 3: last season's eve
        "20241201120000",  # step 4: the eve of two seasons ago
        "20261120080000",  # the rest
    ]
    # a capture wanted for two marks is fetched at the earlier of its two steps
    both = [_entry("20261127180000")]
    assert [e["timestamp"] for e in gz.capture_order(both + [_entry("20261120080000")], weekend(2026, 11, 28))][0] == (
        "20261127180000"
    )
    assert gz.capture_order(index, []) == sorted(index, key=lambda e: -int(e["timestamp"]))  # no kickoffs: newest first


def test_the_archive_is_left_alone_after_a_refusal_for_as_long_as_it_asks(monkeypatch):
    assert gz._wait_after_refusal(Answer(429, headers={"Retry-After": "900"})) == 900.0
    assert gz._wait_after_refusal(Answer(429, headers={"Retry-After": "5"})) == gz.REFUSED_PAUSE_S  # never less
    assert gz._wait_after_refusal(Answer(429)) == gz.REFUSED_PAUSE_S
    # the header's other form, a time to come back at: waited until then, and never less than the floor
    at = datetime(2026, 12, 7, 14, 0, tzinfo=UTC)
    in_an_hour = {"Retry-After": "Mon, 07 Dec 2026 15:00:00 GMT"}
    assert gz._wait_after_refusal(Answer(429, headers=in_an_hour), at) == 3600.0
    assert gz._wait_after_refusal(Answer(429, headers=in_an_hour), at + timedelta(minutes=59)) == gz.REFUSED_PAUSE_S
    assert gz._wait_after_refusal(Answer(429, headers={"Retry-After": "soon"}), at) == gz.REFUSED_PAUSE_S

    slept: list[float] = []
    monkeypatch.setattr(gz.time, "sleep", slept.append)
    pace = gz._Pace(30.0)
    site = Site(Answer(429, headers={"Retry-After": "600"}), Answer(200, NEW))
    assert gz._wayback_get(site, _entry("20261127180000"), pace) == NEW.encode()
    assert 600.0 in slept and pace.interval_s > 30.0  # waited as asked, and slower afterwards
    assert len(site.asked) == 2


def test_a_backfill_keeps_what_it_gets_and_stops_when_the_archive_keeps_refusing(tmp_path, monkeypatch):
    root = tmp_path / "gazzetta" / "snapshots"
    monkeypatch.setattr(gz.time, "sleep", lambda s: None)
    index = [_entry(f"202611{day:02d}120000") for day in range(1, 11)]
    monkeypatch.setattr(gz, "wayback_index", lambda **kw: index)

    stats = gz.backfill(root, session=Site(Answer(200, NEW)), kickoffs=[])
    assert stats["fetched"] == 10 and stats["failed"] == 0 and len(gz.snapshots(root)) == 10
    # resumable: nothing on disk is asked for again
    again = Site(Answer(200, NEW))
    assert gz.backfill(root, session=again, kickoffs=[])["fetched"] == 0 and again.asked == []

    for path in gz.snapshots(root):
        path.unlink()
    refusing = Site(Answer(429))
    stats = gz.backfill(root, session=refusing, kickoffs=[])
    assert stats["fetched"] == 0 and stats["failed"] == gz.MAX_FAILURES_IN_A_ROW
    assert len(refusing.asked) == 2 * gz.MAX_FAILURES_IN_A_ROW  # each capture asked twice, then the run stops

    # a 403 is not a pace to keep to: one request, and the run is over
    forbidden = Site(Answer(403))
    stats = gz.backfill(root, session=forbidden, kickoffs=[])
    assert stats["refused"] == 1 and stats["fetched"] == 0 and len(forbidden.asked) == 1
    assert gz.snapshots(root) == []


def test_a_capture_the_archive_does_not_hold_or_that_is_another_page_is_not_asked_for_twice(tmp_path, monkeypatch):
    root = tmp_path / "gazzetta" / "snapshots"
    monkeypatch.setattr(gz.time, "sleep", lambda s: None)
    monkeypatch.setattr(gz, "wayback_index", lambda **kw: [_entry("20261101120000"), _entry("20261102120000")])
    site = Site(Answer(404), Answer(200, "<html>the paper's front page</html>"))
    stats = gz.backfill(root, session=site, kickoffs=[])
    assert stats["not_the_page"] == 2 and len(list(root.glob("*.html.gz"))) == 2
    assert gz.backfill(root, session=Site(Answer(200, NEW)), kickoffs=[])["fetched"] == 0
    assert gz.build_table(root, tmp_path / "t.parquet")["empty"] == 2
