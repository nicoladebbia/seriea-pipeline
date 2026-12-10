"""What the press said, joined to the match record: which match, which man.

What these hold, each found while it was built (2026-12-07):

- a capture is about the fixture between the two clubs that kicks off AFTER
  it was taken, within eight days: a page still showing a match already
  played names no fixture, and last season's meeting of the same two clubs is
  not this one's;
- a capture less than ninety minutes before the kickoff is not used: by then
  the page is the official sheet;
- a man is found by his shirt number and his name; a name two men of the
  squad share is nobody's unless the number says which; a wrong man is worse
  than none;
- the scheduled step builds from the captures on disk when the page refuses.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from scraper import gazzetta_probabili as gz
from scripts.data import press_lineups as pl

SPECIMENS = Path(__file__).parent / "fixtures" / "gazzetta"
OLD = (SPECIMENS / "prob_form_2024_layout.html").read_text()


def _fixtures(*rows: tuple[int, str, str, str, str]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=["match_id", "season", "kickoff_utc", "home_team", "away_team"])
    out["kickoff_utc"] = pd.to_datetime(out["kickoff_utc"], utc=True)
    return out


def _capture(taken: str, home: str = "Inter", away: str = "Milan", names=("Sommer",)) -> pd.DataFrame:
    rows = [
        {
            "captured_at": pd.Timestamp(taken, tz="UTC"),
            "home": home,
            "away": away,
            "team": home,
            "is_home": True,
            "formation": "3-5-2",
            "coach": "Chivu",
            "name": name,
            "number": 1 + i,
            "role": "starter",
            "note": None,
            "warned": False,
            "ballot_pct": None,
            "ballot_with": None,
            "when": None,
            "updated": None,
        }
        for i, name in enumerate(names)
    ]
    return pd.DataFrame(rows)


# --- which match --------------------------------------------------------------


def test_a_capture_is_about_the_fixture_that_kicks_off_after_it():
    fixtures = _fixtures(
        (1, "2025-2026", "2025-12-06T19:45:00Z", "Inter", "Milan"),  # last season's meeting
        (2, "2026-2027", "2026-12-05T19:45:00Z", "Inter", "Milan"),
        (3, "2026-2027", "2026-12-05T14:00:00Z", "Milan", "Inter"),  # the same two clubs the other way round
    )
    eve = pl.attach_fixtures(_capture("2026-12-04T18:00:00Z"), fixtures)
    assert list(eve["match_id"]) == [2] and eve["season"].iat[0] == "2026-2027"
    assert eve["lead_h"].iat[0] == pytest.approx(25.75)

    # the page still shows the match the evening after it was played: no fixture, no row
    assert pl.attach_fixtures(_capture("2026-12-06T09:00:00Z"), fixtures).empty
    # nine days out is beyond the page's horizon (it would be read as this match by mistake)
    assert pl.attach_fixtures(_capture("2026-11-26T12:00:00Z"), fixtures).empty
    # a week out is inside it
    assert list(pl.attach_fixtures(_capture("2026-11-28T20:00:00Z"), fixtures)["match_id"]) == [2]


def test_a_capture_taken_when_the_official_sheets_are_out_is_not_used():
    fixtures = _fixtures((2, "2026-2027", "2026-12-05T19:45:00Z", "Inter", "Milan"))
    assert pl.attach_fixtures(_capture("2026-12-05T18:30:00Z"), fixtures).empty  # 75 minutes before
    assert len(pl.attach_fixtures(_capture("2026-12-05T18:10:00Z"), fixtures)) == 1  # 95 minutes before
    assert pl.attach_fixtures(_capture("2026-12-04T18:00:00Z"), fixtures.iloc[0:0]).empty


# --- which man ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("page", "record", "same"),
    [
        ("Martinez L.", "Lautaro Martínez", True),
        ("MARTINEZ J.", "Lautaro Martínez", False),
        ("De Vrij", "Stefan de Vrij", True),
        ("Calhanoglu", "Hakan Çalhanoglu", True),
        ("Loftus-Cheek", "Ruben Loftus-Cheek", True),
        ("Yildiz", "Kenan Yıldız", True),
        ("Thuram", "Marcus Thuram", True),
        ("Thuram", "Khéphren Thuram", True),  # the surname alone fits both brothers: the number must say
        ("Kean", "Moise Kean", True),
        ("Kea", "Moise Kean", False),  # a piece of a name is not the name
        ("", "Moise Kean", False),
    ],
)
def test_a_name_on_the_page_is_a_way_of_writing_the_records_name_or_it_is_not(page, record, same):
    assert pl.fits(page, record) is same


def _squads() -> dict[tuple[str, str], pd.DataFrame]:
    lineups = pd.DataFrame(
        [
            ("Inter", "2026-2027", 10, "Lautaro Martínez", 10),
            ("Inter", "2026-2027", 13, "Josep Martínez", 13),
            ("Inter", "2026-2027", 9, "Marcus Thuram", 9),
            ("Inter", "2026-2027", 20, "Hakan Çalhanoglu", 20),
            ("Inter", "2026-2027", 20, "Hakan Çalhanoglu", 20),
            ("Inter", "2025-2026", 99, "Mehdi Taremi", 99),  # left in the summer
            ("Juventus", "2026-2027", 19, "Khéphren Thuram", 19),
        ],
        columns=["team", "season", "player_id", "player_name", "shirt_number"],
    )
    cups = pd.DataFrame(
        [("Inter", "2026-2027", 77, "Luka Topalovic", 77), ("Inter", "2026-2027", None, None, None)],
        columns=["team", "season", "player_id", "player_name", "shirt_number"],
    )
    return pl.squad_lists(lineups, cups)


def test_a_man_is_found_by_his_number_and_his_name_and_two_who_fit_are_nobody():
    squads = _squads()
    inter = ("Inter", "2026-2027")
    assert pl.identify("Martinez L.", 10, *inter, squads) == 10
    assert pl.identify("Martinez J.", 13, *inter, squads) == 13
    # the surname alone: the shirt says which of the two
    assert pl.identify("Martinez", 13, *inter, squads) == 13
    assert pl.identify("Martinez", None, *inter, squads) is None
    assert pl.identify("Martinez", 44, *inter, squads) is None
    # one man fits: the number the page prints may be an old one
    assert pl.identify("Thuram", 99, *inter, squads) == 9
    assert pl.identify("Thuram", None, "Juventus", "2026-2027", squads) == 19
    # a misspelling beside the right shirt, and a near-exact one without it
    assert pl.identify("Kalanoglu", 20, *inter, squads) == 20
    assert pl.identify("Calhanoglou", None, *inter, squads) == 20
    assert pl.identify("Kalanoglu", None, *inter, squads) is None
    assert pl.identify("Kalanoglu", 9, *inter, squads) is None  # another man's shirt does not make it him
    # a man the club named only outside the league is in the squad too
    assert pl.identify("Topalovic", 77, *inter, squads) == 77
    # nobody of that name at the club; a club with no squad on file
    assert pl.identify("Vlahovic", 9, *inter, squads) is None
    assert pl.identify("Thuram", 9, "Como", "2026-2027", squads) is None


def test_a_short_word_with_a_full_stop_is_the_start_of_a_first_name():
    """The fantacalcio desks tell two men of one surname apart by the first
    letters of the first name ("Martinez Jo.", "Esposito Se."). Read as a word,
    "jo" was a word of nobody's name and the man was nobody."""
    squads = _squads()
    inter = ("Inter", "2026-2027")
    assert pl.identify("Martinez Jo.", None, *inter, squads) == 13
    assert pl.identify("Martinez La.", None, *inter, squads) == 10
    assert pl.identify("Martinez L.", None, *inter, squads) == 10
    assert pl.identify("Martinez Lu.", None, *inter, squads) is None  # the start of neither man's name
    assert pl.fits("Thuram Ma.", "Marcus Thuram") and not pl.fits("Thuram Kh.", "Marcus Thuram")
    assert pl._words("De Vrij") == (["de", "vrij"], [])  # a short word with no full stop is a word


def test_of_two_men_who_fit_the_one_whose_name_holds_the_word_whole_is_the_man():
    """ "Obert" is Adam Obert's name and five letters inside Roberto
    Gagliardini's (seen 2026-12-07, Cagliari): with no shirt number to say
    which, the page's word was two men's and so nobody's."""
    lineups = pd.DataFrame(
        [
            ("Cagliari", "2026-2027", 33, "Adam Obert", 33),
            ("Cagliari", "2026-2027", 21, "Roberto Gagliardini", 21),
            ("Cagliari", "2026-2027", 9, "Marco Rossini", 9),
            ("Cagliari", "2026-2027", 19, "Paolo Rossini", 19),
        ],
        columns=["team", "season", "player_id", "player_name", "shirt_number"],
    )
    squads = pl.squad_lists(lineups)
    cagliari = ("Cagliari", "2026-2027")
    assert pl.fits("Obert", "Roberto Gagliardini") and pl.fits("Obert", "Adam Obert")
    assert pl.identify("Obert", None, *cagliari, squads) == 33
    assert pl.identify("Obert", 21, *cagliari, squads) == 21  # the shirt still says first, as before
    assert pl.identify("Rossini", None, *cagliari, squads) is None  # whole in both names: still nobody


def test_a_man_who_has_not_played_yet_this_season_is_found_in_last_seasons_squad():
    squads = _squads()
    assert pl.identify("Taremi", 99, "Inter", "2026-2027", squads) == 99
    # ... and never in a later one: a capture cannot know a man by sheets written after it
    assert pl.identify("Topalovic", 77, "Inter", "2025-2026", squads) is None


def test_a_capture_knows_the_men_the_club_had_named_before_its_day_and_no_others():
    """A capture of a played match is read with what a run on its day could
    read. Read with the whole record, a debutant is named in the capture of his
    own first match by that match's sheet, and in the capture of a fixture
    still to play he cannot be: the model would learn from a page it never sees."""
    cols = ["team", "season", "date", "player_id", "player_name", "shirt_number"]
    lineups = pd.DataFrame(
        [
            ("Inter", "2026-2027", "2026-08-22", 10, "Lautaro Martínez", 10),
            ("Inter", "2026-2027", "2026-12-05", 10, "Lautaro Martínez", 10),
            ("Inter", "2026-2027", "2026-12-05", 55, "Nuovo Acquisto", 55),  # his first sheet is the match itself
            ("Inter", "2025-2026", "2026-05-20", 99, "Mehdi Taremi", 99),
        ],
        columns=cols,
    )
    cups = pd.DataFrame([("Inter", "2026-2027", "2026-12-02", 77, "Luka Topalovic", 77)], columns=cols)
    squads = pl.squad_lists(lineups, cups)
    assert squads[("Inter", "2026-2027")].set_index("player_id")["first_named"].to_dict() == {
        10: pd.Timestamp("2026-08-22"), 55: pd.Timestamp("2026-12-05"), 77: pd.Timestamp("2026-12-02"),
    }  # fmt: skip

    def named(captured: str) -> dict[str, object]:
        table = _capture(captured, names=("Martinez L.", "Acquisto", "Topalovic", "Taremi"))
        table["number"] = [10, 55, 77, 99]
        out = pl.attach_players(table.assign(match_id=2, season="2026-2027"), squads)
        return {n: (None if pd.isna(i) else int(i)) for n, i in zip(out["name"], out["player_id"])}

    eve = named("2026-12-04T18:00:00Z")  # the eve of his first match
    assert eve == {"Martinez L.": 10, "Acquisto": None, "Topalovic": 77, "Taremi": 99}
    # the cup tie's sheet is dated the 2nd: a capture of that day does not have it yet, one of the 3rd does
    assert named("2026-12-02T09:00:00Z")["Topalovic"] is None and named("2026-12-03T09:00:00Z")["Topalovic"] == 77
    # once his first match is on file he is known: the same page a week later
    assert named("2026-12-11T18:00:00Z")["Acquisto"] == 55
    # 23:30 UTC is already the next day in Rome
    assert named("2026-12-05T23:30:00Z")["Acquisto"] == 55 and named("2026-12-05T21:30:00Z")["Acquisto"] is None


def test_a_shirt_number_settles_two_men_only_if_it_was_worn_before_the_capture():
    """The number is read as of the capture's day like the man himself: one a
    man took later says nothing about a page written before he wore it."""
    cols = ["team", "season", "date", "player_id", "player_name", "shirt_number"]
    lineups = pd.DataFrame(
        [
            ("Inter", "2026-2027", "2026-08-22", 10, "Lautaro Martínez", 10),
            ("Inter", "2026-2027", "2026-08-22", 13, "Josep Martínez", 1),
            ("Inter", "2026-2027", "2026-09-12", 13, "Josep Martínez", 1),
            ("Inter", "2026-2027", "2026-12-05", 13, "Josep Martínez", 13),  # 13 from the 5th of December
        ],
        columns=cols,
    )
    squads = pl.squad_lists(lineups)
    men = squads[("Inter", "2026-2027")].set_index("player_id")
    assert men.loc[13, "numbers"] == frozenset({1, 13})
    assert sorted(men.loc[13, "number_days"]) == [(1, "2026-08-22"), (13, "2026-12-05")]

    def numbers_on(day: str) -> frozenset:
        view = pl.known_by(squads, "Inter", "2026-2027", pd.Timestamp(day))
        return view[("Inter", "2026-2027")].set_index("player_id").loc[13, "numbers"]

    assert numbers_on("2026-12-04") == frozenset({1}) and numbers_on("2026-12-05") == frozenset({1})
    assert numbers_on("2026-12-06") == frozenset({1, 13})
    assert men.loc[13, "numbers"] == frozenset({1, 13})  # the squad list itself is not cut by a view of it

    def who(captured: str, number: int) -> object:
        table = _capture(captured, names=("Martinez",))
        table["number"] = [number]
        out = pl.attach_players(table.assign(match_id=2, season="2026-2027"), squads)
        return None if pd.isna(out["player_id"].iloc[0]) else int(out["player_id"].iloc[0])

    # two men are written "Martinez": the number tells them apart, as worn before the page's day
    assert who("2026-12-04T18:00:00Z", 1) == 13 and who("2026-12-04T18:00:00Z", 10) == 10
    assert who("2026-12-04T18:00:00Z", 13) is None  # nobody had worn 13 yet
    assert who("2026-12-11T18:00:00Z", 13) == 13
    # sheets with no day on them cut nothing
    undated = pl.squad_lists(lineups.drop(columns="date"))
    view = pl.known_by(undated, "Inter", "2026-2027", pd.Timestamp("2026-08-01"))
    assert view[("Inter", "2026-2027")].set_index("player_id").loc[13, "numbers"] == frozenset({1, 13})


def test_a_man_the_page_lists_twice_keeps_the_row_that_says_most():
    squads = _squads()
    table = _capture("2026-12-04T18:00:00Z", names=("Martinez L.", "Thuram", "Nobody Known"))
    table["number"] = [10, 9, 50]
    twice = table.iloc[[0]].assign(role="other")
    table = pd.concat([twice, table], ignore_index=True)
    table = table.assign(match_id=2, season="2026-2027")
    out = pl.attach_players(table, squads)
    assert len(out) == 3
    lautaro = out[out["player_id"] == 10]
    assert len(lautaro) == 1 and lautaro["role"].iat[0] == "starter"
    assert out["player_id"].isna().sum() == 1 and str(out["player_id"].dtype) == "Int64"


# --- the table ----------------------------------------------------------------


@pytest.fixture
def on_disk(tmp_path, monkeypatch):
    """One real capture parsed into the scraper's table, in tmp_path."""
    root, table = tmp_path / "gazzetta" / "snapshots", tmp_path / "gazzetta" / "probabili.parquet"
    gz.write_snapshot(gz.snapshot_path("20240209191300", root), OLD.encode())
    gz.build_table(root, table)
    lineups = tmp_path / "lineups.parquet"
    monkeypatch.setattr(pl, "PROBABILI_PATH", table)
    monkeypatch.setattr(pl, "PRESS_PATH", tmp_path / "gazzetta" / "press_lineups.parquet")
    monkeypatch.setattr(pl, "LINEUPS_PATH", lineups)
    monkeypatch.setattr(pl, "CUP_LINEUPS_PATH", tmp_path / "cup_lineups.parquet")
    monkeypatch.setattr(pl, "read_desks", lambda eve=None: {})  # two other sites: stubbed, like the page
    squad = pd.DataFrame(
        [
            ("Cagliari", "2023-2024", 22, "Simone Scuffet", 22),
            ("Cagliari", "2023-2024", 37, "Paulo Azzi", 37),
            ("Lazio", "2023-2024", 65, "Nicolò Rovella", 65),
        ],
        columns=["team", "season", "player_id", "player_name", "shirt_number"],
    )
    squad.to_parquet(lineups)
    fixtures = _fixtures(
        (501, "2023-2024", "2024-02-10T14:00:00Z", "Cagliari", "Lazio"),
        (502, "2023-2024", "2024-02-11T14:00:00Z", "Bologna", "Lecce"),
    )
    return {"root": root, "table": table, "fixtures": fixtures, "lineups": lineups}


def test_the_table_is_a_row_per_man_per_capture_with_the_match_and_the_lead(on_disk):
    stats = pl.build(fixtures=on_disk["fixtures"])
    press = pd.read_parquet(pl.PRESS_PATH)
    assert list(press.columns) == pl.PRESS_COLUMNS and stats["rows"] == len(press)
    assert stats["captures"] == 1 and stats["matches"] == 2 and set(press["match_id"]) == {501, 502}
    cagliari = press[press["team"] == "Cagliari"]
    assert (cagliari["match_id"] == 501).all() and cagliari["lead_h"].iat[0] == pytest.approx(18.78, abs=0.01)
    scuffet = cagliari[cagliari["player_id"] == 22].iloc[0]
    assert scuffet["role"] == "starter" and scuffet["formation"] == "4-3-1-2"
    azzi = cagliari[cagliari["player_id"] == 37].iloc[0]
    assert azzi["ballot_pct"] == 60
    rovella = press[press["player_id"] == 65].iloc[0]
    assert rovella["role"] == "banned" and rovella["team"] == "Lazio"
    # most of this little squad is not on file: those rows stay, with no id, and the share says so
    assert press["player_id"].notna().sum() == 3 and 0 < stats["identified"] < 0.1

    with pytest.raises(pl.PressUnusable, match="not on disk"):
        pl.build(on_disk["table"].with_name("absent.parquet"), fixtures=on_disk["fixtures"])


def test_the_table_is_behind_when_a_capture_or_a_squad_is_newer(on_disk):
    assert pl.is_stale()  # never built
    pl.build(fixtures=on_disk["fixtures"])
    assert not pl.is_stale()
    later = pl.PRESS_PATH.stat().st_mtime + 10
    os.utime(on_disk["lineups"], (later, later))
    assert pl.is_stale()
    os.utime(pl.PRESS_PATH, (later + 10, later + 10))
    os.utime(on_disk["table"], (later + 20, later + 20))
    assert pl.is_stale()
    # no captures parsed at all: nothing to be behind
    assert not pl.is_stale(probabili_path=on_disk["table"].with_name("absent.parquet"))


def test_a_page_that_refuses_stops_the_fetch_and_the_tables_are_still_built(on_disk, monkeypatch):
    built: list[str] = []

    def refused(**kw):
        raise gz.GazzettaRefused("HTTP 403 on the live page")

    monkeypatch.setattr(gz, "fetch_live", refused)
    monkeypatch.setattr(pl, "kickoff_on_its_eve", lambda now=None: False)
    monkeypatch.setattr(gz, "live_state", lambda root=None: {"outcome": "refused"})
    monkeypatch.setattr(gz, "build_table", lambda: built.append("table") or {"captures": 1})
    monkeypatch.setattr(pl, "build", lambda: built.append("press") or {"rows": 1})
    out = pl.refresh(now=datetime(2026, 12, 5, 9, 0, tzinfo=UTC))
    assert out["fetch_error"] == "HTTP 403 on the live page" and out["outcome"] == "refused"
    assert built == ["table", "press"] and out["press"] == {"rows": 1}

    # a new capture is named; a table that is up to date is not built again
    monkeypatch.setattr(gz, "fetch_live", lambda **kw: Path("20261205090000.html.gz"))
    monkeypatch.setattr(pl, "is_stale", lambda: False)
    out = pl.refresh()
    assert out["fetched"] == "20261205090000.html.gz" and out["fetch_error"] is None and "press" not in out


def test_the_page_is_read_hourly_and_every_reading_kept_on_the_eve_of_a_kickoff(on_disk, monkeypatch):
    fixtures = _fixtures(
        (601, "2026-2027", "2026-12-12T19:45:00Z", "Inter", "Torino"),
        (602, "2026-2027", "2026-12-13T14:00:00Z", "Milan", "Parma"),
    )
    at = lambda day, hour, minute=0: datetime(2026, 12, day, hour, minute, tzinfo=UTC)  # noqa: E731
    assert pl.kickoff_on_its_eve(at(11, 12), fixtures) is False  # 31h and 50h out
    assert pl.kickoff_on_its_eve(at(12, 2), fixtures) is True  # 17h45 before the first kickoff
    # 75 minutes before the first (a reading that near is no row of any table) and 19h30 before the second
    assert pl.kickoff_on_its_eve(at(12, 18, 30), fixtures) is False
    assert pl.kickoff_on_its_eve(at(12, 21), fixtures) is True  # the first is being played, the second is 17h out
    assert pl.kickoff_on_its_eve(at(13, 15), fixtures) is False  # both kicked off
    assert pl.kickoff_on_its_eve(at(12, 2).replace(tzinfo=None), fixtures) is True  # a naive time is UTC

    def unreadable():
        raise OSError("calendar gone")

    monkeypatch.setattr(pl, "fixtures_table", unreadable)
    assert pl.kickoff_on_its_eve(at(12, 2)) is None  # cannot tell is not "no match"

    asked: list[dict] = []
    monkeypatch.setattr(gz, "fetch_live", lambda **kw: asked.append(kw))
    monkeypatch.setattr(gz, "live_state", lambda root=None: {"outcome": "unchanged"})
    monkeypatch.setattr(gz, "build_table", lambda: {"captures": 1})
    monkeypatch.setattr(pl, "is_stale", lambda: False)
    for eve in (True, False, None):
        monkeypatch.setattr(pl, "kickoff_on_its_eve", lambda now=None, eve=eve: eve)
        assert pl.refresh(now=at(12, 2))["eve"] is eve
    assert asked[0] == {"now": at(12, 2), "min_gap_h": gz.LIVE_EVE_GAP_H, "keep_unchanged_h": gz.LIVE_EVE_GAP_H}
    assert asked[1] == asked[2] == {"now": at(12, 2)}  # the scraper's own pace


# --- the other desks ----------------------------------------------------------


def _fanta_reading(taken: str, clubs: dict[str, list[str]], pct: int = 90) -> dict:
    """A reading of fantacalcio.it as its parser hands it: a card per club, in match order."""
    teams = {
        club: {
            "formation": "4-3-3",
            "starters": [{"pid": 100 + i, "slug": n.lower(), "nome": n, "pct": pct} for i, n in enumerate(names)],
            "reserves": [{"pid": 900, "slug": "riserva", "nome": f"Riserva {club}", "pct": 5}],
        }
        for club, names in clubs.items()
    }
    return {"fetched_at": taken, "matchweek": 15, "teams": teams, "ballots": {}}


def test_a_desks_reading_is_kept_under_the_time_it_was_read(tmp_path):
    """The cache holds the last reading: what a desk said before a match was
    written over by what it said before the next. One file per reading; a page
    that says the same is kept again once the kept one is too old to stand for
    the reading (a reading's distance from the kickoff is when it was read)."""
    import gzip
    import json

    from scripts.fantacalcio import probabili as pb

    first = _fanta_reading("2026-12-11T08:00:00+00:00", {"Inter": ["Sommer"], "Torino": ["Paleari"]})
    kept = pb.keep_reading("fantacalcio", first, tmp_path)
    assert kept == tmp_path / "fantacalcio" / "20261211080000.json.gz"
    assert json.loads(gzip.decompress(kept.read_bytes())) == first
    same_later = first | {"fetched_at": "2026-12-11T11:00:00+00:00"}
    assert pb.keep_reading("fantacalcio", same_later, tmp_path) is None  # three hours on, nothing rewritten
    assert pb.keep_reading("fantacalcio", first | {"fetched_at": "2026-12-11T14:30:00+00:00"}, tmp_path) is not None
    changed = _fanta_reading("2026-12-11T15:00:00+00:00", {"Inter": ["Martinez Jo."], "Torino": ["Paleari"]})
    assert pb.keep_reading("fantacalcio", changed, tmp_path) is not None  # a rewritten page is a reading at once
    assert pb.keep_reading("sosfanta", first, tmp_path) is not None  # each desk has its own folder
    assert [p.name for p in sorted((tmp_path / "fantacalcio").iterdir())] == [
        "20261211080000.json.gz", "20261211143000.json.gz", "20261211150000.json.gz",
    ]  # fmt: skip
    # a reading nobody can date is not kept; a newest file nobody can read stands for no reading
    assert pb.keep_reading("fantacalcio", {"teams": {}}, tmp_path) is None
    (tmp_path / "fantacalcio" / "20261211160000.json.gz").write_bytes(b"cut off")
    assert pb.keep_reading("fantacalcio", changed | {"fetched_at": "2026-12-11T16:10:00+00:00"}, tmp_path) is not None
    assert [r["fetched_at"][11:16] for r in pl.desk_readings("fantacalcio", tmp_path)] == [
        "08:00", "14:30", "15:00", "16:10",
    ]  # fmt: skip


def test_a_fetched_desk_page_is_archived_and_an_archive_that_fails_never_costs_the_reading(tmp_path, monkeypatch):
    import json

    import curl_cffi.requests as rq

    from scripts.fantacalcio import probabili as pb

    class Answer:
        status_code, text = 200, "<html>the page</html>"

    reading = _fanta_reading("2026-12-11T08:00:00+00:00", {"Inter": ["Sommer"], "Torino": ["Paleari"]})
    monkeypatch.setattr(rq, "get", lambda *a, **k: Answer())
    monkeypatch.setattr(pb, "DESKS_DIR", tmp_path / "desks")
    cache = tmp_path / "probabili.json"
    assert pb._cached_feed("https://desk.example/", cache, lambda page: reading, desk="fantacalcio") == reading
    assert json.loads(cache.read_text()) == reading and len(pl.desk_readings("fantacalcio", tmp_path / "desks")) == 1
    # a feed that is no desk (penalty takers, the unavailable list) keeps no reading
    pb._cached_feed("https://desk.example/", tmp_path / "rigoristi.json", lambda page: reading, refresh=True)
    assert sorted(p.name for p in (tmp_path / "desks").iterdir()) == ["fantacalcio", "fantacalcio_asked.json"]

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pb, "keep_reading", broken)
    later = reading | {"fetched_at": "2026-12-11T20:00:00+00:00"}
    assert pb._cached_feed("https://desk.example/", cache, lambda page: later, refresh=True, desk="fantacalcio") == later
    assert json.loads(cache.read_text()) == later  # the advisor still has its reading


def test_a_desks_readings_are_joined_to_the_record_like_the_press_table(tmp_path):
    """A row per man per reading, with the fixture the page pairs his club in
    (held to the calendar) and his player id; the desk's own start % in a
    column of its own. A club whose match the page still shows after it was
    played has no row: the pair is no fixture still to play."""
    from scripts.fantacalcio import probabili as pb

    fixtures = _fixtures(
        (501, "2026-2027", "2026-12-12T19:45:00", "Inter", "Juventus"),
        (502, "2026-2027", "2026-12-07T19:45:00", "Cagliari", "Como"),  # played before the reading
    )
    lineups = pd.DataFrame(
        [
            ("Inter", "2026-2027", 10, "Lautaro Martínez", 10),
            ("Inter", "2026-2027", 13, "Josep Martínez", 13),
            ("Inter", "2026-2027", 9, "Marcus Thuram", 9),
            ("Juventus", "2026-2027", 19, "Khéphren Thuram", 19),
            ("Cagliari", "2026-2027", 33, "Adam Obert", 33),
        ],
        columns=["team", "season", "player_id", "player_name", "shirt_number"],
    )
    reading = _fanta_reading(
        "2026-12-11T08:00:00+00:00",
        {"Inter": ["Martinez Jo.", "Martinez L.", "Cal&#xF2;"], "Juventus": ["Thuram"], "Cagliari": ["Obert"], "Como": ["Butez"]},
        pct=85,
    )  # fmt: skip
    no_cups = lineups.iloc[0:0]  # handed over, so that the table on disk is not read
    pb.keep_reading("fantacalcio", reading, tmp_path)
    table = pl.desk_table("fantacalcio", root=tmp_path, fixtures=fixtures, lineups=lineups, cups=no_cups)
    assert list(table.columns) == pl.DESK_COLUMNS and set(table["match_id"]) == {501}
    assert set(table["team"]) == {"Inter", "Juventus"}  # Cagliari v Como was played: the page is behind, not a fixture
    inter = table[(table["team"] == "Inter") & (table["role"] == "starter")].set_index("name")
    assert inter["player_id"].tolist() == [13, 10, pd.NA] and inter.index.tolist() == ["Martinez Jo.", "Martinez L.", "Calò"]
    assert set(inter["start_pct"]) == {85.0} and inter["ballot_pct"].isna().all()
    assert inter["lead_h"].iloc[0] == pytest.approx(35.75) and bool(inter["is_home"].iloc[0]) is True
    bench = table[(table["team"] == "Inter") & (table["role"] == "bench")]
    assert bench["name"].tolist() == ["Riserva Inter"] and bench["start_pct"].tolist() == [5.0]
    assert table.loc[table["team"] == "Juventus", "player_id"].dropna().tolist() == [19]

    # SosFanta names its matches itself, and its eleven is the names under "Titolari"
    sos = {
        "fetched_at": "2026-12-11T09:00:00+00:00",
        "matches": [{"home": "Inter", "away": "Juventus", "kickoff": "2026-12-12T19:45:00.000Z"}],
        "teams": {
            "Inter": {
                "formation": "3-5-2", "kickoff": "2026-12-12T19:45:00.000Z", "starters": ["Martinez L.", "Thuram"],
                "players": {"Martinez L.": 100, "Thuram": 60, "Martinez Jo.": 5},
                "out": [{"nome": "Sommer", "status": "squalificato", "note": ""}, {"nome": "Bisseck", "status": "infortunato", "note": ""}],
                "doubt": [],
            },
            # a reading kept before the parser wrote the eleven: its first names are not asked to stand for it
            "Juventus": {"formation": "4-2-3-1", "players": {"Thuram": 100}, "out": [], "doubt": []},
        },
    }  # fmt: skip
    pb.keep_reading("sosfanta", sos, tmp_path)
    table = pl.desk_table("sosfanta", root=tmp_path, fixtures=fixtures, lineups=lineups, cups=no_cups)
    assert set(table["team"]) == {"Inter"}
    said = table.set_index("name")
    assert said["role"].to_dict() == {
        "Martinez L.": "starter", "Thuram": "starter", "Martinez Jo.": "bench", "Sommer": "banned", "Bisseck": "out",
    }  # fmt: skip
    assert said.loc["Thuram", "start_pct"] == 60.0 and pd.isna(said.loc["Sommer", "start_pct"])
    assert said.loc["Thuram", "player_id"] == 9 and said.loc["Martinez Jo.", "player_id"] == 13

    # no reading kept: the columns and no row
    empty = pl.desk_table("fantacalcio", root=tmp_path / "nothing", fixtures=fixtures, lineups=lineups, cups=no_cups)
    assert empty.empty and list(empty.columns) == pl.DESK_COLUMNS


def test_the_other_desks_are_read_with_the_press_and_hourly_on_the_eve(tmp_path, monkeypatch):
    """Left to the fantacalcio pages a desk was read when somebody opened one:
    its archive would have had no reading before most matches. The press step
    asks both; a reading on file stands for six hours, and on the eve of a
    kickoff one older than an hour is taken again."""
    import json
    from datetime import timedelta

    from scripts.fantacalcio import probabili as pb

    now = datetime.now(UTC)
    asked: list[str] = []

    def desk(name: str, cache, age_h: float | None):
        if age_h is not None:
            cache.write_text(json.dumps({"fetched_at": (now - timedelta(hours=age_h)).isoformat(), "desk": name}))

        def fetch(refresh: bool = False):
            assert refresh is True  # the step decides when a reading is due; the feed's own clock is not asked twice
            asked.append(name)
            return {"fetched_at": f"{name} read"}

        return fetch

    def read(eve):
        asked.clear()
        return pl.read_desks(eve=eve), list(asked)

    monkeypatch.setattr(pb, "DESKS_DIR", tmp_path / "desks")
    monkeypatch.setattr(pb, "CACHE", tmp_path / "probabili.json")
    monkeypatch.setattr(pb, "SOSFANTA_CACHE", tmp_path / "sosfanta.json")
    monkeypatch.setattr(pb, "fetch_probabili", desk("fantacalcio", pb.CACHE, 2.0))
    monkeypatch.setattr(pb, "fetch_sosfanta", desk("sosfanta", pb.SOSFANTA_CACHE, 0.3))
    on_file = json.loads(pb.SOSFANTA_CACHE.read_text())["fetched_at"]
    # two hours old on an eve: again; twenty minutes: the reading on file answers
    assert read(True) == ({"fantacalcio": "fantacalcio read", "sosfanta": on_file}, ["fantacalcio"])
    assert read(False)[1] == [] and read(None)[1] == []  # no eve (or a calendar nobody could read): six hours
    pb.CACHE.write_text(json.dumps({"fetched_at": (now - timedelta(hours=6.5)).isoformat()}))
    assert read(False)[1] == ["fantacalcio"]
    pb.SOSFANTA_CACHE.unlink()
    assert read(False)[1] == ["fantacalcio", "sosfanta"]  # no reading on file at all

    # a desk that cannot be read costs neither the other desk nor the step
    def down(refresh: bool = False):
        raise ConnectionError("no route")

    monkeypatch.setattr(pb, "fetch_probabili", down)
    monkeypatch.setattr(pb, "fetch_sosfanta", lambda refresh=False: None)  # nothing cached and nothing fetched
    assert pl.read_desks(eve=True) == {"fantacalcio": None, "sosfanta": None}


def test_a_desk_that_fails_is_not_asked_again_at_every_cycle_and_one_that_refuses_waits_longer(tmp_path, monkeypatch):
    """The feed serves its last reading on any failure and that reading does
    not get younger by failing: the step runs every 15 minutes with a kickoff
    inside 80 hours, and asked a desk that had refused four times an hour until
    it answered. Every request leaves its outcome on file; the step waits two
    hours after a failure and six after a refusal, on an eve too."""
    import json
    from datetime import timedelta

    import curl_cffi.requests as rq

    from scripts.fantacalcio import probabili as pb

    class Answer:
        def __init__(self, status_code, text=""):
            self.status_code, self.text = status_code, text

    calls: list[str] = []
    page = [Answer(503)]

    def get(url, **_kwargs):
        calls.append(url)
        if isinstance(page[0], Exception):
            raise page[0]
        return page[0]

    def later(hours: float) -> None:
        """Move both desks' last request this far into the past."""
        for desk in pl.DESKS:
            state = pb.desk_asked(desk)
            state["asked_at"] = (datetime.fromisoformat(state["asked_at"]) - timedelta(hours=hours)).isoformat()
            (pb.DESKS_DIR / f"{desk}_asked.json").write_text(json.dumps(state))

    monkeypatch.setattr(rq, "get", get)
    monkeypatch.setattr(pb, "DESKS_DIR", tmp_path / "desks")
    monkeypatch.setattr(pb, "CACHE", tmp_path / "probabili.json")
    monkeypatch.setattr(pb, "SOSFANTA_CACHE", tmp_path / "sosfanta.json")
    assert pb.desk_asked("fantacalcio") is None  # nobody has asked yet

    assert pl.read_desks(eve=False) == {"fantacalcio": None, "sosfanta": None} and len(calls) == 2
    assert pb.desk_asked("fantacalcio")["outcome"] == "http 503" and pb.desk_asked("sosfanta")["refused"] is False
    for eve in (False, True, None, True):  # the next cycles, an eve among them: nobody is asked
        pl.read_desks(eve=eve)
    assert len(calls) == 2
    later(2.1)
    page[0] = Answer(403)
    pl.read_desks(eve=True)
    assert len(calls) == 4 and pb.desk_asked("sosfanta") | {"asked_at": ""} == {
        "asked_at": "", "outcome": "http 403", "refused": True,
    }  # fmt: skip
    later(2.1)
    pl.read_desks(eve=True)
    assert len(calls) == 4  # a refusal waits six hours, not two
    later(4.0)
    page[0] = ConnectionError("no route")
    pl.read_desks(eve=True)
    assert len(calls) == 6 and pb.desk_asked("fantacalcio")["outcome"] == "error ConnectionError"
    later(2.1)
    page[0] = Answer(200, "<html>a page the parser cannot read</html>")
    pl.read_desks(eve=False)
    assert len(calls) == 8 and pb.desk_asked("fantacalcio")["outcome"] == "unparsed"

    # answered: the reading's own age is the pace again, and a failure before it is forgotten
    later(2.1)
    reading = _fanta_reading(datetime.now(UTC).isoformat(), {"Inter": ["Sommer"], "Torino": ["Paleari"]})
    monkeypatch.setattr(pb, "parse", lambda html: reading)
    monkeypatch.setattr(pb, "parse_sosfanta", lambda html: reading)
    assert pl.read_desks(eve=True) == {"fantacalcio": reading["fetched_at"], "sosfanta": reading["fetched_at"]}
    assert len(calls) == 10 and pb.desk_asked("fantacalcio")["outcome"] == "ok"
    assert len(pl.desk_readings("fantacalcio", tmp_path / "desks")) == 1  # and the reading is kept
    pl.read_desks(eve=True)
    assert len(calls) == 10  # minutes old: not due
    # a state file nobody can read is no reason to wait (and no reason to fail)
    (pb.DESKS_DIR / "fantacalcio_asked.json").write_text("{not json")
    assert pb.desk_asked("fantacalcio") is None and pl._desk_may_be_asked(None, pd.Timestamp.now(tz="UTC"))
    assert pl._desk_may_be_asked({"outcome": "http 500", "asked_at": "when?"}, pd.Timestamp.now(tz="UTC"))
