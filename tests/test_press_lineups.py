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
