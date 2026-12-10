"""Who was in charge of a club on the day of a match.

Until 2026-12-05 the only answer was a table typed into ``config/managers.py``.
It had no line for the three promoted clubs and none of the nine changes of
2026: 12 of 20 clubs were served and trained under the wrong manager (Napoli v
Milan read as Conte against Allegri), 15% of the season's rows had blank manager
columns, and nothing said so. The dated history comes from Transfermarkt's
staff-history pages and is the only source: the table is deleted.

The HTML below has the structure of the pages fetched that day (one
``table.items``, seven cells a row, the name in ``td.hauptlink a``, dates as
dd/mm/yyyy). No test here touches the network or the repo's ``data/``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

import config.managers as cm
import scraper.transfermarkt as tm


def _history_page(rows: list[tuple[str, str, str]]) -> str:
    body = "".join(
        f'<tr><td><table class="inline-table"><tr><td rowspan="2"><a href="/x/profil/trainer/1"><img/></a></td>'
        f'<td class="hauptlink"><a href="/x/profil/trainer/1" title="{name}">{name}</a></td></tr>'
        f"<tr><td>01/01/1970</td></tr></table></td><td class=\"zentriert\"><img/></td>"
        f'<td class="zentriert">{start}</td><td class="zentriert">{end}</td><td class="rechts">9 days</td>'
        f'<td class="zentriert">3</td><td class="zentriert">1.33</td></tr>'
        for name, start, end in rows
    )
    return f'<html><body><table class="items"><thead><tr><th>Name</th></tr></thead><tbody>{body}</tbody></table></body></html>'


def _league_page(current: dict[int, str]) -> str:
    body = "".join(
        f'<tr><td><table class="inline-table"><tr><td class="hauptlink"><a href="/x/profil/trainer/9">{name}</a></td>'
        f'</tr></table></td><td class="zentriert"><a href="/club/startseite/verein/{cid}" title="Club">c</a></td></tr>'
        for cid, name in current.items()
    )
    return f'<html><body><table class="items"><tbody>{body}</tbody></table></body></html>'


UDINESE = [("Paolo Zanetti", "02/11/2026", ""), ("Kosta Runjaić", "01/07/2024", "02/11/2026"),
           ("Fabio Cannavaro", "22/04/2024", "08/06/2024"), ("Roberto Sensini", "10/02/2006", "20/03/2006")]
NAPOLI = [("Massimiliano Allegri", "03/07/2026", ""), ("Antonio Conte", "05/06/2024", "30/06/2026")]
CLUBS = {"Udinese": ("udinese-calcio", 410), "Napoli": ("ssc-neapel", 6195)}


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A two-club Transfermarkt: pages by URL, every request recorded."""
    pages = {
        "/udinese-calcio/mitarbeiterhistorie/verein/410": _history_page(UDINESE),
        "/ssc-neapel/mitarbeiterhistorie/verein/6195": _history_page(NAPOLI),
        "/serie-a/trainer/pokalwettbewerb/IT1": _league_page({410: "Paolo Zanetti", 6195: "Massimiliano Allegri"}),
    }
    asked: list[str] = []

    def get(url: str) -> str:
        path = url.removeprefix(tm.TM_BASE)
        asked.append(path)
        page = pages[path]
        if isinstance(page, Exception):
            raise page
        return page

    monkeypatch.setattr(tm, "TM_DIR", tmp_path)
    monkeypatch.setattr(tm, "_get_page", get)
    monkeypatch.setattr(tm, "_get_league_teams", lambda league: CLUBS)
    # this season's clubs (the competition page, which the scheduled job has already read)
    monkeypatch.setattr(tm, "current_league_teams", lambda season, league="serie_a": set(CLUBS))
    monkeypatch.setattr(cm, "manager_history_file",
                        lambda league="serie_a": tmp_path / f"manager_history_{league}.parquet")
    return pages, asked


# ---- the pages ------------------------------------------------------------------
def test_a_clubs_history_page_is_dated_tenures():
    # a row with no appointment date cannot be placed; a caretaker the page lists twice is one tenure
    rows = tm._parse_manager_history(_history_page([*UDINESE, ("No Date", "-", "-"), UDINESE[-1]]))
    assert rows == [
        {"manager": "Paolo Zanetti", "start_date": "2026-11-02", "end_date": None},
        {"manager": "Kosta Runjaić", "start_date": "2024-07-01", "end_date": "2026-11-02"},
        {"manager": "Fabio Cannavaro", "start_date": "2024-04-22", "end_date": "2024-06-08"},
        {"manager": "Roberto Sensini", "start_date": "2006-02-10", "end_date": "2006-03-20"},
    ]
    assert tm._parse_manager_history("<html><body>no table</body></html>") == []


def test_the_leagues_page_names_each_clubs_manager():
    assert tm._parse_current_managers(_league_page({410: "Paolo Zanetti", 6195: "Massimiliano Allegri"})) == {
        410: "Paolo Zanetti", 6195: "Massimiliano Allegri"}
    assert tm._parse_current_managers("<html></html>") == {}


# ---- keeping the file ----------------------------------------------------------
def test_a_club_is_read_again_only_when_somebody_new_is_in_post(site):
    pages, asked = site
    first = tm.refresh_manager_history("serie_a", full=True, delay=0)
    assert first["fetched"] == ["Napoli", "Udinese"] and first["rows"] == 6 and not first["error"]
    assert len(asked) == 3                                    # the league's page, then one page a club

    asked.clear()
    quiet = tm.refresh_manager_history("serie_a", delay=0)    # nothing changed: one request
    assert asked == ["/serie-a/trainer/pokalwettbewerb/IT1"] and quiet["fetched"] == [] and quiet["rows"] == 6

    # Udinese sack Zanetti; the league page names the new man
    pages["/udinese-calcio/mitarbeiterhistorie/verein/410"] = _history_page(
        [("Fabio Cannavaro", "01/12/2026", ""), ("Paolo Zanetti", "02/11/2026", "01/12/2026"), *UDINESE[1:]])
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({410: "Fabio Cannavaro", 6195: "Massimiliano Allegri"})
    asked.clear()
    moved = tm.refresh_manager_history("serie_a", delay=0)
    assert moved["fetched"] == ["Udinese"] and moved["changed"] == ["Udinese"]
    assert len(asked) == 2                                    # the league page, then Udinese's
    df = pd.read_parquet(cm.manager_history_file("serie_a"))
    udinese = df[df["team"] == "Udinese"]
    assert len(udinese) == 5 and len(df) == 7                 # replaced, never appended twice
    assert list(udinese.loc[udinese["end_date"].isna(), "manager"]) == ["Fabio Cannavaro"]
    assert set(df["source"]) == {"transfermarkt"} and set(df["tm_club_id"]) == {410, 6195}


def test_an_accent_is_not_a_new_manager(site):
    """The league's page and the club's page may spell a name differently:
    "Kosta Runjaić" in post on one and "Kosta Runjaic" on the other is one man,
    not a change to re-read every run."""
    pages, asked = site
    pages["/udinese-calcio/mitarbeiterhistorie/verein/410"] = _history_page(
        [("Kosta Runjaić", "01/07/2024", ""), *UDINESE[2:]])
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({410: "Kosta Runjaić", 6195: "Massimiliano Allegri"})
    tm.refresh_manager_history("serie_a", full=True, delay=0)

    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({410: "Kosta Runjaic", 6195: "MASSIMILIANO ALLEGRI"})
    asked.clear()
    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["fetched"] == [] and out["confirmed"] and len(asked) == 1
    assert cm.resolve_manager("Udinese", "2026-12-13") == "Kosta Runjaic"      # one spelling per man


def test_a_club_the_leagues_page_stops_listing_is_read_again(site):
    """The league's page is one row per club that has a manager. Udinese sack
    Zanetti and appoint nobody: their row disappears, and nothing compared the
    page with this season's clubs, so the run asked no club page, kept Zanetti
    in post and stamped the file confirmed (found in review, 2026-12-05)."""
    pages, asked = site
    tm.refresh_manager_history("serie_a", full=True, delay=0)
    pages["/udinese-calcio/mitarbeiterhistorie/verein/410"] = _history_page(
        [("Paolo Zanetti", "02/11/2026", "01/12/2026"), *UDINESE[1:]])
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({6195: "Massimiliano Allegri"})

    asked.clear()
    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["absent"] == ["Udinese"] and out["fetched"] == ["Udinese"] and out["changed"] == ["Udinese"]
    assert asked == ["/serie-a/trainer/pokalwettbewerb/IT1", "/udinese-calcio/mitarbeiterhistorie/verein/410"]
    assert cm.resolve_manager("Udinese", "2026-11-29") == "Paolo Zanetti"
    assert cm.resolve_manager("Udinese", "2026-12-13") is None                 # nobody: blank, and the check names it
    assert out["confirmed"]                                                    # both pages say nobody is in post

    # the vacancy lasts: the club is asked again each run, so the new man is on file the day its page has him
    pages["/udinese-calcio/mitarbeiterhistorie/verein/410"] = _history_page(
        [("Fabio Cannavaro", "05/12/2026", ""), ("Paolo Zanetti", "02/11/2026", "01/12/2026"), *UDINESE[1:]])
    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["fetched"] == ["Udinese"] and out["unconfirmed"] == ["Udinese"] and not out["confirmed"]
    assert cm.resolve_manager("Udinese", "2026-12-13") == "Fabio Cannavaro"    # the club's own page is the dated one


def test_a_club_unlisted_by_the_league_with_a_man_still_in_post_confirms_nothing(site):
    """Which page is behind cannot be told from here, so the file keeps what
    the club's own page says and the run says the two disagree."""
    pages, _ = site
    tm.refresh_manager_history("serie_a", full=True, delay=0)
    confirmed = cm.manager_history_status()["confirmed_at"]
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({6195: "Massimiliano Allegri"})

    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["fetched"] == ["Udinese"] and out["unconfirmed"] == ["Udinese"] and not out["confirmed"]
    assert cm.manager_history_status()["confirmed_at"] == confirmed
    assert cm.manager_open_ends(out) == ["unconfirmed Udinese"]


def test_without_this_seasons_clubs_a_run_confirms_nothing(site, monkeypatch):
    """No list of members = no way to notice a club the league's page dropped."""
    pages, _ = site
    tm.refresh_manager_history("serie_a", full=True, delay=0)
    monkeypatch.setattr(tm, "current_league_teams", lambda season, league="serie_a": None)

    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["unknown_members"] and not out["confirmed"] and out["fetched"] == []
    assert cm.manager_open_ends(out) == ["this season's clubs could not be read"]
    # the caller that has already read them passes them on: no second request, and the run confirms
    assert tm.refresh_manager_history("serie_a", members={"Napoli", "Udinese"}, delay=0)["confirmed"]


def test_one_club_page_that_cannot_be_fetched_does_not_stop_the_others(site, monkeypatch):
    """A 404 from a stale slug or a timeout is not a refusal: that club keeps
    its rows, the next club is still read, and the run confirms nothing."""
    import requests

    pages, asked = site
    clubs = {**CLUBS, "Chievo": ("chievo-verona", 862)}
    monkeypatch.setattr(tm, "_get_league_teams", lambda league: clubs)
    pages["/chievo-verona/mitarbeiterhistorie/verein/862"] = requests.HTTPError("404 Client Error")

    out = tm.refresh_manager_history("serie_a", delay=0)             # no file: all three are wanted, Chievo first
    assert out["unread"] == ["Chievo"] and out["fetched"] == ["Napoli", "Udinese"]
    assert not out["confirmed"] and not out["blocked"] and out["missing"] == ["Chievo"]
    assert cm.resolve_manager("Napoli", "2026-12-13") == "Massimiliano Allegri"
    assert cm.manager_history_status()["unread"] == ["Chievo"]      # written down, not raised

    # the league's page itself failing is recorded too, and nothing is fetched
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = requests.ConnectionError("timed out")
    out = tm.refresh_manager_history("serie_a", delay=0)
    assert "could not be read" in out["error"] and out["fetched"] == [] and not out["confirmed"]


def test_a_retake_by_hand_is_checked_against_the_leagues_page_too(site):
    pages, asked = site
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({410: "Fabio Cannavaro", 6195: "Massimiliano Allegri"})
    out = tm.refresh_manager_history("serie_a", full=True, delay=0)
    assert asked[0] == "/serie-a/trainer/pokalwettbewerb/IT1" and out["fetched"] == ["Napoli", "Udinese"]
    assert out["unconfirmed"] == ["Udinese"] and not out["confirmed"]


def test_a_refusal_or_an_unparsed_page_keeps_what_is_on_disk_and_confirms_nothing(site):
    pages, asked = site
    first = tm.refresh_manager_history("serie_a", full=True, delay=0)
    path = cm.manager_history_file("serie_a")
    before = pd.read_parquet(path)
    confirmed = cm.manager_history_status()["confirmed_at"]
    assert first["confirmed"] and confirmed

    # the league page parses to nothing: nothing is fetched, nothing is confirmed
    good_league = pages["/serie-a/trainer/pokalwettbewerb/IT1"]
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = "<html><body>redesigned</body></html>"
    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["error"] and out["fetched"] == [] and not out["confirmed"]
    assert "layout change" in cm.manager_history_status()["error"]

    # a club's page parses to no manager: its rows stay, the run confirms nothing
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({410: "Somebody New", 6195: "Massimiliano Allegri"})
    pages["/udinese-calcio/mitarbeiterhistorie/verein/410"] = "<html><body>redesigned</body></html>"
    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["unparsed"] == ["Udinese"] and out["changed"] == [] and not out["confirmed"]
    pd.testing.assert_frame_equal(pd.read_parquet(path), before)

    # Transfermarkt refuses: stop, keep the file
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = tm.TransfermarktBlocked("HTTP 403")
    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["blocked"] and "403" in out["error"] and not out["confirmed"]
    pd.testing.assert_frame_equal(pd.read_parquet(path), before)

    # through all of it the file is still "last confirmed" when it last was, and the last run says why
    status = cm.manager_history_status()
    assert status["confirmed_at"] == confirmed and status["blocked"] and status["checked_at"] >= confirmed

    # a run that confirms every club moves it
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = good_league
    assert tm.refresh_manager_history("serie_a", delay=0)["confirmed"]
    assert cm.manager_history_status()["confirmed_at"] >= confirmed and not cm.manager_history_status()["blocked"]


def test_the_scheduled_run_rebuilds_a_missing_file_whole_not_just_this_seasons_clubs(site, monkeypatch):
    """The job never passes full=True. With no file (or one a refusal cut short)
    it read only the clubs on the league's page: every club of the record that
    is not in the league this season kept blank manager columns on all its
    training rows, and the file was stamped as checked."""
    pages, asked = site
    clubs = {**CLUBS, "Chievo": ("chievo-verona", 862)}
    monkeypatch.setattr(tm, "_get_league_teams", lambda league: clubs)
    pages["/chievo-verona/mitarbeiterhistorie/verein/862"] = tm.TransfermarktBlocked("HTTP 429")

    out = tm.refresh_manager_history("serie_a", delay=0)             # no file; Chievo is refused
    assert out["fetched"] == [] and out["blocked"] and out["missing"] == ["Chievo", "Napoli", "Udinese"]
    assert not out["confirmed"] and not cm.manager_history_file("serie_a").exists()

    pages["/chievo-verona/mitarbeiterhistorie/verein/862"] = "<html><body>redesigned</body></html>"
    out = tm.refresh_manager_history("serie_a", delay=0)             # Chievo's page gives nothing
    assert out["fetched"] == ["Chievo", "Napoli", "Udinese"] and out["missing"] == ["Chievo"]
    assert not out["confirmed"] and cm.manager_history_status()["confirmed_at"] is None
    assert cm.resolve_manager("Napoli", "2026-12-13") == "Massimiliano Allegri"

    pages["/chievo-verona/mitarbeiterhistorie/verein/862"] = _history_page(
        [("Rolando Maran", "01/07/2014", "29/04/2018")])
    asked.clear()
    out = tm.refresh_manager_history("serie_a", delay=0)             # only the club still missing is read
    assert asked == ["/serie-a/trainer/pokalwettbewerb/IT1", "/chievo-verona/mitarbeiterhistorie/verein/862"]
    assert out["confirmed"] and out["missing"] == [] and cm.resolve_manager("Chievo", "2017-01-01") == "Rolando Maran"


def test_a_club_page_that_lags_the_leagues_page_is_not_confirmed(site):
    """The two pages are edited at different times: the league's names the new
    man while the club's still has the old one in post."""
    pages, asked = site
    tm.refresh_manager_history("serie_a", full=True, delay=0)
    confirmed = cm.manager_history_status()["confirmed_at"]
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({410: "Fabio Cannavaro", 6195: "Massimiliano Allegri"})

    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["fetched"] == ["Udinese"] and out["changed"] == [] and out["unconfirmed"] == ["Udinese"]
    assert not out["confirmed"] and cm.manager_history_status()["confirmed_at"] == confirmed
    assert cm.resolve_manager("Udinese", "2026-12-11") == "Paolo Zanetti"   # what the club's page still says


def test_a_club_the_team_map_does_not_know_is_named_not_dropped(site):
    pages, _ = site
    tm.refresh_manager_history("serie_a", full=True, delay=0)
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page(
        {410: "Paolo Zanetti", 6195: "Massimiliano Allegri", 999: "Somebody Promoted"})
    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["unmapped"] == ["verein 999 (Somebody Promoted)"] and out["fetched"] == [] and not out["confirmed"]


def test_a_page_that_parses_to_part_of_a_clubs_history_does_not_replace_it(site):
    """A layout or paging change that leaves only the newest rows readable would
    delete every older tenure. The scheduled run refuses a history that got
    shorter; a re-take by hand (full=True) takes the page as it is."""
    pages, _ = site
    tm.refresh_manager_history("serie_a", full=True, delay=0)
    path = cm.manager_history_file("serie_a")
    before = pd.read_parquet(path)
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({410: "Fabio Cannavaro", 6195: "Massimiliano Allegri"})
    pages["/udinese-calcio/mitarbeiterhistorie/verein/410"] = _history_page(
        [("Fabio Cannavaro", "01/12/2026", ""), ("Paolo Zanetti", "02/11/2026", "01/12/2026")])

    out = tm.refresh_manager_history("serie_a", delay=0)
    assert out["unparsed"] == ["Udinese"] and not out["confirmed"]
    pd.testing.assert_frame_equal(pd.read_parquet(path), before)

    out = tm.refresh_manager_history("serie_a", full=True, delay=0)
    assert out["confirmed"] and int((pd.read_parquet(path)["team"] == "Udinese").sum()) == 2


def test_a_first_run_that_is_refused_writes_no_file(site):
    pages, _ = site
    pages["/ssc-neapel/mitarbeiterhistorie/verein/6195"] = tm.TransfermarktBlocked("HTTP 429")
    out = tm.refresh_manager_history("serie_a", full=True, delay=0)
    assert out["blocked"] and out["rows"] == 0 and not cm.manager_history_file("serie_a").exists()


# ---- who was in charge -----------------------------------------------------------
def test_who_was_in_charge_on_the_day(site):
    tm.refresh_manager_history("serie_a", full=True, delay=0)
    assert cm.resolve_manager("Napoli", "2026-12-13") == "Massimiliano Allegri"
    assert cm.resolve_manager("Napoli", "2026-05-10") == "Antonio Conte"
    assert cm.resolve_manager("Udinese", "2026-10-25") == "Kosta Runjaic"       # one spelling per man
    assert cm.resolve_manager("Udinese", "2006-03-01") == "Roberto Sensini"     # a caretaker's spell
    assert cm.manager_spell("Udinese", "2026-12-11") == cm.Spell("Paolo Zanetti", pd.Timestamp("2026-11-02"))
    assert cm.resolve_manager("Udinese", pd.Timestamp("2026-12-11 17:00", tz="UTC")) == "Paolo Zanetti"
    # nobody on file is nobody: a day between two tenures (Cannavaro left on 8 June, Runjaic was
    # appointed on 1 July), a club the file does not hold, no date
    assert cm.resolve_manager("Udinese", "2024-06-20") is None
    assert cm.resolve_manager("Atalanta", "2020-01-01") is None
    assert cm.resolve_manager("Napoli", None) is None


def test_the_match_on_a_handover_day_was_the_outgoing_mans(site):
    """A tenure's last day is the next one's first. The match on it is why there
    was a handover (Cosmi lost 4-0 at Catania on 2011-04-03 and Rossi was recalled
    that evening); "the later appointment wins" gave it to the man not yet hired."""
    tm.refresh_manager_history("serie_a", full=True, delay=0)
    assert cm.resolve_manager("Udinese", "2026-11-02") == "Kosta Runjaic"
    assert cm.resolve_manager("Udinese", "2026-11-03") == "Paolo Zanetti"
    # appointed on a match day with nobody in post before him: he is the answer
    day = pd.Timestamp("2022-01-17")
    assert cm._in_charge([(day, pd.Timestamp("2022-01-19"), "Abdoulay Konko")], day)[2] == "Abdoulay Konko"


def test_overlapping_tenures_resolve_the_same_way_whatever_the_order():
    """140 team-matches of the record are held by more than one tenure."""
    ts = pd.Timestamp
    conte = (ts("2011-07-01"), ts("2014-07-15"), "Antonio Conte")
    carrera = (ts("2012-07-01"), ts("2012-10-15"), "Massimo Carrera")
    for tenures in ([conte, carrera], [carrera, conte]):
        assert cm._in_charge(tenures, ts("2012-09-01"))[2] == "Massimo Carrera"   # the stand-in on the bench
        assert cm._in_charge(tenures, ts("2013-01-10"))[2] == "Antonio Conte"     # and the manager after him
    # appointed the same day: the spell that ends first (a stray season-long row loses to the man in post)
    russo = (ts("2009-07-01"), ts("2009-10-20"), "Vittorio Russo")
    stray = (ts("2009-07-01"), ts("2010-06-30"), "Abel Moralejo")
    still_there = (ts("2009-07-01"), None, "Open Ended")
    for tenures in ([russo, stray, still_there], [still_there, stray, russo]):
        assert cm._in_charge(tenures, ts("2009-09-01"))[2] == "Vittorio Russo"
    # two co-caretakers, same dates: one of them, always the same one
    one = (ts("2006-02-10"), ts("2006-03-20"), "Loris Dominissini")
    two = (ts("2006-02-10"), ts("2006-03-20"), "Roberto Sensini")
    assert cm._in_charge([one, two], ts("2006-03-01")) == cm._in_charge([two, one], ts("2006-03-01"))
    assert cm._in_charge([conte], ts("2015-01-01")) is None


def test_no_history_on_disk_is_nobody_and_a_row_that_ends_before_it_starts_holds_no_day(tmp_path, monkeypatch):
    path = tmp_path / "manager_history_serie_a.parquet"
    monkeypatch.setattr(cm, "manager_history_file", lambda league="serie_a": path)
    assert cm.resolve_manager("Atalanta", "2020-01-01") is None      # the typed table used to answer here
    pd.DataFrame({
        "team": ["Atalanta", "Atalanta"], "manager": ["Carlo Ceresoli", "Gian Piero Gasperini"],
        "start_date": ["1969-04-28", "2016-06-14"], "end_date": ["1964-06-30", "2025-05-31"],
    }).to_parquet(path)
    assert cm.resolve_manager("Atalanta", "2020-01-01") == "Gian Piero Gasperini"
    assert cm.resolve_manager("Atalanta", "1966-01-01") is None


def test_blank_manager_cells_are_filled_and_named_ones_kept(site):
    tm.refresh_manager_history("serie_a", full=True, delay=0)
    matches = pd.DataFrame({
        "match_date": ["2026-12-11", "2026-12-13", "2026-12-20"],
        "home_team": ["Udinese", "Napoli", "Atlantis"], "away_team": ["Napoli", "Udinese", "Udinese"],
        "home_manager": [None, "Somebody Typed", ""],
    })
    out = cm.backfill_managers(matches)
    assert list(out["home_manager"]) == ["Paolo Zanetti", "Somebody Typed", None]
    assert list(out["away_manager"]) == ["Massimiliano Allegri", "Paolo Zanetti", "Paolo Zanetti"]
    assert cm.clubs_without_a_manager(matches) == ["Atlantis"]


# ---- the standing check ----------------------------------------------------------
def test_the_health_check_names_a_club_nobody_manages_and_a_history_nobody_confirms(site, tmp_path, monkeypatch):
    import scripts.pipeline.health_check as hc

    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    assert hc.check_managers_on_file()["status"] == "OK"            # no fixture rows built yet
    (tmp_path / "features").mkdir()
    served = tmp_path / "features" / "upcoming_features_serie_a.parquet"
    fixtures = pd.DataFrame({"home_team": ["Udinese"], "away_team": ["Napoli"], "match_date": ["2026-12-11"]})
    fixtures.to_parquet(served)

    out = hc.check_managers_on_file()                               # nothing to read: say so, once
    assert out["status"] == "WARNING" and "no manager history on disk" in out["detail"]
    assert "nobody on file" not in out["detail"]

    tm.refresh_manager_history("serie_a", full=True, delay=0)
    out = hc.check_managers_on_file()
    assert out["status"] == "OK" and out["clubs"] == [] and out["history_age_days"] < 0.01

    pd.concat([fixtures, pd.DataFrame({"home_team": ["Atlantis"], "away_team": ["Udinese"],
                                       "match_date": ["2026-12-12"]})]).to_parquet(served)
    out = hc.check_managers_on_file()
    assert out["status"] == "WARNING" and out["clubs"] == ["Atlantis"] and "Atlantis" in out["detail"]

    fixtures.to_parquet(served)
    # six days of refreshes that confirmed nothing: the check says how long, and why
    pages, _ = site
    status_file = cm.manager_history_status_file("serie_a")
    status = json.loads(status_file.read_text())
    status["confirmed_at"] = (datetime.now(UTC) - timedelta(days=6)).isoformat()
    status_file.write_text(json.dumps(status))
    pages["/serie-a/trainer/pokalwettbewerb/IT1"] = _league_page({410: "Fabio Cannavaro", 6195: "Massimiliano Allegri"})
    tm.refresh_manager_history("serie_a", delay=0)
    out = hc.check_managers_on_file()
    assert out["status"] == "WARNING" and "last confirmed against Transfermarkt 6 days ago" in out["detail"]
    assert "last refresh: unconfirmed Udinese" in out["detail"]

    # a history on disk that no refresh has ever confirmed
    status_file.unlink()
    out = hc.check_managers_on_file()
    assert out["status"] == "WARNING" and "never been confirmed" in out["detail"]
