"""Transfermarkt historical backfill: stop on a block, resume, per-season clubs.

Rebuilding the lost data/ folder meant scraping 22 seasons (~1,300 requests)
from a site that bans scrapers. The scrapers had to change first:

* both caught every request error, slept 5 s and went on to the next club, so
  a 403 was answered with 20 more requests; they now stop on the first
  403/429/503 or challenge page and keep everything fetched before it;
* both wrote only at the very end, so an interruption lost the whole season;
* the 24h squad TTL applied to finished seasons, so a resume re-scraped every
  completed historical file;
* the static club map had no club that left Serie A before 2017 and seven wrong
  ids, so a past season's competition page resolved to fewer than 20 clubs;
* a past season's squad page has no Contract column, so its JOINED date was
  stored as contract_until (Del Piero: a contract ending in 1993).

Nothing here touches the network or the real data/ folder.
"""

from __future__ import annotations

import pandas as pd
import pytest

from scraper import transfermarkt as tm


class _Resp:
    def __init__(self, text="<html>ok</html>", status=200):
        self.text = text
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise tm.requests.HTTPError(f"HTTP {self.status_code}")


TEAMS = {"Inter": ("inter", 46), "Milan": ("milan", 5), "Roma": ("roma", 12)}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(tm, "TM_DIR", tmp_path)
    monkeypatch.setattr(tm, "_get_league_teams", lambda league: TEAMS)
    monkeypatch.setattr(tm, "_league_cache_prefix", lambda league: "")
    sleeps: list[float] = []
    monkeypatch.setattr(tm.time, "sleep", lambda s: sleeps.append(s))
    state = {"urls": [], "script": {}, "tmp": tmp_path, "sleeps": sleeps}

    def fake_get(url, **kw):
        state["urls"].append(url)
        for needle, resp in state["script"].items():
            if needle in url:
                return resp
        return _Resp()

    monkeypatch.setattr(tm.requests, "get", fake_get)
    monkeypatch.setattr(
        tm,
        "_parse_squad_page",
        lambda html, team: [
            {"team": team, "player_name": f"{team} P", "market_value_eur": 1.0, "joined_date": "2019-07-04"}
        ],
    )
    monkeypatch.setattr(
        tm,
        "_parse_transfers_page",
        lambda html, team: ([{"team": team, "player_name": f"{team} In", "transfer_type": "in", "fee_eur": 1.0}], []),
    )
    return state


# ── block handling ────────────────────────────────────────────────────────


@pytest.mark.parametrize("status", [403, 429, 503])
def test_a_refusal_status_raises_blocked_instead_of_a_retry(env, status):
    env["script"]["/inter/"] = _Resp(status=status)
    with pytest.raises(tm.TransfermarktBlocked):
        tm._get_page("https://www.transfermarkt.com/inter/kader/verein/46")


def test_a_challenge_page_served_as_200_is_a_block(env):
    env["script"]["/inter/"] = _Resp("<html>Please solve this CAPTCHA</html>")
    with pytest.raises(tm.TransfermarktBlocked):
        tm._get_page("https://www.transfermarkt.com/inter/kader/verein/46")


def test_squad_scrape_stops_at_the_first_block_and_keeps_what_it_fetched(env):
    env["script"]["/roma/"] = _Resp(status=429)  # clubs are fetched in map order
    with pytest.raises(tm.TransfermarktBlocked):
        tm.scrape_squad_market_values("2011-2012", only_teams=set(TEAMS))

    assert len(env["urls"]) == 3, "the block is the LAST request, no club after it"
    saved = pd.read_parquet(env["tmp"] / "market_values_2011_2012.parquet")
    assert set(saved["team"]) == {"Inter", "Milan"}

    # resume: only the club that was refused is requested again
    env["urls"].clear()
    env["script"].clear()
    out = tm.scrape_squad_market_values("2011-2012", only_teams=set(TEAMS))
    assert len(env["urls"]) == 1 and "/roma/" in env["urls"][0]
    assert set(out["team"]) == set(TEAMS)


def test_a_squad_page_with_no_players_is_treated_as_a_block(env, monkeypatch):
    monkeypatch.setattr(tm, "_parse_squad_page", lambda html, team: [])
    with pytest.raises(tm.TransfermarktBlocked):
        tm.scrape_squad_market_values("2011-2012", only_teams={"Inter"})


def test_a_plain_network_error_skips_the_club_without_stopping_the_run(env, monkeypatch):
    def flaky(url, **kw):
        env["urls"].append(url)
        if "/milan/" in url:
            raise tm.requests.ConnectionError("reset")
        return _Resp()

    monkeypatch.setattr(tm.requests, "get", flaky)
    out = tm.scrape_squad_market_values("2011-2012", only_teams=set(TEAMS))
    assert set(out["team"]) == {"Inter", "Roma"}, "Milan failed, the others went through"


def test_squad_progress_is_written_after_every_club(env, monkeypatch):
    seen: list[int] = []
    real = tm._write_cache

    def spy(path, df):
        real(path, df)
        seen.append(len(pd.read_parquet(path)))

    monkeypatch.setattr(tm, "_write_cache", spy)
    tm.scrape_squad_market_values("2011-2012", only_teams=set(TEAMS))
    assert seen[:3] == [1, 2, 3], "one checkpoint per club, not one at the end"


# ── TTL ───────────────────────────────────────────────────────────────────


def test_a_finished_seasons_cache_never_expires(env, monkeypatch):
    import os
    import time

    path = env["tmp"] / "market_values_2011_2012.parquet"
    pd.DataFrame([{"team": t, "player_name": "x", "market_value_eur": 1.0} for t in TEAMS]).to_parquet(
        path, index=False
    )
    old = time.time() - 30 * 24 * 3600
    os.utime(path, (old, old))

    out = tm.scrape_squad_market_values("2011-2012", only_teams=set(TEAMS))
    assert env["urls"] == [], "a 30-day-old FINISHED season must not be re-scraped on resume"
    assert set(out["team"]) == set(TEAMS)


# ── transfers ─────────────────────────────────────────────────────────────


def test_transfers_stop_on_a_block_and_drop_the_half_fetched_club(env):
    # Inter: summer + winter fine. Milan: summer fine, winter refused.
    env["script"]["/milan/transfers/verein/5/saison_id/2011/pos//detailpos/0/w_s/w"] = _Resp(status=403)
    with pytest.raises(tm.TransfermarktBlocked):
        tm.scrape_transfers("2011-2012", only_teams=set(TEAMS))

    saved = pd.read_parquet(env["tmp"] / "transfers_2011_2012.parquet")
    assert set(saved["team"]) == {"Inter"}, "Milan's half-fetched rows must not be cached"
    assert set(saved["window"]) == {"summer", "winter"}
    assert len(env["urls"]) == 4


def test_two_clubs_in_a_row_with_empty_transfer_pages_is_a_block(env, monkeypatch):
    monkeypatch.setattr(tm, "_parse_transfers_page", lambda html, team: ([], []))
    with pytest.raises(tm.TransfermarktBlocked):
        tm.scrape_transfers("2011-2012", only_teams=set(TEAMS))
    assert len(env["urls"]) == 4, "stops after the second empty club, not after all of them"


# ── per-season clubs ──────────────────────────────────────────────────────

_COMP = """
<html><body>
<table class="items"><tbody>
 <tr><td class="hauptlink"><a title="US Palermo" href="/palermo-fc/startseite/verein/458/saison_id/2011">US Palermo</a></td></tr>
 <tr><td class="hauptlink"><a title="SSC Napoli" href="/ssc-neapel/startseite/verein/6195/saison_id/2011">SSC Napoli</a></td></tr>
</tbody></table>
<div class="sidebar"><a title="Some Cup Club" href="/other/startseite/verein/999/saison_id/2011">x</a></div>
</body></html>
"""


def test_competition_clubs_reads_the_league_table_only(monkeypatch):
    monkeypatch.setattr(tm, "_get_page", lambda url: _COMP)
    clubs = tm.competition_clubs("2011-2012")
    assert clubs == {458: ("palermo-fc", "US Palermo"), 6195: ("ssc-neapel", "SSC Napoli")}


def test_every_serie_a_club_of_2005_2026_is_in_the_static_map():
    ids = [cid for _slug, cid in tm.SERIE_A_TEAMS_TM.values()]
    assert len(ids) == len(set(ids)), "two clubs share a Transfermarkt id"
    for club, cid in (
        ("Palermo", 458),
        ("Treviso", 2251),
        ("Messina", 1104),
        ("Chievo", 862),
        ("Spezia", 3522),
        ("SPAL", 2722),
        ("Pisa", 4172),
        ("Cremonese", 2239),
    ):
        assert tm.SERIE_A_TEAMS_TM[club][1] == cid, club
    assert set(tm.SERIE_A_TEAMS_TM) >= {
        "Ascoli",
        "Bari",
        "Carpi",
        "Catania",
        "Cesena",
        "Livorno",
        "Novara",
        "Pescara",
        "Reggina",
        "Siena",
    }


# ── historical squad pages ────────────────────────────────────────────────


def _squad_html(headers: list[str], cells: list[str]) -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    td = "".join(cells)
    return (
        f"<table class='items'><thead><tr>{th}</tr></thead><tbody><tr>"
        f"<td class='zentriert rueckennummer'>10</td>"
        f"<td class='posrela'><table class='inline-table'><tr><td class='hauptlink'>"
        f"<a href='/p'>Alessandro Del Piero</a></td></tr><tr><td>Second Striker</td></tr></table></td>"
        f"{td}<td class='rechts hauptlink'>€1.00M</td></tr></tbody></table>"
    )


def test_a_past_squad_page_has_no_contract_so_the_last_date_is_the_join_date():
    html = _squad_html(
        ["#", "Player", "Date of birth/Age", "Nat.", "Joined", "Signed from", "Market value"],
        ["<td class='zentriert'>09/11/1974 (37)</td>", "<td class='zentriert'>01/07/1993</td>"],
    )
    (row,) = tm._parse_squad_page(html, "Juventus")
    assert row["age"] == 37 and row["market_value_eur"] == 1_000_000.0
    assert row["joined_date"] == "1993-07-01"
    assert "contract_until" not in row, "the join date was being stored as the contract end"


def test_the_live_squad_layout_still_reads_contract_until():
    html = _squad_html(
        ["#", "Player", "Date of birth/Age", "Nat.", "Joined", "Signed from", "Contract", "Market value"],
        [
            "<td class='zentriert'>09/11/1990 (36)</td>",
            "<td class='zentriert'>01/07/2020</td>",
            "<td class='zentriert'>30/06/2028</td>",
        ],
    )
    (row,) = tm._parse_squad_page(html, "Roma")
    assert row["joined_date"] == "2020-07-01" and row["contract_until"] == "2028-06-30"


def test_a_join_date_after_the_season_ended_is_blanked_on_past_pages():
    # Buffon's 2011-12 page says "joined 2019-07-04": his return from PSG.
    players = [{"joined_date": "2019-07-04"}, {"joined_date": "2008-07-01"}, {"joined_date": None}]
    tm._drop_future_joined(players, "2011-2012")
    assert [p["joined_date"] for p in players] == [None, "2008-07-01", None]


# ── the season before, for the clubs new to the league ───────────────────


def _league_file(env, season, clubs):
    pd.DataFrame([{"team": c, "player_name": f"{c} P", "market_value_eur": 1.0} for c in clubs]).to_parquet(
        env["tmp"] / f"market_values_{season}.parquet", index=False
    )


def test_only_the_clubs_missing_from_last_seasons_file_are_fetched_for_the_season_before(env):
    """A promoted club's pre-season squad value needs its squad page from the
    season it spent in the division below; everyone else is already on disk."""
    _league_file(env, "2010_2011", ["Inter", "Milan"])
    _league_file(env, "2011_2012", ["Inter", "Milan", "Roma"])
    out = tm.scrape_prior_season_squads("2011-2012")
    assert [u for u in env["urls"] if "/kader/" in u] == [f"{tm.TM_BASE}/roma/kader/verein/12/saison_id/2010/plus/1"]
    assert list(out["team"]) == ["Roma"]
    assert pd.read_parquet(tm.prior_season_squads_path("2011-2012"))["team"].tolist() == ["Roma"]

    env["urls"].clear()
    tm.scrape_prior_season_squads("2011-2012")
    assert env["urls"] == [], "a finished season's page never changes: fetched once"


def test_the_first_season_on_disk_fetches_every_club_and_resumes_after_a_block(env):
    _league_file(env, "2011_2012", ["Inter", "Milan", "Roma"])
    env["script"]["/roma/"] = _Resp(status=429)
    with pytest.raises(tm.TransfermarktBlocked):
        tm.scrape_prior_season_squads("2011-2012")
    assert sorted(pd.read_parquet(tm.prior_season_squads_path("2011-2012"))["team"]) == ["Inter", "Milan"]

    env["script"].clear()
    env["urls"].clear()
    out = tm.scrape_prior_season_squads("2011-2012")
    assert [u.split("/")[3] for u in env["urls"]] == ["roma"], "the two clubs kept are not fetched again"
    assert sorted(out["team"]) == ["Inter", "Milan", "Roma"]


def test_a_season_with_no_squad_file_fetches_nothing(env):
    assert tm.scrape_prior_season_squads("2011-2012").empty
    assert env["urls"] == []
