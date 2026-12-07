"""The player page shows a man's own numbers, and only numbers with a source.

Found on 2026-12-05, after the Players table was fixed and nobody had opened
the page behind each row:

- the "Rating Form" chart was fifteen empty bars and the season cards, the
  match log and the career table read a rating, key passes, tackles, passes
  and dribbles the record has not held since the rebuild;
- career goals and assists were 0 for every player (a profile file with no
  such key, read with a default of 0) over a record that held 137 of them;
- Lautaro Martinez's profile carried Josep Martinez's EUR 14M fee and Josep
  Martinez's value history opened with two seasons of Lucas Martinez Quarta's:
  the Transfermarkt lookups took the first row whose name CONTAINED the
  surname;
- no career gap could be found for anyone still playing, and the current
  season's squad page was never read: both season lists were literals that
  stopped at 2025-26;
- a name with an apostrophe (M'Bala Nzola) never reached the API: the page
  put it in its script HTML-escaped.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import web.app as W
from scripts.analysis import player_history as H

TEMPLATE = Path(W.__file__).parent / "templates" / "league_player.html"

# Every stat the page once showed that the record does not hold.
UNSOURCED = (
    "rating",
    "key_passes",
    "tackles",
    "interceptions",
    "total_passes",
    "accurate_passes",
    "touches",
    "dribbles",
    "big_chances",
    "duels",
    "ball_recoveries",
    "progressive_carries",
    "aerial",
    "clearances",
    "blocks",
)


def _row(season, date, match, team, opponent, pid, name, position, **stats):
    row = {
        "season": season,
        "match_id": match,
        "date": date,
        "round": 1,
        "home_team": team,
        "away_team": opponent,
        "home_score": 2,
        "away_score": 1,
        "team": team,
        "opponent": opponent,
        "is_home": True,
        "player_id": pid,
        "player_name": name,
        "position": position,
        "position_detail": position,
        "shirt_number": stats.pop("number", 9),
        "is_starter": stats.pop("starter", True),
        "minutes": 90.0,
        "goals": 0.0,
        "assists": 0.0,
        "total_shots": 0.0,
        "shots_on_target": 0.0,
        "fouls": 0.0,
        "was_fouled": 0.0,
        "offsides": 0.0,
        "saves": None,
        "yellow_cards": 0.0,
        "red_cards": 0.0,
        "own_goals": 0.0,
        "goals_conceded": None,
        "shots_faced": None,
        "xg": 0.0,
        "xa": 0.0,
        "source": "espn",
    }
    row.update(stats)
    return row


@pytest.fixture
def pages(monkeypatch, tmp_path):
    """A small record and the Transfermarkt pages beside it, under tmp_path."""
    record = tmp_path / "external" / "sofascore"
    record.mkdir(parents=True)
    rows = [
        # Lautaro Martinez, Inter: one match last season, two this
        _row(
            "2025-2026",
            "2026-05-10",
            1,
            "Inter",
            "Roma",
            10,
            "Lautaro Martínez",
            "F",
            number=10,
            goals=1.0,
            total_shots=4.0,
            shots_on_target=2.0,
            xg=0.80,
            xa=0.10,
        ),
        _row(
            "2026-2027",
            "2026-09-05",
            2,
            "Inter",
            "Napoli",
            10,
            "Lautaro Martínez",
            "F",
            number=10,
            goals=2.0,
            assists=1.0,
            total_shots=6.0,
            shots_on_target=3.0,
            xg=2.18,
            xa=0.16,
            yellow_cards=1.0,
        ),
        _row(
            "2026-2027",
            "2026-10-10",
            3,
            "Inter",
            "Parma",
            10,
            "Lautaro Martínez",
            "F",
            number=10,
            starter=False,
            minutes=30.0,
            total_shots=3.0,
            xg=0.23,
            xa=0.11,
        ),
        # Josep Martinez, keeper: Genoa then Inter
        _row(
            "2023-2024",
            "2024-03-02",
            4,
            "Genoa",
            "Monza",
            1,
            "Josep Martínez",
            "G",
            number=1,
            saves=5.0,
            goals_conceded=0.0,
            xg=0.0,
        ),
        _row(
            "2026-2027",
            "2026-09-05",
            2,
            "Inter",
            "Napoli",
            1,
            "Josep Martínez",
            "G",
            number=1,
            saves=3.0,
            goals_conceded=1.0,
        ),
        # two men called Danilo: one retired at Udinese, one at Juventus later
        _row("2010-2011", "2011-04-03", 5, "Udinese", "Lecce", 71, "Danilo", "D", xg=None, xa=None),
        _row("2024-2025", "2024-12-14", 6, "Juventus", "Venezia", 72, "Danilo", "D", xg=0.17),
        # a career that began before the record had shot locations, with a year away
        _row(
            "2010-2011",
            "2011-05-01",
            7,
            "Palermo",
            "Bari",
            30,
            "Fabrizio Miccoli",
            "F",
            goals=1.0,
            total_shots=3.0,
            xg=None,
            xa=None,
        ),
        _row(
            "2012-2013",
            "2013-02-03",
            8,
            "Palermo",
            "Atalanta",
            30,
            "Fabrizio Miccoli",
            "F",
            goals=1.0,
            total_shots=2.0,
            xg=0.40,
            xa=0.05,
        ),
        _row("2026-2027", "2026-09-14", 9, "Cagliari", "Parma", 44, "M'Bala Nzola", "F", goals=1.0, xg=0.7),
        # 2011-12 is a season the record holds: somebody played in it
        _row("2011-2012", "2012-01-15", 11, "Lecce", "Bari", 99, "Somebody Else", "M", xg=None, xa=None),
    ]
    pd.DataFrame(rows).to_parquet(record / "player_match_stats.parquet")

    tm = tmp_path / "external" / "transfermarkt"
    tm.mkdir(parents=True)

    def squad(season, listed):
        pd.DataFrame(
            [
                {
                    "team": team,
                    "player_name": name,
                    "position": position,
                    "age": age,
                    "contract_until": "2029-06-30",
                    "joined_date": joined,
                    "market_value_eur": value,
                    "nationality": nation,
                }
                for team, name, position, age, joined, value, nation in listed
            ]
        ).to_parquet(tm / f"market_values_{season}.parquet")

    squad(
        "2026_2027",
        [
            ("Inter", "Lautaro Martínez", "Centre-Forward", 29, "2018-07-04", 85e6, "Argentina"),
            ("Inter", "Josep Martínez", "Goalkeeper", 28, "2024-07-09", 10e6, "Spain"),
            # another club's Danilo, years after the Juventus one stopped
            ("Parma", "Danilo", "Left Winger", 19, "2026-07-01", 4e5, "Italy"),
        ],
    )
    squad(
        "2023_2024",
        [
            ("Genoa", "Josep Martínez", "Goalkeeper", 25, "2023-07-01", 8e6, "Spain"),
            ("Fiorentina", "Lucas Martínez Quarta", "Centre-Back", 27, "2020-10-04", 12e6, "Argentina"),
            ("Inter", "Lautaro Martínez", "Centre-Forward", 26, "2018-07-04", 110e6, "Argentina"),
        ],
    )
    squad("2024_2025", [("Juventus", "Danilo", "Centre-Back", 33, "2019-08-07", 3.5e6, "Brazil")])

    def window(season, moves):
        pd.DataFrame(
            [
                {
                    "team": team,
                    "transfer_type": kind,
                    "player_name": name,
                    "position": "",
                    "nationality": nation,
                    "age": age,
                    "from_club": origin,
                    "to_club": team,
                    "market_value_at_transfer": None,
                    "fee_text": text,
                    "fee_eur": fee,
                    "is_loan": False,
                    "window": "summer",
                }
                for team, kind, name, nation, age, origin, text, fee in moves
            ]
        ).to_parquet(tm / f"transfers_{season}.parquet")

    window(
        "2024_2025",
        [
            ("Inter", "in", "Josep Martínez", "Spain", 26, "Genoa CFC", "€14.00M", 14e6),
            ("Genoa", "out", "Josep Martínez", "Spain", 26, "Genoa CFC", "€14.00M", 14e6),
            ("Inter", "in", "Lautaro Martínez", "Argentina", 27, "Somewhere", "End of loan30/06/2024", None),
        ],
    )
    window("2018_2019", [("Inter", "in", "Lautaro Martínez", "Argentina", 20, "Racing Club", "€25.00M", 25e6)])

    (tmp_path / "features").mkdir()
    (tmp_path / "features" / "player_metadata.json").write_text(
        json.dumps(
            {
                "10": {
                    "name": "Lautaro Martínez",
                    "nationality": "Argentina",
                    "date_of_birth": "1997-08-22",
                    "height": 175,
                },
            }
        )
    )

    monkeypatch.setattr(W, "DATA_DIR", tmp_path)
    monkeypatch.setattr(W, "get_current_season", lambda: "2026-2027")
    monkeypatch.setattr(W, "_parquet_cache", {})
    monkeypatch.setattr(H, "DATA_DIR", tmp_path)
    monkeypatch.setattr(H, "_TABLES", {})
    monkeypatch.setattr(H, "_HISTORY", {})
    return W.app.test_client()


def _player(client, team, name, query=""):
    answer = client.get(f"/api/player/{team}/{name}{query}")
    assert answer.status_code == 200
    return answer.get_json()


# --- a Transfermarkt row is his own or nobody's -----------------------------------


def test_a_fee_is_the_players_own_not_his_namesakes(pages):
    lautaro = _player(pages, "Inter", "Lautaro Martínez")["player"]["arrival"]
    assert (lautaro["fee_eur"], lautaro["from_club"], lautaro["season"]) == (25_000_000, "Racing Club", "2018-2019")
    josep = _player(pages, "Inter", "Josep Martínez")["player"]["arrival"]
    assert (josep["fee_eur"], josep["from_club"], josep["season"]) == (14_000_000, "Genoa CFC", "2024-2025")


def test_a_return_from_loan_is_not_an_arrival(pages):
    # 2024-25 lists Lautaro at Inter as "End of loan": his arrival is still 2018
    assert H.arrival_at("Lautaro Martínez", "Inter")["season"] == "2018-2019"


def test_a_value_history_holds_only_his_own_seasons(pages):
    history = _player(pages, "Inter", "Josep Martínez")["market_value_history"]
    assert [(h["season"], h["team"], h["value"]) for h in history] == [
        ("2023-2024", "Genoa", 8_000_000),
        ("2026-2027", "Inter", 10_000_000),
    ]


def test_a_namesake_on_another_clubs_page_is_another_man(pages):
    """The Juventus Danilo last played in 2024-25; Parma's 2026-27 squad lists
    a Danilo. Same words, another club, another man."""
    danilo = _player(pages, "Juventus", "Danilo")
    assert danilo["player"]["market_value_eur"] == 3_500_000
    assert danilo["player"]["market_value_season"] == "2024-2025"
    assert [h["team"] for h in danilo["market_value_history"]] == ["Juventus"]
    # and a contract on a page of seasons ago is history, not his contract
    assert "contract_until" not in danilo["player"]


@pytest.mark.parametrize(
    "player, listed, expected",
    [
        ("Lautaro Martinez", ["Lautaro Martínez", "Josep Martínez"], ["Lautaro Martínez"]),
        ("Goncalo Ramos", ["Gonçalo Matias Ramos"], ["Gonçalo Matias Ramos"]),
        ("Danilo", ["Danilo D'Ambrosio"], []),  # one word names nobody but itself
        ("Danilo", ["Danilo", "Danilo D'Ambrosio"], ["Danilo"]),
        ("Lautaro Martinez", ["Martínez"], []),  # nor does one word name a longer name
        ("Lautaro Martinez", ["Josep Martínez"], []),  # a surname is not a name
        ("", ["Anybody"], []),
    ],
)
def test_with_no_squad_to_check_against_only_the_full_name_counts(player, listed, expected):
    assert H._same_name(player, listed) == expected


def _signing(tmp_path, season, moves):
    """One more transfer page: (club, name, nationality, age, from, fee)."""
    pd.DataFrame(
        [
            {
                "team": team,
                "transfer_type": "in",
                "player_name": name,
                "position": "",
                "nationality": nation,
                "age": age,
                "from_club": origin,
                "to_club": team,
                "market_value_at_transfer": None,
                "fee_text": f"€{fee / 1e6:.2f}M",
                "fee_eur": fee,
                "is_loan": False,
                "window": "summer",
            }
            for team, name, nation, age, origin, fee in moves
        ]
    ).to_parquet(tmp_path / "external" / "transfermarkt" / f"transfers_{season}.parquet")


def _squad_page(tmp_path, season, listed):
    """One more squad page: (club, name, age, value, nationality)."""
    pd.DataFrame(
        [
            {
                "team": team,
                "player_name": name,
                "position": "Centre-Forward",
                "age": age,
                "contract_until": "2029-06-30",
                "joined_date": "2025-01-20",
                "market_value_eur": value,
                "nationality": nation,
            }
            for team, name, age, value, nation in listed
        ]
    ).to_parquet(tmp_path / "external" / "transfermarkt" / f"market_values_{season}.parquet")


def test_an_arrival_is_inside_his_own_time_at_the_club_and_under_his_own_flag(pages, tmp_path):
    """Miccoli played for Palermo to 2012-13. The club's pages are twenty years
    of signings: the same name signed in 2020 is another man, and so is the
    same name under another flag."""
    _squad_page(tmp_path, "2012_2013", [("Palermo", "Fabrizio Miccoli", 33, 2e6, "Italy")])
    _signing(tmp_path, "2007_2008", [("Palermo", "Fabrizio Miccoli", "Italy", 28, "Juventus FC", 4.3e6)])
    _signing(tmp_path, "2009_2010", [("Palermo", "Fabrizio Miccoli", "Brazil", 19, "Santos FC", 9e6)])
    _signing(tmp_path, "2020_2021", [("Palermo", "Fabrizio Miccoli", "Italy", 18, "Lecce U19", 1e6)])
    H._TABLES.clear()
    arrival = _player(pages, "Palermo", "Fabrizio Miccoli")["player"]["arrival"]
    assert (arrival["season"], arrival["fee_eur"], arrival["from_club"]) == ("2007-2008", 4_300_000, "Juventus FC")
    # the bounds are what keeps the other two out: without them the newest row wins
    assert H.arrival_at("Fabrizio Miccoli", "Palermo")["season"] == "2020-2021"
    assert H.arrival_at("Fabrizio Miccoli", "Palermo", through="2012-2013")["season"] == "2009-2010"
    # and the card by name has the same answer as the page
    assert H.get_player_profile("Fabrizio Miccoli")["transfer_fee_eur"] == 4_300_000


def test_two_rows_of_one_page_are_one_man_only_with_one_flag_and_one_age(pages, tmp_path):
    same = pd.DataFrame({"nationality": ["Italy", "Italy"], "age": [24, 25]})
    assert H._one_man(same) is True  # moved in January: on two clubs' pages, a birthday apart
    assert H._one_man(pd.DataFrame({"nationality": ["Italy", "Brazil"], "age": [24, 24]})) is False
    assert H._one_man(pd.DataFrame({"nationality": ["Italy", "Italy"], "age": [19, 31]})) is False
    # on a page: two Marco Rossi at clubs he played for, father and son by their ages
    page = pd.DataFrame(
        {
            "player_name": ["Marco Rossi", "Marco Rossi"],
            "_club": ["Genoa", "Roma"],
            "nationality": ["Italy", "Italy"],
            "age": [19, 31],
            "market_value_eur": [1e6, 5e6],
        }
    )
    assert H._squad_page_row(page, "Marco Rossi", {}, {"Genoa", "Roma"}) is None
    page.loc[1, "age"] = 20
    assert H._squad_page_row(page, "Marco Rossi", {}, {"Genoa", "Roma"})["market_value_eur"] == 1e6
    # and a window that signs two men of one name signs neither of them here
    _signing(
        tmp_path,
        "2022_2023",
        [("Genoa", "Marco Rossi", "Italy", 19, "Youth", 1e6), ("Genoa", "Marco Rossi", "Brazil", 27, "Santos FC", 6e6)],
    )
    H._TABLES.clear()
    assert H.arrival_at("Marco Rossi", "Genoa") is None
    assert H.arrival_at("Marco Rossi", "Genoa", nationality="Brazil")["fee_eur"] == 6_000_000


def test_a_man_who_moved_in_january_has_his_new_clubs_value_fee_and_header(pages, tmp_path):
    record = tmp_path / "external" / "sofascore" / "player_match_stats.parquet"
    rows = pd.read_parquet(record)
    moved = [
        _row("2025-2026", "2025-10-05", 21, "Genoa", "Lecce", 55, "Mover Man", "F", goals=1.0, xg=0.5),
        _row("2025-2026", "2026-02-08", 22, "Roma", "Parma", 55, "Mover Man", "F", goals=2.0, xg=1.1),
        _row("2025-2026", "2026-02-08", 22, "Roma", "Parma", 56, "Team Mate", "M", xg=0.1),
    ]
    pd.DataFrame([*rows.to_dict("records"), *moved]).to_parquet(record)
    # the season's squad page is written at its end: he is on his new club's only
    _squad_page(
        tmp_path, "2025_2026", [("Roma", "Mover Man", 24, 18e6, "Italy"), ("Genoa", "Old Team Mate", 30, 1e6, "Italy")]
    )
    _signing(tmp_path, "2025_2026", [("Roma", "Mover Man", "Italy", 24, "Genoa CFC", 12e6)])
    _signing(tmp_path, "2023_2024", [("Genoa", "Mover Man", "Italy", 22, "Empoli FC", 3e6)])
    W._parquet_cache.clear()
    H._TABLES.clear()
    for club in ("Genoa", "Roma"):  # whichever club's page the link was on
        mover = _player(pages, club, "Mover Man")
        assert mover["player"]["team"] == "Roma"
        assert [c["team"] for c in mover["career_history"]] == ["Roma", "Genoa"]
        assert (mover["player"]["market_value_eur"], mover["player"]["market_value_season"]) == (
            18_000_000,
            "2025-2026",
        )
        arrival = mover["player"]["arrival"]
        assert (arrival["club"], arrival["fee_eur"], arrival["from_club"]) == ("Roma", 12_000_000, "Genoa CFC")
        assert mover["season_stats"]["goals"] == 3 and mover["career"]["matches"] == 2
        assert [(h["season"], h["team"]) for h in mover["market_value_history"]] == [("2025-2026", "Roma")]
    # the header and the way back name the club the payload says he is at, not the club the link was on
    page = TEMPLATE.read_text()
    assert "${N.esc(p.team)}</a>" in page and "N.url.club(p.team)" in page


def test_the_seasons_are_the_folders_not_a_list_in_the_code(pages, tmp_path):
    tm = tmp_path / "external" / "transfermarkt"
    (tm / "market_values_2031_2032.parquet").write_bytes(b"")
    (tm / "market_values_2026_2027_backup.parquet").write_bytes(b"")
    seasons = [season for season, _ in H.transfermarkt_files("market_values")]
    assert seasons[0] == "2031-2032"  # a season nobody typed in
    assert seasons.count("2026-2027") == 1  # the backup is not a season
    assert H.record_seasons()[-1] == "2026-2027"


# --- the record's numbers, a man's own ---------------------------------------------


def test_the_season_and_the_career_are_added_up_from_the_record(pages):
    lautaro = _player(pages, "Inter", "Lautaro Martínez")
    season = lautaro["season_stats"]
    assert (season["season"], season["matches"], season["starts"], season["minutes"]) == ("2026-2027", 2, 1, 120)
    assert (season["goals"], season["assists"], season["total_shots"], season["xg"]) == (2, 1, 9, 2.41)
    assert season["xg_per_90"] == round(2.41 * 90 / 120, 2)
    career = lautaro["career"]
    # 0 for everybody while a profile file with no such key was read with a default
    assert (career["matches"], career["goals"], career["assists"]) == (3, 3, 1)
    assert (career["first_season"], career["last_season"]) == ("2025-2026", "2026-2027")
    assert lautaro["player"]["age"] is not None and lautaro["player"]["height"] == 175


def test_a_career_follows_the_man_across_clubs(pages):
    josep = _player(pages, "Inter", "Josep Martínez")
    assert josep["player"]["is_gk"] is True
    assert [(club["team"], club["total_matches"]) for club in josep["career_history"]] == [("Inter", 1), ("Genoa", 1)]
    assert (josep["career"]["matches"], josep["career"]["saves"], josep["career"]["goals_conceded"]) == (2, 8, 1)
    assert josep["career"]["clean_sheets"] == 1
    assert josep["career_history"][1]["by_season"][0]["saves"] == 5
    # 2024-25 and 2025-26 are in the record's span and he has no row in them
    assert [(gap["first_season"], gap["last_season"]) for gap in josep["career_gaps"]] == [("2024-2025", "2025-2026")]


def test_two_men_with_one_name_keep_their_own_clubs(pages):
    assert [club["team"] for club in _player(pages, "Juventus", "Danilo")["career_history"]] == ["Juventus"]
    assert [club["team"] for club in _player(pages, "Udinese", "Danilo")["career_history"]] == ["Udinese"]
    # by name alone it is the one who played most recently, with his clubs only
    assert [club["team"] for club in H.build_player_history()["Danilo"]] == ["Juventus"]


def test_a_stat_the_record_does_not_hold_is_none_not_zero(pages):
    miccoli = _player(pages, "Palermo", "Fabrizio Miccoli")
    oldest = miccoli["match_log"][-1]
    assert oldest["date"] == "2011-05-01" and oldest["xg"] is None and oldest["saves"] is None
    assert oldest["goals"] == 1 and oldest["total_shots"] == 3
    career = miccoli["career"]
    assert (career["matches"], career["xg_matches"], career["xg"]) == (2, 1, 0.4)
    # the rate divides by the minutes that have an xG, not by all of them
    assert career["xg_per_90"] == 0.4 and career["goals_per_90"] == 1.0
    assert "saves" not in career  # an outfield player has no keeper totals
    assert [(gap["first_season"], gap["last_season"]) for gap in miccoli["career_gaps"]] == [("2011-2012", "2011-2012")]


def test_no_number_without_a_source_is_in_the_payload_or_on_the_page(pages):
    lautaro = _player(pages, "Inter", "Lautaro Martínez")
    blocks = [
        lautaro["season_stats"],
        lautaro["career"],
        lautaro["match_log"][0],
        lautaro["career_history"][0]["by_season"][0],
    ]
    for block in blocks:
        for key in block:
            assert not any(word in key for word in UNSOURCED), key
    page = TEMPLATE.read_text()
    for word in UNSOURCED:
        assert word not in page, word


def test_a_seasons_log_is_that_season_at_that_club(pages):
    log = _player(pages, "Inter", "Lautaro Martínez", "?season=2025-2026&club=Inter")["match_log"]
    assert [entry["date"] for entry in log] == ["2026-05-10"]


def test_the_page_says_why_it_is_empty(pages, tmp_path):
    nobody = _player(pages, "Inter", "Nobody Here")
    assert nobody["record"] == "no_player" and nobody["match_log"] == [] and nobody["season_stats"] == {}
    # a bare surname two squad members carry names neither of them
    assert _player(pages, "Inter", "Martinez")["record"] == "no_player"
    (tmp_path / "external" / "sofascore" / "player_match_stats.parquet").unlink()
    W._parquet_cache.clear()
    assert _player(pages, "Inter", "Lautaro Martínez")["record"] == "unreadable"
    page = TEMPLATE.read_text()
    assert "d.record === 'unreadable'" in page and "The match record holds no player called" in page


def test_a_name_with_an_apostrophe_reaches_the_api(pages):
    assert _player(pages, "Cagliari", "M'Bala Nzola")["record"] == "ok"
    html = pages.get("/league/Cagliari/M'Bala Nzola").get_data(as_text=True)
    # the script holds the name as a JSON string, not as HTML text (&#39;)
    assert 'PNAME = "M\\u0027Bala Nzola";' in html
    assert '&#39;Bala Nzola";' not in html


# --- the Telegram card ---------------------------------------------------------------


def test_the_telegram_card_marks_his_latest_club_and_his_own_fee(pages):
    from scripts.pipeline.telegram_bot import _handle_player_lookup

    card = _handle_player_lookup("Josep Mart")
    assert "Fee: €14.0M" in card
    lines = [line.strip() for line in card.splitlines() if "<b>Inter</b>" in line or "<b>Genoa</b>" in line]
    assert lines[0].startswith("▶️ <b>Inter</b>") and lines[1].startswith("▪️ <b>Genoa</b>")


def test_the_telegram_card_dates_a_value_that_is_not_this_seasons(pages):
    from scripts.pipeline.telegram_bot import _handle_player_lookup

    # the Juventus Danilo is on no page after 2024-25: his value is that season's
    assert "Value: €3.5M (2024-2025)" in _handle_player_lookup("Danilo")
    current = _handle_player_lookup("Lautaro")
    assert "Value: €85.0M" in current and "(2026-2027)" not in current


def test_the_telegram_card_finds_a_squad_player_the_record_has_no_match_for(pages, tmp_path):
    from scripts.pipeline.telegram_bot import _handle_player_lookup

    _squad_page(tmp_path, "2026_2027", [("Atalanta", "New Signing", 19, 4e5, "Italy")])
    _squad_page(tmp_path, "2025_2026", [("Lecce", "Left Last Summer", 30, 2e6, "Italy")])
    _squad_page(tmp_path, "2019_2020", [("Lecce", "Long Gone", 30, 2e6, "Italy")])
    H._TABLES.clear()
    card = _handle_player_lookup("new signing")
    assert "<b>New Signing</b>" in card and "<b>Atalanta</b>" in card and "Value: €400K" in card
    assert "<b>Left Last Summer</b>" in _handle_player_lookup("left last")  # the page before is read too
    assert _handle_player_lookup("long gone").startswith("No player found")  # the two newest, not all of them
