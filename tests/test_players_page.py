"""The Players page shows numbers that have a source.

After the 2026-12 rebuild six of the table's columns were dashes on every row:
the match rating (Sofascore), shots / shot accuracy / SCA90 / pass % (FBref)
and the market value (a metadata file nothing writes any more), plus "Avg Rtg"
and "Squad Val" on every team card. The record holds shots, shots on target,
xG and xA for every player-match, and Transfermarkt's squad pages hold the
values; the page reads those.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import web.app as W

TEMPLATE = Path(W.__file__).parent / "templates" / "league_club.html"  # the squad lives on the club page


# --- the squad-page join -------------------------------------------------------

INTER = ["Lautaro Martínez", "Josep Martínez", "Marcus Thuram", "Nicolò Barella"]


@pytest.mark.parametrize(
    "player, listed, teammates, expected",
    [
        # the price matcher's own rules still come first
        ("Marcus Thuram", INTER, INTER, "Marcus Thuram"),
        ("Lautaro Martinez", INTER, INTER, "Lautaro Martínez"),
        # the spellings the two sources really differ by (the eight regulars with no value)
        ("Enrico Del Prato", ["Enrico Delprato", "Mateo Pellegrino"], ["Enrico Del Prato"], "Enrico Delprato"),
        ("Kialonda Gaspar", ["Gaspar", "Lameck Banda"], ["Kialonda Gaspar"], "Gaspar"),
        ("Manga Foe Ondoa", ["Foe Ondoa", "Dany Mota"], ["Manga Foe Ondoa"], "Foe Ondoa"),
        ("Konan N’Dri", ["Konan N'Dri", "Lameck Banda"], ["Konan N’Dri"], "Konan N'Dri"),
        ("Tasos Douvikas", ["Anastasios Douvikas", "Nico Paz"], ["Tasos Douvikas", "Nico Paz"], "Anastasios Douvikas"),
        ("Enrique Perez", ["Kike Pérez", "Gianluca Busio"], ["Enrique Perez"], "Kike Pérez"),
    ],
)
def test_a_player_is_found_on_his_clubs_squad_page(player, listed, teammates, expected):
    assert W._squad_listing_for(player, listed, teammates) == expected


def test_a_surname_two_men_carry_names_nobody():
    """A wrong man's value is worse than none."""
    # two Martínez on the squad page, a third first name in the record
    assert W._squad_listing_for("Pepo Martinez", INTER, ["Pepo Martinez"]) is None
    # one on the squad page, two in the record's squad
    assert W._squad_listing_for("Rafa Thuram", ["Marcus Thuram"], ["Rafa Thuram", "Kiki Thuram"]) is None
    # a one-word listing two squad members could be: the short-form rule asks the squad too
    two_martinez = ["Lautaro Martinez", "Josep Martinez"]
    assert W._squad_listing_for("Lautaro Martinez", ["Martinez"], two_martinez) is None
    assert W._squad_listing_for("Josep Martinez", ["Martinez"], two_martinez) is None
    assert W._squad_listing_for("Lautaro Martinez", ["Martinez"], ["Lautaro Martinez", "Marcus Thuram"]) == "Martinez"
    # not on the squad page at all
    assert W._squad_listing_for("Joao Victor", ["João Mário", "Moise Kean"], ["Joao Victor"]) is None
    assert W._squad_listing_for("", INTER, INTER) is None


# --- the season totals ---------------------------------------------------------


def test_a_stat_nobody_measured_is_blank_not_zero():
    rows = pd.DataFrame({"total_shots": [2, 3, None], "xg": [0.31, None, 0.2], "saves": [None, None, None]})
    assert W._season_sum(rows, "total_shots", digits=None) == 5
    assert W._season_sum(rows, "xg", digits=2) == 0.51
    assert W._season_sum(rows, "saves", digits=None) is None       # the column is there, no value for him
    assert W._season_sum(rows, "rating", digits=2) is None         # the record has no such column


# --- the endpoint --------------------------------------------------------------


@pytest.fixture
def players(monkeypatch, tmp_path):
    record = tmp_path / "external" / "sofascore"
    record.mkdir(parents=True)
    rows = []
    for match, (shots, on_target, xg, xa, goals) in enumerate([(4, 2, 0.61, 0.10, 1), (3, 1, 0.42, 0.05, 0)]):
        rows.append({
            "season": "2026-2027", "match_id": f"m{match}", "team": "Parma", "player_id": 7, "player_name": "Enrico Del Prato",
            "position": "D", "shirt_number": 15, "is_starter": True, "minutes": 90, "goals": goals, "assists": 0,
            "total_shots": shots, "shots_on_target": on_target, "xg": xg, "xa": xa,
        })
    rows.append({
        "season": "2026-2027", "match_id": "m0", "team": "Parma", "player_id": 9, "player_name": "Nobody Listed",
        "position": "M", "shirt_number": 44, "is_starter": False, "minutes": 12, "goals": 0, "assists": 0,
        "total_shots": 0, "shots_on_target": 0, "xg": 0.0, "xa": 0.0,
    })
    rows.append({  # last season's row of the same man is not this season's total
        "season": "2025-2026", "match_id": "old", "team": "Parma", "player_id": 7, "player_name": "Enrico Del Prato",
        "position": "D", "shirt_number": 15, "is_starter": True, "minutes": 90, "goals": 5, "assists": 5,
        "total_shots": 50, "shots_on_target": 50, "xg": 9.0, "xa": 9.0,
    })
    pd.DataFrame(rows).to_parquet(record / "player_match_stats.parquet", index=False)
    squads = tmp_path / "external" / "transfermarkt"
    squads.mkdir(parents=True)
    pd.DataFrame({
        "team": ["Parma", "Parma", "Parma"], "player_name": ["Enrico Delprato", "Mateo Pellegrino", "Unvalued Youth"],
        "market_value_eur": [6_000_000.0, 12_000_000.0, None],
    }).to_parquet(squads / "market_values_2026_2027.parquet", index=False)
    (tmp_path / "features").mkdir()
    (tmp_path / "features" / "player_metadata.json").write_text(json.dumps({"7": {"nationality": "Italy", "height": 187}}))
    monkeypatch.setattr(W, "DATA_DIR", tmp_path)
    monkeypatch.setattr(W, "get_current_season", lambda: "2026-2027")
    with W.app.test_client() as client:
        payload = client.get("/api/players").get_json()
    (team,) = [t for t in payload["teams"] if t["team"] == "Parma"]
    return {p["name"]: p for p in team["players"]}


def test_every_number_on_a_row_is_this_seasons_from_the_record(players):
    row = players["Enrico Del Prato"]
    assert (row["matches"], row["starts"], row["minutes"], row["goals"]) == (2, 2, 180, 1)
    assert (row["shots"], row["shots_on_target"], row["xg"], row["xa"]) == (7, 3, 1.03, 0.15)
    assert row["market_value"] == 6_000_000.0          # joined through "Delprato"
    assert row["nationality"] == "Italy" and row["height"] == 187


def test_a_player_the_squad_page_does_not_list_has_no_value(players):
    assert players["Nobody Listed"]["market_value"] is None
    assert players["Nobody Listed"]["shots"] == 0      # measured, and it was zero


def test_the_page_has_no_column_without_a_source(players):
    for row in players.values():
        assert "rating" not in row and "fbref" not in row
    # no page of the app draws a column the record does not hold
    for template in sorted((TEMPLATE.parent).glob("*.html")):
        page = template.read_text()
        for dead in ("fbref", "p.rating", "Rtg", "SCA90", "Pass%", "ratingTrend"):
            assert dead not in page, f"{template.name} still renders {dead!r}"
