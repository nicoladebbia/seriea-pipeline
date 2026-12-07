"""The squads page says about salaries what the salary file on disk says.

Found 2026-12-06: the page's note read "~79% of players show a wage; the
remaining ~21% are marked no wage data", a July measurement typed into the
template. No salary file was on disk (the source answers 403 from this
machine), so all 578 rows said "no wage data" under a note that said four in
five carry one. The count is the payload's now (`salaries.with_wage` of
`salaries.players`), the note is drawn from it, and with no file the page says
so once and no row carries a wage line.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import web.app as W
from tests.test_page_scripts_parse import _function_source, _inline_scripts

NODE = shutil.which("node")
SEASON = "2026-2027"


@pytest.fixture
def squads(monkeypatch, tmp_path):
    """Three Inter players and one of Milan's on a Transfermarkt page under tmp;
    one of them listed with no market value."""
    folder = tmp_path / "external" / "transfermarkt"
    folder.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "team": "Inter",
                "player_name": "Yann Bisseck",
                "position": "Centre-Back",
                "age": 26,
                "market_value_eur": 40_000_000.0,
                "nationality": "Germany",
                "contract_until": "2029-06-30",
            },
            {
                "team": "Inter",
                "player_name": "Lautaro Martínez",
                "position": "Centre-Forward",
                "age": 29,
                "market_value_eur": 85_000_000.0,
                "nationality": "Argentina",
                "contract_until": "2029-06-30",
            },
            {
                "team": "Inter",
                "player_name": "Josep Martínez",
                "position": "Goalkeeper",
                "age": 28,
                "market_value_eur": None,
                "nationality": "Spain",
                "contract_until": None,
            },
            {
                "team": "Milan",
                "player_name": "Mike Maignan",
                "position": "Goalkeeper",
                "age": 31,
                "market_value_eur": 25_000_000.0,
                "nationality": "France",
                "contract_until": "2027-06-30",
            },
        ]
    ).to_parquet(folder / "market_values_2026_2027.parquet")
    monkeypatch.setattr("config.settings.DATA_DIR", tmp_path)
    return folder


def _payload() -> dict:
    with W.app.test_client() as client:
        return client.get(f"/api/rosters?season={SEASON}").get_json()


def _players(payload: dict) -> dict[str, dict]:
    return {player["name"]: player for club in payload["clubs"] for player in club["players"]}


def _salary_file(folder, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_parquet(folder / "salaries_2026_2027.parquet")


def _wage(team: str, name: str, annual: float | None) -> dict:
    return {
        "team": team,
        "player_name": name,
        "annual_gross_eur": annual,
        "monthly_gross_eur": None if annual is None else annual / 12,
        "weekly_gross_eur": None if annual is None else annual / 52,
        "verified": True,
        "years_remaining": 2,
        "contract_expiration": "2028-06-30",
    }


def test_with_no_salary_file_the_payload_says_so_and_nobody_has_a_wage(squads):
    payload = _payload()
    assert payload["salaries"] == {"state": "no_file", "as_of": None, "players": 4, "with_wage": 0}
    assert all(player["salary"] is None and not player["top_earner"] for player in _players(payload).values())


def test_the_count_of_players_with_a_wage_is_the_joins_own(squads):
    """Two reached (one by his full name, one under the longer name the salary
    source writes), one whose surname two rows share and nobody settles, and one
    the source lists with no figure."""
    _salary_file(
        squads,
        [
            _wage("Inter", "Yann Aurel Bisseck", 3_000_000.0),
            _wage("Inter", "Lautaro Martínez", 9_000_000.0),
            _wage("Milan", "Mike Maignan", None),
        ],
    )
    payload = _payload()
    salaries = payload["salaries"]
    assert (salaries["state"], salaries["with_wage"], salaries["players"]) == ("ok", 2, 4)
    assert salaries["as_of"] and salaries["as_of"].endswith("+00:00")
    players = _players(payload)
    assert players["Yann Bisseck"]["salary"]["annual"] == 3_000_000
    assert players["Lautaro Martínez"]["salary"]["annual"] == 9_000_000 and players["Lautaro Martínez"]["top_earner"]
    # the keeper who shares the forward's surname gets nobody's wage
    assert players["Josep Martínez"]["salary"] is None
    assert players["Mike Maignan"]["salary"] is None


def test_a_salary_file_that_cannot_be_used_is_not_a_squad_with_no_wages(squads):
    (squads / "salaries_2026_2027.parquet").write_bytes(b"not a parquet file")
    damaged = _payload()["salaries"]
    assert damaged["state"] == "unreadable" and damaged["with_wage"] == 0 and damaged["why"]

    pd.DataFrame([{"team": "Inter", "player_name": "Lautaro Martínez"}]).to_parquet(
        squads / "salaries_2026_2027.parquet"
    )
    short = _payload()
    assert short["salaries"]["state"] == "unreadable" and "annual_gross_eur" in short["salaries"]["why"]
    assert len(_players(short)) == 4, "the squads are still served"


def test_a_wage_that_is_not_a_number_does_not_take_the_page_down(squads):
    """The row loop did `int(annual)` on whatever the file held: a salary file
    with its wages as text ("4.5M") answered 500 for the whole Squads page."""
    _salary_file(squads, [{**_wage("Inter", "Lautaro Martínez", None), "annual_gross_eur": "9M"}])
    as_text = _payload()
    assert as_text["salaries"]["state"] == "unreadable" and as_text["salaries"]["why"] == "annual_gross_eur is not a number"
    assert len(_players(as_text)) == 4 and as_text["salaries"]["with_wage"] == 0

    # a numeric wage beside a side column that is text or out of range: the wage is served, the cell is blank
    _salary_file(squads, [
        {**_wage("Inter", "Lautaro Martínez", 9_000_000.0), "monthly_gross_eur": "n/a", "years_remaining": float("inf")},
        {**_wage("Inter", "Yann Bisseck", float("inf")), "monthly_gross_eur": "n/a"},
    ])
    mixed = _payload()
    assert mixed["salaries"]["state"] == "ok" and mixed["salaries"]["with_wage"] == 1
    wage = _players(mixed)["Lautaro Martínez"]["salary"]
    assert (wage["annual"], wage["monthly"], wage["years"]) == (9_000_000, None, None)
    assert _players(mixed)["Yann Bisseck"]["salary"] is None


def test_a_player_listed_with_no_market_value_has_none_rather_than_zero(squads):
    payload = _payload()
    players = _players(payload)
    assert players["Josep Martínez"]["val"] is None
    assert players["Lautaro Martínez"]["val"] == 85_000_000.0
    inter = next(club for club in payload["clubs"] if club["team"] == "Inter")
    assert inter["total_value"] == 125_000_000.0
    # the valued keeper is not sorted below the unvalued one's zero: one keeper each club here
    assert [player["pg"] for player in inter["players"]] == ["GK", "DEF", "ATT"]


def test_the_page_types_no_share_of_players_and_no_season():
    with W.app.test_client() as client:
        html = client.get("/rosters").get_data(as_text=True)
    assert "79%" not in html and "21%" not in html
    source = (Path(W.app.root_path) / "templates" / "rosters.html").read_text()
    # "2026-27" is a season; "2028-06-30" (a contract date in a comment) is not
    assert not re.search(r"20\d\d-\d\d(?![-\d])", source), (
        "the season on the page is the one being played, not a typed one"
    )
    from config.settings import transfer_season

    season = transfer_season()
    assert f"Serie A Squads {season[:4]}-{season[-2:]}" in html


def _note(html: str, salaries: dict | None, tmp_path) -> str:
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    program = "\n".join(
        [
            "const document = { createElement: () => { let text = ''; return {",
            "  set textContent(v) { text = String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;'); },",
            "  get innerHTML() { return text; } }; } };",
            _function_source(script, "esc"),
            _function_source(script, "salaryNote"),
            f"process.stdout.write(salaryNote({json.dumps(salaries)}));",
        ]
    )
    path = tmp_path / "salary_note.js"
    path.write_text(program)
    assert NODE is not None
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    return run.stdout


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_salary_note_is_drawn_from_the_payloads_count(squads, tmp_path):
    with W.app.test_client() as client:
        html = client.get("/rosters").get_data(as_text=True)

    nothing = _note(html, _payload()["salaries"], tmp_path)
    assert "none shown" in nothing and "No salary file is on disk" in nothing
    assert "show a wage" not in nothing and "%" not in nothing

    _salary_file(squads, [_wage("Inter", "Lautaro Martínez", 9_000_000.0)])
    counted = _note(html, _payload()["salaries"], tmp_path)
    assert "<b>1 of 4</b> players show a wage" in counted and "taken " in counted

    (squads / "salaries_2026_2027.parquet").write_bytes(b"not a parquet file")
    unusable = _note(html, _payload()["salaries"], tmp_path)
    assert "cannot be used" in unusable and "the file is damaged" in unusable and "show a wage" not in unusable

    # a payload of before the key existed draws nothing it cannot count
    assert "none shown" in _note(html, None, tmp_path)


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_no_row_says_no_wage_data_when_no_salary_file_is_on_disk(squads, tmp_path):
    """The row's wage line is drawn only while the payload holds a salary file:
    578 rows of "no wage data" said nothing a line above the list does not."""
    with W.app.test_client() as client:
        html = client.get("/rosters").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    render = _function_source(script, "render")
    assert "wagesShown" in render and 'sal.state === "ok"' in render
    branch = render[render.index("} else if (wagesShown) {") :]
    assert branch.index("no wage data") < branch.index('wage = "";')
