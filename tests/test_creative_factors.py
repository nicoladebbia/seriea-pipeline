"""A club is promoted because the record says so, in every season.

`features/creative_factors.py` read who was promoted from a table typed by
hand, one line per season (`config.leagues.PROMOTED_TEAMS`, 2017-18 to
2026-27). A season nobody had typed was an empty set: every promoted club read
as an ordinary one (`home_is_promoted` 0), in silence, and the seasons before
the table started read the same way (2005-06 to 2016-17: 0 on every row). The
five-substitution flag beside it was a set of seasons that ended at 2026-27.

O/U 1.5 reads `home_is_promoted` and O/U 2.5 `home_previously_in_league`, so
the first row served in a season after the last typed one would have been a row
its model was never trained on.

Measured before the table was deleted (2026-12-06): for each of its ten
seasons the match record names the same three clubs.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.creative_factors import add_creative_factors

ROOT = Path(__file__).resolve().parent.parent
PROMOTED_COLUMNS = [
    "home_is_promoted",
    "away_is_promoted",
    "promoted_derby",
    "promoted_vs_established",
    "home_seasons_since_topflight",
    "away_seasons_since_topflight",
    "home_previously_in_league",
    "away_previously_in_league",
]

# What the hand-typed table held when it was deleted: the reference the record
# is checked against, not an input of anything.
TYPED_UNTIL_2026 = {
    "2017-2018": {"Benevento", "SPAL", "Verona"},
    "2018-2019": {"Parma", "Empoli", "Frosinone"},
    "2019-2020": {"Brescia", "Lecce", "Verona"},
    "2020-2021": {"Benevento", "Crotone", "Spezia"},
    "2021-2022": {"Empoli", "Salernitana", "Venezia"},
    "2022-2023": {"Cremonese", "Lecce", "Monza"},
    "2023-2024": {"Cagliari", "Frosinone", "Genoa"},
    "2024-2025": {"Como", "Parma", "Venezia"},
    "2025-2026": {"Sassuolo", "Pisa", "Cremonese"},
    "2026-2027": {"Frosinone", "Monza", "Venezia"},
}


def _season(season: str, clubs: list[str], *, played: bool = True) -> list[dict]:
    """One round of a season: every club at home once, against the next one."""
    year = int(season[:4])
    rows = []
    for i, home in enumerate(clubs):
        away = clubs[(i + 1) % len(clubs)]
        rows.append(
            {
                "match_date": f"{year}-09-{i + 1:02d}",
                "season": season,
                "league": "serie_a",
                "home_team": home,
                "away_team": away,
                "home_score": 1.0 if played else np.nan,
                "away_score": 0.0 if played else np.nan,
            }
        )
    return rows


def _built(*seasons: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame([row for season in seasons for row in season])
    return add_creative_factors(frame)


def _of(df: pd.DataFrame, season: str, home: str) -> pd.Series:
    rows = df[(df["season"] == season) & (df["home_team"] == home)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_a_club_new_to_the_league_is_promoted_and_one_that_stayed_is_not():
    df = _built(
        _season("2017-2018", ["Inter", "Milan", "Roma", "Crotone"]),
        _season("2018-2019", ["Inter", "Milan", "Roma", "Parma"]),
    )
    parma = _of(df, "2018-2019", "Parma")  # Parma v Inter
    assert parma["home_is_promoted"] == 1
    assert parma["away_is_promoted"] == 0
    assert parma["promoted_vs_established"] == 1
    assert parma["promoted_derby"] == 0

    roma = _of(df, "2018-2019", "Roma")  # Roma v Parma
    assert roma["home_is_promoted"] == 0
    assert roma["away_is_promoted"] == 1

    inter = _of(df, "2018-2019", "Inter")  # Inter v Milan
    assert inter["home_is_promoted"] == 0
    assert inter["away_is_promoted"] == 0
    assert inter["promoted_vs_established"] == 0


def test_a_season_nobody_typed_still_knows_its_promoted_clubs():
    """The typed table held no line for it: every club read as an old one."""
    df = _built(
        _season("2030-2031", ["Inter", "Milan", "Roma", "Lazio"]),
        _season("2031-2032", ["Inter", "Milan", "Bari", "Palermo"]),
    )
    bari = _of(df, "2031-2032", "Bari")  # Bari v Palermo
    assert bari["home_is_promoted"] == 1
    assert bari["away_is_promoted"] == 1
    assert bari["promoted_derby"] == 1
    assert bari["promoted_vs_established"] == 0


def test_the_first_season_of_the_frame_is_blank_not_zero():
    """Nothing in the frame says who was in the league the season before it: a
    0 there is a statement nobody measured."""
    df = _built(
        _season("2005-2006", ["Inter", "Milan", "Roma", "Treviso"]),
        _season("2006-2007", ["Inter", "Milan", "Roma", "Torino"]),
    )
    first = df[df["season"] == "2005-2006"]
    for column in PROMOTED_COLUMNS:
        assert first[column].isna().all(), column
    later = df[df["season"] == "2006-2007"]
    for column in PROMOTED_COLUMNS:
        assert later[column].notna().all(), column


def test_a_season_whose_previous_one_is_missing_from_the_frame_is_blank():
    df = _built(
        _season("2030-2031", ["Inter", "Milan", "Roma", "Lazio"]),
        _season("2032-2033", ["Inter", "Milan", "Roma", "Bari"]),
    )
    gap = df[df["season"] == "2032-2033"]
    for column in PROMOTED_COLUMNS:
        assert gap[column].isna().all(), column


def test_a_fixture_is_served_what_its_played_row_is_trained_on():
    """The row of a match still to play carries no score; who was promoted does
    not wait for one."""
    last = _season("2030-2031", ["Inter", "Milan", "Roma", "Lazio"])
    this = ["Inter", "Milan", "Roma", "Bari"]
    served = _built(last, _season("2031-2032", this, played=False))
    trained = _built(last, _season("2031-2032", this, played=True))
    for column in PROMOTED_COLUMNS:
        left = served.loc[served["season"] == "2031-2032", column].tolist()
        right = trained.loc[trained["season"] == "2031-2032", column].tolist()
        assert left == right, column
    assert _of(served, "2031-2032", "Bari")["home_is_promoted"] == 1


def test_how_long_a_promoted_club_was_away_is_counted_in_seasons():
    df = _built(
        _season("2028-2029", ["Inter", "Milan", "Roma", "Bari"]),
        _season("2029-2030", ["Inter", "Milan", "Roma", "Lazio"]),
        _season("2030-2031", ["Inter", "Milan", "Roma", "Lazio"]),
        _season("2031-2032", ["Inter", "Milan", "Bari", "Palermo"]),
    )
    bari = _of(df, "2031-2032", "Bari")  # Bari v Palermo
    assert bari["home_seasons_since_topflight"] == 2  # away for 2029-30 and 2030-31
    assert bari["home_previously_in_league"] == 1
    # Palermo is in none of the three seasons the frame holds before this one:
    # "at least three", never the ten the old code wrote for any club it had
    # not seen, whatever the frame could know.
    assert bari["away_seasons_since_topflight"] == 3
    assert bari["away_previously_in_league"] == 0
    inter = _of(df, "2031-2032", "Inter")
    assert inter["home_seasons_since_topflight"] == 0
    assert inter["home_previously_in_league"] == 0


def test_the_promoted_columns_keep_their_place_in_the_frame():
    """Of two equal columns the build keeps the earlier one, so the order of a
    frame's columns decides which name a model is trained on. The first version
    of the derivation swapped two of these."""
    df = _built(
        _season("2030-2031", ["Inter", "Milan", "Roma", "Lazio"]),
        _season("2031-2032", ["Inter", "Milan", "Roma", "Bari"]),
    )
    assert [column for column in df.columns if column in PROMOTED_COLUMNS] == PROMOTED_COLUMNS


def test_five_substitutions_are_the_rule_in_every_season_from_2020_21():
    """It was a set of seasons that ended at 2026-27: the flag would have gone
    back to 0 in the first season after it."""
    df = _built(
        _season("2019-2020", ["Inter", "Milan"]),
        _season("2020-2021", ["Inter", "Milan"]),
        _season("2031-2032", ["Inter", "Milan"]),
    )
    by_season = df.groupby("season")["five_sub_era"].agg(["min", "max"])
    assert by_season.loc["2019-2020"].tolist() == [0, 0]
    assert by_season.loc["2020-2021"].tolist() == [1, 1]
    assert by_season.loc["2031-2032"].tolist() == [1, 1]


def test_the_record_names_the_clubs_the_table_was_typed_with():
    """The live record against the ten seasons somebody typed by hand."""
    path = ROOT / "data" / "parsed" / "matches.parquet"
    if not path.exists():
        pytest.skip("no match record on this machine")
    matches = pd.read_parquet(path, columns=["match_date", "season", "league", "home_team", "away_team"])
    df = add_creative_factors(matches[matches["league"] == "serie_a"])
    for season, typed in TYPED_UNTIL_2026.items():
        rows = df[df["season"] == season]
        derived = set(rows.loc[rows["home_is_promoted"] == 1, "home_team"]) | set(
            rows.loc[rows["away_is_promoted"] == 1, "away_team"]
        )
        assert derived == typed, season


SEASON = re.compile(r"20\d\d-20\d\d")


def _season_tables(path: Path) -> list[str]:
    """Dicts keyed on a season and collections of two or more seasons."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Dict):
            literals = [k for k in node.keys if isinstance(k, ast.Constant)]
        elif isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            literals = [e for e in node.elts if isinstance(e, ast.Constant)]
        else:
            continue
        seasons = [c.value for c in literals if isinstance(c.value, str) and SEASON.fullmatch(c.value)]
        is_table = isinstance(node, ast.Dict) and seasons
        if is_table or len(seasons) >= 2:
            found.append(f"{path.relative_to(ROOT)}:{node.lineno} {seasons[:3]}")
    return found


def test_no_feature_is_read_from_a_table_of_seasons():
    """A value typed per season is right until the season nobody typed, and
    then it is a 0 or a blank on every row, served to a model trained on the
    typed ones. One season as a threshold (VAR from 2017-18) is a fact; a
    table of them is a list somebody has to remember."""
    modules = sorted((ROOT / "features").glob("*.py")) + [ROOT / "config" / "leagues.py"]
    assert len(modules) > 20
    found = [line for module in modules for line in _season_tables(module)]
    assert found == [], "a table of seasons in the feature code:\n  " + "\n  ".join(found)
