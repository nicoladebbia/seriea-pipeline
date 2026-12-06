"""Who makes more corners / fouls / shots on target: measured, or not shown.

``scripts/prediction/comparative_markets.py`` prices a match on the matches
dated before its day, scores that same row walk-forward against the base rate
and writes a gate file; ``/api/projections`` shows a stat only while its gate
passes. Until 2026-12-06 the module read "validated" settings from a config
file written in June on a record that no longer exists, and the page carried
five more things nobody had scored on what it showed (see the module and
``web/app.py::api_projections``).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import web.app as W
from scripts.prediction import comparative_markets as cm
from tests.test_page_scripts_parse import _inline_scripts

NODE = shutil.which("node")
CLUBS = [f"Club {i:02d}" for i in range(20)]


def _record(seasons: int = 3, seed: int = 7) -> pd.DataFrame:
    """A league of twenty clubs playing each other home and away. Corners
    follow the club (club 0 wins many, club 19 few); yellow cards are the same
    coin for everybody; fouls are not in the table at all."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(seasons):
        season = f"{2021 + s}-{2022 + s}"
        day = pd.Timestamp(f"{2021 + s}-08-20")
        pairs = [(h, a) for h in range(20) for a in range(20) if h != a]
        rng.shuffle(pairs)
        for n, (h, a) in enumerate(pairs):
            rows.append(
                {
                    "match_date": day + pd.Timedelta(n // 10, "D"),
                    "season": season,
                    "home_team": CLUBS[h],
                    "away_team": CLUBS[a],
                    "home_score": 1.0,
                    "away_score": 1.0,
                    "home_corners": float(rng.poisson(8.5 - 0.35 * h)),
                    "away_corners": float(rng.poisson(8.5 - 0.35 * a)),
                    "home_yellow_cards": float(rng.poisson(2.0)),
                    "away_yellow_cards": float(rng.poisson(2.0)),
                }
            )
    return pd.DataFrame(rows).sort_values("match_date", kind="stable").reset_index(drop=True)


@pytest.fixture(scope="module")
def record() -> pd.DataFrame:
    return _record()


# ---------------------------------------------------------------------------
# the row
# ---------------------------------------------------------------------------


def test_a_match_is_priced_on_the_matches_dated_before_its_day(record):
    """The old version priced a played fixture with its own match among each
    side's "last ten". A result of the day, or of a later one, moves nothing."""
    day = record["match_date"].iloc[600].normalize()
    before = record[record["match_date"] < day]
    row = record[record["match_date"].dt.normalize() == day].iloc[0]
    priced = cm.price(row.home_team, row.away_team, day, matches=before)
    assert priced["corners"]["home_more"] > 0
    assert cm.price(row.home_team, row.away_team, day, matches=record) == priced
    absurd = record.copy()
    absurd.loc[absurd["match_date"] >= day, ["home_corners", "away_corners"]] = [40.0, 0.0]
    assert cm.price(row.home_team, row.away_team, day, matches=absurd) == priced


def test_the_three_outcomes_are_one_distribution_and_follow_the_clubs(record):
    day = record["match_date"].max() + pd.Timedelta(3, "D")
    strong_at_home = cm.price(CLUBS[0], CLUBS[19], day, matches=record)["corners"]
    weak_at_home = cm.price(CLUBS[19], CLUBS[0], day, matches=record)["corners"]
    for cell in (strong_at_home, weak_at_home):
        assert cell["home_more"] + cell["level"] + cell["away_more"] == pytest.approx(1.0)
    assert strong_at_home["home_more"] > weak_at_home["home_more"] + 0.1
    assert strong_at_home["exp_home"] > strong_at_home["exp_away"]


def test_a_count_the_record_does_not_hold_is_not_a_zero(record):
    """A blank read as 0 v 0 is a "level" match that was never played that way,
    and a 0 in each side's rate."""
    holes = record.copy()
    blank = holes.index[::4]
    holes.loc[blank, "home_corners"] = np.nan
    state = cm.state_before(holes, holes["match_date"].max() + pd.Timedelta(1, "D"))
    assert sum(state.base["corners"]) == len(holes) - len(blank)
    assert sum(state.base["yellow_cards"]) == len(holes)
    # a stat with no column at all has no state and no row, for anybody
    assert sum(state.base["fouls"]) == 0
    assert "fouls" not in state.price(CLUBS[0], CLUBS[1])


def test_a_side_with_too_little_behind_it_has_no_row(record):
    newcomer = cm.price("Promoted", CLUBS[1], record["match_date"].max() + pd.Timedelta(1, "D"), matches=record)
    assert newcomer == {}
    early = record.iloc[:150]  # under MIN_BASE_MATCHES earlier matches: no base rate to mix into
    assert cm.price(CLUBS[0], CLUBS[1], early["match_date"].max() + pd.Timedelta(1, "D"), matches=early) == {}


def test_a_table_short_a_column_says_which(tmp_path):
    path = tmp_path / "matches.parquet"
    pd.DataFrame({"match_date": [pd.Timestamp("2026-01-01")], "home_team": ["A"], "away_team": ["B"]}).to_parquet(path)
    with pytest.raises(cm.ComparativeRecordUnusable, match="home_score"):
        cm.load_matches(path)
    with pytest.raises(cm.ComparativeRecordUnusable, match="cannot be read"):
        cm.load_matches(tmp_path / "nothing.parquet")


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------


def test_the_row_the_gate_scores_is_the_row_a_fixture_is_served(record):
    """One row builder. With one match in the test season, the walk-forward's
    log-loss is that match's, on the probabilities `price` hands a page."""
    last = record.iloc[-1]
    alone = record.copy()
    alone.loc[alone.index[-1], "season"] = "2030-2031"
    alone.loc[alone.index[-1], "match_date"] = alone["match_date"].max() + pd.Timedelta(5, "D")
    alone = alone.sort_values("match_date", kind="stable").reset_index(drop=True)
    found = cm.validate(alone, first_season="2030-2031", write=False)
    assert found["stats"]["corners"]["n"] == 1
    served = cm.price(last.home_team, last.away_team, alone["match_date"].max(), matches=alone)["corners"]
    outcome = (
        "home_more"
        if last.home_corners > last.away_corners
        else ("level" if last.home_corners == last.away_corners else "away_more")
    )
    assert found["stats"]["corners"]["logloss"] == pytest.approx(-math.log(served[outcome]), abs=1e-4)


def test_a_stat_with_something_in_it_passes_and_a_coin_does_not(record):
    found = cm.validate(record, first_season="2022-2023", write=False)
    corners, cards = found["gate"]["corners"], found["gate"]["yellow_cards"]
    assert corners["passed"] and corners["skill"] >= cm.GATE_MIN_SKILL and corners["z"] >= cm.GATE_MIN_Z
    assert corners["n"] >= cm.GATE_MIN_MATCHES
    assert not cards["passed"] and "skill" in cards["reason"]
    # a stat the table has no column for was scored on nothing, and says so
    assert not found["gate"]["fouls"]["passed"] and found["stats"]["fouls"] == {"n": 0}


def test_validate_writes_the_gate_a_page_reads(record, tmp_path, monkeypatch):
    path = tmp_path / "comparative" / "backtest.json"
    monkeypatch.setattr(cm, "BACKTEST_PATH", path)
    found = cm.validate(record, first_season="2022-2023")
    assert cm.read_gate() == found["gate"] == json.loads(path.read_text())["gate"]


def test_no_gate_file_no_row(record, tmp_path):
    """Nothing measured, nothing served: a missing file, a damaged one and one
    of another shape are all "no verdict"."""
    assert cm.read_gate(tmp_path / "absent.json") == {}
    (tmp_path / "damaged.json").write_text("{not json")
    assert cm.read_gate(tmp_path / "damaged.json") == {}
    (tmp_path / "list.json").write_text("[1, 2]")
    assert cm.read_gate(tmp_path / "list.json") == {}
    day = record["match_date"].max() + pd.Timedelta(1, "D")
    assert cm.served_rows(CLUBS[0], CLUBS[1], day, matches=record, gate={}) == []


def test_only_a_stat_whose_gate_passed_is_served(record):
    day = record["match_date"].max() + pd.Timedelta(1, "D")
    gate = {
        "corners": {"passed": True, "skill": 0.05, "z": 8.0, "n": 900},
        "yellow_cards": {"passed": False, "skill": 0.004, "z": 1.1, "n": 900, "reason": "skill"},
    }
    rows = cm.served_rows(CLUBS[0], CLUBS[19], day, matches=record, gate=gate)
    assert [r["stat"] for r in rows] == ["corners"]
    row = rows[0]
    assert row["tier"] == "A" and (row["skill"], row["z"], row["n"]) == (0.05, 8.0, 900)
    assert row["home_more"] + row["level"] + row["away_more"] == pytest.approx(1.0, abs=2e-4)
    assert row["label"] == cm.STATS["corners"]


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


@pytest.fixture
def on_disk(record, tmp_path, monkeypatch):
    """The record and its gate as the dashboard finds them, in a temp folder."""
    matches = tmp_path / "matches.parquet"
    record.to_parquet(matches)
    monkeypatch.setattr(cm, "MATCHES_PATH", matches)
    monkeypatch.setattr(cm, "BACKTEST_PATH", tmp_path / "comparative" / "backtest.json")
    monkeypatch.setattr(W, "_COMPARATIVE_CACHE", {"mtime": 0.0, "matches": None, "states": {}})
    return tmp_path


def test_the_dashboard_serves_nothing_before_a_gate_is_on_file(record, on_disk):
    day = (record["match_date"].max() + pd.Timedelta(2, "D")).strftime("%Y-%m-%d")
    assert W._comparative_rows(CLUBS[0], CLUBS[19], day) == []
    cm.validate(record, first_season="2022-2023")
    rows = W._comparative_rows(CLUBS[0], CLUBS[19], day)
    assert [r["stat"] for r in rows] == ["corners"]
    assert rows == cm.served_rows(CLUBS[0], CLUBS[19], day, matches=cm.load_matches())
    # a fixture nobody can date has no "before"
    assert W._comparative_rows(CLUBS[0], CLUBS[19], "") == []
    assert W._comparative_rows(CLUBS[0], CLUBS[19], None) == []


def test_the_dashboard_prices_a_played_fixture_as_before_it(record, on_disk):
    cm.validate(record, first_season="2022-2023")
    last = record.iloc[-1]
    day = last.match_date.strftime("%Y-%m-%d")
    before = record[record["match_date"] < last.match_date.normalize()]
    assert W._comparative_rows(last.home_team, last.away_team, day) == cm.served_rows(
        last.home_team, last.away_team, day, matches=before, gate=cm.read_gate()
    )


def _projection(record) -> dict:
    """One match of the payload, built by the functions the endpoint calls."""
    day = (record["match_date"].max() + pd.Timedelta(2, "D")).strftime("%Y-%m-%d")
    home, away = CLUBS[0], "D'Angelo <b>FC</b>"  # a name only an escape keeps out of the markup
    proj = W._build_score_range_projection(
        {
            "match": f"{home} vs {away}",
            "home_team": home,
            "away_team": away,
            "date": day,
            "time": "20:45",
            "home_xg": 1.7,
            "away_xg": 0.9,
            "probabilities": {"home": 0.55, "draw": 0.25, "away": 0.20},
        }
    )
    assert proj is not None
    gate = {"corners": {"passed": True, "skill": 0.0516, "z": 8.0, "n": 900}}
    proj["comparative"] = cm.served_rows(home, CLUBS[19], day, matches=record, gate=gate)
    proj["goal_process"] = {
        "first_goal_home": {
            "prob": 0.58,
            "tier": "A",
            "skill": 0.031,
            "selection": "Casa",
            "bet_type": "Prima squadra a segnare",
        },
        "first_goal_away": {
            "prob": 0.33,
            "tier": "A",
            "skill": 0.031,
            "selection": "Ospite",
            "bet_type": "Prima squadra a segnare",
        },
        "no_goal": {
            "prob": 0.09,
            "tier": "A",
            "skill": 0.031,
            "selection": "Nessuno",
            "bet_type": "Prima squadra a segnare",
        },
        "goal_0_15": {"prob": 0.31, "tier": "B", "skill": 0.001, "selection": "Sì", "bet_type": "Minuti"},
    }
    proj["player_floors"] = {
        "home": [
            {
                "name": "Uno <i>Due</i>",
                "position": "F",
                "proj_minutes": 82.0,
                "prior_matches": 14,
                "role": "starter",
                "headline": {"label": "Over 0.5 shots", "prob": 0.81, "tier": "A"},
                "markets": {
                    "shots_o05": {"label": "Over 0.5 shots", "prob": 0.81, "tier": "A", "skill": 0.04},
                    "assists": {"label": "Assist", "prob": 0.12, "tier": "B", "skill": 0.004},
                },
            }
        ],
        "away": [],
        "lineup_source": "predicted XI",
        "is_past": False,
        "note": "Display only.",
    }
    return proj


def test_the_endpoint_sends_nothing_the_page_no_longer_draws(record):
    proj = _projection(record)
    for gone in (
        "best_bets",
        "value_bets",
        "grading",
        "odds_book",
        "shots",
        "total_cards",
        "total_fouls",
        "team_win_to_nil",
    ):
        assert gone not in proj
    source = Path(W.__file__).read_text()
    endpoint = source[source.index("def api_projections(") : source.index("def _club_leagues_dormant(")]
    for name in ("best_bets", "market_calibration", "odds_comparison", "comparison_odds", "grading"):
        assert name not in endpoint.split('"""', 2)[2], name  # the docstring says why they went


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_projections_page_draws_the_payload_and_ranks_what_was_measured_first(record, tmp_path):
    """The page's whole script, run in node on a payload the endpoint's own
    functions built. `node --check` cannot see a field the page reads and the
    endpoint no longer sends, or a helper the page calls and never defined."""
    with W.app.test_client() as client:
        html = client.get("/projections").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html) if "pj-container" in block["body"])
    assert "renderMatch" in script
    payload = {"generated_at": "2026-12-06T12:00:00+00:00", "count": 1, "projections": [_projection(record)]}
    program = "\n".join(
        [
            "const box = { innerHTML: '', querySelector: () => null };",
            "const document = { getElementById: (id) => id === 'pj-container' ? box : null };",
            f"const payload = {json.dumps(payload)};",
            "const fetch = () => Promise.resolve({ ok: true, json: () => Promise.resolve(payload) });",
            script,
            "setTimeout(() => process.stdout.write(box.innerHTML), 20);",
        ]
    )
    path = tmp_path / "projections.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1500]
    drawn = run.stdout
    assert "failed:" not in drawn and "Failed to load" not in drawn, drawn[:600]
    for gone in ("BEST", "VALUE vs", "COMBO", "RESULTS ·", "undefined", "NaN", "signal"):
        assert gone not in drawn, gone
    # a name is text, never markup
    assert "D&#39;Angelo &lt;b&gt;FC&lt;/b&gt;" in drawn and "<b>FC</b>" not in drawn
    assert "Uno &lt;i&gt;Due&lt;/i&gt;" in drawn and "<i>Due</i>" not in drawn

    measured, fold = drawn.split('<details class="pj-noise">')

    def titles(part: str) -> list[str]:
        return [re.sub(r"<[^>]+>", "", t).strip() for t in re.findall(r'pj-card__title">(.*?)</div>', part, re.S)]

    top = titles(measured)
    # measured first: the served 1X2 restated, the simulator's tier-A card, who makes more, the players
    assert top[0].startswith("Double chance") and "1X2 model" in top[0]
    assert any(t.startswith("Team to score first") and "tier A" in t for t in top)
    assert any(t.startswith(cm.STATS["corners"]) and "tier A" in t for t in top)
    assert any(t.startswith("Players") for t in top)
    assert "skill +0.052" in measured  # the gate's own number, on the chip
    # everything nobody scored is behind the fold and says what it is
    rest = titles(fold)
    assert rest and all(("display" in t) or ("tier B" in t) or ("tier C" in t) for t in rest), rest
    assert any(t.startswith("Most likely scores") for t in rest) and any(t.startswith("Minuti") for t in rest)
    assert f"{len(rest)} more markets" in fold
    # the three combo cards share one dict: each lists its own rows and no other's
    combos = re.findall(r'pj-card__title">Combo[^<]*.*?(?=<div class="pj-card|</div></details>)', fold, re.S)
    assert len(combos) == 3
    assert "GG &amp; Over" in combos[1] and "1 &amp; Over" not in combos[1] and "1_or_gg" not in "".join(combos)
    # a player's own markets carry the tier of his role
    assert "Over 0.5 shots" in measured and "Assist" in measured and measured.count("tier B") >= 1
