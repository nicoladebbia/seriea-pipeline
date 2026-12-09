"""More markets per match (2026-12-09): draw no bet, the handicaps, corners and
cards, the free plan's pick-market prices and the match page's list of every
bet. Each test fails with the piece it names taken out."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.betting import picks as P
from scripts.betting.extended_markets import ASIAN_LINES, compute_asian_handicap
from scripts.data import odds_fetcher as of
from scripts.prediction import count_totals as ct
from web.match_markets import build_match_markets

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
SPECIMEN = ROOT / "tests" / "fixtures" / "odds_api" / "event_spreads_dnb_btts_20261209.json"

PRED = {
    "match": "Udinese vs Frosinone",
    "league": "serie_a",
    "home_team": "Udinese",
    "away_team": "Frosinone",
    "probabilities": {"home": 0.31, "draw": 0.28, "away": 0.41},
    "home_xg": 1.1,
    "away_xg": 1.3,
}


# ---------------------------------------------------------------------------
# the rows
# ---------------------------------------------------------------------------


def test_an_asian_line_wins_refunds_or_loses_and_the_two_sides_mirror():
    cells = compute_asian_handicap(1.4, 1.1)
    assert set(cells) == {f"{line:+.1f}" for line in ASIAN_LINES}
    for line_s, cell in cells.items():
        home, away = cell["home"], cell["away"]
        assert home["prob"] + home["push"] + away["prob"] == pytest.approx(1.0, abs=2e-3)
        assert home["push"] == away["push"]
        assert (home["push"] > 0) == float(line_s).is_integer()  # only a whole line refunds
    # a bigger head start is never worth less
    assert cells["+1.5"]["home"]["prob"] > cells["+0.5"]["home"]["prob"] > cells["-0.5"]["home"]["prob"]


def test_draw_no_bet_is_the_served_1x2_with_the_draw_refunded_and_handicaps_are_rows():
    ext = {
        "asian_handicap": compute_asian_handicap(1.1, 1.3),
        "european_handicap": {"home_-1": {"home": {"prob": 0.2}, "draw": {"prob": 0.25}, "away": {"prob": 0.55}}},
    }
    out = build_match_markets(
        PRED["match"],
        pred=PRED,
        goal_pred=None,
        ext=ext,
        engine_bet=None,
        players=None,
        counts={"rows": [], "excluded": []},
    )
    dnb = {r["selection"]: r for r in out["markets"] if r["bet_type"] == "Draw no bet"}
    assert dnb["1"]["probability_pct"] == 31.0 and dnb["2"]["probability_pct"] == 41.0
    assert dnb["1"]["push_pct"] == dnb["2"]["push_pct"] == 28.0
    one_x_two = next(r for r in out["markets"] if r["bet_type"] == "1x2 finale")
    # the 1X2's gate scored the three-way forecast, not a side with the draw refunded
    assert dnb["1"]["tier"] == dnb["2"]["tier"] == "B" and dnb["1"]["source"] == one_x_two["source"]
    ah = {r["selection"]: r for r in out["markets"] if r["bet_type"] == "Handicap asiatico"}
    assert {"Casa -1.0", "Ospite +1.0", "Casa +0.5", "Ospite -0.5"} <= set(ah)
    assert ah["Casa -1.0"]["push_pct"] > 0 and not ah["Casa +0.5"].get("push_pct")
    eh = [r["selection"] for r in out["markets"] if r["bet_type"] == "Handicap europeo"]
    assert eh == ["1 (-1)", "X (-1)", "2 (-1)"]


# ---------------------------------------------------------------------------
# prices and edges
# ---------------------------------------------------------------------------


def _specimen_event() -> dict:
    data = json.loads(SPECIMEN.read_text())
    return {
        "home": "Udinese",
        "away": "Frosinone",
        "home_raw": data["home_team"],
        "away_raw": data["away_team"],
        "commence": data["commence_time"],
        "fetched_at": "2026-12-09T20:00:00+00:00",
        "bookmakers": [{"title": bm["title"], "markets": bm["markets"]} for bm in data["bookmakers"]],
    }


def test_the_specimen_prices_both_teams_to_score_draw_no_bet_and_the_asian_lines():
    book = P.build_price_book(None, None, _specimen_event())
    assert book[("btts", "yes", None, None)]["n_books"] == 5
    assert book[("draw_no_bet", "away", None, None)]["odds"] >= 1.62  # Frosinone, best of three books
    assert book[("draw_no_bet", "home", None, None)]["n_books"] == 3
    spreads = {k for k in book if k[0] == "spreads"}
    assert ("spreads", "away", 0.5, None) in spreads and ("spreads", "home", -0.5, None) in spreads
    assert all(book[k]["source"] == P.LIVE_PICK_SOURCE for k in spreads)


def test_a_refund_is_counted_in_the_edge():
    rows = [
        {"bet_type": "Draw no bet", "selection": "2", "probability_pct": 41.0, "push_pct": 28.0},
        {"bet_type": "Handicap asiatico", "selection": "Ospite +0.5", "probability_pct": 69.0},
    ]
    book = {
        ("draw_no_bet", "away", None, None): {"odds": 1.62, "book": "b", "n_books": 3},
        ("spreads", "away", 0.5, None): {"odds": 1.40, "book": "b", "n_books": 3},
    }
    assert P.annotate_rows(rows, book) == 2
    assert rows[0]["edge_pct"] == round((0.41 * 1.62 + 0.28 - 1) * 100, 1)  # +94.4 - 72 + 28 ...
    assert rows[1]["edge_pct"] == round((0.69 * 1.40 - 1) * 100, 1)


def test_every_market_the_free_plan_buys_has_a_reader():
    """A credit spent on a key no row maps to is waste: every market of
    LEAN_PICK_MARKETS must come back out of the price book."""
    home, away = "Home FC", "Away FC"
    shapes = {
        "h2h_h1": [{"name": home, "price": 3.0}, {"name": "Draw", "price": 2.1}, {"name": away, "price": 4.0}],
        "double_chance_h1": [{"name": f"{home} or Draw", "price": 1.3}],
        "halftime_fulltime": [{"name": f"{home}/{home}", "price": 4.5}],
        "btts": [{"name": "Yes", "price": 1.8}],
        "draw_no_bet": [{"name": home, "price": 1.7}],
        "alternate_spreads": [{"name": home, "price": 2.0, "point": -0.5}],
        "player_goal_scorer_anytime": [{"name": "Yes", "description": "Some Striker", "price": 3.2}],
        "player_shots_on_target": [{"name": "Over", "description": "Some Striker", "price": 1.9, "point": 0.5}],
        "player_shots": [{"name": "Over", "description": "Some Striker", "price": 1.5, "point": 1.5}],
    }
    assert set(shapes) == set(of.LEAN_PICK_MARKETS)
    event = {
        "home_raw": home,
        "away_raw": away,
        "fetched_at": "2026-12-09T20:00:00+00:00",
        "bookmakers": [{"title": "Book", "markets": [{"key": k, "outcomes": v} for k, v in shapes.items()]}],
    }
    book = P.build_price_book(None, None, event)
    read = {"spreads" if k[0] == "spreads" else k[0] for k in book}
    assert {"spreads" if m == "alternate_spreads" else m for m in of.LEAN_PICK_MARKETS} <= read


# ---------------------------------------------------------------------------
# grading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("market", "selection", "score", "outcome"),
    [
        ("draw_no_bet", "1", (1, 1), "push"),
        ("draw_no_bet", "1", (2, 1), "won"),
        ("draw_no_bet", "2", (2, 1), "lost"),
        ("spreads", "Casa -1.0", (2, 1), "push"),
        ("spreads", "Casa -1.0", (3, 1), "won"),
        ("spreads", "Casa -1.5", (2, 1), "lost"),
        ("spreads", "Ospite +1.5", (2, 1), "won"),
        ("spreads", "Ospite +0.5", (1, 1), "won"),
        ("spreads", "Ospite +0.5", (2, 1), "lost"),
    ],
)
def test_draw_no_bet_and_the_asian_lines_are_graded_with_their_refund(market, selection, score, outcome):
    bet = {"market": market, "selection": selection, "extra": {}}
    assert P._grade(bet, {"home_score": score[0], "away_score": score[1]}, None, None) == outcome


def test_a_handicap_pick_journals_its_side_and_line(ledger_in_tmp, monkeypatch):
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", ledger_in_tmp.parent / "picks_journal.json")
    now = datetime(2026, 12, 11, 19, 0, tzinfo=UTC)
    lean = {
        "market_key": "spreads",
        "bet_type": "Handicap asiatico",
        "selection": "Ospite +0.5",
        "probability_pct": 69.0,
        "odds": 1.5,
        "edge_pct": 3.5,
        "book": "b",
        "tier": "B",
        "price_source": P.LIVE_PICK_SOURCE,
        "priced_at": now.isoformat(),
    }
    bet_id = P.journal_lean("Udinese vs Frosinone", "2026-12-11", lean, "serie_a", placed_at=now)
    from scripts.betting.bet_journal import _load_journal

    entry = _load_journal(P.PICKS_JOURNAL_PATH)["bets"][bet_id]
    assert entry["market"] == "spreads" and entry["extra"]["side"] == "away" and entry["extra"]["line"] == 0.5
    assert entry["extra"]["takeable_price"] is True


# ---------------------------------------------------------------------------
# the free plan's allowance
# ---------------------------------------------------------------------------


def test_the_free_plan_buys_pick_markets_only_out_of_what_the_month_does_not_owe(monkeypatch):
    now = datetime(2026, 12, 9, 20, 0, tzinfo=UTC)
    monkeypatch.setattr(of, "_load_usage", lambda: {})
    monkeypatch.setattr(of, "_known_remaining", lambda usage: 488)
    monkeypatch.setattr(of, "_month_fixtures_left", lambda league, now: (20, 7))
    allowance, why = of.lean_pick_allowance(now=now)
    margin = int(np.ceil(of.LEAN_PICK_MARGIN_FRACTION * of.MONTHLY_LIMIT))
    reserve = 20 * 2 * of._plan.lean_capture_cost(1) + 7 * of._plan.lean_capture_cost(0) + of.HARD_STOP_REMAINING
    assert allowance == 488 - reserve - margin and "20 fixture(s)" in why
    # a reserve that cannot be counted is not a surplus
    monkeypatch.setattr(of, "_month_fixtures_left", lambda league, now: None)
    assert of.lean_pick_allowance(now=now)[0] is None
    monkeypatch.setattr(of, "_month_fixtures_left", lambda league, now: (20, 7))
    monkeypatch.setattr(of, "_known_remaining", lambda usage: None)
    assert of.lean_pick_allowance(now=now)[0] is None


def test_with_no_allowance_the_free_plan_makes_no_request(monkeypatch, tmp_path):
    monkeypatch.setattr(of, "is_lean", lambda: True)
    monkeypatch.setattr(of, "API_KEY", "test-key")
    monkeypatch.setattr(of, "PICK_MARKETS_FILE", tmp_path / "pick_markets_raw.json")
    monkeypatch.setattr(of, "lean_pick_allowance", lambda league="serie_a", now=None: (5, "5 spare"))
    monkeypatch.setattr(of.requests, "get", lambda *a, **k: pytest.fail("a request with no allowance"))
    assert of.fetch_pick_markets(hours_ahead=6.5) == {"events": {}}


# ---------------------------------------------------------------------------
# corners and cards
# ---------------------------------------------------------------------------


def _synthetic_record(seed: int = 7) -> pd.DataFrame:
    """Four seasons of a twenty-club league whose clubs differ a lot in corners
    won and conceded; cards are noise around one rate."""
    rng = np.random.default_rng(seed)
    clubs = [f"Club {i}" for i in range(20)]
    won = dict(zip(clubs, np.linspace(3.0, 8.0, 20), strict=True))
    conceded = dict(zip(clubs, np.linspace(7.0, 3.5, 20), strict=True))
    rows, day = [], datetime(2019, 8, 24)
    for season in ("2019-2020", "2020-2021", "2021-2022", "2022-2023"):
        for rnd in range(38):
            order = rng.permutation(clubs)
            for i in range(10):
                h, a = order[2 * i], order[2 * i + 1]
                rows.append(
                    {
                        "match_date": day + timedelta(days=7 * rnd),
                        "season": season,
                        "home_team": h,
                        "away_team": a,
                        "home_score": 1,
                        "away_score": 1,
                        "home_corners": rng.poisson((won[h] + conceded[a]) / 2),
                        "away_corners": rng.poisson((won[a] + conceded[h]) / 2),
                        "home_yellow_cards": rng.poisson(2.2),
                        "away_yellow_cards": rng.poisson(2.2),
                    }
                )
        day += timedelta(days=365)
    frame = pd.DataFrame(rows)
    frame["match_date"] = pd.to_datetime(frame["match_date"])
    return frame


def test_a_corners_line_is_served_only_while_its_walk_forward_passes():
    record = _synthetic_record()
    result = ct.validate(record, first_season="2021-2022", write=False)
    gate = result["gate"]
    assert gate["corners:home:4.5"]["passed"] and gate["corners:home:4.5"]["n"] >= ct.GATE_MIN_MATCHES
    assert not gate["yellow_cards:total:4.5"]["passed"]  # cards here are noise: nothing to learn
    out = ct.served_rows("Club 19", "Club 0", "2023-06-30", matches=record, gate=gate)
    rows = {(r["bet_type"], r["selection"]): r for r in out["rows"]}
    over, under = rows[("Corner Casa", "Over 4.5")], rows[("Corner Casa", "Under 4.5")]
    assert over["probability_pct"] + under["probability_pct"] == pytest.approx(100.0, abs=0.11)
    assert over["tier"] == "A" and over["source"] == "count_totals"
    assert not any("Cartellini" in bt for bt, _ in rows)
    cards = [e for e in out["excluded"] if e["bet_type"] == "Cartellini gialli totali"]
    assert cards and all("walk-forward on" in e["reason"] for e in cards)


def test_a_row_reads_only_the_matches_before_its_day():
    record = _synthetic_record()
    day = record["match_date"].iloc[-1]
    before = ct.price("Club 19", "Club 0", day, matches=record)
    poisoned = record.copy()
    poisoned.loc[poisoned["match_date"] >= day, ["home_corners", "away_corners"]] = 40
    assert ct.price("Club 19", "Club 0", day, matches=poisoned) == before


def test_no_gate_on_file_means_no_corner_or_card_row(tmp_path):
    out = ct.served_rows("Club 1", "Club 2", "2023-06-30", matches=_synthetic_record(), gate={})
    assert out["rows"] == [] and {e["bet_type"] for e in out["excluded"]} == {"Corner", "Cartellini gialli"}


# ---------------------------------------------------------------------------
# whose money a row is
# ---------------------------------------------------------------------------


def test_each_row_says_whose_money_its_bet_would_be():
    now = datetime(2026, 12, 11, 19, 0, tzinfo=UTC)
    rows = [
        {
            "bet_type": "1x2 finale",
            "selection": "1",
            "market_key": "h2h",
            "odds": 2.0,
            "priced_at": now.isoformat(),
            "price_source": P.LIVE_PICK_SOURCE,
        },
        {"bet_type": "Under/over", "selection": "Over 2.5", "bet_line": True, "market_key": "totals"},
        {
            "bet_type": "Goal",
            "selection": "Sì",
            "market_key": "btts",
            "odds": 1.8,
            "priced_at": (now - timedelta(hours=30)).isoformat(),
            "price_source": P.LIVE_PICK_SOURCE,
        },
        {
            "bet_type": "Draw no bet",
            "selection": "1",
            "market_key": "draw_no_bet",
            "odds": 2.4,
            "priced_at": now.isoformat(),
            "price_source": P.LIVE_PICK_SOURCE,
        },
        {"bet_type": "Handicap europeo", "selection": "1 (-1)"},
    ]
    P.stamp_money(rows, {"markets": {"draw_no_bet": {"status": "promoted"}}}, now=now)
    assert [r["money"] for r in rows] == ["display", "engine", "paper", "real", None]
    assert rows[2]["takeable"] is False and "30h" in rows[2]["why_not"]
    assert rows[3]["takeable"] is True and rows[3]["why_not"] is None


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


def _function(script: str, name: str) -> str:
    from tests.test_page_scripts_parse import _function_source

    return _function_source(script, name)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_every_market_list_groups_filters_and_escapes(tmp_path):
    html = (ROOT / "web" / "templates" / "match_night.html").read_text()
    script = html[html.index("<script>\nconst SLUG") :]
    consts = "\n".join(
        re.search(rf"^const {name} = .*?;$", script, re.M | re.S).group(0) for name in ("MK_ORDER", "MK_MONEY")
    )
    payload = {
        "markets": [
            {
                "group": "Principali",
                "bet_type": "Draw no bet",
                "selection": "2",
                "probability_pct": 41.0,
                "push_pct": 28.0,
                "tier": "A",
                "odds": 1.62,
                "n_books": 3,
                "priced_at": "2026-12-11T19:00:00+00:00",
                "edge_pct": -5.6,
                "money": "paper",
                "takeable": True,
            },
            {
                "group": "Corner",
                "bet_type": "Corner Casa",
                "selection": "Over 4.5",
                "probability_pct": 55.7,
                "tier": "A",
                "expected": 5.7,
            },
            {
                "group": "Handicap",
                "bet_type": "Handicap asiatico",
                "selection": "Casa -1.0",
                "probability_pct": 25.0,
                "push_pct": 24.0,
                "tier": "B",
                "odds": 3.9,
                "edge_pct": 21.5,
                "money": "paper",
                "takeable": False,
                "why_not": "paper: sampled 30h ago",
            },
        ],
        "players": [
            {
                "player": "<img src=x onerror=1>",
                "selection": "Over 0.5",
                "bet_type": "Tiri in porta",
                "team": "Udinese",
                "probability_pct": 44.0,
                "tier": "B",
            }
        ],
    }
    program = "\n".join(
        [
            "const N = { esc: (s) => String(s ?? '').replace(/[&<>\"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'})[c]),",
            " has: (v) => v !== null && v !== undefined && !Number.isNaN(v), tierChip: (t) => t ? `[${t}]` : '' };",
            _function(script, "pctTxt"),
            consts,
            _function(script, "mkRows"),
            _function(script, "mkFilter"),
            _function(script, "mkRowHtml"),
            _function(script, "everyHtml"),
            f"const rows = mkRows({json.dumps(payload)});",
            "const all = everyHtml(rows, {q: '', only: 'all', open: new Set()});",
            "const priced = everyHtml(rows, {q: '', only: 'priced', open: new Set()});",
            "const corner = everyHtml(rows, {q: 'corner', only: 'all', open: new Set()});",
            "const none = everyHtml(rows, {q: 'nothing like this', only: 'all', open: new Set()});",
            "process.stdout.write(JSON.stringify({n: rows.length, all, priced, corner, none}));",
        ]
    )
    path = tmp_path / "every.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    out = json.loads(run.stdout)
    assert out["n"] == 4
    order = [m.group(1) for m in re.finditer(r'data-mk-grp="([^"]+)"', out["all"])]
    assert order == ["Principali", "Handicap", "Corner", "Giocatori"]
    assert "All 4" in out["all"] and "Priced 2" in out["all"] and "Measured 2" in out["all"]
    assert "<img" not in out["all"] and "&lt;img src=x onerror=1&gt;" in out["all"]  # a name is text
    assert "void 28.0%" in out["all"] and "@ 1.76" in out["all"]  # fair = (100 - 28) / 41: the refund counts
    assert 'data-money="paper"' in out["all"] and "can’t be taken" in out["all"] and "expected 5.7" in out["all"]
    assert "Corner" not in re.sub(r"<summary>.*?</summary>", "", out["priced"]) and "Draw no bet" in out["priced"]
    assert re.findall(r'data-mk-grp="([^"]+)"', out["corner"]) == ["Corner"] and " open>" in out["corner"]
    assert "No bet matches." in out["none"]
