"""The price files hold prices, and a page shows them as they are.

Until 2026-12-07 a layer of typed labels stood over the day's prices: a
"steam" flag (the largest change of the three 1X2 prices above 0.15 odds
points), a "sharp direction" (the sharp books two points above the others),
an "actionable" divergence, "cross-market signals" ("offensive dominance":
the favourite is short and Over is likely, half of all priced matches), a 0-1
"market intelligence" score averaged from them and an entry timer (ENTER NOW /
WAIT / AVOID). They scaled or refused a bet with a side, sat on every
prediction row and were drawn as badges on four pages.

Measured on every priced match since 2019-20 before deleting
(football-data.co.uk opening and closing prices):

* cross-market, 2,788 matches: where "offensive dominance" fired Over landed
  58.8% against the price's 57.8% (z +0.7); "defensive signal" 55.2% against
  55.2%;
* movement, 2,789 matches: with a price shortened or drifted by two points of
  probability or more, the outcome landed 1.5 to 2.8 points from what the
  price it moved TO said, z between -0.9 and +1.5 in the four cases;
* sharp against the rest, 2,477 matches: Pinnacle and the market average are
  the same forecast (log-loss 0.9634 against 0.9635, z -0.5), two points apart
  on 0.2% of matches.

A label said what the price says. The prices stay; the labels are gone.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import os
import re
import shutil
import subprocess
import time
from datetime import timedelta
from pathlib import Path

import pytest

import web.app as W
from tests.test_page_scripts_parse import _function_source, _inline_scripts

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
KEY = "Inter vs Milan"
OPENING = {"home": 2.40, "draw": 3.30, "away": 3.00}
CURRENT = {"home": 2.10, "draw": 3.40, "away": 3.60}
# every label the layer wrote, wherever it wrote it
LABELS = (
    "is_steam_move",
    "is_line_move",
    "direction",
    "steam_detected",
    "sharp_direction",
    "divergence_actionable",
    "outliers",
    "composite_score",
    "market_confidence",
    "offensive_dominance",
    "defensive_signal",
    "entry_timing",
)


def _movement(tmp_path, monkeypatch, hours: float = 40.0) -> tuple[dict, dict]:
    """The tracker's own entry for a price first kept `hours` ago, and its file."""
    from scripts.data import odds_tracker as ot

    upcoming = tmp_path / "upcoming"
    monkeypatch.setattr(ot, "SNAPSHOTS_DIR", tmp_path / "odds_snapshots")
    monkeypatch.setattr(ot, "UPCOMING_DIR", upcoming)
    monkeypatch.setattr(ot, "MOVEMENT_PATH", upcoming / "odds_movement.json")
    for name in ("BOOKMAKERS_PATH", "EXTRA_MARKETS_PATH", "ODDS_FULL_PATH"):
        monkeypatch.setattr(ot, name, upcoming / f"absent_{name.lower()}.json")
    now = ot.now_local()
    monkeypatch.setattr(ot, "now_local", lambda: now - timedelta(hours=hours))
    ot.save_snapshot({KEY: OPENING})
    monkeypatch.setattr(ot, "now_local", lambda: now)
    ot.save_snapshot({KEY: CURRENT})
    entry = ot.analyze_movements({KEY: CURRENT})[KEY]
    return entry, json.loads((upcoming / "odds_movement.json").read_text())


def _books() -> dict:
    """The comparison's own entry for one sharp book five points from two others."""
    from features.bookmaker_analysis import BookmakerAnalyzer

    analyzer = BookmakerAnalyzer()
    analyzer.bookmaker_data = {
        KEY: {
            "h2h": [
                {"bookmaker": "Pinnacle", "home": 1.95, "draw": 3.60, "away": 4.20},
                {"bookmaker": "Bet365", "home": 2.20, "draw": 3.40, "away": 3.40},
                {"bookmaker": "William Hill", "home": 2.25, "draw": 3.30, "away": 3.40},
                {"bookmaker": "Coolbet", "home": 2.10, "draw": 3.50, "away": 3.70},
            ]
        }
    }
    return analyzer.analyze_match(KEY)


def test_the_movement_file_holds_the_prices_and_no_label(tmp_path, monkeypatch):
    """A home price from 2.40 to 2.10 was a "steam move" with a "direction"."""
    from scripts.data import odds_tracker as ot

    entry, on_file = _movement(tmp_path, monkeypatch)
    assert set(entry) == {
        "match",
        "current_home",
        "current_draw",
        "current_away",
        "opening_home",
        "opening_draw",
        "opening_away",
        "home_movement",
        "draw_movement",
        "away_movement",
        "snapshots_count",
        "hours_tracked",
    }
    assert (entry["opening_home"], entry["current_home"], entry["home_movement"]) == (2.40, 2.10, -0.30)
    assert (entry["opening_away"], entry["current_away"], entry["away_movement"]) == (3.00, 3.60, 0.60)
    assert entry["snapshots_count"] == 2 and entry["hours_tracked"] == pytest.approx(40.0, abs=0.1)
    assert on_file["matches"] == {KEY: entry}
    assert on_file["summary"] == {"total_matches": 1}
    for gone in ("LINE_MOVE_THRESHOLD", "STEAM_MOVE_THRESHOLD", "_implied_shift"):
        assert not hasattr(ot, gone), gone


def test_the_snapshot_says_how_many_matches_it_kept_and_how_many_have_a_history(tmp_path, monkeypatch):
    from scripts.data import odds_tracker as ot

    _movement(tmp_path, monkeypatch)
    (tmp_path / "upcoming" / "odds_full.json").write_text(
        json.dumps(
            {"matches": {KEY: {"h2h": CURRENT}, "Roma vs Lazio": {"h2h": {"home": 2.5, "draw": 3.2, "away": 2.9}}}}
        )
    )
    monkeypatch.setattr(ot, "ODDS_FULL_PATH", tmp_path / "upcoming" / "odds_full.json")
    later = ot.now_local() + timedelta(seconds=2)  # its own file name: snapshots are named to the second
    monkeypatch.setattr(ot, "now_local", lambda: later)
    assert ot.run_single_snapshot() == {"matches": 2, "bookmakers": 0, "tracked": 2}


def _touch(path: Path, at: float, body: str = "{}") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    os.utime(path, (at, at))


def test_the_comparison_is_behind_when_the_odds_are_newer_than_the_older_of_its_two_files(tmp_path):
    """The dashboard's loop read the age of market_intelligence.json and the
    incremental run a six-hour clock on the same file: two rules for one
    question, both on a file that is gone."""
    from scripts.data import odds_tracker as ot

    up, now = tmp_path / "upcoming", time.time()
    books, moves = (up / name for name in ot.MARKET_ANALYSIS_FILES)
    assert ot.market_analysis_lag(up) is None, "no odds file: nothing is behind"

    _touch(up / "odds_full.json", now)
    assert ot.market_analysis_lag(up) == pytest.approx(now), "neither file is there: behind"
    _touch(books, now + 5)
    assert ot.market_analysis_lag(up) == pytest.approx(now), "one file missing is still behind"
    _touch(moves, now + 5)
    assert ot.market_analysis_lag(up) is None

    # the line-movement job rewrites the movement file by itself: the books are still the old odds'
    _touch(up / "odds_full.json", now + 3600)
    _touch(moves, now + 3700)
    assert ot.market_analysis_lag(up) == pytest.approx(3595, abs=1)
    _touch(books, now + 3700)
    assert ot.market_analysis_lag(up) is None
    # written within a minute of each other is one run's
    _touch(up / "odds_full.json", now + 3700 + ot.MARKET_ANALYSIS_EPSILON_S - 1)
    assert ot.market_analysis_lag(up) is None


def test_the_incremental_run_and_the_dashboard_ask_the_one_rule():
    pipeline = (ROOT / "scripts/pipeline/run_full_pipeline.py").read_text()
    dashboard = (ROOT / "web/app.py").read_text()
    for name, source in (("run_full_pipeline", pipeline), ("web/app", dashboard)):
        assert "market_analysis_lag(" in source, name
        assert "def market_analysis_lag" not in source and "def _market_analysis_lag" not in source, name
    assert not re.search(r"_is_data_stale\([^)]*(bookmaker_analysis|odds_movement)", pipeline)


def test_no_per_book_prices_is_written_as_an_empty_comparison(tmp_path, monkeypatch):
    """The run returned without writing: the file went on showing the books of
    an earlier price list, and "is the comparison behind the odds?" was
    answered yes again at every look (one more odds snapshot each time)."""
    from features import bookmaker_analysis as ba

    monkeypatch.setattr(ba, "DATA_DIR", tmp_path)
    up = tmp_path / "upcoming"
    up.mkdir()
    out = up / "bookmaker_analysis.json"
    out.write_text(json.dumps({"matches": {KEY: {"match": KEY, "bookmakers_total": 8}}}))

    assert ba.run_bookmaker_analysis() == {}  # no odds_bookmakers.json at all
    assert json.loads(out.read_text())["matches"] == {}

    out.write_text(json.dumps({"matches": {KEY: {"match": KEY}}}))
    (up / "odds_bookmakers.json").write_text(json.dumps({"matches": {}}))  # a run that bought no per-book price
    assert ba.run_bookmaker_analysis() == {}
    on_file = json.loads(out.read_text())
    assert on_file["matches"] == {} and on_file["summary"] == {"total_matches": 0, "with_sharp_data": 0}

    (up / "odds_bookmakers.json").write_text(
        json.dumps({"matches": {KEY: {"h2h": [{"bookmaker": "Pinnacle", "home": 1.95, "draw": 3.6, "away": 4.2}]}}})
    )
    assert set(ba.run_bookmaker_analysis()) == {KEY}
    assert set(json.loads(out.read_text())["matches"]) == {KEY}


def test_a_price_file_that_cannot_be_read_leaves_the_comparison_on_file(tmp_path, monkeypatch, caplog):
    """Not usable is not "no prices": nothing is written over, and it is said."""
    from features import bookmaker_analysis as ba

    monkeypatch.setattr(ba, "DATA_DIR", tmp_path)
    up = tmp_path / "upcoming"
    up.mkdir()
    out = up / "bookmaker_analysis.json"
    kept = json.dumps({"matches": {KEY: {"match": KEY, "bookmakers_total": 8}}})
    out.write_text(kept)
    for damaged in ('{"matches": {"Inter vs Mil', "[1, 2]"):
        (up / "odds_bookmakers.json").write_text(damaged)
        with caplog.at_level("ERROR"):
            assert ba.run_bookmaker_analysis() == {}
        assert out.read_text() == kept, damaged
        assert "cannot be read" in caplog.text
        caplog.clear()


def test_no_price_on_disk_is_an_empty_movement_file(tmp_path, monkeypatch):
    """The movements of an earlier price list are not this one's."""
    from scripts.data import odds_tracker as ot

    _, on_file = _movement(tmp_path, monkeypatch)
    assert set(on_file["matches"]) == {KEY}
    assert ot.analyze_movements(None) == {}  # ODDS_FULL_PATH names no file here
    on_file = json.loads((tmp_path / "upcoming" / "odds_movement.json").read_text())
    assert on_file["matches"] == {} and on_file["summary"] == {"total_matches": 0}


def test_the_chain_reads_the_odds_file_when_its_caller_holds_no_price(tmp_path, monkeypatch):
    """`_run_market_analysis` is handed the odds its caller loaded; a caller
    whose read failed hands it {}. The movement is then taken from the file."""
    from features import bookmaker_analysis as ba
    from scripts.data import odds_tracker as ot
    from scripts.pipeline import run_full_pipeline as rfp
    from scripts.prediction import generate_epl_supplementary as epl

    _movement(tmp_path, monkeypatch)
    up = tmp_path / "upcoming"
    monkeypatch.setattr(ba, "DATA_DIR", tmp_path)
    monkeypatch.setattr(epl, "UPCOMING_DIR", up)
    (up / "odds_full.json").write_text(json.dumps({"matches": {KEY: {"h2h": CURRENT}}}))
    monkeypatch.setattr(ot, "ODDS_FULL_PATH", up / "odds_full.json")
    (up / "odds_movement.json").unlink()
    before = sorted(p.name for p in (tmp_path / "odds_snapshots").iterdir())

    summary: dict = {}
    rfp._run_market_analysis({}, summary)
    assert set(json.loads((up / "odds_movement.json").read_text())["matches"]) == {KEY}
    assert json.loads((up / "bookmaker_analysis.json").read_text())["matches"] == {}
    assert summary.get("odds_movement_updated") is True
    assert sorted(p.name for p in (tmp_path / "odds_snapshots").iterdir()) == before, "no price in hand, no copy kept"
    assert ot.market_analysis_lag(up) is None, "both files written: the chain is not behind any more"


def test_the_books_comparison_holds_numbers_and_no_verdict():
    """A gap of six points was "actionable", "the sharps lean home", and put
    the recreational books on a list of "outliers"."""
    entry = _books()
    assert (entry["bookmakers_total"], entry["sharp_count"], entry["soft_count"], entry["mid_count"]) == (4, 1, 2, 1)
    assert entry["sharp_consensus"]["source_count"] == 1 and entry["soft_consensus"]["source_count"] == 2
    assert entry["divergence"] > 0.05
    assert entry["divergence"] == max(abs(v) for v in entry["divergence_detail"].values())
    assert entry["divergence_detail"]["home"] > 0 > entry["divergence_detail"]["away"]
    assert not set(entry) & set(LABELS)

    from features import bookmaker_analysis as ba

    assert not hasattr(ba.BookmakerAnalyzer, "detect_outlier_bookmakers")


def test_no_market_signal_module_is_left_and_no_code_names_its_files():
    for gone in (
        "features/market_intelligence.py",
        "features/cross_market_analysis.py",
        "scripts/betting/entry_timer.py",
    ):
        assert not (ROOT / gone).exists(), gone

    named = re.compile(
        r"market_intelligence|cross_market|entry_timer|entry_timing|is_steam_move|steam_detected|"
        r"composite_score|sharp_direction|divergence_actionable|apply_intelligence_filters"
    )
    offenders = []
    paths = [ROOT / "cli.py"]
    for folder in ("scripts", "web", "features", "ml", "config", "scraper"):
        paths += sorted((ROOT / folder).rglob("*.py"))
    for path in paths:
        code = "\n".join(line.split("#", 1)[0] for line in path.read_text().splitlines())
        # prose may say what stood here; code may not read it
        code = re.sub(r'"""(?:.|\n)*?"""', "", code)
        if named.search(code):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []

    for page in sorted((ROOT / "web" / "templates").glob("*.html")):
        text = page.read_text()
        for word in ("market_intelligence", "cross_market", "is_steam_move", "entry_timing", "STEAM"):
            assert word not in text, f"{page.name} still reads {word}"


def test_no_market_movement_rule_stands_between_the_edge_and_the_slip():
    """`apply_intelligence_filters` stood between the scans and the portfolio:
    a bet with a side (1X2, double chance, draw no bet: all off) was refused on
    a "steam" move against it and scaled x1.15 / x1.10 / x0.7 / x0.5 by the
    side "the sharps lean to"; an entry timer could hold a bet as AVOID."""
    import inspect

    import scripts.betting.betting_unified as bu

    for gone in ("apply_intelligence_filters", "_bet_to_side"):
        assert not hasattr(bu.UnifiedBettingEngine, gone), gone
    for gone in ("load_odds_movement", "load_bookmaker_analysis"):
        assert not hasattr(bu, gone), gone
    assert "entry_timing" not in {f.name for f in dataclasses.fields(bu.ValueBet)}
    run = "\n".join(line.split("#", 1)[0] for line in inspect.getsource(bu.UnifiedBettingEngine.run).splitlines())
    for name in ("odds_movement", "bookmaker_analysis", "steam", "intel"):
        assert name not in run, f"the engine's run reads {name}"


def test_the_engine_puts_no_market_block_on_a_prediction():
    src = (ROOT / "scripts" / "prediction" / "ensemble_prediction_engine.py").read_text()
    tree = ast.parse(src)
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not {"market_intel", "phase4_features"} & attributes
    keys = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert not {"market_intelligence", "phase4_features", "cross_market"} & keys


def test_the_validator_expects_no_file_nobody_writes():
    from scripts.utils import data_validator as dv

    assert "market_intelligence.json" not in dv.FRESHNESS_LIMITS
    src = (ROOT / "scripts" / "utils" / "data_validator.py").read_text()
    assert "market_intelligence" not in src and "cross_market" not in src


# --- the pages ------------------------------------------------------------------------------------


def _dashboard_payload(monkeypatch, movement: dict, books: dict) -> dict:
    """/api/dashboard on one fixture, with the retired files still on disk."""

    def on_file(path, default=None):
        name = getattr(path, "name", str(path))
        files = {
            "predictions.json": {
                "generated_at": "2026-12-12T10:00:00+00:00",
                "predictions": [
                    {
                        "home_team": "Inter",
                        "away_team": "Milan",
                        "match": KEY,
                        "date": "2099-12-13",
                        "league": "serie_a",
                        "predicted_outcome": "HOME",
                        "probabilities": {"home": 0.5, "draw": 0.27, "away": 0.23},
                        "confidence": 0.5,
                    }
                ],
            },
            "market_intelligence.json": {
                "analyzed_at": "2026-12-06T10:00:00",
                "matches": {KEY: {"composite_score": 0.8, "steam_detected": True, "sharp_direction": "home"}},
            },
            "cross_market_signals.json": {"matches": {KEY: {"signals_count": 2, "has_anomaly": True}}},
            "odds_movement.json": {"analyzed_at": "2026-12-12T10:00:00", "matches": {KEY: movement}},
            "bookmaker_analysis.json": {"analyzed_at": "2026-12-12T10:00:00+00:00", "matches": {KEY: books}},
        }
        if name in files:
            return files[name]
        return default if default is not None else {}

    monkeypatch.setattr(W, "_load_json", on_file)
    response = W.app.test_client().get("/api/dashboard")
    assert response.status_code == 200
    return response.get_json()


def test_the_dashboard_payload_carries_the_prices_and_no_signal(tmp_path, monkeypatch):
    movement, _ = _movement(tmp_path, monkeypatch)
    payload = _dashboard_payload(monkeypatch, movement, _books())
    (match,) = payload["matches"]
    assert match["odds_movement"] == movement
    assert match["bookmaker_analysis"]["divergence"] > 0.05
    for gone in ("market_intelligence", "cross_market"):
        assert gone not in match, gone
    for gone in ("steam_moves", "market_intelligence_at", "market_analysis_at"):
        assert gone not in payload, gone
    text = json.dumps(payload)
    for label in LABELS:
        assert f'"{label}"' not in text, label


def _run_in_node(tmp_path, lines: list[str]) -> str:
    assert NODE is not None
    path = tmp_path / "page.js"
    path.write_text("\n".join(lines))
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", run.stdout))


def _page_script(url: str) -> str:
    with W.app.test_client() as client:
        html = client.get(url).get_data(as_text=True)
    return "\n".join(block["body"] for block in _inline_scripts(html))


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_match_page_draws_the_prices_as_they_are(tmp_path, monkeypatch):
    movement, _ = _movement(tmp_path, monkeypatch)
    payload = _dashboard_payload(monkeypatch, movement, _books())
    (match,) = payload["matches"]
    script = _page_script("/prediction/inter-vs-milan")
    shared = (ROOT / "web" / "static" / "js" / "app.js").read_text()
    functions = [_function_source(shared, "oddsFmt"), _function_source(script, "renderPrices")]

    drawn = _run_in_node(tmp_path, [*functions, f"process.stdout.write(renderPrices({json.dumps(match)}));"])
    assert "(2 captures over 40h)" in drawn
    assert "H 2.40 → 2.10" in drawn and "A 3.00 → 3.60" in drawn
    assert "Sharp books (1)" in drawn and "Recreational books (2)" in drawn
    gap = f"{match['bookmaker_analysis']['divergence'] * 100:.1f} pts"
    assert f"Largest gap {gap}" in drawn
    assert "is not a signal" in drawn
    for word in ("Steam", "STEAM", "Sharp Money", "Confidence", "DETECTED"):
        assert word not in drawn, word

    bare = {"home_team": "Inter", "away_team": "Milan"}
    nothing = _run_in_node(tmp_path, [*functions, f"process.stdout.write(renderPrices({json.dumps(bare)}));"])
    assert nothing.strip() == "No price history or per-book prices on file for this match"

    for gone in ("renderMarketIntel", "renderCrossMarket", "body-cross-market", "hasSteam"):
        assert gone not in script, gone


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_betting_pages_markets_tab_draws_prices_and_no_signal(tmp_path, monkeypatch):
    """The tab also said "Odds drifting toward Inter" in green, drew a
    divergence badge on a threshold of 3 over a number that is a fraction
    (never shown), counted every book that is not sharp as recreational, and
    drew the typed score as a bar with "Very strong market signal"."""
    movement, _ = _movement(tmp_path, monkeypatch)
    payload = _dashboard_payload(monkeypatch, movement, _books())
    (match,) = payload["matches"]
    # what the payload would hold if the retired files were read again
    match["market_intelligence"] = {"composite_score": 0.8, "steam_detected": True, "sharp_direction": "home"}
    match["cross_market"] = {"signals_count": 2, "has_anomaly": True, "offensive_dominance": 0.9}
    script = _page_script("/betting")
    constants = re.findall(r"^const (?:SHARP_BOOKMAKERS|STANDARD_OU_LINES) = .*$", script, re.M)
    assert len(constants) == 2

    drawn = _run_in_node(
        tmp_path,
        [
            *constants,
            _function_source(script, "renderTabMarkets"),
            f"process.stdout.write(renderTabMarkets({json.dumps(match)}, {json.dumps(KEY)}));",
        ],
    )
    assert "Market favourite: Inter @2.10 (48% implied)" in drawn
    assert "↓ was 2.40" in drawn and "↑ was 3.00" in drawn
    assert "SHARP (1 books)" in drawn and "RECREATIONAL (2 books)" in drawn
    for word in ("drifting", "divergence", "signal", "Signal", "STEAM", "anomaly", "leans"):
        assert word not in drawn, word


def test_the_snapshot_button_is_told_how_the_snapshot_ended(monkeypatch):
    """The status route answered `running` alone and the page read `result`:
    every snapshot, good or bad, ended as "Failed: unknown"."""
    from scripts.data import odds_tracker as ot

    def wait_for_the_run(client) -> dict:
        deadline = time.time() + 10
        while time.time() < deadline:
            status = client.get("/api/refresh/snapshot/status").get_json()
            if not status["running"]:
                return status
            time.sleep(0.02)
        raise AssertionError("the snapshot thread did not end")

    monkeypatch.setattr(W, "_snapshot_result", {})
    client = W.app.test_client()

    monkeypatch.setattr(ot, "run_single_snapshot", lambda: {"matches": 9, "bookmakers": 0, "tracked": 2})
    assert client.post("/api/refresh/snapshot").get_json()["ok"] is True
    assert wait_for_the_run(client)["result"] == {"ok": True, "matches": 9, "bookmakers": 0, "tracked": 2}

    monkeypatch.setattr(ot, "run_single_snapshot", lambda: {"matches": 0, "bookmakers": 0, "tracked": 0})
    client.post("/api/refresh/snapshot")
    assert wait_for_the_run(client)["result"] == {"ok": False, "error": "no 1X2 prices on disk to keep"}

    def raises():
        raise OSError("disk full")

    monkeypatch.setattr(ot, "run_single_snapshot", raises)
    client.post("/api/refresh/snapshot")
    assert wait_for_the_run(client)["result"] == {"ok": False, "error": "disk full"}

    page = (ROOT / "web" / "templates" / "system.html").read_text()
    assert "s.result.tracked" in page and "steam" not in page.lower()


def test_a_stale_odds_source_is_refreshed_by_the_route_that_asks_for_prices():
    """The system page's Refresh button of a stale odds source called the
    snapshot route under the label "Fetch Odds": a copy of the stale prices."""
    page = (ROOT / "web" / "templates" / "system.html").read_text()
    (line,) = re.findall(r"^\s*odds:\s*\{[^}]*\},?\s*$", page, re.M)
    assert "/api/refresh/smart" in line and "snapshot" not in line


def test_the_runs_take_the_movement_in_one_place():
    """The incremental chain, the parallel full run and the sequential one each
    carried a copy of "keep the prices, take the movement", and each left the
    movement file alone when it held no price."""
    tree = ast.parse((ROOT / "scripts/pipeline/run_full_pipeline.py").read_text())
    callers: dict[str, set[str]] = {}
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    callers.setdefault(node.func.id, set()).add(fn.name)
    assert callers.get("analyze_movements") == {"_take_price_movement"}
    assert callers.get("save_snapshot") == {"_take_price_movement"}
    assert len(callers.get("_take_price_movement", ())) >= 2
