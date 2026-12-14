"""Whatever a health check says reaches the report.

`run_health_check` runs every check into one dict and then, further down,
turns each verdict into a line of `issues` by hand. Three times a check was
registered and its verdict never read: the scheduled jobs and the live loop
(found 2026-12-03), then the managers check (2026-12-05: a club with nobody on
file, or a history nobody had confirmed for days, left the report HEALTHY).
Sub-checks had two holes of their own: a WARNING with no `issues` list was
dropped, and a check that raised inside itself came back ERROR / UNKNOWN,
which nothing read.

The checks are taken from the source of `run_health_check`, so a check added
tomorrow is in this test without anybody adding it here.
"""

from __future__ import annotations

import ast
import inspect
import json
from datetime import UTC, datetime

import pandas as pd
import pytest

from scripts.analysis import feedback_analyzer as fa
from scripts.pipeline import health_check as hc

# What "nothing to report" looks like for a check whose shape is not {"status": ...}.
QUIET: dict[str, dict] = {
    "data_freshness": {},
    "model_freshness": {},
    "data_quality": {},
    "silent_failures": {},
    "betting_health": {"status": "OK", "details": {}},
    "system_integrity": {"imports_ok": True},
    "calibration_drift": {"calibration_1x2": {"status": "SKIP"}},
}

# ...and what a problem looks like for it. Everything else is the plain shape.
LOUD: dict[str, dict] = {
    "data_freshness": {"features": {"status": "STALE", "age": "9d ago"}},
    "model_freshness": {"ou_2_5": {"status": "STALE", "age": "40d ago"}},
    "data_quality": {"prediction_probs": {"status": "WARNING", "bad_probability_sums": 2, "total": 17}},
    "silent_failures": {"results_staleness": {"status": "WARNING", "issues": ["3 past matches with no result"]}},
    "model_consistency": {"status": "WARNING", "checks": [{"issue": "feature count differs"}]},
    "betting_health": {"status": "WARNING", "details": {"drift": {"alerts": [{"message": "ledger drift"}]}}},
    "system_integrity": {"imports_ok": False},
    "calibration_drift": {"calibration_1x2": {"status": "WARNING", "n": 100, "ece": 0.2}},
    "lineup_sources": {"status": "CRITICAL", "reason": "no sheet at T-45"},
    "disk_space": {"status": "WARNING", "free_pct": 4.0, "free_gb": 3},
    "log_sizes": {"status": "WARNING", "large_logs": [{"file": "pipeline.log", "size_mb": 900}]},
    "feature_model_alignment": {"status": "WARNING", "issues": ["a model input is not in the frame"]},
}


def _registered_checks() -> dict[str, str]:
    """{report key: name of the check function}, read from run_health_check itself."""
    tree = ast.parse(inspect.getsource(hc.run_health_check))
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if (
                isinstance(key, ast.Constant)
                and isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id.startswith("check_")
            ):
                found[str(key.value)] = value.func.id
    return found


CHECKS = _registered_checks()


def _all_quiet(monkeypatch) -> None:
    for key, function in CHECKS.items():
        monkeypatch.setattr(hc, function, lambda key=key: dict(QUIET.get(key, {"status": "OK"})))


def test_the_report_registers_its_checks_where_this_test_can_see_them():
    assert len(CHECKS) >= 24, sorted(CHECKS)
    assert {"managers_on_file", "predictions_graded", "launchd_plists", "live_loop"} <= set(CHECKS)
    for function in CHECKS.values():
        assert callable(getattr(hc, function))


def test_a_report_with_nothing_to_say_is_healthy(monkeypatch):
    _all_quiet(monkeypatch)
    report = hc.run_health_check()
    assert report["overall_status"] == "HEALTHY" and report["issues"] == []


@pytest.mark.parametrize("key", sorted(CHECKS))
def test_a_check_that_reports_a_problem_changes_the_report(monkeypatch, key):
    _all_quiet(monkeypatch)
    loud = LOUD.get(key, {"status": "WARNING", "detail": f"something is wrong with {key}"})
    monkeypatch.setattr(hc, CHECKS[key], lambda: dict(loud))
    report = hc.run_health_check()
    assert report["overall_status"] != "HEALTHY", f"{key} said {loud} and the report stayed HEALTHY"
    assert report["issues"], key


@pytest.mark.parametrize("status", ["ERROR", "UNKNOWN"])
@pytest.mark.parametrize("key", sorted(set(CHECKS) - set(QUIET)))
def test_a_check_that_could_not_run_is_not_a_check_that_passed(monkeypatch, key, status):
    _all_quiet(monkeypatch)
    monkeypatch.setattr(
        hc, CHECKS[key], lambda: {"status": status, "detail": "KeyError: 'match_date'", "issues": ["KeyError"]}
    )
    report = hc.run_health_check()
    assert report["overall_status"] != "HEALTHY", f"{key} could not run and the report stayed HEALTHY"
    assert len(report["issues"]) == 1, report["issues"]  # said once, not once per reader


def test_a_sub_check_with_no_issue_list_and_one_that_could_not_run_are_both_said():
    said = hc._sub_check_issues(
        "Data quality",
        {
            "prediction_probs": {"status": "WARNING", "total": 17, "bad_probability_sums": 2},
            "features_quality": {"status": "ERROR", "error": "ArrowInvalid: no such column"},
            "feature_id_keying": {"status": "CRITICAL", "issues": ["ids are not canonical", "two rows share an id"]},
            "fine": {"status": "OK", "issues": ["never shown"]},
            "skipped": {"status": "SKIP"},
            "status": "OK",
        },
    )
    assert ("WARNING", "Data quality (prediction_probs): total=17, bad_probability_sums=2") in said
    assert ("WARNING", "Data quality (features_quality): the check could not run: ArrowInvalid: no such column") in said
    assert ("CRITICAL", "Data quality (feature_id_keying): ids are not canonical") in said
    assert ("CRITICAL", "Data quality (feature_id_keying): two rows share an id") in said
    assert len(said) == 4


def _odds_on_file(tmp_path, monkeypatch, now, source, sampled_h_ago, asked_h_ago):
    """An odds file of `source` under a data folder of the test's own, and the free site's asking clock."""
    import os
    from datetime import timedelta

    from scripts.data import fd_fixture_odds
    from scripts.utils import data_validator as dv

    upcoming = tmp_path / "upcoming"
    upcoming.mkdir(exist_ok=True)
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dv, "UPCOMING_DIR", upcoming)
    monkeypatch.setattr(hc, "now_utc", lambda: now)
    sampled = now - timedelta(hours=sampled_h_ago)
    for name in ("odds.json", "odds_full.json"):
        (upcoming / name).write_text(json.dumps({"source": source, "priced_at": sampled.isoformat(), "matches": {}}))
        os.utime(upcoming / name, (sampled.timestamp(), sampled.timestamp()))
    monkeypatch.setattr(
        fd_fixture_odds,
        "source_state",
        lambda cache_path=None: {
            "asked_at": (now - timedelta(hours=asked_h_ago)).isoformat(),
            "last_modified": sampled.isoformat(),
        },
    )


def test_keyless_odds_are_aged_by_the_asking_in_the_health_report_too(tmp_path, monkeypatch):
    """Sunday evening: the free file is Friday's and the site was asked half an hour ago.

    The health check kept a third clock (48h on the file's date): "Data file
    stale: odds_data (2.0d ago)" from every Sunday evening until Tuesday,
    beside a validator and a system page that said the prices were the newest
    there are. One rule: `data_validator.odds_file_age`.
    """
    from scripts.data import fd_fixture_odds

    now = datetime(2026, 12, 7, 2, 0, tzinfo=UTC)
    _odds_on_file(tmp_path, monkeypatch, now, fd_fixture_odds.SOURCE, sampled_h_ago=59, asked_h_ago=0.5)
    odds = hc.check_data_freshness()["odds_data"]
    assert odds["status"] == "OK", odds
    assert "newest it has published" in odds["note"]

    # nobody has asked the site for two days: that is what goes stale, and the report says which
    _odds_on_file(tmp_path, monkeypatch, now, fd_fixture_odds.SOURCE, sampled_h_ago=59, asked_h_ago=50)
    odds = hc.check_data_freshness()["odds_data"]
    assert odds["status"] == "STALE" and "last asked" in odds["note"]
    _all_quiet(monkeypatch)
    monkeypatch.setattr(hc, "check_data_freshness", lambda: {"odds_data": odds})
    lines = [line for _, line in hc.run_health_check()["issues"]]
    assert len(lines) == 1 and "last asked" in lines[0], lines


def test_a_paid_feeds_odds_keep_this_checks_own_clock(tmp_path, monkeypatch):
    """The validator holds a paid feed's file to 12h; this check to 48h, as before: no new line on a normal day."""
    now = datetime(2026, 12, 7, 2, 0, tzinfo=UTC)
    _odds_on_file(tmp_path, monkeypatch, now, "the-odds-api.com", sampled_h_ago=20, asked_h_ago=0.5)
    assert hc.check_data_freshness()["odds_data"]["status"] == "OK"
    _odds_on_file(tmp_path, monkeypatch, now, "the-odds-api.com", sampled_h_ago=50, asked_h_ago=0.5)
    odds = hc.check_data_freshness()["odds_data"]
    assert odds["status"] == "STALE" and odds["age"] == "2.1d ago"


@pytest.mark.parametrize(
    "due, status",
    [(0, "OK"), (3, "STALE"), (None, "STALE")],
    ids=["a break in the calendar", "fixtures to play", "a calendar that cannot be read"],
)
def test_predictions_are_stale_only_when_a_fixture_is_owed_one(tmp_path, monkeypatch, due, status):
    """20 December to 2 January is thirteen days and the horizon is ten.

    For 54 hours no fixture is inside the horizon, the engine writes no file
    (rightly: `match_timing.fixtures_due` is 0) and this check called the last
    one stale after 48; four days of it in the March internationals. A break
    owes no prediction. A calendar that cannot be read is not a break.
    """
    import os
    from datetime import timedelta

    from scripts.utils import match_timing

    now = datetime(2026, 12, 22, 18, 0, tzinfo=UTC)
    upcoming = tmp_path / "upcoming"
    upcoming.mkdir()
    made = (now - timedelta(hours=60)).timestamp()
    (upcoming / "predictions.json").write_text(json.dumps({"predictions": []}))
    os.utime(upcoming / "predictions.json", (made, made))
    monkeypatch.setattr(hc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(hc, "now_utc", lambda: now)
    monkeypatch.setattr(match_timing, "fixtures_due", lambda *a, **k: due)
    predictions = hc.check_data_freshness()["predictions"]
    assert predictions["status"] == status, predictions
    if due == 0:
        assert "no fixture" in predictions["note"]


def test_the_managers_check_is_read(monkeypatch):
    _all_quiet(monkeypatch)
    monkeypatch.setattr(
        hc, "check_managers_on_file", lambda: {"status": "WARNING", "clubs": ["Monza"], "detail": "nobody on file"}
    )
    report = hc.run_health_check()
    assert report["issues"] == [("WARNING", "Managers: nobody on file")]


# --- check_predictions_graded ---------------------------------------------------


def _grading_world(tmp_path, monkeypatch, played, archived):
    """A match table and a prediction archive in tmp. `played`: (date, home,
    away, home goals, away goals); `archived`: (date, home, away)."""
    table = tmp_path / "matches.parquet"
    pd.DataFrame(
        [
            {
                "match_date": day,
                "home_team": home,
                "away_team": away,
                "home_score": float(hg),
                "away_score": float(ag),
                "league": "serie_a",
            }
            for day, home, away, hg, ag in played
        ],
        columns=list(fa.GRADER_COLUMNS),
    ).to_parquet(table, index=False)
    archive = tmp_path / "predictions_archive.json"
    archive.write_text(
        json.dumps(
            {
                f"{home} vs {away}_{day}": {
                    "match": f"{home} vs {away}",
                    "home_team": home,
                    "away_team": away,
                    "date": day,
                    "predicted_outcome": "HOME",
                    "probabilities": {"home": 0.5, "draw": 0.3, "away": 0.2},
                }
                for day, home, away in archived
            }
        )
    )
    monkeypatch.setattr(fa, "MATCHES_PATH", table)
    monkeypatch.setattr(fa, "ARCHIVE_PATH", archive)
    return table, archive


NOON = datetime(2026, 12, 7, 12, 30, tzinfo=UTC)


def test_played_and_graded_and_not_played_yet_is_quiet(tmp_path, monkeypatch):
    _grading_world(
        tmp_path,
        monkeypatch,
        played=[("2026-12-05", "Monza", "Como", 2, 0)],
        archived=[("2026-12-05", "Monza", "Como"), ("2026-12-13", "Inter", "Torino")],
    )
    out = hc.check_predictions_graded(NOON)
    assert out["status"] == "OK" and out["graded"] == 1 and out["archived"] == 2
    assert out["detail"] == "1 of 2 archived prediction(s) graded, 1 not played yet"


def test_a_table_the_grader_cannot_use_is_critical_and_says_why(tmp_path, monkeypatch):
    table, _ = _grading_world(
        tmp_path,
        monkeypatch,
        played=[("2026-12-05", "Monza", "Como", 2, 0)],
        archived=[("2026-12-05", "Monza", "Como")],
    )
    pd.read_parquet(table).drop(columns=["home_score"]).to_parquet(table, index=False)
    out = hc.check_predictions_graded(NOON)
    assert out["status"] == "CRITICAL"
    assert out["detail"] == "no prediction can be graded: matches.parquet has no home_score column"

    table.unlink()
    assert hc.check_predictions_graded(NOON)["detail"] == "no prediction can be graded: matches.parquet is missing"


def test_a_predicted_match_that_never_reached_the_table_is_named_after_its_grace(tmp_path, monkeypatch):
    _grading_world(
        tmp_path,
        monkeypatch,
        played=[("2026-12-05", "Monza", "Como", 2, 0)],
        archived=[
            ("2026-12-05", "Monza", "Como"),
            ("2026-12-05", "Frosinone", "Inter"),
            ("2026-12-06", "Milan", "Parma"),
        ],
    )
    # 12:30 on the 7th: the 5th is past its day and a half, the 6th is not
    out = hc.check_predictions_graded(NOON)
    assert out["status"] == "WARNING" and out["ungraded"] == ["Frosinone vs Inter (2026-12-05)"]
    assert "1 archived prediction(s) for a match dated before 2026-12-06 have no grade" in out["detail"]

    # the same evening it was played: inside the grace, nothing to say
    assert hc.check_predictions_graded(datetime(2026, 12, 6, 23, 0, tzinfo=UTC))["status"] == "OK"

    # a kickoff moved two days is graded by the grader's own window, so it is not named
    _grading_world(
        tmp_path,
        monkeypatch,
        played=[("2026-12-04", "Frosinone", "Inter", 0, 3)],
        archived=[("2026-12-02", "Frosinone", "Inter")],
    )
    assert hc.check_predictions_graded(NOON)["status"] == "OK"


def test_no_archive_is_nothing_to_grade_and_the_table_is_never_opened(tmp_path, monkeypatch):
    table, archive = _grading_world(tmp_path, monkeypatch, played=[("2026-12-05", "Monza", "Como", 2, 0)], archived=[])
    table.unlink()
    out = hc.check_predictions_graded(NOON)
    assert out["status"] == "OK" and out["detail"] == "no prediction archived yet"


# --- no web "sentiment" waits behind a switch ----------------------------------------------------


def test_no_sentiment_waits_behind_a_switch():
    """Two modules (1,780 lines): Gemini / Groq web searches per match scored
    into "fan confidence", "media hype" and a "sentiment edge", and a table of
    motivation / pressure "factors". $73 a month until May, then off behind
    RUN_SENTIMENT; never measured against a result. While off, every
    prediction still carried a `sentiment_analysis` block of 0.5 / 0.5 / 0.5 /
    0.5 / 0.0, the prediction page drew an empty Sentiment card, the monitor
    kept two key probes for it, and setting the variable would have moved a
    parlay leg's score by typed points."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assert not (root / "features" / "sentiment_analysis.py").exists()
    assert not (root / "scripts" / "prediction" / "sentiment_analyzer.py").exists()

    from scripts.pipeline import monitor
    assert not hasattr(monitor, "check_groq_api_key") and not hasattr(monitor, "check_gemini_api_key")
    assert not hasattr(monitor, "check_api_usage")

    for rel in ("scripts/pipeline/run_full_pipeline.py", "scripts/pipeline/monitor.py",
                "scripts/prediction/ensemble_prediction_engine.py", "web/app.py", "web/advisor.py"):
        src = (root / rel).read_text()
        assert "RUN_SENTIMENT" not in src.replace("behind RUN_SENTIMENT for seven months", ""), rel
        assert "sentiment_analysis.json" not in src, rel
        names = {node.id for node in ast.walk(ast.parse(src)) if isinstance(node, ast.Name)}
        assert not {n for n in names if "sentiment" in n.lower()}, rel

    for page in sorted((root / "web" / "templates").glob("*.html")):
        assert "sentiment" not in page.read_text().lower(), page.name


# --- no parlay generator: one engine prices a match ----------------------------------------------


def _slip_bet(match: str, odds: float, prob: float, edge: float) -> dict:
    """A selected bet as `save_bet_slip` writes it: the engine's own row."""
    from dataclasses import asdict

    from scripts.betting.betting_unified import ValueBet

    sharp = round(prob / (1 + edge / 100), 4)
    return asdict(ValueBet(
        match=match, date="2026-12-13", market="O/U 2.5", selection="Over 2.5", model_prob=prob,
        sharp_implied_prob=sharp, edge_pct=edge, raw_edge=round(prob - sharp, 4), best_odds=odds,
        best_bookmaker="Pinnacle", avg_odds=odds, pinnacle_odds=odds, odds_count=5, stake_amount=10.0,
        confidence_tier="STRONG", is_selected=True))


def _a_parlay_report() -> dict:
    """The file the generator left on disk, as it wrote it: listed picks with a
    hit probability and a stake."""
    pick = {"id": "P1", "n_legs": 2, "combined_odds": 3.6, "stake": 12.5, "hit_probability": {"median": 0.48},
            "legs": [{"match": "Inter vs Torino", "market": "totals", "selection": "OVER 2.5", "odds": 1.9},
                     {"match": "Genoa vs Parma", "market": "h2h", "selection": "DRAW", "odds": 3.2}]}
    return {"total_parlays": 1, "categories": {"safe_doubles": [pick]},
            "top_picks": [{"category": "safe_doubles", "parlay": pick}]}


def test_no_parlay_generator_scans_the_slate(tmp_path, monkeypatch, ledger_in_tmp):
    """A second scan of the slate with rules of its own (2,895 lines and a
    316-line tracker): the slip's bets plus "value legs" it priced itself,
    ranked by a typed leg score, with a Monte Carlo "hit probability" and a
    Kelly stake in EUR on /betting and Telegram /parlays. Graded on the match
    record, the 103 listed parlays whose every leg is a played Serie A match
    said 48.2% and won 36.9% (ROI +4.2%, z +0.26); three legs said 54.1% and
    won 24.4%, four said 58.4% and won 0 of 6, "draw specials" said 63.5% and
    won 1 of 16. Its tracker reported "37 settled": 836 of 873 rows were
    pending for ever."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for gone in ("parlay_generator.py", "parlay_tracker.py"):
        assert not (root / "scripts" / "betting" / gone).exists(), gone

    named = re.compile(r"parlay_generator|parlay_tracker|parlay_report\.json|parlay_history|parlay_stats")
    offenders = []
    for folder in ("scripts", "web", "features", "ml", "config", "scraper"):
        for path in (root / folder).rglob("*.py"):
            code = "\n".join(line.split("#", 1)[0] for line in path.read_text().splitlines())
            # prose may say what stood here; code may not open it
            code = re.sub(r'"""(?:.|\n)*?"""', "", code)
            if named.search(code):
                offenders.append(str(path.relative_to(root)))
    assert offenders == []
    for page in sorted((root / "web" / "templates").glob("*.html")):
        assert "parlay" not in page.read_text().lower(), page.name

    # the betting page's payload: no parlay block, whatever is still on disk
    import web.app as W

    upcoming, betting = tmp_path / "upcoming", tmp_path / "betting"
    upcoming.mkdir()
    betting.mkdir()
    (betting / "parlay_report.json").write_text(json.dumps(_a_parlay_report()))
    (upcoming / "unified_bet_slip.json").write_text(json.dumps(
        {"generated_at": "2026-12-12T18:00:00+00:00", "selected_bets": [_slip_bet("Inter vs Torino", 1.9, 0.6, 7.5)]}))
    monkeypatch.setattr(W, "UPCOMING_DIR", upcoming)
    monkeypatch.setattr(W, "BETTING_DIR", betting)
    with W.app.test_client() as client:
        payload = client.get("/api/betting").get_json()
    assert "parlays" not in payload
    assert {"bets", "matches", "market_rules"} <= set(payload)
    assert "hit_probability" not in json.dumps(payload)

    # Telegram: no command, no button, no handler
    from scripts.pipeline import telegram_bot as tb

    assert "parlays" not in tb.ALL_COMMAND_NAMES
    assert tb._command_of_button("🎰 Parlays") is None
    assert "parlays" not in [c for row in tb._KEYBOARD_ROWS for c in row]
    assert not hasattr(tb, "_handle_parlays")
    assert "/parlays" not in tb._handle_start() and "/parlays" not in tb._TELEGRAM_SYSTEM_ADDON

    # a goal or full-time card names a bet, not a listed parlay it was a leg of
    from scripts.betting import live_bet_context as lbc

    assert not hasattr(lbc, "PARLAY_REPORT_PATH") and not hasattr(lbc, "_load_parlay_map")


def test_no_second_scanner_prices_player_props(tmp_path, monkeypatch, ledger_in_tmp):
    """Beside the pick engine stood a second scanner of player props
    (`player_prop_odds.py`: its own fetch of the same prices in two regions,
    eight credits a match) with rules of its own: a name matcher that ended on
    "same surname", an edge against the raw best price, tiers A / B / C typed
    from the edge size, a multiplier on the model's number from twenty settled
    rows, and a Kelly fraction; and a tracker (`prop_tracker.py`) with a ledger
    of its "value bets", shown on /betting as a Props tab with a hypothetical
    Kelly P&L. Its own ledger, 88 settled: the model said 35.6%, the price
    30.8%, they hit 18.2%; one unit each, ROI -54.8% (z -4.8). A player prop is
    a row of the pick engine, on paper until its market clears the promotion
    bar. Deleted the same day, for the same reason: `pnl_history.json`, a row
    of the journal's totals appended at every settling run and read by the chat
    under two keys the rows never had, and the dashboard's reader of
    `data/betting/alerts.json`, a file nothing writes."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for gone in ("scripts/betting/player_prop_odds.py", "scripts/betting/prop_tracker.py", "scripts/utils/ledger.py"):
        assert not (root / gone).exists(), gone

    named = re.compile(
        r"player_prop_odds|prop_tracker|player_prop_value_bets|prop_ledger|prop_performance|player_props_T60"
        r"|pnl_history|[\"']alerts\.json[\"']|bookmaker_goalscorer_odds"
    )
    offenders = []
    for folder in ("scripts", "web", "features", "ml", "config", "scraper"):
        for path in (root / folder).rglob("*.py"):
            code = "\n".join(line.split("#", 1)[0] for line in path.read_text().splitlines())
            # prose may say what stood here; code may not open it
            code = re.sub(r'"""(?:.|\n)*?"""', "", code)
            if named.search(code):
                offenders.append(str(path.relative_to(root)))
    assert offenders == []
    for template in sorted((root / "web" / "templates").glob("*.html")):
        page = template.read_text()
        for drawn in ("renderTabProps", "/api/props", "live/props", "playerPropVBets", "kellyPnl"):
            assert drawn not in page, f"{template.name}: {drawn}"

    # the betting page's payload and the routes: nothing, whatever is still on disk
    import web.app as W

    upcoming, betting = tmp_path / "upcoming", tmp_path / "betting"
    upcoming.mkdir()
    betting.mkdir()
    (upcoming / "player_prop_value_bets.json").write_text(json.dumps({"bets": [
        {"match": "Inter vs Torino", "player": "Lautaro Martinez", "market": "Anytime Goalscorer", "model_prob": 0.52,
         "best_odds": 2.4, "edge_pct": 24.8, "kelly_fraction": 0.1, "tier": "C"}]}))
    (betting / "prop_performance.json").write_text(json.dumps({"total_bets": 88, "roi_pct": -54.8}))
    (upcoming / "unified_bet_slip.json").write_text(json.dumps(
        {"generated_at": "2026-12-12T18:00:00+00:00", "selected_bets": [_slip_bet("Inter vs Torino", 1.9, 0.6, 7.5)]}))
    monkeypatch.setattr(W, "UPCOMING_DIR", upcoming)
    monkeypatch.setattr(W, "BETTING_DIR", betting)
    with W.app.test_client() as client:
        payload = client.get("/api/betting").get_json()
        assert "player_prop_value_bets" not in payload and "kelly_fraction" not in json.dumps(payload)
        assert {"bets", "matches", "market_rules"} <= set(payload)
        for url in ("/api/props/performance", "/api/props/kelly-pnl", "/api/live/props/inter-torino"):
            assert client.get(url).status_code == 404, url
        (betting / "alerts.json").write_text(json.dumps([{"type": "value", "bet": {"match": "Inter vs Torino"}}]))
        dashboard = client.get("/api/dashboard").get_json()
        assert "alerts" not in dashboard and "matches" in dashboard

    # the match clock buys player prices once, for the pick engine (the odds stages' pick markets)
    from scripts.pipeline import scheduler

    # (a "picks" stage is an earlier capture of the same per-event prices, through the pick engine's one fetch)
    assert {stage.get("kind") for stage in scheduler.MATCH_CLOCK_STAGES} <= {None, "odds", "picks"}
    assert not hasattr(scheduler, "_dispatch_player_props_stage")
    import ast
    import inspect
    import textwrap

    stage_code = ast.parse(textwrap.dedent(inspect.getsource(scheduler._dispatch_pick_stage)))
    imported = {(node.module, alias.name) for node in ast.walk(stage_code) if isinstance(node, ast.ImportFrom)
                for alias in node.names}  # fmt: skip
    assert imported == {("scripts.data.odds_fetcher", "fetch_pick_markets")}, "the picks stage buys through one function"


def test_the_advisor_combines_only_bets_of_the_engines_own_slip(tmp_path, monkeypatch, ledger_in_tmp):
    """What stays: a person asks the chat to combine bets, and the tool does the
    arithmetic on the slip's selected bets. With nothing selected it has nothing
    to combine, whatever a generator once listed."""
    from web import advisor

    monkeypatch.setattr(advisor, "UPCOMING_DIR", tmp_path)
    (tmp_path / "parlay_report.json").write_text(json.dumps(_a_parlay_report()))
    (tmp_path / "unified_bet_slip.json").write_text(json.dumps({"selected_bets": []}))
    assert "No value bets in the current bet slip" in json.loads(advisor._tool_build_parlay({"auto_best": 2}))["error"]

    (tmp_path / "unified_bet_slip.json").write_text(json.dumps({"selected_bets": [
        _slip_bet("Inter vs Torino", 1.9, 0.6, 7.5), _slip_bet("Genoa vs Parma", 2.1, 0.55, 5.5),
        _slip_bet("Genoa vs Parma", 1.4, 0.8, 5.2)]}))
    built = json.loads(advisor._tool_build_parlay({"auto_best": 2}))
    parlay = built["parlay"]
    assert [leg["match"] for leg in parlay["legs"]] == ["Inter vs Torino", "Genoa vs Parma"]   # one leg a match
    assert parlay["combined_odds"] == pytest.approx(1.9 * 2.1, abs=0.01)
    assert parlay["combined_probability"] == pytest.approx(0.6 * 0.55, abs=1e-4)
    assert built["placed"] is False

    # its stake: Kelly on the product at the one fraction, under the 2% cap
    from config.settings import PARLAY_KELLY_FRACTION

    odds, prob = parlay["combined_odds"], parlay["combined_probability"]
    kelly = ((odds - 1) * prob - (1 - prob)) / (odds - 1)
    assert parlay["kelly_adjusted"] == pytest.approx(kelly * PARLAY_KELLY_FRACTION, abs=1e-4)
    assert parlay["suggested_stake"] == pytest.approx(kelly * PARLAY_KELLY_FRACTION * parlay["bankroll"], abs=0.01)
    assert 0 < parlay["suggested_stake"] <= round(parlay["bankroll"] * 0.02, 2)
