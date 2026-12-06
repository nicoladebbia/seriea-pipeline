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
                "scripts/betting/parlay_generator.py", "scripts/prediction/ensemble_prediction_engine.py",
                "web/app.py", "web/advisor.py"):
        src = (root / rel).read_text()
        assert "RUN_SENTIMENT" not in src.replace("behind RUN_SENTIMENT for seven months", ""), rel
        assert "sentiment_analysis.json" not in src, rel
        names = {node.id for node in ast.walk(ast.parse(src)) if isinstance(node, ast.Name)}
        assert not {n for n in names if "sentiment" in n.lower()}, rel

    for page in ("prediction_detail.html", "betting.html"):
        assert "sentiment" not in (root / "web" / "templates" / page).read_text().lower(), page

