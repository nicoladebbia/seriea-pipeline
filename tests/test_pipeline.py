"""The pipeline end to end, at smoke-test depth: its modules import, every
dashboard page answers, and a prediction run gives one well-formed line per
fixture.

Until 2026-12-05 this file and six like it recorded a failed check in a list
and printed it; nothing asserted, so pytest reported 62 passes over 22 failed
checks (three routes deleted long ago, a scheduler path that never existed, a
results file no trainer writes). A check here fails the test.
"""

import importlib
import json
from datetime import datetime

import pytest

from config.settings import DATA_DIR

PIPELINE_MODULES = [
    "config.settings",
    "scripts.data.odds_fetcher",
    "scripts.models.over_under_model",
    "scripts.prediction.weather_integration",
    "scripts.prediction.referee_integration",
    "scripts.prediction.current_form_calculator",
    "scripts.prediction.ai_reasoning",
    "scripts.pipeline.scheduler",
    "scripts.utils.error_handling",
    "features.bankroll_manager",
    "web.app",
]

# Every page in the sidebar, plus the pages a card links to.
DASHBOARD_PAGES = [
    "/",
    "/betting",
    "/open-bets",
    "/analytics",
    "/performance",
    "/track-record",
    "/predictions",
    "/projections",
    "/matches",
    "/live",
    "/standings",
    "/teams",
    "/players",
    "/rosters",
    "/transfers",
    "/fantacalcio",
    "/advisor",
    "/system",
]


@pytest.mark.parametrize("module", PIPELINE_MODULES)
def test_a_module_the_pipeline_runs_imports(module):
    """A renamed helper took the Telegram bot down for eight days on an
    ImportError nobody saw (CLAUDE.md, 2026-05-01)."""
    importlib.import_module(module)


@pytest.fixture(scope="module")
def client():
    from web.app import app

    return app.test_client()


@pytest.mark.parametrize("page", DASHBOARD_PAGES)
def test_a_dashboard_page_answers(client, page):
    response = client.get(page)
    assert response.status_code == 200, f"{page} answered {response.status_code}"
    assert b"</html>" in response.data, f"{page} did not render a whole page"


def test_the_page_list_is_every_page_the_app_serves():
    """A new page gets its line above; a deleted one loses it."""
    from web.app import app

    aliases = {"/proj", "/score-projections", "/fanta", "/asta", "/track"}
    served = {
        rule.rule
        for rule in app.url_map.iter_rules()
        if "GET" in rule.methods
        and not rule.arguments
        and not rule.rule.startswith(("/api/", "/static", "/favicon.ico"))  # the icon is a file, not a page
        and rule.rule not in aliases
    }
    assert served == set(DASHBOARD_PAGES)


def test_the_health_endpoint_states_a_status(client):
    response = client.get("/api/health")
    assert response.status_code in (200, 503)
    assert response.get_json()["status"]


def test_a_prediction_run_gives_one_well_formed_line_per_fixture(engine_artifacts_in_tmp, monkeypatch):
    """The real engine over the fixtures on disk; only its writes and its
    forecast request are moved."""
    from scripts.prediction import ensemble_prediction_engine, predict_unified, weather_integration

    if not (DATA_DIR / "features" / "features_serie_a.parquet").exists():
        pytest.skip("no feature frame on disk")
    fixtures = predict_unified.load_upcoming_matches()
    if not fixtures:
        pytest.skip("no fixture is waiting to be predicted")
    monkeypatch.setattr(weather_integration, "get_weather_forecast", lambda *args, **kwargs: None)

    written = ensemble_prediction_engine.run_ensemble_predictions()
    predictions = written.get("predictions") or []

    assert predictions, f"{len(fixtures)} fixtures on disk and no prediction came back"
    sources = written["one_x_two_sources"]
    assert set(sources) <= {"model", "stand_in"} and sum(sources.values()) == len(predictions), sources
    for prediction in predictions:
        match = prediction.get("match")
        assert match and " vs " in match
        assert prediction.get("predicted_outcome"), match
        # the 1X2 on the row is the model's (or its named stand-in), never a blend with the price
        assert set(prediction["weights_applied"]) <= {"ml", "xg", "player_xg"}, (match, prediction["weights_applied"])
        assert prediction["one_x_two_source"] in ("model", "stand_in"), match
        assert prediction["confidence_level"] == ensemble_prediction_engine.confidence_level(prediction["confidence"])
        probabilities = prediction["probabilities"]
        values = [probabilities[side] for side in ("home", "draw", "away")]
        assert all(0.0 <= value <= 1.0 for value in values), (match, probabilities)
        assert sum(values) == pytest.approx(1.0, abs=0.01), (match, probabilities)
    assert len({prediction["match"] for prediction in predictions}) == len(predictions), "a fixture was predicted twice"

    # ... and the run handed the file it wrote to the prediction archive: every
    # fixture still to be played has the forecast of THIS run on file. (Three
    # runs archived before they wrote and the T-30 run not at all, so the
    # forecast on the confirmed line-ups was never the one kept.)
    made = datetime.fromisoformat(written["generated_at"])
    to_play = [p for p in predictions if p.get("commence_time")
               and datetime.fromisoformat(p["commence_time"].replace("Z", "+00:00")) > made]
    if to_play:
        archive = json.loads((engine_artifacts_in_tmp / "upcoming" / "predictions_archive.json").read_text())
        for prediction in to_play:
            row = archive[f"{prediction['match']}_{str(prediction['date'])[:10]}"]
            assert row["made_at"] == written["generated_at"], prediction["match"]
            assert row["probabilities"] == pytest.approx(prediction["probabilities"]), prediction["match"]
