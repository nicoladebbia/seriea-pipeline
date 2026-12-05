"""Shared fixtures for the Serie A pipeline test suite."""

import os
import sys
from pathlib import Path

import pytest
import numpy as np
import pandas as pd

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# No test may reach a real notification channel. notify() already refuses
# under pytest (PYTEST_CURRENT_TEST); this env flag reaches children spawned by
# a test, which pytest's per-test variable also does but only while a test runs.
os.environ.setdefault("NOTIFY_DISABLED", "1")


# ---------------------------------------------------------------------------
# Markers registration
# ---------------------------------------------------------------------------

def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "integration: integration tests (may touch disk/data)")
    config.addinivalue_line("markers", "slow: tests that take >30 seconds")


# ---------------------------------------------------------------------------
# Sample data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def features_df():
    """Load a session-scoped sample of features.parquet (first 300 rows).

    Skips the entire test if the file does not exist on disk.
    """
    from config.settings import DATA_DIR

    path = DATA_DIR / "features" / "features.parquet"
    if not path.exists():
        pytest.skip("features.parquet not found -- data not built yet")

    df = pd.read_parquet(path)
    df = df.sort_values("match_date").reset_index(drop=True)
    # Return first 300 rows for speed; enough for meaningful tests
    return df.head(300).copy()


@pytest.fixture(scope="session")
def full_features_df():
    """Load the full features.parquet (session-scoped, read once).

    Skips if file does not exist.
    """
    from config.settings import DATA_DIR

    path = DATA_DIR / "features" / "features.parquet"
    if not path.exists():
        pytest.skip("features.parquet not found -- data not built yet")

    df = pd.read_parquet(path)
    return df.sort_values("match_date").reset_index(drop=True)


@pytest.fixture
def sample_matches_df():
    """Create a minimal synthetic matches DataFrame for unit-level tests."""
    np.random.seed(42)
    n = 50
    teams = ["Inter", "Milan", "Juventus", "Roma", "Napoli",
             "Lazio", "Atalanta", "Fiorentina", "Torino", "Bologna"]
    home_teams = np.random.choice(teams, size=n)
    away_teams = np.random.choice(teams, size=n)
    # Ensure no team plays itself
    for i in range(n):
        while away_teams[i] == home_teams[i]:
            away_teams[i] = np.random.choice(teams)

    df = pd.DataFrame({
        "match_id": [f"match_{i}" for i in range(n)],
        "season": ["2024-2025"] * n,
        "match_date": pd.date_range("2024-08-18", periods=n, freq="7D"),
        "home_team": home_teams,
        "away_team": away_teams,
        "home_score": np.random.randint(0, 4, size=n),
        "away_score": np.random.randint(0, 4, size=n),
    })
    results = []
    for _, row in df.iterrows():
        if row["home_score"] > row["away_score"]:
            results.append("H")
        elif row["home_score"] == row["away_score"]:
            results.append("D")
        else:
            results.append("A")
    df["result"] = results
    return df


@pytest.fixture
def sample_prediction():
    """A single prediction dict matching the pipeline's output format."""
    return {
        "match": "Inter vs Milan",
        "home_team": "Inter",
        "away_team": "Milan",
        "date": "2026-02-09",
        "predicted_outcome": "Home Win",
        "probabilities": {
            "home": 0.48,
            "draw": 0.27,
            "away": 0.25,
        },
        "confidence": "HIGH",
        "factors": {
            "home_factors": ["home_favorite", "big_stadium"],
            "away_factors": [],
            "neutral_factors": ["derby"],
        },
    }


@pytest.fixture
def sample_odds():
    """Sample odds dict for a single match (multi-bookmaker)."""
    return {
        "Inter vs Milan": {
            "bookmakers": [
                {
                    "bookmaker": "Pinnacle",
                    "home": 2.10, "draw": 3.30, "away": 3.80,
                },
                {
                    "bookmaker": "Bet365",
                    "home": 2.15, "draw": 3.40, "away": 3.90,
                },
                {
                    "bookmaker": "Unibet",
                    "home": 2.12, "draw": 3.35, "away": 3.85,
                },
            ],
        },
    }


@pytest.fixture
def ledger_in_tmp(tmp_path, monkeypatch):
    """The whole ledger in tmp_path: its journal and the caches rebuilt from it.

    ledger.rebuild_caches() runs at the end of EVERY settlement path and reads
    the ledger module's own JOURNAL_PATH, so redirecting bet_journal alone left
    it rebuilding the real bankroll.json / history.json. Same file name as the
    journal redirects use, so both modules agree on one journal, as in production.
    """
    from scripts.betting import ledger as _ledger
    for name, fname in (("JOURNAL_PATH", "bet_journal.json"), ("BANKROLL_PATH", "bankroll.json"),
                        ("HISTORY_PATH", "history.json"), ("STATE_JSON_PATH", "bankroll_state.json")):
        monkeypatch.setattr(_ledger, name, tmp_path / fname)
    return tmp_path


@pytest.fixture
def engine_artifacts_in_tmp(tmp_path, monkeypatch):
    """A test that builds the prediction engine (or calls run_predictions) asks
    for this. The engine writes as it loads: the player-xG profiles and the
    formation database are rebuilt and SAVED on every init, each prediction is
    appended to the prediction ledger, and a run with fixtures on disk goes on
    to write current_form.json, weather.json and predictions.json. Every JSON
    the modules below write under data/ lands at the same relative path under
    tmp_path instead. Only the writes move: the engine still reads whatever
    real data is on disk. (A writer this list misses is refused by the
    tripwire and named in the failure; add its module here.)"""
    import importlib

    from config import settings as _settings
    from ml import correction_layer as _cl

    out = tmp_path / "engine_data"
    real = Path(_settings.DATA_DIR)

    def _write_under_tmp(path, *args, **kwargs):
        path = Path(path)
        if path.is_relative_to(real):
            path = out / path.relative_to(real)
        return _settings.atomic_write_json(path, *args, **kwargs)

    for name in ("features.formation_analysis", "features.player_xg_model",
                 "scripts.prediction.ensemble_prediction_engine", "scripts.prediction.predict_unified",
                 "scripts.prediction.current_form_calculator", "scripts.prediction.weather_integration",
                 "scripts.prediction.referee_integration"):
        monkeypatch.setattr(importlib.import_module(name), "atomic_write_json", _write_under_tmp)
    monkeypatch.setattr(_cl, "PREDICTION_LEDGER_PATH", out / "predictions" / "prediction_ledger.jsonl")
    return out


@pytest.fixture(autouse=True)
def _risk_state_isolated(tmp_path, monkeypatch):
    """risk_state.json is rewritten by every check_risk_gates() call, and a
    plain read reaches one (ledger.get_metrics -> alerts -> the gates). The
    live file flipped from reduce_stakes=true to false after a suite run."""
    from scripts.betting import risk_controls as _rc
    monkeypatch.setattr(_rc, "RISK_STATE_PATH", tmp_path / "risk_state.json")


@pytest.fixture(autouse=True)
def _promotion_state_isolated(tmp_path, monkeypatch):
    """market_promotion.json is rewritten after every settle; a test that
    settles picks must never write the real one (2026-07-13 ledger drift was
    exactly this class of leak, on bankroll.json)."""
    from scripts.betting import market_promotion as _mp
    monkeypatch.setattr(_mp, "STATE_PATH", tmp_path / "market_promotion.json")


@pytest.fixture(autouse=True)
def _sofascore_cooldown_isolated(tmp_path, monkeypatch):
    """The shared Sofascore cooldown is a file under data/monitoring; a test
    that exercises a 403 must park a temp dir, never the live ingest."""
    from scraper import sofascore_client as _sc
    monkeypatch.setattr(_sc, "COOLDOWN_DIR", tmp_path / "sofascore_cooldown")
    monkeypatch.setattr(_sc, "_LAST_STATUS", None)
    monkeypatch.setattr(_sc, "_sessions", {})
    yield


@pytest.fixture(autouse=True)
def _no_real_notifications(monkeypatch):
    """Tripwire behind notify's own pytest guard: if that guard is ever removed,
    the test that reaches a transport fails loudly instead of posting to
    Telegram (2026-09-06: 101 real "Matchweek 3" cards from one afternoon of
    test runs)."""
    from scripts.pipeline import notify as _n

    originals = (_n._notify_telegram, _n._notify_macos)

    def _trip(*a, **k):
        raise AssertionError("test reached a real notification transport")

    monkeypatch.setattr(_n, "_notify_telegram", _trip)
    monkeypatch.setattr(_n, "_notify_macos", _trip)
    yield originals  # a test of the transports themselves requests this fixture
