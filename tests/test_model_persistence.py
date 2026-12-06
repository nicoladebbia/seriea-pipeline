"""``ml.persistence.save_model``: the card a second league's trainer writes.

``scripts.models.train_league`` is its one caller, and
``ensemble_prediction_engine._load_league_model`` reads the files back for a
league other than Serie A. What is pinned is the file contract: the model
under ``<type>_latest`` and a dated copy, and a card that holds the input
list, the model type and the metrics exactly as they were handed over.
"""

from __future__ import annotations

import json

import pytest

import ml.persistence as persistence
from ml.config import MODEL_EXTENSIONS
from ml.persistence import save_model


class _Model:
    def save(self, path: str) -> None:
        with open(path, "w") as f:
            f.write("stub")

    def get_feature_importance(self):
        return {"home_elo": 1.0}


class _ModelWithNoImportance(_Model):
    def get_feature_importance(self):
        raise AttributeError("this wrapper keeps none")


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    # save_model resolves the module's own name: patching config.settings would not move the write
    monkeypatch.setattr(persistence, "MODELS_DIR", tmp_path)
    return tmp_path


def test_the_card_holds_what_it_was_given_and_the_model_is_on_file_twice(models_dir):
    metrics = {
        "accuracy": 0.4,
        "log_loss": 1.02,
        "holdout_season": "2026-2027",
        "n_holdout": 10,
        "holdout_reliable": False,
    }
    latest = save_model(_Model(), "premier_league", "catboost", ["home_elo", "away_elo"], metrics)

    folder = models_dir / "premier_league"
    ext = MODEL_EXTENSIONS["catboost"]
    assert latest == folder / f"catboost_latest{ext}" and latest.read_text() == "stub"
    card = json.loads((folder / "catboost_metadata.json").read_text())
    assert card["model_type"] == "catboost" and card["variant"] == "premier_league"
    assert card["feature_names"] == ["home_elo", "away_elo"] and card["n_features"] == 2
    assert card["metrics"] == metrics, "a sample size or a flag beside the numbers is kept as written"
    assert card["feature_importance"] == {"home_elo": 1.0}
    # the dated copy: the same model and the same card under the card's own version
    assert (folder / f"catboost_{card['version']}{ext}").read_text() == "stub"
    assert json.loads((folder / f"catboost_{card['version']}_metadata.json").read_text()) == card


def test_a_model_that_keeps_no_importance_is_saved_with_none(models_dir):
    save_model(_ModelWithNoImportance(), "premier_league", "xgboost", ["home_elo"])
    card = json.loads((models_dir / "premier_league" / "xgboost_metadata.json").read_text())
    assert card["feature_importance"] == {} and card["metrics"] == {}
