"""What the 1X2 trainers share: the columns a model never sees, and a
walk-forward over seasons.

``scripts.models.retrain_no_odds_catboost`` (the served 1X2 model) takes
``_strip_meta``; ``scripts.models.train_league`` (a second league's trainer)
takes both. The three-model blend's own trainers lived here until 2026-12-06
(``train_universal``, ``train_rich``, ``train_optimized``, behind
``cli.py ml train / train-rich / optimize / backtest / ablation``): they wrote
``<type>_latest`` files into the served models' folder with no gate, read the
closing prices as inputs by default, and nothing has loaded what they wrote
since the served 1X2 became the gated model alone.
"""

from __future__ import annotations

import logging

import pandas as pd

from ml.config import ValidationConfig, drop_meta
from ml.data import TimeSeriesSplitter
from ml.evaluation import compute_metrics
from ml.models import get_model
from ml.tuning import _compute_sample_weights

log = logging.getLogger(__name__)


def _strip_meta(X: pd.DataFrame) -> pd.DataFrame:
    """Drop metadata columns before training, and deduplicate any repeated columns."""
    out = drop_meta(X)
    # Safety: deduplicate columns (LightGBM rejects duplicates)
    if out.columns.duplicated().any():
        out = out.loc[:, ~out.columns.duplicated()]
    return out


# ---------------------------------------------------------------------------
# Walk-forward CV (now with sample weights + tuned params)
# ---------------------------------------------------------------------------

def walk_forward_validate(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str,
    config: ValidationConfig | None = None,
    params: dict | None = None,
    use_sample_weights: bool = True,
    decay_override: float | None = None,
) -> pd.DataFrame:
    """Run walk-forward cross-validation and return per-fold metrics."""
    config = config or ValidationConfig()
    splitter = TimeSeriesSplitter(config)
    splits = splitter.generate_splits(X["_season"])

    fold_rows: list[dict] = []
    for fold_idx, (train_seasons, test_seasons) in enumerate(splits):
        train_mask = X["_season"].isin(train_seasons)
        test_mask = X["_season"].isin(test_seasons)

        X_train = _strip_meta(X[train_mask])
        y_train = y[train_mask]
        X_test = _strip_meta(X[test_mask])
        y_test = y[test_mask]

        model = get_model(model_type, params)

        fit_kwargs = {}
        if use_sample_weights:
            train_seasons_s = X[train_mask]["_season"] if "_season" in X.columns else None
            fit_kwargs["sample_weight"] = _compute_sample_weights(
                y_train, seasons=train_seasons_s, decay_override=decay_override
            )

        model.fit(X_train, y_train, **fit_kwargs)
        y_proba = model.predict_proba(X_test)

        metrics = compute_metrics(y_test, y_proba)
        fold_rows.append({
            "fold": fold_idx,
            "train": ", ".join(train_seasons),
            "test": ", ".join(test_seasons),
            "n_train": len(X_train),
            "n_test": len(X_test),
            **metrics,
        })

        log.info(
            "Fold %d  test=%s  acc=%.3f  logloss=%.3f  f1_D=%.3f",
            fold_idx, test_seasons, metrics["accuracy"],
            metrics["log_loss"], metrics["f1_D"],
        )

    return pd.DataFrame(fold_rows)
