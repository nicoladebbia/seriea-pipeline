"""Model persistence: save a trained model with its metadata, versioned."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict

from config.settings import MODELS_DIR, atomic_write_json
from ml.config import MODEL_EXTENSIONS

log = logging.getLogger(__name__)


def _timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S")


def save_model(
    model: Any,
    variant: str,
    model_type: str,
    feature_names: list[str],
    metrics: Dict[str, Any] | None = None,
) -> Path:
    """Save model artifact + metadata JSON.

    Saves both a versioned copy (with timestamp) and a _latest symlink/copy.
    """
    save_dir = MODELS_DIR / variant
    save_dir.mkdir(parents=True, exist_ok=True)

    ext = MODEL_EXTENSIONS.get(model_type, ".pkl")
    ts = _timestamp()

    # Save versioned model
    versioned_path = save_dir / f"{model_type}_{ts}{ext}"
    model.save(str(versioned_path))

    # Save _latest (overwrite)
    latest_path = save_dir / f"{model_type}_latest{ext}"
    model.save(str(latest_path))

    saved_at = datetime.now(UTC).isoformat()
    # Safely extract feature importance (not all wrappers support this)
    try:
        feat_imp = model.get_feature_importance()
    except (AttributeError, TypeError):
        feat_imp = {}
    metadata = {
        "model_type": model_type,
        "variant": variant,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "saved_at": saved_at,
        "version": ts,
        "metrics": metrics or {},
        "feature_importance": feat_imp,
    }

    # Save versioned metadata
    meta_versioned = save_dir / f"{model_type}_{ts}_metadata.json"
    atomic_write_json(meta_versioned, metadata, indent=2)

    # Save _latest metadata (overwrite)
    meta_latest = save_dir / f"{model_type}_metadata.json"
    atomic_write_json(meta_latest, metadata, indent=2)

    log.info("Saved %s (%s) v%s to %s", model_type, variant, ts, latest_path)
    return latest_path
