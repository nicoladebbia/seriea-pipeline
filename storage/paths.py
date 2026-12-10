"""Centralized path logic for all data artifacts."""

from pathlib import Path

from config.settings import (
    DATA_DIR,  # noqa: F401 - imported from here by build_player_metadata and tests
    FEATURES_DIR,
    MODELS_DIR,
    PARSED_DIR,
)


def ensure_dirs() -> None:
    """Create all required data directories."""
    for d in [PARSED_DIR, FEATURES_DIR, MODELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def parsed_path(table_name: str) -> Path:
    """Return path for a parsed Parquet table (e.g. 'matches', 'player_stats')."""
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    return PARSED_DIR / f"{table_name}.parquet"


def features_path(league: str | None = None) -> Path:
    """Return path for the ML feature table.

    Args:
        league: If specified, return per-league path (e.g. features_serie_a.parquet).
                None returns the combined all-league file (backward compat).
    """
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    if league is None:
        return FEATURES_DIR / "features.parquet"
    return FEATURES_DIR / f"features_{league}.parquet"
