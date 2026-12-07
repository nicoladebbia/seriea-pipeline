"""Shared JSON I/O utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_MISSING = object()


def load_json_safe(path: Path, default: Any = _MISSING) -> Any:
    """Load JSON file safely. Returns default on failure (empty dict if not specified).

    A failure is a file that is not there, cannot be opened, or does not hold JSON:
    bytes that are not text included (UnicodeDecodeError is a ValueError, like
    JSONDecodeError; it used to escape and take the caller's request with it).
    """
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        pass
    if default is _MISSING:
        return {}
    return default
