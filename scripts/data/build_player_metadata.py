#!/usr/bin/env python3
"""Rebuild ``data/features/player_metadata.json`` from the ESPN player directory.

Feeds the bio block of the player pages (``/players`` and
``/player/<team>/<name>`` -> ``web/app.py`` -> ``player.html``): date of birth,
height, nationality, position.

The source is ``data/external/espn/players.parquet``, one row per player of the
match record, written by ``scripts.data.build_espn_record`` from ESPN's athlete
profiles. Keys are the record's own player ids, the ones
``player_match_stats.parquet`` carries, so the page finds a bio by the id of
the row it is showing. No network.

Until 2026-12 this walked Sofascore match JSONs. Those files and their ids are
gone with the Sofascore record: the builder found no player, refused to write,
logged an ERROR on every matchday pass, and the page had no bios at all.

Design notes
------------
* **Date of birth is stored, not age.** A stored ``age`` int is correct only on
  the day it is written. Readers derive age from ``date_of_birth`` at request
  time; ``age`` is a convenience copy for a consumer that has not moved over.
* **A field ESPN does not record is absent**, never 0 or "": ESPN writes a
  height of 0 for "not recorded" and the directory already holds that as blank.
* **No market value.** ESPN has none, and the Sofascore figure this file used
  to carry was whatever Sofascore served on the day a match JSON was fetched.
"""

from __future__ import annotations

import logging
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import atomic_write_json  # noqa: E402
from storage.paths import DATA_DIR  # noqa: E402

log = logging.getLogger(__name__)

OUT_PATH = DATA_DIR / "features" / "player_metadata.json"
DIRECTORY_PATH = DATA_DIR / "external" / "espn" / "players.parquet"
DIRECTORY_COLUMNS = ["player_id", "player_name", "position", "date_of_birth", "height_cm", "citizenship", "last_team"]


def _age_from_dob(dob_iso: str, on: date | None = None) -> int | None:
    try:
        born = datetime.strptime(dob_iso, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None
    on = on or datetime.now(UTC).date()
    return on.year - born.year - ((on.month, on.day) < (born.month, born.day))


def _text(value: object) -> str | None:
    """A non-empty string, or None for a blank cell of any kind."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def build() -> dict[str, dict]:
    """One record per player of the directory, keyed by player id."""
    try:
        people = pd.read_parquet(DIRECTORY_PATH, columns=DIRECTORY_COLUMNS)
    except (OSError, ValueError, KeyError) as exc:
        log.warning("Player directory not readable at %s: %s", DIRECTORY_PATH, exc)
        return {}

    meta: dict[str, dict] = {}
    for row in people.to_dict("records"):
        if pd.isna(row["player_id"]):
            continue
        rec: dict[str, object] = {}
        for key, column in (
            ("name", "player_name"),
            ("position", "position"),
            ("nationality", "citizenship"),
            ("team", "last_team"),
        ):
            text = _text(row.get(column))
            if text:
                rec[key] = text
        born = _text(row.get("date_of_birth"))
        if born and _age_from_dob(born[:10]) is not None:
            rec["date_of_birth"] = born[:10]
            rec["age"] = _age_from_dob(born[:10])  # convenience copy; readers derive it
        height = pd.to_numeric(row.get("height_cm"), errors="coerce")
        if pd.notna(height) and height > 0:
            rec["height"] = int(round(float(height)))
        meta[str(int(row["player_id"]))] = rec
    return meta


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    meta = build()
    if not meta:
        log.error("No players extracted — refusing to overwrite %s", OUT_PATH)
        return 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(OUT_PATH, meta, ensure_ascii=False, separators=(",", ":"))

    filled = lambda k: sum(1 for r in meta.values() if r.get(k))  # noqa: E731
    log.info(
        "Wrote %d players -> %s (dob %.1f%%, height %.1f%%, nationality %.1f%%)",
        len(meta),
        OUT_PATH,
        100 * filled("date_of_birth") / len(meta),
        100 * filled("height") / len(meta),
        100 * filled("nationality") / len(meta),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
