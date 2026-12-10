"""A club's crest and kit colour, as ESPN's own club calendar gives them.

The archive keeps one calendar per club per season
(``data/external/espn/schedules/{season}/{team_id}.json.gz``, written by
``scraper.espn_archive``). Its ``team`` block carries the club's ``logo`` (the
ESPN CDN URL, keyed by the club's ESPN id) and its ``color``. Those two fields
are read as they are: the URL is never built from a pattern here, and a club
with no calendar on file has no crest (None), never a stand-in.

The newest season wins for a club listed in several. The whole archive is
read once (about a second for every season since 2010-11) and read again only
when the set of calendar files changes, so a page that polls costs a glob.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from config.team_names import normalize_team
from scraper.espn_archive import ARCHIVE_DIR, read_gz

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"key": None, "clubs": {}}


def _schedules(root: Path | None) -> list[Path]:
    base = (root or ARCHIVE_DIR) / "schedules"
    if not base.exists():
        return []
    return sorted(base.glob("*/*.json.gz"))


def _club_of(team_id: str, payload: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    team = payload.get("team") or {}
    name = team.get("displayName")
    return (normalize_team(str(name)) if name else None), team


def club_art(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """{club: {"espn_id", "crest", "color"}} for every club with a calendar on file.

    ``color`` is the hex ESPN lists for the club, with its ``#`` (None when it
    lists none). Decoration only: no number on a page is read from it."""
    files = _schedules(root)
    key = (str(root or ARCHIVE_DIR), tuple((f.parent.name, f.name) for f in files))
    with _LOCK:
        if _CACHE["key"] == key:
            return _CACHE["clubs"]
    clubs: dict[str, dict[str, Any]] = {}
    # oldest season first, so the newest calendar of a club is the one kept
    for file in files:
        try:
            payload = read_gz(file)
        except (OSError, ValueError):
            continue
        club, team = _club_of(file.name.split(".")[0], payload)
        if not club:
            continue
        logo = team.get("logo")
        if not logo:
            logos = team.get("logos") or []
            logo = (logos[0] or {}).get("href") if logos and isinstance(logos[0], dict) else None
        color = str(team.get("color") or "").strip().lstrip("#")
        clubs[club] = {
            "espn_id": str(team.get("id") or file.name.split(".")[0]),
            "crest": logo or None,
            "color": f"#{color.lower()}" if len(color) == 6 else None,
        }
    with _LOCK:
        _CACHE["key"], _CACHE["clubs"] = key, clubs
    return clubs


def crest(club: str, root: Path | None = None) -> str | None:
    """The club's crest URL, or None when no calendar of the club is on file."""
    return (club_art(root).get(normalize_team(club)) or {}).get("crest")


def art(club: str, root: Path | None = None) -> dict[str, Any]:
    """{"crest", "color"} for one club; both None when nothing is on file."""
    row = club_art(root).get(normalize_team(club)) or {}
    return {"crest": row.get("crest"), "color": row.get("color")}
