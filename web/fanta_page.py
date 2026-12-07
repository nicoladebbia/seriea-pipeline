"""Fanta (`/fanta`): the owner's fantasy team on the redesigned shell.

The page reads the ten `/api/fantacalcio/*` routes as they are (web/app.py).
This module adds the page route and one small read the page cannot do itself:

- `/api/fanta/art`: the crest and kit colour of every Serie A club a fanta file
  names (`web.crests`, the ESPN calendars), and the roster-risk headlines,
  classified by `scripts.fantacalcio.news.risk_hits`: the same reader the
  tracker job pushes its Telegram risk lines from, so the page and the card
  cannot disagree. It reads files only: no fetch, no write.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Blueprint, jsonify, make_response, render_template

from config.settings import DATA_DIR

fanta_bp = Blueprint("fanta", __name__)

# The fanta files whose rows name a Serie A club (field "team").
_CLUB_FILES = ("xi_advice.json", "svincolati.json", "league_rosters.json", "rivals.json")


def _read(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _club_names(node: Any, out: set[str]) -> None:
    """Every `team` string under a row that is a player (has `nome`)."""
    if isinstance(node, dict):
        if isinstance(node.get("nome"), str) and isinstance(node.get("team"), str):
            out.add(node["team"])
        for v in node.values():
            _club_names(v, out)
    elif isinstance(node, list):
        for v in node:
            _club_names(v, out)


def club_art_for(fanta_dir: Path, art_of=None) -> dict[str, dict[str, Any]]:
    """{club as the fanta files spell it: {"crest", "color"}}.

    A club with no ESPN calendar on file gets None for both (the page shows
    its initial), never a guessed crest."""
    if art_of is None:
        from web.crests import art as art_of
    names: set[str] = set()
    for name in _CLUB_FILES:
        data = _read(fanta_dir / name)
        if data is not None:
            _club_names(data, names)
    return {n: art_of(n) for n in sorted(names)}


def risk_alerts(news_path: Path) -> dict[str, Any]:
    """The cached headlines that are a roster risk, one row per (player, category).

    `state` says which of "no news file yet" (`missing`), "could not read it"
    (`unreadable`) and `ok` happened: an empty list alone cannot."""
    if not news_path.exists():
        return {"state": "missing", "items": []}
    data = _read(news_path)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return {"state": "unreadable", "items": []}
    from scripts.fantacalcio.news import risk_hits

    rows = []
    for item in data["items"]:
        if not isinstance(item, dict):
            continue
        for player, category in risk_hits(item):
            rows.append(
                {
                    "player": player,
                    "category": category,
                    "title": item.get("title"),
                    "link": item.get("link"),
                    "source": item.get("source"),
                    "published": item.get("published") or item.get("seen_at"),
                }
            )
    rows.sort(key=lambda r: r.get("published") or "", reverse=True)
    return {"state": "ok", "items": rows, "generated_at": data.get("generated_at")}


@fanta_bp.route("/fanta")
def fanta_page():
    """Fanta: who to field this round, the market, the league."""
    resp = make_response(render_template("fanta.html", section="fanta"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@fanta_bp.route("/api/fanta/art")
def api_fanta_art():
    fanta_dir = DATA_DIR / "fantacalcio"
    return jsonify({"clubs": club_art_for(fanta_dir), "risks": risk_alerts(fanta_dir / "news.json")})
