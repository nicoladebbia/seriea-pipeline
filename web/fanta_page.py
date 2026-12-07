"""Fanta (`/fanta`): the owner's fantasy team on the redesigned shell.

The page reads the ten `/api/fantacalcio/*` routes as they are (web/app.py).
This module adds the page route and one small read the page cannot do itself:

- `/api/fanta/art`: the crest and kit colour of every Serie A club a fanta file
  names (`web.crests`, the ESPN calendars), and the roster-risk headlines,
  classified by `scripts.fantacalcio.news.risk_hits`: the same reader the
  tracker job pushes its Telegram risk lines from, so the page and the card
  cannot disagree. It reads files only: no fetch, no write.

A headline's link is a feed's text. It reaches a page as an address only when it
is an http(s) one (``web_link``); anything else (javascript:, data:, a relative
path) is dropped here and the page shows the title as text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from flask import Blueprint, jsonify, make_response, render_template

from config.settings import DATA_DIR

fanta_bp = Blueprint("fanta", __name__)

# The fanta files whose rows name a Serie A club (field "team").
_CLUB_FILES = ("xi_advice.json", "svincolati.json", "league_rosters.json", "rivals.json")


def web_link(value: Any) -> str | None:
    """``value`` when it is an http(s) address with a host, else None.

    A news feed's ``<link>`` is whatever the feed said. The page puts it in an
    ``href``, where a ``javascript:`` address runs on a click."""
    if not isinstance(value, str):
        return None
    v = value.strip()
    if not v or any(ord(c) <= 0x20 or 0x7F <= ord(c) <= 0x9F for c in v):
        return None
    try:
        parts = urlsplit(v)
    except ValueError:
        return None
    return v if parts.scheme.lower() in ("http", "https") and parts.netloc else None


def clean_news_links(payload: Any) -> Any:
    """The news cache as the page reads it: each item's link is an http(s)
    address or None. The payload is copied, never changed in place."""
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return payload
    items = [
        {**item, "link": web_link(item.get("link"))} if isinstance(item, dict) else item for item in payload["items"]
    ]
    return {**payload, "items": items}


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
                    "link": web_link(item.get("link")),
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
