"""Every pre-redesign URL answers a 301 to the page that replaced it.

The map is docs/redesign/architecture.md section 2. Nothing here renders: a
bookmark, a Telegram link or an old advisor answer opens the new page, and the
slug, club or player it named is kept (`/prediction/<slug>` is `/match/<slug>`,
`/team/<name>` is `/league/<club>`, the old dated match URL is the slug and
`?date=`).
"""

from __future__ import annotations

import re
from urllib.parse import quote

from flask import Blueprint, redirect, request

from config.team_names import normalize_team

bp = Blueprint("redirects", __name__)

# path -> where it went. A path with no entry here and no new route is a 404.
REDIRECTS: dict[str, str] = {
    "/predictions": "/",
    "/projections": "/",
    "/proj": "/",
    "/score-projections": "/",
    "/live": "/",  # the live-loop controls are on /system, the live match on /match/<slug>
    "/advisor": "/",  # ⌘K asks the advisor
    "/old": "/",
    "/betting": "/money",
    "/open-bets": "/money",
    "/analytics": "/money",
    "/track-record": "/money",
    "/track": "/money",
    "/performance": "/money",
    "/standings": "/league",
    "/teams": "/league",
    "/players": "/league",
    "/matches": "/league/results",
    "/rosters": "/league/window",
    "/transfers": "/league/window",
    "/fantacalcio": "/fanta",
    "/asta": "/fanta",
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")


def _to(url: str):
    return redirect(url, code=301)


def _static(target: str):
    def go():
        return _to(target)

    return go


for _path, _target in REDIRECTS.items():
    bp.add_url_rule(_path, endpoint="old" + re.sub(r"\W", "_", _path), view_func=_static(_target))


@bp.route("/prediction/<match_slug>")
def old_prediction(match_slug: str):
    """Same slug format as the match page; a `?date=` the old link carried stays."""
    query = request.query_string.decode()
    return _to(f"/match/{quote(match_slug, safe='')}" + (f"?{query}" if query else ""))


@bp.route("/match/<date>/<home_team>/<away_team>")
def old_match(date: str, home_team: str, away_team: str):
    """The dated match URL: the slug is the pair's, `?date=` pins the meeting."""
    pair = f"{normalize_team(home_team)} vs {normalize_team(away_team)}"
    return _to(f"/match/{quote(_slug(pair), safe='')}?date={quote(date, safe='')}")


@bp.route("/team/<team_name>")
def old_team(team_name: str):
    return _to(f"/league/{quote(normalize_team(team_name), safe='')}")


@bp.route("/player/<team_name>/<path:player_name>")
def old_player(team_name: str, player_name: str):
    return _to(f"/league/{quote(normalize_team(team_name), safe='')}/{quote(player_name, safe='')}")
