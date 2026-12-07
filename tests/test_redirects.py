"""Every pre-redesign URL is a 301 to the page that replaced it (docs/redesign/architecture.md
section 2), and nothing the new pages draw still points at an old one."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import web.app as W
from web.redirects import REDIRECTS

ROOT = Path(W.__file__).parent


@pytest.fixture(scope="module")
def client():
    return W.app.test_client()


def test_the_map_is_the_architectures():
    assert REDIRECTS == {
        "/predictions": "/",
        "/projections": "/",
        "/proj": "/",
        "/score-projections": "/",
        "/live": "/",
        "/advisor": "/",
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


@pytest.mark.parametrize(("old", "new"), sorted(REDIRECTS.items()))
def test_an_old_page_is_a_301_to_its_new_page(client, old, new):
    answer = client.get(old)
    assert answer.status_code == 301, old
    assert answer.headers["Location"] == new
    landed = client.get(new)
    assert landed.status_code == 200 and b"</html>" in landed.data, new


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # the slug format is the same: /prediction/<slug> is /match/<slug>
        ("/prediction/inter-vs-milan", "/match/inter-vs-milan"),
        # ...and a query the old link carried stays (?date= pins one meeting of a pair)
        ("/prediction/inter-vs-milan?date=2026-12-13", "/match/inter-vs-milan?date=2026-12-13"),
        # the dated match page: the pair's slug, the date as the query
        ("/match/2026-12-13/Inter/Milan", "/match/inter-vs-milan?date=2026-12-13"),
        ("/match/2026-12-13/Inter/AC%20Milan", "/match/inter-vs-milan?date=2026-12-13"),
        # a club is resolved the way the League page resolves it
        ("/team/Inter", "/league/Inter"),
        ("/team/AC%20Milan", "/league/Milan"),
        ("/team/Internazionale", "/league/Inter"),
        # a player keeps his name, and his club is resolved the same way
        ("/player/Inter/Lautaro%20Mart%C3%ADnez", "/league/Inter/Lautaro%20Mart%C3%ADnez"),
        ("/player/Cagliari/M'Bala%20Nzola", "/league/Cagliari/M%27Bala%20Nzola"),
        ("/player/AC%20Milan/Rafael%20Le%C3%A3o", "/league/Milan/Rafael%20Le%C3%A3o"),
    ],
)
def test_an_old_page_that_names_something_keeps_what_it_named(client, old, new):
    answer = client.get(old)
    assert answer.status_code == 301, old
    assert answer.headers["Location"] == new


def test_every_target_of_a_parametrised_redirect_is_a_page_the_app_renders(client):
    for target in ("/match/inter-vs-milan", "/league/Inter", "/league/Inter/Lautaro%20Mart%C3%ADnez"):
        answer = client.get(target)
        assert answer.status_code == 200 and b"</html>" in answer.data, target


def test_the_old_templates_and_scripts_stay_deleted():
    """Every GET page of the app is a new page, a League tab or a redirect (the page list is
    tests/test_pipeline.py's); the old design's templates, scripts and styles do not come back."""
    assert {p.name for p in (ROOT / "templates").glob("*.html")} == {
        "fanta.html",
        "league.html",
        "league_club.html",
        "league_player.html",
        "match_night.html",
        "money.html",
        "shell.html",
        "system.html",
        "today.html",
    }
    assert not (ROOT / "templates" / "components").exists()
    assert {p.name for p in (ROOT / "static" / "js").glob("*.js")} == {"marked.min.js", "notturna.js"}
    assert {p.name for p in (ROOT / "static" / "css").glob("*.css")} == {"notturna.css"}


def test_no_new_page_links_to_an_old_url():
    """A link inside the new pages goes to the new page, not through a redirect."""
    old = tuple(REDIRECTS) + ("/team/", "/player/", "/prediction/")
    text = {p.name: p.read_text() for p in (ROOT / "templates").glob("*.html")}
    text["notturna.js"] = (ROOT / "static" / "js" / "notturna.js").read_text()
    for name, source in text.items():
        for link in re.findall(r"""(?:href=|url:|N\.url|location(?:\.href)?\s*=)\s*[(\s]*["'`](/[^"'`$?#]*)""", source):
            assert link not in old and not link.startswith(old[-3:]), f"{name} links to the old {link}"
