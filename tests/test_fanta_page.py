"""Fanta (`/fanta`, web/fanta_page.py and web/templates/fanta.html).

The page reads the ten /api/fantacalcio/* routes unchanged; these tests hold
the page's own parts: the route and its section, the one read it adds
(crests and the roster-risk headlines, through the tracker's own risk reader),
and the page's pure functions run in node on the payload shapes on disk:
the START HERE state, a vote that is empty and never 0, and a ledger of
another season that is never shown as this one's.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

import web.app as W
import web.fanta_page as F
from tests.test_page_scripts_parse import _function_source, _inline_scripts

NODE = shutil.which("node")


def test_fanta_is_the_redesigned_page_and_the_old_urls_redirect_to_it():
    with W.app.test_client() as client:
        new = client.get("/fanta").get_data(as_text=True)
        old = [client.get(path) for path in ("/fantacalcio", "/asta")]
    assert 'id="f-pitch"' in new and 'role="tablist"' in new
    # the shell marks the section the route names
    assert 'aria-current="page">Fanta' in new.replace("\n", "")
    assert [r.status_code for r in old] == [301, 301] and all(r.headers["Location"].endswith("/fanta") for r in old)


def test_the_club_art_covers_every_club_a_fanta_file_names(tmp_path):
    (tmp_path / "xi_advice.json").write_text(json.dumps({"xi": [{"nome": "Dimarco", "team": "Inter"}]}))
    (tmp_path / "league_rosters.json").write_text(
        json.dumps({"teams": {"A": {"roster": [{"nome": "Meret", "team": "Napoli"}]}}})
    )
    (tmp_path / "svincolati.json").write_text("{not json")  # unreadable: skipped, not fatal
    art = F.club_art_for(tmp_path, art_of=lambda n: {"crest": f"c/{n}", "color": None})
    assert art == {"Inter": {"crest": "c/Inter", "color": None}, "Napoli": {"crest": "c/Napoli", "color": None}}


def test_a_risk_is_the_tracker_readers_verdict_and_an_unreadable_file_says_so(tmp_path):
    path = tmp_path / "news.json"
    assert F.risk_alerts(path) == {"state": "missing", "items": []}
    path.write_text("{cut off")
    assert F.risk_alerts(path)["state"] == "unreadable"
    path.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-07T10:00:00+00:00",
                "items": [
                    {
                        "title": "Simeone, lesione al flessore: salta il Milan",
                        "desc": "",
                        "players": ["Simeone"],
                        "link": "https://x/1",
                        "source": "Tuttosport",
                        "published": "2026-12-07T09:00:00+00:00",
                    },
                    # the surname only in the body: somebody else's story, no alert
                    {
                        "title": "Il Torino si ferma",
                        "desc": "Simeone in panchina",
                        "players": ["Simeone"],
                        "link": "https://x/2",
                        "source": "Tuttosport",
                    },
                    {"title": "Adams in gol", "desc": "", "players": ["Adams A."], "link": "https://x/3"},
                ],
            }
        )
    )
    out = F.risk_alerts(path)
    assert out["state"] == "ok"
    assert [(r["player"], r["category"], r["link"]) for r in out["items"]] == [("Simeone", "infortunio", "https://x/1")]


def test_the_art_endpoint_reads_the_fanta_folder(tmp_path, monkeypatch):
    fanta = tmp_path / "fantacalcio"
    fanta.mkdir()
    (fanta / "xi_advice.json").write_text(json.dumps({"xi": [{"nome": "X", "team": "Pisa"}]}))
    monkeypatch.setattr(F, "DATA_DIR", tmp_path)
    monkeypatch.setattr("web.crests.art", lambda n: {"crest": None, "color": None})
    with W.app.test_client() as client:
        body = client.get("/api/fanta/art").get_json()
    assert body["clubs"] == {"Pisa": {"crest": None, "color": None}}
    assert body["risks"] == {"state": "missing", "items": []}


# ---------------------------------------------------------------------------
# the page's own functions, run in node
# ---------------------------------------------------------------------------

FUNCTIONS = ["seasonTotals", "headState", "fixtureOf", "voteFor", "matchState", "ledgerRows", "ppSource", "fmt"]


def _run(tmp_path, body: str):
    with W.app.test_client() as client:
        html = client.get("/fanta").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    lib = "\n".join(_function_source(script, name) for name in FUNCTIONS)
    prelude = (
        "const N = {has: (x) => x !== null && x !== undefined && x !== '' "
        "&& !(typeof x === 'number' && Number.isNaN(x))};\nconst MATCH_MS = 115 * 60000;\n"
    )
    (tmp_path / "t.js").write_text(prelude + lib + "\n" + body)
    run = subprocess.run([NODE, str(tmp_path / "t.js")], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1500]
    return json.loads(run.stdout)


ADV = {
    "round": 15,
    "module": "3-4-3",
    "total": 57.75,
    "first_kickoff": 2_000_000,
    "locked": False,
    "pin": {"status": "provisional", "pins_at": 1_900_000},
    "xi": [{"nome": "Dimarco", "team": "Inter", "R": "D"}, {"nome": "Terracciano", "team": "Milan", "R": "P"}],
    "round_context": {
        "fixtures": [
            {"home": "Frosinone", "away": "Inter", "ts": 2_000_000},
            {"home": "Milan", "away": "Parma", "ts": 2_100_000},
        ]
    },
}


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_start_here_follows_the_advices_own_state(tmp_path):
    out = _run(
        tmp_path,
        f"""
const adv = {json.dumps(ADV)};
const pinned = {{...adv, pin: {{status: "pinned", swaps: [{{out: "A", in: "B"}}, {{out: "C"}}]}}}};
const locked = {{...adv, locked: true, pin: {{status: "locked"}}}};
process.stdout.write(JSON.stringify({{
  open: headState(adv, 1_000_000 * 1000),
  pinned: headState(pinned, 1_000_000 * 1000),
  locked: headState(locked, 1_000_000 * 1000),
  past: headState(adv, 2_000_001 * 1000).k,
  none: headState({{xi: [], error: "no round"}}, 0),
}}));""",
    )
    assert out["open"]["k"] == "open" and out["open"]["deadline"] == 2_000_000_000
    assert out["open"]["pinsAt"] == 1_900_000_000
    assert out["pinned"]["k"] == "pinned" and out["pinned"]["swaps"] == [{"out": "A", "in": "B"}]
    assert out["locked"]["k"] == "locked"
    # a deadline that has passed is locked, whatever the file still says
    assert out["past"] == "locked"
    assert out["none"]["k"] == "none" and out["none"]["why"] == "no round"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_vote_is_the_players_own_row_and_a_missing_one_is_never_zero(tmp_path):
    trk = {
        "players": [
            {"nome": "Dimarco", "rounds": [{"round": 15, "fantavoto": 7.0, "voto": 6.5}]},
            {"nome": "Terracciano", "rounds": [{"round": 14, "fantavoto": 9.0}]},
        ]
    }
    out = _run(
        tmp_path,
        f"""
const adv = {json.dumps(ADV)}, trk = {json.dumps(trk)};
const t = (s) => s * 1000;
process.stdout.write(JSON.stringify({{
  voted: matchState(adv.xi[0], adv, trk, t(2_000_000) + 3 * 3600e3),
  // last round's vote is not this round's; his match not played yet
  later: matchState(adv.xi[1], adv, trk, t(2_000_000)),
  // match over and no row: "sv", not 0
  sv: matchState(adv.xi[1], adv, trk, t(2_100_000) + 3 * 3600e3),
  unknown: matchState({{nome: "X", team: "Pisa"}}, adv, trk, 0),
}}));""",
    )
    assert out["voted"] == {"k": "voted", "fv": 7.0}
    assert out["later"]["k"] == "later" and out["later"]["ko"] == 2_100_000_000
    assert out["sv"] == {"k": "sv"}
    assert out["unknown"] == {"k": "unknown"}


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_ledger_shows_its_gaps_and_never_another_seasons_rounds(tmp_path):
    led = {
        "season": "2026-27",
        "rounds": [
            {"round": 6, "reconciled": True, "frozen": False, "predicted_total": 55.7},
            {"round": 3, "reconciled": True, "frozen": True},
            {"round": 14, "reconciled": False, "frozen": True},
        ],
    }
    out = _run(
        tmp_path,
        f"""
const led = {json.dumps(led)};
process.stdout.write(JSON.stringify({{
  same: ledgerRows(led, "2026-27"),
  other: ledgerRows(led, "2027-28"),
  src: [ppSource("titolarita2"), ppSource("official_xi"), ppSource(null), ppSource("brand_new")],
}}));""",
    )
    rows = out["same"]["rows"]
    assert [r.get("round") or [r["from"], r["to"]] for r in rows] == [3, [4, 5], 6, [7, 13], 14]
    # reconciled wins over a frozen flag that says false
    assert [r["status"] for r in rows if not r.get("gap")] == ["reconciled", "reconciled", "frozen"]
    assert out["other"] == {"state": "other_season", "rows": [], "season": "2026-27"}
    assert out["src"] == [
        "probable line-ups, starter share",
        "official line-up: starts",
        "estimate from his minutes",
        "brand_new",
    ]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_round_still_being_played_is_not_counted_in_the_season(tmp_path):
    trk = {
        "rounds": [
            {"round": 14, "settable": {"total": 60.0}, "hindsight": {"total": 70.0}},
            {"round": 15, "settable": {"total": 20.0}, "hindsight": {"total": 25.0}},
        ]
    }
    out = _run(
        tmp_path,
        f"""
const adv = {json.dumps(ADV)}, trk = {json.dumps(trk)};
process.stdout.write(JSON.stringify({{
  during: seasonTotals(trk, adv, 2_100_000 * 1000),
  after: seasonTotals(trk, adv, 2_100_000 * 1000 + MATCH_MS + 1),
}}));""",
    )
    assert out["during"]["live"] == 15 and out["during"]["n"] == 1
    assert out["during"]["settable"] == 60.0 and out["during"]["mean"] == 60.0
    assert out["after"]["live"] is None and out["after"]["n"] == 2 and out["after"]["settable"] == 80.0


# ---------------------------------------------------------------------------
# a headline's link is a feed's text: an http(s) address or no link at all
# ---------------------------------------------------------------------------

BAD_LINKS = [
    "javascript:alert(1)",
    "JaVaScRiPt:alert(1)",
    "  javascript:alert(1)",
    "data:text/html,<script>1</script>",
    "vbscript:x",
    "/relative/path",
    "//evil.example/x",
    "https:///no-host",
    "https://a.example/ b",
    "",
    None,
    42,
]


def test_a_headline_link_reaches_the_page_only_as_an_http_address():
    assert F.web_link("https://www.gazzetta.it/a?b=1#c") == "https://www.gazzetta.it/a?b=1#c"
    assert F.web_link("  http://x/1  ") == "http://x/1"
    for bad in BAD_LINKS:
        assert F.web_link(bad) is None, bad
    payload = {"items": [{"title": "t", "link": "javascript:alert(1)"}, {"title": "u", "link": "https://x/1"}, "odd"]}
    out = F.clean_news_links(payload)
    assert [i["link"] for i in out["items"][:2]] == [None, "https://x/1"] and out["items"][2] == "odd"
    assert payload["items"][0]["link"] == "javascript:alert(1)", "the cache payload is copied, not changed"
    assert F.clean_news_links({"error": "unavailable"}) == {"error": "unavailable"}


def test_the_risk_list_and_the_news_route_drop_a_link_that_is_not_http(tmp_path, monkeypatch):
    fanta = tmp_path / "fantacalcio"
    fanta.mkdir()
    news = {
        "generated_at": "2026-12-07T10:00:00+00:00",
        "items": [
            {
                "title": "Simeone, lesione al flessore: salta il Milan",
                "desc": "",
                "players": ["Simeone"],
                "link": "javascript:alert(document.cookie)",
                "source": "Tuttosport",
            },
            {"title": "Altro", "players": ["Adams A."], "link": "https://x/ok", "source": "Tuttosport"},
        ],
    }
    (fanta / "news.json").write_text(json.dumps(news))
    monkeypatch.setattr(F, "DATA_DIR", tmp_path)
    monkeypatch.setattr(W, "DATA_DIR", tmp_path)
    monkeypatch.setattr("web.crests.art", lambda n: {"crest": None, "color": None})
    with W.app.test_client() as client:
        risks = client.get("/api/fanta/art").get_json()["risks"]["items"]
        feed = client.get("/api/fantacalcio/news").get_json()["items"]
    assert risks and all(r["link"] is None for r in risks)
    assert [i["link"] for i in feed] == [None, "https://x/ok"]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_makes_a_link_of_a_headline_only_for_an_http_address(tmp_path):
    """renderNews and renderAlerts run in node on a feed that carries a
    javascript: link: the title is shown, no <a href> is made of it."""
    from pathlib import Path

    with W.app.test_client() as client:
        html = client.get("/fanta").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    shared = (Path(W.__file__).parent / "static" / "js" / "notturna.js").read_text()
    items = [{"title": f"T{i}", "link": link, "source": "Gazzetta"} for i, link in enumerate(BAD_LINKS[:6])]
    items.append({"title": "Good", "link": "https://www.gazzetta.it/a?b=1&c=2", "source": "Gazzetta"})
    risks = [{"player": "Simeone", "category": "infortunio", "title": "Risk", "link": "javascript:alert(1)"},
             {"player": "Adams", "category": "ban", "title": "Ok", "link": "https://x/ok"}]
    program = "\n".join([
        "const N = {};",
        "N.esc = (s) => String(s ?? '').replace(/[&<>\"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'})[c]);",
        _function_source(shared, "webUrl"),
        "N.webUrl = webUrl;",
        "N.has = (x) => x !== null && x !== undefined && x !== '';",
        "N.time = {age: () => '1h'};",
        f"const S = {{data: {{news: {{items: {json.dumps(items)}}}, adv: {{xi: [], unavailable: []}}, "
        f"art: {{risks: {{items: {json.dumps(risks)}}}}}}}, err: {{}}}};",
        "let painted = [];",
        "N.patch = (el, html) => painted.push(html);",
        "N.$ = () => ({querySelector: () => null});",
        "N.icon = () => '';",
        "function pctOf() { return null; }",
        "function ppSource() { return ''; }",
        _function_source(script, "emptyBox"),
        "function feedBox() { return ''; }",
        _function_source(script, "renderAlerts"),
        _function_source(script, "renderNews"),
        "renderNews(Date.now()); renderAlerts(Date.now());",
        "process.stdout.write(JSON.stringify(painted));",
    ])
    (tmp_path / "news.js").write_text(program)
    run = subprocess.run([NODE, str(tmp_path / "news.js")], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1500]
    news, alerts = json.loads(run.stdout)
    assert news.count("<a ") == 1 and 'href="https://www.gazzetta.it/a?b=1&amp;c=2"' in news
    assert "T0" in news and "T5" in news, "a headline with no usable link is still listed"
    assert alerts.count("<a ") == 1 and 'href="https://x/ok"' in alerts and "Risk" in alerts
    assert "javascript:" not in news + alerts
