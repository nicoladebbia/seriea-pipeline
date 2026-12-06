"""Every page's inline script parses.

A SyntaxError anywhere in a ``<script>`` block stops the WHOLE block: nothing
it defines exists, no fetch is made, and the page sits on its loading state
with no failed request for anybody to notice. The team page was in that state
from 2026-05-01 to 2026-12-05 (a second ``const st`` in one function, added
by a commit that touched 40 files): seven months of every /team/<name> page
rendering nothing below its header.

Each page is rendered through the app, so the script checked is the one a
browser receives (Jinja already applied), and the pages are read from the
app's own route table: a page added tomorrow is checked without being listed.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import web.app as W

NODE = shutil.which("node")

# A value for each URL parameter a page takes.
SAMPLE_ARGS = {
    "team_name": "Inter", "player_name": "Lautaro Martínez", "match_slug": "napoli-vs-lecce",
    "date": "2026-12-05", "home_team": "Monza", "away_team": "Como",
}
SCRIPT = re.compile(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", re.S | re.I)
NOT_JAVASCRIPT = re.compile(r"""type\s*=\s*["'](?!text/javascript|module)[^"']+["']""", re.I)


def _pages() -> list[str]:
    pages = []
    for rule in W.app.url_map.iter_rules():
        if "GET" not in rule.methods or rule.rule.startswith(("/api/", "/static/")):
            continue
        if not set(rule.arguments) <= set(SAMPLE_ARGS):
            continue
        pages.append(rule.rule if not rule.arguments else W.app.url_map.bind("localhost").build(
            rule.endpoint, {name: SAMPLE_ARGS[name] for name in rule.arguments}))
    return sorted(set(pages))


PAGES = _pages()


def _inline_scripts(html: str) -> list[re.Match[str]]:
    return [m for m in SCRIPT.finditer(html)
            if m["body"].strip() and "src=" not in m["attrs"] and not NOT_JAVASCRIPT.search(m["attrs"])]


def test_the_route_table_yields_the_pages():
    assert len(PAGES) >= 15, PAGES
    assert "/" in PAGES and any(page.startswith("/team/") for page in PAGES), PAGES


@pytest.mark.skipif(NODE is None, reason="node is not installed: no JavaScript parser to ask")
@pytest.mark.parametrize("page", PAGES)
def test_the_pages_inline_scripts_parse(page, tmp_path):
    with W.app.test_client() as client:
        response = client.get(page, follow_redirects=True)
    if response.mimetype != "text/html":
        pytest.skip(f"{page} is not an HTML page ({response.mimetype})")
    assert response.status_code == 200, f"{page} answered {response.status_code}"
    blocks = _inline_scripts(response.get_data(as_text=True))
    if page in ("/", "/team/Inter"):
        # the extraction itself is under test: a pattern that stops matching
        # would pass every page on zero blocks
        assert blocks, f"{page} yielded no inline script to check"
    for number, block in enumerate(blocks):
        module = "module" in block["attrs"]
        path = tmp_path / f"block_{number}.{'mjs' if module else 'js'}"
        path.write_text(block["body"])
        check = subprocess.run([NODE, "--check", str(path)], capture_output=True, text=True, timeout=60)
        assert check.returncode == 0, (
            f"{page}: inline script {number + 1} of {len(blocks)} does not parse, so none of it runs:\n"
            + check.stderr.replace(str(path), f"<script {number + 1}>")[:1200]
        )


def test_every_page_links_an_icon_that_exists():
    """A browser asks for /favicon.ico on every page load; there was none, and
    the log took 73 404s a day."""
    with W.app.test_client() as client:
        icon = client.get("/favicon.ico")
        linked = re.search(r'<link rel="icon"[^>]*href="([^"]+)"', client.get("/").get_data(as_text=True))
        assert icon.status_code == 200 and icon.mimetype == "image/svg+xml"
        assert linked is not None and client.get(linked[1]).status_code == 200


# ---------------------------------------------------------------------------
# A script that parses can still call a function nobody defined
# ---------------------------------------------------------------------------

def _function_source(script: str, name: str) -> str:
    """The text of one top-level ``function name(...) { ... }`` of a page script."""
    start = script.index(f"function {name}(")
    depth, i = 0, script.index("{", start)
    in_string: str | None = None
    while True:
        ch = script[i]
        if in_string:
            if ch == "\\":
                i += 1
            elif ch == in_string:
                in_string = None
        elif ch in "'\"":
            in_string = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return script[start:i + 1]
        i += 1


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_betting_pages_market_table_renders_what_the_engine_holds(tmp_path):
    """`node --check` passed the first version of this table: it called an
    `escapeHtml` the page never defined, so the first load would have thrown
    and drawn nothing. The renderer is run here, on the payload the app
    builds, with a line of text only an escape keeps out of the markup."""
    import json

    rules = W._market_rules_view(state={"incumbents": {
        "ou_over_1_5": {"real_stakes": False, "real_stakes_reason": "paper: <b>no price history</b>"},
        "ou_over_2_5": {"real_stakes": True, "real_stakes_reason": "beats the market out of fold"}}})
    with W.app.test_client() as client:
        html = client.get("/betting").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    program = "\n".join([
        "let drawn = '';",
        "const section = { insertAdjacentHTML: (where, markup) => { drawn = markup; } };",
        "const container = { parentNode: { querySelectorAll: () => [section] }, insertAdjacentHTML: section.insertAdjacentHTML };",
        "const document = { getElementById: () => container };",
        _function_source(script, "escapeHtml"),
        _function_source(script, "renderMarketRules"),
        f"renderMarketRules({json.dumps(rules)});",
        "process.stdout.write(drawn);",
    ])
    path = tmp_path / "market_rules.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    drawn = run.stdout
    rows = dict(re.findall(r"<tr>\s*<td[^>]*>([^<]+)</td>(.*?)</tr>", drawn, re.S))
    assert set(rules) == set(rows), "one row per market the engine knows"
    assert "5–7 pts" in rows["O/U Over 1.5"] and "model ×0.6" in rows["O/U Over 1.5"]
    assert "7–10 pts" in rows["O/U Over 2.5"] and "model ×" not in rows["O/U Over 2.5"]
    assert ">PAPER<" in rows["O/U Over 1.5"] and ">REAL<" in rows["O/U Over 2.5"]
    assert "&lt;b&gt;no price history&lt;/b&gt;" in rows["O/U Over 1.5"] and "<b>" not in rows["O/U Over 1.5"]
    assert ">OFF<" in rows["DC"] and "pts" not in rows["DC"] and "PAPER" not in rows["DC"]
