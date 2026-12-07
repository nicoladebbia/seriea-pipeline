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

import json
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
    "club": "Inter", "player": "Marcus Thuram",
}
SCRIPT = re.compile(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", re.S | re.I)
NOT_JAVASCRIPT = re.compile(r"""type\s*=\s*["'](?!text/javascript|module)[^"']+["']""", re.I)


def _pages() -> list[str]:
    pages = []
    for rule in W.app.url_map.iter_rules():
        if "GET" not in (rule.methods or ()) or rule.rule.startswith(("/api/", "/static/")):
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

# What may stand before a `/` that opens a regular expression (after anything
# else it divides). Enough for the pages' own scripts; node checks the result.
_BEFORE_A_REGEX = set("(,=:[!&|?{};+-*%<>~^")
# ...and the words: `return /x/`, but `win / n` and `margin / 2` divide
_WORD_BEFORE_A_REGEX = re.compile(r"(?:^|[^\w$.])(?:return|typeof|case|throw|delete|void|in|of)\s*$")
_CLOSERS = {"{": "}", "(": ")", "[": "]"}


def _after_string(script: str, i: int) -> int:
    """`i` is at a quote: the index after the quote that closes it."""
    quote, i = script[i], i + 1
    while script[i] != quote:
        i += 2 if script[i] == "\\" else 1
    return i + 1


def _after_template(script: str, i: int) -> int:
    """`i` is at a backtick: the index after the backtick that closes it,
    with every ``${ ... }`` inside read as code."""
    i += 1
    while script[i] != "`":
        if script[i] == "\\":
            i += 2
        elif script.startswith("${", i):
            i = _closing(script, i + 1) + 1
        else:
            i += 1
    return i + 1


def _after_regex(script: str, i: int) -> int:
    """`i` is at the `/` that opens a regular expression: the index after it."""
    i += 1
    in_class = False
    while in_class or script[i] != "/":
        if script[i] == "\\":
            i += 1
        elif script[i] == "[":
            in_class = True
        elif script[i] == "]":
            in_class = False
        i += 1
    return i + 1


def _closing(script: str, i: int) -> int:
    """`i` is at a `{`, `(` or `[`: the index of the bracket that closes it.

    The first version of this counted braces and knew two kinds of quote: an
    apostrophe in a comment or in a template literal ("the monitor's report")
    opened a string that ran to the next apostrophe anywhere in the page, and
    whether the function came out whole depended on how many apostrophes the
    rest of the script happened to hold. Comments, template literals and
    regular expressions are skipped as what they are.
    """
    opener, closer = script[i], _CLOSERS[script[i]]
    depth, last = 0, ""
    while True:
        if i >= len(script):
            raise ValueError(f"the script ends before the `{closer}` that closes this `{opener}`")
        ch = script[i]
        if script.startswith("//", i):
            end = script.find("\n", i)
            i = len(script) if end < 0 else end
        elif script.startswith("/*", i):
            i = script.index("*/", i) + 2
        elif ch in "'\"":
            i, last = _after_string(script, i), ch
        elif ch == "`":
            i, last = _after_template(script, i), ch
        elif ch == "/" and (not last or last in _BEFORE_A_REGEX
                            or _WORD_BEFORE_A_REGEX.search(script[max(0, i - 12):i])):
            i, last = _after_regex(script, i), "/"
        else:
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return i
            if not ch.isspace():
                last = ch
            i += 1


_DECLARATION = re.compile(r"^(?:async )?function \w+\(", re.M)


def _function_source(script: str, name: str) -> str:
    """The text of one ``function name(...) { ... }`` of a page script.

    Whether a `/` divides or opens a regular expression cannot always be told
    without a parser (`if (s) /'/.test(s)`), so the cut checks itself: a span
    that ran on into the next function holds a second declaration.
    """
    start = script.index(f"function {name}(")
    parameters_end = _closing(script, script.index("(", start))
    source = script[start:_closing(script, script.index("{", parameters_end)) + 1]
    assert len(_DECLARATION.findall("\n" + source)) <= 1, f"the cut of {name}() runs on into another function"
    return source


@pytest.mark.skipif(NODE is None, reason="node is not installed: no JavaScript parser to ask")
@pytest.mark.parametrize("page", ["/", "/betting", "/system", "/analytics", "/team/Inter"])
def test_a_function_is_cut_out_of_a_page_whole(page, tmp_path):
    """The tests below run single functions of a page in node. Every function a
    page declares is cut out here and must parse by itself: a cut that stops
    early does not, and one that runs on holds a second declaration."""
    with W.app.test_client() as client:
        html = client.get(page, follow_redirects=True).get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    names = sorted(set(re.findall(r"^(?:async )?function (\w+)\(", script, re.M)))
    assert len(names) >= 5, f"{page}: {names}"
    cut = {}
    for name in names:
        source = _function_source(script, name)
        cut[name] = ("async " if script[: script.index(source)].rstrip().endswith("async") else "") + source
    # one node process for the page: each function compiled by itself
    (tmp_path / "functions.json").write_text(json.dumps(cut))
    (tmp_path / "compile.js").write_text(
        "const vm = require('vm');\n"
        "const cut = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8'));\n"
        "const broken = [];\n"
        "for (const [name, source] of Object.entries(cut)) {\n"
        "  try { new vm.Script(source); } catch (e) { broken.push(name + ': ' + e.message); }\n"
        "}\n"
        "process.stdout.write(JSON.stringify(broken));\n"
    )
    run = subprocess.run([NODE, str(tmp_path / "compile.js"), str(tmp_path / "functions.json")],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    assert json.loads(run.stdout) == [], f"{page}: not cut out whole"


def test_the_cutter_reads_comments_templates_and_regular_expressions_as_what_they_are():
    script = (
        "function first(a = {}, b = ')') {\n"
        "  // the monitor's report: one apostrophe, and a brace }\n"
        "  /* another { one */\n"
        "  const text = `it's ${a.map((x) => `{${x}}`).join('}')} here`;\n"
        "  return text.replace(/[&<>\"'}]/g, (c) => ({ '&': '&amp;' }[c])) / 2;\n"
        "}\n"
        "function second() { return '}'; }\n"
    )
    first = _function_source(script, "first")
    assert first.startswith("function first(") and first.endswith("/ 2;\n}")
    assert _function_source(script, "second") == "function second() { return '}'; }"
    # a name that ends like a keyword divides: `win / n` is not `in /n.../`
    ratio = "function ratio(win, margin) {\n  return win / margin + ' x' + margin / 2;\n}\nfunction next() {}\n"
    assert _function_source(ratio, "ratio").endswith("margin / 2;\n}")
    # a cut that cannot be told apart from a longer one says so, never hands it over
    with pytest.raises(AssertionError, match="runs on"):
        _function_source("function f(s) {\n  if (s) /'/.test(s);\n}\nfunction g() { return '}'; }\n", "f")
    with pytest.raises(ValueError, match="ends before"):
        _function_source("function open() { // never closed", "open")


def _element_ids(html: str) -> set[str]:
    """The ids of the elements the served markup holds (scripts left out)."""
    return set(re.findall(r"""\bid\s*=\s*["']([^"'{}$]+)["']""", SCRIPT.sub("", html)))


def test_the_betting_pages_inserted_sections_hang_after_an_element_the_page_has():
    """"Filtered Out" and "Market Rules" are not in the markup: each is inserted
    after an element its renderer looks up, and returns without a word when the
    lookup finds nothing. Both hung after the parlay section until it was
    deleted on 2026-12-05."""
    with W.app.test_client() as client:
        html = client.get("/betting").get_data(as_text=True)
    ids = _element_ids(html)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    for name in ("renderRejectedBets", "renderMarketRules"):
        asked = set(re.findall(r"getElementById\(\s*['\"]([^'\"]+)['\"]\s*\)", _function_source(script, name)))
        assert asked, f"{name} looks up no element: where does its section go?"
        assert asked <= ids, f"{name} asks for {sorted(asked - ids)}, which the page does not have"


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_betting_pages_market_table_renders_what_the_engine_holds(tmp_path):
    """`node --check` passed the first version of this table: it called an
    `escapeHtml` the page never defined, so the first load would have thrown
    and drawn nothing. The renderer is run here, on the payload the app
    builds, with a line of text only an escape keeps out of the markup."""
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
        # the page's own elements and no others: a lookup of one it lacks draws nothing
        f"const pageIds = new Set({json.dumps(sorted(_element_ids(html)))});",
        "const document = { getElementById: (id) => pageIds.has(id) ? container : null };",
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


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_betting_page_says_when_a_market_family_has_no_real_stakes(tmp_path, monkeypatch):
    """A family's own stop leaves `allow_betting` true, and the page said
    "Risk: OK" over the one family that bets going to paper. The banner is run
    in node on the verdict the gates themselves write for such a record."""
    from scripts.betting import risk_controls as rc

    lost = [{"status": "lost", "profit": -10.0, "market": "O/U 2.5", "stake": 10.0}] * 10
    won = [{"status": "won", "profit": 100.0, "market": "DC", "stake": 10.0}] * 2
    monkeypatch.setattr("scripts.betting.ledger.get_initial_bankroll", lambda: 1000.0)
    monkeypatch.setattr(rc, "_load_settled_bets", lambda: lost + won)
    stopped = rc.check_risk_gates()
    assert stopped["allow_betting"] is True and rc.stopped_families(stopped)
    monkeypatch.setattr(rc, "_load_settled_bets", lambda: [])
    open_gates = rc.check_risk_gates()

    with W.app.test_client() as client:
        html = client.get("/betting").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    program = "\n".join([
        "const drawn = [];",
        "const element = () => ({ id: '', style: {}, innerHTML: '', textContent: '',"
        " after(next) { drawn.push(next); }, remove() { drawn.splice(drawn.indexOf(this), 1); } });",
        "const bar = element();",
        "const document = { createElement: element,"
        " getElementById: (id) => id === 'freshness-bar' ? bar : (drawn.find(e => e.id === id) || null) };",
        _function_source(script, "renderRiskState"),
        f"renderRiskState({json.dumps(stopped)});",
        "const first = drawn.map(e => e.id + '|' + e.textContent + e.innerHTML).join('\\n');",
        # the page loads its data again after a settlement: one banner, the latest
        f"renderRiskState({json.dumps(open_gates)});",
        "process.stdout.write(first + '\\n----\\n' + drawn.map(e => e.id + '|' + e.textContent + e.innerHTML).join('\\n'));",
    ])
    path = tmp_path / "risk_banner.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    first, second = run.stdout.split("\n----\n")
    assert "risk-stopped|Real stakes off on O/U (10 bets, -100.0% ROI): its selections go on paper." in first
    assert first.count("risk-banner|") == 1
    assert "risk-stopped" not in second and second.count("risk-banner|") == 1 and "Risk: OK" in second


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_analytics_market_table_is_the_ledgers_record_and_adds_up_to_its_total(tmp_path):
    """The table read a report file a post-run job wrote from a snapshot of the
    journal, won and lost bets only: "188 settled / EUR 2296 staked" under tiles
    that said 191 and EUR 2359. It is the ledger's own grouping now, run here in
    node on a journal with a push, a void and a market name only an escape
    keeps out of the markup."""
    from scripts.betting import ledger

    bets = [
        {"market": "O/U 1.5", "status": "won", "stake": 10.0, "profit": 4.0},
        {"market": "O/U 1.5", "status": "lost", "stake": 10.0, "profit": -10.0},
        {"market": "O/U 1.5", "status": "push", "stake": 10.0, "profit": 0.0},
        {"market": "O/U 2.5", "status": "won", "stake": 20.0, "profit": 21.0},
        {"market": "<i>1X2</i>", "status": "voided", "stake": 5.0, "profit": 0.0},
    ]
    groups = ledger._group(bets, "market")
    staked = sum(b["stake"] for b in bets)
    profit = sum(b["profit"] for b in bets)
    metrics = {
        "roi": {"by_market": groups, "all_time_n": len(bets), "all_time_staked": staked,
                "all_time_profit": profit, "all_time_pct": round(profit / staked * 100, 2)},
        "record": {"won": 2, "lost": 1, "push": 1, "voided": 1, "win_rate_decisive": 66.67},
    }
    with W.app.test_client() as client:
        html = client.get("/analytics").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    assert "roi_report" not in script and "renderROIReport" not in script
    program = "\n".join([
        "const el = { innerHTML: '', style: {} };",
        "const document = { getElementById: () => el };",
        _function_source(script, "esc"),
        _function_source(script, "renderMarketTable"),
        f"renderMarketTable({json.dumps(metrics)});",
        "process.stdout.write(el.innerHTML);",
    ])
    path = tmp_path / "market_table.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    rows = [[re.sub(r"<[^>]+>", "", cell).strip() for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
            for row in re.findall(r"<tr[^>]*>(.*?)</tr>", run.stdout, re.S)]
    rows = [row for row in rows if row]
    by_name = {row[0]: row[1:] for row in rows}
    # the market with the most bets first, the total last
    assert [row[0] for row in rows] == ["O/U 1.5", "&lt;i&gt;1X2&lt;/i&gt;", "O/U 2.5", "TOTAL"]
    assert "<i>1X2</i>" not in run.stdout
    assert by_name["O/U 1.5"] == ["3", "1", "1", "1", "50%", "\u20ac30", "-\u20ac6.00", "-20.0%"]
    assert by_name["O/U 2.5"] == ["1", "1", "0", "", "100%", "\u20ac20", "+\u20ac21.00", "+105.0%"]
    # a voided bet is a bet with no win rate, not a lost one
    assert by_name["&lt;i&gt;1X2&lt;/i&gt;"] == ["1", "0", "0", "1", "", "\u20ac5", "+\u20ac0.00", "+0.0%"]
    assert by_name["TOTAL"] == ["5", "2", "1", "2", "67%", "\u20ac55", "+\u20ac15.00", "+27.3%"]
    # the rows add up to the total the tiles show
    assert sum(int(by_name[name][0]) for name in by_name if name != "TOTAL") == int(by_name["TOTAL"][0])
    assert "5 settled / \u20ac55 staked" in run.stdout


def _journal_of(tmp_path, monkeypatch, bets: list[dict]):
    """A journal of these rows as the ledger and the page's endpoint read it."""
    import web.app as app_module
    from scripts.betting import ledger

    rows = {}
    for i, bet in enumerate(bets):
        bet_id = f"{bet['date']}_{bet['match'].replace(' ', '_')}_{i}"
        rows[bet_id] = {"bet_id": bet_id, "league": "serie_a", "settled_at": f"{bet['date']}T22:00:00+00:00",
                        "closing_odds": None, "clv_pct": None, **bet}
    path = tmp_path / "bet_journal.json"
    path.write_text(json.dumps({"metadata": {"initial_bankroll": 1000.0}, "bets": rows}))
    monkeypatch.setattr(ledger, "JOURNAL_PATH", path)
    monkeypatch.setitem(app_module._LEDGER_METRICS_CACHE, "payload", None)
    return path


_ANALYTICS_BETS = [
    {"match": "Genoa vs Torino", "date": "2026-02-22", "market": "O/U 1.5", "selection": "Over 1.5", "odds": 1.40,
     "stake": 10.0, "status": "won", "profit": 4.0, "closing_odds": 1.36, "clv_pct": 2.94},
    {"match": "Inter vs Milan", "date": "2026-03-08", "market": "O/U 2.5", "selection": "Over 2.5", "odds": 2.00,
     "stake": 10.0, "status": "lost", "profit": -10.0, "closing_odds": 2.10, "clv_pct": -4.76},
    # the same fixture and selection a season on, with no close of its own
    {"match": "Genoa vs Torino", "date": "2026-12-06", "market": "O/U 1.5", "selection": "Over 1.5", "odds": 1.45,
     "stake": 10.0, "status": "won", "profit": 4.5},
    {"match": "Roma vs <b>Lazio</b>", "date": "2026-12-07", "market": "O/U 2.5", "selection": "Over 2.5", "odds": 1.90,
     "stake": 10.0, "status": "voided", "profit": 0.0},
    {"match": "Napoli vs Lecce", "date": "2026-12-13", "market": "O/U 1.5", "selection": "Over 1.5", "odds": 1.30,
     "stake": 12.5, "status": "pending", "profit": None, "settled_at": None},
]


def test_the_analytics_endpoint_counts_what_the_journal_holds_and_nothing_else(tmp_path, monkeypatch):
    """Its rows were the journal's settled bets plus a second bet log (133 rows,
    21 "pending" for ever, counted into "total" and "pending"), and its CLV a
    third file. Every count is the ledger's and every row carries its own close."""
    import web.app as app_module

    _journal_of(tmp_path, monkeypatch, _ANALYTICS_BETS)
    monkeypatch.setattr(app_module, "BETTING_DIR", tmp_path)
    # the second stores, were anybody still to read them
    (tmp_path / "placed_bets_log.json").write_text(json.dumps(
        [{"match": "Old vs Log", "date": "2026-04-01", "selection": "Home", "status": "pending", "stake": 99.0}]))
    (tmp_path / "clv_history.json").write_text(json.dumps(
        {"bets": [{"match": "Genoa vs Torino", "selection": "Over 1.5", "clv_pct": 64.47}], "running_clv_pct": 64.47}))

    with W.app.test_client() as client:
        data = client.get("/api/analytics").get_json()
        csv_text = client.get("/api/analytics/export").get_data(as_text=True)

    assert "clv" not in data and "all_bets" not in data and "backtests" not in data
    summary = data["summary"]
    assert (summary["settled_bets"], summary["pending"], summary["total_bets"]) == (4, 1, 5)
    assert summary["pending_stake"] == 12.5
    # a void is in the record and in no breakdown; the pending bet is in neither
    assert [(t["date"], t["status"]) for t in data["timeline"]] == [
        ("2026-02-22", "won"), ("2026-03-08", "lost"), ("2026-12-06", "won")]
    assert [t["cumulative_profit"] for t in data["timeline"]] == [4.0, -6.0, -1.5]
    # this season's bet has no close: it does not take last season's
    assert [(t["closing_odds"], t["clv_pct"]) for t in data["timeline"]] == [(1.36, 2.94), (2.10, -4.76), (None, None)]
    assert data["by_market"]["O/U 1.5"] == {"bets": 2, "wins": 2, "losses": 0, "pushes": 0, "stake": 20.0, "profit": 8.5}
    clv = data["metrics"]["clv"]
    assert (clv["n"], clv["positive_n"], clv["negative_n"]) == (2, 1, 1)
    assert "Old vs Log" not in csv_text and csv_text.count("\n") == 5  # header + the four settled rows
    assert "2026-12-06,Genoa vs Torino,O/U 1.5,Over 1.5,1.45,10.0,4.5,won,,," in csv_text


def test_a_leagues_analytics_view_is_that_leagues_rows_everywhere(tmp_path, monkeypatch):
    """With a league chosen the settled counts were that league's and the open
    bets, the CLV card and the market table the whole ledger's: the Premier
    League view listed Serie A's open bet and "1 closing prices" over no row."""
    _journal_of(tmp_path, monkeypatch, [
        *_ANALYTICS_BETS,
        {"match": "Arsenal vs Chelsea", "date": "2026-03-01", "market": "O/U 2.5", "selection": "Over 2.5", "odds": 1.80,
         "stake": 20.0, "status": "won", "profit": 16.0, "closing_odds": 1.75, "clv_pct": 2.86,
         "closing_source": "totals.2.5.over (7 bm) [Pinnacle]", "league": "premier_league"},
        {"match": "Liverpool vs Everton", "date": "2026-12-08", "market": "O/U 2.5", "selection": "Over 2.5", "odds": 1.70,
         "stake": 7.5, "status": "pending", "profit": None, "league": "premier_league"},
    ])
    with W.app.test_client() as client:
        whole = client.get("/api/analytics").get_json()
        serie_a = client.get("/api/analytics?league=serie_a").get_json()
        epl = client.get("/api/analytics?league=premier_league").get_json()

    def shape(data):
        clv, by_market = data["metrics"]["clv"], data["metrics"]["roi"]["by_market"]
        return {
            "settled": data["summary"]["settled_bets"], "pending": data["summary"]["pending"],
            "pending_stake": data["summary"]["pending_stake"], "rows": len(data["timeline"]),
            "clv": (clv["n"], clv["sourced_n"]), "market_rows": sum(g["n"] for g in by_market.values()),
            "profit": data["summary"]["total_profit"],
        }

    assert shape(epl) == {"settled": 1, "pending": 1, "pending_stake": 7.5, "rows": 1, "clv": (1, 1),
                          "market_rows": 1, "profit": 16.0}
    assert shape(serie_a) == {"settled": 4, "pending": 1, "pending_stake": 12.5, "rows": 3, "clv": (2, 0),
                              "market_rows": 4, "profit": -1.5}
    assert shape(whole) == {"settled": 5, "pending": 2, "pending_stake": 20.0, "rows": 4, "clv": (3, 1),
                            "market_rows": 5, "profit": 14.5}
    # one pot, whichever league is looked at
    assert epl["bankroll"]["current_balance"] == serie_a["bankroll"]["current_balance"] == whole["bankroll"]["current_balance"] == 1014.5


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_analytics_clv_card_and_history_draw_each_bets_own_close(tmp_path, monkeypatch):
    """The history table joined CLV on "match_selection": a bet took the value
    of any other bet on the same clubs. Run in node on the endpoint's payload."""
    _journal_of(tmp_path, monkeypatch, _ANALYTICS_BETS)
    with W.app.test_client() as client:
        data = client.get("/api/analytics").get_json()
        html = client.get("/analytics").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    assert "renderBacktests" not in script and "data.clv" not in script and "clvMap" not in script
    program = "\n".join([
        "const els = {};",
        "const document = { getElementById: (id) => (els[id] = els[id] || { innerHTML: '', textContent: '', style: {}, className: '' }) };",
        # the page's list helper: all rows, no "show more" button
        "function collapseTo(container, rowHtml) { container.innerHTML = rowHtml.join(''); }",
        _function_source(script, "esc"),
        _function_source(script, "renderCLV"),
        _function_source(script, "renderHistory"),
        f"const data = {json.dumps(data)};",
        "renderCLV(data.metrics, data.timeline); renderHistory(data.timeline);",
        "process.stdout.write(JSON.stringify(Object.fromEntries(Object.entries(els).map(([k, v]) => [k, v.innerHTML || v.textContent]))));",
    ])
    path = tmp_path / "clv_card.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    drawn = json.loads(run.stdout)

    assert drawn["clv-badge"] == "2 closing prices"
    # neither close says where it was read: the card says so
    assert drawn["clv-provenance"].startswith("2 of these 2 closing prices were written after the match")
    assert drawn["clv-running"].startswith("-0.9%") and (drawn["clv-positive"], drawn["clv-negative"]) == (1, 1)
    text = lambda html: [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", html, re.S)]  # noqa: E731
    assert text(drawn["clv-markets"]) == ["O/U 1.5", "1", "+2.9%", "O/U 2.5", "1", "-4.8%"]
    # the card lists the two bets with a close, newest first; the third has none
    assert re.findall(r"Closing: ([\d.\-]+)", drawn["clv-bets"]) == ["2.10", "1.36"]
    history = [text(row) for row in re.findall(r"<tr>(.*?)</tr>", drawn["history-body"], re.S)]
    assert [(row[0], row[7]) for row in history] == [("2026-12-06", "-"), ("2026-03-08", "-4.8%"), ("2026-02-22", "+2.9%")]


def _system_payload(tmp_path, monkeypatch, *, gate=None, monitor=None, state=None):
    """/api/system with the three files it reports on redirected to tmp_path."""
    from scripts.pipeline import pipeline_state

    betting, monitoring = tmp_path / "betting", tmp_path / "monitoring"
    betting.mkdir()
    monitoring.mkdir()
    if gate is not None:
        (betting / "risk_state.json").write_text(json.dumps(gate))
    if monitor is not None:
        (monitoring / "health_status.json").write_text(json.dumps(monitor))
    state_file = tmp_path / "pipeline_state.json"
    if state is not None:
        state_file.write_text(json.dumps(state))
    monkeypatch.setattr(W, "BETTING_DIR", betting)
    monkeypatch.setattr(W, "DATA_DIR", tmp_path)
    monkeypatch.setattr(pipeline_state, "STATE_FILE", state_file)
    with W.app.test_client() as client:
        return client.get("/api/system").get_json()


GATE_HALVED = {"allow_betting": True, "reduce_stakes": True, "stake_multiplier": 0.5,
               "reason": "Drawdown 18.7% approaching limit 25.0%. Stakes reduced by 50%."}
MONITOR_KEYLESS = {
    "timestamp": "2026-12-06T02:21:48+00:00", "overall_status": "WARNING",
    "issues": [["WARNING", "[odds_api] ODDS_API_KEY not set <no key>"]],
    "checks": {"odds_api_key": {"status": "WARNING", "keyless": True, "detail": "ODDS_API_KEY not set"}},
}


def test_the_system_page_serves_the_gates_verdict_the_monitors_report_and_the_last_run(tmp_path, monkeypatch):
    """The payload said `can_bet: True, risk_level: "LOW"` as constants, took
    "last run" from a file whose writer had raised on every run since the
    rebuild, and the page drew two green API-key dots from nothing."""
    body = _system_payload(tmp_path, monkeypatch, gate=GATE_HALVED, monitor=MONITOR_KEYLESS,
                           state={"last_run": "2026-12-06T01:00:34+00:00", "last_run_status": "success"})
    assert body["risk_gate"] == {**GATE_HALVED, "stopped": []}
    assert body["last_run"] == "2026-12-06T01:00:34+00:00" and body["last_run_status"] == "success"
    assert body["monitor"]["odds_api_key"]["keyless"] is True
    assert body["monitor"]["issues"] == [{"level": "WARNING", "text": "[odds_api] ODDS_API_KEY not set <no key>"}]
    assert "can_bet" not in body["bankroll_health"] and "risk_level" not in body["bankroll_health"]
    for second_copy in ("generated_at", "betting_performance", "prediction_accuracy", "feature_drift",
                        "confidence_calibration"):
        assert second_copy not in body, second_copy


def test_the_system_page_names_a_market_family_the_gates_have_stopped(tmp_path, monkeypatch):
    """A family's own stop leaves `allow_betting` true: the payload said
    nothing, and O/U is the one family that bets."""
    gate = {"allow_betting": True, "reduce_stakes": False, "stake_multiplier": 1.0, "reason": "All checks passed",
            "checks": {"market_health": {"killed": {"O/U": "O/U (12 bets, -23.4% ROI)"}}}}
    body = _system_payload(tmp_path, monkeypatch, gate=gate)
    assert body["risk_gate"]["stopped"] == ["O/U (12 bets, -23.4% ROI)"]


def test_the_system_page_says_when_no_verdict_is_on_file(tmp_path, monkeypatch):
    """No gate file is "no verdict", never "no restriction"; no run is no run."""
    body = _system_payload(tmp_path, monkeypatch)
    assert body["risk_gate"] is None and body["monitor"] is None and body["last_run"] is None
    assert body["risk_gate_problem"] == "" and body["monitor_problem"] == ""


def test_a_verdict_file_that_cannot_be_read_is_not_a_verdict_nobody_gave(tmp_path, monkeypatch):
    """Both read as "no verdict on file": nothing there yet and could not
    read it are two different things to be told."""
    body = _system_payload(tmp_path, monkeypatch, gate={"reduce_stakes": True}, monitor=["not", "a", "report"])
    assert body["risk_gate"] is None and body["risk_gate_problem"] == "risk_state.json has no 'allow_betting'"
    assert body["monitor"] is None and body["monitor_problem"] == "health_status.json has no 'overall_status'"

    (tmp_path / "betting" / "risk_state.json").write_text('{"allow_betting": tr')   # cut off mid-write
    with W.app.test_client() as client:
        assert client.get("/api/system").get_json()["risk_gate_problem"] == "risk_state.json is not valid JSON"


def test_no_second_dashboard_file_is_written_or_read():
    import importlib.util
    import inspect

    from scripts.pipeline import run_full_pipeline

    assert importlib.util.find_spec("scripts.analysis.performance_dashboard") is None
    assert "performance_dashboard" not in inspect.getsource(run_full_pipeline)
    assert "_load_json(DATA_DIR / \"performance_dashboard.json\")" not in inspect.getsource(W)


OK_STATUS = {"level": "ok", "headline": "all clear", "issues": [], "checked_at": "2026-12-07T16:09:00+00:00"}
WARN_STATUS = {"level": "warning", "headline": "1 issue",
               "issues": [{"level": "warning", "text": "Last odds fetch 73.5h ago <threshold: 24h>"}],
               "checked_at": "2026-12-07T16:09:00+00:00"}


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
@pytest.mark.parametrize(("status", "gate", "gate_problem", "level", "said", "not_said"), [
    # the verdict says nothing and the gate restricts nothing: the one case that may say so
    (OK_STATUS, {"allow_betting": True, "reduce_stakes": False, "stake_multiplier": 1.0, "reason": "", "stopped": []}, "",
     "ok", ["All checks pass."], ["Stakes at", "paused"]),
    # an issue line: never "All checks pass", the line escaped
    (WARN_STATUS, None, "", "warning",
     ["One thing needs a look.", "&lt;threshold: 24h&gt;", "No risk verdict on file yet"],
     ["All checks pass", "<threshold"]),
    # a clean report under a halved stake: the lamp is not green and the headline says it
    (OK_STATUS, GATE_HALVED | {"stopped": []}, "", "warning",
     ["Checks pass. Stakes are cut.", "Stakes at 50%: Drawdown 18.7% approaching limit", "the dot does not carry it"],
     ["All checks pass."]),
    (OK_STATUS, {"allow_betting": False, "reduce_stakes": False, "stake_multiplier": 0,
                 "reason": "Drawdown 26% over the limit", "stopped": []}, "", "critical",
     ["Checks pass. Betting is paused.", "Betting paused: Drawdown 26% over the limit"], ["All checks pass."]),
    (OK_STATUS, {"allow_betting": True, "reduce_stakes": False, "stake_multiplier": 1.0, "reason": "All checks passed",
                 "stopped": ["O/U (12 bets, -23.4% ROI)"]}, "", "warning",
     ["Real stakes off on O/U (12 bets, -23.4% ROI)"], ["All checks pass."]),
    # a gate that could not be read is not "no restriction"
    (OK_STATUS, None, "risk_state.json is not valid JSON", "warning",
     ["could not be read: risk_state.json is not valid JSON"], ["All checks pass."]),
    # unknown is not ok, and no verdict at all is not ok either
    ({"level": "unknown", "headline": "?", "issues": [], "checked_at": None}, None, "", "unknown",
     ["Status unknown."], ["All checks pass"]),
    (None, None, "", "unknown", ["Status unknown.", "api_status answered 500"], ["All checks pass"]),
])
def test_the_system_pages_verdict_never_says_ok_beside_a_problem(tmp_path, status, gate, gate_problem, level,
                                                                   said, not_said):
    """The top of /system is the dot's own verdict (`/api/status`) and the
    risk gate's own file, run in node: it said "Healthy" while the stakes were
    halved, and the old card drew "All systems healthy" over issue lines."""
    with W.app.test_client() as client:
        html = client.get("/system").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    payload = {"status": status, "risk_gate": gate, "risk_gate_problem": gate_problem,
               "problems": {} if status else {"status": "api_status answered 500"}}
    program = "\n".join([
        "const N = { esc: (v) => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')"
        ".replace(/\"/g, '&quot;') };",
        "const WORDS = ['No', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten'];",
        "const RANK = { unknown: 0, ok: 1, warning: 2, critical: 3 };",
        _function_source(script, "heroView"),
        _function_source(script, "heroHtml"),
        _function_source(script, "gateLine"),
        _function_source(script, "heroState"),
        f"const h = heroState({json.dumps(payload)});",
        "process.stdout.write(h.level + '|' + h.title + '|' + h.items + '|' + h.money + '|' + h.same);",
    ])
    path = tmp_path / "hero.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    assert run.stdout.split("|")[0] == level, run.stdout
    for text in said:
        assert text in run.stdout, text
    for text in not_said:
        assert text not in run.stdout, text
    assert 'const WORDS = [' in script and 'const RANK = { unknown: 0, ok: 1, warning: 2, critical: 3 };' in script


def test_the_match_clock_card_lists_the_kickoffs_the_scheduler_acts_on(monkeypatch):
    """The card read a fixture file of its own and compared a naive kickoff
    with an aware clock: every row raised inside `except: continue` and the
    page said "No upcoming matches in the next 7 days" the evening before six
    of them. The times are the scheduler's stage table, not typed columns."""
    from datetime import timedelta

    from scripts.pipeline import scheduler
    from scripts.utils.match_timing import now_utc

    now = now_utc().replace(second=0, microsecond=0)
    soon, under_way, long_over, far = (now + timedelta(hours=8), now - timedelta(minutes=30),
                                        now - timedelta(hours=5), now + timedelta(days=9))
    asked = []

    def kickoffs(ask_events=True):
        asked.append(ask_events)
        return [{"match": name, "home_team": name.split(" vs ")[0], "away_team": name.split(" vs ")[1],
                 "kickoff_utc": ko} for name, ko in (("Genoa vs Torino", soon), ("Lazio vs Atalanta", under_way),
                                                     ("Napoli vs Lecce", long_over), ("Inter vs Torino", far))]

    monkeypatch.setattr(scheduler, "get_kickoff_times", kickoffs)
    with W.app.test_client() as client:
        body = client.get("/api/scheduler/status").get_json()
    assert asked == [False], "a page load makes no request for fixtures"
    assert body["match_clock_error"] == ""
    rows = {r["match"]: r for r in body["match_windows"]}
    assert set(rows) == {"Genoa vs Torino", "Lazio vs Atalanta"}
    assert rows["Genoa vs Torino"]["status"] == "upcoming" and rows["Lazio vs Atalanta"]["status"] == "live"
    stage = {s["name"]: s["minutes_before"] for s in scheduler.MATCH_CLOCK_STAGES}
    local = soon.astimezone()
    assert rows["Genoa vs Torino"]["kickoff"] == local.strftime("%H:%M")
    assert rows["Genoa vs Torino"]["lineups_at"] == (local - timedelta(minutes=stage["lineup_fetch"])).strftime("%H:%M")
    assert rows["Genoa vs Torino"]["predict_at"] == (local - timedelta(minutes=stage["prediction_update"])).strftime("%H:%M")
    assert body["match_clock_stages"] == {"lineup_fetch": f"T-{stage['lineup_fetch']}",
                                          "prediction_update": f"T-{stage['prediction_update']}",
                                          "settlement_check": f"T+{-stage['settlement_check']}"}


def test_a_match_clock_that_cannot_be_read_is_not_an_empty_week(monkeypatch):
    from scripts.pipeline import scheduler

    def broken(ask_events=True):
        raise OSError("fixtures file unreadable")

    monkeypatch.setattr(scheduler, "get_kickoff_times", broken)
    with W.app.test_client() as client:
        body = client.get("/api/scheduler/status").get_json()
    assert body["match_windows"] == [] and "fixtures file unreadable" in body["match_clock_error"]


def test_the_odds_age_on_the_system_page_is_the_validators_rule(tmp_path, monkeypatch):
    """A file priced from the free source is aged by when the source was last
    asked. The page had a 4h clock of its own: "1 source stale" every keyless day."""
    import os
    from datetime import UTC, datetime, timedelta

    from scripts.data import fd_fixture_odds
    from scripts.utils import data_validator as dv

    now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(dv, "UPCOMING_DIR", tmp_path)
    odds = tmp_path / "odds_full.json"
    sampled = now - timedelta(hours=30)
    odds.write_text(json.dumps({"source": fd_fixture_odds.SOURCE, "priced_at": sampled.isoformat(), "matches": {}}))
    old = (now - timedelta(hours=30)).timestamp()
    os.utime(odds, (old, old))

    monkeypatch.setattr(fd_fixture_odds, "source_state",
                        lambda cache_path=None: {"asked_at": (now - timedelta(hours=1)).isoformat(),
                                                 "last_modified": sampled.isoformat()})
    verdict = dv.odds_file_age(now=now)
    assert verdict["fresh"] is True and "newest it has published" in verdict["note"]

    monkeypatch.setattr(fd_fixture_odds, "source_state",
                        lambda cache_path=None: {"asked_at": (now - timedelta(hours=40)).isoformat(),
                                                 "last_modified": sampled.isoformat()})
    assert dv.odds_file_age(now=now)["fresh"] is False          # nobody asked: that is what goes stale

    odds.write_text(json.dumps({"source": "the-odds-api.com", "priced_at": sampled.isoformat(), "matches": {}}))
    os.utime(odds, (old, old))
    assert dv.odds_file_age(now=now)["fresh"] is False          # a paid feed is aged by the clock
    odds.unlink()
    assert dv.odds_file_age(now=now) is None


def test_the_betting_page_keeps_no_second_list_of_the_open_bets():
    """/open-bets is the list of what is on: every pending row of the journal
    with the arithmetic that put it there. The betting page had a "My Bets"
    tab of its own over the same rows (`placed_bets` in the payload). It split
    them into "current" and "old pipeline" on a tag no writer has written
    since the rebuild (`pipeline_status: stale`: 126 rows of the journal, all
    settled long ago), counted a chat placement or a promoted pick as neither,
    and graded WON / LOST on a status ("settled") the journal never had."""
    from pathlib import Path

    page = (Path(W.__file__).parent / "templates" / "betting.html").read_text()
    for gone in ("renderMyBets", "placedBets", "placed_bets", "toggleView", "my-bets"):
        assert gone not in page, gone
    assert "location.href='/open-bets'" in page, "the Open Bets card no longer opens the list"
    source = Path(W.__file__).read_text()
    assert '"placed_bets"' not in source and "_get_placed_bets" not in source
    assert "open_bets" in {rule.endpoint for rule in W.app.url_map.iter_rules()} or any(
        rule.rule == "/open-bets" for rule in W.app.url_map.iter_rules())


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_test_notification_button_says_sent_only_when_every_channel_took_the_card(tmp_path, monkeypatch):
    """The button read the endpoint's `ok` (the test ran) as "Sent!" while the
    test could not reach Telegram at all. The page's own verdict function is
    run on what the endpoint answers."""
    from scripts.pipeline import notify as N

    def answer(**why_by_channel):
        channels = {ch: {"configured": why != "not_configured", "sent": why == "sent", "why": why,
                         "detail": N._TEST_OUTCOMES[why]} for ch, why in why_by_channel.items()}
        monkeypatch.setattr(N, "send_test", lambda message: channels)
        with W.app.test_client() as client:
            return client.post("/api/notifications/test", json={"message": "hello"}).get_json()

    payloads = [
        answer(macos="sent", telegram="sent"),
        answer(macos="sent", telegram="not_configured"),
        answer(macos="muted", telegram="muted"),
        {"ok": False, "error": "boom"},
    ]
    assert payloads[0] == {"ok": True, "channels": {
        "macos": {"configured": True, "sent": True, "why": "sent", "detail": "sent"},
        "telegram": {"configured": True, "sent": True, "why": "sent", "detail": "sent"}}}

    with W.app.test_client() as client:
        html = client.get("/system").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    assert "testNotificationVerdict(data)" in _function_source(script, "sendTestNotification")
    program = "\n".join([
        _function_source(script, "testNotificationVerdict"),
        f"const out = {json.dumps(payloads)}.map(testNotificationVerdict);",
        "process.stdout.write(JSON.stringify(out));",
    ])
    path = tmp_path / "test_button.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    sent, partly, muted, failed = json.loads(run.stdout)

    assert sent == {"label": "Sent!", "color": "green", "lines": ["This Mac: sent", "Telegram: sent"]}
    assert partly["label"] == "Partly sent" and partly["color"] == "amber"
    assert partly["lines"][1] == "Telegram: " + N._TEST_OUTCOMES["not_configured"]
    assert muted["label"] == "Not sent" and muted["color"] == "red"
    assert failed == {"label": "Failed", "color": "red", "lines": ["boom"]}
