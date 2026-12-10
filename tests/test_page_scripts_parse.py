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
        if rule.endpoint.startswith("redirects."):
            continue  # an old URL: tests/test_redirects.py follows it to the page that is tested here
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
    assert len(PAGES) >= 9, PAGES
    expected = ["/", "/money", "/league", "/fanta", "/system", "/match/napoli-vs-lecce", "/league/Inter"]
    assert set(expected) <= set(PAGES), PAGES
    assert not any(page.startswith(("/team/", "/player/", "/prediction/")) for page in PAGES), PAGES


@pytest.mark.skipif(NODE is None, reason="node is not installed: no JavaScript parser to ask")
@pytest.mark.parametrize("page", PAGES)
def test_the_pages_inline_scripts_parse(page, tmp_path):
    with W.app.test_client() as client:
        response = client.get(page, follow_redirects=True)
    if response.mimetype != "text/html":
        pytest.skip(f"{page} is not an HTML page ({response.mimetype})")
    assert response.status_code == 200, f"{page} answered {response.status_code}"
    blocks = _inline_scripts(response.get_data(as_text=True))
    if page in ("/", "/league/Inter"):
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
@pytest.mark.parametrize("page", ["/", "/money", "/system", "/league", "/league/Inter", "/fanta"])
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
    monkeypatch.setattr(app_module, "_LEDGER_METRICS_CACHE", {})  # restored at teardown: no tmp journal left in it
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


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_today_and_money_say_the_journal_could_not_be_read_instead_of_nothing_staked(tmp_path):
    """open_bets is null (with its reason) when the bet journal cannot be read:
    neither page may then say "Nothing staked", "No real-money bet today", "No
    real money is on" or "Nothing on the table", which are statements about a
    journal that was read."""
    with W.app.test_client() as client:
        today_html = client.get("/").get_data(as_text=True)
        money_html = client.get("/money").get_data(as_text=True)
    today_js = "\n".join(b["body"] for b in _inline_scripts(today_html))
    money_js = "\n".join(b["body"] for b in _inline_scripts(money_html))
    gates_open = {"any_real": True, "lines": [{"label": "Over 2.5", "money": "real"}], "prices": {}, "risk": None}
    payload = {"money_state": gates_open, "open_bets": None, "open_bets_problem": "the bet journal could not be read (x)",
               "problems": {"open_bets": "the bet journal could not be read (x)"}, "next_kickoff": None}
    program = "\n".join([
        "const N = { esc: (v) => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;') };",
        "const eur = (v) => String(v);",
        _function_source(today_js, "moneySentence"),
        _function_source(money_js, "verdictText"),
        _function_source(money_js, "tableBlock"),
        f"const d = {json.dumps(payload)};",
        "const open_payload = {...d, open_bets: {count: 0, bets: [], candidates: []}};",
        "process.stdout.write(JSON.stringify({today: moneySentence(d), money: verdictText(d), table: tableBlock(d),"
        " todayOk: moneySentence(open_payload).head}));",
    ])
    path = tmp_path / "journal_unreadable.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    out = json.loads(run.stdout)
    for said in (out["today"]["head"], out["money"]["head"]):
        assert said == "The bet journal could not be read."
    assert "What is staked is not known" in out["today"]["body"] + out["money"]["body"]
    assert "Nothing on the table" not in out["table"] and "could not be read" in out["table"]
    assert out["todayOk"] == "Nothing staked yet.", "a journal that WAS read and holds no bet still says so"


def _notturna_markdown_program(root, answers: list[str]) -> str:
    """The shared script's own safeUrl() and markdown(), run in node over the
    real marked bundle the shell loads."""
    script = (root / "static" / "js" / "notturna.js").read_text()
    return "\n".join([
        f"const marked = require({json.dumps(str(root / 'static' / 'js' / 'marked.min.js'))});",
        "const window = { marked };",
        "const N = { esc: (s) => String(s ?? '').replace(/[&<>\"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'})[c]) };",
        _function_source(script, "safeUrl"),
        _function_source(script, "markdown"),
        f"process.stdout.write(JSON.stringify({json.dumps(answers)}.map(markdown)));",
    ])


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_an_advisor_answer_cannot_carry_a_script_or_a_link_that_runs_one(tmp_path):
    """The answer is the model's text, set as HTML in the Sheet. A markdown link
    to javascript: (or data:, vbscript:, "java\\tscript:") ran code on a click, a
    raw tag was passed through, and an image would open another site on its own."""
    from pathlib import Path

    root = Path(W.__file__).parent
    answers = [
        "[click](javascript:alert(1))",
        "[click](JaVaScRiPt:alert(1))",
        "[click](java\tscript:alert(1))",
        "[click](  javascript:alert(1))",
        "[click](data:text/html;base64,PHNjcmlwdD4=)",
        "[click](vbscript:msgbox(1))",
        "<javascript:alert(1)>",
        "[ref][1]\n\n[1]: javascript:alert(2)",
        "[x](//evil.example/a)",
        "<script>alert(1)</script> and <img src=x onerror=alert(1)>",
        "![tracker](https://evil.example/pixel.png?q=secret)",
        '[t](https://ok.example/a "ti\\"tle")',
        "[m](mailto:a@b.example) [r](/match/venezia-vs-sassuolo) [h](#top) [p](page?x=1)",
        "```\n<b>kept as text</b>\n```",
        "plain **bold** line one\nline two",
    ]
    path = tmp_path / "advisor_markdown.js"
    path.write_text(_notturna_markdown_program(root, answers))
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    out = json.loads(run.stdout)
    for i in range(0, 8):
        assert "href" not in out[i] and "javascript" not in out[i].split("<")[0], (answers[i], out[i])
        assert "<a " not in out[i], (answers[i], out[i])
    assert "click" in out[0], "the text of a refused link is still shown"
    assert "<a " not in out[8], "a protocol-relative address is another site"
    assert "<script" not in out[9] and "<img" not in out[9] and "&lt;script&gt;" in out[9]
    assert "<img" not in out[10] and 'href="https://evil.example/pixel.png?q=secret"' in out[10]
    assert 'href="https://ok.example/a"' in out[11] and 'rel="noopener noreferrer"' in out[11]
    assert 'href="mailto:a@b.example"' in out[12] and 'href="/match/venezia-vs-sassuolo"' in out[12]
    assert 'href="#top"' in out[12] and 'href="page?x=1"' in out[12]
    assert "&lt;b&gt;kept as text&lt;/b&gt;" in out[13]
    assert "<strong>bold</strong>" in out[14] and "<br>" in out[14]


def _system_script() -> str:
    with W.app.test_client() as client:
        html = client.get("/system").get_data(as_text=True)
    return "\n".join(b["body"] for b in _inline_scripts(html))


_ESC = ("N.esc = (s) => String(s ?? '').replace(/[&<>\"']/g, "
        "(c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'})[c]);")


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_a_name_from_the_server_never_becomes_code_in_a_handler_attribute(tmp_path):
    """A notification kind and a log key were put inside onchange="f('...')" /
    onclick="f('...')" through N.esc: the browser decodes &#39; back to ' before
    the handler runs, so a name with a quote was code. They travel in data-
    attributes now and one listener on the container reads them."""
    script = _system_script()
    hostile = "x');alert(document.cookie);('"
    program = "\n".join([
        "const N = {}; " + _ESC,
        "let painted = [];",
        "N.patch = (el, html) => painted.push(html);",
        "const els = {};",
        "N.$ = (sel) => (els[sel] = els[sel] || {contains: () => false, disabled: false, checked: false, value: '', scrollLeft: 0});",
        "const document = {activeElement: null};",
        "const NOTIF_CATEGORY_DESCRIPTIONS = {};",
        "function setNotifSaved() {}",
        "let _currentLog = 'pipeline';",
        f"const _logFiles = [{{key: {json.dumps(hostile)}, label: 'L', size: 5, size_human: '5 B', desc: 'd', last_entry: null}}];",
        _function_source(script, "renderPrefs"),
        _function_source(script, "renderLogTabs"),
        f"renderPrefs({{ok: true, preferences: {{categories: {{{json.dumps(hostile)}: {{macos: true, telegram: false}}}}}}}});",
        "renderLogTabs();",
        "process.stdout.write(JSON.stringify(painted));",
    ])
    path = tmp_path / "handlers.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    cats, logs = json.loads(run.stdout)
    for html in (cats, logs):
        # N.esc turned the quote into &#39;, so no raw "');" is left to close a handler string
        assert "onchange=" not in html and "onclick=" not in html and "');alert" not in html
    assert 'data-cat="x&#39;);alert(document.cookie);(&#39;" data-channel="macos"' in cats
    assert 'data-cat="x&#39;);alert(document.cookie);(&#39;" data-channel="telegram"' in cats
    assert 'data-log="x&#39;);alert(document.cookie);(&#39;"' in logs
    # the listeners that read them are on the containers that stay
    assert re.search(r"N\.\$\('#s-cats'\)\.addEventListener\('change'.*?dataset\.cat, box\.dataset\.channel, box\.checked", script, re.S)
    assert re.search(r"N\.\$\('#s-logtabs'\)\.addEventListener\('click'.*?switchLog\(tab\.dataset\.log\)", script, re.S)


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_minute_poll_never_asks_telegram_and_a_check_is_a_button(tmp_path):
    script = _system_script()
    program = "\n".join([
        "const urls = [];",
        "const getJSON = async (u) => { urls.push(u); return {ok: true, channels: {telegram: {configured: true, connection: 'ok', bot_username: 'b'}}}; };",
        "function renderChannels() {} function renderPrefs() {} function renderNotifHistory() {}",
        "async " + _function_source(script, "loadNotifications"),
        "let TG_CHECK = null;",
        "(async () => {",
        "  await loadNotifications(); await loadNotifications(false); await loadNotifications(true);",
        "  process.stdout.write(JSON.stringify(urls.filter((u) => u.includes('/status'))));",
        "})();",
    ])
    path = tmp_path / "poll.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    assert json.loads(run.stdout) == [
        "/api/notifications/status", "/api/notifications/status", "/api/notifications/status?check=1"]
    # what repeats on a timer says no (false), and the card the person sent may ask
    assert "setInterval(() => { if (document.visibilityState === 'visible') loadNotifications(false); }, 60000);" in script
    assert "setTimeout(() => loadNotifications(true), 1000)" in _function_source(script, "sendTestNotification")
    assert "id=\"s-check\"" in W.app.test_client().get("/system").get_data(as_text=True)


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_extra_markets_action_follows_its_own_job_and_reports_its_result(tmp_path):
    """It followed /api/refresh/status, the full pipeline's flag: not running, so
    the sheet said "Every extra market fetched." the moment the sweep started."""
    script = _system_script()
    block = re.search(r"^const ACTIONS = \[.*?^\];", script, re.S | re.M).group(0)
    program = "\n".join([
        "const N = {has: (x) => x !== null && x !== undefined && x !== ''};",
        block,
        "const a = ACTIONS.find((x) => x.key === 'extra');",
        "const out = {status: a.status, url: a.url,",
        "  running: a.read({running: true, result: {}}, {}),",
        "  done: a.read({running: false, result: {ok: true, matches: 12}}, {}),",
        "  failed: a.read({running: false, result: {ok: false, error: 'quota exhausted'}}, {}),",
        "  none: a.read({running: false, result: {}}, {})};",
        "process.stdout.write(JSON.stringify(out));",
    ])
    path = tmp_path / "extra.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    out = json.loads(run.stdout)
    assert out["status"] == "/api/refresh/extra-markets/status" and out["url"] == "/api/refresh/extra-markets"
    assert out["running"]["running"] is True and out["running"]["msg"] == ""
    assert out["done"]["running"] is False and out["done"]["ok"] is True and "12 matches" in out["done"]["msg"]
    assert out["failed"]["ok"] is False and out["failed"]["msg"] == "Failed: quota exhausted"
    assert out["none"]["ok"] is False and out["none"]["msg"].startswith("Failed:")
    assert "/api/refresh/extra-markets/status" in {r.rule for r in W.app.url_map.iter_rules()}


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_club_page_lists_the_press_eleven_as_text_and_says_why_an_eleven_is_provisional(tmp_path):
    """The press card is drawn from the line-up file's own block: how many of
    the eleven are the same, who is not (the paper's words, escaped), and
    whether anything served reads the page. A provisional eleven names the
    match that comes first, or says the fixture is two rounds out."""
    from tests.test_league_page import PRESS, _lineup
    from web import league_page as L

    with W.app.test_client() as client:
        html = client.get("/league/Inter", follow_redirects=True).get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    shown = L.predicted_xi(_lineup(True) | {"press": PRESS, "provisional": True,
                                            "ties_before": [{"date": "2026-12-09", "competition": "Champions League"}]})
    gate = {"ships": True, "ships_leads": [[18.0, 42.0], [42.0, 90.0]], "club_matches": 236,
            "eleven_right": 9.013, "record_model_eleven_right": 8.602}
    at_26h = {"hours": [18.0, 42.0], "club_matches": 122, "eleven_right": 8.885, "record_model_eleven_right": 8.508}
    read = L.predicted_xi(_lineup(True) | {"press": PRESS | {"in_the_model": True, "same_as_predicted": 1,
                                                             "eleven": PRESS["eleven"][:1], "measured": at_26h},
                                           "press_measured": gate, "provisional": True})
    # the same page read on the eve, a distance the model is not served at
    eve = L.predicted_xi(_lineup(True) | {"press": PRESS | {"hours_before_kickoff": 9.4}, "press_measured": gate})
    program = "\n".join([
        "const N = { esc: (s) => String(s ?? '').replace(/[&<>\"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'})[c]),"
        " has: (v) => v !== null && v !== undefined && !Number.isNaN(v),"
        " time: { day: (t) => new Date(t).toISOString().slice(0, 10), age: (t) => 'some time' } };",
        _function_source(script, "whyProvisional"),
        _function_source(script, "pressHtml"),
        f"const shown = {json.dumps(shown)}, read = {json.dumps(read)}, eve = {json.dumps(eve)};",
        "const beside = {...eve, press: {...eve.press, out_rule: false}};",
        "process.stdout.write(JSON.stringify({card: pressHtml(shown), why: whyProvisional(shown), read: pressHtml(read),"
        " eve: pressHtml(eve), beside: pressHtml(beside),"
        " far: whyProvisional(read), none: pressHtml({...shown, press: null}), settled: whyProvisional({provisional: false})}));",
    ])
    path = tmp_path / "press_card.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    out = json.loads(run.stdout)
    assert "1 of 3" in out["card"] and "gazzetta.it" in out["card"] and "(3-5-2)" in out["card"]
    assert "&lt;b&gt;Taremi&lt;/b&gt;" in out["card"] and "<b>Taremi</b>" not in out["card"]  # the paper's text is text
    assert "A man the page lists as out is left out" in out["card"] and "hours before a kickoff" not in out["card"]
    # the model that reads the page is in use, and not at the distance this page was read from: the card names
    # the distances it IS served at and claims neither "closer" nor "farther" (on the eve it is farther)
    where = ("at this distance from the kickoff (read 9h before it): the model reads the page 18 to 42 and"
             " 42 to 90 hours before a kickoff, where its backtest passed.")
    assert f"moves nothing else {where}" in out["eve"]
    assert f"Shown beside ours. It moves nothing {where}" in out["beside"]
    assert "closer to the match" not in out["eve"] + out["beside"]
    assert 'data-age="2026-12-04T17:45:00+00:00"' in out["card"]  # the age is re-derived on the tick
    assert "1 of 1" in out["read"] and "where we do not" not in out["read"]
    # the measurement quoted is the one taken at this distance, not the gate's headline
    assert ("The model reads this page. Measured on 122 club matches at this distance from the kickoff it got 8.9"
            " of the eleven right with it, against 8.5 without.") in out["read"]
    assert out["why"] == (" The club plays Champions League on 2026-12-09 first, so the eleven is provisional"
                          " until that is played.")
    assert out["far"] == " This fixture is two rounds out, so the eleven is provisional."
    assert out["none"] == "" and out["settled"] == ""


def test_the_club_page_shows_the_official_eleven_in_place_of_a_prediction_for_that_match(tmp_path):
    """From about an hour before kickoff the eleven is known: the page draws
    the team sheet (no start %, a ring on a man we had not predicted), says
    how the prediction did, and keeps the predicted eleven only for ANOTHER
    match (the next one, once this one has kicked off)."""
    from tests.test_league_page import _lineup, _sheet
    from web import league_page as L

    with W.app.test_client() as client:
        html = client.get("/league/Inter", follow_redirects=True).get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    sheet = _sheet()
    sheet["eleven"][10] = "<i>Man 11</i>"  # a name is the source's text
    club = {"team": "Inter", "color": "#00239c", "official": L.official_xi(sheet), "lineup": L.predicted_xi(_lineup(True))}
    program = "\n".join([
        "const N = { esc: (s) => String(s ?? '').replace(/[&<>\"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'})[c]),"
        " has: (v) => v !== null && v !== undefined && !Number.isNaN(v), kit: (c) => c,"
        " time: { day: (t) => new Date(t).toISOString().slice(0, 10), age: (t) => 'some time' } };",
        "const playerHref = (n) => '/league/Inter/' + encodeURIComponent(n);",
        "const inkOn = () => '#fff';",
        "const sideHtml = () => '<aside>side</aside>';",
        *(_function_source(script, name) for name in ("pitchOf", "pitchHtml", "officialHtml", "predictedHtml")),
        f"const club = {json.dumps(club)};",
        "const tonight = {...club, next: {match: 'Inter vs Torino'}};",
        "const after = {...club, next: {match: 'Parma vs Inter'}};",
        "const unscored = {...tonight, official: {...club.official, predicted_right: null, not_predicted: [], predicted_not_started: []}};",
        "const placeless = {...tonight, official: {...club.official, xi: club.official.xi.map(p => ({...p, position: null}))}};",
        "process.stdout.write(JSON.stringify({official: officialHtml(tonight), same: predictedHtml(tonight),"
        " next: predictedHtml(after), none: officialHtml({...club, official: null}),"
        " plain: predictedHtml({...club, official: null, next: {match: 'Inter vs Torino'}}), unscored: officialHtml(unscored),"
        " placeless: officialHtml(placeless)}));",
    ])
    path = tmp_path / "official.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    out = json.loads(run.stdout)
    assert "<h2>Official eleven</h2>" in out["official"] and "For Inter vs Torino" in out["official"]
    assert "9 of 11</b> were in the eleven we had predicted" in out["official"]
    assert "Starting and not predicted: <b>Man 10</b>, <b>&lt;i&gt;Man 11&lt;/i&gt;</b>." in out["official"]
    assert "Predicted and not starting: <b>Man 20</b>, <b>Man 21</b>." in out["official"]
    assert "<i>Man 11</i>" not in out["official"]  # text, never markup
    assert out["official"].count('class="c-pl miss"') == 2 and out["official"].count('class="c-pl"') == 9
    assert 'class="pc num"' not in out["official"]  # he starts: no percentage is claimed for it
    assert 'data-age="2026-12-12T18:47:00+00:00"' in out["official"] and "as ESPN published it" in out["official"]
    # the sheet of the next match itself stands in place of its prediction; of a match under way, above the next one's
    assert out["same"] == "" and "<h2>Predicted eleven</h2>" in out["next"] and "For Parma vs Inter" in out["next"]
    assert out["none"] == "" and "<h2>Predicted eleven</h2>" in out["plain"]
    assert 'class="pc num">86%' in out["plain"]  # the predicted pitch still carries its start %
    assert "No prediction for this match is on file" in out["unscored"] and "0 of 11" not in out["unscored"]
    # the pitch has the striker alone up front (ninth in the sheet's list), not whoever is listed last
    rows = re.findall(r'<div class="c-row">(.*?)</div></div>', out["official"].replace("\n", " "))
    assert [row.count('class="nm"') for row in rows] == [1, 4, 5, 1] and ">9</span>" in rows[-1]
    # a sheet that names no place per man is the list as published, never eleven shirts in one row
    assert 'class="c-pitch"' not in out["placeless"] and "does not say where each man plays" in out["placeless"]
    listed = out["placeless"].split("<h3>The eleven, 4-2-3-1</h3>")[1].split("</div>")[0]
    assert listed.count("<a href=") == 11 and listed.count("/league/Inter/Man%20") == 10
    assert "&lt;i&gt;Man 11&lt;/i&gt;</a>" in listed and "<i>Man 11</i>" not in out["placeless"]
