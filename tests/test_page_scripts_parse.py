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


def _system_payload(tmp_path, monkeypatch, *, gate=None, monitor=None, state=None):
    """/api/system with the three files it reports on redirected to tmp_path."""
    import json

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
    assert body["risk_gate"] == GATE_HALVED
    assert body["last_run"] == "2026-12-06T01:00:34+00:00" and body["last_run_status"] == "success"
    assert body["monitor"]["odds_api_key"]["keyless"] is True
    assert body["monitor"]["issues"] == [{"level": "WARNING", "text": "[odds_api] ODDS_API_KEY not set <no key>"}]
    assert "can_bet" not in body["bankroll_health"] and "risk_level" not in body["bankroll_health"]
    for second_copy in ("generated_at", "betting_performance", "prediction_accuracy", "feature_drift",
                        "confidence_calibration"):
        assert second_copy not in body, second_copy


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


@pytest.mark.parametrize(("gate", "monitor", "said", "not_said"), [
    (GATE_HALVED, MONITOR_KEYLESS,
     ["stakes at 50%", "Drawdown 18.7% approaching limit", "every bet is paper", "&lt;no key&gt;", ">2 issues<"],
     ["LOW", "Football-Data", "<no key>", "All systems healthy"]),
    ({"allow_betting": False, "reduce_stakes": False, "stake_multiplier": 0, "reason": "Drawdown 26% over the limit"},
     {**MONITOR_KEYLESS, "issues": [], "checks": {"odds_api_key": {"status": "OK", "detail": "Key valid, 480 of 500"}}},
     ["betting paused", "Betting paused: Drawdown 26% over the limit", "Key valid, 480 of 500", "dot--green"],
     ["stakes at", "every bet is paper"]),
    (None, None, ["no risk verdict on file", "No monitor report on file", "not checked yet"], ["no restriction"]),
    ("unreadable", "unreadable",
     ["risk verdict unreadable", "The risk gate verdict could not be read: risk_state.json is not valid JSON",
      "The monitor report could not be read: health_status.json has no 'overall_status'"],
     ["no restriction", "no risk verdict on file", "No monitor report on file"]),
])
def test_the_system_pages_health_card_draws_what_the_gate_and_the_monitor_said(tmp_path, gate, monitor, said, not_said):
    """The card is run in node on the payload: `node --check` does not see a
    call to a helper the page never defined."""
    import json

    with W.app.test_client() as client:
        html = client.get("/system").get_data(as_text=True)
    script = "\n".join(block["body"] for block in _inline_scripts(html))
    problems = {"risk_gate_problem": "", "monitor_problem": ""}
    if gate == "unreadable":
        gate, monitor = None, None
        problems = {"risk_gate_problem": "risk_state.json is not valid JSON",
                    "monitor_problem": "health_status.json has no 'overall_status'"}
    served_monitor = None if monitor is None else {
        "timestamp": monitor["timestamp"], "overall_status": monitor["overall_status"],
        "issues": [{"level": level, "text": text} for level, text in monitor["issues"]],
        "odds_api_key": monitor["checks"]["odds_api_key"],
    }
    payload = {"data_freshness": {}, "bankroll_health": {"current_bankroll": 1019.19, "drawdown": 0.187},
               "risk_gate": gate, "monitor": served_monitor, **problems}
    program = "\n".join([
        "const body = { innerHTML: '' };",
        "const badge = { textContent: '', style: {} };",
        # the page escapes through the DOM (textContent -> innerHTML): the same thing, spelled out
        "const element = () => ({ set textContent(v) { this.innerHTML = String(v).replace(/&/g, '&amp;')"
        ".replace(/</g, '&lt;').replace(/>/g, '&gt;'); } });",
        "const document = { getElementById: (id) => id === 'hm-badge' ? badge : body, createElement: element };",
        _function_source(script, "relTime"),
        _function_source(script, "escHtml"),
        _function_source(script, "gateLabel"),
        _function_source(script, "renderHealthMonitor"),
        f"renderHealthMonitor({json.dumps(payload)});",
        "process.stdout.write('>' + badge.textContent + '<' + body.innerHTML);",
    ])
    path = tmp_path / "health_card.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:1200]
    for text in said:
        assert text in run.stdout, text
    for text in not_said:
        assert text not in run.stdout, text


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
    import json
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
