"""The Odds API plan is ONE setting, and a month on the free plan fits in it.

Until 2026-12 the paid plan (100,000 credits a month) was typed into the
fetcher, the web app, two templates and a docstring, the stops were absolute
numbers of that plan, and the schedule spent 8,500-11,000 credits per Serie A
matchweek. The free plan is 500 a month. These tests pin:

  * the plan is defined once (config.settings) and nothing else carries a
    plan size, a stop or a credit threshold of its own;
  * stops, daily guide and stage profile derive from the allowance, and the
    closing capture is the last thing an empty allowance starves;
  * the lean profile spends ONLY on the morning dashboard call, the T-30
    capture and the closing capture, and every other job makes no request;
  * a whole synthetic month, driven through the real scheduling, stage and
    gating code against a fake API that bills by the documented rule, stays
    under 80% of the allowance with every kickoff slot priced and closed.
"""

from __future__ import annotations

import json
import logging
import os
import plistlib
import re
import time
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pytest
import requests as real_requests

import config.leagues as leagues_cfg
import scripts.data.fd_fixture_odds as fd_fixture_odds
import scripts.data.odds_fetcher as of
import scripts.pipeline.scheduler as sched
import scripts.utils.match_timing as mt
from config import settings

ROOT = Path(__file__).resolve().parents[1]
NY = ZoneInfo("America/New_York")  # the Mac that runs the launchd jobs
ROME = ZoneInfo("Europe/Rome")
FREE_PLAN = settings.ODDS_API_FREE_PLAN_CREDITS
SERIE_A_KEY = of.ODDS_API_LEAGUE_KEYS["serie_a"]
EPL_KEY = of.ODDS_API_LEAGUE_KEYS["premier_league"]
STAGES = {s["name"]: s for s in sched.MATCH_CLOCK_STAGES}


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """Nothing in this file may reach the-odds-api.com or ESPN."""
    from scripts.data import live_espn

    def _trip(*args, **kwargs):
        raise AssertionError("test reached the real network")

    monkeypatch.setattr(real_requests.sessions.Session, "request", _trip)
    monkeypatch.setattr(live_espn, "_get_json", _trip)


@pytest.fixture(autouse=True)
def _active_leagues_restored():
    """The active list is switched IN PLACE in this file (`_activate`) and put
    back here. Replacing the attribute with a new list looked equivalent and was
    not: a module imported for the first time inside such a test (web.app) kept
    the temporary list for the rest of the session, and every later test that
    switched leagues the shared way (tests.league_fixtures) no longer reached it."""
    before = list(leagues_cfg.ACTIVE_LEAGUES)
    yield
    leagues_cfg.ACTIVE_LEAGUES[:] = before


def _activate(*keys: str) -> None:
    leagues_cfg.ACTIVE_LEAGUES[:] = list(keys)


def _use_plan(monkeypatch, allowance: int, profile: str | None = None) -> None:
    """Configure the fetcher for a plan size the way config.settings would."""
    monkeypatch.setattr(of, "MONTHLY_LIMIT", allowance)
    monkeypatch.setattr(of, "HARD_STOP_REMAINING", settings.odds_api_hard_stop(allowance))
    monkeypatch.setattr(of, "SOFT_STOP_REMAINING", settings.odds_api_soft_stop(allowance))
    monkeypatch.setattr(of, "DAILY_LIMIT", settings.odds_api_daily_guide(allowance))
    monkeypatch.setattr(of, "ODDS_PROFILE", profile or settings.odds_api_profile(allowance))


# ---------------------------------------------------------------------------
# One definition
# ---------------------------------------------------------------------------

SCAN_DIRS = ("scripts", "web", "config", "scraper", "features", "ml")
PLAN_LITERALS = (
    # (what it is, pattern, file suffixes it applies to)
    (
        "a limit or stop re-typed as a number",
        re.compile(r"\b(?:MONTHLY_LIMIT|DAILY_LIMIT|SOFT_STOP_REMAINING|HARD_STOP_REMAINING)\s*(?::\s*int\s*)?=\s*\d"),
        (".py",),
    ),
    (
        "a plan size in a payload or as a JS fallback",
        re.compile(r"monthly_limit[\"']?\s*(?::|=|\|\||\?\?)\s*[\"']?\d"),
        (".py", ".html", ".js"),
    ),
    (
        "a credit threshold compared against a number",
        re.compile(r"\b(?:api_)?remaining(?:_int|_credits)?\s*<=?\s*[1-9]\d"),
        (".py",),
    ),
    (
        "the paid plan's size next to the thing it counts",
        re.compile(
            # adjacent, not merely on the same line: "~100k rows ... per request"
            # in a data loader is not a plan size
            r"(?i)\b(?:credits?|quota|requests?)\b[^\n]{0,12}\b(?:100[_,]?000|100 ?k|99 ?k)\b"
            r"|\b(?:100[_,]?000|100 ?k|99 ?k)\b[^\n]{0,12}\b(?:credits?|quota|requests?)\b"
        ),
        (".py", ".html", ".js"),
    ),
    (
        "the paid plan's size in a template",
        re.compile(r"\b100[_,]?000\b"),
        (".html", ".js"),
    ),
)


def _plan_literal_offenders(root: Path = ROOT) -> list[str]:
    offenders = []
    for folder in SCAN_DIRS:
        for path in (root / folder).rglob("*"):
            if path.suffix not in (".py", ".html", ".js") or not path.is_file():
                continue
            if path == Path(settings.__file__) or "vendor" in path.parts or "node_modules" in path.parts:
                continue
            text = path.read_text(errors="replace")
            for what, pattern, suffixes in PLAN_LITERALS:
                if path.suffix not in suffixes:
                    continue
                for match in pattern.finditer(text):
                    offenders.append(f"{path.relative_to(root)}: {what}: {match.group(0).strip()[:80]}")
    return offenders


def test_no_plan_literal_survives_outside_the_definition():
    """The mutation this guards: someone re-types the plan size, a stop or a
    credit threshold in a module or a template. config/settings.py is the only
    place one may live."""
    offenders = _plan_literal_offenders()
    assert not offenders, "Odds API plan literal outside config.settings:\n" + "\n".join(offenders)


def test_the_guard_catches_what_used_to_be_in_the_tree(tmp_path):
    """Every literal the guard exists for, as it was written before the plan
    became one setting. A guard that finds nothing in a clean tree proves
    nothing until it is shown the dirty one."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "web").mkdir()
    (tmp_path / "scripts" / "fetcher.py").write_text(
        "MONTHLY_LIMIT = 100000  # The Odds API 100K plan\nSOFT_STOP_REMAINING = 2000\nHARD_STOP_REMAINING = 500\n"
    )
    (tmp_path / "scripts" / "monitor.py").write_text("if remaining_int < 50:\n    pass\n")
    (tmp_path / "web" / "app.py").write_text('payload = {"monthly_limit": 100000}\nif remaining < 2000:\n    pass\n')
    (tmp_path / "web" / "page.html").write_text(
        "const limit = data.monthly_limit || 100000;\nconst pct = ((monthly / 100000) * 100).toFixed(0);\n"
    )
    (tmp_path / "web" / "keys.py").write_text('"""The Odds API key ($59/mo, 100K requests)."""\n')
    found = "\n".join(_plan_literal_offenders(tmp_path))
    for expected in (
        "fetcher.py: a limit or stop re-typed as a number: MONTHLY_LIMIT = 1",
        "fetcher.py: a limit or stop re-typed as a number: SOFT_STOP_REMAINING = 2",
        "fetcher.py: a limit or stop re-typed as a number: HARD_STOP_REMAINING = 5",
        "monitor.py: a credit threshold compared against a number: remaining_int < 50",
        'app.py: a plan size in a payload or as a JS fallback: monthly_limit": 1',
        "app.py: a credit threshold compared against a number: remaining < 20",
        "page.html: a plan size in a payload or as a JS fallback: monthly_limit || 1",
        "page.html: the paid plan's size in a template: 100000",
        "keys.py: the paid plan's size next to the thing it counts",
    ):
        assert expected in found, f"guard missed: {expected}\n{found}"


def test_the_fetcher_reads_the_one_definition():
    assert of.MONTHLY_LIMIT == settings.ODDS_API_MONTHLY_CREDITS
    assert of.HARD_STOP_REMAINING == settings.ODDS_API_HARD_STOP
    assert of.SOFT_STOP_REMAINING == settings.ODDS_API_SOFT_STOP
    assert of.DAILY_LIMIT == settings.ODDS_API_DAILY_GUIDE
    assert of.ODDS_PROFILE == settings.ODDS_API_PROFILE
    assert of.REGIONS == settings.ODDS_API_REGIONS
    summary = of.get_usage_summary()
    assert summary["monthly_limit"] == settings.ODDS_API_MONTHLY_CREDITS
    assert summary["profile"] == settings.ODDS_API_PROFILE
    assert (summary["soft_stop"], summary["hard_stop"]) == (settings.ODDS_API_SOFT_STOP, settings.ODDS_API_HARD_STOP)


def test_the_default_plan_is_the_free_one_and_the_environment_overrides_it(monkeypatch):
    monkeypatch.delenv("ODDS_API_MONTHLY_CREDITS", raising=False)
    assert settings._env_int("ODDS_API_MONTHLY_CREDITS", FREE_PLAN) == 500
    monkeypatch.setenv("ODDS_API_MONTHLY_CREDITS", "100_000")
    assert settings._env_int("ODDS_API_MONTHLY_CREDITS", FREE_PLAN) == 100_000
    for junk in ("", "lots", "-5", "0"):
        monkeypatch.setenv("ODDS_API_MONTHLY_CREDITS", junk)
        assert settings._env_int("ODDS_API_MONTHLY_CREDITS", FREE_PLAN) == 500, junk


@pytest.mark.parametrize(
    "allowance, hard, soft, daily, profile",
    [
        # free plan: every stop sits on its floor (what the money path itself costs)
        (500, 12, 60, 62, "lean"),
        # 20K plan: fractions take over, still too small for the full schedule
        (20_000, 100, 400, 1_000, "lean"),
        # the plan this system ran on: exactly its old thresholds, full schedule
        (100_000, 500, 2_000, 5_000, "full"),
    ],
)
def test_stops_guide_and_profile_derive_from_the_allowance(allowance, hard, soft, daily, profile):
    assert settings.odds_api_hard_stop(allowance) == hard
    assert settings.odds_api_soft_stop(allowance) == soft
    assert settings.odds_api_daily_guide(allowance) == daily
    assert settings.odds_api_profile(allowance) == profile
    assert hard < soft <= daily < allowance


def test_the_floors_are_what_the_money_path_costs():
    """A small plan must not derive a stop smaller than the thing it protects."""
    one_slot_everything = settings.lean_capture_cost(settings.SERIE_A_MATCHES_PER_ROUND)
    assert one_slot_everything == 12  # bulk h2h+totals (2) + alternate_totals for ten events
    assert settings.odds_api_hard_stop(FREE_PLAN) == one_slot_everything
    round_money_path = settings.SERIE_A_MATCHES_PER_ROUND * 2 * settings.lean_capture_cost(1)
    assert settings.odds_api_soft_stop(FREE_PLAN) == round_money_path == 60
    assert settings.odds_api_daily_guide(FREE_PLAN) == settings.lean_capture_cost(0) + round_money_path
    # six rounds of the dearest money path plus their dashboard calls fit the free plan
    assert settings.ROUNDS_PER_MONTH_MAX * settings.LEAN_ROUND_CREDITS_MAX <= FREE_PLAN


def test_the_profile_override_wins_only_when_it_names_a_profile(caplog):
    assert settings.odds_api_profile(500, "full") == "full"
    assert settings.odds_api_profile(100_000, " LEAN ") == "lean"
    assert settings.odds_api_profile(100_000, "") == "full"
    with caplog.at_level("WARNING"):
        assert settings.odds_api_profile(500, "turbo") == "lean"
    assert "turbo" in caplog.text
    threshold = settings.ODDS_API_FULL_PROFILE_MIN_CREDITS
    assert threshold == settings.FULL_SCHEDULE_CREDITS_PER_ROUND * settings.ROUNDS_PER_MONTH_MAX
    assert settings.odds_api_profile(threshold - 1) == "lean" and settings.odds_api_profile(threshold) == "full"


def _launchd(name: str) -> dict | None:
    path = ROOT / "config" / "launchd" / f"com.seriea-pipeline.{name}.plist"
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        return plistlib.load(fh)


def test_the_timing_constants_are_the_schedulers_and_launchds_own():
    """The slot windows are the stage windows plus one monitor tick, and the
    run hours are the launchd jobs' hours. A constant that drifts from the
    thing it mirrors prices the wrong events."""
    tick = settings.MATCH_CLOCK_TICK_MINUTES
    assert settings.LEAN_COMMIT_SLOT_MINUTES == STAGES["prediction_update"]["window"][1] + tick
    assert settings.LEAN_CLOSING_SLOT_MINUTES == STAGES["odds_T5m"]["window"][1] + tick
    assert STAGES["odds_T5m"]["critical"] is True and STAGES["odds_T5m"]["kind"] == "odds"

    monitor = _launchd("pre-kickoff-monitor")
    if monitor is not None and "StartInterval" in monitor:
        assert monitor["StartInterval"] == tick * 60
    for slot, hour in settings.DAILY_RUN_HOURS.items():
        job = _launchd(slot)
        calendar = (job or {}).get("StartCalendarInterval")
        if isinstance(calendar, dict) and "Hour" in calendar:
            assert calendar["Hour"] == hour, f"{slot} plist runs at {calendar['Hour']}, settings say {hour}"
    assert settings.daily_run_slot(settings.DAILY_RUN_HOURS["morning"]) == "morning"
    assert settings.daily_run_slot(settings.DAILY_RUN_HOURS["evening"]) == "evening"
    # a wake-time RunAtLoad just after midnight is a morning run; a late-afternoon one is not
    assert settings.daily_run_slot(0) == "morning" and settings.daily_run_slot(17) == "evening"


# ---------------------------------------------------------------------------
# A sandboxed world: tmp data dir, frozen clock, fake API
# ---------------------------------------------------------------------------


class Clock:
    def __init__(self, now: datetime):
        self.now = now


class _Response:
    def __init__(self, status: int, body, headers: dict):
        self.status_code = status
        self._body = body
        self.headers = headers

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise real_requests.exceptions.HTTPError(f"{self.status_code} from the fake Odds API", response=self)


class FakeOddsApi:
    """the-odds-api.com v4 as its usage guide bills it (read 2026-12-04):

    bulk  /sports/{sport}/odds       markets SPECIFIED x regions, free when no event comes back
    event /events/{id}/odds          unique markets RETURNED x regions
    /sports/{sport}/events           free
    /scores                          2 with daysFrom, else 1
    an allowance that cannot pay     HTTP 401, nothing billed

    Every response carries x-requests-remaining / -used / -last.
    """

    exceptions = real_requests.exceptions
    BOOKS = (("pinnacle", "Pinnacle"), ("betfair_ex_eu", "Betfair"), ("unibet_eu", "Unibet"))

    def __init__(self, clock: Clock, events: dict[str, list[dict]], allowance: int, used: int = 0):
        self.clock = clock
        self.events = events
        self.allowance = allowance
        self.used = used
        self.calls: list[dict] = []
        self.rejected = 0
        self.context = "setup"
        self.broken: set[str] = set()  # event ids whose per-event request answers HTTP 500
        self.slow: dict[str, timedelta] = {}  # event ids whose per-event answer takes this long to come back
        self.listing_down = False  # the free /events listing answers HTTP 500
        self.over = {1.5: 1.3, 2.5: 1.95}  # the Over price every book quotes, by line

    @property
    def remaining(self) -> int:
        return self.allowance - self.used

    def paid(self, context: str | None = None) -> list[dict]:
        return [c for c in self.calls if c["cost"] and (context is None or c["context"] == context)]

    def during(self, context: str) -> list[dict]:
        return [c for c in self.calls if c["context"] == context]

    def _listed(self, sport: str) -> list[dict]:
        """Upcoming and in-play events, as the API lists them."""
        now = self.clock.now
        return [
            e for e in self.events.get(sport, []) if now - timedelta(hours=2) < e["kickoff"] <= now + timedelta(days=8)
        ]

    def _markets(self, event: dict, keys: list[str]) -> list[dict]:
        home, away = event["home_team"], event["away_team"]
        shapes = {
            "h2h": [{"name": home, "price": 2.1}, {"name": away, "price": 3.6}, {"name": "Draw", "price": 3.3}],
            "totals": [
                {"name": "Over", "price": self.over[2.5], "point": 2.5},
                {"name": "Under", "price": 1.9, "point": 2.5},
            ],
            "spreads": [{"name": home, "price": 1.9, "point": -0.5}, {"name": away, "price": 1.95, "point": 0.5}],
            "btts": [{"name": "Yes", "price": 1.8}, {"name": "No", "price": 2.0}],
            "draw_no_bet": [{"name": home, "price": 1.5}, {"name": away, "price": 2.6}],
        }
        lines = [
            {"name": side, "price": price, "point": point}
            for point, over, under in ((1.5, self.over[1.5], 3.4), (3.5, 3.1, 1.36))
            for side, price in (("Over", over), ("Under", under))
        ]
        return [
            {"key": key, "title": title, "markets": [{"key": k, "outcomes": shapes.get(k, lines)} for k in keys]}
            for key, title in self.BOOKS
        ]

    def _public(self, event: dict, keys: list[str] | None = None) -> dict:
        out = {
            "id": event["id"],
            "sport_key": event["sport_key"],
            "commence_time": event["kickoff"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "home_team": event["home_team"],
            "away_team": event["away_team"],
        }
        if keys is not None:
            out["bookmakers"] = self._markets(event, keys)
        return out

    def get(self, url, params=None, timeout=None):
        params = dict(params or {})
        assert params.get("apiKey") == "test-key", "request sent without the configured key"
        parts = urlparse(url).path.strip("/").split("/")  # v4 / sports / <sport> / ...
        assert parts[:2] == ["v4", "sports"], url
        sport = parts[2] if len(parts) > 2 else ""
        tail = parts[3:]
        markets = [m for m in (params.get("markets") or "").split(",") if m]
        regions = [r for r in (params.get("regions") or "").split(",") if r]
        event_id = ""
        status = 200

        if tail == ["odds"]:
            kind = "bulk"
            listed = self._listed(sport)
            cost = len(markets) * len(regions) if listed else 0
            body = [self._public(e, markets) for e in listed]
        elif tail == ["events"]:
            kind, cost = "events_list", 0
            body = [self._public(e) for e in self._listed(sport)]
            if self.listing_down:
                status, body = 500, {"message": "internal error"}
        elif len(tail) == 3 and tail[0] == "events" and tail[2] == "odds":
            kind, event_id = "event", tail[1]
            event = next((e for e in self._listed(sport) if e["id"] == event_id), None)
            if event is None:
                status, cost, body = 404, 0, {"message": "event not found"}
            elif event_id in self.broken:
                status, cost, body = 500, 0, {"message": "internal error"}
            else:
                cost = len(set(markets)) * len(regions)
                body = self._public(event, markets)
        elif tail == ["scores"]:
            kind, cost = "scores", 2 if "daysFrom" in params else 1
            body = []
        else:
            raise AssertionError(f"the fake Odds API has no such endpoint: {url}")

        if status == 200 and cost > self.remaining:
            status, cost, body = (
                401,
                0,
                {"message": "Usage quota has been reached", "error_code": "OUT_OF_USAGE_CREDITS"},
            )
            self.rejected += 1
        self.used += cost
        self.calls.append(
            {
                "at": self.clock.now,
                "context": self.context,
                "kind": kind,
                "sport": sport,
                "markets": params.get("markets"),
                "regions": params.get("regions"),
                "event": event_id,
                "cost": cost,
                "status": status,
                "remaining": self.remaining,
            }
        )
        headers = {
            "x-requests-remaining": str(self.remaining),
            "x-requests-used": str(self.used),
            "x-requests-last": str(cost),
        }
        self.clock.now += self.slow.get(event_id, timedelta(0))
        return _Response(status, body, headers)


class World:
    def __init__(self, data: Path, clock: Clock, api: FakeOddsApi, closes: list):
        self.data = data
        self.clock = clock
        self.api = api
        self.closes = closes  # capture_clv(from_cache=...) calls made by the closing stage
        self.datetime: type[datetime] = datetime  # the frozen datetime class, for modules with their own clock
        self.real_capture_clv = None  # clv_capture.capture_clv as it was before the stub above replaced it

    def write_fixtures(self, events: dict[str, list[dict]]) -> None:
        """The Sofascore season files — BOTH leagues, as on the real disk."""
        sport_by_league = {"serie_a": SERIE_A_KEY, "premier_league": EPL_KEY}
        for path, league in mt._sofascore_fixture_files():
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {
                    "startTimestamp": int(e["kickoff"].timestamp()),
                    "homeTeam": {"name": e["home_team"]},
                    "awayTeam": {"name": e["away_team"]},
                }
                for e in events.get(sport_by_league[league], [])
            ]
            path.write_text(json.dumps(rows))

    def seed_usage(self, remaining: int, last_call: datetime, month_used: int) -> None:
        usage = of._load_usage()
        usage.update(
            remaining_credits=remaining,
            last_call=last_call.isoformat(),
            monthly_calls={last_call.astimezone(NY).strftime("%Y-%m"): month_used},
        )
        of._save_usage(usage)

    def extra_lines(self) -> dict:
        path = self.data / "upcoming" / "odds_extra_markets.json"
        return json.loads(path.read_text())["matches"] if path.exists() else {}


@pytest.fixture
def world(monkeypatch, tmp_path):
    """The fetcher and the scheduler on a tmp data dir, a frozen clock, the
    machine's own timezone, a fake Odds API, Serie A as the only active league
    and the free plan on the lean profile."""
    import scripts.betting.clv_capture as clv_capture
    import scripts.data.odds_tracker as odds_tracker

    data = tmp_path / "data"
    clock = Clock(datetime(2027, 1, 1, 5, 0, tzinfo=UTC))
    api = FakeOddsApi(clock, {}, allowance=FREE_PLAN)
    closes: list = []

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.now.astimezone(tz) if tz is not None else clock.now.astimezone().replace(tzinfo=None)

    old_tz = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    time.tzset()

    for module in (of, mt, sched):
        monkeypatch.setattr(module, "DATA_DIR", data)
    monkeypatch.setattr(mt, "datetime", Frozen)
    monkeypatch.setattr(of, "datetime", Frozen)
    monkeypatch.setattr(sched, "_utc_now", lambda: clock.now)
    monkeypatch.setattr(of, "USAGE_FILE", data / "api_usage.json")
    monkeypatch.setattr(of, "CACHE_DIR", data / "cache")
    monkeypatch.setattr(of, "LEAN_STATE_FILE", data / "cache" / "odds_lean_state.json")
    monkeypatch.setattr(of, "PICK_MARKETS_FILE", data / "upcoming" / "pick_markets_raw.json")
    monkeypatch.setattr(of, "PICK_SNAPSHOT_DIR", data / "odds_snapshots")
    monkeypatch.setattr(of, "PICK_SNAPSHOT_DIR", data / "odds_snapshots")
    monkeypatch.setattr(of, "SCORER_ODDS_FILE", data / "fantacalcio" / "scorer_odds_raw.json")
    monkeypatch.setattr(sched, "PRE_KICKOFF_STATE_FILE", data / "pipeline" / "pre_kickoff_state.json")
    monkeypatch.setattr(of, "API_KEY", "test-key")
    # No free fixtures file in this world unless a test puts one there: the real
    # one is cached under the repo's data/ and would price the sandbox with it.
    monkeypatch.setattr(fd_fixture_odds, "download", lambda now=None, cache_path=None: None)
    monkeypatch.setattr(of, "requests", api)
    monkeypatch.setattr(of.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(odds_tracker, "save_snapshot", lambda odds=None: None)
    real_capture_clv = clv_capture.capture_clv
    monkeypatch.setattr(clv_capture, "DATA_DIR", data)
    monkeypatch.setattr(
        clv_capture, "capture_clv", lambda dry_run=False, from_cache=False: closes.append(from_cache) or {"captured": 0}
    )
    _activate("serie_a")
    _use_plan(monkeypatch, FREE_PLAN)

    sandbox = World(data, clock, api, closes)
    sandbox.datetime = Frozen
    sandbox.real_capture_clv = real_capture_clv
    yield sandbox

    if old_tz is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = old_tz
    time.tzset()


def _event(event_id: str, sport: str, kickoff: datetime, home: str, away: str, **extra) -> dict:
    return {"id": event_id, "sport_key": sport, "kickoff": kickoff, "home_team": home, "away_team": away, **extra}


def _rome(day: date, hhmm: str) -> datetime:
    hour, minute = (int(x) for x in hhmm.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=ROME).astimezone(UTC)


# ---------------------------------------------------------------------------
# Budget tiers: the closing capture is the last thing starved
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "remaining, cost, routine, commit, critical",
    [
        (500, 2, True, True, True),
        (62, 2, True, True, True),  # leaves exactly the soft stop
        (61, 2, False, True, True),  # a routine call would dip into the round's money path
        (14, 2, False, True, True),  # a commit leaves exactly one full closing capture
        (13, 2, False, False, True),  # the commit is refused so the close stays payable
        (2, 2, False, False, True),  # the close runs while the allowance can pay for it
        (1, 2, False, False, False),  # and stops only when it cannot
        (1, 1, False, False, True),
        (0, 1, False, False, False),
    ],
)
def test_each_tier_must_leave_its_own_floor(world, remaining, cost, routine, commit, critical):
    world.seed_usage(remaining, world.clock.now, FREE_PLAN - remaining)
    assert of.check_quota_budget(cost=cost)[0] is routine
    assert of.check_quota_budget(commit=True, cost=cost)[0] is commit
    assert of.check_quota_budget(critical=True, cost=cost)[0] is critical
    # the daily guide is belt-and-braces for routine calls and never gates the money path
    usage = of._load_usage()
    usage["daily_calls"] = {world.clock.now.astimezone(NY).strftime("%Y-%m-%d"): of.DAILY_LIMIT}
    of._save_usage(usage)
    assert of.check_rate_limit(cost=cost)[0] is False
    assert of.check_rate_limit(commit=True, cost=cost)[0] is commit
    assert of.check_rate_limit(critical=True, cost=cost)[0] is critical


def test_a_remaining_figure_from_last_month_does_not_keep_the_stops_tripped(world):
    """The allowance resets on the 1st (UTC). A month that ended at the hard
    stop used to stay hard-stopped until some call happened to get through."""
    world.clock.now = datetime(2027, 2, 1, 0, 30, tzinfo=UTC)
    world.seed_usage(3, datetime(2027, 1, 31, 20, 0, tzinfo=UTC), 497)
    assert of.check_quota_budget()[0] is True
    summary = of.get_usage_summary()
    assert summary["api_remaining"] is None and summary["status"] == "unknown"
    # the same figure read THIS month is binding
    world.seed_usage(3, datetime(2027, 2, 1, 0, 10, tzinfo=UTC), 0)
    assert of.check_quota_budget()[0] is False
    assert of.get_usage_summary()["status"] == "hard_stop"


def test_the_cost_recorded_is_the_cost_the_api_billed(world):
    """x-requests-last is the bill. The estimate is only what we expected."""

    def response(last, remaining):
        return _Response(200, [], {"x-requests-last": str(last), "x-requests-remaining": str(remaining)})

    assert of._track_response(response(2, 498), 2, "bulk")[0] == 2
    assert of._track_response(response(0, 498), 1, "event_no_book")[0] == 0  # a market no book returned is free
    assert of._load_usage()["undercount_events"] == 0
    assert of._track_response(response(6, 492), 3, "undercounted")[0] == 6
    usage = of._load_usage()
    assert usage["undercount_events"] == 1 and usage["remaining_credits"] == 492
    assert of.get_usage_summary()["monthly_used"] == 8


def test_cost_estimates_are_markets_times_regions(world, monkeypatch):
    assert of._bulk_cost("h2h,totals") == 2 and of._bulk_cost("h2h,totals,spreads") == 3
    lean = of.action_cost_estimates()
    assert lean == {"snapshot": 0, "settle": 0, "live_poll": 0, "extra_markets": 0, "smart_refresh": 0, "pipeline": 2}
    monkeypatch.setattr(of, "ODDS_PROFILE", "full")
    full = of.action_cost_estimates()
    sweep = len(of.PER_EVENT_MARKETS) * settings.SERIE_A_MATCHES_PER_ROUND
    assert full["extra_markets"] == sweep == 60
    assert full["pipeline"] == full["smart_refresh"] == len(of.MARKETS) + sweep
    assert full["live_poll"] == of.LIVE_SCORES_COST + len(of.MARKETS) == 5
    assert full["snapshot"] == 0 and full["settle"] == 0  # a local re-read, and ESPN


# ---------------------------------------------------------------------------
# Stage profile
# ---------------------------------------------------------------------------

LEAN_STAGES = [
    "odds_T5m",
    "lineup_fetch",
    "prediction_update",
    "settlement_check",
    "fill_nudge_T10",
    "fill_verify_close",
]
SPENDING_OFF_ON_LEAN = ["odds_T72h", "odds_T24h", "odds_T6h", "odds_T3h"]
# The pick markets' early capture: the lean profile's alone, and only from a plan
# whose size affords it for every fixture of the heaviest month (not the free plan).
PLAN_SCALED = ["pick_markets_T3h"]
PAID_PLAN = 20_000  # the next published plan up from the free one; still lean


def _stages_fired_over_a_week(kickoff: datetime) -> set[str]:
    match = {
        "match": "Inter vs Udinese",
        "home_team": "Inter",
        "away_team": "Udinese",
        "kickoff_utc": kickoff,
        "date": sched._to_italy_date(kickoff),
        "league": "serie_a",
    }
    processed: dict = {}
    fired: set[str] = set()
    now = kickoff - timedelta(hours=sched.MATCH_CLOCK_LOOKAHEAD_HOURS)
    while now <= kickoff + timedelta(hours=3):
        horizon = sched._horizon_matches([match], now)
        actions, processed = sched._stages_due(horizon, processed, now, sched._to_italy_date(now))
        fired |= {name for name, matches in actions.items() if matches}
        now += timedelta(minutes=settings.MATCH_CLOCK_TICK_MINUTES)
    return fired


def test_full_still_schedules_every_stage(world, monkeypatch):
    monkeypatch.setattr(of, "ODDS_PROFILE", "full")
    # every stage but the lean profile's own early capture: on full the T-6h and
    # T-3h odds stages buy the pick markets
    on_full = [s for s in sched.MATCH_CLOCK_STAGES if s["name"] not in PLAN_SCALED]
    assert sched.active_match_clock_stages() == on_full
    fired = _stages_fired_over_a_week(datetime(2027, 1, 9, 19, 45, tzinfo=UTC))
    assert fired == set(STAGES) - set(PLAN_SCALED), f"never fired on full: {sorted(set(STAGES) - fired)}"


def test_lean_keeps_a_spending_stage_only_when_it_is_critical(world):
    assert [s["name"] for s in sched.active_match_clock_stages()] == LEAN_STAGES
    assert set(LEAN_STAGES) | set(SPENDING_OFF_ON_LEAN) | set(PLAN_SCALED) == set(STAGES)
    fired = _stages_fired_over_a_week(datetime(2027, 1, 9, 19, 45, tzinfo=UTC))
    assert fired == set(LEAN_STAGES)


def test_what_a_plan_buys_of_the_pick_markets_follows_from_its_size(world, monkeypatch):
    """The plan size is the one setting. The free plan has nothing for a wide
    capture (its share of the heaviest month is negative): the lean list at the
    commit slot, while a credit is spare. The next plan up buys every market
    the pick engine prices, at three captures a fixture, and is still lean."""
    wide = len(of.WIDE_PICK_MARKETS)
    assert set(of.WIDE_PICK_MARKETS) == set(of.LEAN_PICK_MARKETS) | set(of.PICK_EVENT_MARKETS)
    assert of.plan_pick_share(FREE_PLAN) < 0 and of.plan_pick_stages(FREE_PLAN) == ("commit",)
    assert of.plan_pick_share(PAID_PLAN) >= 3 * wide and of.plan_pick_stages(PAID_PLAN) == of.PICK_STAGES
    # the steps in between, by the share alone: one wide capture, then two
    one = next(n for n in range(FREE_PLAN, PAID_PLAN) if of.plan_pick_share(n) >= wide)
    two = next(n for n in range(one, PAID_PLAN) if of.plan_pick_share(n) >= 2 * wide)
    assert of.plan_pick_stages(one) == ("commit",) and of.plan_pick_stages(two) == ("commit", "closing")
    # the heaviest month's whole bill at three wide captures fits a fifth under the plan
    fixtures = settings.ROUNDS_PER_MONTH_MAX * settings.SERIE_A_MATCHES_PER_ROUND
    money = fixtures * 2 * settings.lean_capture_cost(1) + 31 * settings.lean_capture_cost(0)
    assert money + fixtures * 3 * wide <= 0.8 * PAID_PLAN

    monkeypatch.setattr(of, "_known_remaining", lambda usage: 450)
    monkeypatch.setattr(of, "_month_fixtures_left", lambda league, now: (10, 3))
    free = of.lean_pick_plan()
    assert free["markets"] == of.LEAN_PICK_MARKETS and free["captures"] == ("commit",)
    _use_plan(monkeypatch, PAID_PLAN)
    assert settings.odds_api_profile(PAID_PLAN) == "lean"
    monkeypatch.setattr(of, "_known_remaining", lambda usage: 19_000)
    paid = of.lean_pick_plan()
    assert paid["markets"] == of.WIDE_PICK_MARKETS and paid["captures"] == of.PICK_STAGES
    assert [s["name"] for s in sched.active_match_clock_stages() if s.get("kind") == "picks"] == PLAN_SCALED
    # an allowance that cannot be counted buys nothing, whatever the plan
    monkeypatch.setattr(of, "_known_remaining", lambda usage: None)
    assert of.lean_pick_plan()["captures"] == ()
    with pytest.raises(ValueError):
        of.fetch_pick_markets(stage="halftime")


def _pick_calls(api, markets: tuple) -> list[dict]:
    """The paid per-event requests for a list of pick markets."""
    csv = ",".join(markets)
    return [c for c in api.paid() if c["kind"] == "event" and c["markets"] == csv]


def _pick_store() -> dict:
    return json.loads(of.PICK_MARKETS_FILE.read_text())["events"]


def test_a_match_that_has_kicked_off_is_never_bought(world, monkeypatch):
    """Two kickoffs fifteen minutes apart on the paid plan: the later one's
    closing capture comes while the earlier match is being played. The first
    version bought the earlier match again seven minutes in and wrote that
    in-play price over its close. Every purchase is ahead of its own kickoff,
    and what the store holds for a started match is the last price before it,
    with the stage that bought it."""
    _use_plan(monkeypatch, PAID_PLAN)
    world.api.allowance = PAID_PLAN
    day = date(2027, 1, 9)
    first = _event("sa-a", SERIE_A_KEY, _rome(day, "20:30"), "Inter", "Milan")
    second = _event("sa-b", SERIE_A_KEY, _rome(day, "20:45"), "Roma", "Lazio")
    world.api.events = {SERIE_A_KEY: [first, second]}
    world.write_fixtures(world.api.events)

    _run_calendar(world, _rome(day, "08:00"), _rome(day, "22:00"), tick_minute=7)
    kickoff = {"sa-a": first["kickoff"], "sa-b": second["kickoff"]}
    calls = _pick_calls(world.api, of.WIDE_PICK_MARKETS)
    assert {c["event"] for c in calls} == set(kickoff)
    late = [(c["event"], c["context"], c["at"]) for c in calls if c["at"] >= kickoff[c["event"]]]
    assert late == [], f"bought after its kickoff: {late}"
    # the later match's close was bought while the earlier one was being played
    assert any(c["event"] == "sa-b" and c["at"] > first["kickoff"] for c in calls)
    store = _pick_store()
    for event_id, kept in store.items():
        assert kept["stage"] == "closing", (event_id, kept["stage"])
        taken = datetime.fromisoformat(kept["fetched_at"])
        assert timedelta(0) < kickoff[event_id] - taken <= timedelta(minutes=settings.LEAN_CLOSING_SLOT_MINUTES)


def test_an_answer_that_comes_back_after_the_kickoff_is_not_kept(world, monkeypatch):
    """A closing request sent seconds before a kickoff and answered after it
    holds an in-play price. It is paid for and not kept: the store still holds
    the capture before it, dated when THAT answer came back."""
    _use_plan(monkeypatch, PAID_PLAN)
    world.api.allowance = PAID_PLAN
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    event_id = world.api.events[SERIE_A_KEY][0]["id"]
    world.seed_usage(remaining=19_000, last_call=kickoff - timedelta(hours=2), month_used=1_000)

    world.clock.now = kickoff - timedelta(minutes=38)
    world.api.slow[event_id] = timedelta(seconds=4)
    of.fetch_pick_markets()
    before = _pick_store()[event_id]
    assert before["stage"] == "commit"
    assert datetime.fromisoformat(before["fetched_at"]) == kickoff - timedelta(minutes=38) + timedelta(seconds=4)

    held = _pick_store()
    assert len(_pick_calls(world.api, of.WIDE_PICK_MARKETS)) == 2  # the slot's two matches

    world.clock.now = kickoff - timedelta(seconds=20)
    world.api.slow[event_id] = timedelta(seconds=45)
    of.fetch_pick_markets(stage="closing")
    # the first was asked and billed; by then the second had kicked off and was not asked
    assert [c["event"] for c in _pick_calls(world.api, of.WIDE_PICK_MARKETS)[2:]] == [event_id]
    assert _pick_store() == held

    # once it has kicked off nothing is asked at all
    world.clock.now = kickoff + timedelta(minutes=5)
    world.api.slow.clear()
    of.fetch_pick_markets(stage="closing")
    of.fetch_pick_markets()
    assert len(_pick_calls(world.api, of.WIDE_PICK_MARKETS)) == 3


def test_the_full_profile_buys_no_capture_of_its_own_at_the_close(world, monkeypatch):
    """`full` has its own schedule (the T-6h and T-3h stages and every
    pre-kickoff cycle call the commit capture) and its estimate counts those.
    The plan-scaled stages are the lean profile's: asked on `full` they make no
    request."""
    _use_plan(monkeypatch, 100_000)
    world.api.allowance = 100_000
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.seed_usage(remaining=90_000, last_call=kickoff - timedelta(hours=2), month_used=1_000)
    world.clock.now = kickoff - timedelta(minutes=8)
    of.fetch_pick_markets(stage="closing")
    world.clock.now = kickoff - timedelta(hours=3)
    of.fetch_pick_markets(stage="early")
    assert world.api.calls == []
    of.fetch_pick_markets()  # its own capture still buys: the slot's two matches and the later one, 6h out
    assert len(_pick_calls(world.api, of.PICK_EVENT_MARKETS)) == 3


def test_the_close_of_the_pick_markets_waits_for_the_money_paths_close(world, monkeypatch):
    """The closing stage buys the bet markets' close first. When that capture
    does not land, nothing is spent on the pick markets in that tick."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _bj, _bets, _slot, matches = _committed(world, monkeypatch, kickoff, later=kickoff + timedelta(minutes=100))
    _use_plan(monkeypatch, PAID_PLAN)
    world.api.allowance = PAID_PLAN
    asked: list[str] = []
    monkeypatch.setattr(of, "fetch_pick_markets", lambda *a, stage="commit", **k: asked.append(stage) or {})
    world.clock.now = kickoff - timedelta(minutes=8)
    events, world.api.events = world.api.events, {}  # the API answers with nothing at T-5
    assert sched._dispatch_odds_stage(STAGES["odds_T5m"], matches) is False
    assert asked == []
    world.api.events = events
    assert sched._dispatch_odds_stage(STAGES["odds_T5m"], matches) is True
    assert asked == ["closing"]


def test_the_store_keeps_a_played_match_for_a_settlement_and_no_longer(world, monkeypatch):
    """The store is merge-written by event id. A played match stays while a
    settlement can still read its last price (`PICK_STORE_KEEP_DAYS`); after
    that it is dropped at the next write (every capture is in the archive)."""
    _use_plan(monkeypatch, PAID_PLAN)
    world.api.allowance = PAID_PLAN
    kickoff = datetime(2027, 1, 30, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff, n=1)
    event_id = world.api.events[SERIE_A_KEY][0]["id"]
    world.seed_usage(remaining=19_000, last_call=kickoff - timedelta(hours=2), month_used=1_000)

    def played(days_ago: int) -> dict:
        then = kickoff - timedelta(days=days_ago)
        return {"home": "Roma", "away": "Lazio", "commence": then.isoformat().replace("+00:00", "Z"),
                "fetched_at": (then - timedelta(minutes=8)).isoformat(), "bookmakers": []}  # fmt: skip

    of.PICK_MARKETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    of.PICK_MARKETS_FILE.write_text(json.dumps({"events": {
        "last-week": played(7), "last-month": played(of.PICK_STORE_KEEP_DAYS + 2), "undated": {"home": "x", "away": "y"},
    }}))  # fmt: skip
    world.clock.now = kickoff - timedelta(minutes=38)
    of.fetch_pick_markets()
    assert set(_pick_store()) == {event_id, "last-week", "undated"}


def test_full_bills_what_it_estimates(world, monkeypatch):
    """`full` = the old schedule with honest numbers: a tagged snapshot with the
    extras sweep is three bulk requests (one market each) plus six markets per
    event, and the tracker's estimate equals the API's bill on every request."""
    _use_plan(monkeypatch, 100_000)
    world.api.allowance = 100_000
    kickoff = world.clock.now + timedelta(hours=6)
    world.api.events = {
        SERIE_A_KEY: [
            _event("a", SERIE_A_KEY, kickoff, "Inter", "Udinese"),
            _event("b", SERIE_A_KEY, kickoff, "Roma", "Atalanta"),
        ]
    }
    world.api.context = "T-6h"
    odds = of.fetch_tagged_snapshot(league="serie_a", include_extra_markets=True, tag="odds_T6h")

    assert set(odds) == {"Inter vs Udinese", "Roma vs Atalanta"}
    bulk = [c for c in world.api.calls if c["kind"] == "bulk"]
    assert sorted(c["markets"] for c in bulk) == ["h2h", "spreads", "totals"] and all(c["cost"] == 1 for c in bulk)
    per_event = [c for c in world.api.calls if c["kind"] == "event"]
    assert len(per_event) == 2 and all(c["cost"] == len(of.PER_EVENT_MARKETS) == 6 for c in per_event)
    assert world.api.used == 3 + 2 * 6
    usage = of.get_usage_summary()
    assert usage["monthly_used"] == world.api.used and usage["api_remaining"] == world.api.remaining
    assert usage["undercount_events"] == 0 and usage["monthly_limit"] == 100_000 and usage["profile"] == "full"
    assert all(h["credits_used"] == h["estimated"] for h in of._load_usage()["history"])


# ---------------------------------------------------------------------------
# Lean: what spends, and what must not make a request at all
# ---------------------------------------------------------------------------


def _one_slot(world, kickoff: datetime, n: int = 2, later: datetime | None = None) -> list[dict]:
    """`n` Serie A events in one kickoff slot, one more in a later slot, and an
    EPL fixture the same afternoon that nothing may ever ask about."""
    pairs = [("Inter", "Udinese"), ("Roma", "Atalanta"), ("Napoli", "Lazio")][:n]
    slot = [_event(f"sa{i}", SERIE_A_KEY, kickoff, home, away) for i, (home, away) in enumerate(pairs)]
    events = {
        SERIE_A_KEY: slot + [_event("sa-later", SERIE_A_KEY, later or kickoff + timedelta(hours=3), "Milan", "Como")],
        EPL_KEY: [_event("epl0", EPL_KEY, kickoff, "Arsenal", "Chelsea")],
    }
    world.api.events = events
    world.write_fixtures(events)
    return slot


def test_the_t30_capture_buys_the_bulk_call_and_the_slot_and_nothing_else(world):
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    slot = _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=38)
    world.api.context = "T-30"
    odds, problem = of.fetch_commit_odds()

    assert problem is None
    assert set(odds) == {"Inter vs Udinese", "Roma vs Atalanta", "Milan vs Como"}  # the bulk call prices every event
    calls = world.api.calls
    assert [(c["kind"], c["markets"], c["regions"], c["cost"]) for c in calls] == [
        ("bulk", "h2h,totals", "eu", 2),  # ONE request for both markets
        ("event", "alternate_totals", "eu", 1),
        ("event", "alternate_totals", "eu", 1),
    ]
    assert sorted(c["event"] for c in calls if c["kind"] == "event") == sorted(e["id"] for e in slot)
    assert world.api.used == settings.lean_capture_cost(2) == 4
    # the O/U 1.5 line is on disk for the slot, per book, and not for the later slot
    lines = world.extra_lines()
    assert set(lines) == {"Inter vs Udinese", "Roma vs Atalanta"}
    over_1_5 = lines["Inter vs Udinese"]["alternate_totals"]["1.5"]
    assert over_1_5["over"] == 1.3 and {b["bookmaker"] for b in over_1_5["all_bookmakers"]} >= {"Pinnacle"}
    # spreads were not bought
    saved = json.loads((world.data / "upcoming" / "odds_full.json").read_text())["matches"]
    assert saved["Inter vs Udinese"]["spreads"] == [] and saved["Inter vs Udinese"]["totals"]


def test_a_t30_re_fired_by_a_late_team_sheet_pays_once(world):
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=38)
    of.fetch_commit_odds()
    spent = world.api.used
    world.clock.now = kickoff - timedelta(minutes=23)
    odds, problem = of.fetch_commit_odds()
    assert problem is None and "Inter vs Udinese" in odds
    assert world.api.used == spent and len(world.api.calls) == 3, "the re-fire bought the slot a second time"
    # a capture that has aged out of the cache window is bought again
    world.clock.now = kickoff - timedelta(minutes=38) + timedelta(minutes=of.CACHE_DURATION_MINUTES + 1)
    world.api.events[SERIE_A_KEY][0]["kickoff"] = world.clock.now + timedelta(minutes=30)
    of.fetch_commit_odds()
    assert world.api.used > spent


def test_the_closing_capture_is_critical_and_reaches_the_journal(world):
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    slot = _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=8)
    world.seed_usage(5, world.clock.now, 495)  # far below the hard stop
    world.api.used = FREE_PLAN - 5
    matches = [{"match": "Inter vs Udinese", "league": "serie_a", "kickoff_utc": kickoff}]
    assert sched._dispatch_odds_stage(STAGES["odds_T5m"], matches) is True

    assert [(c["kind"], c["cost"]) for c in world.api.calls] == [("bulk", 2), ("event", 1), ("event", 1)]
    assert sorted(c["event"] for c in world.api.calls if c["kind"] == "event") == sorted(e["id"] for e in slot)
    assert world.api.remaining == 1 and world.api.rejected == 0
    assert world.closes == [True], "the closing prices were not written to the pending bets"
    # the NEXT slot's T-30 commit is refused at this balance without a request:
    # the close is what the last credits are for
    world.clock.now = kickoff + timedelta(hours=3) - timedelta(minutes=38)
    world.api.calls.clear()
    odds, problem = of.fetch_commit_odds()
    assert problem and "HARD STOP" in problem and world.api.calls == []


def test_a_t30_with_no_kickoff_inside_its_window_buys_nothing(world):
    """Fired for another league's match, or run by hand hours early: there is
    no slot to price, so no bulk call is paid for one — and nothing went wrong."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(hours=3)
    assert of.fetch_commit_odds() == ({}, None)
    # the API's own free listing was asked before the answer was allowed to be "none"
    assert [(c["kind"], c["sport"], c["cost"]) for c in world.api.calls] == [("events_list", SERIE_A_KEY, 0)]


def test_the_commit_is_bought_whole_or_not_at_all(world):
    """One credit short of the slot: the bulk call alone would fit above the
    hard stop, and used to be paid before the slot's O/U 1.5 lines were refused
    one by one."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=38)
    cost = settings.lean_capture_cost(2)
    left = of.HARD_STOP_REMAINING + cost - 1
    world.api.used = FREE_PLAN - left
    world.seed_usage(left, world.clock.now, FREE_PLAN - left)
    odds, problem = of.fetch_commit_odds()
    assert problem and "HARD STOP" in problem
    assert world.api.calls == [], "part of a commit was bought"

    world.api.used -= 1  # exactly enough: the whole slot, and the close of it stays payable
    world.seed_usage(left + 1, world.clock.now, FREE_PLAN - left - 1)
    odds, problem = of.fetch_commit_odds()
    assert problem is None and len(world.api.paid()) == 3
    assert world.api.remaining == of.HARD_STOP_REMAINING


def _bulk_on_disk(world, *matches: tuple[str, str, datetime]) -> None:
    """odds_full.json as an earlier bulk call left it, under the names given."""
    path = world.data / "upcoming" / "odds_full.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {
        f"{home} vs {away}": {
            "home_team": home,
            "away_team": away,
            "commence_time": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        for home, away, kickoff in matches
    }
    path.write_text(json.dumps({"fetched_at": (world.clock.now - timedelta(hours=5)).isoformat(), "matches": rows}))


def test_the_commit_is_costed_on_every_fixture_the_calendar_or_the_disk_knows(world):
    """The disk holds one of the slot's two fixtures (the morning call ran
    before the API listed the other). Costed on the disk's names alone the
    commit looked a credit cheaper, was let through, and its second line was
    refused after the bulk call had been paid."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=38)
    _bulk_on_disk(world, ("Inter", "Udinese", kickoff))
    left = of.HARD_STOP_REMAINING + settings.lean_capture_cost(2) - 1  # pays for one line, not for two
    world.api.used = FREE_PLAN - left
    world.seed_usage(left, world.clock.now, FREE_PLAN - left)
    odds, problem = of.fetch_commit_odds()
    assert problem and "HARD STOP" in problem
    assert world.api.calls == [], "part of a commit was bought"

    # ... and a fixture the two spell differently is one event, not two: at exactly
    # the cost of the slot the commit is bought, not refused for four events
    _bulk_on_disk(world, ("Internazionale", "Udinese", kickoff), ("AS Roma", "Atalanta", kickoff))
    world.api.used -= 1
    world.seed_usage(left + 1, world.clock.now, FREE_PLAN - left - 1)
    odds, problem = of.fetch_commit_odds()
    assert problem is None and len(world.api.paid()) == 3
    assert world.api.remaining == of.HARD_STOP_REMAINING


def test_a_slot_that_cannot_be_ruled_out_is_a_problem(world):
    """The scheduler fired for a kickoff only its own listing knew. When the
    T-30 run cannot read that listing either, "no slot" would be a guess — and
    a quiet exit on a guess is a bet that silently never happened."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    world.api.events = {SERIE_A_KEY: [_event("sa0", SERIE_A_KEY, kickoff, "Inter", "Udinese")]}  # no calendar row
    world.clock.now = kickoff - timedelta(minutes=38)
    world.api.listing_down = True
    odds, problem = of.fetch_commit_odds()
    assert odds == {} and problem and "could not be read" in problem
    assert world.api.paid() == []
    assert of.list_upcoming_events("serie_a") == []  # the public listing keeps its contract: [] on any failure

    world.api.listing_down = False  # the listing answers: the slot is found, costed and bought
    odds, problem = of.fetch_commit_odds()
    assert problem is None and "Inter vs Udinese" in odds
    assert world.api.used == settings.lean_capture_cost(1)


def test_a_machine_with_no_key_buys_nothing_and_nothing_failed(world, monkeypatch, caplog):
    """No key is a standing state the health check reports, not a capture that
    failed: a failure card per kickoff slot would repeat it eight times a round.
    With no free fixtures file either there is nothing to price."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=38)
    monkeypatch.setattr(of, "API_KEY", "")
    with caplog.at_level("WARNING"):
        assert of.fetch_commit_odds() == ({}, None)
    assert world.api.calls == []
    assert any("no Odds API key is configured" in r.getMessage() for r in caplog.records)


def test_with_no_key_the_slate_is_priced_from_the_free_file_and_every_price_is_paper(world, monkeypatch):
    """The lean T-30 and the dashboard call used to return nothing with no key,
    so the engine priced no match and the paper record stopped. The free
    fixtures file prices the slate; its source and its own (old) timestamp ride
    on every row, and price_is_takeable keeps all of it out of the real journal."""
    import scripts.betting.betting_unified as betting_unified

    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=38)
    sampled = world.clock.now - timedelta(hours=20)
    uk = kickoff.astimezone(fd_fixture_odds.UK)
    csv = (
        "Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A,BWH,BWD,BWA,B365>2.5,B365<2.5,BFE>2.5,BFE<2.5\n"
        f"I1,{uk:%d/%m/%Y},{uk:%H:%M},Inter,Udinese,1.40,4.75,8.00,1.42,4.60,7.75,1.70,2.15,1.74,2.20\n"
    )
    monkeypatch.setattr(
        fd_fixture_odds, "download",
        lambda now=None, cache_path=None: {"text": csv, "fetched_at": world.clock.now.isoformat(),
                                           "last_modified": sampled.isoformat()},
    )
    monkeypatch.setattr(of, "API_KEY", "")
    monkeypatch.setattr(fd_fixture_odds, "datetime", world.datetime)  # the file is read on the world's clock too

    odds, problem = of.fetch_commit_odds()
    assert problem is None and world.api.calls == []
    row = odds["Inter vs Udinese"]
    assert row["source"] == fd_fixture_odds.SOURCE and datetime.fromisoformat(row["priced_at"]) == sampled
    assert betting_unified.price_is_takeable(row["priced_at"], world.clock.now, row["source"])[0] is False

    # the dashboard call is the same answer, and a second run does not re-read an unchanged file as new
    assert set(of.fetch_and_save_odds()) == {"Inter vs Udinese"}
    saved = json.loads((world.data / "upcoming" / "odds_full.json").read_text())
    assert saved["source"] == fd_fixture_odds.SOURCE and datetime.fromisoformat(saved["priced_at"]) == sampled
    assert world.api.calls == []


def test_a_betting_gate_that_cannot_be_read_does_not_take_the_tick_down(world, monkeypatch, caplog):
    """buys_prices_for is asked inside the scheduler tick that also owns the
    lineups, the T-30 launch and settlement. A broken engine gate answers with
    the engine's own default (Serie A on, the rest gated) and a warning."""
    import scripts.betting.betting_unified as betting_unified

    def broken(league):
        raise RuntimeError("deployment state unreadable")

    _activate("serie_a", "premier_league")
    monkeypatch.setattr(betting_unified, "_league_betting_enabled", broken)
    with caplog.at_level("WARNING"):
        assert of.buys_prices_for("serie_a") is True
        assert of.buys_prices_for("premier_league") is False
    assert any("betting gate could not be read" in r.getMessage() for r in caplog.records)
    monkeypatch.setattr(of, "ODDS_PROFILE", "full")  # full buys for every active league and does not ask
    assert of.buys_prices_for("premier_league") is True


def test_the_days_dashboard_call_is_claimed_once(world):
    """The morning and evening jobs are both RunAtLoad: a wake starts two
    pipelines in the same second, and only one of them may buy the call."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    start = Barrier(8)

    def claim(_):
        start.wait(timeout=10)
        return of._claim_bulk_day("serie_a", "2027-01-08")

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sorted(pool.map(claim, range(8))) == [False] * 7 + [True]
    assert of._claim_bulk_day("premier_league", "2027-01-08") is True  # the latch is per league
    assert of._claim_bulk_day("serie_a", "2027-01-09") is True  # and per day
    of._set_bulk_day("serie_a", None)  # a call that did not land gives the day back
    assert of._claim_bulk_day("serie_a", "2027-01-09") is True


def test_a_response_without_the_header_does_not_refresh_the_remaining_figure(world):
    """`last_call` moves on every response; the remaining figure is dated by
    the response that carried it, or January's balance would pass for February's."""
    world.clock.now = datetime(2027, 1, 31, 23, 0, tzinfo=UTC)
    of.track_api_call(credits_remaining=5, estimated_cost=2, endpoint="bulk")  # January ends below the hard stop
    assert of.check_quota_budget(commit=True, cost=4)[0] is False
    world.clock.now = datetime(2027, 2, 1, 6, 0, tzinfo=UTC)
    of.track_api_call(credits_remaining=None, estimated_cost=0, endpoint="events_list")  # no header on this one
    usage = of._load_usage()
    assert mt.to_utc(usage["remaining_at"]) < mt.to_utc(usage["last_call"])
    assert of._known_remaining(usage) is None
    assert of.check_quota_budget(commit=True, cost=4)[0] is True


def test_the_spend_of_one_run_is_read_from_a_counter_that_never_changes_source(world):
    """monthly_used goes from the tracker's own sum to the API's count on a
    month's first response; a before/after difference across that switch is a
    large negative number, not what the run spent."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=38)
    usage = of._load_usage()
    usage.update(monthly_calls={"2027-01": 3000}, total_calls=3000)  # the paid plan's spend, before the switch
    of._save_usage(usage)
    before = of.get_usage_summary()
    assert of.fetch_commit_odds()[1] is None
    after = of.get_usage_summary()
    assert after["credits_tracked"] - before["credits_tracked"] == world.api.used == settings.lean_capture_cost(2)
    assert after["monthly_used"] - before["monthly_used"] < 0


def _old_line(kickoff: datetime, home: str, away: str) -> dict:
    return {
        "home_team": home,
        "away_team": away,
        "commence_time": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "alternate_totals": {"1.5": {"over": 1.9, "under": 1.9, "all_bookmakers": []}},
    }


def test_a_slot_event_never_keeps_an_older_line(world, caplog):
    """After a capture a slot event has the line just bought, or no line: the
    engine and the closing-line capture read this file with no freshness check."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    slot = _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=38)
    path = world.data / "upcoming" / "odds_extra_markets.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # what the full profile's last sweep left behind, days ago: no capture stamps
    path.write_text(
        json.dumps(
            {
                "fetched_at": "2026-12-30T08:00:00+00:00",
                "matches": {
                    "Inter vs Udinese": _old_line(kickoff, "Inter", "Udinese"),
                    "Roma vs Atalanta": _old_line(kickoff, "Roma", "Atalanta"),
                    "Milan vs Como": _old_line(kickoff + timedelta(hours=3), "Milan", "Como"),
                },
            }
        )
    )
    world.api.broken = {slot[1]["id"]}  # Roma vs Atalanta: its per-event request fails
    with caplog.at_level("WARNING"):
        odds, problem = of.fetch_commit_odds()

    assert problem is None and "Roma vs Atalanta" in odds  # the bulk call landed: h2h and O/U 2.5 are fresh
    lines = world.extra_lines()
    assert set(lines) == {"Inter vs Udinese"}, "an old line survived the capture"
    assert lines["Inter vs Udinese"]["alternate_totals"]["1.5"]["over"] == 1.3
    assert any("NOT captured for Roma vs Atalanta" in r.getMessage() for r in caplog.records)

    # a re-fire asks for the missing line again instead of reusing a capture that did not price the slot
    world.api.broken = set()
    world.clock.now += timedelta(minutes=15)
    of.fetch_commit_odds()
    assert set(world.extra_lines()) == {"Inter vs Udinese", "Roma vs Atalanta"}

    # another slot's line survives a capture it is not part of only while it is inside the cache window
    later = _old_line(kickoff + timedelta(hours=3), "Milan", "Como")
    of.save_extra_markets({"Milan vs Como": later}, merge=True, markets=[of.LEAN_EVENT_MARKET])
    world.clock.now += timedelta(minutes=10)
    of.save_extra_markets({}, merge=True, markets=[of.LEAN_EVENT_MARKET], drop={"Inter vs Udinese"})
    assert set(world.extra_lines()) == {"Roma vs Atalanta", "Milan vs Como"}
    world.clock.now += timedelta(minutes=of.CACHE_DURATION_MINUTES)  # Milan kicks off in two hours; its line aged out
    of.save_extra_markets({}, merge=True, markets=[of.LEAN_EVENT_MARKET])
    assert world.extra_lines() == {}


def _place_bets(world, monkeypatch) -> dict:
    """Over 1.5 on Inter-Udinese and Over 2.5 on Roma-Atalanta in the real
    journal (on the world's disk), at the prices the fake API quotes."""
    import scripts.betting.bet_journal as bet_journal

    world.data.mkdir(parents=True, exist_ok=True)
    # the lock is derived from the journal's own folder, so it follows the redirect
    monkeypatch.setattr(bet_journal, "JOURNAL_PATH", world.data / "bet_journal.json")
    ids = {}
    for match, line, taken, sharp in (("Inter vs Udinese", 1.5, 1.33, 1.3), ("Roma vs Atalanta", 2.5, 2.0, 1.95)):
        ids[line] = bet_journal.add_bet(
            {
                "match": match,
                "date": "2027-01-09",
                "market": f"O/U {line}",
                "selection": f"Over {line}",
                "model_prob": 0.8,
                "sharp_implied_prob": 0.75,
                "edge_pct": 3.0,
                "odds": taken,
                "bookmaker": "Unibet",
                "avg_odds": taken,
                "pinnacle_odds": sharp,
                "entry_sharp_odds": sharp,
                "entry_sharp_book": "Pinnacle",
                "stake": 10.0,
                "confidence": "MEDIUM",
                "factors": [],
            }
        )
    return ids


def _committed(world, monkeypatch, kickoff: datetime, later: datetime | None = None):
    """A slot priced by its T-30 capture, two bets journaled on those prices
    and the scheduler's post-T-30 CLV capture — the real capture_clv, not the
    world's stub."""
    import scripts.betting.bet_journal as bet_journal
    import scripts.betting.clv_capture as clv_capture

    slot = _one_slot(world, kickoff, later=later)
    monkeypatch.setattr(clv_capture, "capture_clv", world.real_capture_clv)

    world.clock.now = kickoff - timedelta(minutes=38)
    assert of.fetch_commit_odds()[1] is None
    world.clock.now += timedelta(seconds=40)  # the engine journals on the prices just bought
    ids = _place_bets(world, monkeypatch)
    world.clock.now += timedelta(seconds=20)
    summary = world.real_capture_clv(from_cache=True)
    assert summary["captured"] == 2 and summary["entry_snapshot"] == 2

    def bets() -> dict:
        return {
            line: next(b for b in bet_journal.get_pending_bets() if b["bet_id"] == bet_id)
            for line, bet_id in ids.items()
        }

    matches = [{"match": "Inter vs Udinese", "league": "serie_a", "kickoff_utc": kickoff}]
    return bet_journal, bets, slot, matches


def test_the_t30_snapshot_is_the_entry_and_only_the_closing_capture_is_the_close(world, monkeypatch):
    """The T-30 run reads its own capture back into the journal. That price is
    what the bet was made on: stored, but with no book behind it, so the stake
    gate's movement leg does not count a movement of exactly zero."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    bj, bets, _slot, matches = _committed(world, monkeypatch, kickoff)
    for line, entry in ((1.5, 1.3), (2.5, 1.95)):
        bet = bets()[line]
        assert bet["closing_odds"] == entry and bet["closing_source"].endswith("(entry snapshot)")
        assert bj.closing_book(bet) is None and bet["clv_move_pct"] is None

    world.api.over = {1.5: 1.25, 2.5: 1.85}  # the line moves our way
    world.clock.now = kickoff - timedelta(minutes=8)
    assert sched._dispatch_odds_stage(STAGES["odds_T5m"], matches) is True
    for line, entry, close in ((1.5, 1.3, 1.25), (2.5, 1.95, 1.85)):
        bet = bets()[line]
        assert bet["closing_odds"] == close and bj.closing_book(bet) == "Pinnacle"
        assert bet["clv_move_pct"] == round((1 / close - 1 / entry) * 100, 2)


def test_a_closing_capture_that_does_not_land_writes_no_close(world, monkeypatch, caplog):
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    bj, bets, _slot, matches = _committed(world, monkeypatch, kickoff, later=kickoff + timedelta(minutes=100))
    world.clock.now = kickoff - timedelta(minutes=8)
    events, world.api.events = world.api.events, {}  # the API answers with nothing at T-5
    with caplog.at_level("ERROR"):
        assert sched._dispatch_odds_stage(STAGES["odds_T5m"], matches) is False
    assert any("did NOT land" in r.getMessage() and "Inter vs Udinese" in r.getMessage() for r in caplog.records)
    for bet in bets().values():
        assert bj.closing_book(bet) is None and bet["clv_move_pct"] is None, "an entry price became evidence"

    # the next slot's capture finds the match in play, a goal up: that is not a close either
    world.api.events = events
    world.api.over = {1.5: 1.02, 2.5: 1.2}
    world.clock.now = kickoff + timedelta(minutes=50)
    assert of.fetch_commit_odds()[1] is None
    assert world.real_capture_clv(from_cache=True)["captured"] == 0
    assert {line: bet["closing_odds"] for line, bet in bets().items()} == {1.5: 1.3, 2.5: 1.95}
    assert all(bj.closing_book(bet) is None for bet in bets().values())


def test_with_no_key_the_closing_stage_asks_nothing_and_raises_no_alarm(world, monkeypatch, caplog):
    """A keyless day is a supported state. The stage used to ask, get nothing,
    and write "the closing capture did NOT land" at ERROR for every kickoff."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    bj, bets, _slot, matches = _committed(world, monkeypatch, kickoff)
    before = {line: (bet["closing_odds"], bet["closing_source"]) for line, bet in bets().items()}
    world.clock.now = kickoff - timedelta(minutes=8)
    monkeypatch.setattr(of, "API_KEY", "")

    def _no_request(*args, **kwargs):
        raise AssertionError("a request was made with no key")

    monkeypatch.setattr(of, "fetch_tagged_snapshot", _no_request)
    with caplog.at_level("INFO"):
        assert sched._dispatch_odds_stage(STAGES["odds_T5m"], matches) is True
    assert not [r for r in caplog.records if r.levelname in ("ERROR", "WARNING")], caplog.text
    assert any("there is no Odds API key" in r.getMessage() and "Inter vs Udinese" in r.getMessage()
               and "no closing price" in r.getMessage() for r in caplog.records)
    # nothing was written as a close, and no entry price became evidence
    assert {line: (bet["closing_odds"], bet["closing_source"]) for line, bet in bets().items()} == before
    assert all(bj.closing_book(bet) is None for bet in bets().values())


def test_a_closing_capture_that_misses_one_line_closes_the_rest(world, monkeypatch):
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    bj, bets, slot, matches = _committed(world, monkeypatch, kickoff)
    world.api.over = {1.5: 1.25, 2.5: 1.85}
    world.api.broken = {slot[0]["id"]}  # Inter vs Udinese: no alternate_totals at T-5
    world.clock.now = kickoff - timedelta(minutes=8)
    assert sched._dispatch_odds_stage(STAGES["odds_T5m"], matches) is True
    low, high = bets()[1.5], bets()[2.5]
    assert high["closing_odds"] == 1.85 and bj.closing_book(high) == "Pinnacle"  # the bulk call carried O/U 2.5
    assert low["closing_odds"] == 1.3 and bj.closing_book(low) is None  # no line bought: still the entry, no evidence
    assert "Inter vs Udinese" not in world.extra_lines(), "the T-30 line was left standing as the close"


def test_on_full_a_run_served_from_the_cache_does_not_redate_the_prices(world, monkeypatch):
    """full: a T-30 re-fired by a late team sheet is answered from the
    60-minute market cache and rewrites the odds files. Dated with the time of
    that rewrite, the prices the bet was made on looked newer than the bet, and
    the CLV capture stored them as its close: Pinnacle tag, movement 0.00."""
    import scripts.betting.bet_journal as bet_journal

    _use_plan(monkeypatch, 100_000)
    world.api.allowance = 100_000
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)

    read_at = world.clock.now = kickoff - timedelta(minutes=38)
    assert "Roma vs Atalanta" in of.fetch_and_save_odds(use_cache=True)  # the T-30 run buys
    bought = len(world.api.paid())
    world.clock.now += timedelta(seconds=40)
    _place_bets(world, monkeypatch)

    world.clock.now = kickoff - timedelta(minutes=23)  # the team sheet lands: the T-30 runs again
    assert "Roma vs Atalanta" in of.fetch_and_save_odds(use_cache=True)
    assert bought and len(world.api.paid()) == bought, "the re-fire was not answered from the cache"
    for name in ("odds_full.json", "odds_extra_markets.json"):
        saved = json.loads((world.data / "upcoming" / name).read_text())
        assert mt.to_utc(saved["fetched_at"]) == read_at, f"{name} re-dated the prices it holds"

    summary = world.real_capture_clv(from_cache=True)
    assert (summary["captured"], summary["entry_snapshot"]) == (2, 2)
    for bet in bet_journal.get_pending_bets():
        assert bet["closing_source"].endswith("(entry snapshot)"), bet["closing_source"]
        assert bet_journal.closing_book(bet) is None and bet["clv_move_pct"] is None

    # a fetch that does pay is dated now
    world.clock.now = kickoff - timedelta(minutes=8)
    of.fetch_and_save_odds(use_cache=False)
    saved = json.loads((world.data / "upcoming" / "odds_full.json").read_text())
    assert mt.to_utc(saved["fetched_at"]) == world.clock.now


def test_a_cached_price_that_cannot_say_when_it_was_read_is_never_a_close(world, monkeypatch):
    """Evidence is not assumed: a file with no read time (written by hand, by an
    older build, by anything that is not a capture) closes no bet."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    bj, bets, _slot, _matches = _committed(world, monkeypatch, kickoff)
    world.api.over = {1.5: 1.25, 2.5: 1.85}
    world.clock.now = kickoff - timedelta(minutes=8)
    assert of.capture_slot("serie_a", within_minutes=30, purpose="closing", critical=True)[1] is None
    for name in ("odds_full.json", "odds_extra_markets.json"):
        path = world.data / "upcoming" / name
        payload = json.loads(path.read_text())
        path.write_text(json.dumps({k: v for k, v in payload.items() if k not in ("fetched_at", "captured")}))

    summary = world.real_capture_clv(from_cache=True)
    assert (summary["captured"], summary["undated"], summary["entry_snapshot"]) == (2, 2, 0)
    for bet in bets().values():
        assert bet["closing_source"].endswith("(undated snapshot)")
        assert bj.closing_book(bet) is None and bet["clv_move_pct"] is None


def test_each_price_is_dated_by_the_request_that_bought_it():
    """The bulk file and the per-event file are bought by different requests.
    A double-chance or BTTS price read from the per-event file is as old as
    THAT file, whatever the bulk file says."""
    import scripts.betting.clv_capture as clv

    bet = {"placed_at": "2027-01-09T13:23:00+00:00"}
    entry = {
        clv.SNAPSHOT_AT: "2027-01-09T13:52:00+00:00",  # the closing capture's bulk call
        clv.ALT_SNAPSHOT_AT: "2027-01-09T13:22:00+00:00",  # the per-event prices are still the T-30's
        clv.EXTRAS_MARKETS: ["alternate_totals", "double_chance"],
    }
    assert clv._snapshot_note(bet, entry, "totals.2.5.over (3 bm) [Pinnacle]") is None
    assert clv._snapshot_note(bet, entry, "alt_totals.1.5.over (3 bm) [Pinnacle]") == clv.ENTRY_SNAPSHOT_NOTE
    assert clv._snapshot_note(bet, entry, "dc.1X (3 bookmakers) [Pinnacle]") == clv.ENTRY_SNAPSHOT_NOTE
    assert clv._snapshot_note(bet, entry, "btts.Yes") is None  # BTTS came with the bulk file on this entry
    # an entry with no stamp key was fetched by the capture itself: read now
    assert clv._snapshot_note(bet, {"totals": []}, "totals.2.5.over (3 bm) [Pinnacle]") is None
    # a cached entry that cannot say when, or a bet that cannot say when: no evidence
    assert clv._snapshot_note(bet, {clv.SNAPSHOT_AT: None}, "totals.2.5.over") == clv.UNDATED_SNAPSHOT_NOTE
    assert clv._snapshot_note({}, entry, "totals.2.5.over") == clv.UNDATED_SNAPSHOT_NOTE
    # neither note leaves a book tag where bet_journal.closing_book() reads it
    from scripts.betting.bet_journal import closing_book

    for note in (clv.ENTRY_SNAPSHOT_NOTE, clv.UNDATED_SNAPSHOT_NOTE):
        assert closing_book({"closing_source": f"totals.2.5.over (3 bm) [Pinnacle] {note}"}) is None
    assert closing_book({"closing_source": "totals.2.5.over (3 bm) [Pinnacle]"}) == "Pinnacle"


def test_lean_spends_nothing_on_a_league_no_money_is_bet_on(world, monkeypatch):
    """Until config.leagues.ACTIVE_LEAGUES drops the Premier League the match
    clock still sees its kickoffs. On lean none of them may cost a credit: its
    closing captures would run on the critical tier, below the floor a Serie A
    commit has to leave."""
    import scripts.betting.betting_unified as betting_unified

    _activate("serie_a", "premier_league")
    monkeypatch.setattr(betting_unified, "_league_betting_enabled", lambda league: league == "serie_a")
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    events = {
        SERIE_A_KEY: [_event("sa0", SERIE_A_KEY, kickoff + timedelta(hours=3), "Inter", "Udinese")],
        EPL_KEY: [_event("epl0", EPL_KEY, kickoff, "Arsenal", "Chelsea")],
    }
    world.api.events = events
    world.write_fixtures(events)
    epl = [{"match": "Arsenal vs Chelsea", "league": "premier_league", "kickoff_utc": kickoff}]
    assert "premier_league" in {k.get("league") for k in sched.get_kickoff_times()}  # the clock does see it

    world.clock.now = kickoff - timedelta(hours=1)  # 08:00 in New York: the morning run's per-league step
    assert settings.daily_run_slot(world.clock.now.astimezone(NY).hour) == "morning"
    assert of.fetch_and_save_odds(league="premier_league") == {}
    world.clock.now = kickoff - timedelta(minutes=38)  # the T-30 its kickoff fires prices Serie A: no slot there
    assert of.fetch_commit_odds() == ({}, None)
    world.clock.now = kickoff - timedelta(minutes=8)
    assert sched._dispatch_odds_stage(STAGES["odds_T5m"], epl) is True
    assert of.capture_slot("premier_league", within_minutes=30, purpose="closing", critical=True)[1]
    assert world.closes == [], "a capture that was never asked for is not a close"
    assert world.api.paid() == []
    # the one thing asked about the Premier League is the match clock's free kickoff listing
    assert {(c["kind"], c["cost"]) for c in world.api.calls if c["sport"] == EPL_KEY} == {("events_list", 0)}

    # the gate is the betting engine's own: a league whose betting is switched on is bought
    monkeypatch.setattr(betting_unified, "_league_betting_enabled", lambda league: True)
    assert sched._dispatch_odds_stage(STAGES["odds_T5m"], epl) is True
    assert {c["sport"] for c in world.api.paid()} == {EPL_KEY} and world.closes == [True]


def test_the_month_a_plan_changes_reads_the_apis_own_count(world):
    """In the month a plan is switched the tracker's own sum still holds the old
    plan's spend. The API's x-requests-used does not, and the scheduler's free
    listing brings it in on its first tick."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = datetime(2027, 1, 8, 8, 0, tzinfo=NY).astimezone(UTC)  # Friday morning, 25h out
    usage = of._load_usage()
    usage["monthly_calls"] = {"2027-01": 3000}  # what the paid plan had spent before the switch
    of._save_usage(usage)
    assert of.get_usage_summary()["monthly_used"] == 3000
    assert of.check_budget_pacing(of.PRIORITY_DASHBOARD)[0] is False

    of.list_upcoming_events("serie_a")
    summary = of.get_usage_summary()
    assert (summary["monthly_used"], summary["api_remaining"]) == (0, FREE_PLAN)
    assert "Inter vs Udinese" in of.fetch_and_save_odds(use_cache=True)
    assert of.get_usage_summary()["monthly_used"] == 2

    # and a figure the API reported last month says nothing about this one
    world.clock.now = datetime(2027, 2, 1, 12, 0, tzinfo=UTC)
    assert of.get_usage_summary()["monthly_used"] == 0


def test_a_fetch_without_spreads_empties_the_spreads_file_only_on_lean(world, monkeypatch):
    """Lean never asks for spreads, so the last full fetch's lines must not
    stand under the matches just saved. On full a fetch without spreads is a
    spreads request that FAILED, and the last good file stays."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(minutes=38)
    odds, _problem = of.fetch_commit_odds()
    spreads = world.data / "upcoming" / "odds_spreads.json"
    last_good = {"Inter vs Udinese": {"home_team": "Inter", "away_team": "Udinese", "spreads": [{"line": -0.5}]}}

    spreads.write_text(json.dumps(last_good))
    of.save_odds(odds)
    assert json.loads(spreads.read_text()) == {}

    spreads.write_text(json.dumps(last_good))
    monkeypatch.setattr(of, "ODDS_PROFILE", "full")
    of.save_odds(odds)
    assert json.loads(spreads.read_text()) == last_good


def test_the_morning_call_is_one_bulk_request_a_day_and_only_near_a_kickoff(world):
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)  # Saturday 15:00 CET
    _one_slot(world, kickoff)

    def morning(day: int, hour: int = 8) -> datetime:
        return datetime(2027, 1, day, hour, 0, tzinfo=NY).astimezone(UTC)

    world.clock.now = morning(7)  # Thursday: 49h out
    assert of.fetch_and_save_odds(use_cache=True) == {} and world.api.calls == []

    world.clock.now = morning(8)  # Friday: 25h out
    odds = of.fetch_and_save_odds(use_cache=True)
    assert "Inter vs Udinese" in odds
    assert [(c["kind"], c["markets"], c["cost"]) for c in world.api.calls] == [("bulk", "h2h,totals", 2)]

    # launchd fires the morning and the evening job together on wake: one call, not two
    assert "Inter vs Udinese" in of.fetch_and_save_odds(use_cache=False)
    world.clock.now = morning(8, hour=20)
    assert "Inter vs Udinese" in of.fetch_and_save_odds(use_cache=True)
    assert len(world.api.calls) == 1

    world.clock.now = morning(9)  # Saturday: a new local day buys again
    of.fetch_and_save_odds(use_cache=True)
    assert len(world.api.calls) == 2 and world.api.used == 4


def test_the_evening_run_never_buys_even_when_it_is_first_inside_the_lookahead(world):
    """A round opening at 12:30 CET enters the 36h lookahead between the two
    runs. The evening run must still make no request: the next morning's does."""
    kickoff = datetime(2027, 1, 9, 11, 30, tzinfo=UTC)  # Saturday 12:30 CET
    _one_slot(world, kickoff)
    world.clock.now = datetime(2027, 1, 7, 8, 0, tzinfo=NY).astimezone(UTC)  # Thursday morning: 46.5h
    of.fetch_and_save_odds(use_cache=True)
    world.clock.now = datetime(2027, 1, 7, 20, 0, tzinfo=NY).astimezone(UTC)  # Thursday evening: 34.5h
    assert kickoff - world.clock.now < timedelta(hours=settings.LEAN_DASHBOARD_LOOKAHEAD_HOURS)
    of.fetch_and_save_odds(use_cache=True)
    assert world.api.calls == []
    world.clock.now = datetime(2027, 1, 8, 8, 0, tzinfo=NY).astimezone(UTC)  # Friday morning
    of.fetch_and_save_odds(use_cache=True)
    assert [c["kind"] for c in world.api.calls] == ["bulk"]


def test_a_failed_morning_call_releases_the_day(world):
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = datetime(2027, 1, 9, 6, 0, tzinfo=NY).astimezone(UTC)
    events, world.api.events = world.api.events, {}  # the API lists nothing: the call lands empty
    assert of.fetch_and_save_odds(use_cache=True) == {}
    world.api.events = events
    world.clock.now += timedelta(hours=1)
    assert "Inter vs Udinese" in of.fetch_and_save_odds(use_cache=True)


def test_every_disabled_job_exits_without_a_request(world, monkeypatch, caplog):
    """Zero credits AND zero requests — the free listings included."""
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(hours=3)

    jobs = {
        "T-72h / T-24h / T-6h / T-3h snapshot": lambda: of.fetch_tagged_snapshot(
            league="serie_a", include_extra_markets=True, tag="odds_T3h"
        ),
        "odds snapshot": of.fetch_snapshot,
        "extras sweep": lambda: of.fetch_extra_markets_per_event(use_cache=False),
        "scorer props": of.fetch_anytime_scorer_odds,
        "hourly line movement": sched.run_line_movement,
    }
    for name, job in jobs.items():
        caplog.clear()
        with caplog.at_level("INFO"):
            result = job()
        assert world.api.calls == [], f"{name} made a request on lean: {world.api.calls}"
        assert result in ({}, True, None), f"{name} returned {result!r}"
        said = [r for r in caplog.records if "lean Odds API profile" in r.getMessage()]
        assert len(said) == 1, f"{name}: expected one INFO line saying why, got {len(said)}"
        assert said[0].levelno == logging.INFO  # levelname is recoloured by the pipeline's console handler

    # the stages themselves never reach a dispatcher
    assert not [s for s in sched.active_match_clock_stages() if s["name"] in SPENDING_OFF_ON_LEAN]


def test_a_clv_snapshot_on_lean_reads_the_closing_capture_from_disk(world, monkeypatch):
    import scripts.betting.bet_journal as bet_journal
    import scripts.betting.clv_capture as clv_capture

    monkeypatch.setattr(bet_journal, "get_pending_bets", lambda *a, **k: [{"id": "x", "match": "Inter vs Udinese"}])
    monkeypatch.setattr(bet_journal, "update_clv", lambda *a, **k: pytest.fail("no price, nothing to write"))
    monkeypatch.setattr(of, "fetch_snapshot", lambda *a, **k: pytest.fail("a CLV snapshot bought odds on lean"))
    read_from_disk = []
    monkeypatch.setattr(clv_capture, "_load_cached_odds", lambda: read_from_disk.append(1) or {})
    result = world.real_capture_clv(from_cache=False)  # the function itself: the world stubs the module's name
    assert read_from_disk == [1] and result["captured"] == 0


def test_line_movement_ignores_a_kickoff_of_a_league_it_was_not_asked_about(world, monkeypatch):
    """The relabel bug: an EPL kickoff inside 72h was rewritten to "serie_a"
    and bought a Serie A snapshot every hour."""
    monkeypatch.setattr(of, "ODDS_PROFILE", "full")
    now = world.clock.now
    asked = []
    monkeypatch.setattr(of, "fetch_tagged_snapshot", lambda **kw: asked.append(kw["league"]) or {})

    def kickoffs(*rows):
        monkeypatch.setattr(
            sched,
            "get_kickoff_times",
            lambda: [{"match": m, "kickoff_utc": now + timedelta(hours=5), **r} for m, r in rows],
        )

    kickoffs(("Arsenal vs Chelsea", {"league": "premier_league"}))
    assert sched.run_line_movement(leagues=["serie_a"]) is True
    assert asked == [], "a Premier League kickoff was billed as Serie A"

    kickoffs(("Arsenal vs Chelsea", {"league": "premier_league"}), ("Inter vs Udinese", {"league": "serie_a"}))
    sched.run_line_movement(leagues=["serie_a"])
    assert asked == ["serie_a"]

    asked.clear()
    kickoffs(("Inter vs Udinese", {}))  # a manual_matches row carries no league: Serie A by construction
    sched.run_line_movement(leagues=["serie_a"])
    assert asked == ["serie_a"]


def test_the_match_clock_never_sees_a_league_that_is_not_active(world):
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)  # the fixture files hold an EPL match at the same hour
    world.clock.now = kickoff - timedelta(hours=5)
    world.api.context = "tick"
    found = sched.get_kickoff_times()
    assert {k["match"] for k in found} == {"Inter vs Udinese", "Roma vs Atalanta", "Milan vs Como"}
    assert {k.get("league") for k in found} == {"serie_a"}
    assert {c["sport"] for c in world.api.calls} == {SERIE_A_KEY}  # the free listing, Serie A only
    # and the fetchers refuse a league that is not active, whoever asks
    world.api.calls.clear()
    assert of.fetch_market_odds("h2h", use_cache=False, league="premier_league") == []
    assert of.fetch_tagged_snapshot(league="premier_league", critical=True, tag="odds_T5m") == {}
    assert of.fetch_and_save_odds(league="premier_league") == {}
    assert of.capture_slot("premier_league", within_minutes=30, purpose="closing")[1]
    assert world.api.calls == []


def test_a_quiet_midweek_is_not_a_stale_odds_alarm_on_lean(world, monkeypatch):
    """Lean buys odds only near a kickoff, so "odds fetched at least once a
    day" would warn every Monday to Thursday and train the reader to ignore
    the health channel. A fetch is owed from the first morning run that had
    the next kickoff inside the lookahead — and unknown fails closed."""
    import scripts.pipeline.monitor as monitor

    monkeypatch.setattr(monitor, "DATA_DIR", world.data)
    monkeypatch.setattr(monitor, "datetime", world.datetime)
    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)  # Saturday 15:00 CET = 09:00 on the Mac
    _one_slot(world, kickoff)
    world.data.mkdir(parents=True, exist_ok=True)
    last_fetch = datetime(2027, 1, 3, 19, 40, tzinfo=UTC)  # the close of last Sunday's late match
    (world.data / "pipeline_state.json").write_text(json.dumps({"last_odds_fetch": last_fetch.isoformat()}))

    def status_at(day: int, hour: int) -> dict:
        world.clock.now = datetime(2027, 1, day, hour, 0, tzinfo=NY).astimezone(UTC)
        return monitor.check_odds_fetch_staleness()

    quiet = status_at(6, 12)  # Wednesday noon: 3 days without a fetch, by design
    assert quiet["status"] == "OK" and "no fetch is owed" in quiet["detail"] and quiet["age_hours"] > 60
    assert status_at(7, 20)["status"] == "OK"  # Thursday evening: inside 36h now, but no morning run has seen it
    owed = status_at(8, 12)  # Friday noon: the morning run should have bought the call
    assert owed["status"] == "WARNING" and "threshold" in owed["detail"]

    # the same silence on the full profile is the alarm it always was
    monkeypatch.setattr(of, "ODDS_PROFILE", "full")
    assert status_at(6, 12)["status"] == "WARNING"
    # and on lean with a calendar that cannot name the next kickoff: unknown is not "fine"
    monkeypatch.setattr(of, "ODDS_PROFILE", "lean")
    world.write_fixtures({})
    assert status_at(6, 12)["status"] == "WARNING"


def test_a_gated_leagues_kickoff_owes_no_fetch_on_lean(world, monkeypatch):
    """An active league whose betting is gated has kickoffs, and lean buys
    nothing for it: its midweek round must not re-arm the stale-odds alarm."""
    import scripts.betting.betting_unified as betting_unified
    import scripts.pipeline.monitor as monitor

    monkeypatch.setattr(monitor, "DATA_DIR", world.data)
    monkeypatch.setattr(monitor, "datetime", world.datetime)
    _activate("serie_a", "premier_league")
    monkeypatch.setattr(betting_unified, "_league_betting_enabled", lambda league: league == "serie_a")
    events = {
        SERIE_A_KEY: [_event("sa0", SERIE_A_KEY, datetime(2027, 1, 9, 14, 0, tzinfo=UTC), "Inter", "Udinese")],
        EPL_KEY: [_event("epl0", EPL_KEY, datetime(2027, 1, 6, 20, 0, tzinfo=UTC), "Arsenal", "Chelsea")],
    }
    world.api.events = events
    world.write_fixtures(events)
    world.data.mkdir(parents=True, exist_ok=True)
    last_fetch = datetime(2027, 1, 3, 19, 40, tzinfo=UTC)
    (world.data / "pipeline_state.json").write_text(json.dumps({"last_odds_fetch": last_fetch.isoformat()}))

    world.clock.now = datetime(2027, 1, 6, 12, 0, tzinfo=NY).astimezone(UTC)  # Wednesday noon, Arsenal play tonight
    quiet = monitor.check_odds_fetch_staleness()
    assert quiet["status"] == "OK" and "no fetch is owed" in quiet["detail"]
    # the engine switches the league on: its kickoff is now a fetch lean owes
    monkeypatch.setattr(betting_unified, "_league_betting_enabled", lambda league: True)
    assert monitor.check_odds_fetch_staleness()["status"] == "WARNING"



def test_without_a_key_the_free_file_is_held_to_its_own_cadence(world, monkeypatch):
    """No key: the prices are football-data.co.uk's and `last_odds_fetch` is
    when the SITE sampled them. "Once a day" warned from Saturday to Monday
    about a file refreshed on Tuesdays and Fridays, and nothing could clear it."""
    import scripts.pipeline.monitor as monitor
    from scripts.data.fd_fixture_odds import SOURCE

    monkeypatch.setattr(monitor, "DATA_DIR", world.data)
    monkeypatch.setattr(monitor, "datetime", world.datetime)
    world.data.mkdir(parents=True, exist_ok=True)
    sampled = datetime(2027, 1, 8, 14, 39, tzinfo=UTC)          # Friday afternoon
    state = world.data / "pipeline_state.json"
    state.write_text(json.dumps({"last_odds_fetch": sampled.isoformat(), "last_odds_source": SOURCE}))

    key = {"value": ""}
    monkeypatch.setattr(monitor, "_load_env_key", lambda name: key["value"] if name == "ODDS_API_KEY" else "")

    def status_at(day: int, hour: int) -> dict:
        world.clock.now = datetime(2027, 1, day, hour, 0, tzinfo=UTC)
        return monitor.check_odds_fetch_staleness()

    sunday = status_at(10, 18)                                    # 51h old: between two refreshes
    assert sunday["status"] == "OK" and "paper only" in sunday["detail"] and sunday["age_hours"] > 48
    assert status_at(12, 20)["status"] == "OK"                    # Tuesday evening, the new file is due
    late = status_at(13, 12)                                      # Wednesday: the Tuesday file never came
    assert late["status"] == "WARNING" and str(monitor.FREE_FILE_MAX_AGE_HOURS) in late["detail"]

    # a key that is set and a slate still priced from the free file = the API is failing
    key["value"] = "k" * 32
    assert status_at(10, 18)["status"] == "WARNING"
    # and prices bought from the API are held to the daily rule whatever the key says now
    key["value"] = ""
    state.write_text(json.dumps({"last_odds_fetch": sampled.isoformat(), "last_odds_source": of.ODDS_API_SOURCE}))
    monkeypatch.setattr(of, "ODDS_PROFILE", "full")
    assert status_at(10, 18)["status"] == "WARNING"


def test_no_key_is_a_warning_that_states_its_consequence_and_a_refused_key_is_critical(monkeypatch):
    import urllib.error
    import urllib.request

    import scripts.pipeline.monitor as monitor

    monkeypatch.setattr(monitor, "_load_env_key", lambda name: "")
    no_key = monitor.check_odds_api_key()
    assert no_key["status"] == "WARNING" and no_key["keyless"] is True
    assert "PAPER" in no_key["detail"] and "no market can earn real stakes" in no_key["detail"]

    def refused(req, timeout=10):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)   # type: ignore[arg-type]

    monkeypatch.setattr(monitor, "_load_env_key", lambda name: "k" * 32)
    monkeypatch.setattr(urllib.request, "urlopen", refused)
    assert monitor.check_odds_api_key() == {"status": "CRITICAL", "detail": "Odds API key INVALID (401)"}


def test_the_live_monitor_follows_the_active_leagues_only():
    import scripts.data.live_monitor as live_monitor

    assert live_monitor.sport_keys_for(["serie_a"]) == {"serie_a": SERIE_A_KEY}
    assert live_monitor.sport_keys_for(["serie_a", "premier_league"]) == {
        "serie_a": SERIE_A_KEY,
        "premier_league": EPL_KEY,
    }
    assert live_monitor.SPORT_KEYS_BY_LEAGUE == live_monitor.sport_keys_for(leagues_cfg.ACTIVE_LEAGUES)
    source = Path(live_monitor.__file__).read_text()
    assert "soccer_epl" not in source, "the live monitor names a league of its own again"
    assert live_monitor.LIVE_SCORES_COST == 2 and live_monitor.LIVE_ODDS_COST == 3


def test_a_lean_live_poll_reads_espn_and_buys_nothing(monkeypatch):
    """No key, no /scores, no in-play odds: the board comes from ESPN, the
    in-play paper engine is not run on a match without prices, and the reason
    is on the matchday, on the live entry and in the poll summary."""
    import scripts.betting.inplay as inplay
    import scripts.data.live_espn as live_espn
    import scripts.data.live_monitor as live_monitor
    import scripts.data.live_reconciliation as reconciliation
    import scripts.pipeline.notify as notify

    board = json.loads((ROOT / "tests" / "fixtures" / "espn" / "scoreboard_ita1_2026-09-05.json").read_text())
    matchday = {"date": "2026-09-05", "polls": 0, "api_calls": 0, "matches": {}, "bet_tracking": []}
    saved: list[dict] = []

    def never(*args, **kwargs):
        raise AssertionError("the lean live poll called the Odds API or priced an in-play match")

    monkeypatch.setattr(of, "ODDS_PROFILE", "lean")
    monkeypatch.setattr(live_monitor, "SPORT_KEYS_BY_LEAGUE", live_monitor.sport_keys_for(["serie_a"]))
    monkeypatch.setattr(live_monitor, "get_odds_api_key", lambda: None)  # the free plan may have no key at all
    monkeypatch.setattr(live_monitor, "fetch_live_scores_all_leagues", never)
    monkeypatch.setattr(live_monitor, "fetch_live_odds_all_leagues", never)
    monkeypatch.setattr(inplay, "on_snapshot", never)
    monkeypatch.setattr(inplay, "settle_for_matchday", lambda matchday: None)
    monkeypatch.setattr(live_espn, "_scoreboard", lambda slug, date=None: board if slug == "ita.1" else None)
    monkeypatch.setattr(live_monitor, "load_matchday", lambda *a, **k: matchday)
    monkeypatch.setattr(live_monitor, "save_matchday", saved.append)
    monkeypatch.setattr(live_monitor, "_fetch_footballdata_scores", lambda *a, **k: {})
    monkeypatch.setattr(live_monitor, "_load_pre_match_odds", lambda: {})
    monkeypatch.setattr(live_monitor, "_load_active_bets", lambda: [])
    monkeypatch.setattr(live_monitor, "_get_bet_context", lambda *a, **k: {"has_bets": False, "bets": []})
    monkeypatch.setattr(live_monitor, "_goal_ping_mode", lambda: "bets")
    monkeypatch.setattr(live_espn, "fetch_live_data_for_matches", lambda keys: {})
    monkeypatch.setattr(reconciliation, "reconcile_all_matches", lambda matchday: 0)
    monkeypatch.setattr(notify, "notify_full_time", lambda **kw: {})

    summary = live_monitor.poll_once()

    assert summary["live"] == 1 and summary["completed"] == 2 and summary["has_live_matches"] is True
    assert summary["live_prices"] is False and summary["live_prices_note"] == live_monitor.LEAN_LIVE_NOTE
    assert saved and saved[-1] is matchday
    assert matchday["api_calls"] == 0 and matchday["live_prices_note"] == live_monitor.LEAN_LIVE_NOTE
    live = matchday["matches"]["Roma vs Atalanta"]  # ESPN's "AS Roma", under the name the journal uses
    snapshot = live["snapshots"][-1]
    assert live["status"] == "first_half" and live["league"] == "serie_a"
    assert (snapshot["score"], snapshot["min"], snapshot["score_source"]) == ([0, 0], 42, "espn")
    assert snapshot["avg_odds"] == {} and live["inplay_note"] == live_monitor.LEAN_LIVE_NOTE
    done = matchday["matches"]["Inter vs Napoli"]  # ESPN's "Internazionale"
    assert done["status"] == "completed" and done["snapshots"][-1]["score"] == [3, 2]
    assert "inplay_note" not in done


def test_the_web_shows_used_of_the_configured_plan_and_refuses_what_lean_cannot_pay(world, monkeypatch):
    import web.app as appmod

    world.seed_usage(430, world.clock.now, 70)
    client = appmod.app.test_client()

    credits = client.get("/api/credits").get_json()
    assert (credits["monthly"], credits["monthly_limit"], credits["api_remaining"]) == (70, FREE_PLAN, 430)
    assert (credits["profile"], credits["status"]) == ("lean", "ok")
    assert (credits["soft_stop"], credits["hard_stop"]) == (of.SOFT_STOP_REMAINING, of.HARD_STOP_REMAINING)
    assert credits["action_costs"] == of.action_cost_estimates()

    assert client.get("/api/quota").status_code == 404  # /api/credits is the one reader of the plan
    world.seed_usage(of.SOFT_STOP_REMAINING - 1, world.clock.now, 441)
    assert client.get("/api/credits").get_json()["status"] == "soft_stop"
    world.seed_usage(of.HARD_STOP_REMAINING - 1, world.clock.now, 489)
    assert client.get("/api/credits").get_json()["status"] == "hard_stop"

    # the same routes on a paid plan: nothing in the page or the app is a plan of its own
    _use_plan(monkeypatch, 100_000)
    world.seed_usage(98_000, world.clock.now, 2_000)
    paid = client.get("/api/credits").get_json()
    assert (paid["monthly_limit"], paid["profile"], paid["hard_stop"], paid["soft_stop"]) == (
        100_000,
        "full",
        500,
        2_000,
    )
    assert paid["action_costs"]["extra_markets"] == 60

    # on lean the per-event sweep is refused out loud, with no request
    _use_plan(monkeypatch, FREE_PLAN)
    kickoff = world.clock.now + timedelta(hours=5)
    _one_slot(world, kickoff)
    refused = client.post("/api/refresh/extra-markets").get_json()
    assert refused["ok"] is False and refused["refused"] == "lean_profile"
    assert "No request was made" in refused["message"] and str(FREE_PLAN) in refused["message"]
    assert world.api.calls == [] and appmod._extra_markets_running is False


def test_a_machine_with_no_key_has_no_credits_and_no_button_that_bills(world, monkeypatch):
    """/system said "500 · 0 of 500 used · lean plan" and "Full Pipeline: up
    to 2 credits" on a machine with no key: a plan's size is not a balance."""
    import web.app as appmod

    client = appmod.app.test_client()
    assert client.get("/api/credits").get_json()["key_set"] is True
    monkeypatch.setattr(of, "API_KEY", "")
    credits = client.get("/api/credits").get_json()
    assert credits["key_set"] is False
    assert set(credits["action_costs"].values()) == {0} and len(credits["action_costs"]) == 6
    system = (ROOT / "web" / "templates" / "system.html").read_text()
    assert "data.key_set === false" in system   # the credits card says "No key", not "0 of 500 used"


def test_the_pages_carry_no_plan_and_no_credit_cost_of_their_own():
    """Every credit figure on /system comes from the API payloads above: the
    page that said "of 100,000" was right for one plan."""
    system = (ROOT / "web" / "templates" / "system.html").read_text()
    for action in ("snapshot", "pipeline", "extra_markets", "live_poll", "settle", "smart_refresh"):
        assert f'data-cost="{action}"' in system, f"/system button {action} has no cost slot"
    assert set(of.action_cost_estimates()) == {
        "snapshot", "pipeline", "extra_markets", "live_poll", "settle", "smart_refresh"
    }  # fmt: skip
    assert not re.search(r"pipe-action__cost[^>]*>\s*~?\d", system), "a hand-typed credit cost is back on /system"
    assert "monthly_limit" in system and "data.refused" in system
    for page in sorted((ROOT / "web" / "templates").glob("*.html")):
        assert not re.search(r"of (?:100,000|500) credits", page.read_text()), f"{page.name} types a plan"


# ---------------------------------------------------------------------------
# The month
# ---------------------------------------------------------------------------

TEAMS = [
    "Inter", "Milan", "Juventus", "Roma", "Napoli", "Lazio", "Atalanta", "Fiorentina", "Torino", "Bologna",
    "Udinese", "Sassuolo", "Como", "Genoa", "Cagliari", "Lecce", "Verona", "Parma", "Pisa", "Cremonese",
]  # fmt: skip
# (days after the round's first day, kickoff in Rome, matches): ten matches a round
WEEKEND = ((0, "20:45", 1), (1, "15:00", 1), (1, "18:00", 1), (1, "20:45", 1),
           (2, "12:30", 1), (2, "15:00", 3), (2, "18:00", 1), (2, "20:45", 1))  # fmt: skip
MIDWEEK = ((0, "18:30", 2), (0, "20:45", 3), (1, "18:30", 2), (1, "20:45", 3))
# January 2027 opens on a Friday: five weekend rounds and a midweek one, the
# fullest month the calendar produces (settings.ROUNDS_PER_MONTH_MAX).
ROUNDS = (
    (date(2027, 1, 1), WEEKEND),
    (date(2027, 1, 8), WEEKEND),
    (date(2027, 1, 15), WEEKEND),
    (date(2027, 1, 19), MIDWEEK),
    (date(2027, 1, 22), WEEKEND),
    (date(2027, 1, 29), WEEKEND),
)
MONTH_START = datetime(2027, 1, 1, 0, 0, tzinfo=NY).astimezone(UTC)
MONTH_END = datetime(2027, 2, 1, 0, 0, tzinfo=NY).astimezone(UTC)
PAID_CONTEXTS = {"morning", "wake", "T-30", "closing", "pick-markets"}
OFF_CONTEXTS = {"evening", "line-movement", "sweeps", "T-30 re-fire"}


def _calendar(rounds=ROUNDS) -> tuple[dict[str, list[dict]], dict[datetime, list[dict]]]:
    """(events by sport key, Serie A kickoff slots). Team names are canonical
    and every pairing is unique across the month."""
    assert len(set(TEAMS)) == 20 and all(mt.normalize_team(t) == t for t in TEAMS)
    serie_a: list[dict] = []
    slots: dict[datetime, list[dict]] = {}
    for r, (first_day, shape) in enumerate(rounds):
        pairs = iter([(TEAMS[i], TEAMS[10 + (i + r) % 10]) for i in range(10)])
        for offset, hhmm, n in shape:
            kickoff = _rome(first_day + timedelta(days=offset), hhmm)
            for _ in range(n):
                home, away = next(pairs)
                event = _event(f"sa-r{r}-{home}", SERIE_A_KEY, kickoff, home, away, round=r)
                serie_a.append(event)
                slots.setdefault(kickoff, []).append(event)
        assert next(pairs, None) is None, "a round is ten matches"
    epl = [
        _event(f"epl-{i}", EPL_KEY, _rome(first_day + timedelta(days=1), "16:00"), "Arsenal", "Chelsea")
        for i, (first_day, _) in enumerate(rounds)
    ]
    return {SERIE_A_KEY: serie_a, EPL_KEY: epl}, slots


def _timeline(start: datetime, end: datetime, tick_minute: int, wake: datetime | None) -> list[tuple[datetime, str]]:
    """Every launchd firing between start and end, in order."""
    jobs: list[tuple[datetime, str]] = []
    at = start + timedelta(minutes=tick_minute)
    while at < end:
        jobs.append((at, "tick"))  # pre-kickoff monitor, StartInterval 900
        at += timedelta(minutes=settings.MATCH_CLOCK_TICK_MINUTES)
    at = start + timedelta(minutes=3)
    while at < end:
        jobs.append((at, "line-movement"))  # hourly
        at += timedelta(hours=1)
    day = start.astimezone(NY).date()
    while datetime(day.year, day.month, day.day, tzinfo=NY).astimezone(UTC) < end:
        for hour, job in ((settings.DAILY_RUN_HOURS["morning"], "morning"),
                          (settings.DAILY_RUN_HOURS["evening"], "evening")):  # fmt: skip
            when = datetime(day.year, day.month, day.day, hour, 0, tzinfo=NY).astimezone(UTC)
            if start <= when < end:
                jobs.append((when, job))
        day += timedelta(days=1)
    if wake is not None:
        jobs.append((wake, "wake"))
    return sorted(jobs, key=lambda job: job[0])


def _run_calendar(world, start: datetime, end: datetime, *, tick_minute: int = 7, wake: datetime | None = None) -> dict:
    """Drive the real scheduling / stage / gating code through the timeline.

    A monitor tick is run_pre_kickoff_monitor's own sequence: kickoff discovery,
    the horizon, the stages due, the spending dispatcher, then the T-30 run —
    whose price step is odds_fetcher.fetch_commit_odds (the T-30 itself is a
    child process). Every job that is off on lean is still invoked on its own
    schedule, so a request from any of them shows up under its name.
    """
    api = world.api
    processed: dict = {}
    state: dict = {"processed": processed}
    log: dict = {"commits": [], "closings": [], "fired": set(), "refire_at": None}

    def daily_pipeline(context: str) -> None:
        api.context = context
        of.fetch_and_save_odds(use_cache=True)
        api.context = "sweeps"
        of.fetch_extra_markets_per_event(use_cache=True)
        of.fetch_anytime_scorer_odds()
        of.fetch_snapshot()

    for when, job in _timeline(start, end, tick_minute, wake):
        world.clock.now = when
        if job in ("morning", "evening"):
            daily_pipeline(job)
        elif job == "wake":  # both RunAtLoad jobs fire in the same second
            daily_pipeline("wake")
            daily_pipeline("wake")
        elif job == "line-movement":
            api.context = job
            assert sched.run_line_movement() is True
        else:
            api.context = "tick"
            kickoffs = sched.get_kickoff_times()
            horizon = sched._horizon_matches(kickoffs, when)
            actions, processed = sched._stages_due(horizon, processed, when, sched._to_italy_date(when))
            log["fired"] |= {name for name, matches in actions.items() if matches}
            api.context = "closing"
            sched._dispatch_spending_stages(actions, processed, state)
            if actions["odds_T5m"]:
                log["closings"].append({"at": when, "matches": sorted(m["match"] for m in actions["odds_T5m"])})
            if actions["prediction_update"]:
                api.context = "T-30"
                odds, problem = of.fetch_commit_odds()
                api.context = "pick-markets"
                of.fetch_pick_markets(hours_ahead=6.5)
                matches = sorted(m["match"] for m in actions["prediction_update"])
                lines = world.extra_lines()
                log["commits"].append(
                    {
                        "at": when,
                        "matches": matches,
                        "problem": problem,
                        "priced": sorted(m for m in matches if m in odds),
                        "over_1_5": sorted(
                            m for m in matches if "1.5" in (lines.get(m, {}).get("alternate_totals") or {})
                        ),
                    }
                )
                log["refire_at"] = when + timedelta(minutes=settings.MATCH_CLOCK_TICK_MINUTES)
            elif log["refire_at"] == when:
                api.context = "T-30 re-fire"  # a team sheet that lands late re-runs the T-30
                of.fetch_commit_odds()
    return log


def _slot_calls(api: FakeOddsApi, context: str, kickoff: datetime, earliest: int, latest: int) -> list[dict]:
    """Requests made for one slot by one stage: inside its window before kickoff."""
    return [
        c
        for c in api.during(context)
        if kickoff - timedelta(minutes=earliest) <= c["at"] <= kickoff - timedelta(minutes=latest)
    ]


def _budget_table(api: FakeOddsApi, slots: dict[datetime, list[dict]]) -> str:
    rounds = sorted({e["round"] for events in slots.values() for e in events})
    kickoffs = sorted(slots)
    rows = []
    for r in rounds:
        mine = [k for k in kickoffs if slots[k][0]["round"] == r]
        cost: Counter[str] = Counter()
        for call in api.paid():
            if call["context"] in ("T-30", "closing"):
                owner = next(k for k in kickoffs if k >= call["at"])
            else:  # a dashboard call belongs to the round whose kickoff it was bought for
                owner = next((k for k in kickoffs if k > call["at"]), kickoffs[-1])
            if owner in mine:
                cost["dashboard" if call["context"] in ("morning", "wake") else call["context"]] += call["cost"]
        rows.append(
            f"  round {r + 1}  {mine[0].astimezone(ROME):%a %d %b}  {len(mine)} slots  "
            f"dashboard {cost['dashboard']:>2}  T-30 {cost['T-30']:>2}  closing {cost['closing']:>2}  "
            f"total {sum(cost.values()):>3}"
        )
    by_stage: Counter[str] = Counter()
    for call in api.paid():
        by_stage["dashboard" if call["context"] in ("morning", "wake") else call["context"]] += call["cost"]
    rows.append(
        f"  month    dashboard {by_stage['dashboard']}  T-30 {by_stage['T-30']}  closing {by_stage['closing']}  "
        f"total {api.used} of {api.allowance} ({api.used / api.allowance:.0%})"
    )
    return "\n".join(rows)


@pytest.mark.parametrize("tick_minute", [7, 0])
def test_a_month_on_the_free_plan_fits_in_the_allowance(world, tick_minute):
    """The acceptance test. 60 matches in 44 kickoff slots, six rounds."""
    events, slots = _calendar()
    world.api.events = events
    world.write_fixtures(events)
    wake = datetime(2027, 1, 9, 0, 24, tzinfo=NY).astimezone(UTC)  # a Saturday, 24 minutes past midnight

    log = _run_calendar(world, MONTH_START, MONTH_END, tick_minute=tick_minute, wake=wake)
    api = world.api
    print(f"\nlean budget, tick at :{tick_minute:02d} past the quarter\n{_budget_table(api, slots)}")

    # 1. The month fits, with room.
    assert api.used <= 0.8 * FREE_PLAN, f"{api.used} credits is over 80% of the {FREE_PLAN}-credit plan"
    assert api.rejected == 0

    # 2. Only the three lean purposes spent, only on the two request shapes, one region, Serie A.
    assert {c["context"] for c in api.paid()} <= PAID_CONTEXTS
    picks_csv = ",".join(of.LEAN_PICK_MARKETS)
    assert {(c["kind"], c["markets"]) for c in api.paid()} == {
        ("bulk", "h2h,totals"), ("event", "alternate_totals"), ("event", picks_csv)}
    assert {c["regions"] for c in api.paid()} == {"eu"}
    assert {c["sport"] for c in api.calls} == {SERIE_A_KEY}, "a request was made for a league that is not active"
    assert not [c for c in api.calls if c["kind"] == "scores"], "results cost credits again"

    # 3. No disabled stage made a request of any kind, and none of them ever fired.
    for context in OFF_CONTEXTS:
        assert api.during(context) == [], f"{context} made a request on lean: {api.during(context)[:3]}"
    assert log["fired"] == set(LEAN_STAGES)
    assert {(c["kind"], c["cost"]) for c in api.during("tick")} == {("events_list", 0)}  # free kickoff discovery

    # 4. Every kickoff slot got its T-30 capture and its closing capture, in full, exactly once.
    assert len(slots) == 44 and sum(len(e) for e in slots.values()) == 60
    for kickoff, slot in slots.items():
        ids = sorted(e["id"] for e in slot)
        label = f"{kickoff.astimezone(ROME):%a %d %b %H:%M}"
        for context, earliest, latest in (
            ("T-30", STAGES["prediction_update"]["window"][1], STAGES["prediction_update"]["window"][0]),
            ("closing", STAGES["odds_T5m"]["window"][1], STAGES["odds_T5m"]["window"][0]),
        ):
            calls = _slot_calls(api, context, kickoff, earliest, latest)
            assert [(c["kind"], c["cost"]) for c in calls if c["kind"] == "bulk"] == [("bulk", 2)], f"{label} {context}"
            assert sorted(c["event"] for c in calls if c["kind"] == "event") == ids, f"{label} {context}"
            assert sum(c["cost"] for c in calls) == settings.lean_capture_cost(len(slot))
    money_path = sum(settings.lean_capture_cost(len(slot)) for slot in slots.values())
    assert sum(c["cost"] for c in api.paid("T-30")) == sum(c["cost"] for c in api.paid("closing")) == money_path

    # 4b. Pick markets: bought only for a slot inside its T-30 commit window, once per event, and
    #     only out of what the month's money path does not need (the money path above is whole).
    picks = api.paid("pick-markets")
    assert picks, "the free plan bought no pick market in a whole month"
    assert len({c["event"] for c in picks}) == len(picks), "an event's pick markets were bought twice"
    for call in picks:
        kickoff = next(k for k in slots if call["event"] in {e["id"] for e in slots[k]})
        assert timedelta(0) < kickoff - call["at"] <= timedelta(minutes=settings.LEAN_COMMIT_SLOT_MINUTES)
        assert call["cost"] == len(of.LEAN_PICK_MARKETS)

    # 5. Every commit had fresh prices for its slot, the O/U 1.5 line included.
    assert len(log["commits"]) == len(slots) == len(log["closings"])
    for commit in log["commits"]:
        assert commit["problem"] is None
        assert commit["priced"] == commit["matches"] == commit["over_1_5"], commit
    assert world.closes == [True] * len(slots)  # each close was read into the journal

    # 6. The dashboard call: one a local day at most, from a morning run, with a kickoff inside the lookahead.
    dashboard = api.during("morning") + api.during("wake")
    assert dashboard and all((c["kind"], c["markets"], c["cost"]) == ("bulk", "h2h,totals", 2) for c in dashboard)
    days = [c["at"].astimezone(NY).date() for c in dashboard]
    assert len(days) == len(set(days))
    kickoffs = sorted(slots)
    for call in dashboard:
        assert settings.daily_run_slot(call["at"].astimezone(NY).hour) == "morning"
        ahead = next(k for k in kickoffs if k > call["at"]) - call["at"]
        assert ahead <= timedelta(hours=settings.LEAN_DASHBOARD_LOOKAHEAD_HOURS)
    assert len(api.during("wake")) == 1, "the wake storm bought the day's call twice (or not at all)"
    assert wake.astimezone(NY).date() not in [c["at"].astimezone(NY).date() for c in api.during("morning")]

    # 7. The books agree: what we tracked is what the API billed.
    usage = of.get_usage_summary()
    assert usage["monthly_used"] == api.used and usage["api_remaining"] == api.remaining
    assert usage["undercount_events"] == 0 and usage["status"] == "ok"
    assert all(h["credits_used"] == h["estimated"] for h in of._load_usage()["history"])


def test_a_nearly_empty_allowance_starves_the_closing_capture_last(world):
    """45 credits left for a whole round. The dashboard call stops first, then
    the T-30 commits, and every slot is still closed."""
    events, slots = _calendar(rounds=(ROUNDS[1],))
    world.api.events = events
    world.write_fixtures(events)
    start = datetime(2027, 1, 7, 0, 0, tzinfo=NY).astimezone(UTC)  # Thursday
    left = 45
    world.api.used = FREE_PLAN - left
    world.seed_usage(left, start - timedelta(hours=2), FREE_PLAN - left)
    assert of.HARD_STOP_REMAINING < left < of.SOFT_STOP_REMAINING

    log = _run_calendar(world, start, start + timedelta(days=4))
    api = world.api

    assert api.rejected == 0 and api.remaining >= 0, "the client asked for credits the allowance did not have"
    assert api.paid("morning") == [], "a dashboard call was bought below the soft stop"
    for context in OFF_CONTEXTS:
        assert api.during(context) == []

    # every slot was closed in full
    assert len(log["closings"]) == len(slots) == 8
    for kickoff, slot in slots.items():
        calls = _slot_calls(api, "closing", kickoff, 15, 0)
        assert sorted(c["event"] for c in calls if c["kind"] == "event") == sorted(e["id"] for e in slot)

    served = [c for c in log["commits"] if c["problem"] is None]
    refused = [c for c in log["commits"] if c["problem"]]
    assert served and refused, "the allowance was meant to run out partway through the round"
    assert all("HARD STOP" in c["problem"] for c in refused)
    # commits stop for good once one is refused: the tiers are ordered, they do not flicker
    assert max(c["at"] for c in served) < min(c["at"] for c in refused)
    # a commit never took the close of its own slot: every paid T-30 request left the hard stop standing
    assert all(c["remaining"] >= of.HARD_STOP_REMAINING for c in api.paid("T-30"))
    # and the closing captures kept running after the commits had stopped
    after = [c for c in api.paid("closing") if c["at"] > min(c["at"] for c in refused)]
    assert len({c["at"] for c in after}) == len(refused)
    assert api.paid()[-1]["context"] == "closing"
    # they spent credits no commit was allowed to touch
    assert min(c["remaining"] for c in api.paid("closing")) < of.HARD_STOP_REMAINING
    # a refused commit is refused WHOLE: no bulk call paid for a slot whose lines could not follow
    assert all(_slot_calls(api, "T-30", kickoff, 45, 10) == [] for kickoff in slots if kickoff > refused[0]["at"])


def test_a_job_with_no_key_logs_no_warning_of_its_own(monkeypatch, caplog):
    """The monitor carries the one standing WARNING about a missing key. Every
    job is a new process: said at WARNING by each, it was 44 identical lines
    in one evening's pre-kickoff log."""
    monkeypatch.setattr(of, "API_KEY", "")
    monkeypatch.setattr(of, "_KEY_WARNED", False)
    with caplog.at_level("INFO"):
        assert of.check_api_key() is False and of.check_api_key() is False
    said = [r for r in caplog.records if "ODDS_API_KEY not set" in r.getMessage()]
    # the level's number: a colouring formatter an earlier test installed
    # rewrites `levelname` on the shared record ("\x1b[32mINFO\x1b[0m")
    assert len(said) == 1 and said[0].levelno == logging.INFO


@pytest.mark.parametrize("tick_minute", [7, 0, 11])
def test_a_month_on_the_next_plan_up_prices_every_fixture_three_times(world, monkeypatch, tick_minute):
    """The same six-round month on a 20,000-credit plan (still the lean profile):
    the money path is the free plan's to the credit, and each fixture's pick
    markets are bought with the wide list three hours out, at the commit slot
    and at the close, wherever in the quarter hour the monitor's tick falls.
    Nothing that is off on lean spends."""
    _use_plan(monkeypatch, PAID_PLAN)
    world.api.allowance = PAID_PLAN
    events, slots = _calendar()
    world.api.events = events
    world.write_fixtures(events)

    log = _run_calendar(world, MONTH_START, MONTH_END, tick_minute=tick_minute, wake=None)
    api = world.api
    assert api.rejected == 0 and log["fired"] == set(LEAN_STAGES) | set(PLAN_SCALED)
    for context in OFF_CONTEXTS:
        assert api.during(context) == [], f"{context} made a request on lean: {api.during(context)[:3]}"

    wide_csv = ",".join(of.WIDE_PICK_MARKETS)
    picks = [c for c in api.paid() if c["kind"] == "event" and c["markets"] == wide_csv]
    others = [c for c in api.paid() if c not in picks]
    assert {(c["kind"], c["markets"]) for c in others} == {("bulk", "h2h,totals"), ("event", "alternate_totals")}
    # the money path: every slot's commit and closing capture, exactly as on the free plan
    money_path = sum(settings.lean_capture_cost(len(slot)) for slot in slots.values())
    assert sum(c["cost"] for c in others if c["context"] == "T-30") == money_path
    assert sum(c["cost"] for c in others if c["context"] == "closing") == money_path

    # three captures of every fixture, each at its own distance from the kickoff
    kickoff_of = {e["id"]: k for k, slot in slots.items() for e in slot}
    assert {c["event"] for c in picks} == set(kickoff_of)
    by_event: dict[str, list[float]] = {}
    for call in picks:
        assert call["cost"] == len(of.WIDE_PICK_MARKETS)
        by_event.setdefault(call["event"], []).append((kickoff_of[call["event"]] - call["at"]).total_seconds() / 60)
    for event, minutes in by_event.items():
        assert min(minutes) > 0, f"{event} was bought after its kickoff: {sorted(minutes)}"
        early = [m for m in minutes if m > settings.LEAN_COMMIT_SLOT_MINUTES]
        commit = [m for m in minutes if settings.LEAN_CLOSING_SLOT_MINUTES / 2 < m <= settings.LEAN_COMMIT_SLOT_MINUTES]
        closing = [m for m in minutes if 0 < m <= settings.LEAN_CLOSING_SLOT_MINUTES / 2]
        assert len(early) == 1 and 150 <= early[0] <= 210 + settings.MATCH_CLOCK_TICK_MINUTES, (event, minutes)
        assert len(commit) == 1 and len(closing) == 1, (event, minutes)
        assert len(minutes) == 3, f"{event} was bought {len(minutes)} times: {sorted(minutes)}"
    spent_on_picks = sum(c["cost"] for c in picks)
    print(f"\n20K plan: {api.used} of {api.allowance} credits ({api.used / api.allowance:.0%}), {spent_on_picks} on pick markets")
    assert api.used <= 0.8 * PAID_PLAN
