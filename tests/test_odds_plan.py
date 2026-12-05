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
    assert [run["hour"] for run in sched.SCHEDULE_CONFIG["daily_runs"]] == list(settings.DAILY_RUN_HOURS.values())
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
            "totals": [{"name": "Over", "price": 1.95, "point": 2.5}, {"name": "Under", "price": 1.9, "point": 2.5}],
            "spreads": [{"name": home, "price": 1.9, "point": -0.5}, {"name": away, "price": 1.95, "point": 0.5}],
            "btts": [{"name": "Yes", "price": 1.8}, {"name": "No", "price": 2.0}],
            "draw_no_bet": [{"name": home, "price": 1.5}, {"name": away, "price": 2.6}],
        }
        lines = [
            {"name": side, "price": price, "point": point}
            for point, over, under in ((1.5, 1.3, 3.4), (3.5, 3.1, 1.36))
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
        elif len(tail) == 3 and tail[0] == "events" and tail[2] == "odds":
            kind, event_id = "event", tail[1]
            event = next((e for e in self._listed(sport) if e["id"] == event_id), None)
            if event is None:
                status, cost, body = 404, 0, {"message": "event not found"}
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
        return _Response(status, body, headers)


class World:
    def __init__(self, data: Path, clock: Clock, api: FakeOddsApi, closes: list):
        self.data = data
        self.clock = clock
        self.api = api
        self.closes = closes  # capture_clv(from_cache=...) calls made by the closing stage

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
    monkeypatch.setattr(of, "SCORER_ODDS_FILE", data / "fantacalcio" / "scorer_odds_raw.json")
    monkeypatch.setattr(sched, "PRE_KICKOFF_STATE_FILE", data / "pipeline" / "pre_kickoff_state.json")
    monkeypatch.setattr(of, "API_KEY", "test-key")
    monkeypatch.setattr(of, "requests", api)
    monkeypatch.setattr(of.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(odds_tracker, "save_snapshot", lambda odds=None: None)
    monkeypatch.setattr(
        clv_capture, "capture_clv", lambda dry_run=False, from_cache=False: closes.append(from_cache) or {"captured": 0}
    )
    monkeypatch.setattr(leagues_cfg, "ACTIVE_LEAGUES", ["serie_a"])
    monkeypatch.setattr(sched, "ACTIVE_LEAGUES", ["serie_a"])
    _use_plan(monkeypatch, FREE_PLAN)

    yield World(data, clock, api, closes)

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
SPENDING_OFF_ON_LEAN = ["odds_T72h", "odds_T24h", "odds_T6h", "odds_T3h", "player_props_T60"]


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
    assert sched.active_match_clock_stages() == sched.MATCH_CLOCK_STAGES
    fired = _stages_fired_over_a_week(datetime(2027, 1, 9, 19, 45, tzinfo=UTC))
    assert fired == set(STAGES), f"never fired on full: {sorted(set(STAGES) - fired)}"


def test_lean_keeps_a_spending_stage_only_when_it_is_critical(world):
    assert [s["name"] for s in sched.active_match_clock_stages()] == LEAN_STAGES
    assert set(LEAN_STAGES) | set(SPENDING_OFF_ON_LEAN) == set(STAGES)
    fired = _stages_fired_over_a_week(datetime(2027, 1, 9, 19, 45, tzinfo=UTC))
    assert fired == set(LEAN_STAGES)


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
    import scripts.betting.odds_edge_monitor as edge
    import scripts.betting.player_prop_odds as props

    kickoff = datetime(2027, 1, 9, 14, 0, tzinfo=UTC)
    _one_slot(world, kickoff)
    world.clock.now = kickoff - timedelta(hours=3)
    monkeypatch.setattr(props, "requests", world.api)
    monkeypatch.setattr(props, "get_odds_api_key", lambda: "test-key")

    jobs = {
        "T-72h / T-24h / T-6h / T-3h snapshot": lambda: of.fetch_tagged_snapshot(
            league="serie_a", include_extra_markets=True, tag="odds_T3h"
        ),
        "odds snapshot": of.fetch_snapshot,
        "extras sweep": lambda: of.fetch_extra_markets_per_event(use_cache=False),
        "pick markets": lambda: of.fetch_pick_markets(hours_ahead=6.5),
        "scorer props": of.fetch_anytime_scorer_odds,
        "player props": lambda: props.fetch_player_prop_odds(use_cache=False),
        "hourly line movement": sched.run_line_movement,
        "edge scanner daemon": lambda: edge.run_daemon(interval_seconds=900, max_hours=12),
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
    import importlib

    import scripts.betting.bet_journal as bet_journal

    clv_capture = importlib.import_module("scripts.betting.clv_capture")
    monkeypatch.undo()  # drop the world's capture_clv stub: this test runs the real one
    _use_plan(monkeypatch, FREE_PLAN)
    monkeypatch.setattr(bet_journal, "get_pending_bets", lambda *a, **k: [{"id": "x", "match": "Inter vs Udinese"}])
    monkeypatch.setattr(bet_journal, "update_clv", lambda *a, **k: pytest.fail("no price, nothing to write"))
    monkeypatch.setattr(of, "fetch_snapshot", lambda *a, **k: pytest.fail("a CLV snapshot bought odds on lean"))
    read_from_disk = []
    monkeypatch.setattr(clv_capture, "_load_cached_odds", lambda: read_from_disk.append(1) or {})
    result = clv_capture.capture_clv(from_cache=False)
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
    import scripts.data.live_sofascore as live_sofascore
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
    monkeypatch.setattr(live_sofascore, "fetch_live_data_for_matches", lambda keys: {})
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

    quota = client.get("/api/quota").get_json()
    assert quota["monthly_limit"] == FREE_PLAN and quota["monthly_used"] == 70 and quota["profile"] == "lean"
    world.seed_usage(of.SOFT_STOP_REMAINING - 1, world.clock.now, 441)
    assert client.get("/api/quota").get_json()["status"] == "soft_stop"
    world.seed_usage(of.HARD_STOP_REMAINING - 1, world.clock.now, 489)
    assert client.get("/api/quota").get_json()["status"] == "hard_stop"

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


def test_the_pages_carry_no_plan_and_no_credit_cost_of_their_own():
    """Every credit figure on /system and the dashboard comes from the API
    payloads above: the page that said "of 100,000" was right for one plan."""
    system = (ROOT / "web" / "templates" / "system.html").read_text()
    for action in ("snapshot", "pipeline", "extra_markets", "live_poll", "settle", "smart_refresh"):
        assert f'data-cost="{action}"' in system, f"/system button {action} has no cost slot"
    assert set(of.action_cost_estimates()) == {
        "snapshot", "pipeline", "extra_markets", "live_poll", "settle", "smart_refresh"
    }  # fmt: skip
    assert not re.search(r"pipe-action__cost[^>]*>\s*~?\d", system), "a hand-typed credit cost is back on /system"
    assert "monthly_limit" in system and "data.refused" in system
    dashboard = (ROOT / "web" / "templates" / "dashboard.html").read_text()
    assert "monthly_limit" in dashboard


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
PAID_CONTEXTS = {"morning", "wake", "T-30", "closing"}
OFF_CONTEXTS = {"evening", "line-movement", "edge", "sweeps", "pick-markets", "T-30 re-fire"}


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
        for hour, job in ((settings.DAILY_RUN_HOURS["morning"], "morning"), (11, "edge"),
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
    import scripts.betting.odds_edge_monitor as edge
    import scripts.betting.player_prop_odds as props

    api = world.api
    processed: dict = {}
    state: dict = {"processed": processed}
    log: dict = {"commits": [], "closings": [], "fired": set(), "refire_at": None}

    def daily_pipeline(context: str) -> None:
        api.context = context
        of.fetch_and_save_odds(use_cache=True)
        api.context = "sweeps"
        of.fetch_extra_markets_per_event(use_cache=True)
        props.fetch_player_prop_odds()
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
        elif job == "edge":
            api.context = job
            edge.run_daemon(interval_seconds=900, max_hours=12)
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
    assert {(c["kind"], c["markets"]) for c in api.paid()} == {("bulk", "h2h,totals"), ("event", "alternate_totals")}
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
    assert api.remaining < settings.lean_capture_cost(1), "the round ended with credits a closing capture could use"
