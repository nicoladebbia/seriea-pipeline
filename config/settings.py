"""
Module: config/settings.py
Purpose: Global configuration constants: paths, seasons, league parameters, staking, the browser headers a scraper sends
Inputs:  None (static configuration)
Outputs: Constants such as DATA_DIR, SEASONS, HEADERS, KELLY_FRACTION, and the path / season helpers
Called by: All modules needing path resolution, season lists or the shared settings
Depends on: stdlib only (base layer — nothing in this repo may be imported here)
"""

import logging
import math
import os
import re
import sys
from datetime import date
from pathlib import Path


# Set by tests/conftest.py before any project module is imported, and inherited by every
# child a test starts: PYTEST_CURRENT_TEST is not in a child started outside a test
# body, or by a test that took it out of the environment, and `env_value` hands such a
# child this machine's keys (the suite blanks the names; the file still holds them).
TEST_RUN_ENV = "SERIEA_TEST_RUN"


def in_test_process() -> bool:
    """True inside a pytest run: while a test body runs AND while pytest collects.

    PYTEST_CURRENT_TEST exists only while a test runs (a child spawned by a
    test inherits it); `pytest` in sys.modules also covers the imports pytest
    makes during collection. A module that opens a log file at import asks
    this first: until 2026-12-04 importing scheduler / monitor / telegram_bot
    / logging_config from a test created and held open the real
    logs/*.log, so anything a test logged through them landed in the live
    log. No production module imports pytest.
    """
    return (
        bool(os.environ.get("PYTEST_CURRENT_TEST"))
        or "pytest" in sys.modules
        or bool(os.environ.get(TEST_RUN_ENV))
    )


# The file this machine's credentials are typed into (gitignored).
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def _env_file_values() -> dict[str, str]:
    """NAME -> value for every assignment in `.env` as it stands now (the last one of a
    name wins, quotes dropped, malformed lines skipped); {} with no file."""
    try:
        text = ENV_FILE.read_text()
    except OSError:
        return {}
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        if key:
            values[key] = val.strip().strip("'\"")
    return values


def env_value(name: str) -> str:
    """A credential by name, for a process that may outlive an edit of `.env`.

    A value in the environment wins. With none, or an EMPTY one (what python-dotenv
    leaves in the environment for `NAME=` with nothing typed after it yet), the file
    is read as it stands NOW: a key typed in while the dashboard, the bot or the live
    loop is running is found without a restart. For one day (2026-12-07) an empty
    name in the environment was the answer, so a dashboard started on a `.env` of
    empty assignments said "not configured" for a token filled in afterwards.

    Never the file in a test process (`in_test_process`; a child a test starts
    inherits PYTEST_CURRENT_TEST): the suite blanks every credential name so that no
    test sees this machine's keys, and the file would hand them straight back.
    """
    value = os.environ.get(name, "")
    if value or in_test_process():
        return value
    return _env_file_values().get(name, "")


def _load_dotenv_once() -> None:
    """Load repo-root .env into os.environ (existing env always wins).

    launchd jobs carry only HOME/PATH/PYTHONPATH, and nothing else loads .env,
    so every env-read key (APIFOOTBALL_KEY, FOOTBALLDATA_KEY, ...) was invisible
    to all 16 scheduled jobs — measured 2026-08-27: LineupFetcher.is_configured()
    was False in a clean env, silently downgrading the O/U engine from confirmed
    lineups (+25.2% backtest ROI) to predicted (+4.6%) on every automated run.
    File-based keys (config/api_keys.json) never noticed because they don't use
    env. Stdlib parse, no python-dotenv dependency; malformed lines skipped.
    """
    for key, val in _env_file_values().items():
        if val and key not in os.environ:
            os.environ[key] = val


_load_dotenv_once()


def get_current_season() -> str:
    """Return the current season string (e.g. '2025-2026').

    Season boundary: August 1. Before Aug 1 → previous season is current.

    ⚠️ This is the season to SCRAPE, not the season to ANALYSE. Between the
    August 1 rollover and the first matchweek (~3 weeks) it names a season with
    ZERO played matches. Any code that filters a dataframe to "the current
    season" and then computes something from those rows wants
    `latest_season_with_results()` below, not this.
    """
    today = date.today()
    if today.month >= 8:
        return f"{today.year}-{today.year + 1}"
    return f"{today.year - 1}-{today.year}"


# The summer transfer window's first day (month, day).
SUMMER_WINDOW_OPENS = (6, 1)


def transfer_season(today: date | None = None) -> str:
    """The season the transfer market is working on (e.g. '2027-2028').

    The season being played and, from the day the summer window opens, the one
    about to start: June's signings belong to it two months before
    `get_current_season()` turns on 1 August.

    Every `season` default on the transfer path is this. It was the literal
    "2026-2027" in the launchd job, three dashboard routes and the functions
    behind them: right for one year, then last season's squads re-read twice a
    day outside every window, with nothing in a log to say so
    (tests/test_no_season_literals_in_paths.py fails on the next one).
    """
    today = today or date.today()
    first = today.year if (today.month, today.day) >= SUMMER_WINDOW_OPENS else today.year - 1
    return f"{first}-{first + 1}"


def season_file_suffix(season: str | None = None) -> str:
    """The season as it appears in filenames: "2026_2027" for "2026-2027".

    Derive every season-stamped filename through this (default: the season being
    played). A literal like market_values_<year>_<year>.parquet is a time bomb with
    an annual fuse — three instances paid for, see CLAUDE.md; the guard
    tests/test_no_season_literals_in_paths.py fails the suite on the next one.
    """
    return (season or get_current_season()).replace("-", "_")


def latest_season_with_results(df, season_col: str = "season", result_col: str = "home_score"):
    """Return the latest season that actually has PLAYED matches, or None.

    The counterpart to `get_current_season()`, and the correct choice for every
    consumer that READS match data. Three seasons are routinely distinct:

        get_current_season()          the season we scrape into  (calendar)
        df[season_col].max()          the latest season PRESENT  (incl. fixtures)
        latest_season_with_results()  the latest season PLAYED   (this)

    A plain `.max()` is the tempting version and it is wrong here: fixture rows
    are written before kickoff with a null score, so from the moment next
    season's schedule is ingested `.max()` names a season with no results and
    every downstream mean/count silently reads an empty frame. Measured
    2026-08-02: matches.parquet already held 13 such rows.

    Returns None when nothing has been played at all, which callers must handle
    — the historical failure mode here is a soft empty return that looks like a
    successful run.
    """
    if df is None or len(df) == 0 or season_col not in df:
        return None
    played = df[df[result_col].notna()] if result_col in df else df
    if len(played) == 0:
        return None
    seasons = played[season_col].dropna()
    return str(seasons.max()) if len(seasons) else None


class SecretRedactingFilter(logging.Filter):
    """Strip API keys out of every log record before it is written.

    Found 2026-08-02: the live Odds API key was sitting in plaintext in TEN log
    files — settlement, scheduler, morning, evening, pipeline, errors, the web
    dashboard. Nobody logged it on purpose. `requests` embeds the FULL request
    URL, query string included, in the string form of an HTTPError, so any
    module that logs a failed Odds API call writes `apiKey=<the real key>`.

    That makes per-call-site fixes the wrong shape: the leak is wherever an
    exception is logged, which is everywhere. The primary hook is therefore the
    process-wide LogRecord factory (see install_secret_redaction); this Filter
    class carries the scrubbing logic and is additionally attached to handlers we
    own, as defence in depth.

    It lives in config/settings.py rather than scripts/utils/logging_config.py
    because 163 modules import this one and only ONE imports that one — a
    security control nobody imports protects nobody.

    It redacts two ways, because either alone is insufficient:
      * the literal values of known secret env vars — catches a key that appears
        without its query parameter
      * `apiKey=` / `api_key=` / `token=` / `key=` query params — catches a key
        that has been rotated since the process started, or one this filter was
        never told about
    """

    _PARAM_RE = re.compile(r"(?i)\b(apikey|api_key|token|access_token|auth|key)=([^&\s\"']+)")
    _SECRET_ENV_VARS = (
        "ODDS_API_KEY",
        "OPENAI_API_KEY",
        "PERPLEXITY_API_KEY",
        "APIFOOTBALL_KEY",
        "FOOTBALLDATA_KEY",
        "ANTHROPIC_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "GOOGLE_GEMINI_KEY",
        "GROQ_API_KEY",
        "FLASK_SECRET_KEY",
    )
    # Short values would turn every log line into <redacted> soup.
    _MIN_SECRET_LEN = 12

    @classmethod
    def _literals(cls) -> list[str]:
        out = []
        for var in cls._SECRET_ENV_VARS:
            val = os.environ.get(var)
            if val and len(val) >= cls._MIN_SECRET_LEN:
                out.append(val)
        return out

    @classmethod
    def scrub(cls, text: str) -> str:
        for secret in cls._literals():
            text = text.replace(secret, "<redacted>")
        return cls._PARAM_RE.sub(r"\1=<redacted>", text)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            # Render args in NOW, so lazy %-formatting cannot smuggle a secret
            # past us at format time.
            msg = record.getMessage()
            scrubbed = self.scrub(msg)
            if scrubbed != msg:
                record.msg = scrubbed
                record.args = ()
            if record.exc_info:
                # The traceback text is rendered later by the formatter; the
                # exception's own str() is the part that carries the URL.
                exc = record.exc_info[1]
                if exc is not None and self.scrub(str(exc)) != str(exc):
                    record.exc_info = None
                    record.msg = f"{record.msg} | {self.scrub(str(exc))}"
                    record.args = ()
        except Exception:  # noqa: BLE001 — a logging filter must never raise
            return True
        return True


_REDACTION_INSTALLED = False


def install_secret_redaction(logger: "logging.Logger | None" = None) -> None:
    """Turn on redaction process-wide. Idempotent.

    Implemented with `logging.setLogRecordFactory`, NOT with handler filters.
    Filters were the obvious choice and are not sufficient — measured:

        import logging_config          # installs filters on root + its handlers
        logging.basicConfig(...)       # a module adds its OWN handler afterwards
        log.error("...apiKey=%s", key) # -> LEAKED

    A handler filter can only protect handlers that exist when it is attached,
    and the modules that leaked call basicConfig() after importing anything.
    Every LogRecord in the process goes through the record factory, whenever its
    handler was created, so that is the only hook with no ordering hazard.

    Handler filters are still attached where we own the handlers (setup_logging),
    as defence in depth for records built before this module is imported.
    """
    global _REDACTION_INSTALLED
    if not _REDACTION_INSTALLED:
        previous = logging.getLogRecordFactory()

        def _redacting_factory(*args, **kwargs):
            record = previous(*args, **kwargs)
            try:
                msg = record.getMessage()
                scrubbed = SecretRedactingFilter.scrub(msg)
                if scrubbed != msg:
                    record.msg = scrubbed
                    record.args = ()

                # exc_info is rendered by the FORMATTER, long after this factory
                # runs, so scrubbing the message alone still leaks: an HTTPError
                # carries the full URL in its str(). Measured — this was the one
                # path of five that survived the first version of this fix.
                # Render the traceback here, scrub it, and carry it as text so
                # nothing is lost except the secret.
                if record.exc_info:
                    import traceback as _tb

                    ei = record.exc_info
                    if isinstance(ei, BaseException):
                        ei = (type(ei), ei, ei.__traceback__)
                    if ei and ei[1] is not None:
                        rendered = "".join(_tb.format_exception(*ei))
                        clean = SecretRedactingFilter.scrub(rendered)
                        if clean != rendered:
                            record.exc_info = None
                            record.exc_text = None
                            record.msg = f"{record.getMessage()}\n{clean.rstrip()}"
                            record.args = ()
            except Exception:  # noqa: BLE001,S110 — logging must never raise
                pass  # nosec: a failure to redact must not break logging itself
            return record

        logging.setLogRecordFactory(_redacting_factory)
        _REDACTION_INSTALLED = True

    target = logger or logging.getLogger()
    if not any(isinstance(f, SecretRedactingFilter) for f in target.filters):
        target.addFilter(SecretRedactingFilter())
    for handler in target.handlers:
        if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(SecretRedactingFilter())


# HTTP: the browser headers a scraper sends (Transfermarkt). Each client keeps
# its own pacing and retry rule beside its requests.
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
}

# Seasons to process (20 seasons of data for better training)
SEASONS = [
    "2005-2006",
    "2006-2007",
    "2007-2008",
    "2008-2009",
    "2009-2010",
    "2010-2011",
    "2011-2012",
    "2012-2013",
    "2013-2014",
    "2014-2015",
    "2015-2016",
    "2016-2017",
    "2017-2018",
    "2018-2019",
    "2019-2020",
    "2020-2021",
    "2021-2022",
    "2022-2023",
    "2023-2024",
    "2024-2025",
    "2025-2026",
]

# League codes for football-data.co.uk
# Maps league name -> (code, display_name)
LEAGUES = {
    "serie_a": ("I1", "Serie A"),
    "premier_league": ("E0", "Premier League"),
    "la_liga": ("SP1", "La Liga"),
    "bundesliga": ("D1", "Bundesliga"),
    "ligue_1": ("F1", "Ligue 1"),
}

# Default league
DEFAULT_LEAGUE = "serie_a"

# Feature engineering
ROLLING_WINDOWS = [3, 5, 10]
ROLLING_WINDOW = 5  # Default single rolling window for feature engineering

# Paths (relative to project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PARSED_DIR = DATA_DIR / "parsed"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = DATA_DIR / "models"
UPCOMING_DIR = DATA_DIR / "upcoming"
BETTING_DIR = DATA_DIR / "betting"
LIVE_DIR = DATA_DIR / "live"

# ---------------------------------------------------------------------------
# Staking — ONE definition (2026-09-06). Until then twelve files each carried
# their own kelly literal: production was 0.15 while five modules said 0.10
# "synced with production" and the parlay code disagreed with itself (0.05 in
# a generator deleted on 2026-12-05, 0.10 in the advisor). Every module that
# sizes a bet, backtests a stake or reports the fraction imports these; a
# lowercase `kelly_fraction = 0.xx` literal anywhere else fails
# tests/test_staking_config.py.
# Nicola's 2026-09-05 decision: Kelly 0.15, cap 2.5% on singles — the ceiling
# the incumbent ladder in market_promotion.py unlocks, not today's stake.
# ---------------------------------------------------------------------------
KELLY_FRACTION = 0.15
MAX_STAKE_PCT = 2.5
LEAGUE_KELLY_FRACTIONS = {
    "serie_a": KELLY_FRACTION,  # live production. 0.05 Apr–Sep 2026 (EUR 5–10 a bet); 3x on
    # 2026-09-05 on the settled O/U record (1.5: +10.5% ROI n=47,
    # CLV +2.4; 2.5: CLV +4.8) — worst drawdown so far -5.4%.
    "premier_league": 0.12,  # one notch tighter (0.8x SA) — pending 50+ EPL settled bets
}
# The chat advisor's build_parlay tool (a person combining bets of the engine's
# own slip) is the one reader: edge estimation is noisier on a multiple.
PARLAY_KELLY_FRACTION = 0.05

# ---------------------------------------------------------------------------
# The Odds API plan — ONE definition (2026-12-04). The plan size is the only
# setting: the stops, the daily guide, the pacing tolerance and the stage
# profile all derive from ODDS_API_MONTHLY_CREDITS. Until then the paid plan was
# written into the fetcher, the web app, two templates and a docstring, and the
# stops were absolute numbers that only made sense on that plan. A plan literal
# anywhere else fails tests/test_odds_plan.py.
#
# Billing, from the-odds-api.com usage guide (read 2026-12-04):
#   bulk  /sports/{sport}/odds        = markets SPECIFIED x regions
#                                       (free when no events come back)
#   event /events/{id}/odds           = unique markets RETURNED x regions
#   /sports, /sports/{sport}/events   = free
#   /scores                           = 2 with daysFrom, else 1 (no longer called:
#                                       results come from ESPN, see results_fetcher)
# ---------------------------------------------------------------------------
ODDS_API_FREE_PLAN_CREDITS = 500


def _env_int(name: str, default: int) -> int:
    """An integer setting from the environment; a blank or malformed value falls
    back to the default with a warning instead of crashing every import."""
    raw = (os.environ.get(name) or "").strip().replace("_", "").replace(",", "")
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logging.getLogger(__name__).warning("%s=%r is not an integer; using %d", name, raw, default)
        return default
    if value <= 0:
        logging.getLogger(__name__).warning("%s=%r must be positive; using %d", name, raw, default)
        return default
    return value


ODDS_API_MONTHLY_CREDITS = _env_int("ODDS_API_MONTHLY_CREDITS", ODDS_API_FREE_PLAN_CREDITS)

# One region. Every cost below is (markets x regions); a second region doubles all of it.
ODDS_API_REGIONS = "eu"
_ODDS_API_N_REGIONS = len(ODDS_API_REGIONS.split(","))

# The lean money path, per capture: ONE bulk request for h2h + totals (O/U 2.5 is
# a bulk `totals` line) and `alternate_totals` (the O/U 1.5 line) for the events
# of the kickoff slot only.
LEAN_BULK_MARKETS = ("h2h", "totals")
LEAN_EVENT_MARKET = "alternate_totals"
SERIE_A_MATCHES_PER_ROUND = 10


def lean_capture_cost(n_events: int) -> int:
    """Credits one lean capture bills: the bulk request plus one event market per event."""
    return (len(LEAN_BULK_MARKETS) + n_events) * _ODDS_API_N_REGIONS


# A whole round kicking off together (the last matchday): the dearest single capture.
ODDS_API_SLOT_CAPTURE_MAX = lean_capture_cost(SERIE_A_MATCHES_PER_ROUND)
# A round with every match in its own slot, T-30 capture + closing capture each:
# the dearest money path a round can have.
ODDS_API_ROUND_MONEY_PATH_MAX = SERIE_A_MATCHES_PER_ROUND * 2 * lean_capture_cost(1)

# Stops are a FRACTION of the plan with an absolute FLOOR. The fractions are the
# ones the paid plan ran on (hard 0.5%, soft 2%, daily guide 5% of the monthly
# allowance), so a paid plan gets exactly its old thresholds back. The floors are
# what the money path itself costs, so a small plan cannot derive a stop that is
# smaller than the thing it protects:
#   hard  >= one closing capture of a full slot. A T-30 capture must leave this
#            much, so the close of the slot it just committed is always payable.
#   soft  >= one round of money path. Below it only T-30 and closing captures run.
#   daily >= a morning call plus a whole round's money path on one day.
# Every call must leave its tier's floor intact (remaining - cost >= floor); a
# closing capture's floor is zero, so it is the last thing the allowance starves.
_HARD_STOP_FRACTION = 0.005
_SOFT_STOP_FRACTION = 0.02
_DAILY_GUIDE_FRACTION = 0.05


def _fraction_with_floor(allowance: int, fraction: float, floor: int) -> int:
    return max(math.ceil(allowance * fraction), floor)


def odds_api_hard_stop(allowance: int) -> int:
    return _fraction_with_floor(allowance, _HARD_STOP_FRACTION, ODDS_API_SLOT_CAPTURE_MAX)


def odds_api_soft_stop(allowance: int) -> int:
    return _fraction_with_floor(allowance, _SOFT_STOP_FRACTION, ODDS_API_ROUND_MONEY_PATH_MAX)


def odds_api_daily_guide(allowance: int) -> int:
    return _fraction_with_floor(allowance, _DAILY_GUIDE_FRACTION, lean_capture_cost(0) + ODDS_API_ROUND_MONEY_PATH_MAX)


ODDS_API_HARD_STOP = odds_api_hard_stop(ODDS_API_MONTHLY_CREDITS)
ODDS_API_SOFT_STOP = odds_api_soft_stop(ODDS_API_MONTHLY_CREDITS)
ODDS_API_DAILY_GUIDE = odds_api_daily_guide(ODDS_API_MONTHLY_CREDITS)

# Stage profile. `full` is the whole match-clock schedule (opening / T-24h / T-6h /
# T-3h snapshots, the extras sweep, pick markets, props, hourly line movement,
# in-play odds); `lean` is the money path only. The full schedule was
# measured at up to 11,000 credits per Serie A matchweek and a month holds up to
# six rounds (five weekends and a midweek), so a plan must carry that to run it.
# The published plans are 500 / 20K / 100K / 5M / 15M credits a month: this line
# puts the first two on lean and the rest on full. ODDS_API_PROFILE=lean|full
# overrides it (a paid plan can still be run lean; forcing full on a small plan
# leaves the pacing controller to drop stages).
FULL_SCHEDULE_CREDITS_PER_ROUND = 11_000
ROUNDS_PER_MONTH_MAX = 6
ODDS_API_FULL_PROFILE_MIN_CREDITS = FULL_SCHEDULE_CREDITS_PER_ROUND * ROUNDS_PER_MONTH_MAX
ODDS_API_PROFILES = ("lean", "full")


def odds_api_profile(allowance: int, override: str | None = None) -> str:
    """The stage profile for a plan size; an explicit override wins when it names one."""
    choice = (override or "").strip().lower()
    if choice in ODDS_API_PROFILES:
        return choice
    if choice:
        logging.getLogger(__name__).warning(
            "ODDS_API_PROFILE=%r is not one of %s; deriving it from the plan size", override, ODDS_API_PROFILES
        )
    return "full" if allowance >= ODDS_API_FULL_PROFILE_MIN_CREDITS else "lean"


ODDS_API_PROFILE = odds_api_profile(ODDS_API_MONTHLY_CREDITS, os.environ.get("ODDS_API_PROFILE"))

# Lean timing. The pre-kickoff monitor ticks every 15 minutes (launchd
# StartInterval 900). A capture prices the events kicking off inside the firing
# stage's window plus one tick of slack: the T-30 stage fires 45..10 minutes out,
# the closing stage 15..0 minutes out. tests/test_odds_plan.py pins both to the
# scheduler's own stage windows. Serie A slots are at least two hours apart, so
# neither window can reach into the next slot.
MATCH_CLOCK_TICK_MINUTES = 15
LEAN_COMMIT_SLOT_MINUTES = 45 + MATCH_CLOCK_TICK_MINUTES
LEAN_CLOSING_SLOT_MINUTES = 15 + MATCH_CLOCK_TICK_MINUTES
# What one round can cost on lean: its money path plus the dashboard call on each
# morning a Friday-to-Monday round can touch (the Thursday before included, through
# the lookahead below). Spend arrives in these lumps, so the pacing controller lets
# the dashboard call run while the month is at most one round ahead of the calendar.
LEAN_ROUND_CREDITS_MAX = ODDS_API_ROUND_MONEY_PATH_MAX + 5 * lean_capture_cost(0)
# The dashboard call runs once a local day and only with a kickoff this close. The
# runs are 24h apart; the 15:00 CET slot starts 25h after the previous morning run
# and one hour after its own, so a 24h window would first price it at T-60. Half a
# cadence on top covers every kickoff of the following day.
LEAN_DASHBOARD_LOOKAHEAD_HOURS = 24 + 12

# The pipeline runs twice a day (launchd com.seriea-pipeline.morning / .evening,
# local time; tests/test_odds_plan.py reads the two plists against these hours).
# A run belongs to the scheduled time it is nearer to, so the boundary is their
# midpoint. On lean only a MORNING run may buy the day's dashboard call: twelve
# hours later nothing has moved that the T-30 capture will not reprice anyway.
DAILY_RUN_HOURS = {"morning": 8, "evening": 20}


def daily_run_slot(local_hour: int) -> str:
    """'morning' or 'evening' for a pipeline run starting at this local hour."""
    midpoint = (DAILY_RUN_HOURS["morning"] + DAILY_RUN_HOURS["evening"]) // 2
    return "morning" if local_hour < midpoint else "evening"


# ---------------------------------------------------------------------------
# Atomic file writes — prevent corruption from concurrent/interrupted writes
# ---------------------------------------------------------------------------

import json as _json
import tempfile as _tempfile


def atomic_write_json(path: Path, data, indent: int | None = 2, cls=None, encoding: str = "utf-8", **dump_kwargs):
    """Write JSON atomically: write to temp file, then rename.

    The ONLY way JSON state files are written in this repo (guard:
    tests/test_atomic_json_writes.py). A crash or a concurrent launchd job
    mid-write leaves the previous file intact, never a truncated one.

    When cls is provided, it takes full control of serialization (json.dump
    ignores `default` when `cls` is set). When cls is None, `default=str`
    handles datetime/Path/etc. unless the caller passes its own `default`.
    Any other json.dump keyword (ensure_ascii, sort_keys, separators, ...)
    passes through unchanged.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = _tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with open(fd, "w", encoding=encoding) as f:
            if cls is not None:
                _json.dump(data, f, indent=indent, cls=cls, **dump_kwargs)
            else:
                dump_kwargs.setdefault("default", str)
                _json.dump(data, f, indent=indent, **dump_kwargs)
        Path(tmp).rename(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def unique_tmp_path(path: Path) -> Path:
    """A temp name beside ``path`` that no other writer shares.

    A fixed ``<name>.tmp`` is atomic against a crash and not against a second
    writer: two launchd jobs rebuilt the ESPN record in the same second on
    2026-12-05 (the weekly data job and the settlement ingest), one renamed the
    shared temp file into place and the other's rename found nothing
    (``No such file or directory: 'players.parquet.tmp'``). The same interleave
    can rename a file the other process is still writing. Same directory, so
    the rename stays on one filesystem; dot-prefixed, so no ``*.parquet`` glob
    reads a leftover from a killed run.
    """
    import os as _os
    import uuid as _uuid

    path = Path(path)
    return path.with_name(f".{path.name}.{_os.getpid()}.{_uuid.uuid4().hex[:8]}.tmp")


def atomic_write_parquet(path: Path, df, **kwargs):
    """Write parquet atomically: write to a temp file of its own, then rename."""
    import pandas as _pd

    # Safety net: normalize match_date to datetime before every write
    if hasattr(df, "columns") and "match_date" in df.columns:
        df["match_date"] = _pd.to_datetime(df["match_date"], errors="coerce")
    if hasattr(df, "columns") and "matchweek" in df.columns:
        df["matchweek"] = _pd.to_numeric(df["matchweek"], errors="coerce")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path)
    try:
        df.to_parquet(tmp, **kwargs)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# Installed at import time, deliberately: this module is imported by ~163
# others, including every module observed leaking the Odds API key into logs/.
# A redaction hook that requires opting in does not protect anything.
install_secret_redaction()
