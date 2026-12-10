"""In-play engine: the match state, our exact fair price and two real exchanges' live prices, per match, as they move.

Why it exists (2026-12-07). The live page drew its in-play numbers from the
Odds API poll (every 2-5 minutes, and on the lean profile no live prices at
all: no snapshot was priced, so no fair price was ever computed) and refetched
the page every 30 seconds. Measured that evening on Fiorentina v Cagliari:

* ESPN's scoreboard is cached 8 s at its edge (``cache-control: max-age=8``)
  and its clock moves once a minute (``clock`` 5040 -> 5100 s, never between).
  It is the score / clock / red-card source, asked every ``ESPN_EVERY_S``.
* Polymarket's sports socket pushes the score, the minute and the period of
  every live game the moment it changes (one message per minute otherwise).
* Polymarket's order-book socket delivers each price change ~55 ms after the
  exchange stamped it (about 160 messages a second on one live match); the
  1X2 is one event, the totals lines another (``-more-markets``).
* Kalshi lists the same match (1X2 and every totals line) with bid / ask and
  depth on its public REST API (no key); its socket needs a key, so it is
  asked every ``KALSHI_EVERY_S``.

None of these is the pitch: a score feed is seconds behind the stadium (as is
television), and the exchanges' market makers see the goal first. So the
engine never shows a fair price on the old score beside a market that has
already moved: a jump in the exchange's price with no score change on any feed
puts the fair price on hold ("waiting for the feed") until a feed shows what
happened or the hold runs out.

What it writes, per match, ``data/monitoring/live_engine/<key>.json``
(atomic, at most every ``WRITE_MIN_MS``; at least once a second so the clock
inside the minute moves the numbers): the fused state with every source's own
time and age, our fair 1X2 / totals / next goal (``goal_process.
exact_from_state``: exact, a few ms), the two exchanges' bid / ask / size per
outcome. The dashboard streams that file to the match page
(``/api/live/engine/stream``). A compact history goes to
``data/live/engine/<day>/<key>.jsonl``: the record a gate will be measured on.

PAPER: the in-play gate (``data/models/inplay/backtest.json``) has not passed;
nothing here is a bet, nothing here is a takeable price for the engine
(``betting_unified.LIVE_PRICE_SOURCES`` does not name these exchanges) and
nothing counts toward any promotion.

The engine runs inside the live loop's process (``live_monitor.run_live_loop``
starts it while the loop is armed: T-5 to T+150 of a kickoff) in a thread of
its own with an asyncio loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
import urllib.request
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from config.settings import DATA_DIR, atomic_write_json
from config.team_names import normalize_team

log = logging.getLogger(__name__)

STATE_DIR = DATA_DIR / "monitoring" / "live_engine"
HISTORY_DIR = DATA_DIR / "live" / "engine"

ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/soccer/ita.1/scoreboard"
POLY_GAMMA = "https://gamma-api.polymarket.com"
POLY_MARKET_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
POLY_SPORTS_WS = "wss://sports-api.polymarket.com/ws"
POLY_LEAGUE = "sea"  # Polymarket's tag and sports-socket league for Serie A
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_GAME_SERIES = "KXSERIEAGAME"
KALSHI_TOTAL_SERIES = "KXSERIEATOTAL"

ESPN_EVERY_S = 2.0  # the edge caches 8 s: a request every 2 s sees a refresh within 2 s of it
KALSHI_EVERY_S = 1.5  # public REST, no key; two requests a poll
DISCOVER_EVERY_S = 60.0  # find the exchanges' events of a match not yet found
WRITE_MIN_MS = 150  # a state file is written at most this often (the book moves ~160 times a second)
RECOMPUTE_EVERY_S = 1.0  # the clock inside the minute moves the fair price
HISTORY_EVERY_S = 5.0  # a history line at least this often, and at every state change

# A source is greyed when it has said nothing for longer than its normal
# cadence allows (measured 2026-12-07): ESPN refreshes its edge every 8 s and is
# asked every 2 s; the sports socket pushes once a minute while nothing happens
# (25 to 71 s between two messages); the book moves many times a second in
# play; Kalshi is asked every 1.5 s.
STALE_S = {"espn": 30.0, "polymarket_sports": 150.0, "polymarket_book": 30.0, "kalshi": 15.0}

# The market moved, no feed did: a move of the exchange's 1X2 mid (any of the
# three outcomes) of at least JUMP_PP inside JUMP_WINDOW_S with no score change
# seen on any feed in that window holds the fair price until a feed shows it or
# JUMP_HOLD_S passes. NOT MEASURED YET (2026-12-07): one late goal was seen, on
# Kalshi, moving the leader 0.97 -> 0.99 at 90'+ (a goal at an extreme price
# moves little, and so does the fair price it would hold), and Polymarket's
# sports socket showed it ~80 s after the market. Every hold and every score
# change is in the history file with its time: the next matchdays measure how
# often a hold is followed by a feed's change and how large a quiet minute's
# move is, and these three numbers are set from that.
JUMP_PP = 0.08
JUMP_WINDOW_S = 20.0
FINISHED_AFTER_S = 600  # a match is dropped this long after full time ...
FOLLOW_FOR_S = 4 * 3600  # ... or this long after its kickoff, whatever the feeds say
JUMP_HOLD_S = 90.0

_CLOCK_RE = re.compile(r"(\d+)'(?:\+(\d+)')?")


# ------------------------------------------------------------------ keys ----
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")


def live_key(day: str, home: str, away: str) -> str:
    """One key per fixture: its day and its two clubs, as the record names them
    (a recurring pair meets every season)."""
    return f"{day}_{_slug(normalize_team(home))}_{_slug(normalize_team(away))}"


def state_path(day: str, home: str, away: str) -> Path:
    return STATE_DIR / f"{live_key(day, home, away)}.json"


def read_state(day: str, home: str, away: str) -> dict | None:
    """The engine's file for a fixture, or None (none written / unreadable)."""
    try:
        return json.loads(state_path(day, home, away).read_text())
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------- parsers ----
def parse_clock(text: str | None) -> tuple[int, int] | None:
    """ "67'" -> (67, 0); "90'+3'" -> (90, 3); anything else None."""
    m = _CLOCK_RE.search(str(text or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2) or 0)


_ESPN_PERIOD = {
    "STATUS_FIRST_HALF": "1H",
    "STATUS_HALFTIME": "HT",
    "STATUS_SECOND_HALF": "2H",
    "STATUS_FULL_TIME": "FT",
    "STATUS_FINAL": "FT",
    "STATUS_END_OF_REGULATION": "FT",
    "STATUS_SCHEDULED": "PRE",
}


def parse_espn_scoreboard(payload: dict) -> list[dict]:
    """Every match on ESPN's scoreboard: clubs (normalised), kickoff, score,
    period (PRE / 1H / HT / 2H / FT / None for a state nobody mapped), clock,
    red cards per side (the scoreboard's ``details`` carry them with the
    team's id)."""
    out = []
    for ev in payload.get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
        h, a = sides.get("home") or {}, sides.get("away") or {}
        if not h or not a:
            continue
        status = ev.get("status") or comp.get("status") or {}
        name = (status.get("type") or {}).get("name") or ""
        period = _ESPN_PERIOD.get(name)
        if period is None and (status.get("type") or {}).get("state") == "in":
            period = "1H" if int(status.get("period") or 1) == 1 else "2H"
        clock = parse_clock(status.get("displayClock")) if period in ("1H", "2H") else None
        try:
            score = [int(h["score"]), int(a["score"])]
        except (KeyError, TypeError, ValueError):
            score = None
        hid, aid = str((h.get("team") or {}).get("id")), str((a.get("team") or {}).get("id"))
        red = [0, 0]
        for d in comp.get("details") or []:
            if d.get("redCard"):
                tid = str((d.get("team") or {}).get("id"))
                if tid == hid:
                    red[0] += 1
                elif tid == aid:
                    red[1] += 1
        out.append(
            {
                "event_id": str(ev.get("id")),
                "home": normalize_team((h.get("team") or {}).get("displayName") or ""),
                "away": normalize_team((a.get("team") or {}).get("displayName") or ""),
                "kickoff": ev.get("date"),
                "score": score,
                "period": period,
                "minute": clock[0] if clock else None,
                "added": clock[1] if clock else 0,
                "red": red,
            }
        )
    return out


_POLY_PERIOD = {"1H": "1H", "HT": "HT", "2H": "2H", "FT": "FT", "PRE": "PRE"}


def parse_poly_sports(raw: str) -> dict | None:
    """One sports-socket message of a Serie A game, else None. Specimen
    2026-12-07: ``{"gameId":90111242,"leagueAbbreviation":"sea","homeTeam":
    "ACF Fiorentina","awayTeam":"Cagliari Calcio","status":"InProgress",
    "score":"2-1","elapsed":"86","period":"2H","live":true,"ended":false}``."""
    try:
        d = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("leagueAbbreviation") != POLY_LEAGUE or d.get("gameId") is None:
        return None
    score = None
    m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(d.get("score") or ""))
    if m:
        score = [int(m.group(1)), int(m.group(2))]
    period: str | None
    if d.get("ended"):
        period = "FT"
    else:
        period = _POLY_PERIOD.get(str(d.get("period") or "").upper())
    try:
        minute = int(str(d.get("elapsed") or "").split("+")[0])
    except ValueError:
        minute = None
    return {
        "game_id": str(d["gameId"]),
        "home": normalize_team(d.get("homeTeam") or ""),
        "away": normalize_team(d.get("awayTeam") or ""),
        "score": score,
        "period": period,
        "minute": minute,
        "live": bool(d.get("live")),
    }


class Book:
    """One outcome token's order book from the market socket: the ``book``
    message sets it whole, a ``price_change`` sets one level (size 0 removes
    it). Prices are the probability the token pays 1 at."""

    def __init__(self) -> None:
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.source_ms: int | None = None

    def set_book(self, msg: dict) -> None:
        self.bids = {float(x["price"]): float(x["size"]) for x in msg.get("bids") or [] if float(x["size"]) > 0}
        self.asks = {float(x["price"]): float(x["size"]) for x in msg.get("asks") or [] if float(x["size"]) > 0}
        self._stamp(msg.get("timestamp"))

    def change(self, ch: dict, ts: Any) -> None:
        side = self.bids if str(ch.get("side")).upper() == "BUY" else self.asks
        price, size = float(ch["price"]), float(ch["size"])
        if size <= 0:
            side.pop(price, None)
        else:
            side[price] = size
        self._stamp(ts)

    def _stamp(self, ts: Any) -> None:
        try:
            self.source_ms = int(ts)
        except (TypeError, ValueError):
            pass

    def top(self) -> dict | None:
        if not self.bids and not self.asks:
            return None
        bid = max(self.bids) if self.bids else None
        ask = min(self.asks) if self.asks else None
        return {
            "bid": bid,
            "ask": ask,
            "bid_size": self.bids.get(bid) if bid is not None else None,
            "ask_size": self.asks.get(ask) if ask is not None else None,
        }


def poly_game_tokens(event: dict) -> dict | None:
    """{"game_id", "home", "away", "draw"} -> the YES token of each 1X2 outcome
    of a Polymarket game event (``moneyline`` markets), matched to the clubs by
    their own names; None when the three cannot all be told apart."""
    teams = re.split(r"\s+vs\.?\s+", str(event.get("title") or ""), maxsplit=1)
    if len(teams) != 2:
        return None
    home, away = normalize_team(teams[0]), normalize_team(teams[1].split(" - ")[0])
    out: dict[str, Any] = {"game_id": str(event.get("gameId")), "home_team": home, "away_team": away}
    for m in event.get("markets") or []:
        if m.get("sportsMarketType") != "moneyline":
            continue
        tok = _yes_token(m, "Yes")
        if tok is None:
            continue
        title = str(m.get("groupItemTitle") or "")
        if title.lower().startswith("draw") or str(m.get("slug") or "").endswith("-draw"):
            key = "draw"
        elif normalize_team(title) == home:
            key = "home"
        elif normalize_team(title) == away:
            key = "away"
        else:
            continue
        if key in out:
            return None
        out[key] = tok
    return out if all(k in out for k in ("home", "draw", "away")) else None


def poly_total_tokens(event: dict) -> dict[str, str]:
    """{"2.5": OVER token, ...} from a game's ``-more-markets`` event (full-time totals only)."""
    out = {}
    for m in event.get("markets") or []:
        if m.get("sportsMarketType") != "totals" or m.get("line") is None:
            continue
        tok = _yes_token(m, "Over")
        if tok is not None:
            out[str(float(m["line"]))] = tok
    return out


def _yes_token(market: dict, outcome: str) -> str | None:
    try:
        outcomes = json.loads(market.get("outcomes") or "[]")
        tokens = json.loads(market.get("clobTokenIds") or "[]")
    except (TypeError, ValueError):
        return None
    if outcome in outcomes and len(tokens) == len(outcomes):
        return str(tokens[outcomes.index(outcome)])
    return None


def _same_day(iso: str | None, kickoff: datetime, slack_h: float) -> bool:
    try:
        t = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except ValueError:
        return False
    return abs((t - kickoff).total_seconds()) <= slack_h * 3600


def find_poly_events(events: list[dict], home: str, away: str, kickoff: datetime) -> dict | None:
    """The game event and its totals event for a fixture, from Polymarket's
    Serie A list: the clubs by their own names, the start within 3 hours of
    the kickoff; None when no game event or more than one fits."""
    games, more = [], []
    for e in events:
        if not _same_day(e.get("startTime"), kickoff, 3):
            continue
        toks = poly_game_tokens(e) if "-" not in str(e.get("title") or "").split(" vs")[-1] else None
        if toks and toks["home_team"] == normalize_team(home) and toks["away_team"] == normalize_team(away):
            games.append((e, toks))
        elif str(e.get("slug") or "").endswith("-more-markets"):
            more.append(e)
    if len(games) != 1:
        return None
    event, toks = games[0]
    totals = {}
    for e in more:
        if str(e.get("gameId")) == toks["game_id"]:
            totals = poly_total_tokens(e)
    return {"event": event.get("slug"), "game_id": toks["game_id"], "tokens": toks, "totals": totals}


def find_kalshi_event(events: list[dict], home: str, away: str, kickoff: datetime) -> dict | None:
    """The Kalshi game event of a fixture (``KXSERIEAGAME``): its title's
    clubs and its markets' ``occurrence_datetime`` (the kickoff plus three
    hours on every event of 2026-12) inside 6 hours after the kickoff. The
    totals event shares the game event's suffix. None when none or several fit."""
    fits = []
    for e in events:
        teams = re.split(r"\s+vs\.?\s+", str(e.get("title") or ""), maxsplit=1)
        if len(teams) != 2 or normalize_team(teams[0]) != normalize_team(home):
            continue
        if normalize_team(teams[1]) != normalize_team(away):
            continue
        occ = next((m.get("occurrence_datetime") for m in e.get("markets") or [] if m.get("occurrence_datetime")), None)
        try:
            t = datetime.fromisoformat(str(occ).replace("Z", "+00:00"))
        except ValueError:
            continue
        if timedelta(0) <= t - kickoff <= timedelta(hours=6):
            fits.append(e)
    if len(fits) != 1:
        return None
    ticker = str(fits[0]["event_ticker"])
    suffix = ticker.split("-", 1)[1]
    return {"game": ticker, "totals": f"{KALSHI_TOTAL_SERIES}-{suffix}"}


def _dollars(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_kalshi_markets(markets: list[dict], home: str, away: str) -> dict:
    """{"1x2": {home/draw/away: top}, "totals": {"2.5": top of OVER}} from the
    markets of a game event and its totals event. A total is read from its own
    rule fields (``strike_type`` greater, ``floor_strike`` the line: "If over
    2.5 goals are scored ... resolves to Yes")."""
    out: dict[str, dict] = {"1x2": {}, "totals": {}}
    for m in markets:
        if m.get("status") not in ("active", "open"):
            continue
        top = {
            "bid": _dollars(m.get("yes_bid_dollars")),
            "ask": _dollars(m.get("yes_ask_dollars")),
            "bid_size": _dollars(m.get("yes_bid_size_fp")),
            "ask_size": _dollars(m.get("yes_ask_size_fp")),
        }
        if str(m.get("ticker", "")).startswith(KALSHI_TOTAL_SERIES + "-"):
            if m.get("strike_type") == "greater" and m.get("floor_strike") is not None:
                out["totals"][str(float(m["floor_strike"]))] = top
            continue
        sub = str(m.get("yes_sub_title") or "")
        if sub.lower() == "tie":
            out["1x2"]["draw"] = top
        elif normalize_team(sub) == normalize_team(home):
            out["1x2"]["home"] = top
        elif normalize_team(sub) == normalize_team(away):
            out["1x2"]["away"] = top
    return out


# ---------------------------------------------------------------- state ----
class Source:
    """What one feed last said about a match, with when it said it."""

    def __init__(self) -> None:
        self.score: list[int] | None = None
        self.period: str | None = None
        self.minute: int | None = None
        self.added = 0
        self.red: list[int] | None = None
        self.seen_ms: int | None = None
        self.score_changed_ms = 0  # 0 = the first value seen, no change observed
        self.clock_key: tuple | None = None
        self.clock_since_ms: int | None = None  # when the shown minute was first seen to change to this one

    def update(self, now_ms: int, score, period, minute, added, red=None) -> bool:
        """Take a reading; True when the score, period, minute or reds moved."""
        moved = False
        if score is not None and score != self.score:
            if self.score is not None:
                self.score_changed_ms = now_ms
            self.score = list(score)
            moved = True
        key = (period, minute, added)
        if key != self.clock_key:
            self.clock_since_ms = now_ms if self.clock_key is not None else None
            self.clock_key = key
            self.period, self.minute, self.added = period, minute, int(added or 0)
            moved = True
        if red is not None and red != self.red:
            self.red = list(red)
            moved = True
        self.seen_ms = now_ms
        return moved

    def age_s(self, now_ms: int) -> float | None:
        return None if self.seen_ms is None else (now_ms - self.seen_ms) / 1000.0

    def view(self, now_ms: int) -> dict:
        return {
            "score": self.score,
            "period": self.period,
            "minute": self.minute,
            "added": self.added,
            "red": self.red,
            "seen_ms": self.seen_ms,
            "age_s": None if self.seen_ms is None else round((now_ms - self.seen_ms) / 1000.0, 2),
            "score_changed_ms": self.score_changed_ms or None,
        }


def fuse(sources: dict[str, Source], now_ms: int) -> dict:
    """One match state from the score feeds.

    Score: of the feeds that are not stale, the one whose score changed last
    (a goal, or a goal taken back, reaches one feed first); with no change
    seen on any, ESPN's. ``disagree`` when two fresh feeds hold different
    scores: the engine then gives no number (a feed that shows a goal late
    would otherwise move the score back). Clock: ESPN's while it is fresh
    (its minute turns on the minute: the seconds inside it are known once a
    turn was seen); otherwise the furthest-along fresh feed, never exact (the
    sports socket's minute turns irregularly and carries no added time).
    Reds are ESPN's (the sports socket carries none)."""
    fresh = {
        k: s for k, s in sources.items() if s.seen_ms is not None and (s.age_s(now_ms) or 0) <= STALE_S.get(k, 30.0)
    }
    with_score = {k: s for k, s in fresh.items() if s.score is not None}
    out: dict[str, Any] = {"stale": not with_score}
    if not with_score:
        return out
    order = sorted(with_score, key=lambda k: (with_score[k].score_changed_ms, k == "espn"), reverse=True)
    sk = order[0]
    out["score"] = with_score[sk].score
    out["score_source"] = sk
    out["disagree"] = len({tuple(s.score or ()) for s in with_score.values()}) > 1
    clocked = {k: s for k, s in fresh.items() if s.period is not None}
    if clocked:
        ck = "espn" if "espn" in clocked else max(clocked, key=lambda k: _clock_order(clocked[k]))
        c = clocked[ck]
        out.update({"period": c.period, "minute": c.minute, "added": c.added, "clock_source": ck})
        if ck == "espn" and c.clock_since_ms is not None:
            out["seconds_into_minute"] = min(59.0, max(0.0, (now_ms - c.clock_since_ms) / 1000.0))
            out["clock_exact"] = True
        else:
            out["seconds_into_minute"] = 30.0
            out["clock_exact"] = False
    espn = sources.get("espn")
    out["red"] = list(espn.red) if espn is not None and espn.red is not None else [0, 0]
    out["red_source"] = "espn" if espn is not None and espn.red is not None else None
    return out


_PERIOD_ORDER = {"PRE": 0, "1H": 1, "HT": 2, "2H": 3, "FT": 4}


def _clock_order(s: Source) -> tuple:
    return (_PERIOD_ORDER.get(s.period or "", -1), s.minute or 0, s.added or 0)


def mid(top: dict | None) -> float | None:
    if not top or top.get("bid") is None or top.get("ask") is None:
        return None
    return (top["bid"] + top["ask"]) / 2


class MatchEngine:
    """Everything the engine knows about one fixture, and the file it writes."""

    def __init__(self, day: str, home: str, away: str, kickoff: datetime) -> None:
        self.day, self.home, self.away, self.kickoff = day, normalize_team(home), normalize_team(away), kickoff
        self.key = live_key(day, home, away)
        self.sources: dict[str, Source] = {"espn": Source(), "polymarket_sports": Source()}
        self.books: dict[str, Book] = {}  # token -> Book
        self.poly: dict | None = None  # find_poly_events result
        self.kalshi_ids: dict | None = None
        self.kalshi: dict | None = None
        self.kalshi_ms: int | None = None
        self.book_ms: int | None = None  # last book message received
        self.baseline: dict | None = None
        self.baseline_note = "not looked for yet"
        self.mids: deque = deque(maxlen=4000)  # (ms, (home, draw, away) mid)
        self.hold_until_ms = 0
        self.hold_from_ms = 0
        self.last_score: list[int] | None = None
        self.last_score_change_ms = 0
        self.last_event: tuple | None = None  # (score, reds, period): what a market jump can be explained by
        self.last_event_ms = 0
        self.fair_key: tuple | None = None
        self.fair_cached: dict | None = None
        self.over_ms: int | None = None  # when the feeds first said full time
        self.dirty = True
        self.last_write_ms = 0
        self.last_compute_ms = 0
        self.last_history_ms = 0
        self.last_history_sig: tuple | None = None
        self.fair: dict | None = None
        # the exchanges' books as they stood before the whistle (a baseline when no bookmaker line is on file)
        self.prekick_poly: dict = {}
        self.prekick_kalshi: dict | None = None

    def before_kickoff(self, now_ms: int) -> bool:
        """The books are still pre-match: the listed kickoff is ahead and no
        feed has said the match is on (a stale "PRE" after the whistle, or a
        feed that has said nothing, is not enough on its own)."""
        if now_ms >= int(self.kickoff.timestamp() * 1000):
            return False
        return all(s.period in (None, "PRE") for s in self.sources.values())

    def finished(self, now_ms: int) -> bool:
        """Done with: 10 minutes after the feeds said full time, or 4 hours after kickoff."""
        if self.over_ms is not None and now_ms - self.over_ms > FINISHED_AFTER_S * 1000:
            return True
        return now_ms - int(self.kickoff.timestamp() * 1000) > FOLLOW_FOR_S * 1000

    # ---- market state ----
    def poly_1x2(self) -> dict:
        if not self.poly:
            return {}
        out = {}
        for k in ("home", "draw", "away"):
            b = self.books.get(self.poly["tokens"][k])
            top = b.top() if b else None
            if top:
                out[k] = top
        return out

    def poly_totals(self) -> dict:
        if not self.poly:
            return {}
        out = {}
        for line, tok in self.poly.get("totals", {}).items():
            b = self.books.get(tok)
            top = b.top() if b else None
            if top:
                out[line] = top
        return out

    def note_book(self, now_ms: int) -> None:
        self.book_ms = now_ms
        self.dirty = True
        p = self.poly_1x2()
        m3 = tuple(mid(p.get(k)) for k in ("home", "draw", "away"))
        if all(x is not None for x in m3) and (not self.mids or m3 != self.mids[-1][1]):
            self.mids.append((now_ms, m3))

    def market_jump(self, now_ms: int) -> float:
        """The largest move of the exchange's 1X2 mid (any outcome) inside the jump window."""
        if not self.mids:
            return 0.0
        _, last = self.mids[-1]
        biggest = 0.0
        for t, m3 in reversed(self.mids):
            if now_ms - t > JUMP_WINDOW_S * 1000:
                break
            biggest = max(biggest, *(abs(a - b) for a, b in zip(last, m3)))
        return biggest

    # ---- the fair price ----
    def compute(self, now_ms: int, prof: dict | None) -> dict:
        state = fuse(self.sources, now_ms)
        score = state.get("score")
        if score is not None and score != self.last_score:
            if self.last_score is not None:
                self.last_score_change_ms = now_ms
            self.last_score = list(score)
        event = (tuple(score or ()), tuple(state.get("red") or ()), state.get("period"))
        if event != self.last_event:
            if self.last_event is not None:
                self.last_event_ms = now_ms
            self.last_event = event
        if state.get("period") == "FT" and self.over_ms is None:
            self.over_ms = now_ms
        jump = self.market_jump(now_ms)
        if (
            jump >= JUMP_PP
            and (not self.last_event_ms or now_ms - self.last_event_ms > JUMP_WINDOW_S * 1000)
            and self.hold_until_ms < now_ms
        ):
            self.hold_from_ms = now_ms
            self.hold_until_ms = now_ms + int(JUMP_HOLD_S * 1000)
        if self.last_event_ms > self.hold_from_ms:
            self.hold_until_ms = 0  # a feed has shown what moved the market (a goal, a red card, the whistle)
        status, note = "ok", ""
        fair = None
        if state.get("stale"):
            status, note = "stale", "no score feed has answered recently"
        elif state.get("period") in (None, "PRE"):
            status, note = "not_started", "the match has not started on the feeds"
        elif state.get("period") == "FT":
            status, note = "over", "full time"
        elif self.baseline is None:
            status, note = "no_baseline", self.baseline_note
        elif now_ms < self.hold_until_ms:
            status = "waiting_for_feed"
            note = (
                f"the exchange's price moved {jump * 100:.0f} points with no score change on any feed: "
                "a goal or a red card the feeds have not shown yet"
            )
        elif state.get("disagree"):
            status = "disagree"
            note = "the score feeds disagree: no number until they agree (one of them is behind, or a goal was taken back)"
        if status == "ok":
            base = self.baseline
            assert base is not None and score is not None  # status "ok" says so
            key = (
                tuple(score),
                tuple(state.get("red") or ()),
                state["period"],
                state.get("minute"),
                state.get("added"),
                int(state.get("seconds_into_minute") or 0),
                id(base),
                id(prof),
            )
            if key != self.fair_key:
                self.fair_cached = self._exact(base, score, state, prof, now_ms)
                self.fair_key = key
            fair = self.fair_cached
        self.fair = fair
        self.last_compute_ms = now_ms
        return {"state": state, "fair": fair, "fair_status": status, "fair_note": note}

    @staticmethod
    def _exact(base: dict, score, state: dict, prof: dict | None, now_ms: int) -> dict:
        """The exact engine on one state; a state seen before is not computed
        again (a book tick moves no input of it)."""
        from scripts.models import goal_process as gp

        t0 = time.perf_counter()
        ex = gp.exact_from_state(
            base["xg_h"],
            base["xg_a"],
            (int(score[0]), int(score[1])),
            prof,
            k=base["k"],
            red=(int((state.get("red") or [0, 0])[0]), int((state.get("red") or [0, 0])[1])),
            period=state["period"],
            minute=int(state.get("minute") or 0),
            added_time=int(state.get("added") or 0),
            seconds_into_minute=float(state.get("seconds_into_minute") or 0.0),
        )
        return {
            "1x2": {k: round(v, 4) for k, v in ex["1x2"].items()},
            "totals": {k: round(v, 4) for k, v in ex["totals"].items()},
            "next_goal": {k: round(v, 4) for k, v in ex["next_goal"].items()},
            "goals_to_come": round(ex["goals_to_come"], 3),
            "stoppage": ex["stoppage"],
            "red_cards_modelled": ex["red_cards_modelled"],
            "computed_ms": now_ms,
            "compute_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def payload(self, now_ms: int, computed: dict) -> dict:
        def src(s: Source) -> dict:
            return s.view(now_ms)

        poly = None
        if self.poly:
            poly = {
                "event": self.poly.get("event"),
                "1x2": self.poly_1x2(),
                "totals": self.poly_totals(),
                "source_ms": max((b.source_ms or 0) for b in self.books.values()) if self.books else None,
                "recv_ms": self.book_ms,
                "age_s": None if self.book_ms is None else round((now_ms - self.book_ms) / 1000.0, 2),
                "stale": self.book_ms is None or (now_ms - self.book_ms) / 1000.0 > STALE_S["polymarket_book"],
            }
        kal = None
        if self.kalshi is not None:
            kal = {
                **self.kalshi,
                "event": (self.kalshi_ids or {}).get("game"),
                "recv_ms": self.kalshi_ms,
                "age_s": None if self.kalshi_ms is None else round((now_ms - self.kalshi_ms) / 1000.0, 2),
                "stale": self.kalshi_ms is None or (now_ms - self.kalshi_ms) / 1000.0 > STALE_S["kalshi"],
            }
        return {
            "key": self.key,
            "day": self.day,
            "home": self.home,
            "away": self.away,
            "kickoff": self.kickoff.isoformat(),
            "server_ms": now_ms,
            **computed,
            "baseline": None
            if self.baseline is None
            else {
                k: self.baseline.get(k)
                for k in ("h2h_source", "totals_source", "h2h", "p_over_2_5", "xg_h", "xg_a", "k")
            },
            "sources": {k: src(s) for k, s in self.sources.items()},
            "markets": {"polymarket": poly, "kalshi": kal},
            "paper": True,
            "paper_note": "Not a bet: the in-play gate has not passed. The exchanges' prices are shown as they are.",
        }

    def history_line(self, payload: dict) -> tuple[tuple, dict]:
        st = payload.get("state") or {}
        sig = (tuple(st.get("score") or ()), st.get("period"), tuple(st.get("red") or ()), payload.get("fair_status"))
        line = {
            "ms": payload["server_ms"],
            "score": st.get("score"),
            "period": st.get("period"),
            "minute": st.get("minute"),
            "added": st.get("added"),
            "sec": st.get("seconds_into_minute"),
            "red": st.get("red"),
            "status": payload.get("fair_status"),
            "jump": round(self.market_jump(payload["server_ms"]), 4),
            "src": {
                k: [v.get("score"), v.get("score_changed_ms"), v.get("minute"), v.get("period")]
                for k, v in (payload.get("sources") or {}).items()
            },
            "fair": (payload.get("fair") or {}).get("1x2"),
            "fair_totals": (payload.get("fair") or {}).get("totals"),
            "poly": (payload["markets"].get("polymarket") or {}).get("1x2"),
            "kalshi": (payload["markets"].get("kalshi") or {}).get("1x2"),
            "kalshi_totals": (payload["markets"].get("kalshi") or {}).get("totals"),
        }
        return sig, line

    def write(self, now_ms: int, prof: dict | None, *, force: bool = False) -> dict | None:
        """Write the state file when something moved (at most every
        WRITE_MIN_MS) or a second has passed; append a history line."""
        due = now_ms - self.last_compute_ms >= RECOMPUTE_EVERY_S * 1000
        if not (force or due or (self.dirty and now_ms - self.last_write_ms >= WRITE_MIN_MS)):
            return None
        if self.before_kickoff(now_ms):
            p = self.poly_1x2()
            if len(p) == 3:
                self.prekick_poly = p
            if self.kalshi and len(self.kalshi.get("1x2") or {}) == 3:
                self.prekick_kalshi = self.kalshi
        computed = self.compute(now_ms, prof)
        payload = self.payload(now_ms, computed)
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_json(STATE_DIR / f"{self.key}.json", payload, indent=None)
        self.last_write_ms = now_ms
        self.dirty = False
        sig, line = self.history_line(payload)
        if sig != self.last_history_sig or now_ms - self.last_history_ms >= HISTORY_EVERY_S * 1000:
            day_dir = HISTORY_DIR / self.day
            day_dir.mkdir(parents=True, exist_ok=True)
            with open(day_dir / f"{self.key}.jsonl", "a") as f:
                f.write(json.dumps(line, separators=(",", ":")) + "\n")
            self.last_history_ms = now_ms
            self.last_history_sig = sig
        return payload


# ------------------------------------------------------------ baselines ----
def baseline_for(day: str, home: str, away: str, poly_1x2: dict, kalshi: dict | None) -> tuple[dict | None, str]:
    """The pre-match inputs of the exact engine for a fixture.

    First the in-play engine's own chain (``inplay.baseline_for_entry`` on the
    live loop's matchday entry: the pre-match bookmaker prices, else the
    closing snapshot on disk), the baseline the in-play backtest scores. With
    none, the exchanges' own pre-kickoff price (a mid of a live order book
    before the whistle: Polymarket's 1X2, Kalshi's for whatever Polymarket
    lacks, Kalshi's Over 2.5), named as such. Returns (baseline, why none)."""
    from scripts.betting import inplay
    from scripts.data.live_monitor import load_matchday
    from scripts.models import goal_process as gp

    md = load_matchday(day)
    for mk, entry in (md.get("matches") or {}).items():
        eh = normalize_team(entry.get("home_team") or mk.split(" vs ")[0])
        ea = normalize_team(entry.get("away_team") or (mk.split(" vs ")[1] if " vs " in mk else ""))
        if (eh, ea) != (normalize_team(home), normalize_team(away)):
            continue
        base = inplay.baseline_for_entry(dict(entry), mk=mk)
        if base:
            return base, ""
    probs = {}
    for k in ("home", "draw", "away"):
        m = mid(poly_1x2.get(k)) if poly_1x2 else None
        if m is None and kalshi:
            m = mid((kalshi.get("1x2") or {}).get(k))
        if m is None:
            return None, "no pre-match price: no bookmaker line on file and no exchange book before kickoff"
        probs[k] = m
    s = sum(probs.values())
    h2h = {k: v / s for k, v in probs.items()}
    p_over = mid(((kalshi or {}).get("totals") or {}).get("2.5"))
    base = gp.market_profile(h2h, p_over)
    base.update(
        {
            "baseline": "market",
            "h2h_source": "exchange_mid_before_kickoff",
            "totals_source": "kalshi_mid_before_kickoff" if p_over is not None else "none (league average)",
            "p_over_2_5": None if p_over is None else round(p_over, 4),
            "h2h": {k: round(v, 4) for k, v in h2h.items()},
        }
    )
    return base, ""


# --------------------------------------------------------------- engine ----
def _get_json(url: str, timeout: float = 6.0) -> dict | list:
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "seriea-pipeline/live"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https hosts
        body = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            import gzip

            body = gzip.decompress(body)
    return json.loads(body)


def _ms() -> int:
    return int(time.time() * 1000)


class LiveEngine:
    """The feeds and the per-match engines, on an asyncio loop in a thread of
    its own. ``start()`` / ``stop()`` are called by the live loop as it arms
    and stops; both return at once."""

    def __init__(self, fetch=_get_json) -> None:
        self.fetch = fetch
        self.matches: dict[str, MatchEngine] = {}
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop = asyncio.Event()
        self._prof: dict | None = None
        self._resubscribe = asyncio.Event()
        self.errors: dict[str, str] = {}
        self.dropped: set[str] = set()  # matches done with in this run (finished): not followed again

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._thread = threading.Thread(target=self._run, name="live-engine", daemon=True)
        self._thread.start()
        log.info("Live engine started")

    def stop(self) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._thread = None
        self.matches.clear()  # a restart follows the matches on the pitch then, never the ones of the last window
        log.info("Live engine stopped")

    def control(self, active: bool) -> None:
        """The live loop's one call: running while it is armed."""
        if active and not self.running:
            self.start()
        elif not active and self.running:
            self.stop()

    # ---- the loop ----
    def _run(self) -> None:
        from scripts.models import goal_process as gp

        self._prof = gp.load_profile()
        try:
            asyncio.run(self._main())
        except Exception:  # noqa: BLE001 - the engine must never take the live loop with it
            log.exception("Live engine crashed")

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        self._resubscribe = asyncio.Event()
        tasks = [
            asyncio.create_task(self._guard("espn", self._espn_loop)),
            asyncio.create_task(self._guard("polymarket_sports", self._sports_loop)),
            asyncio.create_task(self._guard("polymarket_book", self._book_loop)),
            asyncio.create_task(self._guard("kalshi", self._kalshi_loop)),
            asyncio.create_task(self._guard("discovery", self._discover_loop)),
            asyncio.create_task(self._guard("writer", self._writer_loop)),
        ]
        await self._stop.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _guard(self, name: str, fn) -> None:
        """Run a feed for ever: an error is logged once per kind and the feed
        is started again after a short wait."""
        while not self._stop.is_set():
            try:
                await fn()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                msg = f"{type(e).__name__}: {e}"
                if self.errors.get(name) != msg:
                    log.warning("live engine %s: %s", name, msg)
                self.errors[name] = msg
                await asyncio.sleep(2.0)

    def _note_error(self, name: str, e: Exception) -> None:
        msg = f"{type(e).__name__}: {e}"
        if self.errors.get(name) != msg:
            log.warning("live engine %s: %s", name, msg)
        self.errors[name] = msg

    async def _espn_loop(self) -> None:
        while True:
            t0 = time.monotonic()
            payload = await asyncio.to_thread(self.fetch, ESPN_SCOREBOARD)
            now = _ms()
            self.errors.pop("espn", None)
            for row in parse_espn_scoreboard(payload if isinstance(payload, dict) else {}):
                me = self._match_for(row, now)
                if me is None:
                    continue
                if me.sources["espn"].update(now, row["score"], row["period"], row["minute"], row["added"], row["red"]):
                    me.dirty = True
            await asyncio.sleep(max(0.0, ESPN_EVERY_S - (time.monotonic() - t0)))

    def _match_for(self, row: dict, now_ms: int) -> MatchEngine | None:
        """The engine of an ESPN row: a match in play, or one kicking off
        inside 10 minutes (its exchange books are looked up and its baseline
        taken before the whistle)."""
        try:
            ko = datetime.fromisoformat(str(row["kickoff"]).replace("Z", "+00:00"))
        except ValueError:
            return None
        day = ko.strftime("%Y-%m-%d")
        key = live_key(day, row["home"], row["away"])
        me = self.matches.get(key)
        if me is not None:
            return me
        if key in self.dropped:
            return None
        starts_in = (ko - datetime.now(UTC)).total_seconds()
        if row["period"] in ("1H", "HT", "2H") or 0 <= starts_in <= 600:
            me = MatchEngine(day, row["home"], row["away"], ko)
            self.matches[key] = me
            log.info("Live engine follows %s v %s (%s)", me.home, me.away, day)
            return me
        return None

    async def _sports_loop(self) -> None:
        import websockets

        async with websockets.connect(POLY_SPORTS_WS, open_timeout=10, ping_interval=20) as ws:
            self.errors.pop("polymarket_sports", None)
            async for raw in ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", "replace")
                if raw.strip().lower() == "ping":
                    await ws.send("pong")
                    continue
                msg = parse_poly_sports(raw)
                if msg is None:
                    continue
                now = _ms()
                for me in self.matches.values():
                    if (me.poly and me.poly.get("game_id") == msg["game_id"]) or (
                        (me.home, me.away) == (msg["home"], msg["away"])
                    ):
                        if me.sources["polymarket_sports"].update(
                            now, msg["score"], msg["period"], msg["minute"], 0, None
                        ):
                            me.dirty = True

    def _tokens(self) -> dict[str, MatchEngine]:
        out = {}
        for me in self.matches.values():
            if not me.poly:
                continue
            for k in ("home", "draw", "away"):
                out[me.poly["tokens"][k]] = me
            for tok in me.poly.get("totals", {}).values():
                out[tok] = me
        return out

    async def _book_loop(self) -> None:
        import websockets

        while True:
            owners = self._tokens()
            if not owners:
                self._resubscribe.clear()
                await self._resubscribe.wait()
                continue
            self._resubscribe.clear()
            async with websockets.connect(POLY_MARKET_WS, open_timeout=10, ping_interval=20, max_size=2**23) as ws:
                await ws.send(json.dumps({"assets_ids": list(owners), "type": "market"}))
                self.errors.pop("polymarket_book", None)
                while not self._resubscribe.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    except TimeoutError:
                        continue
                    now = _ms()
                    try:
                        msgs = json.loads(raw)
                    except ValueError:
                        continue
                    for m in msgs if isinstance(msgs, list) else [msgs]:
                        self._apply_book(m, owners, now)

    def _apply_book(self, m: dict, owners: dict[str, MatchEngine], now: int) -> None:
        et = m.get("event_type")
        touched: dict[str, MatchEngine] = {}
        if et == "book":
            tok = str(m.get("asset_id"))
            me = owners.get(tok)
            if me is not None:
                me.books.setdefault(tok, Book()).set_book(m)
                touched[me.key] = me
        elif et == "price_change":
            for ch in m.get("price_changes") or []:
                tok = str(ch.get("asset_id"))
                me = owners.get(tok)
                if me is not None:
                    me.books.setdefault(tok, Book()).change(ch, m.get("timestamp"))
                    touched[me.key] = me
        for me in touched.values():
            me.note_book(now)

    async def _kalshi_loop(self) -> None:
        while True:
            t0 = time.monotonic()
            for me in list(self.matches.values()):
                if not me.kalshi_ids:
                    continue
                try:
                    markets: list[dict] = []
                    for ev in (me.kalshi_ids["game"], me.kalshi_ids["totals"]):
                        d = await asyncio.to_thread(self.fetch, f"{KALSHI}/markets?event_ticker={ev}&limit=50")
                        markets.extend((d or {}).get("markets") or [])
                except Exception as e:  # noqa: BLE001 - one match's failure must not stop the others
                    self._note_error(f"kalshi:{me.key}", e)
                    continue
                me.kalshi = parse_kalshi_markets(markets, me.home, me.away)
                me.kalshi_ms = _ms()
                me.dirty = True
                self.errors.pop(f"kalshi:{me.key}", None)
                self.errors.pop("kalshi", None)
            await asyncio.sleep(max(0.2, KALSHI_EVERY_S - (time.monotonic() - t0)))

    async def _discover_loop(self) -> None:
        while True:
            pending = [me for me in self.matches.values() if not me.poly or not me.kalshi_ids or me.baseline is None]
            if pending:
                await self._discover(pending)
            await asyncio.sleep(DISCOVER_EVERY_S if not pending else 15.0)

    async def _discover(self, pending: list[MatchEngine]) -> None:
        day_min = min(me.kickoff for me in pending) - timedelta(hours=4)
        if any(not me.poly for me in pending):
            try:
                events = await asyncio.to_thread(
                self.fetch,
                    f"{POLY_GAMMA}/events?tag_slug={POLY_LEAGUE}&closed=false&limit=50&order=startTime"
                    f"&ascending=true&start_time_min={day_min.strftime('%Y-%m-%dT%H:%M:%SZ')}",
                )
            except Exception as e:  # noqa: BLE001 - Kalshi and the baseline are still looked for
                self._note_error("discovery:polymarket", e)
                events = []
            for me in pending:
                if not me.poly:
                    me.poly = find_poly_events(events if isinstance(events, list) else [], me.home, me.away, me.kickoff)
                    if me.poly:
                        log.info("Live engine: %s on Polymarket as %s", me.key, me.poly["event"])
                        self._resubscribe.set()
        if any(not me.kalshi_ids for me in pending):
            try:
                d = await asyncio.to_thread(
                    self.fetch,
                    f"{KALSHI}/events?series_ticker={KALSHI_GAME_SERIES}&status=open&with_nested_markets=true&limit=200",
                )
            except Exception as e:  # noqa: BLE001
                self._note_error("discovery:kalshi", e)
                d = {}
            for me in pending:
                if not me.kalshi_ids:
                    me.kalshi_ids = find_kalshi_event((d or {}).get("events") or [], me.home, me.away, me.kickoff)
                    if me.kalshi_ids:
                        log.info("Live engine: %s on Kalshi as %s", me.key, me.kalshi_ids["game"])
        for me in pending:
            if me.baseline is not None:
                continue
            # the exchanges' books are a baseline only as they stood BEFORE the whistle
            p1x2, kal = me.prekick_poly, me.prekick_kalshi
            try:
                base, why = await asyncio.to_thread(baseline_for, me.day, me.home, me.away, p1x2, kal)
            except Exception as e:  # noqa: BLE001
                self._note_error(f"baseline:{me.key}", e)
                continue
            me.baseline, me.baseline_note = base, why or me.baseline_note
            if base:
                log.info("Live engine: %s baseline from %s", me.key, base.get("h2h_source"))
            me.dirty = True

    async def _writer_loop(self) -> None:
        while True:
            now = _ms()
            for me in list(self.matches.values()):
                if me.finished(now):
                    try:
                        me.write(now, self._prof, force=True)  # the last state on file says why it stopped
                    except Exception:  # noqa: BLE001
                        log.exception("live engine could not write %s", me.key)
                    self.matches.pop(me.key, None)
                    self.dropped.add(me.key)
                    log.info("Live engine done with %s", me.key)
                    self._resubscribe.set()
                    continue
                try:
                    me.write(now, self._prof)
                except Exception as e:  # noqa: BLE001 - one match must not stop the others
                    msg = f"{type(e).__name__}: {e}"
                    if self.errors.get(f"write:{me.key}") != msg:
                        log.exception("live engine could not write %s", me.key)
                    self.errors[f"write:{me.key}"] = msg
            await asyncio.sleep(0.05)
