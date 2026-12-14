"""The live Telegram cards of a match: what is announced, and that it is announced once.

``live_monitor._send_live_event_notifications`` hands every look at ESPN's
feed (the fast tick, about every 5 s, and the slow poll) to ``announce``. It
sends:

* a goal as a picture (``scripts.pipeline.match_cards``) with a caption: the
  score after that goal, the minute as the feed writes it, how it was scored
  and who made it, in the words of ``espn_record.shot_wording`` (the reader of
  the shot table), and the scorer's cut-out when Lega Serie A has one;
* a red card, the fourth official's added time, a penalty given / saved /
  missed / taken back: one short text line each;
* a goal ruled out by the video referee: the earlier card is corrected in
  place and one line says the score as it stands;
* the half-time picture. The full-time picture is drawn here too
  (``full_time_extras``) and sent by ``poll_once`` on its own latch.

**Once.** Everything announced (and everything seen and deliberately not
announced) is kept per match in ``data/pipeline/live_cards_sent.json``, written
right after each send: a goal is keyed by ESPN's own event id, with the message
id Telegram gave its card (what a later correction edits). The live loop ends
itself for new code and is restarted by launchd mid-match; the file is why the
first look after that sends nothing again. A match seen for the first time with
events already old (the loop armed late, the file lost) announces only what
happened in the last ``FIRST_SIGHT_OLD_MIN`` minutes, and nothing the matchday
file already held. After that first sight this file answers alone, and one
process announces at a time (``one_at_a_time``): a look that could not have
its turn says its events at the next.

A card is never held back for its picture: the player's picture and a crest
have a budget of a few seconds, and a card that cannot be drawn goes as text.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import time
import unicodedata
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from config.settings import DATA_DIR, atomic_write_json, unique_tmp_path
from config.team_names import normalize_team

log = logging.getLogger(__name__)

SENT_STATE_FILE = DATA_DIR / "pipeline" / "live_cards_sent.json"
CREST_DIR = DATA_DIR / "external" / "espn" / "crests"
CREST_HOSTS = ("a.espncdn.com",)

STATE_KEEP_DAYS = 4
FIRST_SIGHT_OLD_MIN = 10
PHOTO_BUDGET_S = 3.0
CREST_BUDGET_S = 2.0
MAX_CREST_BYTES = 2_000_000
# A crest that could not be fetched is not asked for again for this long: with
# the image host down, every card of the evening would wait for both crests.
CREST_RETRY_S = 600
# A goal the feed no longer lists, with the scoreboard a goal short, for this
# long: ruled out (the feed edits its events; one look is not enough). A goal
# struck that way is believed back on the same evidence the other way round.
GONE_FOR_S = 20
# How long a look waits for another process that is sending cards. Past it the
# look is left to the next one (the fast tick, a few seconds on): a card a
# little later, never twice.
LOCK_WAIT_S = 4.0
# On the matchday's own entry: the goals and red cards a look was the first
# to hold and had no chance to announce (see ``announce``).
OWED = "_cards_owed"
# The overturned line carries the goal's own minute; the goal it rules out was
# announced at most this far from it.
CANCEL_BEFORE_MIN, CANCEL_AFTER_MIN = 3, 1
# A penalty's outcome follows its award within this many minutes.
PENALTY_OUTCOME_WITHIN_MIN = 6
PHOTO_LEAGUES = ("serie_a", "")

_CLOCK_RE = re.compile(r"(\d+)'(?:\+(\d+)')?")
Money = Callable[[int, int, int | None], tuple[dict[str, Any] | None, bool]]
# (match, event) pairs this process has said are on file under another id
_SAME_SAID: set[tuple[str, str]] = set()


# ---------------------------------------------------------------------------
# The sent-state file
# ---------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(UTC)


def _load() -> dict[str, Any]:
    """The state on file. A file that is there and cannot be read is set aside
    under another name and said in the log: starting from nothing may announce
    again what happened in the last minutes, never a whole match."""
    if not SENT_STATE_FILE.exists():
        return {"matches": {}}
    try:
        data = json.loads(SENT_STATE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("matches"), dict):
            raise ValueError("not a state of matches")
    except (OSError, ValueError) as exc:
        aside = SENT_STATE_FILE.with_name(SENT_STATE_FILE.stem + ".unreadable.json")
        log.error("%s cannot be read (%s): kept as %s, starting again", SENT_STATE_FILE.name, exc, aside.name)
        try:
            if aside.exists():
                # the first copy set aside is the one that says what went wrong
                SENT_STATE_FILE.unlink()
            else:
                SENT_STATE_FILE.replace(aside)
        except OSError as move_error:
            log.error("and it could not be set aside: %s", move_error)
        return {"matches": {}}
    return data


def _save(state: dict[str, Any], now: datetime) -> None:
    cutoff = (now - timedelta(days=STATE_KEEP_DAYS)).isoformat()
    state["matches"] = {k: m for k, m in state["matches"].items() if str(m.get("first_seen") or "") >= cutoff}
    state["updated_at"] = now.isoformat()
    atomic_write_json(SENT_STATE_FILE, state)


@contextlib.contextmanager
def one_at_a_time(wait_s: float | None = None) -> Iterator[bool]:
    """One process announces at a time. Yields whether it is this caller's turn.

    The live loop is not the only caller: the dashboard's "poll now" runs the
    same poll in the web process. Both read the state, both found a goal
    nobody had been told, both sent its card, and the later write dropped the
    other's records. The second caller waits here, then reads a state that
    holds what the first one sent.

    It waits ``LOCK_WAIT_S`` and no longer: the turn is held while cards are
    sent, and with Telegram not answering one card is a minute of retries. A
    caller that is not given the turn sends nothing at this look and writes
    nothing down, so the next look still finds everything to say (what was
    announced is the state file's to answer, not the matchday's). A lock that
    cannot be made at all is said and the cards go out without it: twice is
    the cheaper failure.
    """
    import fcntl

    handle = None
    turn = True
    try:
        lock_path = SENT_STATE_FILE.with_name(".live_cards.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(lock_path, "w")  # noqa: SIM115 - held for the whole block, closed below
        give_up = time.monotonic() + (LOCK_WAIT_S if wait_s is None else wait_s)
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= give_up:
                    turn = False
                    break
                time.sleep(0.05)
    except OSError as exc:
        log.error("the live cards' lock could not be taken (%s): announcing without it", exc)
    try:
        yield turn
    finally:
        if handle is not None:
            if turn:
                with contextlib.suppress(OSError):
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


def _fixture_day(entry: dict[str, Any], now: datetime) -> str:
    return str(entry.get("commence_time") or "")[:10] or now.strftime("%Y-%m-%d")


def _state_key(match_key: str, entry: dict[str, Any], now: datetime) -> str:
    """The clubs AND the day: the same two clubs meet again next season."""
    return f"{match_key}|{_fixture_day(entry, now)}"


# ---------------------------------------------------------------------------
# Reading the feed's events
# ---------------------------------------------------------------------------


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c)).lower().strip()


def _same_event(event: dict[str, Any]) -> str:
    """An event by what happened: its kind (a caution and a sending-off are
    two), the minute WITH its added time, and the man. It tells an event the
    feed gave a new id from a second event: two goals of one man in one
    stoppage period, or his second yellow and the sending-off it brings, share
    a minute ("90'") and a name and nothing else. The first version asked for
    the minute and the man alone, and the second of the two was never sent."""
    kind = str(event.get("type") or "")
    if kind == "card":
        kind = f"card-{event.get('card_type') or ''}"
    minute, added = int(event.get("minute") or 0), int(event.get("added_time") or 0)
    return f"{kind}@{minute}+{added}:{_fold(str(event.get('player') or event.get('player_out') or ''))}"


def _event_key(event: dict[str, Any]) -> str:
    """ESPN's own id when the event has one: a goal whose minute or scorer the
    feed corrects later is still the same goal."""
    return f"{event.get('type', '')}:{event['id']}" if event.get("id") else _same_event(event)


def _minute_of(clock: Any) -> int | None:
    text = str(clock or "")
    if text == "HT":
        return 45
    found = _CLOCK_RE.search(text)
    return int(found.group(1)) + int(found.group(2) or 0) if found else None


def _clock_mark(clock: Any) -> int | None:
    """The feed's clock as a number that only grows while a match is played
    ("45'+2'" < "HT" < "46'"); None for a clock that is not one."""
    text = str(clock or "")
    if text == "HT":
        return 45 * 100 + 99
    found = _CLOCK_RE.search(text)
    return int(found.group(1)) * 100 + min(int(found.group(2) or 0), 98) if found else None


def _in_second_half(clock: Any) -> bool:
    """Does the feed's clock say the second half has begun? ("45'+3'" is the
    first half's stoppage time; "HT" is the interval.)"""
    found = _CLOCK_RE.search(str(clock or ""))
    return found is not None and int(found.group(1)) > 45


def _clock_of(event: dict[str, Any]) -> str:
    """The minute as the feed writes it ("90'+3'"), rebuilt only for an event
    that came without it."""
    if event.get("clock"):
        return str(event["clock"])
    minute, added = int(event.get("minute") or 0), int(event.get("added_time") or 0)
    return f"{minute}'+{added}'" if added else f"{minute}'"


def _chronological(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Oldest first. The feed's list is newest first; a list in another order
    is put right by the minute, and two events of one minute keep the feed's
    own order."""
    return sorted(reversed(events), key=lambda e: (int(e.get("minute") or 0), int(e.get("added_time") or 0)))


def _credits_home(goal: dict[str, Any]) -> bool | None:
    """Which side a goal counts for (an own goal: the other one); None when
    the feed does not say whose it was."""
    if goal.get("is_home") is None:
        return None
    return bool(goal["is_home"]) != (goal.get("goal_type") == "ownGoal")


def _scores_after(goals: list[dict[str, Any]], ruled_out: set[str]) -> list[tuple[int, int]]:
    """The score after each goal of a chronological list; a goal ruled out
    moves nothing."""
    home = away = 0
    out = []
    for goal in goals:
        credited = _credits_home(goal)
        if credited is not None and _event_key(goal) not in ruled_out:
            home, away = home + int(credited), away + int(not credited)
        out.append((home, away))
    return out


# ---------------------------------------------------------------------------
# The goal in words
# ---------------------------------------------------------------------------

_BODY_WORDS = {"head": "Header", "right-foot": "Right-footed shot", "left-foot": "Left-footed shot", "other": "Shot"}
_AFTER = {"corner": " after a corner", "set-piece": " after a set piece", "fast-break": " on a fast break"}


def goal_wording(event: dict[str, Any]) -> dict[str, str]:
    """{"how", "assist"} for a goal event, from the feed's own sentence.

    The sentence is read by ``espn_record.shot_wording``, the reader the shot
    table is built with: a second parser here would be a second set of rules
    for the same words. With no sentence both are "" and the card says less.
    """
    from scripts.data import espn_record

    if event.get("goal_type") == "ownGoal":
        return {"how": "Own goal", "assist": ""}
    text, play_type = str(event.get("text") or ""), str(event.get("play_type") or "")
    if not text:
        return {
            "how": "Penalty" if event.get("goal_type") == "penalty" else "",
            "assist": str(event.get("assist") or ""),
        }
    wording = espn_record.shot_wording(text, play_type)
    body, situation, zone = wording["body_part"], wording["situation"], wording["zone"]
    if situation == "penalty" or event.get("goal_type") == "penalty":
        how = "Penalty"
    elif situation == "free-kick":
        how = {"right-foot": "Right-footed free kick", "left-foot": "Left-footed free kick"}.get(body, "Free kick")
    else:
        how = _BODY_WORDS.get(body, "Shot")
        if "volley" in play_type.lower() and body != "head":
            how = how.replace("shot", "volley").replace("Shot", "Volley")
        if zone:
            how += " from " + zone.replace("six yard box", "six-yard box")
        how += _AFTER.get(situation, "")
    assist = str(event.get("assist") or wording["assist"] or "")
    if assist:
        kind = (
            "cross"
            if wording["from_cross"]
            else "through ball"
            if wording["from_through_ball"]
            else "headed pass"
            if wording["from_headed_pass"]
            else ""
        )
        assist = f"{assist} ({kind})" if kind else assist
    return {"how": how, "assist": assist}


def _goals_by_side(events: list[dict[str, Any]], ruled_out: set[str] | None) -> dict[str, list[tuple[str, str]]]:
    """Each standing goal under the side it counts for, oldest first: (who,
    when), "when" as the feed writes it with an own goal or a penalty marked."""
    out: dict[str, list[tuple[str, str]]] = {"home": [], "away": []}
    for goal in _chronological([e for e in events if e.get("type") == "goal"]):
        credited = _credits_home(goal)
        if credited is None or _event_key(goal) in (ruled_out or set()):
            continue
        mark = {"ownGoal": " (OG)", "penalty": " (pen)"}.get(str(goal.get("goal_type")), "")
        out["home" if credited else "away"].append((str(goal.get("player") or "Goal"), f"{_clock_of(goal)}{mark}"))
    return out


def scorers_by_side(events: list[dict[str, Any]], ruled_out: set[str] | None = None) -> dict[str, list[str]]:
    """{"home": ["Kean 12', 45'+2' (pen)", "Gosens 60'"], "away": [...]}: one
    line a scorer, in the order of his first goal, under the side his goals
    count for; an own goal marked, a goal ruled out left out."""
    out: dict[str, list[str]] = {"home": [], "away": []}
    for side, goals in _goals_by_side(events, ruled_out).items():
        times: dict[str, list[str]] = {}
        for who, when in goals:
            times.setdefault(who, []).append(when)
        out[side] = [f"{who} {', '.join(whens)}" for who, whens in times.items()]
    return out


def scorers_under(
    events: list[dict[str, Any]], ruled_out: set[str] | None, score: tuple[int, int] | list[int]
) -> dict[str, list[str]]:
    """The scorers under a score, or nobody: a list that does not add up to
    the number above it (a goal the feed never named) is not shown."""
    goals = _goals_by_side(events, ruled_out)
    if len(goals["home"]) != int(score[0]) or len(goals["away"]) != int(score[1]):
        return {"home": [], "away": []}
    return scorers_by_side(events, ruled_out)


_STAT_ROWS = (
    ("Shots", "shots", False),
    ("On target", "shots_on_target", False),
    ("Possession", "possession", True),
    ("Corners", "corners", False),
    ("Fouls", "fouls", False),
    ("Yellow cards", "yellow_cards", False),
)


def stat_rows(stats: dict[str, Any] | None) -> list[tuple[str, str, str]]:
    """(label, home, away) for the stats the feed gave BOTH sides. One it did
    not give is not a row: never a 0 nobody counted. Red cards only when there
    was one."""

    def shown(value: Any, percent: bool) -> str:
        number = float(value)
        return f"{round(number)}%" if percent else (str(int(number)) if number == int(number) else f"{number:.1f}")

    rows: list[tuple[str, str, str]] = []
    for label, key, percent in _STAT_ROWS:
        pair = (stats or {}).get(key) or {}
        home, away = pair.get("home"), pair.get("away")
        if isinstance(home, int | float) and isinstance(away, int | float):
            rows.append((label, shown(home, percent), shown(away, percent)))
    reds = (stats or {}).get("red_cards") or {}
    if all(isinstance(reds.get(s), int | float) for s in ("home", "away")) and (reds["home"] or reds["away"]):
        rows.append(("Red cards", shown(reds["home"], False), shown(reds["away"], False)))
    return rows


# ---------------------------------------------------------------------------
# Pictures: crests, kit colours, the scorer
# ---------------------------------------------------------------------------


_crest_failed: dict[str, float] = {}


def fetch_crest(url: str, budget_s: float = CREST_BUDGET_S) -> bytes | None:
    """A crest from ESPN's own image host, or None. The address comes from a
    feed: only https on the hosts in ``CREST_HOSTS`` is asked."""
    from urllib.parse import urlsplit

    from scraper.lega_seriea import read_within

    parts = urlsplit(url or "")
    if parts.scheme != "https" or parts.hostname not in CREST_HOSTS:
        return None
    started = time.monotonic()
    try:
        with requests.get(url, timeout=budget_s, stream=True) as resp:
            if resp.status_code != 200:
                return None
            # the budget is the whole download, not each read of the socket
            body = read_within(resp, MAX_CREST_BYTES, lambda: budget_s - (time.monotonic() - started))
    except (requests.RequestException, OSError) as exc:
        log.info("no crest from %s: %s", parts.hostname, type(exc).__name__)
        return None
    return body or None


def crest_bytes(team_id: str, url: str) -> bytes | None:
    """A club's crest: the copy on disk, else fetched once and kept."""
    if not team_id.isdigit():
        return None
    path = CREST_DIR / f"{team_id}.png"
    if path.exists():
        return path.read_bytes()
    failed = _crest_failed.get(team_id)
    if not url or (failed is not None and time.monotonic() - failed < CREST_RETRY_S):
        return None
    body = fetch_crest(url)
    if body:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = unique_tmp_path(path)
        tmp.write_bytes(body)
        tmp.replace(path)
        _crest_failed.pop(team_id, None)
    else:
        _crest_failed[team_id] = time.monotonic()
    return body


def _club_art(name: str, team: dict[str, Any]) -> dict[str, str]:
    """A club's ESPN id, crest address and kit colour: the dashboard's own
    reader first (``web.crests``, the club calendars on file), else what the
    live feed's header says."""
    art: dict[str, Any] = {}
    try:
        from web import crests

        art = crests.club_art().get(normalize_team(name)) or {}
    except Exception:  # noqa: BLE001 - decoration: the feed's header answers instead
        log.warning("club art could not be read for %s", name, exc_info=True)
    return {
        "id": str(art.get("espn_id") or team.get("id") or ""),
        "crest": str(art.get("crest") or team.get("logo") or ""),
        "color": str(art.get("color") or team.get("color") or ""),
    }


def _clubs(entry: dict[str, Any], match_key: str, teams: dict[str, Any]) -> tuple[Any, Any]:
    from scripts.pipeline import match_cards

    home, _, away = match_key.partition(" vs ")
    out = []
    for side, fallback in (("home", home), ("away", away)):
        name = str(entry.get(f"{side}_team") or fallback).strip()
        art = _club_art(name, teams.get(side) or {})
        out.append(
            match_cards.Club(
                name=normalize_team(name) or name, color=art["color"], crest=crest_bytes(art["id"], art["crest"])
            )
        )
    return out[0], out[1]


def _render(card: Any) -> bytes | None:
    """The picture, or None when it cannot be drawn: the text card goes then."""
    try:
        from scripts.pipeline import match_cards

        return match_cards.render(card)
    except Exception:  # noqa: BLE001 - an alert is never lost to its picture
        log.exception("a live card could not be drawn: sending it as text")
        return None


def _scorer_photo(
    match_key: str, entry: dict[str, Any], goal: dict[str, Any], league: str, now: datetime
) -> bytes | None:
    if league not in PHOTO_LEAGUES or goal.get("goal_type") == "ownGoal" or goal.get("is_home") is None:
        return None  # nobody celebrates an own goal
    try:
        from scraper import lega_seriea

        home, _, away = match_key.partition(" vs ")
        return lega_seriea.player_photo(
            str(entry.get("home_team") or home),
            str(entry.get("away_team") or away),
            _fixture_day(entry, now),
            "home" if goal["is_home"] else "away",
            str(goal.get("shirt") or ""),
            str(goal.get("player") or ""),
            budget_s=PHOTO_BUDGET_S,
        )
    except Exception:  # noqa: BLE001 - the card goes without the picture
        log.exception("the scorer's picture could not be read")
        return None


def goal_picture(
    match_key: str,
    entry: dict[str, Any],
    goal: dict[str, Any],
    score: tuple[int, int],
    wording: dict[str, str],
    teams: dict[str, Any],
    league: str,
    now: datetime,
) -> bytes | None:
    try:
        from scripts.pipeline import match_cards

        home, away = _clubs(entry, match_key, teams)
        credited = _credits_home(goal)
        card = match_cards.GoalCard(
            home=home,
            away=away,
            home_score=score[0],
            away_score=score[1],
            scoring_side="home" if credited else "away",
            minute=_clock_of(goal),
            scorer=str(goal.get("player") or ""),
            how=wording["how"],
            assist=wording["assist"],
            own_goal=goal.get("goal_type") == "ownGoal",
            photo=_scorer_photo(match_key, entry, goal, league, now),
        )
    except Exception:  # noqa: BLE001
        log.exception("the goal card of %s could not be put together: sending it as text", match_key)
        return None
    return _render(card)


def score_picture(
    kind: str,
    match_key: str,
    entry: dict[str, Any],
    score: tuple[int, int],
    scorers: dict[str, list[str]],
    stats: list[tuple[str, str, str]],
    teams: dict[str, Any],
) -> bytes | None:
    try:
        from scripts.pipeline import match_cards

        home, away = _clubs(entry, match_key, teams)
        card = match_cards.ScoreCard(
            kind=kind,
            home=home,
            away=away,
            home_score=score[0],
            away_score=score[1],
            home_scorers=tuple(scorers.get("home") or ()),
            away_scorers=tuple(scorers.get("away") or ()),
            stats=tuple(stats),
        )
    except Exception:  # noqa: BLE001
        log.exception("the %s card of %s could not be put together: sending it as text", kind, match_key)
        return None
    return _render(card)


def _prewarm(match_key: str, entry: dict[str, Any], teams: dict[str, Any], league: str, now: datetime) -> None:
    """At a match's first sight: both crests and the league's line-up on file,
    so a goal's own few seconds go to the scorer's picture."""
    try:
        _clubs(entry, match_key, teams)
        if league in PHOTO_LEAGUES:
            from scraper import lega_seriea

            home, _, away = match_key.partition(" vs ")
            lega_seriea.prewarm(
                str(entry.get("home_team") or home), str(entry.get("away_team") or away), _fixture_day(entry, now)
            )
    except Exception:  # noqa: BLE001 - a convenience; the cards work without it
        log.exception("the pictures of %s could not be made ready", match_key)


# ---------------------------------------------------------------------------
# Announcing
# ---------------------------------------------------------------------------


def _sent_fields(result: Any) -> dict[str, Any]:
    """What Telegram said of a send, for the state: the id a correction edits,
    and whether the chat took the card at all. The Mac's own banner is not
    counted: it shows whatever Telegram did, and a correction is a message in
    the chat (the first version counted it, so with Telegram down at the goal
    and back at the review the chat's first word of the goal was that it had
    been ruled out)."""
    result = result if isinstance(result, dict) else {}
    out: dict[str, Any] = {"delivered": bool(result.get("telegram"))}
    if result.get("telegram_message_id"):
        out["message_id"] = int(result["telegram_message_id"])
    if result.get("telegram_transport"):
        out["transport"] = str(result["telegram_transport"])
    return out


def _too_old(at: str, minute: int | None, clock_minute: int | None, over: bool, now: datetime, unknown: bool) -> bool:
    """At a match's first sight: did this happen too long ago to announce?
    By the feed's own time stamp, else by the match clock; ``unknown`` answers
    when neither says."""
    if over:
        return True
    if at:
        try:
            happened = datetime.fromisoformat(at.replace("Z", "+00:00"))
            if happened.tzinfo is None:
                happened = happened.replace(tzinfo=UTC)
            return (now - happened) > timedelta(minutes=FIRST_SIGHT_OLD_MIN)
        except ValueError:
            pass
    if minute is not None and clock_minute is not None:
        return minute <= clock_minute - FIRST_SIGHT_OLD_MIN
    return unknown


def _named_by(notice: dict[str, Any], player: Any, at_minute: int) -> bool:
    """Does an "overturned" line name this man at this minute? The line
    carries the goal's own minute; the feed's clock for it can run a little
    either way."""
    at = _minute_of(notice.get("clock"))
    return (
        at is not None
        and _fold(str(notice.get("player") or "")) == _fold(str(player or ""))
        and -CANCEL_AFTER_MIN <= at - at_minute <= CANCEL_BEFORE_MIN
    )


def _never_stood(unseen: list[dict[str, Any]], overturns: list[dict[str, Any]], a_goal_short: bool) -> set[str]:
    """The goals this look lists for the first time that a "goal overturned"
    line, also new at this look, rules out: they are never announced.

    By the play's own id, always. By the man and the minute only when the
    feed's scoreboard counts fewer goals than its list holds, and then the one
    goal nearest the line's minute (two as near = nobody). A line of an
    earlier look is not asked: the goal it ruled out was listed before the
    line or never, and a goal the same man scores a minute after his first
    was ruled out is a goal (the first version read it as the one the line
    named, and it was never announced).
    """
    out: set[str] = set()
    for notice in overturns:
        if notice.get("goal_id"):
            by_id = [g for g in unseen if str(g.get("id") or "") == str(notice["goal_id"])]
            if by_id:
                out.add(_event_key(by_id[0]))
                continue
        at = _minute_of(notice.get("clock"))
        if not a_goal_short or at is None:
            continue
        fits = sorted(
            (abs(at - (int(g.get("minute") or 0) + int(g.get("added_time") or 0))), _event_key(g))
            for g in unseen
            if _event_key(g) not in out
            and _named_by(notice, g.get("player"), int(g.get("minute") or 0) + int(g.get("added_time") or 0))
        )
        if fits and (len(fits) == 1 or fits[0][0] < fits[1][0]):
            out.add(fits[0][1])
    return out


def _goal_on_file_for(match: dict[str, Any], notice: dict[str, Any]) -> tuple[str, bool]:
    """(the key of the announced goal an "overturned" line rules out, whether
    the line named it by the play's own id). Without the id: the one standing
    goal of that player (or, when the feed names him otherwise, of that side)
    at that minute, which is a reading of the line, not what it says: the
    caller strikes such a goal only when the feed no longer lists and counts
    it. ("", False) when none or more than one fits."""
    events = match["events"]
    by_id = f"goal:{notice.get('goal_id')}"
    if notice.get("goal_id") and by_id in events:
        return (by_id, True) if not events[by_id].get("cancelled") else ("", True)
    at = _minute_of(notice.get("clock"))
    if at is None:
        return "", False
    near = [
        (key, record)
        for key, record in events.items()
        if record.get("kind") == "goal"
        and not record.get("cancelled")
        and -CANCEL_AFTER_MIN <= at - int(record.get("at_minute") or 0) <= CANCEL_BEFORE_MIN
    ]
    same_man = [
        key for key, record in near if _named_by(notice, record.get("player"), int(record.get("at_minute") or 0))
    ]
    if len(same_man) == 1:
        return same_man[0], False
    same_side = [key for key, record in near if notice.get("side") and record.get("credited") == notice["side"]]
    return (same_side[0], False) if not same_man and len(same_side) == 1 and len(near) == 1 else ("", False)


def announce(
    match_key: str,
    entry: dict[str, Any],
    old_events: list[dict[str, Any]],
    new_events: list[dict[str, Any]],
    *,
    feed: dict[str, Any] | None = None,
    money: Money | None = None,
    league: str = "",
    now: datetime | None = None,
) -> list[str]:
    """Announce what this look at the feed holds and nobody was told yet.

    ``old_events`` / ``new_events`` are the match's events before and after
    the look (the whole lists, newest first). ``feed`` is the payload of
    ``live_espn.fetch_live_data_for_match`` when the caller has it (notices,
    clubs, clock, the scoreboard's own score). ``money(home, away, minute)``
    answers (the bet context, whether live cards may be sent for this match):
    asked once, and only when there is something to announce.

    Returns the kinds announced, in order ("goal", "red_card", ...).

    A look that is not given its turn, or that fails, announced nothing, and
    by the next look its events are in the matchday file. That is all the same
    once the sent-state knows the match (``unseen`` asks nothing else). At a
    match's FIRST sight the matchday's own events are taken as said by whoever
    ran before, so the events this look was the first to hold are written on
    the entry (``OWED``) before anything can go wrong and taken off once a
    look has run to its end: the first look of a match refused the turn had
    its goal called "held before" at the second and never said.
    """
    _owe(entry, old_events, new_events)
    with one_at_a_time() as turn:
        if not turn:
            log.warning("another process is still sending cards: this look at %s is left to the next", match_key)
            return []
        said = _announce(match_key, entry, old_events, new_events, feed or {}, money, league, now or _now())
    entry.pop(OWED, None)
    return said


def _owe(entry: dict[str, Any], old_events: list[dict[str, Any]], new_events: list[dict[str, Any]]) -> None:
    """Write on the entry the goals and cards this look is the first to hold."""
    before = {_event_key(e) for e in old_events} | {_same_event(e) for e in old_events}
    fresh = {
        key
        for e in new_events
        if e.get("type") in ("goal", "card") and not {_event_key(e), _same_event(e)} & before
        for key in (_event_key(e), _same_event(e))
    }
    if fresh:
        entry[OWED] = sorted(fresh | {str(k) for k in entry.get(OWED) or []})


def _announce(
    match_key: str,
    entry: dict[str, Any],
    old_events: list[dict[str, Any]],
    new_events: list[dict[str, Any]],
    feed: dict[str, Any],
    money: Money | None,
    league: str,
    now: datetime,
) -> list[str]:
    from scripts.pipeline import notify as cards

    notices = [n for n in (feed.get("notices") or []) if isinstance(n, dict) and n.get("key")]
    teams = feed.get("teams") or entry.get("live_teams") or {}
    state = _load()
    key = _state_key(match_key, entry, now)
    first_sight = key not in state["matches"]
    match = state["matches"].setdefault(key, {"first_seen": now.isoformat(), "events": {}, "latches": {}})
    events = match["events"]
    home_name = str(entry.get("home_team") or match_key.partition(" vs ")[0]).strip()
    away_name = str(entry.get("away_team") or match_key.partition(" vs ")[2]).strip()
    clock = str(feed.get("clock") or entry.get("live_clock") or "")
    clock_minute = _minute_of(clock)
    over = feed.get("state") == "post" or entry.get("status") == "completed"
    announced: list[str] = []
    changed = first_sight

    # Is this copy of the feed older than one already read? An edge that
    # serves its cache hands out a copy from before a goal (a goal fewer in
    # the list and on the scoreboard: what a goal ruled out looks like) or
    # from before a ruling (the goal listed and counted again: what a goal
    # that stands after all looks like). Nothing is read off such a copy. It
    # is older when its clock is behind the highest one read, or, in the same
    # minute, when its commentary holds fewer lines (``live_espn.feed_position``;
    # the first version compared the minute alone, and a copy a few seconds
    # old is nearly always of the same minute). A later minute starts the
    # count again, so a feed that really dropped lines is doubted for the rest
    # of that minute and no longer.
    mark = _clock_mark(clock)
    position = feed.get("position") if isinstance(feed.get("position"), int) else None
    stale = False
    if mark is not None:
        high = int(match.get("clock_high") or 0)
        seen = match.get("feed_high")
        if mark > high:
            match["clock_high"], match["feed_high"] = mark, position
            changed = True
        elif mark < high or (position is not None and isinstance(seen, int) and position < seen):
            stale = True
        elif position is not None and (not isinstance(seen, int) or position > seen):
            match["feed_high"] = position
            changed = True

    goals = _chronological([e for e in new_events if e.get("type") == "goal"])
    reds = [
        e
        for e in _chronological([e for e in new_events if e.get("type") == "card"])
        if e.get("card_type") in ("red", "yellowRed")
    ]

    def ruled_out() -> set[str]:
        return {k for k, record in events.items() if record.get("kind") == "goal" and record.get("cancelled")}

    def last_ruling() -> str:
        return max((str(events[k].get("cancelled") or "") for k in ruled_out()), default="")

    def score_now() -> tuple[int, int]:
        """The score as it stands: the goal events, less what was ruled out,
        and never behind the scoreboard (it counts a goal a few seconds before
        its event is listed). After a goal is ruled out the scoreboard may go
        on counting it for a while: it is believed again once it has shown the
        score the events add up to (``board_agreed``, the ruling it agreed
        after). Nor is it believed while a goal that was struck is listed and
        counted again and has not yet stood for long enough (``back_since``):
        the goal more on the scoreboard is that goal, and the chat was told it
        does not count. A line sent in those seconds said the score with it."""
        out = ruled_out()
        after = _scores_after(goals, out)
        counted = after[-1] if after else (0, 0)
        shown = feed.get("score")
        on_its_way_back = any(events[k].get("back_since") for k in out)
        believed = not out or (not stale and not on_its_way_back and match.get("board_agreed") == last_ruling())
        if believed and isinstance(shown, list) and len(shown) == 2:
            return max(counted[0], int(shown[0] or 0)), max(counted[1], int(shown[1] or 0))
        if after:
            return counted
        # no goal event: the snapshot's score, as the monitor always fell back to
        snapshots = entry.get("snapshots") or []
        last = (snapshots[-1].get("score") if snapshots else None) or [0, 0]
        return int(last[0] or 0), int(last[1] or 0)

    aliases = {str(record.get("alias")) for record in events.values() if record.get("alias")}
    before = {_event_key(e) for e in old_events} | {_same_event(e) for e in old_events}
    owed = {str(k) for k in entry.get(OWED) or []}

    def held_before(event: dict[str, Any]) -> bool:
        """Did the matchday file hold this event before this look, from a
        look that could have announced it? Asked only when this file knows
        nothing of the match (the first run of this code mid-match, a state
        file set aside): the event is written down then, unsent. From then on
        "was this announced?" is this file's alone to answer (``unseen``).
        Asked of the matchday file at every look, an event of a look that
        announced nothing (another process had the turn, the look failed) was
        in it by the next look and was never said; at a first sight such an
        event is one the entry says is owed (``announce``)."""
        own = {_event_key(event), _same_event(event)}
        return bool(own & before) and not own & owed

    def unseen(event: dict[str, Any]) -> bool:
        own, same = _event_key(event), _same_event(event)
        if own in events:
            return False
        if same in events or same in aliases:
            if (key, own) not in _SAME_SAID:  # once a process: this is asked at every look
                _SAME_SAID.add((key, own))
                log.info("%s: %s is on file under another id (%s): not announced again", match_key, own, same)
            return False
        return True

    verdict: list[tuple[dict[str, Any] | None, bool]] = []
    asked_at: list[tuple[int, int]] = []

    def gate() -> tuple[dict[str, Any] | None, bool]:
        if not verdict:
            latest = max((int(e.get("minute") or 0) for e in goals + reds), default=None)
            asked_at.append(score_now())
            verdict.append(money(*asked_at[0], latest) if money else (None, True))
        return verdict[0]

    def has_bet() -> bool:
        return bool((gate()[0] or {}).get("has_bets"))

    def bets_at(score: tuple[int, int], minute: int) -> dict[str, Any] | None:
        """What a goal does to the bets, at the score ITS card shows. A look
        that holds two goals asked once, at the last score, and the 1-0 card
        said "covered" for a bet the second goal had covered."""
        context = gate()[0]
        if money is None or not has_bet() or tuple(score) == asked_at[0]:
            return context
        return money(score[0], score[1], minute)[0]

    def keep(event_key: str, record: dict[str, Any], sent: bool) -> None:
        """Write one event down. After a send the file is written at once:
        whatever fails next, this is not sent again."""
        nonlocal changed
        events[event_key] = {**record, "sent": sent, "seen_at": now.isoformat()}
        if sent:
            _save(state, now)
            changed = False
        else:
            changed = True

    def send(kind: str, build: Callable[..., Any]) -> dict[str, Any]:
        try:
            result = build()
        except Exception:  # noqa: BLE001 - one card must not stop the others, nor the tick
            log.exception("the %s card of %s failed", kind, match_key)
            return {"delivered": False, "error": True}
        announced.append(kind)
        return _sent_fields(result)

    try:
        if first_sight and gate()[1] and not over:
            _prewarm(match_key, entry, teams, league, now)

        # ── what the feed itself says of the goals on file ──
        listed = {str(g["id"]) for g in goals if g.get("id")}
        answered = "events" in feed and (feed.get("fetched") or {}).get("events", True)
        header = feed.get("header_score")
        board = [int(x or 0) for x in header] if isinstance(header, list) and len(header) == 2 else None

        def standing() -> dict[str, dict[str, Any]]:
            return {k: r for k, r in events.items() if r.get("kind") == "goal" and not r.get("cancelled")}

        def still_listed(record: dict[str, Any]) -> bool:
            """Under its own id, or under a new one for the same man and minute."""
            return bool(record.get("id") and record["id"] in listed) or any(
                _fold(str(g.get("player") or "")) == _fold(str(record.get("player") or ""))
                and int(g.get("minute") or 0) == int(record.get("minute") or 0)
                for g in goals
            )

        def short_for(record: dict[str, Any]) -> bool:
            """Does the feed's own scoreboard count fewer goals for this goal's
            side than stand on file for it? Side by side: with the totals, a
            goal the scoreboard already counted for the other club hid a goal
            ruled out, and a goal wrongly on file made every later look "a
            goal short"."""
            if board is None:
                return False
            on_file = standing()
            side = record.get("credited")
            if side in ("home", "away"):
                for_side = sum(1 for r in on_file.values() if r.get("credited") == side)
                return board[1 if side == "away" else 0] < for_side
            return sum(board) < len(on_file)

        def counted_again(goal_key: str, record: dict[str, Any]) -> bool:
            """Does the scoreboard count this struck goal? Its side shows as
            many goals as the feed lists for it, this one among them and the
            other ruled-out ones left out. (A goal new at this look that the
            scoreboard counts is listed too: it does not speak for this one.)"""
            if board is None:
                return False
            live = [g for g in goals if _event_key(g) not in ruled_out() - {goal_key}]
            side = record.get("credited")
            if side in ("home", "away"):
                for_side = sum(1 for g in live if _credits_home(g) is (side == "home"))
                return board[1 if side == "away" else 0] >= for_side
            # A goal the feed gives no side: the totals, as ``short_for`` read
            # it gone, and every listed goal counted, this one among them (the
            # first version left the goals with no side out of the count, this
            # one included: it "stood again" on a scoreboard that never showed it).
            return sum(board) >= len(live)

        # ── goals the feed took back: the earlier card is corrected, once ──
        def cancel(goal_key: str, why: str, read: bool = False) -> None:
            """``read``: nobody said this goal was ruled out, it was read off
            the feed (gone, a goal short). Such a goal that the feed lists and
            counts again stands (below)."""
            record = events[goal_key]
            record["cancelled"] = now.isoformat()
            record["cancelled_by"] = why
            if read:
                record["cancelled_on_a_reading"] = True
            record.pop("missing_since", None)
            home, away = score_now()
            # a card nobody received is not corrected: the goal is only left out of the score
            if record.get("sent") and record.get("delivered", True) and gate()[1]:
                outcome = send(
                    "goal_cancelled",
                    lambda: cards.notify_goal_cancelled(
                        match_key=match_key,
                        scorer=str(record.get("player") or ""),
                        team=str(record.get("team") or ""),
                        clock=str(record.get("clock") or ""),
                        home_score=home,
                        away_score=away,
                        announced=tuple(record.get("score") or (home, away)),
                        message_id=record.get("message_id"),
                        transport=str(record.get("transport") or "photo"),
                        has_bet=has_bet(),
                    ),
                )
                record["correction"] = outcome
            _save(state, now)

        # the lines this look shows for the first time (asked again for the goals below)
        new_overturns = [n for n in notices if n.get("kind") == "goal_cancelled" and n["key"] not in events]
        for notice in new_overturns:
            target, by_id = _goal_on_file_for(match, notice)
            # A line read by the man and the minute strikes nothing the feed
            # still lists and counts: the goal it rules out may never have
            # been listed, with a goal that stands two minutes before it.
            read = bool(target) and not by_id
            if read and stale:
                continue  # an older copy: the line is read again off a newer one
            if read and (still_listed(events[target]) or not short_for(events[target])):
                target = ""
            keep(notice["key"], {"kind": "goal_cancelled", "goal": target}, sent=False)
            if target:
                cancel(target, "the feed's overturned line", read=read)

        # A goal the feed no longer lists while the scoreboard is a goal short.
        # The video referee rules out one goal, the latest: more than one
        # missing at once is the feed, not the referee, and nothing is struck.
        if answered and not stale and feed.get("state") == "in" and board is not None:
            on_file = standing()
            gone = [k for k, r in on_file.items() if r.get("id") and not still_listed(r)]
            latest = max(on_file, key=lambda k: int(on_file[k].get("at_minute") or 0), default="")
            suspect = gone[0] if len(gone) == 1 and gone[0] == latest and short_for(on_file[gone[0]]) else ""
            for goal_key, record_on_file in on_file.items():
                if goal_key != suspect and record_on_file.pop("missing_since", None):
                    changed = True
            if suspect:
                since = on_file[suspect].get("missing_since")
                if not since:
                    on_file[suspect]["missing_since"] = now.isoformat()
                    changed = True
                elif (now - datetime.fromisoformat(since)).total_seconds() >= GONE_FOR_S:
                    cancel(suspect, "gone from the feed with the score back", read=True)

            # A goal struck on such a reading that the feed lists again and
            # counts, for as long as it took to strike it: it stands. One look
            # was enough at first, and one copy of the feed from before the
            # ruling brought a goal back that had rightly been ruled out, for
            # good (it was also never read as gone again; it is, on the same
            # evidence as any goal).
            for goal_key, struck in list(events.items()):
                if struck.get("kind") != "goal" or not (
                    struck.get("cancelled") and struck.get("cancelled_on_a_reading")
                ):
                    continue
                if not (struck.get("id") in listed and counted_again(goal_key, struck)):
                    if struck.pop("back_since", None):
                        changed = True
                    continue
                since = struck.get("back_since")
                if not since:
                    struck["back_since"] = now.isoformat()
                    changed = True
                    continue
                if (now - datetime.fromisoformat(since)).total_seconds() < GONE_FOR_S:
                    continue
                was_corrected = bool((struck.get("correction") or {}).get("delivered"))
                for field in ("cancelled", "cancelled_by", "cancelled_on_a_reading", "back_since"):
                    struck.pop(field, None)
                struck["stands_again"] = now.isoformat()
                home, away = score_now()
                if was_corrected and gate()[1]:
                    struck["stands_card"] = send(
                        "goal_stands",
                        lambda struck=struck, home=home, away=away: cards.notify_goal_stands(
                            match_key=match_key,
                            scorer=str(struck.get("player") or ""),
                            team=str(struck.get("team") or ""),
                            clock=str(struck.get("clock") or ""),
                            home_score=home,
                            away_score=away,
                            announced=tuple(struck.get("score") or (home, away)),
                            message_id=struck.get("message_id"),
                            transport=str(struck.get("transport") or "photo"),
                            has_bet=has_bet(),
                        ),
                    )
                _save(state, now)
                changed = False

        # After a ruling the scoreboard is believed again once it shows what
        # the goal events add up to (see ``score_now``).
        shown = feed.get("score")
        if ruled_out() and not stale and isinstance(shown, list) and len(shown) == 2:
            after = _scores_after(goals, ruled_out())
            adds_up_to = list(after[-1]) if after else [0, 0]
            if [int(shown[0] or 0), int(shown[1] or 0)] == adds_up_to and match.get("board_agreed") != last_ruling():
                match["board_agreed"] = last_ruling()
                changed = True

        # ── goals ──
        counted = [g for g in goals if _event_key(g) not in ruled_out() and _credits_home(g) is not None]
        never_stood = _never_stood(
            [g for g in goals if unseen(g)], new_overturns, board is not None and sum(board) < len(counted)
        )
        for goal, score in zip(goals, _scores_after(goals, ruled_out() | never_stood), strict=True):
            if not unseen(goal):
                continue
            minute = int(goal.get("minute") or 0)
            credited = _credits_home(goal)
            scorer_home = goal.get("is_home") is not False
            team = home_name if scorer_home else away_name
            record: dict[str, Any] = {
                "kind": "goal",
                "id": str(goal.get("id") or ""),
                "alias": _same_event(goal),
                "player": str(goal.get("player") or ""),
                "team": team,
                "minute": minute,
                "at_minute": minute + int(goal.get("added_time") or 0),
                "clock": _clock_of(goal),
                "credited": "" if credited is None else ("home" if credited else "away"),
                "score": list(score),
            }
            if _event_key(goal) in never_stood:
                keep(
                    _event_key(goal),
                    {**record, "cancelled": now.isoformat(), "cancelled_by": "ruled out before it was announced"},
                    sent=False,
                )
                continue
            old = first_sight and (
                held_before(goal) or _too_old(str(goal.get("at") or ""), minute, clock_minute, over, now, unknown=False)
            )
            if old or not gate()[1]:
                keep(_event_key(goal), record, sent=False)
                continue
            wording = goal_wording(goal)
            photo = goal_picture(match_key, entry, goal, score, wording, teams, league, now)
            outcome = send(
                "goal",
                lambda goal=goal, score=score, wording=wording, photo=photo, minute=minute, team=team, scorer_home=scorer_home: (
                    cards.notify_goal(
                        match_key=match_key,
                        scorer=str(goal.get("player") or "Unknown"),
                        team=team,
                        home_score=score[0],
                        away_score=score[1],
                        minute=minute,
                        is_home=scorer_home,
                        bet_context=bets_at(score, minute + int(goal.get("added_time") or 0)),
                        clock=_clock_of(goal),
                        how=wording["how"],
                        assist=wording["assist"],
                        own_goal=goal.get("goal_type") == "ownGoal",
                        photo=photo,
                    )
                ),
            )
            keep(_event_key(goal), {**record, **outcome}, sent=True)

        # ── red cards ──
        for card in reds:
            if not unseen(card):
                continue
            minute = int(card.get("minute") or 0)
            record = {"kind": "red_card", "alias": _same_event(card), "player": str(card.get("player") or "")}
            old = first_sight and (
                held_before(card) or _too_old(str(card.get("at") or ""), minute, clock_minute, over, now, unknown=False)
            )
            if old or not gate()[1]:
                keep(_event_key(card), record, sent=False)
                continue
            home, away = score_now()
            outcome = send(
                "red_card",
                lambda card=card, home=home, away=away: cards.notify_red_card(
                    match_key=match_key,
                    player=str(card.get("player") or ""),
                    team=home_name if card.get("is_home", True) else away_name,
                    clock=_clock_of(card),
                    home_score=home,
                    away_score=away,
                    second_yellow=card.get("card_type") == "yellowRed",
                    has_bet=has_bet(),
                    bet_count=len((gate()[0] or {}).get("bets") or []),
                ),
            )
            keep(_event_key(card), {**record, **outcome}, sent=True)

        # ── added time, penalties ──
        for notice in notices:
            kind, notice_key = str(notice.get("kind")), str(notice["key"])
            if notice_key in events or kind == "goal_cancelled":
                continue
            noted: int | None = _minute_of(notice.get("clock"))
            if noted is None and notice.get("minute") is not None:
                noted = int(notice["minute"])
            side = str(notice.get("side") or "")
            team = home_name if side == "home" else away_name if side == "away" else ""
            record = {"kind": kind, "side": side, "at_minute": noted}
            # A line of the first half read in the second is a quarter of an
            # hour of interval older than the match clock says.
            a_half_ago = not _in_second_half(notice.get("clock")) and _in_second_half(clock)
            quiet = first_sight and (a_half_ago or _too_old("", noted, clock_minute, over, now, unknown=True))
            home, away = score_now()

            if kind == "penalty_awarded":
                # The same award under another key (the feed moved its minute),
                # not a second penalty: one taken back, or already taken when
                # this one was given, is another penalty.
                taken_at = [
                    int(g.get("minute") or 0) + int(g.get("added_time") or 0)
                    for g in goals
                    if g.get("goal_type") == "penalty" and ("home" if _credits_home(g) else "away") == side
                ]
                taken_at += [
                    m
                    for m in (
                        _minute_of(n.get("clock"))
                        for n in notices
                        if n.get("kind") == "penalty_missed" and n.get("side") == side
                    )
                    if m is not None
                ]
                same = [
                    r
                    for r in events.values()
                    if r.get("kind") == "penalty_awarded"
                    and r.get("side") == side
                    and not r.get("cancelled")
                    and noted is not None
                    and r.get("at_minute") is not None
                    and abs(noted - int(r["at_minute"])) <= PENALTY_OUTCOME_WITHIN_MIN
                    and not any(int(r["at_minute"]) <= taken < noted for taken in taken_at)
                ]
                decided = any(
                    g.get("goal_type") == "penalty"
                    and ("home" if _credits_home(g) else "away") == side
                    and noted is not None
                    and 0
                    <= int(g.get("minute") or 0) + int(g.get("added_time") or 0) - noted
                    <= PENALTY_OUTCOME_WITHIN_MIN
                    for g in goals
                ) or any(
                    n.get("kind") == "penalty_missed"
                    and n.get("side") == side
                    and noted is not None
                    and 0 <= (_minute_of(n.get("clock")) or -99) - noted <= PENALTY_OUTCOME_WITHIN_MIN
                    for n in notices
                )
                if same or decided or notice.get("cancelled") or not team or quiet or not gate()[1]:
                    keep(notice_key, record, sent=False)
                    continue
                outcome = send(
                    kind,
                    lambda notice=notice, team=team, home=home, away=away: cards.notify_penalty(
                        match_key=match_key,
                        team=team,
                        clock=str(notice.get("clock") or ""),
                        home_score=home,
                        away_score=away,
                        player=str(notice.get("player") or ""),
                        conceded_by=str(notice.get("conceded_by") or ""),
                        reason=str(notice.get("reason") or ""),
                        var=bool(notice.get("var")),
                        has_bet=has_bet(),
                    ),
                )
                keep(notice_key, {**record, **outcome}, sent=True)
            elif kind == "penalty_cancelled":
                given = [
                    r
                    for r in events.values()
                    if r.get("kind") == "penalty_awarded"
                    and r.get("sent")
                    and r.get("delivered", True)  # a card nobody received is not corrected
                    and not r.get("cancelled")
                    and r.get("side") == side
                    and noted is not None
                    and r.get("at_minute") is not None
                    and 0 <= noted - int(r["at_minute"]) <= 2 * PENALTY_OUTCOME_WITHIN_MIN
                ]
                if not given or quiet or not gate()[1]:
                    keep(notice_key, record, sent=False)
                    continue
                given[-1]["cancelled"] = now.isoformat()
                outcome = send(
                    kind,
                    lambda notice=notice, team=team, home=home, away=away: cards.notify_penalty_cancelled(
                        match_key=match_key,
                        team=team,
                        clock=str(notice.get("clock") or ""),
                        home_score=home,
                        away_score=away,
                        has_bet=has_bet(),
                    ),
                )
                keep(notice_key, {**record, **outcome}, sent=True)
            elif kind == "penalty_missed":
                if quiet or not gate()[1]:
                    keep(notice_key, record, sent=False)
                    continue
                outcome = send(
                    kind,
                    lambda notice=notice, team=team, home=home, away=away: cards.notify_penalty_missed(
                        match_key=match_key,
                        player=str(notice.get("player") or ""),
                        team=team,
                        clock=str(notice.get("clock") or ""),
                        outcome=str(notice.get("outcome") or "missed"),
                        home_score=home,
                        away_score=away,
                        keeper=str(notice.get("keeper") or ""),
                        has_bet=has_bet(),
                    ),
                )
                keep(notice_key, {**record, **outcome}, sent=True)
            elif kind == "added_time":
                # The board is news while its half is played: read at the
                # interval or later (a feed that wrote the line late, a loop
                # that was down), the first half's is not said at all.
                half_over = over or (int(notice.get("half") or 0) == 1 and (clock == "HT" or a_half_ago))
                if quiet or half_over or not gate()[1] or not notice.get("minutes"):
                    keep(notice_key, record, sent=False)
                    continue
                outcome = send(
                    kind,
                    lambda notice=notice, home=home, away=away: cards.notify_added_time(
                        match_key=match_key,
                        minutes=int(notice["minutes"]),
                        half=int(notice.get("half") or 0),
                        home_score=home,
                        away_score=away,
                        has_bet=has_bet(),
                    ),
                )
                keep(notice_key, {**record, **outcome}, sent=True)

        # ── half time ──
        if feed.get("clock") == "HT" and not over and "half_time" not in match["latches"]:
            match["latches"]["half_time"] = now.isoformat()
            entry["_ht_notified"] = True
            changed = True
            if gate()[1]:
                home, away = score_now()
                if isinstance(feed.get("score"), list) and len(feed["score"]) == 2 and not ruled_out():
                    home, away = int(feed["score"][0] or 0), int(feed["score"][1] or 0)
                scorers = scorers_under(new_events, ruled_out(), (home, away))
                stats = stat_rows(feed.get("statistics") or entry.get("live_stats"))
                photo = score_picture("half_time", match_key, entry, (home, away), scorers, stats, teams)
                outcome = send(
                    "half_time",
                    lambda: cards.notify_half_time(
                        match_key=match_key,
                        home_score=home,
                        away_score=away,
                        scorers=scorers,
                        stats=stats,
                        has_bet=has_bet(),
                        photo=photo,
                    ),
                )
                match["latches"]["half_time_card"] = outcome
                _save(state, now)
                changed = False
    finally:
        if changed:
            _save(state, now)
    return announced


# ---------------------------------------------------------------------------
# Full time (sent by live_monitor.poll_once on its own latch)
# ---------------------------------------------------------------------------


def full_time_sent(match_key: str, entry: dict[str, Any], now: datetime | None = None) -> bool:
    """Was this match's full-time card already sent? The matchday file holds
    the same latch and reaches the disk at the end of the poll; this one is
    written with the send."""
    now = now or _now()
    match = _load()["matches"].get(_state_key(match_key, entry, now)) or {}
    return "full_time" in (match.get("latches") or {})


def note_full_time(match_key: str, entry: dict[str, Any], now: datetime | None = None) -> None:
    now = now or _now()
    state = _load()
    match = state["matches"].setdefault(
        _state_key(match_key, entry, now), {"first_seen": now.isoformat(), "events": {}, "latches": {}}
    )
    match.setdefault("latches", {})["full_time"] = now.isoformat()
    _save(state, now)


def full_time_extras(match_key: str, entry: dict[str, Any], final_score: list[int] | tuple[int, int]) -> dict[str, Any]:
    """{"scorers", "stats", "photo"} for the full-time card, from what the
    match's entry holds. Whatever cannot be read is left out: the card goes
    with less, never late."""
    try:
        now = _now()
        match = _load()["matches"].get(_state_key(match_key, entry, now)) or {}
        ruled_out = {
            k for k, r in (match.get("events") or {}).items() if r.get("kind") == "goal" and r.get("cancelled")
        }
        scorers = scorers_under(entry.get("live_events") or [], ruled_out, final_score)
        stats = stat_rows(entry.get("live_stats"))
        photo = score_picture(
            "full_time",
            match_key,
            entry,
            (int(final_score[0]), int(final_score[1])),
            scorers,
            stats,
            entry.get("live_teams") or {},
        )
        return {"scorers": scorers, "stats": stats, "photo": photo}
    except Exception:  # noqa: BLE001 - the text card goes
        log.exception("the full-time card of %s could not be put together", match_key)
        return {}
