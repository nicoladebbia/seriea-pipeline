"""ESPN public match feed — second source for LIVE events and team stats.

Why this exists (2026-09-05): mid-match, every ``api.sofascore.com`` call
answered ``403 {"reason": "challenge"}`` (``server: Varnish``) while the www
site stayed 200 — a third 403 variant, neither the blanket IP deny nor the
Cloudflare fingerprint ban documented in CLAUDE.md. Sofascore match pages carry
incidents but NOT statistics, so with the API tier challenged there was no
Sofascore path to live team stats at all. ESPN's unauthenticated site API served
this exact match (AS Roma vs Atalanta, 40') with possession, shots, shots on
target, blocked shots, corners, fouls, saves, tackles, clearances and cards —
every stat the /live card renders — plus goals, cards and substitutions as
``keyEvents``.

Output is in the shape the monitor's ``_apply_live_data`` reads (the one the Sofascore feed had)
(``events`` newest-first, ``statistics`` keyed ``{"home": v, "away": v}``), so
``live_monitor`` and the /live template need no branching. ``player_stats``
comes from the summary ``rosters`` (shots, on target, goals, assists, fouls
committed/suffered, offsides, cards, saves, goals conceded, own goals — no
minutes, passes, tackles, duels or rating); ``minutes_played`` is derived from
the substitution events and the clock.

Specimens (2026-09-05, saved under ``tests/fixtures/espn/``):

* scoreboard ``ita.1``: competitors ``{"homeAway": "home"|"away", "team":
  {"id", "displayName"}}``; ``status.type.state`` in ``pre|in|post``.
* summary ``keyEvents``: ``type.type`` is a slug — ``goal``, ``goal---volley``,
  ``goal---header``, ``yellow-card``, ``substitution``, ``halftime``,
  ``end-regular-time``, plus noise (``kickoff``, ``start-delay``, ``end-delay``,
  ``start-2nd-half``). ``clock.displayValue`` is ``"47'"`` or ``"45'+5'"``.
  ``participants`` on a goal are ``[scorer, assist]``; on a substitution
  ``[player_in, player_out]`` (text: "Cher Ndour replaces Christ Inao Oulaï").
* summary ``boxscore.teams[].statistics``: ``[{"name", "displayValue"}]`` with
  string values (``"63"``, ``"0.3"``).

Verified on 2026-08/09 specimens (14-day sweep of both leagues):

* ``own-goal``: ESPN's ``team`` is the BENEFICIARY ("Own Goal by Redouane
  Halhal, Venezia." carries ``team=AC Milan``). Our convention (Sofascore's,
  relied on by reconciliation and the goal ping) is that ``is_home`` marks the
  SCORER's side and ``goal_type=ownGoal`` credits the opponent — so an ESPN own
  goal is stored with ``is_home`` flipped to the scorer's side.
* ``penalty---scored``: a goal, ``team`` = scoring team. ``penalty---missed``
  is not a goal and is dropped.
* ``red-card``: ``card_type=red``, and ``yellowRed`` when the event's text
  opens "Second yellow card to ...": a sending-off for two cautions has the
  same slug as a straight red and only the wording tells them apart (340 of
  778 red cards from 2017-18 on, every one with its text). VAR incidents are
  dropped (no slug seen).

The header score can trail the ``keyEvents`` feed by a tick; ``score`` is
therefore the per-side max of the header and the score derived from goal
events, so a goal never shows in the list before it shows on the board.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from datetime import UTC, datetime
from typing import Any

from curl_cffi import requests as cffi_requests

from config.team_names import normalize_team

log = logging.getLogger(__name__)

_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
LEAGUE_SLUGS = {"serie_a": "ita.1", "premier_league": "eng.1"}
_SCOREBOARD_TTL_S = 60
_TIMEOUT = 15

# ESPN boxscore stat name -> our live_stats key (the /live card reads these).
_STAT_KEYS = {
    "possessionPct": "possession",
    "totalShots": "shots",
    "shotsOnTarget": "shots_on_target",
    "blockedShots": "blocked_shots",
    "wonCorners": "corners",
    "foulsCommitted": "fouls",
    "saves": "saves",
    "offsides": "offsides",
    "yellowCards": "yellow_cards",
    "redCards": "red_cards",
    "totalTackles": "tackles",
    "effectiveClearance": "clearances",
    "accuratePasses": "accurate_passes",
}

_CLOCK_RE = re.compile(r"(\d+)'(?:\+(\d+)')?")

# ESPN roster stat name -> our live_player_stats key (Sofascore's names, so the
# prop tracker and the substitution tracker read both feeds the same way).
# ESPN has no minutes, passes, tackles, duels or rating per player.
_PLAYER_STAT_KEYS = {
    "totalShots": "shots",
    "shotsOnTarget": "shots_on_target",
    "totalGoals": "goals",
    "goalAssists": "assists",
    "foulsCommitted": "fouls_committed",
    "foulsSuffered": "fouls_drawn",
    "offsides": "offsides",
    "yellowCards": "yellow_cards",
    "redCards": "red_cards",
    "saves": "saves",
    "goalsConceded": "goals_conceded",
    "ownGoals": "own_goals",
}

# scoreboard cache: slug -> (fetched_at_monotonic, payload)
_scoreboards: dict[str, tuple[float, dict[str, Any]]] = {}
# The fast live loop calls this every few seconds per match. A refusal (429/403)
# or a connection error pauses ALL ESPN calls for a minute rather than letting
# a 5s loop hammer a throttle into a ban — the Sofascore lesson.
_BACKOFF_S = 60
_backoff_until = 0.0


def _get_json(url: str) -> dict[str, Any] | None:
    global _backoff_until
    if time.monotonic() < _backoff_until:
        return None
    try:
        resp = cffi_requests.get(url, impersonate="chrome124", timeout=_TIMEOUT)
    except Exception as exc:  # noqa: BLE001 - network
        _backoff_until = time.monotonic() + _BACKOFF_S
        log.warning("ESPN request error, pausing %ds: %s", _BACKOFF_S, str(exc)[:80])
        return None
    if resp.status_code == 200:
        return resp.json()
    if resp.status_code in (403, 429, 503):
        _backoff_until = time.monotonic() + _BACKOFF_S
        log.warning("ESPN HTTP %d, pausing %ds (%s)", resp.status_code, _BACKOFF_S, url)
    else:
        log.warning("ESPN HTTP %d for %s", resp.status_code, url)
    return None


def _score_and_clock(comp: dict[str, Any]) -> tuple[list[int] | None, str, str]:
    """([home, away] or None, clock text like "41'" / "HT" / "FT", state pre|in|post)."""
    home, away = _sides(comp.get("competitors") or [])
    try:
        score = [int(home.get("score")), int(away.get("score"))]
    except (TypeError, ValueError):
        score = None
    stype = (comp.get("status") or {}).get("type") or {}
    return score, stype.get("detail") or stype.get("shortDetail") or "", stype.get("state") or ""


def _scoreboard(slug: str, date: str | None = None) -> dict[str, Any] | None:
    """Today's scoreboard, or one day's (``date`` = YYYYMMDD) for a backfill."""
    now = time.monotonic()
    key = f"{slug}:{date or ''}"
    cached = _scoreboards.get(key)
    if cached and now - cached[0] < _SCOREBOARD_TTL_S:
        return cached[1]
    url = f"{_BASE}/{slug}/scoreboard" + (f"?dates={date}" if date else "")
    payload = _get_json(url)
    if payload is not None:
        _scoreboards[key] = (now, payload)
    return payload


def _sides(competitors: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    home = next((c for c in competitors if c.get("homeAway") == "home"), {})
    away = next((c for c in competitors if c.get("homeAway") == "away"), {})
    return home, away


def find_event(home: str, away: str, scoreboard: dict[str, Any]) -> dict[str, Any] | None:
    """The scoreboard event whose sides normalise to (home, away), else None.

    Both name spaces go through ``normalize_team`` ("AS Roma" and "Roma" ->
    "Roma", "Brighton & Hove Albion" and "Brighton and Hove Albion" ->
    "Brighton"). Sides must match in order: a reversed fixture is a different
    match.
    """
    want = (normalize_team(home), normalize_team(away))
    for event in scoreboard.get("events") or []:
        comp = (event.get("competitions") or [{}])[0]
        h, a = _sides(comp.get("competitors") or [])
        got = (
            normalize_team((h.get("team") or {}).get("displayName") or ""),
            normalize_team((a.get("team") or {}).get("displayName") or ""),
        )
        if got == want:
            return event
    return None


def _odds_api_time(espn_date: Any) -> str:
    """ESPN's "2026-11-29T11:30Z" as the Odds API writes it ("...T11:30:00Z")."""
    try:
        kickoff = datetime.fromisoformat(str(espn_date).replace("Z", "+00:00"))
    except ValueError:
        return ""
    if kickoff.tzinfo is None:
        kickoff = kickoff.replace(tzinfo=UTC)
    return kickoff.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _monitor_status(state: str, status: dict[str, Any]) -> str | None:
    """live_monitor's status word for an ESPN event, None for one that is over
    without having been played to the end."""
    stype = status.get("type") or {}
    if state == "pre":
        return "pre_match"
    if state == "post":
        return "completed" if stype.get("completed") else None
    if state != "in":
        return None
    if stype.get("name") == "STATUS_HALFTIME" or "HT" in (stype.get("detail"), stype.get("shortDetail")):
        return "half_time"
    try:
        period = int(status.get("period") or 1)
    except (TypeError, ValueError):
        period = 1
    return "second_half" if period >= 2 else "first_half"


def scores_events(league: str, day: str) -> list[dict[str, Any]] | None:
    """One day's scoreboard for a league in The Odds API ``/scores`` event shape
    (``completed``, ``home_team``, ``away_team``, ``scores: [{name, score}]``,
    ``commence_time``), so the settlement grader (results_fetcher.parse_scores)
    and the live monitor read ESPN without a second code path.

    ``day`` is YYYY-MM-DD or YYYYMMDD. ONE request per (league, day), cached
    60s: the date-RANGE form of this endpoint answered HTTP 400 when probed on
    2026-12-04, so a range is never asked. Returns None when the league has no
    ESPN slug or ESPN did not answer — None, not [], so the caller can tell
    "no answer" from "no match that day".

    Specimens: tests/fixtures/espn/scoreboard_ita1_2026-11-29.json (four
    finished matches) and scoreboard_ita1_2026-09-05.json (two finished, one in
    play). Names are canonical (normalize_team: "AS Roma" -> "Roma",
    "Internazionale" -> "Inter"). ``completed`` is ESPN's own
    ``status.type.completed`` on a ``post`` event. A ``post`` event that is NOT
    completed (postponed / abandoned — no specimen of either on disk yet) comes
    back with ``completed`` False and ``_espn_status`` None: never a result and
    never a live match. A match that has not kicked off carries ``scores: None``,
    as the Odds API does.
    """
    slug = LEAGUE_SLUGS.get(league)
    if not slug:
        return None
    board = _scoreboard(slug, str(day).replace("-", ""))
    if board is None:
        return None
    out: list[dict[str, Any]] = []
    for event in board.get("events") or []:
        comp = (event.get("competitions") or [{}])[0]
        home, away = _sides(comp.get("competitors") or [])
        home_name = normalize_team((home.get("team") or {}).get("displayName") or "")
        away_name = normalize_team((away.get("team") or {}).get("displayName") or "")
        if not home_name or not away_name:
            continue
        score, _clock, state = _score_and_clock(comp)
        status = comp.get("status") or {}
        clock = _CLOCK_RE.search(str(status.get("displayClock") or ""))
        scores = None
        if score is not None and state in ("in", "post"):
            scores = [{"name": home_name, "score": str(score[0])},
                      {"name": away_name, "score": str(score[1])}]
        out.append({
            "id": f"espn:{event.get('id', '')}",
            "commence_time": _odds_api_time(event.get("date")),
            "completed": state == "post" and bool((status.get("type") or {}).get("completed")),
            "home_team": home_name,
            "away_team": away_name,
            "scores": scores,
            "_league": league,
            "_score_source": "espn",
            "_espn_status": _monitor_status(state, status),
            "_espn_minute": min(int(clock.group(1)), 90) if clock else None,
        })
    return out


def referee_from_summary(summary: dict[str, Any] | None) -> str | None:
    """The match referee's full name from a summary payload, else None.

    Specimen 2026-09-05 (Fiorentina–Torino, Inter–Napoli): the scoreboard
    event carries no officials; ``summary.gameInfo.officials`` lists
    ``{"fullName": "Davide Massa", "position": {"name": "Referee"}}`` once the
    match is ``post`` and is EMPTY pre-kickoff. Full names, the same space as
    nine seasons of ``matches.parquet`` ("Davide Massa", not "D Massa").

    Summaries of matches played before 2026-27 use an older shape (archive
    specimen: Inter 2024-25, ``{"fullName": "Maria Ferrieri Caputi",
    "order": 1}``): the referee alone, no ``position``. So when NO official
    carries a position, the one with ``order`` 1 is the referee; a list that
    names positions and has no "Referee" among them still answers None.
    """
    officials = ((summary or {}).get("gameInfo") or {}).get("officials") or []
    for official in officials:
        role = ((official.get("position") or {}).get("name") or "").strip().lower()
        if role == "referee":
            name = (official.get("fullName") or official.get("displayName") or "").strip()
            return name or None
    if any(official.get("position") for official in officials):
        return None
    for official in officials:
        if official.get("order") == 1:
            name = (official.get("fullName") or official.get("displayName") or "").strip()
            return name or None
    return None


def match_referee(league: str, date: str, home: str, away: str) -> str | None:
    """Referee of a PLAYED match from ESPN (scoreboard for the day -> event
    -> summary). None when the league has no slug, the day/event is not on
    ESPN, or the match has not been played yet. Fills ground truth: the
    Sofascore fixture list names no referee (0 of 21 finished 2026-27
    fixtures) and worldfootball publishes the season late."""
    return referee_from_summary(_summary_for(league, date, home, away))


def _summary_for(league: str, date: str, home: str, away: str) -> dict[str, Any] | None:
    """Scoreboard for the day -> event -> summary payload, else None."""
    slug = LEAGUE_SLUGS.get(league)
    if not slug or not date:
        return None
    board = _scoreboard(slug, str(date)[:10].replace("-", ""))
    if not board:
        return None
    event = find_event(home, away, board)
    if not event:
        return None
    return _get_json(f"{_BASE}/{slug}/summary?event={event.get('id')}")


def first_half_from_summary(summary: dict[str, Any] | None) -> tuple[int, int] | None:
    """(home, away) goals in the first half of a FINISHED match, else None.

    Goals come from ``keyEvents`` through ``parse_key_events`` (own goals
    already credited to the beneficiary's opponent's side there, so the
    scorer's side is flipped back here); a goal at minute <= 45 — "45'+3'"
    parses to (45, 3) — is first half. A match that is not ``post`` returns
    None: a partial timeline would grade a first-half market on half a half.
    """
    if not summary:
        return None
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
    if (((comp.get("status") or {}).get("type") or {}).get("state") or "").lower() != "post":
        return None
    home_side, _ = _sides(comp.get("competitors") or [])
    home_id = str((home_side.get("team") or home_side).get("id") or "")
    if not home_id:
        return None
    h = a = 0
    for ev in parse_key_events(summary.get("keyEvents") or [], home_id):
        if ev.get("type") != "goal" or ev.get("is_home") is None or int(ev.get("minute") or 0) > 45:
            continue
        credited_home = ev["is_home"] if ev.get("goal_type") != "ownGoal" else not ev["is_home"]
        if credited_home:
            h += 1
        else:
            a += 1
    return h, a


def first_half_score(league: str, date: str, home: str, away: str) -> tuple[int, int] | None:
    """First-half score of a PLAYED match from ESPN, else None. The grader's
    fallback when the Sofascore incidents feed (goal_timeline.parquet) has not
    ingested the match — it stopped at 2026-08-24 under the API challenge."""
    return first_half_from_summary(_summary_for(league, date, home, away))


# ---------------------------------------------------------------------------
# Post-match record: the Sofascore-shaped incidents + team stats the matchday
# updater falls back to while the Sofascore API is challenged (2026-09-05: nine
# of 21 finished Serie A matches had no incidents on disk, six ground-truth rows
# no team stats). Only a summary whose state is ``post`` is used, and it is
# cached per process: a finished match's summary never changes.
# ---------------------------------------------------------------------------

_POST_SUMMARIES: dict[tuple[str, str, str, str], dict[str, Any]] = {}


def _is_post(summary: dict[str, Any] | None) -> bool:
    if not summary:
        return False
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
    return (((comp.get("status") or {}).get("type") or {}).get("state") or "").lower() == "post"


def post_match_summary(league: str, date: str, home: str, away: str) -> dict[str, Any] | None:
    """The ESPN summary of a PLAYED match (state ``post``), else None."""
    key = (league, str(date)[:10], home, away)
    hit = _POST_SUMMARIES.get(key)
    if hit is not None:
        return hit
    summary = _summary_for(*key)
    if not _is_post(summary):
        return None
    _POST_SUMMARIES[key] = summary  # type: ignore[assignment]
    return summary


def _home_id(summary: dict[str, Any]) -> str:
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
    home_side, _ = _sides(comp.get("competitors") or [])
    return str((home_side.get("team") or home_side).get("id") or "")


def _pseudo_player_id(name: str) -> str:
    """ESPN athlete ids are not Sofascore ids. A name-derived key keeps the
    bench-goal join (goal player_id == substitution player_in_id) meaningful
    for ESPN rows and never collides with a numeric Sofascore id — and never
    with another ESPN row through a shared blank."""
    return f"espn:{_fold(name)}" if name else ""


def incident_rows_from_summary(summary: dict[str, Any] | None, match_id: int) -> list[dict[str, Any]]:
    """``match_incidents.parquet`` rows (the Sofascore schema, ``source``
    "espn") from a post-match summary: goals, cards, substitutions. VAR reviews
    and missed penalties are not in ESPN's feed, so the match is NOT
    ``var_checked`` and the rare-event rates leave it out of their denominator.

    Side convention, verified against the parquet (2026-09-05): a Sofascore
    goal row's ``is_home`` is the side CREDITED with the goal, so an own goal by
    a home player is ``is_home=False``. ``parse_key_events`` stores the scorer's
    side for the live card; it is flipped back here.
    """
    if not _is_post(summary):
        return []
    home_id = _home_id(summary)  # type: ignore[arg-type]
    if not home_id:
        return []
    rows: list[dict[str, Any]] = []
    for ev in parse_key_events(summary.get("keyEvents") or [], home_id):  # type: ignore[union-attr]
        kind = ev.get("type")
        if kind not in ("goal", "card", "substitution"):
            continue
        is_home = ev.get("is_home")
        row: dict[str, Any] = {
            "match_id": int(match_id),
            "incident_type": kind,
            "incident_class": "",
            "minute": int(ev.get("minute") or 0),
            "added_time": int(ev.get("added_time") or 0),
            "player_name": "",
            "player_id": "",
            "is_home": is_home,
            "player_in_name": None,
            "player_in_id": None,
            "card_type": None,
            "goal_type": None,
            "assist_player": None,
            "confirmed": None,
            "source": "espn",
        }
        if kind == "goal":
            goal_type = ev.get("goal_type") or "regular"
            if goal_type == "ownGoal" and is_home is not None:
                row["is_home"] = not is_home
            row.update(
                incident_class=goal_type,
                goal_type=goal_type,
                player_name=ev.get("player") or "",
                player_id=_pseudo_player_id(ev.get("player") or ""),
                assist_player=ev.get("assist") or "",
            )
        elif kind == "card":
            card_type = ev.get("card_type") or "yellow"
            row.update(
                incident_class=card_type,
                card_type=card_type,
                player_name=ev.get("player") or "",
                player_id=_pseudo_player_id(ev.get("player") or ""),
            )
        else:
            row.update(
                incident_class="regular",
                player_name=ev.get("player_out") or "",
                player_id=_pseudo_player_id(ev.get("player_out") or ""),
                player_in_name=ev.get("player_in") or "",
                player_in_id=_pseudo_player_id(ev.get("player_in") or ""),
            )
        rows.append(row)
    return rows


def half_time_from_summary(summary: dict[str, Any] | None) -> tuple[int, int] | None:
    """(home, away) at half-time: the competitors' first ``linescores`` entry,
    else counted from the goal events; None unless the match is ``post``."""
    if not _is_post(summary):
        return None
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]  # type: ignore[union-attr]
    home_side, away_side = _sides(comp.get("competitors") or [])
    try:
        parts = []
        for side in (home_side, away_side):
            first = (side.get("linescores") or [])[0]
            parts.append(
                int(
                    float(
                        first.get("displayValue") if first.get("displayValue") not in (None, "") else first.get("value")
                    )
                )
            )
        return parts[0], parts[1]
    except (IndexError, TypeError, ValueError):
        return first_half_from_summary(summary)


def boxscore_by_side(boxscore: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{"home": {espn stat name: number}, "away": {...}} — every stat ESPN
    lists, by its own name (``possessionPct``, ``totalShots``, ...)."""
    home, away = _sides(boxscore.get("teams") or [])
    return {
        "home": {s.get("name"): _num(s.get("displayValue")) for s in home.get("statistics") or []},
        "away": {s.get("name"): _num(s.get("displayValue")) for s in away.get("statistics") or []},
    }


def _minute(clock: dict[str, Any] | None) -> tuple[int, int]:
    """("45'+5'") -> (45, 5); ("47'") -> (47, 0); falls back to clock.value."""
    clock = clock or {}
    m = _CLOCK_RE.search(clock.get("displayValue") or "")
    if m:
        return int(m.group(1)), int(m.group(2) or 0)
    try:
        return int(float(clock.get("value") or 0) // 60), 0
    except (TypeError, ValueError):
        return 0, 0


def _participant(event: dict[str, Any], idx: int) -> str:
    parts = event.get("participants") or []
    if idx < len(parts):
        return ((parts[idx].get("athlete") or {}).get("displayName")) or ""
    return ""


def _is_second_yellow(ke: dict[str, Any]) -> bool:
    """A sending-off for two cautions, by the event's own wording."""
    return str(ke.get("text") or "").lstrip().lower().startswith("second yellow")


def _feed_fields(ke: dict[str, Any]) -> dict[str, Any]:
    """What the feed itself says of an event, for the live cards: its id (the
    key a card is sent once under), its clock as written ("90'+3'"), its
    sentence (how the goal was scored), its type's name and when it happened.
    Only what is there: an event of a feed that names none of them is as before."""
    kind = ke.get("type") or {}
    athlete = ((ke.get("participants") or [{}])[0].get("athlete") or {}) if ke.get("participants") else {}
    fields = {
        "id": str(ke.get("id") or ""),
        "clock": str((ke.get("clock") or {}).get("displayValue") or ""),
        "text": str(ke.get("text") or ""),
        "play_type": str(kind.get("text") or ""),
        "at": str(ke.get("wallclock") or ""),
        "player_id": str(athlete.get("id") or ""),
    }
    return {key: value for key, value in fields.items() if value}


def _parse_key_event(ke: dict[str, Any], home_id: str) -> dict[str, Any] | None:
    slug = ((ke.get("type") or {}).get("type") or "").lower()
    minute, added = _minute(ke.get("clock"))
    team_id = str((ke.get("team") or {}).get("id") or "")
    base: dict[str, Any] = {
        "type": "",
        "minute": minute,
        "added_time": added,
        "is_home": (team_id == str(home_id)) if team_id else None,
    }
    if slug.startswith("goal") or "own-goal" in slug or slug == "penalty---scored":
        base["type"] = "goal"
        base["player"] = _participant(ke, 0)
        base["assist"] = _participant(ke, 1)
        base["goal_type"] = "ownGoal" if "own" in slug else "penalty" if "penalty" in slug else "regular"
        if base["goal_type"] == "ownGoal" and base["is_home"] is not None:
            # ESPN credits the beneficiary; we store the scorer's side (see docstring)
            base["is_home"] = not base["is_home"]
        base.update(_feed_fields(ke))
        return base
    if "card" in slug:
        base["type"] = "card"
        base["player"] = _participant(ke, 0)
        if "red" in slug and ("yellow" in slug or _is_second_yellow(ke)):
            base["card_type"] = "yellowRed"
        elif "red" in slug:
            base["card_type"] = "red"
        else:
            base["card_type"] = "yellow"
        base.update(_feed_fields(ke))
        return base
    if slug == "substitution":
        base["type"] = "substitution"
        base["player_in"] = _participant(ke, 0)
        base["player_out"] = _participant(ke, 1)
        return base
    if slug == "halftime":
        base.update(type="period", period="ht", is_home=None)
        return base
    if slug in ("end-regular-time", "full-time"):
        base.update(type="period", period="ft", is_home=None)
        return base
    return None  # kickoff, delays, 2nd-half start: not events the card shows


def parse_key_events(key_events: list[dict[str, Any]], home_id: str) -> list[dict[str, Any]]:
    """live_events for one match, **newest first** (the Sofascore convention)."""
    parsed = [e for ke in key_events if (e := _parse_key_event(ke, home_id))]
    parsed.reverse()
    return parsed


# ---------------------------------------------------------------------------
# What a live card says and ``live_events`` does not hold
# ---------------------------------------------------------------------------
# Wording measured on 529 archived summaries (2025-26, 2026-27):
#   "Fourth official has announced 4 minutes of added time."      two a match, no play behind them
#   "Penalty AC Milan. Santiago Giménez draws a foul in the penalty area."
#   "Penalty conceded by X (Parma) after a foul in the penalty area." / "... with a handball in ..."
#   "VAR Decision: Penalty Bologna." / "VAR Decision: No Penalty Bologna."
#   "GOAL OVERTURNED BY VAR: Matías Soulé (Roma) scores but the goal is ruled out after a VAR review."
#   key events penalty---saved / penalty---missed / penalty---hit-woodwork
_ADDED_TIME_RE = re.compile(r"Fourth official has announced (\d+) minutes? of added time", re.I)
_PENALTY_DRAWN_RE = re.compile(r"^Penalty (.+?)\. (.+?) draws a foul in the penalty area", re.I)
_PENALTY_CONCEDED_RE = re.compile(
    r"^Penalty conceded by (.+?) \((.+?)\) (after a foul|with a hand ?ball) in the penalty area", re.I
)
_VAR_PENALTY_RE = re.compile(r"^VAR Decision: (No )?Penalty\s+(.+?)\.?\s*$", re.I)
_GOAL_OVERTURNED_RE = re.compile(r"^GOAL OVERTURNED BY VAR:?\s*(.+?) \((.+?)\) scores", re.I)
_SAVED_BY_RE = re.compile(r"saved .*? by (.+?) \(", re.I)
_PENALTY_OUTCOMES = {"penalty---saved": "saved", "penalty---missed": "missed", "penalty---hit-woodwork": "woodwork"}
# lines of one award: the foul, then the VAR decision, at most this far apart
PENALTY_LINES_WITHIN_MIN = 4


def match_teams(summary: dict[str, Any]) -> dict[str, dict[str, str]]:
    """{"home": {...}, "away": {...}}: each club's id, names, kit colour and
    crest address, as the summary's own header gives them."""
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
    out: dict[str, dict[str, str]] = {}
    for side, entry in zip(("home", "away"), _sides(comp.get("competitors") or []), strict=True):
        team = entry.get("team") or {}
        logos = team.get("logos") or []
        out[side] = {
            "id": str(team.get("id") or ""),
            "name": str(team.get("displayName") or team.get("name") or ""),
            "short": str(team.get("shortDisplayName") or team.get("name") or ""),
            "location": str(team.get("location") or ""),
            "abbreviation": str(team.get("abbreviation") or ""),
            "color": str(team.get("color") or ""),
            "alternate": str(team.get("alternateColor") or ""),
            "logo": str((logos[0] or {}).get("href") or "") if logos else "",
        }
    return out


def _side_of(name: str, teams: dict[str, dict[str, str]]) -> str | None:
    """"home" / "away" for a club as the commentary writes it ("Inter Milan",
    "Roma"), against every name the header gives the two clubs; None when it
    fits neither or both. The project's own name table answers first: in a
    Milan derby "Inter Milan" holds the other club's name whole."""
    want = _fold(name)
    if not want:
        return None
    canonical = _fold(normalize_team(name))
    listed = {
        side: {_fold(teams.get(side, {}).get(key, "")) for key in ("name", "short", "location", "abbreviation")} - {""}
        for side in ("home", "away")
    }
    for fits in (
        lambda names: want in names or canonical in {_fold(normalize_team(n)) for n in names},
        lambda names: any(len(n) >= 4 and (n in want or want in n) for n in names),
    ):
        hits = [side for side in ("home", "away") if fits(listed[side])]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return None
    return None


def _other(side: str) -> str:
    return "away" if side == "home" else "home"


def parse_notices(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """The moments of a match a card announces that are not a goal, a card or
    a substitution, oldest first. Each has a ``kind`` and a ``key`` it is
    announced once under:

    * ``added_time``: the fourth official's board (``half`` 1 / 2, ``minutes``).
    * ``penalty_awarded``: ``side`` is the club that takes it; ``player`` who
      was fouled, ``conceded_by`` and ``reason`` (foul / handball) when the
      feed says; ``var`` when the video referee gave it; ``cancelled`` when he
      took it back while its lines were still in the feed.
    * ``penalty_cancelled``: the video referee's "no penalty" over a penalty
      the referee had given (``side`` that would have taken it, ``minute``).
    * ``penalty_missed``: saved, missed or against the woodwork (``outcome``).
    * ``goal_cancelled``: a goal ruled out by the video referee (``player``,
      ``side``; ``goal_id`` is the play the feed deleted).
    """
    teams = match_teams(summary)
    notices: list[dict[str, Any]] = []
    awards: list[dict[str, Any]] = []

    def award(side: str, minute: int, clock: str) -> dict[str, Any]:
        for known in reversed(awards):
            if known["side"] == side and abs(minute - known["minute"]) <= PENALTY_LINES_WITHIN_MIN:
                return known
        new: dict[str, Any] = {
            "kind": "penalty_awarded", "key": f"penalty:{side}:{minute}", "side": side, "minute": minute,
            "clock": clock, "player": "", "conceded_by": "", "reason": "", "var": False, "cancelled": False,
        }
        awards.append(new)
        notices.append(new)
        return new

    lines = sorted(summary.get("commentary") or [], key=lambda entry: entry.get("sequence") or 0)
    for entry in lines:
        text = str(entry.get("text") or "").strip()
        clock = str((entry.get("time") or {}).get("displayValue") or "")
        minute, _ = _minute({"displayValue": clock})
        play = entry.get("play") or {}
        if m := _ADDED_TIME_RE.search(text):
            half = 1 if minute <= 45 else 2 if minute <= 90 else 3 if minute <= 105 else 4
            notices.append({"kind": "added_time", "key": f"added_time:{half}", "half": half,
                            "minutes": int(m.group(1)), "clock": clock})
        elif m := _PENALTY_DRAWN_RE.match(text):
            side = _side_of(m.group(1), teams)
            if side:
                award(side, minute, clock)["player"] = m.group(2).strip()
        elif m := _PENALTY_CONCEDED_RE.match(text):
            conceding = _side_of(m.group(2), teams)
            if conceding:
                found = award(_other(conceding), minute, clock)
                found["conceded_by"] = m.group(1).strip()
                found["reason"] = "handball" if "hand" in m.group(3).lower() else "foul"
        elif m := _VAR_PENALTY_RE.match(text):
            side = _side_of(m.group(2), teams)
            if not side:
                continue
            if m.group(1):
                # "No Penalty": the award's own lines are gone from the feed by then
                # (0 of 38 archived ones still had one), so it is a notice of its
                # own, and whoever announced the penalty knows whether to correct it.
                for known in reversed(awards):
                    if known["side"] == side and 0 <= minute - known["minute"] <= 2 * PENALTY_LINES_WITHIN_MIN:
                        known["cancelled"] = True
                        break
                if "confirmed" not in str((play.get("type") or {}).get("text") or "").lower():
                    notices.append(
                        {
                            "kind": "penalty_cancelled",
                            "key": f"penalty_cancelled:{side}:{minute}",
                            "side": side,
                            "minute": minute,
                            "clock": clock,
                        }
                    )
            else:
                award(side, minute, clock)["var"] = True
        elif m := _GOAL_OVERTURNED_RE.match(text):
            play_id = str(play.get("id") or "")
            notices.append({
                "kind": "goal_cancelled", "key": f"goal_cancelled:{play_id or entry.get('sequence')}",
                "goal_id": play_id, "player": m.group(1).strip(), "side": _side_of(m.group(2), teams) or "",
                "clock": clock, "text": text,
            })

    home_id = teams.get("home", {}).get("id", "")
    for ke in summary.get("keyEvents") or []:
        slug = ((ke.get("type") or {}).get("type") or "").lower()
        if slug not in _PENALTY_OUTCOMES:
            continue
        team_id = str((ke.get("team") or {}).get("id") or "")
        text = str(ke.get("text") or "")
        keeper = _SAVED_BY_RE.search(text)
        notices.append({
            "kind": "penalty_missed", "key": f"penalty_missed:{ke.get('id') or text[:40]}",
            "outcome": _PENALTY_OUTCOMES[slug], "player": _participant(ke, 0),
            "side": ("home" if team_id == home_id else "away") if team_id and home_id else "",
            "keeper": keeper.group(1).strip() if keeper else "",
            "clock": str((ke.get("clock") or {}).get("displayValue") or ""), "text": text,
        })
    return notices


def shirt_numbers(rosters: list[dict[str, Any]]) -> dict[str, str]:
    """{ESPN athlete id: shirt number} for both squads."""
    out: dict[str, str] = {}
    for team in rosters or []:
        for entry in team.get("roster") or []:
            athlete_id = str((entry.get("athlete") or {}).get("id") or "")
            if athlete_id and entry.get("jersey") not in (None, ""):
                out[athlete_id] = str(entry.get("jersey"))
    return out


def _fold(name: str) -> str:
    """Accent-folded lowercase: the roster says "Matìas Soulè", the event feed "Matias Soulè"."""
    return "".join(c for c in unicodedata.normalize("NFKD", name or "") if not unicodedata.combining(c)).lower().strip()


def _parse_roster_entry(entry: dict[str, Any]) -> dict[str, Any]:
    athlete = entry.get("athlete") or {}
    out: dict[str, Any] = {
        "name": athlete.get("displayName") or "",
        "short_name": athlete.get("shortName") or "",
        "position": (entry.get("position") or {}).get("abbreviation") or "",
        "jersey_number": str(entry.get("jersey") or ""),
        "substitute": not bool(entry.get("starter")),
        "subbed_in": bool(entry.get("subbedIn")),
        "subbed_out": bool(entry.get("subbedOut")),
    }
    # A stat ESPN omits is OMITTED, not zero-filled (same contract as Sofascore).
    for item in entry.get("stats") or []:
        key = _PLAYER_STAT_KEYS.get(item.get("name") or "")
        if key:
            val = _num(item.get("displayValue"))
            if val is not None:
                out[key] = val
    return out


def _minutes_played(player: dict[str, Any], events: list[dict[str, Any]], clock_minute: int) -> int | None:
    """Minutes on the pitch derived from the substitution events and the clock.

    ESPN carries no minutes per player. A starter has played the clock; a
    player subbed off played until his substitution; a sub has played since
    his; a red card stops the clock at the card. Stoppage time is ignored;
    None when the clock is unknown or the substitution event cannot be found.
    """
    if clock_minute is None:
        return None
    me = _fold(player["name"])
    # A sent-off player's clock stops at the card.
    end = clock_minute
    for e in events:
        sent_off = e.get("type") == "card" and e.get("card_type") in ("red", "yellowRed")
        if sent_off and _fold(e.get("player", "")) == me:
            end = min(end, int(e.get("minute") or clock_minute))
    if player["subbed_in"]:
        for e in events:
            if e.get("type") == "substitution" and _fold(e.get("player_in", "")) == me:
                return max(0, end - int(e.get("minute") or 0))
        return None
    if player["substitute"]:
        return 0
    if player["subbed_out"]:
        for e in events:
            if e.get("type") == "substitution" and _fold(e.get("player_out", "")) == me:
                return min(end, int(e.get("minute") or 0))
        return None
    return end


def parse_rosters(
    rosters: list[dict[str, Any]], events: list[dict[str, Any]] | None = None, clock_minute: int | None = None
) -> dict[str, list[dict[str, Any]]]:
    """live_player_stats for one match: {"home": [...], "away": [...]}."""
    out: dict[str, list[dict[str, Any]]] = {"home": [], "away": []}
    for team in rosters or []:
        side = team.get("homeAway")
        if side not in out:
            continue
        for entry in team.get("roster") or []:
            player = _parse_roster_entry(entry)
            if not player["name"]:
                continue
            minutes = _minutes_played(player, events or [], clock_minute)
            if minutes is not None:
                player["minutes_played"] = minutes
            out[side].append(player)
    return out


def score_from_events(events: list[dict[str, Any]]) -> list[int]:
    """[home, away] counted from goal events; an own goal credits the opponent."""
    home = away = 0
    for e in events:
        if e.get("type") != "goal" or e.get("is_home") is None:
            continue
        credited_home = bool(e["is_home"]) != (e.get("goal_type") == "ownGoal")
        if credited_home:
            home += 1
        else:
            away += 1
    return [home, away]


def _num(value: Any) -> Any:
    if isinstance(value, int | float):
        return value
    s = str(value or "").strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return None


def parse_boxscore(boxscore: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """live_stats for one match from ESPN's team boxscore; absent stats are omitted."""
    out: dict[str, dict[str, Any]] = {}
    per_side = boxscore_by_side(boxscore)
    for espn_key, our_key in _STAT_KEYS.items():
        h, a = per_side["home"].get(espn_key), per_side["away"].get(espn_key)
        if h is None and a is None:
            continue
        out[our_key] = {"home": h, "away": a}
    return out


def feed_position(summary: dict[str, Any]) -> int | None:
    """How far this copy of a match's summary has got: the highest ``sequence``
    of its commentary (the number of lines when none carries one), None with
    no commentary at all.

    The header's clock turns once a minute and ESPN's edge can serve a copy a
    few seconds older than the one just read: the same minute on top, a goal
    fewer in the list and on the scoreboard, which is also what a goal ruled
    out looks like. The commentary is written line after line (on the match
    recorded live on 2026-12-14, 93 copies: never a line fewer than the copy
    before, and a goal's own line in the copy that first lists the goal), so
    of two copies of one minute the one with the lower number is the older.
    """
    lines = [c for c in summary.get("commentary") or [] if isinstance(c, dict)]
    if not lines:
        return None
    numbered = [int(c["sequence"]) for c in lines if isinstance(c.get("sequence"), int | float)]
    return max(numbered) if numbered else len(lines)


def fetch_live_data_for_match(home: str, away: str, date: str | None = None) -> dict[str, Any] | None:
    """Events + team stats for one fixture, or None when ESPN has no such match.

    The league is not needed: every ACTIVE league's scoreboard (cached 60s)
    is searched by normalised team names. An inactive league's board is not
    fetched: a miss on Serie A used to cost a Premier League request too.
    """
    from config.leagues import ACTIVE_LEAGUES

    for slug in [LEAGUE_SLUGS[lg] for lg in ACTIVE_LEAGUES if lg in LEAGUE_SLUGS]:
        board = _scoreboard(slug, date)
        if not board:
            continue
        event = find_event(home, away, board)
        if not event:
            continue
        summary = _get_json(f"{_BASE}/{slug}/summary?event={event.get('id')}")
        if not summary:
            return None
        comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
        home_side, _ = _sides(comp.get("competitors") or [])
        home_id = str((home_side.get("team") or {}).get("id") or "")
        score, clock, state = _score_and_clock(comp)
        header_score = list(score) if score is not None else None
        events = parse_key_events(summary.get("keyEvents") or [], home_id)
        derived = score_from_events(events)
        if score is None:
            score = derived
        elif derived != score:
            merged = [max(score[0], derived[0]), max(score[1], derived[1])]
            if merged != score:
                log.info(
                    "ESPN header score %s trails goal events %s for %s vs %s — using %s",
                    score,
                    derived,
                    home,
                    away,
                    merged,
                )
            score = merged
        clock_minute, _ = _minute({"displayValue": clock})
        if state == "post":
            clock_minute = 90
        elif not _CLOCK_RE.search(clock or ""):
            clock_minute = 45 if clock == "HT" else None
        rosters = summary.get("rosters") or []
        player_stats = parse_rosters(rosters, events, clock_minute) if rosters else {}
        has_players = bool(player_stats.get("home") or player_stats.get("away"))
        # What only the cards read (the commentary's notices, the two clubs,
        # the shirt numbers) is read apart: a line of commentary nobody has
        # seen yet must not cost the score and the events of every tick.
        notices: list[dict[str, Any]] = []
        teams: dict[str, dict[str, str]] = {}
        position: int | None = None
        try:
            position = feed_position(summary)
            shirts = shirt_numbers(rosters)
            for goal in events:
                if goal.get("type") == "goal" and shirts.get(goal.get("player_id", "")):
                    goal["shirt"] = shirts[goal["player_id"]]
            teams = match_teams(summary)
            notices = parse_notices(summary)
        except Exception:  # noqa: BLE001 - said in the log; the score and the events go on
            log.exception("ESPN's commentary of %s vs %s could not be read for the cards", home, away)
        return {
            "espn_id": event.get("id"),
            "events": events,
            "notices": notices,
            "teams": teams,
            "header_score": header_score,
            "position": position,
            "statistics": parse_boxscore(summary.get("boxscore") or {}),
            "player_stats": player_stats if has_players else {},
            "fetched": {"events": True, "statistics": True, "player_stats": has_players},
            "score": score,
            "clock": clock,
            "state": state,
            "source": "espn",
            "fetched_at": datetime.now(UTC).isoformat(),
        }
    return None


# match key -> why this cycle produced nothing (read by live_monitor for the card)
LAST_ERRORS: dict[str, str] = {}


def fetch_live_data_for_matches(match_keys: list[str]) -> dict[str, dict[str, Any]]:
    """Live data keyed by "Home vs Away", for the monitor's slow cycle.

    A match is in the result only when ESPN answered for it this cycle: the
    monitor overwrites a match's events and stats only for keys present here,
    so an omission keeps its last good data instead of blanking it, and
    ``LAST_ERRORS`` says why.

    Until 2026-12-05 this cycle asked Sofascore first and ESPN second. Since
    the rebuild every match id on file is ESPN's, so the first request was
    ``api.sofascore.com/event/<ESPN id>/incidents``: another match or none had
    Sofascore answered, and from this machine a 403 that parked the client for
    an hour on every live window.
    """
    LAST_ERRORS.clear()
    out: dict[str, dict[str, Any]] = {}
    for match_key in match_keys:
        parts = match_key.split(" vs ", 1)
        if len(parts) != 2:
            LAST_ERRORS[match_key] = "not a 'Home vs Away' key"
            continue
        try:
            data = fetch_live_data_for_match(parts[0].strip(), parts[1].strip())
        except Exception as exc:  # noqa: BLE001 - one bad match must not sink the cycle
            log.warning("ESPN live fetch failed for %s: %s", match_key, exc)
            LAST_ERRORS[match_key] = f"ESPN error: {str(exc)[:60]}"
            continue
        if data is None:
            why = "ESPN paused after a refusal" if time.monotonic() < _backoff_until else "ESPN: no such match today"
            LAST_ERRORS[match_key] = why
            log.warning("No live data for %s this cycle (%s): keeping the last good", match_key, why)
            continue
        out[match_key] = data
    return out
