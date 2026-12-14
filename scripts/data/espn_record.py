"""The per-match record, parsed from the ESPN archive.

``scraper/espn_archive.py`` keeps every Serie A match as one raw file. This
module turns those files into rows, in the vocabularies the rest of the
pipeline already reads, so nothing downstream needs to know where a row came
from beyond its ``source`` column:

    fixtures        -> the season calendar (Sofascore event shape)
    team_stats      -> match_team_stats rows   (ALL from the boxscore; 1ST / 2ND
                       counted from the minute-stamped commentary plays)
    players         -> player_match_stats rows (the 14 stats ESPN carries; minutes
                       from the substitution events)
    incidents       -> match_incidents rows    (goals, cards, substitutions)
    shots           -> all_shots_with_xg rows  (coordinates, body part, situation,
                       outcome; ``xg`` is filled later by scripts/models/shot_xg)
    lineups         -> the matchday squad with formation and role

Everything here is PURE: summary in, rows out, no disk and no network. The
orchestration (which files to read, where rows go) lives in
``scripts/data/build_espn_record.py``.

Identity. ``match_id`` in these rows is ESPN's event id and ``player_id`` is
ESPN's athlete id, both stable integers. They share the parquets' id columns
with whatever other source wrote there, so every row says ``source: "espn"`` and
an id is only ever compared within one source.

Coordinates. ESPN serves Opta pitch coordinates in two encodings (measured on
the archive, see ``shot_xy``); both are converted to the convention the shot
tables use: ``shot_x`` = percent of pitch length from the attacked goal line
(the penalty area ends at 17), ``shot_y`` = percent of pitch width (50 = centre).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo

from config.team_names import normalize_team
from scripts.data import live_espn as le

SOURCE = "espn"
ROME = ZoneInfo("Europe/Rome")

# ESPN scoreboard status -> the calendar's status vocabulary.
_STATUS = {
    "STATUS_FULL_TIME": "finished",
    "STATUS_FINAL_AET": "finished",
    "STATUS_FINAL_PEN": "finished",
    "STATUS_SCHEDULED": "notstarted",
    "STATUS_POSTPONED": "postponed",
    "STATUS_CANCELED": "canceled",
    "STATUS_ABANDONED": "canceled",
    "STATUS_SUSPENDED": "postponed",
    "STATUS_DELAYED": "notstarted",
}

# Commentary play type -> shot outcome (the shot tables' ``shot_type``).
SHOT_OUTCOME = {
    "Goal": "goal",
    "Goal - Header": "goal",
    "Goal - Volley": "goal",
    "Goal - Free-kick": "goal",
    "Penalty - Scored": "goal",
    "Shot On Target": "save",
    "Penalty - Saved": "save",
    "Shot Off Target": "miss",
    "Penalty - Missed": "miss",
    "Shot Blocked": "block",
    "Shot Hit Woodwork": "post",
    "Penalty - Hit Woodwork": "post",
}
_PENALTY_TYPES = {"Penalty - Scored", "Penalty - Saved", "Penalty - Missed", "Penalty - Hit Woodwork"}

# Two kinds of shot carry no shot type and are read from the commentary line
# itself ("Attempt saved. Name (Team) ..."): a direct free kick that does not
# score, which ESPN types "Free Kick" like the award of one, and a shot whose
# line has no play attached at all. Measured 2026-12-04 on every archived match
# from 2014-15 on: with both, the plays count what ESPN's own boxscore counts
# for 96-100% of the sides of a season (52-81% without).
_FREE_KICK = "Free Kick"
_ATTEMPT_RE = re.compile(r"^Attempt (saved|missed|blocked)\. (.+?) \(([^()]+)\)")
_ATTEMPT_OUTCOME = {"saved": "save", "missed": "miss", "blocked": "block"}
_ASSIST_RE = re.compile(r"Assisted by (.+?)(?: with a | following a |\.)")
# Fewer typed plays than this and the commentary is text only (2010-11 and
# 2011-12): its lines are not read as shots, because the goals of those seasons
# are worded differently and some files carry another match's commentary.
MIN_TYPED_PLAYS = 10

# Opta's shot zones as the commentary words them, most specific first.
ZONES = (
    "a difficult angle and long range on the left",
    "a difficult angle and long range on the right",
    "more than 40 yards on the left wing",
    "more than 40 yards on the right wing",
    "the left side of the six yard box",
    "the right side of the six yard box",
    "a difficult angle on the left",
    "a difficult angle on the right",
    "long range on the left",
    "long range on the right",
    "the left side of the box",
    "the right side of the box",
    "the centre of the box",
    "more than 35 yards",
    "very close range",
    "outside the box",
)

_CLOCK_RE = re.compile(r"(\d+)'(?:\+(\d+)')?")
_FOUL_BY_RE = re.compile(r"^Foul by ")


def fold(name: str) -> str:
    """Accent-folded lowercase, for joining names across feeds."""
    return "".join(c for c in unicodedata.normalize("NFKD", name or "") if not unicodedata.combining(c)).lower().strip()


@dataclass(frozen=True)
class EspnMatch:
    """One calendar entry: who, when, and what ESPN says happened."""

    event_id: int
    season: str
    kickoff: datetime  # UTC
    home_team: str  # canonical repo names
    away_team: str
    home_espn_id: str
    away_espn_id: str
    home_score: int | None
    away_score: int | None
    status: str  # finished / notstarted / postponed / canceled / inprogress
    venue: str | None

    @property
    def date(self) -> str:
        """The calendar date in Italy — the date every other source files the match under."""
        return self.kickoff.astimezone(ROME).date().isoformat()

    def base(self) -> dict[str, Any]:
        return {
            "season": self.season,
            "match_id": self.event_id,
            "date": self.date,
            "round": None,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "home_score": self.home_score,
            "away_score": self.away_score,
        }


def _int(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def is_league_match(event: dict[str, Any]) -> bool:
    """False for a play-off filed under the league's slug.

    ESPN lists the 2022-23 relegation play-off (Spezia - Verona, 2023-06-11,
    ``season.slug == "relegation-playoff"``) in the same feed as the 380 league
    matches, and under the SAME home/away pairing as the league match of
    2023-03-05. A calendar keyed on the pairing kept the later one: the play-off
    replaced the real fixture. Every other slug on record is a league match
    ("regular-season" in 2022-23, "2023-24-italian-serie-a" and the like in
    the other seasons, or none), so the test is for the play-off, not for
    one spelling of "league".
    """
    slug = ((event.get("season") or {}).get("slug") or "").strip().lower()
    return "playoff" not in slug and "play-off" not in slug


def match_from_event(event: dict[str, Any], season: str) -> EspnMatch | None:
    """A scoreboard event -> EspnMatch; None when it is not a usable league fixture."""
    if not is_league_match(event):
        return None
    comp = (event.get("competitions") or [{}])[0]
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    home, away = sides.get("home"), sides.get("away")
    event_id = _int(event.get("id"))
    raw_date = event.get("date")
    if not home or not away or event_id is None or not raw_date:
        return None
    try:
        kickoff = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None
    status_type = (event.get("status") or {}).get("type") or {}
    name = status_type.get("name") or ""
    status = _STATUS.get(name)
    if status is None:
        state = (status_type.get("state") or "").lower()
        status = "finished" if status_type.get("completed") else "inprogress" if state == "in" else "notstarted"
    finished = status == "finished"
    return EspnMatch(
        event_id=event_id,
        season=season,
        kickoff=kickoff,
        home_team=normalize_team((home.get("team") or {}).get("displayName") or ""),
        away_team=normalize_team((away.get("team") or {}).get("displayName") or ""),
        home_espn_id=str((home.get("team") or {}).get("id") or ""),
        away_espn_id=str((away.get("team") or {}).get("id") or ""),
        home_score=_int(home.get("score")) if finished else None,
        away_score=_int(away.get("score")) if finished else None,
        status=status,
        venue=((comp.get("venue") or {}).get("fullName")) or None,
    )


def fixture_payload(
    match: EspnMatch, matchweek: int | None = None, half_time: tuple[int, int] | None = None
) -> dict[str, Any]:
    """The calendar entry in the Sofascore event shape every fixture reader expects."""
    home_score: dict[str, Any] = {}
    away_score: dict[str, Any] = {}
    if match.home_score is not None and match.away_score is not None:
        home_score["current"], away_score["current"] = match.home_score, match.away_score
    if half_time is not None:
        home_score["period1"], away_score["period1"] = half_time
    return {
        "id": match.event_id,
        "homeTeam": {"name": match.home_team, "id": match.home_espn_id},
        "awayTeam": {"name": match.away_team, "id": match.away_espn_id},
        "startTimestamp": int(match.kickoff.timestamp()),
        "status": {"type": match.status},
        "homeScore": home_score,
        "awayScore": away_score,
        "roundInfo": {"round": matchweek},
        "venue": match.venue,
        "source": SOURCE,
    }


# ---------------------------------------------------------------------------
# summary -> match-level facts
# ---------------------------------------------------------------------------


def half_time(summary: dict[str, Any]) -> tuple[int, int] | None:
    """(home, away) goals at half-time from the header linescores."""
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    out = []
    for side in ("home", "away"):
        lines = (sides.get(side) or {}).get("linescores") or []
        first = _int((lines[0] or {}).get("displayValue")) if lines else None
        if first is None:
            return None
        out.append(first)
    return out[0], out[1]


def boxscore(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The boxscore by side under ESPN's own stat names; a side ESPN did not record is ``{}``.

    ESPN serves a boxscore whose every stat is 0 for a match it kept no stats
    of (96 archived matches on 2026-12-04, 38 of them in 2022-23), and for ONE
    side of three more. Possession 0, passes 0 and shots 0 in a match with 19
    shots in the commentary is not a measurement, it is "not recorded", like an
    attendance of 0: every stat of that side is absent, never zero.
    """
    box = le.boxscore_by_side(summary.get("boxscore") or {})
    return {side: stats if any(stats.values()) else {} for side, stats in box.items()}


def match_facts(summary: dict[str, Any]) -> dict[str, Any]:
    """Venue, crowd, referee, formations and the boxscore by ESPN's own stat names."""
    info = summary.get("gameInfo") or {}
    venue = info.get("venue") or {}
    formations: dict[str, str | None] = {"home": None, "away": None}
    for team in summary.get("rosters") or []:
        side = team.get("homeAway")
        if side in formations:
            formations[side] = team.get("formation") or None
    attendance = _int(info.get("attendance"))
    return {
        "venue": venue.get("fullName") or None,
        "city": ((venue.get("address") or {}).get("city")) or None,
        "attendance": attendance if attendance else None,  # ESPN writes 0 for "not recorded"
        "referee": le.referee_from_summary(summary),
        "home_formation": formations["home"],
        "away_formation": formations["away"],
        "half_time": half_time(summary),
        "boxscore": boxscore(summary),
    }


# ---------------------------------------------------------------------------
# commentary plays
# ---------------------------------------------------------------------------


def _clock(play: dict[str, Any], entry: dict[str, Any] | None = None) -> tuple[int | None, int]:
    """(minute, added time) from the play's clock, else from the commentary line's own time."""
    shown = (play.get("clock") or {}).get("displayValue") or ((entry or {}).get("time") or {}).get("displayValue")
    m = _CLOCK_RE.search(shown or "")
    if not m:
        return None, 0
    return int(m.group(1)), int(m.group(2) or 0)


def _period(play: dict[str, Any], minute: int | None) -> int | None:
    number = _int((play.get("period") or {}).get("number"))
    if number in (1, 2):
        return number
    if minute is None:
        return None
    return 1 if minute <= 45 else 2


def _play_side(play: dict[str, Any], match: EspnMatch) -> bool | None:
    """True = home, False = away, None when the play names no team."""
    team = play.get("team") or {}
    team_id = str(team.get("id") or "")
    if team_id:
        if team_id == match.home_espn_id:
            return True
        if team_id == match.away_espn_id:
            return False
    return _side_named(team.get("displayName") or "", match)


def _side_named(name: str, match: EspnMatch) -> bool | None:
    """True = home, False = away, None when the name is neither club of this match."""
    if name:
        canonical = normalize_team(name)
        if canonical == match.home_team:
            return True
        if canonical == match.away_team:
            return False
    return None


def shot_zone(text: str) -> str | None:
    lowered = text.lower()
    for zone in ZONES:
        if zone in lowered:
            return zone
    return None


def shot_body_part(text: str, play_type: str) -> str:
    lowered = text.lower()
    if "header" in lowered or play_type == "Goal - Header":
        return "head"
    if "right footed" in lowered:
        return "right-foot"
    if "left footed" in lowered:
        return "left-foot"
    return "other"


def shot_situation(text: str, play_type: str) -> str:
    """The shot tables' situation vocabulary, from how the commentary words the build-up."""
    lowered = text.lower()
    if play_type in _PENALTY_TYPES:
        return "penalty"
    if play_type in ("Goal - Free-kick", _FREE_KICK) or "direct free kick" in lowered or "from a free kick" in lowered:
        return "free-kick"
    if "following a corner" in lowered:
        return "corner"
    if "following a set piece situation" in lowered:
        return "set-piece"
    if "following a fast break" in lowered:
        return "fast-break"
    if "assisted by" in lowered:
        return "assisted"
    return "regular"


def shot_wording(text: str, play_type: str) -> dict[str, Any]:
    """Everything the feed's sentence says about how a shot was taken: the
    shot table's situation / body part / zone, how the pass came and who made
    it. The one reader of that sentence: a row of the shot table and the live
    goal card (``scripts.data.live_cards.goal_wording``) both call it."""
    lowered = text.lower()
    situation = shot_situation(text, play_type)
    assist = _ASSIST_RE.search(text)
    return {
        "situation": situation,
        "body_part": shot_body_part(text, play_type),
        "zone": shot_zone(text),
        "from_cross": "with a cross" in lowered,
        "from_through_ball": "with a through ball" in lowered,
        "from_headed_pass": "with a headed pass" in lowered,
        "is_fast_break": situation == "fast-break",
        "assist": assist.group(1).strip() if assist else None,
    }


def shot_xy(x: Any, y: Any) -> tuple[float | None, float | None]:
    """ESPN play coordinates -> (shot_x, shot_y) in the shot tables' convention.

    Two encodings exist in the archive (measured 2026-12-04 on 60 matches per
    season against the penalty spot and the commentary's named zones); a play
    is classified by magnitude:

    * 0..100 (2026-27 on): raw Opta. x grows toward the attacked goal, the
      penalty spot is exactly (88.5, 50) and "the left side of the box" has a
      median y of 68. ``shot_x = 100 - x``, ``shot_y = y``.
    * 0..1 (through 2025-26): x is the distance from the attacked goal line
      over HALF the pitch, the penalty spot is exactly (0.23, 0.5) = 11.5 / 50,
      and y is MIRRORED ("the left side of the box" has a median y of 0.32).
      ``shot_x = 50 * x``, ``shot_y = 100 * (1 - y)``.

    So in both, ``shot_y`` above 50 is the attacking side's left. ESPN writes
    0 / 0 for "no position": None here, never a shot from the corner flag.
    """
    try:
        fx, fy = float(x), float(y)
    except (TypeError, ValueError):
        return None, None
    if fx == 0.0 and fy == 0.0:
        return None, None
    if fx <= 1.0 and fy <= 1.0:
        return round(50.0 * fx, 2), round(100.0 * (1.0 - fy), 2)
    return round(100.0 - fx, 2), round(fy, 2)


def athlete_ids(summary: dict[str, Any]) -> dict[str, int]:
    """{folded display name: athlete id} over both squads.

    Commentary plays name their players without an id; the squad list has it.
    A name carried by two different athletes in one match resolves to neither.
    """
    seen: dict[str, set[int]] = {}
    for team_block in summary.get("rosters") or []:
        for entry in team_block.get("roster") or []:
            athlete = entry.get("athlete") or {}
            athlete_id = _int(athlete.get("id"))
            if athlete_id is not None and athlete.get("displayName"):
                seen.setdefault(fold(athlete["displayName"]), set()).add(athlete_id)
    return {name: next(iter(found)) for name, found in seen.items() if len(found) == 1}


def _participants(play: dict[str, Any], ids: dict[str, int]) -> list[tuple[int | None, str]]:
    out = []
    for part in play.get("participants") or []:
        athlete = part.get("athlete") or {}
        name = athlete.get("displayName") or ""
        athlete_id = _int(athlete.get("id"))
        out.append((athlete_id if athlete_id is not None else ids.get(fold(name)), name))
    return out


class _Shot(NamedTuple):
    """One commentary line that is a shot, however ESPN typed it."""

    play: dict[str, Any]
    play_type: str
    text: str
    outcome: str
    is_home: bool
    attempt: re.Match[str] | None  # the line's own wording, when the shot was read from it


def _has_typed_plays(commentary: list[dict[str, Any]]) -> bool:
    typed = sum(1 for entry in commentary if ((entry.get("play") or {}).get("type") or {}).get("text"))
    return typed >= MIN_TYPED_PLAYS


def _shot(entry: dict[str, Any], match: EspnMatch, read_wording: bool) -> _Shot | None:
    """The shot a commentary line describes, or None when it describes none.

    A play with a shot type is a shot of that type. With ``read_wording`` (the
    commentary is a typed one, see ``MIN_TYPED_PLAYS``) a "Free Kick" play and
    a line with no typed play are shots too when the line is worded as an
    attempt; the outcome and the side then come from the wording.
    """
    play = entry.get("play") or {}
    play_type = (play.get("type") or {}).get("text") or ""
    text = entry.get("text") or play.get("text") or ""
    outcome = SHOT_OUTCOME.get(play_type)
    is_home = _play_side(play, match)
    attempt = None
    if outcome is None:
        if not read_wording or play_type not in ("", _FREE_KICK):
            return None
        attempt = _ATTEMPT_RE.match(text)
        if attempt is None:
            return None
        named = _side_named(attempt.group(3), match)
        # The line names the shooter's club: a play that names the other one
        # belongs to another event (3 "Free Kick" plays, all in 2012-13).
        if named is None or (is_home is not None and is_home != named):
            return None
        outcome, is_home = _ATTEMPT_OUTCOME[attempt.group(1)], named
    if is_home is None:
        return None
    return _Shot(play, play_type, text, outcome, is_home, attempt)


def _shots(commentary: list[dict[str, Any]], match: EspnMatch) -> list[_Shot | None]:
    """The shot each commentary line describes, line by line (None for a line that describes none).

    In 2012-13 and 2013-14 ESPN hung many plays on a neighbouring line: the
    shot's play sits on a line about something else ("Hand ball by ...") and
    the line that does describe the shot has no play. Read both ways that is
    one shot counted twice: 222 of the 473 lines read by their wording in
    2012-13, 143 of 355 in 2013-14, none from 2014-15 on. So a typed shot on
    a line that does not name its shooter takes with it the worded line of
    the same side, minute and man.
    """
    read_wording = _has_typed_plays(commentary)
    shots = [_shot(entry, match, read_wording) for entry in commentary]
    off_line: Counter[tuple[bool, int | None, int, str]] = Counter()
    for entry, shot in zip(commentary, shots, strict=True):
        if shot is None or shot.attempt is not None:
            continue
        people = _participants(shot.play, {})
        shooter = fold(people[0][1]) if people else ""
        if shooter and shooter not in fold(shot.text):
            off_line[(shot.is_home, *_clock(shot.play, entry), shooter)] += 1
    if not off_line:
        return shots
    for i, (entry, shot) in enumerate(zip(commentary, shots, strict=True)):
        if shot is None or shot.attempt is None:
            continue
        key = (shot.is_home, *_clock(shot.play, entry), fold(shot.attempt.group(2)))
        if off_line[key] > 0:
            off_line[key] -= 1
            shots[i] = None
    return shots


def _people_in_wording(attempt: re.Match[str], text: str, ids: dict[str, int]) -> list[tuple[int | None, str]]:
    """Shooter and assister of a line with no play behind it, from the line itself.

    The shooter stands right before his club's name, so his name is kept even
    when the squad list does not know it. The assister is cut out of running
    text: he is kept only when the squad list has him.
    """
    shooter = attempt.group(2)
    people: list[tuple[int | None, str]] = [(ids.get(fold(shooter)), shooter)]
    assist = _ASSIST_RE.search(text)
    if assist and fold(assist.group(1)) in ids:
        people.append((ids[fold(assist.group(1))], assist.group(1)))
    return people


def shot_rows(summary: dict[str, Any], match: EspnMatch) -> list[dict[str, Any]]:
    """One row per shot, in commentary order. Own goals are not shots."""
    rows: list[dict[str, Any]] = []
    ids = athlete_ids(summary)
    commentary = summary.get("commentary") or []
    for entry, shot in zip(commentary, _shots(commentary, match), strict=True):
        if shot is None:
            continue
        play, play_type, text, outcome, is_home = shot.play, shot.play_type, shot.text, shot.outcome, shot.is_home
        minute, added = _clock(play, entry)
        people = _participants(play, ids)
        if not people and shot.attempt is not None:
            people = _people_in_wording(shot.attempt, text, ids)
        shooter_id, shooter = people[0] if people else (None, "")
        assist_id, assister = people[1] if len(people) > 1 else (None, "")
        wording = shot_wording(text, play_type)
        body, situation, zone = wording["body_part"], wording["situation"], wording["zone"]
        x, y = shot_xy(play.get("fieldPositionX"), play.get("fieldPositionY"))
        if x is not None and y is not None:
            distance: float | None = round(math.hypot(x, y - 50.0), 3)
            angle: float | None = round(math.degrees(math.atan2(abs(y - 50.0), x)), 3)
        else:
            distance = angle = None
        rows.append(
            {
                "season": match.season,
                "match_id": str(match.event_id),
                "is_home": is_home,
                "player_id": shooter_id,
                "player_name": shooter,
                "shot_x": x,
                "shot_y": y,
                "gm_x": None,
                "gm_y": None,
                "gm_z": None,
                "situation": situation,
                "body_part": body,
                "shot_type": outcome,
                "xg": None,
                "xgot": None,
                "is_goal": int(outcome == "goal"),
                "time": min(minute, 90) if minute is not None else None,
                "distance": distance,
                "angle": angle,
                "is_header": int(body == "head"),
                "is_right": int(body == "right-foot"),
                "is_left": int(body == "left-foot"),
                "is_penalty": int(situation == "penalty"),
                "is_freekick": int(situation == "free-kick"),
                "is_set_piece": int(situation in ("corner", "set-piece", "free-kick")),
                "is_fast_break": int(wording["is_fast_break"]),
                "xg_predicted": None,
                "source": SOURCE,
                # what only this feed says about the shot
                "minute": minute,
                "added_time": added,
                "period": _period(play, minute),
                "zone": zone,
                "from_cross": int(wording["from_cross"]),
                "from_through_ball": int(wording["from_through_ball"]),
                "from_headed_pass": int(wording["from_headed_pass"]),
                "assist_player_id": assist_id,
                "assist_player_name": assister or None,
            }
        )
    return rows


def _empty_period() -> dict[str, int]:
    return {
        "total_shots": 0,
        "shots_on_target": 0,
        "blocked_shots": 0,
        "shots_off_target": 0,
        "shots_woodwork": 0,
        "goals": 0,
        "corners": 0,
        "fouls": 0,
        "offsides": 0,
        "yellow_cards": 0,
        "red_cards": 0,
    }


def period_counts(summary: dict[str, Any], match: EspnMatch) -> dict[tuple[int, bool], dict[str, int]] | None:
    """Per (period, is_home) counts from the commentary plays.

    None when the commentary has no typed plays (seasons before 2013-14): a
    half with nothing counted would otherwise read as a half with no shots.
    """
    counts = {(p, side): _empty_period() for p in (1, 2) for side in (True, False)}
    commentary = summary.get("commentary") or []
    typed = 0
    # the same reading of the lines as the shot table's: a half counts the shots that table holds
    for entry, shot in zip(commentary, _shots(commentary, match), strict=True):
        play = entry.get("play") or {}
        play_type = (play.get("type") or {}).get("text") or ""
        if not play_type and shot is None:
            continue
        minute, _ = _clock(play, entry)
        period = _period(play, minute)
        is_home = shot.is_home if shot is not None else _play_side(play, match)
        if period is None or is_home is None:
            continue
        if play_type:
            typed += 1
        bucket = counts[(period, is_home)]
        if shot is not None:
            outcome = shot.outcome
            bucket["total_shots"] += 1
            if outcome in ("goal", "save"):
                bucket["shots_on_target"] += 1
            elif outcome == "block":
                bucket["blocked_shots"] += 1
            elif outcome == "post":
                bucket["shots_woodwork"] += 1
                bucket["shots_off_target"] += 1
            else:
                bucket["shots_off_target"] += 1
            if outcome == "goal":
                bucket["goals"] += 1
        elif play_type == "Corner Awarded":
            bucket["corners"] += 1
        elif play_type == "Foul" and _FOUL_BY_RE.match(entry.get("text") or ""):
            bucket["fouls"] += 1
        elif play_type == "Offside":
            bucket["offsides"] += 1
        elif play_type == "Yellow Card":
            bucket["yellow_cards"] += 1
        elif play_type == "Red Card":
            bucket["red_cards"] += 1
    return counts if typed >= MIN_TYPED_PLAYS else None


def team_stat_rows(summary: dict[str, Any], match: EspnMatch) -> list[dict[str, Any]]:
    """match_team_stats rows: ALL from the boxscore, 1ST / 2ND from the plays.

    A boxscore ESPN served and did not fill in (``boxscore``) still gives the
    two ALL rows, every stat empty: the match's xG is rolled up onto them later.
    """
    box = boxscore(summary)
    rows: list[dict[str, Any]] = []
    has_box = any(le.boxscore_by_side(summary.get("boxscore") or {}).values())
    for is_home, side in ((True, "home"), (False, "away")):
        team = match.home_team if is_home else match.away_team
        opponent = match.away_team if is_home else match.home_team
        if not has_box:
            continue
        stats = box[side]
        on_target, total, blocked = stats.get("shotsOnTarget"), stats.get("totalShots"), stats.get("blockedShots")
        off_target = None
        if total is not None and on_target is not None:
            off_target = max(0, int(total) - int(on_target) - int(blocked or 0))
        rows.append(
            {
                **match.base(),
                "period": "ALL",
                "team": team,
                "opponent": opponent,
                "is_home": is_home,
                "possession": stats.get("possessionPct"),
                "total_shots": total,
                "shots_on_target": on_target,
                "shots_off_target": off_target,
                "blocked_shots": blocked,
                "corners": stats.get("wonCorners"),
                "fouls": stats.get("foulsCommitted"),
                "offsides": stats.get("offsides"),
                "gk_saves": stats.get("saves"),
                "yellow_cards": stats.get("yellowCards"),
                "red_cards": stats.get("redCards"),
                "total_passes": stats.get("totalPasses"),
                "accurate_passes": stats.get("accuratePasses"),
                "total_crosses": stats.get("totalCrosses"),
                "accurate_crosses": stats.get("accurateCrosses"),
                "total_long_balls": stats.get("totalLongBalls"),
                "accurate_long_balls": stats.get("accurateLongBalls"),
                "total_tackles": stats.get("totalTackles"),
                "tackles_won": stats.get("effectiveTackles"),
                "interceptions": stats.get("interceptions"),
                "clearances": stats.get("effectiveClearance"),
                "penalty_goals": stats.get("penaltyKickGoals"),
                "penalty_shots": stats.get("penaltyKickShots"),
                "xg": None,
                "source": SOURCE,
            }
        )
    periods = period_counts(summary, match)
    if periods is not None:
        for (period, is_home), c in sorted(periods.items(), key=lambda kv: (kv[0][0], not kv[0][1])):
            team = match.home_team if is_home else match.away_team
            opponent = match.away_team if is_home else match.home_team
            rows.append(
                {
                    **match.base(),
                    "period": "1ST" if period == 1 else "2ND",
                    "team": team,
                    "opponent": opponent,
                    "is_home": is_home,
                    "total_shots": c["total_shots"],
                    "shots_on_target": c["shots_on_target"],
                    "shots_off_target": c["shots_off_target"],
                    "blocked_shots": c["blocked_shots"],
                    "corners": c["corners"],
                    "fouls": c["fouls"],
                    "offsides": c["offsides"],
                    "yellow_cards": c["yellow_cards"],
                    "red_cards": c["red_cards"],
                    "xg": None,
                    "source": SOURCE,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# squads
# ---------------------------------------------------------------------------


def position_group(abbreviation: str) -> str | None:
    """ESPN's formation slot ("CD-L", "RCF", "AM", "G", "SUB") -> G / D / M / F.

    A substitute is listed as "SUB" whatever he plays: None here, and the
    builder fills it from the slots the same player starts in elsewhere.
    """
    code = (abbreviation or "").upper().split("-")[0]
    if not code or code == "SUB":
        return None
    if code in ("G", "GK"):
        return "G"
    if code in ("SW", "LWB", "RWB") or code.endswith(("D", "B")):
        return "D"
    if code.endswith("M"):
        return "M"
    if code.endswith(("F", "W")) or code in ("ST", "SS"):
        return "F"
    return None


def _minutes(starter: bool, came_on: int | None, went_off: int | None, sent_off: int | None, length: int = 90) -> int:
    """Minutes on the pitch on a 90-minute clock; a late substitute gets at least 1."""
    start = 0 if starter else came_on
    if start is None:
        return 0
    end = length
    for stop in (went_off, sent_off):
        if stop is not None:
            end = min(end, stop)
    return max(1, end - start)


def _event_minutes(
    summary: dict[str, Any],
) -> tuple[dict[str, int], dict[str, int], dict[str, int], set[tuple[str, bool | None]]]:
    """({folded name: minute came on}, {went off}, {sent off}, {(folded name,
    is_home) sent off for a second yellow}) from the key events."""
    came_on: dict[str, int] = {}
    went_off: dict[str, int] = {}
    sent_off: dict[str, int] = {}
    two_cautions: set[tuple[str, bool | None]] = set()
    for ev in le.parse_key_events(summary.get("keyEvents") or [], le._home_id(summary)):
        minute = min(int(ev.get("minute") or 0), 90)
        if ev.get("type") == "substitution":
            if ev.get("player_in"):
                came_on.setdefault(fold(ev["player_in"]), minute)
            if ev.get("player_out"):
                went_off.setdefault(fold(ev["player_out"]), minute)
        elif ev.get("type") == "card" and ev.get("card_type") in ("red", "yellowRed"):
            if ev.get("player"):
                sent_off.setdefault(fold(ev["player"]), minute)
                if ev.get("card_type") == "yellowRed":
                    two_cautions.add((fold(ev["player"]), ev.get("is_home")))
    return came_on, went_off, sent_off, two_cautions


def _stat_map(entry: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in entry.get("stats") or []:
        name = item.get("name")
        value = item.get("value")
        if value is None:
            value = le._num(item.get("displayValue"))
        if name:
            out[name] = value
    return out


ELEVEN = 11


def _listed(entry: dict[str, Any]) -> tuple[int | None, str]:
    athlete = entry.get("athlete") or {}
    return _int(athlete.get("id")), athlete.get("displayName") or athlete.get("fullName") or ""


def _slot(entry: dict[str, Any]) -> str | None:
    return ((entry.get("position") or {}).get("abbreviation")) or None


def roster_entries(
    roster: list[dict[str, Any]], came_on: dict[str, int], went_off: dict[str, int]
) -> list[tuple[dict[str, Any], bool]]:
    """One (entry, started) per athlete of a side's roster, in the feed's order.

    The roster contradicts itself in two ways, each settled by another part of
    the same summary (measured on the whole archive, 12,424 sides, 2026-12-05):

    - the same athlete is listed twice, 788 times: in 2010-11 and 2011-12 a man
      of the eleven is on the bench list too, and 20 keepers of 2018-19 are
      there twice word for word. He is one man; every table had two rows of
      him, and a season's minutes, saves and appearances counted both
      (Handanovic 2018-19: 39 appearances in 38 matches).
    - a side is listed with more than eleven starters, 329 times (up to 16),
      nearly all in those two seasons. Two kinds of men are in the list who
      did not start, and the summary names both:

      * the men a substitution brought on: flagged ``subbedIn``, and the key
        events have them coming on;
      * the men who did not play: no appearance in their own stats and nobody
        replaced them (the man the club had sold in January, the second keeper,
        a second man in one place of the formation). When there are more of
        these than the side is over by, the ones in a place of the formation
        that another starter holds too are the ones dropped (4 sides: Matri
        played ninety minutes for Cagliari with an appearance count of 0).

      That leaves eleven on 322 of the 329. The other seven keep twelve
      (six of 2016-17 are twelve different men who all played).

    **A side listed with eleven is left as the feed has it.** A starter can be
    flagged ``subbedIn`` and be named coming on: a match stopped and finished
    another day has its first eleven go off and come back on (Fiorentina v
    Inter, December 2024). Read as substitutes, both sides of that match had
    nine starters. And the evidence never takes a side under eleven: an idle
    man is dropped only into a place the men brought on left over, and more
    men named coming on than the side is over by leaves the flags as they are.
    """
    listings: dict[int, list[dict[str, Any]]] = {}
    for entry in roster:
        athlete_id, name = _listed(entry)
        if not name or athlete_id is None:
            continue
        listings.setdefault(athlete_id, []).append(entry)

    eleven = {
        i: next(e for e in es if e.get("starter")) for i, es in listings.items() if any(e.get("starter") for e in es)
    }
    over = len(eleven) - ELEVEN
    benched: set[int] = set()
    if over > 0:
        brought_on: set[int] = set()
        idle: set[int] = set()
        for i, entry in eleven.items():
            key = fold(_listed(entry)[1])
            replaced = key in went_off or any(e.get("subbedOut") for e in listings[i])
            if entry.get("subbedIn") and key in came_on and not (key in went_off and went_off[key] < came_on[key]):
                brought_on.add(i)
            elif not replaced and not any(_stat_map(e).get("appearances") for e in listings[i]):
                idle.add(i)
        # The men brought on come first: their evidence is an event. The idle
        # men fill only the places still over, and when the summary cannot say
        # which of them (more left than places, even among those sharing a
        # place) none is dropped: the men brought on still are.
        places = over - len(brought_on)
        if places <= 0:
            idle = set()
        elif len(idle) > places:
            held = Counter(_slot(e) for e in eleven.values())
            idle = {i for i in idle if held[_slot(eleven[i])] > 1}
            if len(idle) > places:
                idle = set()
        benched = brought_on | idle
        if len(eleven) - len(benched) < ELEVEN:
            # more men named coming on than the side is over by
            benched = set()

    out: list[tuple[dict[str, Any], bool]] = []
    for i, entries in listings.items():
        started = i in eleven and i not in benched
        if started:
            out.append((eleven[i], True))
        else:
            # His bench listing when he has one: it is the one that says SUB.
            out.append((next((e for e in entries if not e.get("starter")), entries[0]), False))
    return out


def squad_rows(summary: dict[str, Any], match: EspnMatch) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(player_match_stats rows for everyone who played, lineup rows for the whole squad).

    One row per athlete in each: see ``roster_entries``."""
    came_on, went_off, sent_off, two_cautions = _event_minutes(summary)
    # No key events at all = nobody can say how a man was sent off: blank, not "no".
    has_events = bool(summary.get("keyEvents"))
    players: list[dict[str, Any]] = []
    lineups: list[dict[str, Any]] = []
    for team_block in summary.get("rosters") or []:
        side = team_block.get("homeAway")
        if side not in ("home", "away"):
            continue
        is_home = side == "home"
        team = match.home_team if is_home else match.away_team
        opponent = match.away_team if is_home else match.home_team
        formation = team_block.get("formation") or None
        for entry, starter in roster_entries(team_block.get("roster") or [], came_on, went_off):
            athlete = entry.get("athlete") or {}
            name = athlete.get("displayName") or athlete.get("fullName") or ""
            athlete_id = _int(athlete.get("id"))
            subbed_in = bool(entry.get("subbedIn"))
            detail = ((entry.get("position") or {}).get("abbreviation")) or None
            shirt = _int(entry.get("jersey"))
            lineups.append(
                {
                    "match_id": match.event_id,
                    "season": match.season,
                    "date": match.date,
                    "team": team,
                    "is_home": is_home,
                    "formation": formation,
                    "player_id": athlete_id,
                    "player_name": name,
                    "shirt_number": shirt,
                    "role": "starter" if starter else "sub",
                    "position": position_group(detail or ""),
                    "position_detail": detail,
                    "formation_place": _int(entry.get("formationPlace")),
                    "source": SOURCE,
                }
            )
            stats = _stat_map(entry)
            played = starter or subbed_in or bool(stats.get("appearances"))
            if not played:
                continue
            key = fold(name)
            minutes = _minutes(
                starter, came_on.get(key), went_off.get(key) if (starter or subbed_in) else None, sent_off.get(key)
            )
            if not starter and key not in came_on:
                # Came on, but the feed has no substitution event for him: minutes unknown.
                minutes_value: int | None = None
            else:
                minutes_value = minutes
            players.append(
                {
                    **match.base(),
                    "team": team,
                    "opponent": opponent,
                    "is_home": is_home,
                    "player_id": athlete_id,
                    "player_name": name,
                    "position": position_group(detail or ""),
                    "position_detail": detail,
                    "shirt_number": shirt,
                    "is_starter": starter,
                    "minutes": minutes_value,
                    "goals": stats.get("totalGoals"),
                    "assists": stats.get("goalAssists"),
                    "total_shots": stats.get("totalShots"),
                    "shots_on_target": stats.get("shotsOnTarget"),
                    "fouls": stats.get("foulsCommitted"),
                    "was_fouled": stats.get("foulsSuffered"),
                    "offsides": stats.get("offsides"),
                    "saves": stats.get("saves"),
                    "yellow_cards": stats.get("yellowCards"),
                    "red_cards": stats.get("redCards"),
                    # Sent off for two cautions. The feed's own yellowCards for such a
                    # match is 0 on some rows and 1 on others; neither caution counts
                    # toward the season's ban (see lineup_predictor).
                    "second_yellow": (
                        int((key, is_home) in two_cautions or (key, None) in two_cautions) if has_events else None
                    ),
                    "own_goals": stats.get("ownGoals"),
                    "goals_conceded": stats.get("goalsConceded") if position_group(detail or "") == "G" else None,
                    "shots_faced": stats.get("shotsFaced") if position_group(detail or "") == "G" else None,
                    "xg": None,
                    "xa": None,
                    "source": SOURCE,
                }
            )
    return players, lineups


# ---------------------------------------------------------------------------
# incidents
# ---------------------------------------------------------------------------


def incident_rows(summary: dict[str, Any], match: EspnMatch) -> list[dict[str, Any]]:
    """match_incidents rows (goal / card / substitution), ids resolved to athlete ids.

    ``live_espn.incident_rows_from_summary`` owns the row shape and the side
    convention (a goal row's ``is_home`` is the side CREDITED); this adds the
    athlete id where the squad list knows the name.
    """
    rows = le.incident_rows_from_summary(summary, match.event_id)
    if not rows:
        return rows
    ids = athlete_ids(summary)
    for row in rows:
        # No season column: the table's readers join the season in from the id
        # mapping, and a second "season" turned that join into season_x / season_y.
        for name_col, id_col in (("player_name", "player_id"), ("player_in_name", "player_in_id")):
            name = row.get(name_col)
            if name and fold(name) in ids:
                row[id_col] = str(ids[fold(name)])
    return rows


def parse_summary(summary: dict[str, Any], match: EspnMatch) -> dict[str, Any]:
    """Every table's rows for one match."""
    players, lineups = squad_rows(summary, match)
    return {
        "facts": match_facts(summary),
        "team_stats": team_stat_rows(summary, match),
        "players": players,
        "lineups": lineups,
        "incidents": incident_rows(summary, match),
        "shots": shot_rows(summary, match),
    }
