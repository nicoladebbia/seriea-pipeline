#!/usr/bin/env python3
"""Who starts: a start probability for every squad member, from the match record.

Writes ``data/upcoming/lineup_predictions.json``: for each club with a fixture,
the eleven most likely to start its next match, the bench behind them, the
formation and who is banned or listed injured. The pages, the Telegram cards
and the player-prop engine read that file (a predicted starter is priced
P(starts) x starter + (1 - P(starts)) x substitute).

It reads tables that are already on disk and opens no site itself:

- the match record (``scripts/data/build_espn_record.py``): the league's
  matchday squads with who started, in which formation and where
  (``data/external/espn/lineups.parquet``) and the minutes and cards of the
  player table;
- the same clubs' sheets OUTSIDE the league (``cup_lineups.parquet``, built
  by the same job from ESPN's summaries: Coppa Italia, the UEFA cups, the
  Supercoppa, friendlies). Who was rested on Wednesday, who the manager played
  in August: the league's own sheets cannot say either;
- the press's probable line-ups (``data/external/gazzetta/press_lineups.parquet``,
  ``scripts/data/press_lineups.py``: La Gazzetta's page as captured before
  each round, every name joined to a player id of the record). The one source
  that knows what is not in any record yet: a knock in training, a choice the
  manager announced.

The predictor this replaces (2,600 lines) read one Sofascore JSON per match,
which no longer exist: no line-up had been predicted since the 2026-12
rebuild, and its start% was overconfident in every bucket the one time it was
measured (a predicted eleven at 92% started 74% of the time).

The model
---------
One gradient-boosted classifier on what was known BEFORE the match
(``ClubHistory.rows``, the one row builder for a played match and a fixture):

- habits: how often and how long the man played in the club's last ten league
  matches and its last thirty (recent ones weigh more), whether he started the
  last one and the one before, how many squads in a row he has missed, his
  share of the club's starts at his line, his line;
- the last match in detail: a red card or a caution that carries a ban
  (``is_ban_count``), taken off early, came on, the days since;
- the matches outside the league since the last league match (started,
  minutes, rested on the bench), the minutes of the last 7 and 14 days in
  every competition, the days since he last started anywhere;
- the pre-season, in a season's first weeks: who started the friendlies, the
  later ones weighing more. A man the club has named only there is a candidate
  (a new signing has no league sheet at the club).

It is fitted at run time on every played match since 2017-18: no model file,
nothing to go stale. An input is BLANK where its source is silent (a season
with no sheet outside the league on file is not a season without a tie), and an
input blank on every training row is left out of the fit (``StartModel``).

A second model reads the press on top of those inputs (``PRESS_FEATURES``: in
the page's eleven, on its bench, listed as out, the share of a place two men
contest, how long before the kickoff the page was read). It is trained at
several distances from the kickoff and served at the newest capture, and only
while the backtest says it beats the record's own model on the same
club-matches (``press.ships`` in the gate file, ``read_press_gate``). Until
then the page's eleven is listed beside ours in the file and moves nothing. A
man the page lists as unavailable or banned is left out only while the same
file says such men do not start and that leaving them out costs no eleven
(``press.out_rule``).

A club's SECOND upcoming fixture has an unplayed match in front of it. It gets
its own model (``AFTER``): history up to the last played match, no ban (it is
served in the match between), marked ``provisional`` in the file. So is an
eleven with a cup tie still to play before its fixture (``ties_before``): the
tie's sheet is one of the inputs, and the file is made again once it is played.

Measured, not assumed (``validate``; read ``data/models/lineup/backtest.json``,
never a number written here): walk-forward, fitted on the seasons before each
test season, scored against "the eleven that started last time start again".
The gate is the repo's own (skill >= 0.02 and a paired z >= 2.5 with the
club-match as the unit). **No passed gate, no start probability in the file**:
the eleven is still listed, and the prop engine prices it as it prices the last
eleven.

What is a rule and not a measurement, and says so on every row it touches: a
player on Transfermarkt's injury list (the daily snapshot under
``data/external/injuries/``, at most ``INJURY_MAX_AGE_DAYS`` old) is left out
of the eleven with the list's own reason. The pitch slot of a predicted starter
(``position_label``) is the place he most often held, for display; nobody
scores it.

Run:  python -m scripts.prediction.lineup_predictor            (predict)
      python -m scripts.prediction.lineup_predictor --validate (backtest)
"""

from __future__ import annotations

import json
import logging
import math
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config.settings import DATA_DIR, atomic_write_json
from scripts.utils.match_timing import now_utc

log = logging.getLogger(__name__)

LINEUPS_PATH = DATA_DIR / "external" / "espn" / "lineups.parquet"
PLAYER_STATS_PATH = DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet"
PLAYERS_PATH = DATA_DIR / "external" / "espn" / "players.parquet"
CUP_LINEUPS_PATH = DATA_DIR / "external" / "espn" / "cup_lineups.parquet"
PRESS_PATH = DATA_DIR / "external" / "gazzetta" / "press_lineups.parquet"
INJURIES_DIR = DATA_DIR / "external" / "injuries"
FIXTURES_PATH = DATA_DIR / "upcoming" / "predictions.json"
OUT_PATH = DATA_DIR / "upcoming" / "lineup_predictions.json"
ARCHIVE_DIR = DATA_DIR / "lineup_history"
# a match the fixture list no longer holds keeps its entry on its day and the day after
KEEP_SAID_DAYS = 1
BACKTEST_PATH = DATA_DIR / "models" / "lineup" / "backtest.json"

WINDOW = 10  # club matches a man's habits are read from
DECAY = 0.75  # weight of a match relative to the one after it
TRAIN_FROM = "2017-2018"
# The cautions of a season that carry a one-match ban, and every one after the
# last (Codice di Giustizia Sportiva, art. 19). The record agrees where it has
# cases (``validate`` writes them under ``bans``): after a 5th or 10th caution
# a man starts the next match 1-3% of the time and after a 14th 2 times in 7,
# against 75-90% after any other; nobody in it has reached a 17th. "Every
# fifth" was the first reading and put the third ban at 15.
# The two cautions of a sending-off do NOT count (``second_yellow``): counted,
# the men who had one started 40% of the matches after their "5th"; left out, 3%.
YELLOW_BAN_COUNTS = (5, 10, 14, 17, 19)
SHORT_REST_DAYS = 4
LONG_GAP_DAYS = 60
REST_CAP_DAYS = 30
SLOT_WINDOW = 20  # club matches a man's usual place is read from
BENCH_SIZE = 12
OUT_OF_LINE = 0.25  # weight of a man's probability in a place of a line he has not started in
INJURY_MAX_AGE_DAYS = 2  # an older list says nothing about today
SKILL_GATE = 0.02
Z_GATE = 2.5
MIN_GATE_MATCHES = 200

SLOW_WINDOW = 30  # club matches of the slower average
SLOW_DECAY = 0.93
CUP_LOOKBACK_DAYS = 70  # how far back a sheet outside the league is read
CUP_CANDIDATE_DAYS = 45  # a man the club named outside the league this lately is a candidate
ALL_COMPS_LEAGUE = 6  # league matches merged with the cup ties for "the last days, every competition"
PRESEASON_GAP_DAYS = 40  # a longer gap since the club's last league match is a summer
PRESEASON_DAYS = 50  # friendlies this close to the opener are the pre-season
PRESEASON_DECAY = 0.8
NO_START_DAYS = 60  # "has not started lately" is capped here
PRESS_MIN_IDENTIFIED = 9  # of the page's eleven, the men the record can name; fewer and the capture is not used
PRESS_LEAD_CAP_H = 192.0
# of a match's captures, the newest in each of these bands of hours before the kickoff is a training row
PRESS_LEAD_BANDS_H = ((1.5, 18.0), (18.0, 42.0), (42.0, 90.0), (90.0, PRESS_LEAD_CAP_H))
PRESS_OUT_RULE_MAX = 0.05  # the page's "unavailable" is a rule only while this few of them started
PRESS_OUT_RULE_MIN_N = 100

NEXT, AFTER = 1, 2  # horizons: the club's next match, and the one after it

_HABITS = [
    "ew_start",
    "ew_squad",
    "ew_min",
    "last_start",
    "last_squad",
    "last_min",
    "start2",
    "absent",
    "rest_days",
    "short_rest",
    "long_gap",
    "prev_share",
    "k_hist",
    "gk",
    "line_d",
    "line_m",
    "line_f",
]
# a longer memory than the last ten: the season so far, a slow average, runs
_MEMORY = [
    "seas_k",
    "seas_start",
    "seas_squad",
    "slow_start",
    "slow_squad",
    "start_when_named",
    "starts3",
    "starts5",
    "streak_start",
    "streak_bench",
    "min_when_started",
]
# what he did in the club's last league match
_LAST = ["last_goals", "last_sub_on", "last_unused", "last_off_early", "xg10"]
# the sheets outside the league (cup, Europe): who played the tie since the last league match
_CUPS = [
    "mid_n",
    "mid_start",
    "mid_min",
    "mid_named",
    "mid_any_start",
    "min_7d",
    "min_14d",
    "starts_all3",
    "named_all3",
    "days_since_start",
    "days_since_played",
]
# the friendlies before a season's first matches
_PRESEASON = ["pre_n", "pre_start", "pre_min", "pre_named", "pre_last_start"]
# what the press's probable line-up said of him, and how long before the kickoff
_PRESS = ["pr_xi", "pr_bench", "pr_out", "pr_listed", "pr_share", "pr_lead_h"]
_RECORD = _HABITS + _MEMORY + _LAST + _CUPS + _PRESEASON
FEATURES: dict[int, list[str]] = {
    NEXT: _RECORD + ["red_last", "red_before", "yel_ban"],
    # the ban is served in the match between, and that match is not played yet
    AFTER: _RECORD,
}
# the same row with the press beside it: a second model, served only while its own gate passes.
# Tried 2026-12-07 on the 236 club-matches the gate scored that day (fitted on 200 with a capture):
# weighting the press rows x5 or x25, or a small model stacked on the record model's number, were not
# told apart from this one (best +0.085 of the eleven, z 2.2); fitting on the press rows alone was worse
# (z -2.8). ``eleven_vs_own`` in the gate file is this model's eleven beside the page's own: the number
# to watch, not a gate.
PRESS_FEATURES = FEATURES[NEXT] + _PRESS

_LINE_CODE = {"G": 1, "D": 2, "M": 3, "F": 4}
_CODE_LINE = {v: k for k, v in _LINE_CODE.items()}
# ESPN's place in the formation -> the pitch label the pages draw (web/templates/team.html PITCH_POSITIONS)
_SLOT_LABEL = {
    "G": "GK",
    "CD-L": "LCB",
    "CD-R": "RCB",
    "CD": "CB",
    "SW": "CB",
    "LB": "LB",
    "RB": "RB",
    "LM": "LM",
    "RM": "RM",
    "CM-L": "LCM",
    "CM-R": "RCM",
    "CM": "CM",
    "DM": "CDM",
    "AM": "CAM",
    "AM-L": "LAM",
    "AM-R": "RAM",
    "F": "ST",
    "CF": "ST",
    "CF-L": "LS",
    "CF-R": "RS",
    "LCF": "LS",
    "RCF": "RS",
    "LF": "LW",
    "RF": "RW",
}
_SLOT_LINE = {
    "G": "G",
    "CD-L": "D",
    "CD-R": "D",
    "CD": "D",
    "SW": "D",
    "LB": "D",
    "RB": "D",
    "LM": "M",
    "RM": "M",
    "CM-L": "M",
    "CM-R": "M",
    "CM": "M",
    "DM": "M",
    "AM": "M",
    "AM-L": "M",
    "AM-R": "M",
    "F": "F",
    "CF": "F",
    "CF-L": "F",
    "CF-R": "F",
    "LCF": "F",
    "RCF": "F",
    "LF": "F",
    "RF": "F",
}
_LINE_LABEL = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}


class LineupRecordUnusable(ValueError):
    """The match record cannot be read as matchday squads; the message says why."""


# Letters with no accent to strip: NFKD leaves them whole, and the two feeds
# spell them differently (Transfermarkt "Yıldız", ESPN "Yildiz").
_PLAIN = str.maketrans({"ı": "i", "İ": "I", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe"})  # fmt: skip


def _fold(name: Any) -> str:
    text = unicodedata.normalize("NFKD", str(name or "").translate(_PLAIN))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).lower().replace(".", " ").split())


def _follows(season: str, earlier: str) -> bool:
    """Is ``season`` the one straight after ``earlier``?"""
    try:
        return int(str(season)[:4]) == int(str(earlier)[:4]) + 1
    except ValueError:
        return False


def _each(frame: pd.DataFrame) -> Iterator[Any]:
    """The frame's rows as named tuples."""
    return frame.itertuples()


def _season_of(day: pd.Timestamp) -> str:
    year = day.year if day.month >= 7 else day.year - 1
    return f"{year}-{year + 1}"


# =============================================================================
# THE RECORD AS MATCHDAY SQUADS
# =============================================================================

_SQUAD_COLS = (
    "match_id",
    "season",
    "date",
    "team",
    "formation",
    "player_id",
    "player_name",
    "shirt_number",
    "role",
    "position",
    "position_detail",
    "formation_place",
)


_STAT_KEYS = ("match_id", "team", "player_id")
_STAT_COLS = ("minutes", "goals", "xg", "yellow_cards", "red_cards", "second_yellow")


def is_ban_count(count: Any) -> Any:
    """Does the caution that made a man's season count ``count`` carry a ban?
    A number or an array of them."""
    return np.isin(count, YELLOW_BAN_COUNTS) | (np.asarray(count) > YELLOW_BAN_COUNTS[-1])


def cautions_to_ban(count: int) -> int:
    """How many more cautions until the next one that carries a ban."""
    return next((c for c in YELLOW_BAN_COUNTS if c > count), count + 1) - count


def load_squads(
    lineups_path: Path | None = None, stats_path: Path | None = None, players_path: Path | None = None
) -> pd.DataFrame:
    """One row per man per matchday squad: started or on the bench, where, for
    how long, with which cards. A man named on the sheet who never came on has
    no row in the player table: zero minutes, no card."""
    lineups_path, stats_path = lineups_path or LINEUPS_PATH, stats_path or PLAYER_STATS_PATH
    players_path = players_path or PLAYERS_PATH
    for path in (lineups_path, stats_path):
        if not path.exists():
            raise LineupRecordUnusable(f"{path.name} is not on disk (run scripts.data.build_espn_record)")
    squads = pd.read_parquet(lineups_path)
    missing = [c for c in _SQUAD_COLS if c not in squads.columns]
    if missing:
        raise LineupRecordUnusable(f"{lineups_path.name} has no column {', '.join(missing)}")
    # a column the file does not have is named here, not left to "no predicted eleven"
    have = set(pq.read_schema(stats_path).names)
    gone = [c for c in _STAT_KEYS + _STAT_COLS if c not in have]
    if gone:
        raise LineupRecordUnusable(
            f"{stats_path.name} has no column {', '.join(gone)} (run scripts.data.build_espn_record --full)"
        )
    stats = pd.read_parquet(stats_path, columns=list(_STAT_KEYS + _STAT_COLS))
    listed = None
    if players_path.exists():
        try:
            listed = pd.read_parquet(players_path, columns=["player_id", "listed_position"])
        except (OSError, ValueError, KeyError) as exc:
            log.warning("line-ups: %s is unreadable (%s): a man no sheet gives a line has none", players_path.name, exc)
    return squads_frame(squads, stats, listed)


def squads_frame(squads: pd.DataFrame, stats: pd.DataFrame, listed: pd.DataFrame | None = None) -> pd.DataFrame:
    """``listed``: the line each man's profile gives him (player_id,
    listed_position). One sheet row in nine of a substitute has no line (ESPN
    writes "SUB"); a man every sheet lists that way, a third keeper above all,
    takes his profile's."""
    squads = squads[list(_SQUAD_COLS)].drop_duplicates(["match_id", "team", "player_id"]).copy()
    if listed is not None and len(listed):
        profile = listed.drop_duplicates("player_id").set_index("player_id")["listed_position"]
        squads["listed_position"] = squads["player_id"].map(profile)
    else:
        squads["listed_position"] = None
    squads["date"] = pd.to_datetime(squads["date"])
    squads["started"] = (squads["role"] == "starter").astype(float)
    stats = stats.drop_duplicates(["match_id", "team", "player_id"])
    squads = squads.merge(stats, on=["match_id", "team", "player_id"], how="left")
    for col in _STAT_COLS:
        # a blank ``second_yellow`` (a match with no key events) leaves the caution counted
        squads[col] = pd.to_numeric(squads[col], errors="coerce").fillna(0.0)
    # A caution that counts toward the ban, and the man's running count of them in
    # the season, that match included. The count is HIS, not the club's: a man who
    # changes club in January keeps it (29 bans since 2017-18 fell on a count a
    # club-by-club tally had lower, and none of those men started the next match).
    squads["caution"] = np.where(squads["second_yellow"] > 0, 0.0, squads["yellow_cards"])
    in_order = squads.sort_values(["date", "match_id"], kind="stable")
    squads["season_cautions"] = in_order.groupby(["season", "player_id"])["caution"].cumsum()
    sides = squads.drop_duplicates(["match_id", "team"])[["match_id", "team"]]
    pairs = sides.merge(sides, on="match_id", suffixes=("", "_other"))
    pairs = pairs[pairs["team"] != pairs["team_other"]].rename(columns={"team_other": "opponent"})
    return squads.merge(pairs.drop_duplicates(["match_id", "team"]), on=["match_id", "team"], how="left")


_CUP_COLS = (
    "match_id",
    "season",
    "date",
    "competition",
    "team",
    "player_id",
    "player_name",
    "shirt_number",
    "role",
    "position",
    "minutes",
)


def is_competitive(competition: Any) -> bool:
    """A cup tie or a European night, as against a friendly or a summer
    tournament: an eleven is rotated around the first, and the second only
    says who the club has."""
    slug = str(competition or "")
    return slug.startswith(("uefa.", "fifa.")) or slug in ("ita.coppa_italia", "ita.super_cup")


def load_cup_sheets(path: Path | None = None, players_path: Path | None = None) -> pd.DataFrame | None:
    """One row per man per squad of a match outside the league (cup, Europe,
    friendly), from ``cup_lineups.parquet``. None when the table cannot be
    read: the cup inputs of every row are then blank, and the log says why."""
    path, players_path = path or CUP_LINEUPS_PATH, players_path or PLAYERS_PATH
    if not path.exists():
        log.warning("line-ups: %s is not on disk: no sheet outside the league is read", path.name)
        return None
    try:
        cups = pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        log.warning("line-ups: %s is unreadable (%s): no sheet outside the league is read", path.name, exc)
        return None
    missing = [c for c in _CUP_COLS if c not in cups.columns]
    if missing:
        log.warning("line-ups: %s has no column %s: no sheet outside the league is read", path.name, ", ".join(missing))
        return None
    listed = None
    if players_path.exists():
        try:
            listed = pd.read_parquet(players_path, columns=["player_id", "listed_position"])
        except (OSError, ValueError, KeyError):
            listed = None
    return cup_frame(cups, listed)


def cup_frame(cups: pd.DataFrame, listed: pd.DataFrame | None = None) -> pd.DataFrame:
    cups = cups.loc[cups["player_id"].notna() & cups["team"].notna(), list(_CUP_COLS)].copy()
    cups["player_id"] = cups["player_id"].astype("int64")
    cups = cups.drop_duplicates(["match_id", "team", "player_id"])
    cups["date"] = pd.to_datetime(cups["date"])
    cups["started"] = (cups["role"] == "starter").astype(float)
    cups["minutes"] = pd.to_numeric(cups["minutes"], errors="coerce").fillna(0.0)
    cups["friendly"] = ~cups["competition"].map(is_competitive).astype(bool)
    if listed is not None and len(listed):
        profile = listed.drop_duplicates("player_id").set_index("player_id")["listed_position"]
        cups["listed_position"] = cups["player_id"].map(profile)
    else:
        cups["listed_position"] = None
    return cups


@dataclass
class PressSheet:
    """What one capture of the press's probable line-ups said of one club's
    match: each man's role on the page and, where two men were given a share of
    one place, his share of it."""

    captured_at: pd.Timestamp
    lead_h: float  # hours from the capture to the kickoff
    formation: str | None
    roles: dict[int, tuple[str, float | None]]  # player id -> (starter / bench / out / banned / other, his share)
    eleven: list[
        dict[str, Any]
    ]  # the page's eleven as written: name, number, player_id (None when the record cannot name him)

    @property
    def identified(self) -> int:
        return sum(1 for man in self.eleven if man.get("player_id") is not None)


class PressIndex:
    """The press table by match and club (``scripts/data/press_lineups.py``).

    A capture is used only when the record can name at least
    ``PRESS_MIN_IDENTIFIED`` of its eleven: half an eleven read as a whole one
    says the other half was dropped."""

    def __init__(self, table: pd.DataFrame) -> None:
        table = table.sort_values("captured_at", kind="stable").reset_index(drop=True)
        self._table = table
        self._at: dict[tuple[int, str], dict[Any, np.ndarray]] = {}
        for key, idx in table.groupby(["match_id", "team", "captured_at"], sort=False).indices.items():
            pair: Any = key
            self._at.setdefault((int(pair[0]), str(pair[1])), {})[pair[2]] = np.asarray(idx)
        kick = table.drop_duplicates(["match_id", "team"])
        self._kickoff = {(int(r.match_id), str(r.team)): r.kickoff_utc for r in _each(kick)}
        # the distances from the kickoff each club-match was read at (the gate scores each band on its own)
        self._bands: dict[tuple[int, str], set[tuple[float, float]]] = {}
        for r in _each(table.drop_duplicates(["match_id", "team", "captured_at"])):
            band = _band_of(float(r.lead_h))
            if band is not None:
                self._bands.setdefault((int(r.match_id), str(r.team)), set()).add(band)
        self._made: dict[tuple[int, str, Any], PressSheet | None] = {}

    def __len__(self) -> int:
        return len(self._at)

    @property
    def club_matches(self) -> list[tuple[int, str]]:
        return list(self._at)

    def played(self, now: Any = None) -> int:
        """The readings a backtest can score or learn from: one per played
        club-match per distance from the kickoff it was read at
        (``PRESS_LEAD_BANDS_H``). A page of the eve recovered for a match that
        already had one of three days out is a reading more: the eve's verdict
        is counted on it. A fixture still to play is none."""
        at = pd.Timestamp(now_utc() if now is None else now)
        at = at.tz_localize("UTC") if at.tzinfo is None else at.tz_convert("UTC")
        return sum(len(self._bands.get(key, ())) for key, kickoff in self._kickoff.items() if pd.Timestamp(kickoff) < at)

    def _sheet(self, match_id: int, team: str, stamp: Any) -> PressSheet | None:
        key = (match_id, team, stamp)
        if key not in self._made:
            rows = self._table.iloc[self._at[(match_id, team)][stamp]]
            roles: dict[int, tuple[str, float | None]] = {}
            eleven = []
            for r in _each(rows):
                pid = None if pd.isna(r.player_id) else int(r.player_id)
                if r.role == "starter":
                    eleven.append(
                        {"name": r.name, "number": None if pd.isna(r.number) else int(r.number), "player_id": pid}
                    )
                if pid is not None and pid not in roles:
                    roles[pid] = (str(r.role), None if pd.isna(r.ballot_pct) else float(r.ballot_pct) / 100.0)
            sheet = PressSheet(
                captured_at=pd.Timestamp(stamp),
                lead_h=float(cast(float, rows["lead_h"].iat[0])),
                formation=(lambda f: str(f) if isinstance(f, str) and f else None)(rows["formation"].iat[0]),
                roles=roles,
                eleven=eleven,
            )
            self._made[key] = sheet if len(eleven) == 11 and sheet.identified >= PRESS_MIN_IDENTIFIED else None
        return self._made[key]

    def sheets(self, match_id: int, team: str) -> list[PressSheet]:
        """Every usable capture of the club's match, oldest first."""
        stamps = self._at.get((int(match_id), str(team)), {})
        made = (self._sheet(int(match_id), str(team), stamp) for stamp in stamps)
        return [sheet for sheet in made if sheet is not None]

    def latest(self, match_id: int, team: str, before: Any = None) -> PressSheet | None:
        """The newest usable capture (taken before ``before``, when given)."""
        usable = [s for s in self.sheets(match_id, team) if before is None or s.captured_at < before]
        return usable[-1] if usable else None

    def for_training(self, match_id: int, team: str) -> list[PressSheet]:
        """Of the match's captures, the newest in each band of
        ``PRESS_LEAD_BANDS_H``, newest first: a fixture is served days ahead on
        an early capture and on the eve on a late one, and both are trained."""
        usable = self.sheets(match_id, team)
        out = []
        for lo, hi in PRESS_LEAD_BANDS_H:
            inside = [s for s in usable if lo <= s.lead_h < hi]
            if inside:
                out.append(inside[-1])
        return out

    def for_fixture(self, team: str, day: pd.Timestamp, now: pd.Timestamp | None = None) -> PressSheet | None:
        """The newest usable capture of the club's fixture on ``day``."""
        for (match_id, club), kickoff in self._kickoff.items():
            if club == team and abs((pd.Timestamp(kickoff).tz_convert(None).normalize() - day.normalize()).days) <= 1:
                return self.latest(match_id, club, before=now)
        return None


def load_press(path: Path | None = None) -> PressIndex | None:
    """The press table as an index, or None when it is not on disk or cannot
    be read (the log says which)."""
    path = path or PRESS_PATH
    if not path.exists():
        return None
    try:
        table = pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        log.warning("line-ups: %s is unreadable (%s): the press is not read", path.name, exc)
        return None
    need = ("captured_at", "match_id", "kickoff_utc", "lead_h", "team", "formation", "name", "number", "player_id", "role", "ballot_pct")  # fmt: skip
    missing = [c for c in need if c not in table.columns]
    if missing:
        log.warning("line-ups: %s has no column %s: the press is not read", path.name, ", ".join(missing))
        return None
    return PressIndex(table) if len(table) else None


@dataclass
class ClubHistory:
    """One club's squads as matrices, matches down and men across, in date order."""

    team: str
    matches: pd.DataFrame  # match_id, date, season, formation, opponent
    players: np.ndarray  # player ids, one per column
    names: dict[int, str]
    shirts: dict[int, float]
    started: np.ndarray
    in_squad: np.ndarray
    minutes: np.ndarray  # raw minutes
    goals: np.ndarray
    xg: np.ndarray
    red: np.ndarray
    yellow: np.ndarray  # a caution that counts toward the ban (not one of a sending-off's two)
    season_yellows: np.ndarray  # the man's running count of those in the season (any club), that match included
    line_before: np.ndarray  # (n + 1) x men: his line as last listed BEFORE that match (his profile's until a sheet gives one)
    slot: np.ndarray  # where he started (ESPN's place), "" when he did not
    # the club's matches outside the league, in date order (none on file: no rows)
    cup_days: np.ndarray  # datetime64[D]
    cup_friendly: np.ndarray  # a friendly or a summer tournament
    cup_started: np.ndarray  # ties x men
    cup_named: np.ndarray
    cup_minutes: np.ndarray
    cup_seasons: frozenset[str]  # the seasons the sheets on file cover, any club: a row of another has blank cup inputs

    def __post_init__(self) -> None:
        self.column: dict[int, int] = {int(p): j for j, p in enumerate(self.players)}
        self.index_of: dict[int, int] = {int(m): i for i, m in enumerate(self.matches["match_id"])}

    @classmethod
    def build(
        cls,
        team: str,
        rows: pd.DataFrame,
        cups: pd.DataFrame | None = None,
        cup_seasons: frozenset[str] = frozenset(),
    ) -> ClubHistory:
        matches = (
            rows.groupby("match_id", as_index=False)
            .agg(
                date=("date", "first"),
                season=("season", "first"),
                formation=("formation", "first"),
                opponent=("opponent", "first"),
            )
            .sort_values(["date", "match_id"])
            .reset_index(drop=True)
        )
        players = rows["player_id"].unique()
        if cups is not None and len(cups):
            # a man the club has named only outside the league so far (a signing in his first friendlies)
            players = np.concatenate([players, np.setdiff1d(cups["player_id"].unique(), players)])
        column = {p: j for j, p in enumerate(players)}
        r = rows["match_id"].map({m: i for i, m in enumerate(matches["match_id"])}).to_numpy()
        c = rows["player_id"].map(column).to_numpy()
        n, m = len(matches), len(players)

        def grid(values: np.ndarray, dtype: Any = float) -> np.ndarray:
            out = np.zeros((n, m), dtype=dtype)
            out[r, c] = values
            return out

        yellow = grid(rows["caution"].to_numpy())
        season_yellows = grid(rows["season_cautions"].to_numpy())
        seasons = matches["season"].to_numpy()
        for season in pd.unique(seasons):
            # a match he was not named for carries the count he had (it never falls within a season)
            idx = np.flatnonzero(seasons == season)
            season_yellows[idx] = np.maximum.accumulate(season_yellows[idx], axis=0)
        line = grid(rows["position"].map(_LINE_CODE).fillna(0).to_numpy(int), dtype=int)
        line_before = np.zeros((n + 1, m), dtype=int)
        for i in range(n):
            line_before[i + 1] = np.where(line[i] > 0, line[i], line_before[i])
        slot = np.full((n, m), "", dtype=object)
        slot[r, c] = np.where(rows["started"].to_numpy() > 0, rows["position_detail"].fillna("").to_numpy(), "")
        latest = rows.sort_values("date").drop_duplicates("player_id", keep="last").set_index("player_id")
        names = {int(r.Index): str(r.player_name) for r in _each(latest)}
        shirts = {int(r.Index): float(r.shirt_number) for r in _each(latest)}
        if "listed_position" in latest.columns:
            profile = latest["listed_position"].reindex(players).map(_LINE_CODE).fillna(0).to_numpy(int)
            line_before = np.where(line_before > 0, line_before, profile[None, :])
        cup_days = np.array([], dtype="datetime64[D]")
        cup_friendly = np.array([], dtype=bool)
        cup_started = cup_named = cup_minutes = np.zeros((0, m))
        if cups is not None and len(cups):
            ties = (
                cups.groupby("match_id", as_index=False)
                .agg(date=("date", "first"), friendly=("friendly", "first"))
                .sort_values(["date", "match_id"])
                .reset_index(drop=True)
            )
            cr = cups["match_id"].map({t: i for i, t in enumerate(ties["match_id"])}).to_numpy()
            cc = cups["player_id"].map(column).to_numpy()
            cup_started, cup_named, cup_minutes = (np.zeros((len(ties), m)) for _ in range(3))
            cup_started[cr, cc] = cups["started"].to_numpy()
            cup_named[cr, cc] = 1.0
            cup_minutes[cr, cc] = cups["minutes"].to_numpy()
            cup_days = ties["date"].to_numpy().astype("datetime64[D]")
            cup_friendly = ties["friendly"].to_numpy(bool)
            newest = cups.sort_values("date").drop_duplicates("player_id", keep="last").set_index("player_id")
            for row in _each(newest):
                pid = int(row.Index)
                if pid in names:
                    continue
                names[pid] = str(row.player_name)
                shirts[pid] = float(row.shirt_number) if pd.notna(row.shirt_number) else float("nan")
            # the line of a man no league sheet has listed: his profile's, else the one his last sheet outside it gave
            theirs = newest["listed_position"].where(newest["listed_position"].notna(), newest["position"])
            fallback = theirs.reindex(players).map(_LINE_CODE).fillna(0).to_numpy(int)
            line_before = np.where(line_before > 0, line_before, fallback[None, :])
        return cls(
            team=team,
            matches=matches,
            players=players,
            names=names,
            shirts=shirts,
            started=grid(rows["started"].to_numpy()),
            in_squad=grid(np.ones(len(rows))),
            minutes=grid(rows["minutes"].to_numpy()),
            goals=grid(rows["goals"].to_numpy()),
            xg=grid(rows["xg"].to_numpy()),
            red=grid((rows["red_cards"].to_numpy() > 0).astype(float)),
            yellow=yellow,
            season_yellows=season_yellows,
            line_before=line_before,
            slot=slot,
            cup_days=cup_days,
            cup_friendly=cup_friendly,
            cup_started=cup_started,
            cup_named=cup_named,
            cup_minutes=cup_minutes,
            cup_seasons=cup_seasons,
        )

    def rows(
        self,
        hist_end: int,
        *,
        season: str,
        rest_days: float,
        labels_at: int | None = None,
        day: Any = None,
        known_before: Any = None,
        press: PressSheet | None = None,
    ) -> pd.DataFrame:
        """A row per candidate for the club's fixture on ``day``, built on the
        club's matches before ``hist_end`` and on nothing later.

        The candidates are the men the club named in its last ``WINDOW`` league
        matches, the men it named outside the league in the last
        ``CUP_CANDIDATE_DAYS`` (a signing in his first friendlies), and the men
        the press names who have been on a sheet of the club's before.

        The match being predicted is ``labels_at`` when it has been played (its
        sheet is the label and nothing else of it is read) and not in the
        record at all when served. ``season`` and ``rest_days`` are the
        fixture's own: its season, and the days from the club's previous
        fixture to it. A sheet outside the league is read when it is dated
        before ``known_before`` (the fixture's day by default; for the match
        after next, the day of the match between, which is not played yet).
        With no ``day`` the cup inputs are blank; with no ``press`` the press
        inputs are."""
        lo = max(0, hist_end - WINDOW)
        if hist_end <= lo:
            return pd.DataFrame()
        weights = DECAY ** np.arange(hist_end - 1 - lo, -1, -1.0)
        total = weights.sum()
        named = self.in_squad[lo:hist_end]
        is_candidate = named.any(axis=0)
        target = cutoff = None
        if day is not None:
            target = np.datetime64(pd.Timestamp(day), "D")
            cutoff = np.datetime64(pd.Timestamp(known_before), "D") if known_before is not None else target
            lately = (self.cup_days < cutoff) & (self.cup_days >= target - np.timedelta64(CUP_CANDIDATE_DAYS, "D"))
            if lately.any():
                is_candidate = is_candidate | (self.cup_named[lately].sum(axis=0) > 0)
        if press is not None:
            seen = self.in_squad[:hist_end].sum(axis=0) > 0
            if cutoff is not None and len(self.cup_days):
                seen = seen | (self.cup_named[self.cup_days < cutoff].sum(axis=0) > 0)
            for pid, (role, _share) in press.roles.items():
                j = self.column.get(pid)
                if j is not None and seen[j] and role in ("starter", "bench"):
                    is_candidate[j] = True
        cand = np.flatnonzero(is_candidate)
        if not len(cand):
            return pd.DataFrame()
        w = weights[:, None]
        last = hist_end - 1
        seasons = self.matches["season"].to_numpy()
        started, minutes = self.started, self.minutes
        # A ban is served in the club's next match, and the one earned in the last
        # round is served in the next season's first (34 cautions and 18 red cards
        # since 2017-18, none started the opener: `into_next_season` in the gate
        # file; the first version dropped the caution's ban at the season's end and
        # kept the red card's). A club back after a season elsewhere served it there.
        carries = float(seasons[last] == season or _follows(season, seasons[last]))
        line = self.line_before[hist_end, cand]
        in_window = named[:, cand]
        ever_named = in_window.any(axis=0)
        named_weight = (w * in_window).sum(0)
        this_season = np.flatnonzero(seasons[:hist_end] == season)
        slow_lo = max(0, hist_end - SLOW_WINDOW)
        slow = SLOW_DECAY ** np.arange(hist_end - 1 - slow_lo, -1, -1.0)
        newest_first = started[lo:hist_end, cand][::-1] > 0
        on_bench = (in_window[::-1] > 0) & ~newest_first
        when_started = started[lo:hist_end, cand] > 0
        played_as_starter = np.where(when_started, np.clip(minutes[lo:hist_end, cand], 0, 90), 0.0).sum(0)
        times_started = when_started.sum(0)
        out = pd.DataFrame(
            {
                "team": self.team,
                "player_id": self.players[cand],
                "ew_start": (w * started[lo:hist_end, cand]).sum(0) / total,
                "ew_squad": named_weight / total,
                "ew_min": (w * np.clip(minutes[lo:hist_end, cand], 0, 90) / 90.0).sum(0) / total,
                "last_start": started[last, cand],
                "last_squad": self.in_squad[last, cand],
                "last_min": np.clip(minutes[last, cand], 0, 90) / 90.0,
                "start2": started[last - 1, cand] if last >= 1 else 0.0,
                # squads in a row he has just missed: all of them for a man named only outside the league
                "absent": np.where(ever_named, in_window[::-1].argmax(axis=0), len(in_window)).astype(float),
                "rest_days": float(min(max(rest_days, 0.0), REST_CAP_DAYS)),
                "short_rest": float(rest_days <= SHORT_REST_DAYS),
                "long_gap": float(rest_days > LONG_GAP_DAYS),
                "prev_share": float((weights * (seasons[lo:hist_end] != season)).sum() / total),
                "k_hist": float(hist_end - lo),
                "gk": (line == 1).astype(float),
                "line_d": (line == 2).astype(float),
                "line_m": (line == 3).astype(float),
                "line_f": (line == 4).astype(float),
                "red_last": self.red[last, cand] * carries,
                "red_before": self.red[last - 1, cand] if last >= 1 else 0.0,
                "yel_ban": ((self.yellow[last, cand] > 0) & is_ban_count(self.season_yellows[last, cand])) * carries,
                # the season so far, a slower average, runs
                "seas_k": float(len(this_season)),
                "seas_start": started[this_season][:, cand].mean(0) if len(this_season) else np.nan,
                "seas_squad": self.in_squad[this_season][:, cand].mean(0) if len(this_season) else np.nan,
                "slow_start": (slow[:, None] * started[slow_lo:hist_end, cand]).sum(0) / slow.sum(),
                "slow_squad": (slow[:, None] * self.in_squad[slow_lo:hist_end, cand]).sum(0) / slow.sum(),
                "start_when_named": np.where(
                    ever_named, (w * started[lo:hist_end, cand]).sum(0) / np.maximum(named_weight, 1e-9), np.nan
                ),
                "starts3": started[max(0, hist_end - 3) : hist_end, cand].sum(0),
                "starts5": started[max(0, hist_end - 5) : hist_end, cand].sum(0),
                "streak_start": np.where(newest_first.all(0), len(newest_first), (~newest_first).argmax(0)).astype(
                    float
                ),
                "streak_bench": np.where(on_bench.all(0), len(on_bench), (~on_bench).argmax(0)).astype(float),
                "min_when_started": np.where(
                    times_started > 0, played_as_starter / np.maximum(times_started, 1) / 90.0, np.nan
                ),
                # the club's last league match
                "last_goals": self.goals[last, cand],
                "last_sub_on": (
                    (self.in_squad[last, cand] > 0) & (started[last, cand] == 0) & (minutes[last, cand] > 0)
                ).astype(float),
                "last_unused": ((self.in_squad[last, cand] > 0) & (minutes[last, cand] == 0)).astype(float),
                "last_off_early": ((started[last, cand] > 0) & (minutes[last, cand] < 46)).astype(float),
                "xg10": self.xg[lo:hist_end, cand].sum(0),
            }
        )
        for name, values in self._cup_inputs(cand, hist_end, season, target, cutoff).items():
            out[name] = values
        for name, values in self._press_inputs(cand, press).items():
            out[name] = values
        if labels_at is not None:
            out["y"] = self.started[labels_at, cand]
        return out

    def _cup_inputs(
        self, cand: np.ndarray, hist_end: int, season: str, target: Any, cutoff: Any
    ) -> dict[str, np.ndarray]:
        """Who played the club's matches outside the league before ``cutoff``.

        Blank for a season the sheets on file do not cover: no cup tie and "no
        sheet on file" are different things. The pre-season inputs are blank
        outside a summer."""
        out = {name: np.full(len(cand), np.nan) for name in _CUPS + _PRESEASON}
        if target is None or season not in self.cup_seasons:
            return out
        dates = self.matches["date"].to_numpy().astype("datetime64[D]")
        last_league = dates[hist_end - 1]
        read = np.flatnonzero(
            (self.cup_days < cutoff) & (self.cup_days >= target - np.timedelta64(CUP_LOOKBACK_DAYS, "D"))
        )
        ties = read[~self.cup_friendly[read]]
        tie_days = self.cup_days[ties]
        tie_start = self.cup_started[ties][:, cand]
        tie_min = np.clip(self.cup_minutes[ties][:, cand], 0, 120)
        tie_named = self.cup_named[ties][:, cand]
        between = np.flatnonzero(tie_days > last_league)
        out["mid_n"][:] = float(len(between))
        if len(between):
            newest = between[-1]
            out["mid_start"] = tie_start[newest]
            out["mid_min"] = tie_min[newest] / 90.0
            out["mid_named"] = tie_named[newest]
            out["mid_any_start"] = tie_start[between].max(0)
        # every competition together: the last league matches and the ties, in date order
        lo = max(0, hist_end - ALL_COMPS_LEAGUE)
        days = np.concatenate([dates[lo:hist_end], tie_days])
        order = np.argsort(days, kind="stable")
        days = days[order]
        all_start = np.vstack([self.started[lo:hist_end, cand], tie_start])[order]
        all_min = np.vstack([np.clip(self.minutes[lo:hist_end, cand], 0, 120), tie_min])[order]
        all_named = np.vstack([self.in_squad[lo:hist_end, cand], tie_named])[order]
        age = (target - days).astype(int)
        out["min_7d"] = all_min[age <= 7].sum(0) / 90.0
        out["min_14d"] = all_min[age <= 14].sum(0) / 90.0
        out["starts_all3"] = all_start[-3:].sum(0)
        out["named_all3"] = all_named[-3:].sum(0)

        def days_since(happened: np.ndarray) -> np.ndarray:
            newest_at = len(age) - 1 - happened[::-1].argmax(0)
            return np.minimum(np.where(happened.any(0), age[newest_at], NO_START_DAYS), NO_START_DAYS).astype(float)

        out["days_since_start"] = days_since(all_start > 0)
        out["days_since_played"] = days_since(all_min > 0)
        if (target - last_league).astype(int) > PRESEASON_GAP_DAYS:
            summer = read[self.cup_friendly[read] & ((target - self.cup_days[read]).astype(int) <= PRESEASON_DAYS)]
            out["pre_n"][:] = float(len(summer))
            if len(summer):
                weight = PRESEASON_DECAY ** np.arange(len(summer) - 1, -1, -1.0)
                share = weight[:, None] / weight.sum()
                out["pre_start"] = (share * self.cup_started[summer][:, cand]).sum(0)
                out["pre_min"] = (share * np.clip(self.cup_minutes[summer][:, cand], 0, 120)).sum(0) / 90.0
                out["pre_named"] = (share * self.cup_named[summer][:, cand]).sum(0)
                out["pre_last_start"] = self.cup_started[summer[-1], cand]
        return out

    def _press_inputs(self, cand: np.ndarray, press: PressSheet | None) -> dict[str, np.ndarray]:
        """What the page said of each candidate; blank with no capture."""
        out = {name: np.full(len(cand), np.nan) for name in _PRESS}
        if press is None:
            return out
        for name in _PRESS:
            out[name][:] = 0.0
        out["pr_lead_h"][:] = float(min(max(press.lead_h, 0.0), PRESS_LEAD_CAP_H))
        for a, pid in enumerate(self.players[cand]):
            said = press.roles.get(int(pid))
            if said is None:
                continue
            role, share = said
            out["pr_listed"][a] = 1.0
            if role == "starter":
                out["pr_xi"][a] = 1.0
                out["pr_share"][a] = 1.0 if share is None else share
            elif role == "bench":
                out["pr_bench"][a] = 1.0
                out["pr_share"][a] = 0.0 if share is None else share
            elif role in ("out", "banned"):
                out["pr_out"][a] = 1.0
        return out


def cup_seasons_on_file(cups: pd.DataFrame | None) -> frozenset[str]:
    return (
        frozenset(str(s) for s in cups["season"].dropna().unique()) if cups is not None and len(cups) else frozenset()
    )


def club_histories(squads: pd.DataFrame, cups: pd.DataFrame | None = None) -> dict[str, ClubHistory]:
    """``cups``: the sheets outside the league (``load_cup_sheets``); without
    them every cup input is blank."""
    covered = cup_seasons_on_file(cups)
    theirs = dict(iter(cups.groupby("team"))) if cups is not None and len(cups) else {}
    return {
        str(team): ClubHistory.build(str(team), rows, theirs.get(str(team)), covered)
        for team, rows in squads.groupby("team")
    }


def training_rows(
    histories: dict[str, ClubHistory],
    horizon: int = NEXT,
    train_from: str = TRAIN_FROM,
    press: PressIndex | None = None,
) -> pd.DataFrame:
    """Every played club-match from ``train_from`` on as the rows it would have
    been served on: for ``AFTER``, with the match before it not yet played.

    With ``press`` (the next match only: the page lists one round), a
    club-match the press was captured for is one set of rows per capture kept
    (``PressIndex.for_training``), each weighing ``w`` = one over their number;
    ``capture`` is 0 for the newest, the row the last run before a kickoff
    serves, and blank for a club-match with no capture."""
    parts = []
    for hist in histories.values():
        dates = hist.matches["date"].to_numpy()
        seasons = hist.matches["season"].to_numpy()
        ids = hist.matches["match_id"].to_numpy()
        for i in range(horizon, len(ids)):
            if seasons[i] < train_from:
                continue
            rest = (dates[i] - dates[i - 1]) / np.timedelta64(1, "D")
            sheets: list[PressSheet | None] = [None]
            if press is not None and horizon == NEXT:
                sheets = [*press.for_training(int(ids[i]), hist.team)] or [None]
            for rank, sheet in enumerate(sheets):
                rows = hist.rows(
                    i - (horizon - 1),
                    season=seasons[i],
                    rest_days=float(rest),
                    labels_at=i,
                    day=dates[i],
                    known_before=dates[i - (horizon - 1)],
                    press=sheet,
                )
                if len(rows):
                    rows["match_id"], rows["season"] = ids[i], seasons[i]
                    rows["w"] = 1.0 / len(sheets)
                    rows["capture"] = float(rank) if sheet is not None else np.nan
                    parts.append(rows)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


class StartModel:
    """The fitted classifier, with the inputs it could be fitted on: one that
    is blank on every training row (no sheet outside the league on file, say)
    has nothing to split on and is left out."""

    def __init__(self, model: Any, keep: np.ndarray) -> None:
        self.model, self.keep = model, keep

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x[:, self.keep])


def fit_start_model(rows: pd.DataFrame, horizon: int = NEXT, features: list[str] | None = None) -> StartModel:
    from sklearn.ensemble import HistGradientBoostingClassifier

    x = rows[features or FEATURES[horizon]].to_numpy(float)
    keep = ~np.isnan(x).all(axis=0)
    model = HistGradientBoostingClassifier(max_depth=6, max_iter=400, learning_rate=0.04, random_state=0)
    weight = rows["w"].to_numpy(float) if "w" in rows.columns else None
    return StartModel(model.fit(x[:, keep], rows["y"].to_numpy(int), sample_weight=weight), keep)


def start_probabilities(
    model, rows: pd.DataFrame, horizon: int = NEXT, features: list[str] | None = None
) -> np.ndarray:
    return model.predict_proba(rows[features or FEATURES[horizon]].to_numpy(float))[:, 1]


def pick_eleven(rows: pd.DataFrame, prob: str = "p") -> pd.DataFrame:
    """The likeliest keeper and the ten likeliest others, whatever their lines:
    the pick when the club's shape has no eleven places on file."""
    keeper = rows[rows["gk"] == 1].nlargest(1, prob)
    return pd.concat([keeper, rows[rows["gk"] != 1].nlargest(11 - len(keeper), prob)])


def _formation_slots(hist: ClubHistory, formation: str | None, before: int) -> list[str]:
    """The eleven places of the club's latest match in that shape before
    ``before``, keeper first."""
    if not formation:
        return []
    for i in range(before - 1, -1, -1):
        if hist.matches["formation"].iat[i] != formation:
            continue
        slots = [s for s in hist.slot[i] if s]
        if len(slots) == 11:
            order = {"G": 0, "D": 1, "M": 2, "F": 3}
            return sorted(slots, key=lambda s: order.get(_SLOT_LINE.get(s, "M"), 2))
    return []


def choose_eleven(hist: ClubHistory, before: int, rows: pd.DataFrame, formation: str | None) -> dict[int, str | None]:
    """{player id: his place}: the eleven that fill the shape's places with the
    most start probability, one man a place, each in a line he has started in
    lately (his listed line when he has not started).

    The likeliest keeper and ten likeliest others often make no team: four
    centre-backs for a back three, and one of them drawn at centre-forward.
    Measured walk-forward on 1,784 club-matches, of the eleven that started:
    8.63 right picking freely, 8.62 holding every man to his lines, 8.41 when
    "his line" was the one ESPN listed last (a wing-back is D one week and M
    the next). A place nobody fits goes to the likeliest man left, at
    ``OUT_OF_LINE`` of his probability. Among men who fit, the place is the
    one each held most often."""
    slots = _formation_slots(hist, formation, before)
    ids = rows["player_id"].to_numpy()
    if len(slots) != 11 or len(ids) < 11:
        return {int(pid): None for pid in pick_eleven(rows)["player_id"]}
    from scipy.optimize import linear_sum_assignment

    prob = rows["p"].to_numpy(float)
    held = hist.slot[max(0, before - SLOT_WINDOW) : before]
    value = np.zeros((len(ids), 11))
    for a, pid in enumerate(ids):
        j = hist.column[int(pid)]
        his = [s for s in held[:, j] if s]
        listed = _CODE_LINE.get(int(hist.line_before[before, j]))
        lines: set[str | None] = {_SLOT_LINE.get(s, "M") for s in his} or {listed}
        for b, slot in enumerate(slots):
            if (listed == "G") != (slot == "G"):
                value[a, b] = -10.0  # the keeper is in goal and nobody else is
                continue
            fits = _SLOT_LINE.get(slot, "M") in lines
            value[a, b] = prob[a] * (1.0 if fits else OUT_OF_LINE) + 0.01 * his.count(slot) / max(len(held), 1)
    men, places = linear_sum_assignment(-value)
    return {int(ids[a]): slots[b] for a, b in zip(men, places)}


# =============================================================================
# THE BACKTEST
# =============================================================================


def _clustered_z(diff: np.ndarray, clusters: np.ndarray) -> float | None:
    """z of a mean per-row difference with the club-match as the unit: the men
    of one squad compete for the same eleven places."""
    per = pd.Series(diff).groupby(pd.Series(clusters).to_numpy()).sum()
    if len(per) < 2:
        return None
    sd = float(per.std(ddof=1))
    return float(per.mean() / (sd / math.sqrt(len(per)))) if sd > 0 else None


def _elevens_right(test: pd.DataFrame, histories: dict[str, ClubHistory], horizon: int) -> pd.Series:
    """Of the eleven the predictor would have listed for each club-match, how
    many started; indexed by (match_id, team)."""
    right: dict[tuple[int, str], float] = {}
    for key, club in test.groupby(["match_id", "team"], sort=False):
        pair: Any = key  # (match_id, team)
        hist = histories[str(pair[1])]
        before = hist.index_of[int(pair[0])] - (horizon - 1)  # the last match the row was built on, plus one
        eleven = choose_eleven(hist, before, club, predict_formation(hist, before)["predicted"])
        right[(int(pair[0]), str(pair[1]))] = float(club.loc[club["player_id"].isin(list(eleven)), "y"].sum())
    return pd.Series(right, dtype=float)


def _paired_z(diff: pd.Series) -> float | None:
    """z of a mean difference per club-match."""
    if len(diff) < 2:
        return None
    sd = float(diff.std(ddof=1))
    return float(diff.mean() / (sd / math.sqrt(len(diff)))) if sd > 0 else None


def _score(test: pd.DataFrame, histories: dict[str, ClubHistory], horizon: int) -> dict:
    y = test["y"].to_numpy()
    p = test["p"].to_numpy()
    again = test["last_start"].to_numpy()  # "the eleven that started last time start again"
    brier, brier_last = float(((p - y) ** 2).mean()), float(((again - y) ** 2).mean())
    brier_base = float(((test["base"].to_numpy() - y) ** 2).mean())
    unit = (test["match_id"].astype(str) + "|" + test["team"]).to_numpy()
    by_match = test.groupby(["match_id", "team"], sort=False)
    right = _elevens_right(test, histories, horizon).tolist()
    right_last = pd.Series([float(pick_eleven(club, "last_start")["y"].sum()) for _, club in by_match])
    edges = [0.0, 0.02, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0]
    buckets = []
    for lo, hi in zip(edges, edges[1:]):
        inside = (p > lo) & (p <= hi) if lo > 0 else (p <= hi)
        if inside.any():
            buckets.append(
                {
                    "lo": lo,
                    "hi": hi,
                    "n": int(inside.sum()),
                    "said": round(float(p[inside].mean()), 3),
                    "started": round(float(y[inside].mean()), 3),
                }
            )
    return {
        "n": int(len(test)),
        "club_matches": int(len(right)),
        "base_rate": round(float(y.mean()), 4),
        "brier": round(brier, 4),
        "brier_last_eleven": round(brier_last, 4),
        "brier_base": round(brier_base, 4),
        "skill_vs_last_eleven": round(1 - brier / brier_last, 4) if brier_last > 0 else None,
        "z_vs_last_eleven": (lambda z: round(z, 2) if z is not None else None)(
            _clustered_z((again - y) ** 2 - (p - y) ** 2, unit)
        ),
        "eleven_right": round(float(np.mean(right)), 3),
        "last_eleven_right": round(float(right_last.mean()), 3),
        "sum_of_probabilities": round(float(by_match["p"].sum().mean()), 2),
        "buckets": buckets,
    }


def _measured_bans(histories: dict[str, ClubHistory], train_from: str) -> dict:
    """Of the men who started and were sent off, or took the caution that made
    their season's count N, the share who started the club's next match of that
    season. What ``YELLOW_BAN_COUNTS`` is held against: a count with five cases
    or more is listed, so a ban the rule names and the record has not seen yet
    is absent here, not confirmed."""
    red: list[float] = []
    by_count: dict[int, list[float]] = {}
    carried: list[float] = []  # banned in a season's last round: did he start the next season's first match?
    for hist in histories.values():
        seasons = hist.matches["season"].to_numpy()
        for i in range(len(seasons) - 1):
            if seasons[i] < train_from:
                continue
            starters = hist.started[i] > 0
            booked = starters & (hist.yellow[i] > 0) & (hist.red[i] == 0)
            if seasons[i + 1] != seasons[i]:
                if _follows(seasons[i + 1], seasons[i]):
                    banned = starters & (hist.red[i] > 0) | booked & is_ban_count(hist.season_yellows[i])
                    carried.extend(hist.started[i + 1, np.flatnonzero(banned)].tolist())
                continue
            for j in np.flatnonzero(starters & (hist.red[i] > 0)):
                red.append(hist.started[i + 1, j])
            for j in np.flatnonzero(booked):
                by_count.setdefault(int(hist.season_yellows[i, j]), []).append(hist.started[i + 1, j])
    return {
        "red_card": {"n": len(red), "started_next": round(float(np.mean(red)), 3) if red else None},
        "into_next_season": {
            "n": len(carried),
            "started_next": round(float(np.mean(carried)), 3) if carried else None,
        },
        "yellow_count": {
            str(k): {"n": len(v), "started_next": round(float(np.mean(v)), 3)}
            for k, v in sorted(by_count.items())
            if len(v) >= 5
        },
        "ban_counts": [*YELLOW_BAN_COUNTS, f"every one after {YELLOW_BAN_COUNTS[-1]}"],
    }


def _formation_hit_rate(histories: dict[str, ClubHistory], train_from: str, press: PressIndex | None = None) -> dict:
    """How often the rule names the shape the club lined up in; and, on the
    club-matches the press was captured for, how often the page did, beside the
    rule on the same matches."""
    hits = n = 0
    said = rule_same = page = 0
    for hist in histories.values():
        seasons = hist.matches["season"].to_numpy()
        ids = hist.matches["match_id"].to_numpy()
        for i in range(5, len(seasons)):
            actual = hist.matches["formation"].iat[i]
            if seasons[i] < train_from or not actual:
                continue
            n += 1
            hit = int(predict_formation(hist, i)["predicted"] == actual)
            hits += hit
            sheet = press.latest(int(ids[i]), hist.team) if press is not None else None
            if sheet is not None and sheet.formation:
                said += 1
                rule_same += hit
                page += int(sheet.formation == actual)
    out: dict[str, Any] = {"n": n, "hit_rate": round(hits / n, 4) if n else None}
    if said:
        out["press"] = {
            "n": said,
            "hit_rate": round(page / said, 4),
            "rule_hit_rate_same_matches": round(rule_same / said, 4),
        }
    return out


PRESS_MIN_TRAIN_MATCHES = 200  # club-matches with a capture to learn the press from before a season is scored
PRESS_REGATE_MORE = 20  # readings of played club-matches beyond what the gate measured: taken again
PRESS_MIN_BAND_MATCHES = 100  # ... and scored at one distance from the kickoff before that distance has a verdict


def _press_own_elevens(
    histories: dict[str, ClubHistory], press: PressIndex, keys: list[tuple[int, str]]
) -> tuple[pd.Series, dict[str, list[float]]]:
    """How the page did by itself on those club-matches, at its newest capture:
    how many of its eleven started (a man the record cannot name counts as
    wrong), and whether the men it listed in each role started."""
    right: dict[tuple[int, str], float] = {}
    by_role: dict[str, list[float]] = {"starter": [], "bench": [], "out": [], "banned": [], "other": []}
    for match_id, team in keys:
        hist = histories.get(team)
        sheet = press.latest(match_id, team)
        if hist is None or sheet is None or match_id not in hist.index_of:
            continue
        started = _who_started(hist, match_id)
        right[(match_id, team)] = _page_right(sheet, started)
        for pid, (role, _share) in sheet.roles.items():
            by_role.setdefault(role, []).append(float(pid in started))
    return pd.Series(right, dtype=float), by_role


def _who_started(hist: ClubHistory, match_id: int) -> set[int]:
    return {int(p) for p in hist.players[hist.started[hist.index_of[match_id]] > 0]}


def _page_right(sheet: PressSheet, started: set[int]) -> float:
    """How many of a capture's eleven started (a man the record cannot name counts as wrong)."""
    return float(sum(1 for man in sheet.eleven if man["player_id"] in started))


def _band_of(lead_h: float) -> tuple[float, float] | None:
    return next((band for band in PRESS_LEAD_BANDS_H if band[0] <= lead_h < band[1]), None)


def _press_by_lead(
    histories: dict[str, ClubHistory], press: PressIndex, captures: pd.DataFrame, record_scored: pd.DataFrame
) -> dict:
    """The model that reads the press beside the record's at each distance from
    the kickoff: every scored club-match on its newest capture INSIDE the band,
    the row a run at that distance serves. A round's page is up four days out,
    so most runs before a match read a capture older than its last one; the
    whole-sample verdict scores the last one alone. A band ``ships`` on the
    whole's own terms, with ``PRESS_MIN_BAND_MATCHES`` club-matches."""
    out: dict[str, dict] = {}
    for lo, hi in PRESS_LEAD_BANDS_H:
        block: dict[str, Any] = {"lo": lo, "hi": hi, "club_matches": 0, "ships": False}
        out[f"{lo:g}-{hi:g}h"] = block
        part = captures[(captures["pr_lead_h"] >= lo) & (captures["pr_lead_h"] < hi)]
        if not len(part):
            continue
        same = record_scored.merge(part[["match_id", "team"]].drop_duplicates(), on=["match_id", "team"])
        both = part.merge(
            same[["match_id", "team", "player_id", "p"]].rename(columns={"p": "p_record"}),
            on=["match_id", "team", "player_id"],
        )
        if not len(both):
            continue
        y = both["y"].to_numpy()
        unit = (both["match_id"].astype(str) + "|" + both["team"]).to_numpy()
        with_press, record = (both["p"].to_numpy() - y) ** 2, (both["p_record"].to_numpy() - y) ** 2
        z = _clustered_z(record - with_press, unit)
        right, right_record = _elevens_right(part, histories, NEXT), _elevens_right(same, histories, NEXT)
        own = []
        for match_id, team in right.index:
            sheet = next((s for s in press.for_training(match_id, team) if _band_of(s.lead_h) == (lo, hi)), None)
            if sheet is not None:
                own.append(_page_right(sheet, _who_started(histories[team], match_id)))
        block.update(
            {
                "club_matches": len(right),
                "eleven_right": round(float(right.mean()), 3),
                "record_model_eleven_right": round(float(right_record.mean()), 3),
                "own_eleven_right": round(float(np.mean(own)), 3) if own else None,
                "brier": round(float(with_press.mean()), 4),
                "record_model_brier": round(float(record.mean()), 4),
                "z_vs_record_model": round(z, 2) if z is not None else None,
                "ships": bool(
                    z is not None
                    and z >= Z_GATE
                    and len(right) >= PRESS_MIN_BAND_MATCHES
                    and float(right.mean()) > float(right_record.mean())
                ),
            }
        )
    return out


def _listed_out_by_lead(histories: dict[str, ClubHistory], press: PressIndex, keys: list[tuple[int, str]]) -> dict:
    """Whether the men a capture listed as unavailable or banned started, by
    how long before the kickoff the page was read (the newest capture in each
    band of ``PRESS_LEAD_BANDS_H``). A list read four days out is not a list
    read on the eve: each distance holds, or does not, on its own men."""
    by_band: dict[tuple[float, float], list[float]] = {band: [] for band in PRESS_LEAD_BANDS_H}
    for match_id, team in keys:
        hist = histories.get(team)
        if hist is None or match_id not in hist.index_of:
            continue
        started = _who_started(hist, match_id)
        for sheet in press.for_training(match_id, team):
            band = _band_of(sheet.lead_h)
            if band is not None:
                by_band[band] += [
                    float(pid in started) for pid, (role, _share) in sheet.roles.items() if role in ("out", "banned")
                ]
    return {
        f"{lo:g}-{hi:g}h": {
            "lo": lo,
            "hi": hi,
            "n": len(men),
            "started": round(float(np.mean(men)), 4) if men else None,
            "holds": bool(len(men) >= PRESS_OUT_RULE_MIN_N and float(np.mean(men)) <= PRESS_OUT_RULE_MAX),
        }
        for (lo, hi), men in by_band.items()
    }


def _out_rule_leg(histories: dict[str, ClubHistory], record_scored: pd.DataFrame, sheet_of: Any) -> dict:
    """The record's model's eleven with and without the men a capture listed
    as unavailable or banned, on the scored club-matches ``sheet_of`` has a
    capture for. The rule fits nothing, so every such club-match is out of
    sample for it."""
    gone = []
    for key in record_scored[["match_id", "team"]].drop_duplicates().itertuples(index=False, name=None):
        sheet = sheet_of(int(key[0]), str(key[1]))
        if sheet is not None:
            listed = [pid for pid, (role, _share) in sheet.roles.items() if role in ("out", "banned")]
            gone.append({"match_id": int(key[0]), "team": str(key[1]), "out": listed})
    if not gone:
        return {}
    captured = record_scored.merge(pd.DataFrame(gone), on=["match_id", "team"])
    listed_out = np.array([pid in out for pid, out in zip(captured["player_id"], captured["out"])], dtype=bool)
    asis = _elevens_right(captured, histories, NEXT)
    ruled = _elevens_right(captured[~listed_out], histories, NEXT)
    gain = (ruled - asis).dropna()
    z = _paired_z(gain)
    return {
        "club_matches": len(asis),
        "elevens_changed": int((gain != 0).sum()),
        "eleven_right": round(float(ruled.mean()), 3),
        "eleven_right_without_the_rule": round(float(asis.mean()), 3),
        "eleven_gain": round(float(gain.mean()), 4),
        "z_eleven": round(z, 2) if z is not None else None,
    }


def _out_rule_elevens(histories: dict[str, ClubHistory], press: PressIndex, record_scored: pd.DataFrame) -> dict:
    """What the out rule does to the eleven that is served: at a match's
    newest capture, and (``by_lead``) at its newest capture inside each
    distance from the kickoff, the list a run at that distance reads. A list
    read four days out names men who are back by the match: whether leaving
    them out costs the eleven is asked of each distance's own list."""
    whole = _out_rule_leg(histories, record_scored, press.latest)
    if not whole:
        return {}

    def in_band(band: tuple[float, float]) -> Any:
        return lambda match_id, team: next(
            (sheet for sheet in press.for_training(match_id, team) if _band_of(sheet.lead_h) == band), None
        )

    return whole | {
        "by_lead": {
            f"{lo:g}-{hi:g}h": _out_rule_leg(histories, record_scored, in_band((lo, hi)))
            for lo, hi in PRESS_LEAD_BANDS_H
        }
    }


def _press_backtest(
    histories: dict[str, ClubHistory],
    press: PressIndex | None,
    record_scored: pd.DataFrame | None,
    train_from: str,
) -> dict:
    """The press inputs against the record's own model on the same club-matches.

    Walk-forward like the rest: a season's club-matches that have a capture are
    predicted by a model fitted on the seasons before it, press inputs
    included, at their newest capture (the row the last run before a kickoff
    serves). ``ships`` is what ``generate_lineup_predictions`` reads before it
    hands a fixture to that model: a paired z >= ``Z_GATE`` on the Brier score
    over the record's model, more of the eleven right, ``MIN_GATE_MATCHES``
    club-matches. ``by_lead`` is the same comparison at each distance from the
    kickoff, every club-match on its newest capture inside that distance: a
    fixture is handed to the model only at a distance that ships by itself
    (``press_model_applies``). ``out_rule`` is the page's "unavailable" and "banned" lists
    held against who started: it holds while such men all but never start
    (``PRESS_OUT_RULE_MAX`` of at least ``PRESS_OUT_RULE_MIN_N``) and leaving
    them out does not cost the record's model any of its eleven on the scored
    club-matches that have a capture. Its own ``by_lead`` holds both at each
    distance from the kickoff, on the list a run at that distance reads: a
    capture's list is used only at a distance that holds by itself
    (``out_rule_applies``)."""
    if press is None or not len(press):
        return {"ships": False, "reason": "no press capture on file", "club_matches": 0}
    keys = [k for k in press.club_matches if k[1] in histories and k[0] in histories[k[1]].index_of]
    own, by_role = _press_own_elevens(histories, press, keys)
    listed_out = by_role["out"] + by_role["banned"]
    out_by_lead = _listed_out_by_lead(histories, press, keys)
    out_rule: dict[str, Any] = {
        "n": len(listed_out),
        "started": round(float(np.mean(listed_out)), 4) if listed_out else None,
        "holds": bool(len(listed_out) >= PRESS_OUT_RULE_MIN_N and float(np.mean(listed_out)) <= PRESS_OUT_RULE_MAX),
        "by_lead": out_by_lead,
    }
    result: dict[str, Any] = {
        "ships": False,
        "source": "gazzetta.it probable line-ups",
        "club_matches_with_a_capture": len(own),
        "own_eleven_right": round(float(own.mean()), 3) if len(own) else None,
        "started_by_role": {
            role: {"n": len(v), "started": round(float(np.mean(v)), 4)} for role, v in by_role.items() if v
        },
        "out_rule": out_rule,
    }
    if record_scored is None or not len(record_scored):
        return result | {"reason": "the record's model has nothing scored to compare with", "club_matches": 0}
    served = _out_rule_elevens(histories, press, record_scored)
    if served:
        legs = served.pop("by_lead")
        out_rule.update(served)
        out_rule["holds"] = bool(out_rule["holds"] and served["eleven_gain"] >= 0)
        # each distance holds on both legs of its own list: its men do not start, and leaving them out
        # does not cost the eleven (a distance with no scored club-match has not been asked: it does not hold)
        for name, band in out_by_lead.items():
            leg = legs.get(name) or {}
            band["club_matches"] = leg.get("club_matches", 0)
            band["eleven_gain"] = leg.get("eleven_gain")
            band["z_eleven"] = leg.get("z_eleven")
            band["holds"] = bool(band["holds"] and leg.get("eleven_gain") is not None and leg["eleven_gain"] >= 0)
    rows = training_rows(histories, NEXT, train_from, press=press)
    scored = []
    for season in sorted(record_scored["season"].unique()):
        train = rows[rows["season"] < season]
        test = rows[(rows["season"] == season) & rows["capture"].notna()].copy()  # every capture kept
        learnt_from = train.loc[train["capture"] == 0, ["match_id", "team"]].drop_duplicates()
        if not len(test) or len(learnt_from) < PRESS_MIN_TRAIN_MATCHES or train["y"].nunique() < 2:
            continue
        model = fit_start_model(train, NEXT, PRESS_FEATURES)
        test["p"] = start_probabilities(model, test, NEXT, PRESS_FEATURES)
        test["base"] = float(train["y"].mean())
        scored.append(test)
    if not scored:
        return result | {
            "reason": f"no season with captures to score after {PRESS_MIN_TRAIN_MATCHES} club-matches to learn from",
            "club_matches": 0,
        }
    captures = pd.concat(scored, ignore_index=True)
    every = captures[captures["capture"] == 0].reset_index(drop=True)  # the newest: the last run before a kickoff
    same = record_scored.merge(every[["match_id", "team"]].drop_duplicates(), on=["match_id", "team"])
    with_press, record = _score(every, histories, NEXT), _score(same, histories, NEXT)
    both = every.merge(
        same[["match_id", "team", "player_id", "p"]].rename(columns={"p": "p_record"}),
        on=["match_id", "team", "player_id"],
    )
    y = both["y"].to_numpy()
    unit = (both["match_id"].astype(str) + "|" + both["team"]).to_numpy()
    z = _clustered_z((both["p_record"].to_numpy() - y) ** 2 - (both["p"].to_numpy() - y) ** 2, unit)
    right, right_record = _elevens_right(every, histories, NEXT), _elevens_right(same, histories, NEXT)
    gain = (right - right_record).dropna()
    against_page = (right - own.reindex(right.index)).dropna()
    by_lead = _press_by_lead(histories, press, captures, record_scored)
    ships = bool(
        z is not None
        and z >= Z_GATE
        and with_press["club_matches"] >= MIN_GATE_MATCHES
        and with_press["eleven_right"] > record["eleven_right"]
    )
    return result | {
        "ships": ships,
        "club_matches": with_press["club_matches"],
        "test_seasons": [str(s) for s in every["season"].unique()],
        "eleven_right": with_press["eleven_right"],
        "record_model_eleven_right": record["eleven_right"],
        "own_eleven_right_same_matches": round(float(own.reindex(right.index).mean()), 3),
        # the model's eleven against the page's own: not a gate, the number to watch
        "eleven_vs_own": round(float(against_page.mean()), 3) if len(against_page) else None,
        "z_eleven_vs_own": (lambda v: round(v, 2) if v is not None else None)(_paired_z(against_page)),
        "eleven_gain": round(float(gain.mean()), 3) if len(gain) else None,
        "z_eleven_vs_record_model": (lambda v: round(v, 2) if v is not None else None)(_paired_z(gain)),
        "brier": with_press["brier"],
        "record_model_brier": record["brier"],
        "z_vs_record_model": round(z, 2) if z is not None else None,
        "by_lead": by_lead,
        "buckets": with_press["buckets"],
    }


def load_desks() -> dict[str, pd.DataFrame]:
    """The other desks' kept readings joined to the record, one table a desk
    (``press_lineups.desk_table``). A desk whose table cannot be built is left
    out and said: the gate's own numbers do not wait for it."""
    from scripts.data import press_lineups

    tables = {}
    for desk in press_lineups.DESKS:
        try:
            tables[desk] = press_lineups.desk_table(desk)
        except Exception as exc:  # noqa: BLE001 - a number to watch never costs the gate
            log.warning("line-ups: the %s readings could not be joined (%s: %s)", desk, type(exc).__name__, exc)
    return tables


def desks_record(
    histories: dict[str, ClubHistory], desks: dict[str, pd.DataFrame] | None, press: PressIndex | None = None
) -> dict[str, dict]:
    """How many of each other desk's eleven started, on the club-matches played
    since its readings are kept: each on the desk's newest reading before the
    kickoff, and by distance from it on the newest reading inside the band
    (``PRESS_LEAD_BANDS_H``). ``press_eleven_right`` is the press's own eleven
    on the same club-matches where it has a capture too.

    Numbers to watch, not a gate: nothing served reads a desk. A desk becomes
    an input of the model through ``ClubHistory.rows`` and a walk-forward of
    its own, once its readings span enough played club-matches to fit on."""
    out: dict[str, dict] = {}
    for desk, table in (desks or {}).items():
        block: dict[str, Any] = {
            "readings": int(table["captured_at"].nunique()) if len(table) else 0,
            "since": pd.Timestamp(table["captured_at"].min()).isoformat() if len(table) else None,
            "club_matches": 0,
            "eleven_right": None,
            "press_eleven_right": None,
            "press_club_matches": 0,
            "by_lead": {},
        }
        out[desk] = block
        if not len(table):
            continue
        index = PressIndex(table)
        played = [
            (match_id, team)
            for match_id, team in index.club_matches
            if team in histories and match_id in histories[team].index_of
        ]
        right, beside = [], []
        by_band: dict[tuple[float, float], list[float]] = {band: [] for band in PRESS_LEAD_BANDS_H}
        for match_id, team in played:
            started = _who_started(histories[team], match_id)
            newest = index.latest(match_id, team)
            if newest is None:
                continue  # no reading of it names enough of its eleven
            right.append(_page_right(newest, started))
            page = press.latest(match_id, team) if press is not None else None
            if page is not None:
                beside.append(_page_right(page, started))
            for sheet in index.for_training(match_id, team):
                band = _band_of(sheet.lead_h)
                if band is not None:
                    by_band[band].append(_page_right(sheet, started))
        block["club_matches"] = len(right)
        block["eleven_right"] = round(float(np.mean(right)), 3) if right else None
        block["press_club_matches"] = len(beside)
        block["press_eleven_right"] = round(float(np.mean(beside)), 3) if beside else None
        block["by_lead"] = {
            f"{lo:g}-{hi:g}h": {"club_matches": len(hits), "eleven_right": round(float(np.mean(hits)), 3)}
            for (lo, hi), hits in by_band.items()
            if hits
        }
    return out


def validate(
    squads: pd.DataFrame | None = None,
    *,
    cups: pd.DataFrame | None = None,
    press: PressIndex | None = None,
    desks: dict[str, pd.DataFrame] | None = None,
    test_seasons: tuple[str, ...] | None = None,
    train_from: str = TRAIN_FROM,
    out_path: Path | None = None,
    write: bool = True,
) -> dict:
    """Walk-forward score of both horizons, written to ``backtest.json``.

    For each test season the model is fitted on the seasons before it (from
    ``train_from``). ``gate[horizon].passed`` is what ``generate_lineup_predictions``
    reads before it writes a start probability, and ``press.ships`` before it
    hands a fixture to the model that reads the press. With no ``squads`` the
    record, the sheets outside the league, the press table and the other
    desks' readings are read from disk; with ``squads``, ``cups``, ``press``
    and ``desks`` are what the caller passes.
    """
    if squads is None:
        squads, cups, press, desks = load_squads(), load_cup_sheets(), load_press(), load_desks()
    histories = club_histories(squads, cups)
    result: dict[str, Any] = {
        "generated_at": now_utc().isoformat(),
        "train_from": train_from,
        "window": WINDOW,
        "decay": DECAY,
        "inputs": {
            "cup_sheets": {
                "seasons": sorted(cup_seasons_on_file(cups)),
                "matches": int(cups["match_id"].nunique()) if cups is not None and len(cups) else 0,
            },
            "press_club_matches": len(press) if press is not None else 0,
            # ... of which already played: ``gate_behind_the_press`` holds the table on disk to this
            "press_played_readings": press.played() if press is not None else 0,
        },
        "horizons": {},
        "gate": {},
    }
    record_scored: pd.DataFrame | None = None
    for horizon in (NEXT, AFTER):
        rows = training_rows(histories, horizon, train_from)
        seasons = sorted(rows["season"].unique()) if len(rows) else []
        tests = tuple(test_seasons) if test_seasons else tuple(seasons[1:][-4:])
        scored = []
        for season in tests:
            train = rows[rows["season"] < season]
            test = rows[rows["season"] == season].copy()
            if not len(train) or not len(test) or train["y"].nunique() < 2:
                continue
            test["p"] = start_probabilities(fit_start_model(train, horizon), test, horizon)
            test["base"] = float(train["y"].mean())
            scored.append(test)
        if not scored:
            result["horizons"][str(horizon)] = {"n": 0}
            result["gate"][str(horizon)] = {"passed": False, "skill": None, "z": None, "reason": "nothing to score"}
            continue
        every = pd.concat(scored, ignore_index=True)
        if horizon == NEXT:
            record_scored = every
        total = _score(every, histories, horizon)
        total["test_seasons"] = [str(s) for s in every["season"].unique()]
        total["by_season"] = {
            str(s): {k: v for k, v in _score(g, histories, horizon).items() if k != "buckets"}
            for s, g in every.groupby("season")
        }
        # where the eleven is hardest to call: a season's first weeks, and the league match after a cup tie
        for name, part in (
            ("first_weeks_of_a_season", every[every["prev_share"] > 0.5]),
            ("after_a_cup_tie", every[every["mid_n"] > 0]),
        ):
            if len(part):
                total[name] = {k: v for k, v in _score(part, histories, horizon).items() if k != "buckets"}
        skill, z = total["skill_vs_last_eleven"], total["z_vs_last_eleven"]
        passed = bool(
            skill is not None
            and z is not None
            and skill >= SKILL_GATE
            and z >= Z_GATE
            and total["club_matches"] >= MIN_GATE_MATCHES
        )
        result["horizons"][str(horizon)] = total
        result["gate"][str(horizon)] = {
            "passed": passed,
            "skill": skill,
            "z": z,
            "eleven_right": total["eleven_right"],
            "last_eleven_right": total["last_eleven_right"],
            "club_matches": total["club_matches"],
            "test_seasons": total["test_seasons"],
        }
    result["press"] = _press_backtest(histories, press, record_scored, train_from)
    try:
        result["desks"] = desks_record(histories, desks, press)
    except Exception as exc:  # noqa: BLE001 - two other sites' tables never cost the gate file
        log.warning("lineup gate: the other desks could not be scored (%s: %s)", type(exc).__name__, exc)
        result["desks"] = {"error": f"{type(exc).__name__}: {exc}"}
    result["bans"] = _measured_bans(histories, train_from)
    result["formation"] = _formation_hit_rate(histories, train_from, press)
    if write:
        out_path = out_path or BACKTEST_PATH
        out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_path, result, indent=2)
    return result


def gate_behind_the_press(path: Path | None = None, press: PressIndex | None = None) -> dict | None:
    """Has the press table grown past what the gate file measured? The answer
    when it has (``measured_on``, ``on_file``), else None.

    The press model is fitted at every run on all the captures on disk; its
    verdict (which distances from the kickoff it is served at) is the gate
    file's. Captures recovered from the archive land for days after a gate was
    taken, and a distance one round short of its hundred club-matches stayed
    on the record's model until the weekly job. ``PRESS_REGATE_MORE`` readings
    of played club-matches more than the gate saw (one round's page; a reading
    is a club-match at one distance from its kickoff, ``PressIndex.played``) is
    a gate to take again. A gate file that is absent or unreadable is not this rule's to mend
    (the weekly job writes it; ``check_lineup_predictions`` names it)."""
    try:
        data = json.loads((path or BACKTEST_PATH).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    press = load_press() if press is None else press
    if press is None:
        return None
    inputs = data.get("inputs")
    measured = inputs.get("press_played_readings") if isinstance(inputs, dict) else None
    on_file = press.played()
    # a gate taken before the count was kept measured nobody knows how many: taken again once
    if isinstance(measured, bool) or not isinstance(measured, int):
        return {"measured_on": None, "on_file": on_file}
    if on_file - measured < PRESS_REGATE_MORE:
        return None
    return {"measured_on": measured, "on_file": on_file}


def read_gate(path: Path | None = None) -> dict[int, dict]:
    """{horizon: {"passed", "skill", "z"}} from the backtest file; a horizon the
    file does not hold (or no file) has not passed."""
    try:
        doc = json.loads((path or BACKTEST_PATH).read_text())
    except (OSError, ValueError):
        doc = {}
    gate = doc.get("gate") if isinstance(doc, dict) else None
    out = {}
    for horizon in (NEXT, AFTER):
        g = (gate or {}).get(str(horizon))
        out[horizon] = g if isinstance(g, dict) else {"passed": False, "skill": None, "z": None}
    return out


def read_press_gate(path: Path | None = None) -> dict:
    """The backtest file's ``press`` block: ``ships`` (the model that reads
    the press is served) with ``ships_leads``, the distances from the kickoff,
    in hours, at which it is; ``out_rule.holds`` (a man the page lists as
    unavailable is left out) with ``out_rule_leads``. ``measured_by_lead`` is
    what the model measured at each distance it is served at (the headline
    numbers beside it score every match on its LAST capture, most of them on
    the eve). No file, or no block: neither. A block that names no distance
    applies at none."""
    try:
        doc = json.loads((path or BACKTEST_PATH).read_text())
    except (OSError, ValueError):
        doc = {}
    found = doc.get("press") if isinstance(doc, dict) else None
    block: dict[str, Any] = found if isinstance(found, dict) else {}
    held = block.get("out_rule")
    rule: dict[str, Any] = held if isinstance(held, dict) else {}

    def leads(bands: Any, verdict: str) -> list[list[float]]:
        return [
            [float(band["lo"]), float(band["hi"])]
            for band in (bands.values() if isinstance(bands, dict) else [])
            if isinstance(band, dict) and band.get(verdict) is True and "lo" in band and "hi" in band
        ]

    by_lead = block.get("by_lead") if block.get("ships") else None
    return {
        "ships": bool(block.get("ships")),
        "ships_leads": leads(by_lead, "ships"),
        "measured_by_lead": [
            {
                "lo": float(band["lo"]),
                "hi": float(band["hi"]),
                "club_matches": band.get("club_matches"),
                "eleven_right": band.get("eleven_right"),
                "record_model_eleven_right": band.get("record_model_eleven_right"),
            }
            for band in (by_lead.values() if isinstance(by_lead, dict) else [])
            if isinstance(band, dict) and band.get("ships") is True and "lo" in band and "hi" in band
        ],
        "out_rule": bool(rule.get("holds")),
        "out_rule_leads": leads(rule.get("by_lead"), "holds"),
        "eleven_right": block.get("eleven_right"),
        "record_model_eleven_right": block.get("record_model_eleven_right"),
        "club_matches": block.get("club_matches"),
    }


def _at_this_distance(leads: Any, sheet: PressSheet) -> bool:
    """A verdict that names no distances (a caller's own) is taken as given; the file's always names them."""
    if leads is None:
        return True
    return any(float(lo) <= sheet.lead_h < float(hi) for lo, hi in leads)


def out_rule_applies(press_gate: dict, sheet: PressSheet | None) -> bool:
    """Whether a capture's "unavailable" list is used: the rule holds, and it
    holds at this capture's distance from the kickoff."""
    if sheet is None or not press_gate.get("out_rule"):
        return False
    return _at_this_distance(press_gate.get("out_rule_leads"), sheet)


def press_model_applies(press_gate: dict, sheet: PressSheet | None) -> bool:
    """Whether a fixture is handed to the model that reads the press: it ships,
    and it ships at this capture's distance from the kickoff. The gate's
    headline scores each match on its last capture; a run four days out serves
    the first one."""
    if sheet is None or not press_gate.get("ships"):
        return False
    return _at_this_distance(press_gate.get("ships_leads"), sheet)


def press_measured_at(press_gate: dict, sheet: PressSheet | None) -> dict | None:
    """What the model that reads the press measured at this capture's distance
    from the kickoff: the numbers a page may quote beside an eleven that model
    made. None when the gate holds no measurement at this distance."""
    if sheet is None:
        return None
    for band in press_gate.get("measured_by_lead") or []:
        if float(band["lo"]) <= sheet.lead_h < float(band["hi"]):
            return {
                "hours": [float(band["lo"]), float(band["hi"])],
                "club_matches": band.get("club_matches"),
                "eleven_right": band.get("eleven_right"),
                "record_model_eleven_right": band.get("record_model_eleven_right"),
            }
    return None


# =============================================================================
# ONE CLUB'S NEXT ELEVEN
# =============================================================================


def predict_formation(hist: ClubHistory, before: int | None = None) -> dict:
    """The shape the club used most in its last five matches (the latest of
    them on a tie). ``confidence`` is the share of its last ten in that shape:
    a count, not a probability. The rule's hit rate is in the backtest file."""
    before = len(hist.matches) if before is None else before
    recent = hist.matches.iloc[max(0, before - WINDOW) : before]
    shapes = [f for f in recent["formation"].tolist() if f]
    if not shapes:
        return {
            "predicted": None,
            "confidence": None,
            "based_on_matches": 0,
            "alternatives": [],
            "last_used": None,
            "history": [],
        }
    last_five = shapes[-5:]
    top = max(last_five.count(f) for f in set(last_five))
    predicted = next(f for f in reversed(last_five) if last_five.count(f) == top)
    counts = sorted(((shapes.count(f), f) for f in set(shapes)), reverse=True)
    return {
        "predicted": predicted,
        "confidence": round(shapes.count(predicted) / len(shapes), 2),
        "based_on_matches": len(shapes),
        "alternatives": [{"formation": f, "count": n, "pct": round(100 * n / len(shapes))} for n, f in counts],
        "last_used": shapes[-1],
        "history": [
            {
                "formation": row.formation,
                "date": row.date.strftime("%Y-%m-%d"),
                "opponent": row.opponent,
                "match_id": int(row.match_id),
            }
            for row in _each(recent.iloc[::-1].head(5))
            if row.formation
        ],
    }


def _label(slot: str | None, line: str | None, formation: str | None) -> str:
    """The pitch label the pages draw for ESPN's place. Its LM / RM is the wide
    man of whatever midfield the shape has: a wing-back beside a back three, an
    inside midfielder in a midfield three, a wide midfielder otherwise."""
    if slot in ("LM", "RM"):
        parts = str(formation or "").split("-")
        if parts[0] in ("3", "5"):
            return "LWB" if slot == "LM" else "RWB"
        if len(parts) > 1 and parts[1] == "3":
            return "LCM" if slot == "LM" else "RCM"
    return _SLOT_LABEL.get(slot or "", _LINE_LABEL.get(line or "", ""))


def status_of(prob: float) -> str:
    """The page's colour bands on the measured probability (the % is beside it)."""
    return "certain" if prob >= 0.90 else "likely" if prob >= 0.70 else "rotation"


def newest_injury_list(injuries_dir: Path | None = None) -> tuple[Path | None, pd.Timestamp | None]:
    """(file, the day it was taken) of the newest daily injury snapshot, or
    (None, None). The day is the file's name: `injuries_2026-12-05.parquet`."""
    injuries_dir = injuries_dir or INJURIES_DIR
    best: tuple[Path | None, pd.Timestamp | None] = (None, None)
    for path in injuries_dir.glob("injuries_*.parquet") if injuries_dir.exists() else []:
        taken = pd.to_datetime(path.stem.split("_", 1)[1], format="%Y-%m-%d", errors="coerce")
        if pd.notna(taken) and (best[1] is None or taken > best[1]):
            best = (path, taken)
    return best


def listed_out(
    team: str,
    fixture_day: pd.Timestamp,
    names: dict[int, str],
    *,
    today: pd.Timestamp | None = None,
    injuries_dir: Path | None = None,
) -> dict[int, dict]:
    """{player id: the injury list's entry} for the club's men Transfermarkt
    lists as out on the fixture's day, from the newest daily snapshot when it is
    at most ``INJURY_MAX_AGE_DAYS`` old. A name the squad does not hold, or
    holds twice, matches nobody."""
    today = today if today is not None else pd.Timestamp(now_utc().date())
    newest, taken = newest_injury_list(injuries_dir)
    if newest is None or taken is None or (today - taken).days > INJURY_MAX_AGE_DAYS:
        return {}
    try:
        table = pd.read_parquet(newest)
    except (OSError, ValueError):
        return {}
    table = table[(table["team"] == team) & (table["is_currently_out"] == True)]  # noqa: E712
    by_name: dict[str, list[int]] = {}
    by_surname: dict[str, list[int]] = {}
    for pid, name in names.items():
        folded = _fold(name)
        by_name.setdefault(folded, []).append(pid)
        if folded:
            by_surname.setdefault(folded.split()[-1], []).append(pid)
    out: dict[int, dict] = {}
    for row in _each(table):
        back = pd.to_datetime(row.expected_return, errors="coerce")
        if pd.notna(back) and back <= fixture_day:
            continue
        folded = _fold(row.player_name)
        hit = by_name.get(folded) or (by_surname.get(folded.split()[-1]) if folded else None) or []
        if len(hit) != 1:
            continue
        out[hit[0]] = {
            "reason": "Injury",
            "description": row.injury_type if isinstance(row.injury_type, str) else "",
            "type": "missing",
            "expected_return": back.strftime("%Y-%m-%d") if pd.notna(back) else None,
            "source": f"transfermarkt {taken.strftime('%Y-%m-%d')}",
        }
    return out


def predict_club(
    hist: ClubHistory,
    model,
    *,
    fixture_day: pd.Timestamp,
    horizon: int = NEXT,
    rest_days: float | None = None,
    write_probabilities: bool = True,
    out: dict[int, dict] | None = None,
    known_before: pd.Timestamp | None = None,
    press: PressSheet | None = None,
    press_in_model: bool = False,
    press_out_rule: bool = False,
    press_measured: dict | None = None,
    ties_before: list[dict] | None = None,
) -> dict:
    """The club's predicted eleven for a fixture on ``fixture_day``, from every
    match it has in the record. ``out``: men left out by the injury list.

    ``press``: the newest capture of the press's probable line-up for this
    fixture. It is listed beside the eleven as what it is; it is an input of
    the eleven only with ``press_in_model`` (``model`` is then the one fitted
    on ``PRESS_FEATURES``), and the men it lists as unavailable or banned are
    left out only with ``press_out_rule``. Both are the backtest file's
    verdicts (``read_press_gate``), never the caller's opinion;
    ``press_measured`` is what that file measured at this capture's distance
    from the kickoff, written beside an eleven the press model made.
    ``ties_before``: the club's cup ties still to be played before the fixture
    (who plays them is not known yet: the eleven is provisional)."""
    n = len(hist.matches)
    season = _season_of(fixture_day)
    last_day: pd.Timestamp = hist.matches["date"].max()
    if rest_days is None:
        rest_days = float((fixture_day - last_day).days)
    reads_press = press is not None and press_in_model
    rows = hist.rows(
        n,
        season=season,
        rest_days=rest_days,
        day=fixture_day,
        known_before=known_before,
        press=press if reads_press else None,
    )
    if not len(rows):
        return {}
    rows["p"] = start_probabilities(model, rows, horizon, PRESS_FEATURES if reads_press else None)
    out = dict(out or {})
    if press is not None and press_out_rule:
        for pid, (role, _share) in press.roles.items():
            if role in ("out", "banned") and pid not in out:
                out[pid] = {
                    "reason": "Suspension" if role == "banned" else "Unavailable",
                    "description": "listed by the press",
                    "type": "suspended" if role == "banned" else "missing",
                    "expected_return": None,
                    "source": f"gazzetta {press.captured_at.strftime('%Y-%m-%d')}",
                }
    rows["out"] = rows["player_id"].isin(list(out))
    last = n - 1
    col = hist.column
    in_season = hist.matches["season"].to_numpy() == season

    def cautions(j: int) -> int:
        """His count this season as of the club's last match (0 before its first)."""
        return int(hist.season_yellows[last, j]) if in_season[last] else 0

    lines = {int(r.player_id): _CODE_LINE.get(int(hist.line_before[n, col[r.player_id]])) for r in _each(rows)}
    banned = {
        int(r.player_id): (
            "Red card" if r.red_last else f"Yellow card no. {int(hist.season_yellows[last, col[r.player_id]])}"
        )
        for r in _each(rows)
        if horizon == NEXT and (r.red_last or r.yel_ban)
    }

    formation = predict_formation(hist)
    free = rows[~rows["out"] & ~rows["player_id"].isin(list(banned))]
    placed = choose_eleven(hist, n, free, formation["predicted"])
    eleven_ids = list(placed)
    eleven = rows[rows["player_id"].isin(eleven_ids)]
    slots = _formation_slots(hist, formation["predicted"], n)
    last_eleven = {int(p) for p in hist.players[hist.started[last] > 0]}

    def entry(r: Any, slot: str | None) -> dict:
        pid = int(r.player_id)
        j = col[r.player_id]
        minutes = float(hist.minutes[in_season, j].sum())
        shirt = hist.shirts.get(pid)
        return {
            "name": hist.names.get(pid, ""),
            "player_id": pid,
            "position": lines.get(pid),
            "position_label": _label(slot, lines.get(pid), formation["predicted"]),
            "shirt_number": int(shirt) if shirt is not None and not pd.isna(shirt) else None,
            # no passed gate, no probability: the eleven is listed and nothing is claimed for it
            "start_pct": round(100 * float(r.p), 1) if write_probabilities else None,
            "status": status_of(float(r.p)) if write_probabilities else None,
            "started_last": pid in last_eleven,
            "starts_last_5": int(hist.started[max(0, n - 5) :, j].sum()),
            "season_minutes": int(minutes),
            "season_goals": int(hist.goals[in_season, j].sum()),
            "season_yellows": cautions(j),
            "xg_per90": round(float(hist.xg[in_season, j].sum()) * 90 / minutes, 2) if minutes >= 270 else None,
        }

    order = {s: i for i, s in reversed(list(enumerate(slots)))}
    xi = sorted(
        (entry(r, placed.get(int(r.player_id))) | {"_slot": placed.get(int(r.player_id))} for r in _each(eleven)),
        key=lambda e: (order.get(e["_slot"], 99), -(e["start_pct"] or 0)),
    )
    for e in xi:
        e.pop("_slot")
    # behind them: the men of the last squads, of the cup tie since, and the ones the page puts on the bench
    around = (rows["absent"] <= 1) | (rows["mid_named"].fillna(0) > 0) | (rows["pr_bench"].fillna(0) > 0)
    behind = rows[
        ~rows["player_id"].isin(eleven_ids) & ~rows["out"] & ~rows["player_id"].isin(list(banned)) & around
    ].nlargest(BENCH_SIZE, "p")
    bench = [entry(r, None) for r in _each(behind)]

    unavailable = []
    for pid, why in banned.items():
        unavailable.append(
            {
                "name": hist.names.get(pid, ""),
                "player_id": pid,
                "position": lines.get(pid),
                "reason": "Suspension",
                "description": f"{why} v {hist.matches['opponent'].iat[last]}",
                "type": "suspended",  # the pages colour a ban apart from an injury ("missing")
                "expected_return": None,
                "source": "match record",
            }
        )
    candidates = set(rows["player_id"])
    for pid, info in out.items():
        # a man the page lists as out is shown even when he has been gone too long to be a candidate
        if pid in col and (pid in candidates or str(info.get("source", "")).startswith("gazzetta")):
            line = lines.get(pid) or _CODE_LINE.get(int(hist.line_before[n, col[pid]]))
            unavailable.append({"name": hist.names.get(pid, ""), "player_id": pid, "position": line, **info})

    season_cards = {}
    for r in _each(rows):
        j = col[r.player_id]
        yellows, reds = cautions(j), int(hist.red[in_season, j].sum())
        if yellows >= 3 or reds:
            to_ban = cautions_to_ban(yellows)
            season_cards[str(int(r.player_id))] = {
                "name": hist.names.get(int(r.player_id), ""),
                "yellows": yellows,
                "reds": reds,
                "next_ban_at": yellows + to_ban,
                "risk_level": "high" if to_ban == 1 else "medium" if to_ban == 2 else "low",
            }
    at_risk = [{"name": c["name"], "yellows": c["yellows"]} for c in season_cards.values() if c["risk_level"] == "high"]

    names_in = [e["name"] for e in xi if e["player_id"] not in last_eleven]
    gone = [pid for pid in last_eleven if pid not in eleven_ids]
    changes = []
    for i, pid in enumerate(gone):
        why = (
            "suspended"
            if pid in banned
            else f"listed out ({out[pid]['source']})"
            if pid in out
            else "less likely to start"
        )
        changes.append(
            {"out": hist.names.get(pid, ""), "in": names_in[i] if i < len(names_in) else None, "reason": why}
        )

    said = None
    if press is not None:

        def written(man: dict) -> str:
            name = str(man.get("name") or "")
            return hist.names.get(man["player_id"], name) if man["player_id"] is not None else name.title()

        said = {
            "source": "gazzetta.it",
            "captured_at": press.captured_at.isoformat(),
            "hours_before_kickoff": round(float(press.lead_h), 1),
            "formation": press.formation,
            "eleven": [
                {"name": written(man), "player_id": man["player_id"], "in_predicted": man["player_id"] in eleven_ids}
                for man in press.eleven
            ],
            "same_as_predicted": sum(1 for man in press.eleven if man["player_id"] in eleven_ids),
            "in_the_model": bool(reads_press),
            "measured": press_measured if reads_press else None,
            "out_rule": bool(press_out_rule),
        }
    return {
        "team": hist.team,
        "formation": formation,
        "predicted_xi": xi,
        "bench": bench,
        "unavailable": unavailable,
        "changes": changes,
        "suspension_risk": at_risk,
        "yellow_cards": season_cards,
        "horizon": horizon,
        # the match between is not played yet, or a cup tie is: who plays it is an input of this eleven
        "provisional": horizon != NEXT or bool(ties_before),
        "ties_before": list(ties_before or []),
        "press": said,
        "record_through": last_day.strftime("%Y-%m-%d"),
    }


# =============================================================================
# THE FILE
# =============================================================================


def _fixtures(path: Path) -> list[dict]:
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    rows = doc.get("predictions") if isinstance(doc, dict) else None
    out = []
    for p in rows or []:
        day = pd.to_datetime(str(p.get("date") or "")[:10], errors="coerce")
        if p.get("home_team") and p.get("away_team") and pd.notna(day):
            out.append(
                {
                    "match": p.get("match") or f"{p['home_team']} vs {p['away_team']}",
                    "home_team": p["home_team"],
                    "away_team": p["away_team"],
                    "day": day,
                }
            )
    return sorted(out, key=lambda f: f["day"])


def ties_to_play(today: pd.Timestamp | None = None) -> dict[str, list[dict]]:
    """{club: [{"date", "competition"}]} of the matches each club's calendar
    lists as still to play from today on, every competition, the league's own
    included (the caller knows those). A calendar that cannot be read is no
    tie, and the log says so."""
    from config.settings import get_current_season
    from scripts.data.build_espn_record import club_matches

    today = today if today is not None else pd.Timestamp(now_utc().date())
    try:
        calendars = club_matches(get_current_season())
    except (OSError, ValueError) as exc:
        log.warning("line-ups: the club calendars are unreadable (%s): no cup tie to play is named", exc)
        return {}
    out: dict[str, list[dict]] = {}
    for club, block in calendars.items():
        for match in block.get("matches") or []:
            day = pd.Timestamp(match["ts"], unit="s", tz="UTC").tz_convert("Europe/Rome").tz_localize(None).normalize()
            if not match.get("played") and day >= today:
                out.setdefault(club, []).append({"date": day.strftime("%Y-%m-%d"), "competition": match["competition"]})
    return out


def _is_played(hist: ClubHistory | None, opponent: str, day: pd.Timestamp) -> bool:
    if hist is None:
        return False
    near = (hist.matches["date"] - day).abs() <= pd.Timedelta(1, "D")
    return bool((near & (hist.matches["opponent"] == opponent)).any())


def is_stale(
    out_path: Path | None = None,
    *,
    max_age_hours: float = 12.0,
    sources: tuple[Path, ...] | None = None,
) -> bool:
    """Is the file behind what it is built from? Absent, older than
    ``max_age_hours`` (the injury list moves daily), or older than the record's
    squads or the fixture list: a match ingested or a round added since it was
    written changes every eleven it holds."""
    out_path = out_path or OUT_PATH
    try:
        written = out_path.stat().st_mtime
    except OSError:
        return True
    if now_utc().timestamp() - written > max_age_hours * 3600:
        return True
    # the gate file too (a start % must not outlive a gate that stopped passing),
    # and the day's injury list: a man listed out this morning is not in the eleven
    if sources is None:
        injury_list, _taken = newest_injury_list()
        sources = (
            LINEUPS_PATH,
            PLAYER_STATS_PATH,
            FIXTURES_PATH,
            BACKTEST_PATH,
            CUP_LINEUPS_PATH,  # a cup tie played since: who was rested for it
            PRESS_PATH,  # a new capture of the press's probable line-ups
            *([injury_list] if injury_list else []),
        )
    for source in sources:
        try:
            if source.stat().st_mtime > written:
                return True
        except OSError:
            continue
    return False


def generate_lineup_predictions(
    *,
    fixtures_path: Path | None = None,
    out_path: Path | None = None,
    archive_dir: Path | None = None,
    squads: pd.DataFrame | None = None,
    cups: pd.DataFrame | None = None,
    press: PressIndex | None = None,
    gate: dict[int, dict] | None = None,
    press_gate: dict | None = None,
    ties: dict[str, list[dict]] | None = None,
    today: pd.Timestamp | None = None,
) -> dict:
    """Predict every club's next eleven (and, provisionally, the one after) and
    write the file. A fixture the record already holds keeps the entry it had:
    what was predicted for a played match is not rewritten after it, and stays
    on file through the day after it when the fixture list has let it go
    (``KEEP_SAID_DAYS``).

    With no ``squads`` everything is read from disk (the record, the sheets
    outside the league, the press table, the cup ties still to play); with
    ``squads``, the other inputs are what the caller passes."""
    fixtures_path, out_path = fixtures_path or FIXTURES_PATH, out_path or OUT_PATH
    fixtures = _fixtures(fixtures_path)
    if not fixtures:
        log.info("lineup predictions: no upcoming fixture on file")
        return {}
    from_disk = squads is None
    if squads is None:
        squads, cups, press = load_squads(), load_cup_sheets(), load_press()
        ties = ties_to_play() if ties is None else ties
    ties = ties or {}
    histories = club_histories(squads, cups)
    gate = read_gate() if gate is None else gate
    if press_gate is None:
        # the file's verdict when everything is read from disk; a caller that hands the inputs over hands this too
        press_gate = read_press_gate() if from_disk else {"ships": False, "out_rule": False}
    now = pd.Timestamp(now_utc())
    if today is not None:
        now = pd.Timestamp(today).tz_localize("UTC") + pd.Timedelta(1, "D")
    try:
        before = json.loads(out_path.read_text()).get("matches") or {}
    except (OSError, ValueError, AttributeError):
        before = {}

    models: dict[int, Any] = {}

    def model_for(horizon: int):
        if horizon not in models:
            models[horizon] = fit_start_model(training_rows(histories, horizon), horizon)
        return models[horizon]

    def press_model():
        if 0 not in models:
            models[0] = fit_start_model(training_rows(histories, NEXT, press=press), NEXT, PRESS_FEATURES)
        return models[0]

    ahead: dict[str, list[pd.Timestamp]] = {}  # club -> the days of its unplayed fixtures so far
    teams: dict[str, dict] = {}
    matches: dict[str, dict] = {}
    for fx in fixtures:
        sides: dict[str, dict] = {}
        played = _is_played(histories.get(fx["home_team"]), fx["away_team"], fx["day"])
        if played:
            if fx["match"] in before:
                matches[fx["match"]] = before[fx["match"]]
            continue
        for side, team, _opp in (
            ("home", fx["home_team"], fx["away_team"]),
            ("away", fx["away_team"], fx["home_team"]),
        ):
            hist = histories.get(team)
            if hist is None or not len(hist.matches):
                log.warning("lineup predictions: %s has no match in the record", team)
                sides[side] = {}
                continue
            earlier = ahead.get(team, [])
            horizon = len(earlier) + 1
            if horizon > AFTER or (earlier and (fx["day"] - earlier[-1]).days <= 0):
                sides[side] = {}  # two unplayed matches before it: nothing is said yet
                continue
            sheet = press.for_fixture(team, fx["day"], now) if press is not None and horizon == NEXT else None
            reads_press = press_model_applies(press_gate, sheet)
            # a calendar entry dated on or before the last sheet on file is a match already played, whatever
            # the calendar says of it until it is listed again: its sheet is an input, not a tie to wait for
            on_file = max(
                [hist.matches["date"].max(), *([pd.Timestamp(hist.cup_days.max())] if len(hist.cup_days) else [])]
            ).strftime("%Y-%m-%d")
            between = [
                tie
                for tie in ties.get(team, [])
                if on_file < tie["date"] < fx["day"].strftime("%Y-%m-%d")
                and tie["date"] not in {d.strftime("%Y-%m-%d") for d in earlier}
            ]
            lineup = predict_club(
                hist,
                press_model() if reads_press else model_for(horizon),
                fixture_day=fx["day"],
                horizon=horizon,
                rest_days=float((fx["day"] - earlier[-1]).days) if earlier else None,
                write_probabilities=bool(gate.get(horizon, {}).get("passed")),
                out=listed_out(team, fx["day"], hist.names, today=today),
                known_before=earlier[-1] if earlier else None,
                press=sheet,
                press_in_model=reads_press,
                press_out_rule=out_rule_applies(press_gate, sheet),
                press_measured=press_measured_at(press_gate, sheet),
                ties_before=between,
            )
            sides[side] = lineup
            if horizon == NEXT and lineup:
                teams[team] = lineup
        for team in (fx["home_team"], fx["away_team"]):
            ahead.setdefault(team, []).append(fx["day"])
        matches[fx["match"]] = {
            "match": fx["match"],
            "home_team": fx["home_team"],
            "away_team": fx["away_team"],
            "date": fx["day"].strftime("%Y-%m-%d"),
            "home_lineup": sides.get("home", {}),
            "away_lineup": sides.get("away", {}),
        }

    # What was said before a match stays on file through the day after it: the
    # fixture list drops a match once it has kicked off, and the club page
    # grades the prediction against the official sheet for half a day
    # (lineup_fetcher.SHEET_KEEP_HOURS). An entry nobody can date is not kept.
    day0 = pd.Timestamp(today).normalize() if today is not None else now.tz_localize(None).normalize()
    kept_days = {(day0 - pd.Timedelta(back, "D")).strftime("%Y-%m-%d") for back in range(KEEP_SAID_DAYS + 1)}
    for name, entry in before.items():
        if name not in matches and isinstance(entry, dict) and str(entry.get("date") or "")[:10] in kept_days:
            matches[name] = entry

    output = {
        "generated_at": now_utc().isoformat(),
        "source": "match record",
        "gate": {str(h): gate.get(h, {}) for h in (NEXT, AFTER)},
        "press_gate": press_gate,
        "inputs": {
            "cup_sheets": bool(cups is not None and len(cups)),
            "press_club_matches": len(press) if press is not None else 0,
        },
        "match_count": len(matches),
        "team_count": len(teams),
        "matches": matches,
        "teams": teams,
    }
    atomic_write_json(out_path, output, indent=2)
    # one copy a day: what was said before each match stays on file after it
    archive_dir = archive_dir or ARCHIVE_DIR
    archive_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(archive_dir / f"predictions_{now_utc().strftime('%Y%m%d')}.json", output, indent=1)
    log.info("lineup predictions: %d matches, %d clubs -> %s", len(matches), len(teams), out_path)
    return output


# =============================================================================
# THE OFFICIAL SHEET AGAINST THE PREDICTED ONE
# =============================================================================


def assess_lineup_impact(
    predicted_names: list[str],
    confirmed_names: list[str],
    team: str,
    player_xg_map: dict | None = None,
) -> dict:
    """Compare predicted vs confirmed lineup and assess the impact.

    Called when real lineups drop ~1h before kickoff. Returns a concise
    impact assessment: which players changed, whether the confirmed XI
    is stronger/weaker, and whether the match prediction should be trusted.

    Args:
        predicted_names: List of 11 predicted starter names.
        confirmed_names: List of 11 confirmed starter names.
        team: Team name (for context).
        player_xg_map: Optional dict player_name → xG per 90. Used to
            compute squad strength delta. If None, only reports overlap.

    Returns:
        Dict with overlap, changes, strength_delta, and verdict.
    """
    # Fuzzy name matching for cross-source comparison
    import difflib
    import unicodedata

    def _norm(name):
        nfkd = unicodedata.normalize("NFKD", name)
        stripped = "".join(c for c in nfkd if not unicodedata.combining(c))
        return " ".join(stripped.lower().split()).replace(".", "")

    pred_norm = {_norm(n): n for n in predicted_names}
    conf_norm = {_norm(n): n for n in confirmed_names}

    # Match confirmed names to predicted names
    matched_pred = set()
    matched_conf = set()
    name_matches = {}  # confirmed_name → predicted_name

    for cn, c_orig in conf_norm.items():
        # Exact normalized match
        if cn in pred_norm:
            matched_pred.add(cn)
            matched_conf.add(cn)
            name_matches[c_orig] = pred_norm[cn]
            continue
        # Fuzzy match
        best_ratio = 0.0
        best_pn = None
        for pn, p_orig in pred_norm.items():
            if pn in matched_pred:
                continue
            ratio = difflib.SequenceMatcher(None, cn, pn).ratio()
            # Also try last-name matching
            c_last = cn.split()[-1] if cn.split() else ""
            p_last = pn.split()[-1] if pn.split() else ""
            last_ratio = difflib.SequenceMatcher(None, c_last, p_last).ratio()
            effective = max(ratio, last_ratio * 0.9)
            if effective > best_ratio:
                best_ratio = effective
                best_pn = pn
        if best_pn and best_ratio >= 0.75:
            matched_pred.add(best_pn)
            matched_conf.add(cn)
            name_matches[c_orig] = pred_norm[best_pn]

    overlap = len(matched_conf)

    # Players in confirmed but NOT predicted (surprises)
    surprise_in = [conf_norm[cn] for cn in conf_norm if cn not in matched_conf]
    # Players predicted but NOT confirmed (dropped/rested)
    surprise_out = [pred_norm[pn] for pn in pred_norm if pn not in matched_pred]

    # Compute squad strength delta if xG data available
    strength_delta = None
    pred_xg = 0.0
    conf_xg = 0.0
    key_changes = []

    if player_xg_map:
        xg_norm = {_norm(k): v for k, v in player_xg_map.items()}

        for name in predicted_names:
            pred_xg += xg_norm.get(_norm(name), 0)
        for name in confirmed_names:
            conf_xg += xg_norm.get(_norm(name), 0)

        if pred_xg > 0:
            strength_delta = round((conf_xg - pred_xg) / pred_xg * 100, 1)

        # Identify key changes (players with highest xG impact)
        for name in surprise_out:
            xg = xg_norm.get(_norm(name), 0)
            if xg > 0.2:  # notable xG contributor
                key_changes.append(
                    {
                        "player": name,
                        "direction": "out",
                        "xg_per90": round(xg, 2),
                    }
                )
        for name in surprise_in:
            xg = xg_norm.get(_norm(name), 0)
            if xg > 0.2:
                key_changes.append(
                    {
                        "player": name,
                        "direction": "in",
                        "xg_per90": round(xg, 2),
                    }
                )
        key_changes.sort(key=lambda c: c["xg_per90"], reverse=True)

    # Verdict
    changes = 11 - overlap
    if changes == 0:
        verdict = "as_predicted"
        verdict_text = "Lineup matches prediction exactly"
    elif changes <= 2 and (strength_delta is None or abs(strength_delta) < 5):
        verdict = "minor_changes"
        verdict_text = f"{changes} change{'s' if changes > 1 else ''}, minimal impact"
    elif strength_delta is not None and strength_delta < -10:
        verdict = "weaker"
        verdict_text = f"{changes} changes, significantly weaker ({strength_delta:+.0f}%)"
    elif strength_delta is not None and strength_delta > 10:
        verdict = "stronger"
        verdict_text = f"{changes} changes, stronger than expected ({strength_delta:+.0f}%)"
    elif changes >= 4:
        verdict = "major_rotation"
        verdict_text = f"{changes} changes — heavy rotation, prediction less reliable"
    else:
        verdict = "moderate_changes"
        verdict_text = f"{changes} changes"
        if strength_delta is not None:
            verdict_text += f" ({strength_delta:+.0f}% strength)"

    return {
        "team": team,
        "overlap": overlap,
        "changes": changes,
        "surprise_in": surprise_in,
        "surprise_out": surprise_out,
        "predicted_xi_xg90": round(pred_xg, 2),
        "confirmed_xi_xg90": round(conf_xg, 2),
        "strength_delta_pct": strength_delta,
        "key_changes": key_changes,
        "verdict": verdict,
        "verdict_text": verdict_text,
    }


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Predicted line-ups from the match record")
    parser.add_argument("--validate", action="store_true", help="walk-forward backtest, written to the gate file")
    args = parser.parse_args()
    if args.validate:
        res = validate()
        for horizon, block in res["horizons"].items():
            if not block.get("n"):
                continue
            print(
                f"horizon {horizon}: n={block['n']} club-matches={block['club_matches']} brier={block['brier']} "
                f"last eleven={block['brier_last_eleven']} base={block['brier_base']} "
                f"skill={block['skill_vs_last_eleven']} z={block['z_vs_last_eleven']} "
                f"eleven right {block['eleven_right']} v {block['last_eleven_right']} "
                f"{'PASS' if res['gate'][horizon]['passed'] else '-'}"
            )
        print("bans:", json.dumps(res["bans"]))
        print("formation:", res["formation"])
    else:
        out = generate_lineup_predictions()
        print(f"{out.get('match_count', 0)} matches, {out.get('team_count', 0)} clubs")
