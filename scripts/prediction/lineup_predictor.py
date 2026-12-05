#!/usr/bin/env python3
"""Who starts: a start probability for every squad member, from the match record.

Writes ``data/upcoming/lineup_predictions.json``: for each club with a fixture,
the eleven most likely to start its next match, the bench behind them, the
formation and who is banned or listed injured. The pages, the Telegram cards
and the player-prop engine read that file (a predicted starter is priced
P(starts) x starter + (1 - P(starts)) x substitute).

Everything comes from the match record (``scripts/data/build_espn_record.py``):
the matchday squads with who started, in which formation and where
(``data/external/espn/lineups.parquet``) and the minutes and cards of the
player table. No other site is opened. The predictor this replaces (2,600
lines) read one Sofascore JSON per match, which no longer exist: no line-up had
been predicted since the 2026-12 rebuild, and its start% was overconfident in
every bucket the one time it was measured (a predicted eleven at 92% started
74% of the time).

The model
---------
One gradient-boosted classifier on what the record held BEFORE the match
(``ClubHistory.rows``): how often and how long the man played in the club's
last ten matches (recent ones weigh more), whether he started the last one and
the one before, how many squads in a row he has missed, a red card or a caution
that carries a ban in the last match (``is_ban_count``), the days since it, his
line. It is fitted at run time on every played match since 2017-18: no
model file, nothing to go stale, and a fixture is served on the row it will be
trained on once played (one builder for both).

A club's SECOND upcoming fixture has an unplayed match in front of it. It gets
its own model (``AFTER``): history up to the last played match, no ban (it is
served in the match between), marked ``provisional`` in the file.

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
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config.settings import DATA_DIR, atomic_write_json
from scripts.utils.match_timing import now_utc

log = logging.getLogger(__name__)

LINEUPS_PATH = DATA_DIR / "external" / "espn" / "lineups.parquet"
PLAYER_STATS_PATH = DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet"
PLAYERS_PATH = DATA_DIR / "external" / "espn" / "players.parquet"
INJURIES_DIR = DATA_DIR / "external" / "injuries"
FIXTURES_PATH = DATA_DIR / "upcoming" / "predictions.json"
OUT_PATH = DATA_DIR / "upcoming" / "lineup_predictions.json"
ARCHIVE_DIR = DATA_DIR / "lineup_history"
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
FEATURES: dict[int, list[str]] = {
    NEXT: _HABITS + ["red_last", "red_before", "yel_ban"],
    # the ban is served in the match between, and that match is not played yet
    AFTER: _HABITS,
}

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

    def __post_init__(self) -> None:
        self.column: dict[int, int] = {int(p): j for j, p in enumerate(self.players)}
        self.index_of: dict[int, int] = {int(m): i for i, m in enumerate(self.matches["match_id"])}

    @classmethod
    def build(cls, team: str, rows: pd.DataFrame) -> ClubHistory:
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
        r = rows["match_id"].map({m: i for i, m in enumerate(matches["match_id"])}).to_numpy()
        c = rows["player_id"].map({p: j for j, p in enumerate(players)}).to_numpy()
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
        if "listed_position" in latest.columns:
            profile = latest["listed_position"].reindex(players).map(_LINE_CODE).fillna(0).to_numpy(int)
            line_before = np.where(line_before > 0, line_before, profile[None, :])
        return cls(
            team=team,
            matches=matches,
            players=players,
            names={int(r.Index): str(r.player_name) for r in _each(latest)},
            shirts={int(r.Index): float(r.shirt_number) for r in _each(latest)},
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
        )

    def rows(self, hist_end: int, *, season: str, rest_days: float, labels_at: int | None = None) -> pd.DataFrame:
        """A row per man the club named in its last ``WINDOW`` matches before
        ``hist_end``, on those matches alone. The match being predicted is
        ``labels_at`` when it has been played (its sheet is the label and
        nothing else of it is read) and not in the record at all when served.
        ``season`` and ``rest_days`` are the fixture's own: its season, and the
        days from the club's previous fixture to it."""
        lo = max(0, hist_end - WINDOW)
        if hist_end <= lo:
            return pd.DataFrame()
        weights = DECAY ** np.arange(hist_end - 1 - lo, -1, -1.0)
        total = weights.sum()
        named = self.in_squad[lo:hist_end]
        cand = np.flatnonzero(named.any(axis=0))
        if not len(cand):
            return pd.DataFrame()
        w = weights[:, None]
        last = hist_end - 1
        seasons = self.matches["season"].to_numpy()
        # A ban is served in the club's next match, and the one earned in the last
        # round is served in the next season's first (34 cautions and 18 red cards
        # since 2017-18, none started the opener: `into_next_season` in the gate
        # file; the first version dropped the caution's ban at the season's end and
        # kept the red card's). A club back after a season elsewhere served it there.
        carries = float(seasons[last] == season or _follows(season, seasons[last]))
        line = self.line_before[hist_end, cand]
        out = pd.DataFrame(
            {
                "team": self.team,
                "player_id": self.players[cand],
                "ew_start": (w * self.started[lo:hist_end, cand]).sum(0) / total,
                "ew_squad": (w * named[:, cand]).sum(0) / total,
                "ew_min": (w * np.clip(self.minutes[lo:hist_end, cand], 0, 90) / 90.0).sum(0) / total,
                "last_start": self.started[last, cand],
                "last_squad": self.in_squad[last, cand],
                "last_min": np.clip(self.minutes[last, cand], 0, 90) / 90.0,
                "start2": self.started[last - 1, cand] if last >= 1 else 0.0,
                # squads in a row he has just missed (every candidate was in one of them)
                "absent": named[::-1][:, cand].argmax(axis=0).astype(float),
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
            }
        )
        if labels_at is not None:
            out["y"] = self.started[labels_at, cand]
        return out


def club_histories(squads: pd.DataFrame) -> dict[str, ClubHistory]:
    return {str(team): ClubHistory.build(str(team), rows) for team, rows in squads.groupby("team")}


def training_rows(histories: dict[str, ClubHistory], horizon: int = NEXT, train_from: str = TRAIN_FROM) -> pd.DataFrame:
    """Every played club-match from ``train_from`` on as the rows it would have
    been served on: for ``AFTER``, with the match before it not yet played."""
    parts = []
    for hist in histories.values():
        dates = hist.matches["date"].to_numpy()
        seasons = hist.matches["season"].to_numpy()
        ids = hist.matches["match_id"].to_numpy()
        for i in range(horizon, len(ids)):
            if seasons[i] < train_from:
                continue
            rest = (dates[i] - dates[i - 1]) / np.timedelta64(1, "D")
            rows = hist.rows(i - (horizon - 1), season=seasons[i], rest_days=float(rest), labels_at=i)
            if len(rows):
                rows["match_id"], rows["season"] = ids[i], seasons[i]
                parts.append(rows)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def fit_start_model(rows: pd.DataFrame, horizon: int = NEXT):
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(max_depth=4, max_iter=300, learning_rate=0.05, random_state=0)
    return model.fit(rows[FEATURES[horizon]].to_numpy(float), rows["y"].to_numpy(int))


def start_probabilities(model, rows: pd.DataFrame, horizon: int = NEXT) -> np.ndarray:
    return model.predict_proba(rows[FEATURES[horizon]].to_numpy(float))[:, 1]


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


def _score(test: pd.DataFrame, histories: dict[str, ClubHistory], horizon: int) -> dict:
    y = test["y"].to_numpy()
    p = test["p"].to_numpy()
    again = test["last_start"].to_numpy()  # "the eleven that started last time start again"
    brier, brier_last = float(((p - y) ** 2).mean()), float(((again - y) ** 2).mean())
    brier_base = float(((test["base"].to_numpy() - y) ** 2).mean())
    unit = (test["match_id"].astype(str) + "|" + test["team"]).to_numpy()
    by_match = test.groupby(["match_id", "team"], sort=False)
    right = []
    for key, club in by_match:
        pair: Any = key  # (match_id, team)
        hist = histories[str(pair[1])]
        before = hist.index_of[int(pair[0])] - (horizon - 1)  # the last match the row was built on, plus one
        eleven = choose_eleven(hist, before, club, predict_formation(hist, before)["predicted"])
        right.append(float(club.loc[club["player_id"].isin(list(eleven)), "y"].sum()))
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


def _formation_hit_rate(histories: dict[str, ClubHistory], train_from: str) -> dict:
    hits = n = 0
    for hist in histories.values():
        seasons = hist.matches["season"].to_numpy()
        for i in range(5, len(seasons)):
            actual = hist.matches["formation"].iat[i]
            if seasons[i] < train_from or not actual:
                continue
            n += 1
            hits += int(predict_formation(hist, i)["predicted"] == actual)
    return {"n": n, "hit_rate": round(hits / n, 4) if n else None}


def validate(
    squads: pd.DataFrame | None = None,
    *,
    test_seasons: tuple[str, ...] | None = None,
    train_from: str = TRAIN_FROM,
    out_path: Path | None = None,
    write: bool = True,
) -> dict:
    """Walk-forward score of both horizons, written to ``backtest.json``.

    For each test season the model is fitted on the seasons before it (from
    ``train_from``). ``gate[horizon].passed`` is what ``generate_lineup_predictions``
    reads before it writes a start probability.
    """
    squads = load_squads() if squads is None else squads
    histories = club_histories(squads)
    result: dict[str, Any] = {
        "generated_at": now_utc().isoformat(),
        "train_from": train_from,
        "window": WINDOW,
        "decay": DECAY,
        "horizons": {},
        "gate": {},
    }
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
        total = _score(every, histories, horizon)
        total["test_seasons"] = [str(s) for s in every["season"].unique()]
        total["by_season"] = {
            str(s): {k: v for k, v in _score(g, histories, horizon).items() if k != "buckets"}
            for s, g in every.groupby("season")
        }
        early = every[every["prev_share"] > 0.5]
        if len(early):
            total["first_weeks_of_a_season"] = {
                k: v for k, v in _score(early, histories, horizon).items() if k != "buckets"
            }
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
    result["bans"] = _measured_bans(histories, train_from)
    result["formation"] = _formation_hit_rate(histories, train_from)
    if write:
        out_path = out_path or BACKTEST_PATH
        out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_path, result, indent=2)
    return result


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
) -> dict:
    """The club's predicted eleven for a fixture on ``fixture_day``, from every
    match it has in the record. ``out``: men left out by the injury list."""
    n = len(hist.matches)
    season = _season_of(fixture_day)
    last_day: pd.Timestamp = hist.matches["date"].max()
    if rest_days is None:
        rest_days = float((fixture_day - last_day).days)
    rows = hist.rows(n, season=season, rest_days=rest_days)
    if not len(rows):
        return {}
    rows["p"] = start_probabilities(model, rows, horizon)
    out = out or {}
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
    behind = rows[
        ~rows["player_id"].isin(eleven_ids)
        & ~rows["out"]
        & ~rows["player_id"].isin(list(banned))
        & (rows["absent"] <= 1)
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
    for pid, info in out.items():
        if pid in col and pid in set(rows["player_id"]):
            unavailable.append({"name": hist.names.get(pid, ""), "player_id": pid, "position": lines.get(pid), **info})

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
        "provisional": horizon != NEXT,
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
        sources = (LINEUPS_PATH, PLAYER_STATS_PATH, FIXTURES_PATH, BACKTEST_PATH, *([injury_list] if injury_list else []))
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
    gate: dict[int, dict] | None = None,
    today: pd.Timestamp | None = None,
) -> dict:
    """Predict every club's next eleven (and, provisionally, the one after) and
    write the file. A fixture the record already holds keeps the entry it had:
    what was predicted for a played match is not rewritten after it."""
    fixtures_path, out_path = fixtures_path or FIXTURES_PATH, out_path or OUT_PATH
    fixtures = _fixtures(fixtures_path)
    if not fixtures:
        log.info("lineup predictions: no upcoming fixture on file")
        return {}
    squads = load_squads() if squads is None else squads
    histories = club_histories(squads)
    gate = read_gate() if gate is None else gate
    try:
        before = json.loads(out_path.read_text()).get("matches") or {}
    except (OSError, ValueError, AttributeError):
        before = {}

    models: dict[int, Any] = {}

    def model_for(horizon: int):
        if horizon not in models:
            models[horizon] = fit_start_model(training_rows(histories, horizon), horizon)
        return models[horizon]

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
            lineup = predict_club(
                hist,
                model_for(horizon),
                fixture_day=fx["day"],
                horizon=horizon,
                rest_days=float((fx["day"] - earlier[-1]).days) if earlier else None,
                write_probabilities=bool(gate.get(horizon, {}).get("passed")),
                out=listed_out(team, fx["day"], hist.names, today=today),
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

    output = {
        "generated_at": now_utc().isoformat(),
        "source": "match record",
        "gate": {str(h): gate.get(h, {}) for h in (NEXT, AFTER)},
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
