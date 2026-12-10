"""Team, rating and squad features from the ESPN match record.

Source tables (written by ``scripts/data/build_espn_record.py``):

    data/external/espn/matches.parquet                  one row per finished match, boxscore by side
    data/external/sofascore/all_shots_with_xg.parquet   one row per shot, with our own xG
    data/external/sofascore/player_match_stats.parquet  one row per player who played
    data/external/espn/players.parquet                  one row per player (birth date)

Three families, every column prefixed ``es_`` (``home_es_*`` / ``away_es_*`` per
side, bare ``es_*`` for the match):

1. **Form** (``*_es_<stat>_<window>``): the mean of the side's last 5 / 15
   league matches, for what it produced and for what it conceded.
2. **Ratings** (``es_rt_*``): an attack and a defence rating per club in xG,
   updated after every match against what the opponent's ratings expected, and
   the expected xG of this match they imply.
3. **Squad** (``*_es_sq_*``): each player's own per-90 output over his last 20
   appearances (for ANY club in the record, so a signing brings his history),
   weighted by the minutes he played in the side's last five matches.

Leakage contract: a row's features use only matches played before it. The
row's own match is excluded by IDENTITY (its ESPN event id), not by date, so a
one-day disagreement between two feeds about a kickoff date cannot let a
match describe itself. An unplayed fixture has no event in the record and
takes the state after the side's last played match, which is what a played
row saw before its own kickoff: training and serving read the same thing.

Nothing here needs the line-up of the match being described. The squad block
is weighted by RECENT minutes, which is known days ahead, so the daily build
and the T-30 build produce the same row.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from config.settings import DATA_DIR

log = logging.getLogger(__name__)

ESPN_DIR = DATA_DIR / "external" / "espn"
SOFA_DIR = DATA_DIR / "external" / "sofascore"
INDEX_PATH = ESPN_DIR / "matches.parquet"
SHOTS_PATH = SOFA_DIR / "all_shots_with_xg.parquet"
PLAYERS_PATH = SOFA_DIR / "player_match_stats.parquet"
DIRECTORY_PATH = ESPN_DIR / "players.parquet"

SOURCE = "espn"

# Rolling windows in matches and the fewest matches a mean is taken over.
WINDOWS: dict[int, int] = {5: 3, 15: 6}
# A side absent from the record for longer than this (relegated and back)
# starts a new history: its old matches describe a different squad.
MAX_GAP_DAYS = 200
# Appearances behind a player's per-90 rates and the fewest minutes they need.
PLAYER_WINDOW = 20
MIN_PLAYER_MINUTES = 180
# Team matches whose minutes weight the squad.
SQUAD_MATCHES = 5
# A shot this likely to score counts as a clear chance.
CLEAR_CHANCE_XG = 0.30
# Penalty area in shot-table units (0-100 from the goal line / across the pitch).
BOX_DEPTH = 16.5 / 105.0 * 100.0
BOX_HALF_WIDTH = 20.16 / 68.0 * 100.0

# Rating grid: learning rate per match and the share of a rating carried over a
# summer. The pair used in a season is the one with the lowest error on every
# season before it (``choose_rating_params``), never a constant picked by hand.
RATING_K = (0.03, 0.05, 0.08, 0.12)
RATING_CARRY = (0.6, 0.8, 1.0)
RATING_DEFAULT = (0.05, 0.8)
RATING_MIN_MATCHES = 5
RATING_FLOOR_XG = 0.2
# Matches behind the league's running mean xG before anything is expected of anybody.
RATING_MIN_LEAGUE_MATCHES = 50
# A row that joins no ESPN event cannot be kept out of its own squad block by
# identity, only by date, and the two feeds can date one match a day apart: its
# window ends this long before its date. No club plays on consecutive days.
_NO_EVENT_MARGIN = np.timedelta64(1, "D")

# Stats rolled over BOTH windows, for the side and against it.
_CORE = ("xg", "npxg", "shots", "sot", "clear", "box_shots", "xg_per_shot")
# Stats rolled over the long window only, for the side and against it.
_STYLE_BOTH = ("corners", "setpiece_xg", "fastbreak_xg", "xg_1h", "xg_2h")
# Stats rolled over the long window only, for the side alone.
_STYLE_OWN = (
    "possession",
    "pass_acc",
    "long_share",
    "cross_share",
    "passes_per_def_action",
    "fouls",
    "yellow_cards",
    "offsides",
    "saves",
    "interceptions",
    "clearances",
    "tackles_won_rate",
    "header_xg",
    "goals_minus_xg",
    "conceded_minus_xga",
    "sub_goal_inv",
)
_LONG = max(WINDOWS)


def _read(path: Path, columns: list[str] | None = None) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path, columns=columns)
    except (OSError, ValueError, KeyError) as exc:
        log.warning("ESPN features: could not read %s: %s", path.name, exc)
        return None


# ---------------------------------------------------------------------------
# one row per side per match
# ---------------------------------------------------------------------------


def _shot_aggregates(shots: pd.DataFrame) -> pd.DataFrame:
    """Per (event_id, is_home): xG and shot counts by kind."""
    s = shots[shots["source"].astype(object) == SOURCE].copy()
    s["event_id"] = pd.to_numeric(s["match_id"], errors="coerce")
    s = s.dropna(subset=["event_id"])
    s["event_id"] = s["event_id"].astype("int64")
    s["xg"] = pd.to_numeric(s["xg"], errors="coerce")
    pen = s["is_penalty"] == 1
    situation = s["situation"].astype(object)
    in_box = (s["shot_x"] <= BOX_DEPTH) & ((s["shot_y"] - 50.0).abs() <= BOX_HALF_WIDTH)
    s["npxg"] = s["xg"].where(~pen, 0.0)
    s["np_shot"] = (~pen).astype(float)
    s["clear"] = ((s["xg"] >= CLEAR_CHANCE_XG) & ~pen).astype(float).where(s["xg"].notna())
    s["box_shots"] = in_box.astype(float).where(s["shot_x"].notna())
    s["setpiece_xg"] = s["xg"].where(situation.isin(["corner", "free-kick", "set-piece"]), 0.0)
    s["fastbreak_xg"] = s["xg"].where(situation == "fast-break", 0.0)
    s["header_xg"] = s["xg"].where(s["is_header"] == 1, 0.0)
    s["xg_1h"] = s["xg"].where(s["period"] == 1, 0.0)
    s["xg_2h"] = s["xg"].where(s["period"] == 2, 0.0)
    cols = [
        "xg",
        "npxg",
        "np_shot",
        "clear",
        "box_shots",
        "setpiece_xg",
        "fastbreak_xg",
        "header_xg",
        "xg_1h",
        "xg_2h",
    ]
    # min_count=1: a side whose shots carry no xG at all stays NaN, never 0.
    out = s.groupby(["event_id", "is_home"])[cols].sum(min_count=1)
    # A side with no row in a match whose shots are priced did not shoot: that
    # is an xG of 0 (what ``apply_xg`` writes on its team-stat row, under the
    # same condition), not an unknown one. Left blank it drops out of every
    # rolling mean, and the side's worst attacking day never counts against it.
    # In a match with no priced shot nothing is known of either side's xG.
    events = pd.Index(s.loc[s["xg"].notna(), "event_id"].unique())
    both = pd.MultiIndex.from_product([events, [True, False]], names=["event_id", "is_home"])
    silent = both.difference(cast(pd.MultiIndex, out.index))
    if len(silent):
        out = pd.concat([out, pd.DataFrame(0.0, index=silent, columns=cols)])
    out = out.reset_index()
    out["is_home"] = out["is_home"].astype(bool)
    return out


def _sub_involvements(players: pd.DataFrame) -> pd.DataFrame:
    """Per (event_id, is_home): goals + assists by players who came off the bench."""
    p = players[players["source"].astype(object) == SOURCE]
    subs = p[~p["is_starter"].astype(bool)]
    inv = subs["goals"].fillna(0) + subs["assists"].fillna(0)
    summed = inv.groupby([subs["match_id"].astype("int64"), subs["is_home"].astype(bool)]).sum()
    frame = summed.rename("sub_goal_inv").reset_index()
    return frame.rename(columns={"match_id": "event_id"})


def team_match_stats(index: pd.DataFrame, shots: pd.DataFrame | None, players: pd.DataFrame | None) -> pd.DataFrame:
    """One row per (event_id, is_home) with the side's stats and the opponent's (``*_against``)."""
    frames = []
    for side, other in (("home", "away"), ("away", "home")):
        f = pd.DataFrame(
            {
                "event_id": index["event_id"].astype("int64"),
                "is_home": side == "home",
                "goals": index[f"{side}_score"].astype(float),
                "conceded": index[f"{other}_score"].astype(float),
            }
        )
        for stat in (
            "possession",
            "shots",
            "shots_on_target",
            "corners",
            "fouls",
            "offsides",
            "saves",
            "yellow_cards",
            "passes",
            "accurate_passes",
            "crosses",
            "long_balls",
            "tackles",
            "tackles_won",
            "interceptions",
            "clearances",
        ):
            f[stat] = pd.to_numeric(index[f"{side}_{stat}"], errors="coerce").astype(float)
        frames.append(f)
    t = pd.concat(frames, ignore_index=True)
    t = t.rename(columns={"shots_on_target": "sot"})
    if shots is not None and not shots.empty:
        t = t.merge(_shot_aggregates(shots), on=["event_id", "is_home"], how="left")
    for col in (
        "xg",
        "npxg",
        "np_shot",
        "clear",
        "box_shots",
        "setpiece_xg",
        "fastbreak_xg",
        "header_xg",
        "xg_1h",
        "xg_2h",
    ):
        if col not in t:
            t[col] = np.nan
    if players is not None and not players.empty:
        t = t.merge(_sub_involvements(players), on=["event_id", "is_home"], how="left")
        t["sub_goal_inv"] = t["sub_goal_inv"].fillna(0.0)
    else:
        t["sub_goal_inv"] = np.nan

    passes = t["passes"].where(t["passes"] > 0)
    t["pass_acc"] = t["accurate_passes"] / passes
    t["long_share"] = t["long_balls"] / passes
    t["cross_share"] = t["crosses"] / passes
    t["tackles_won_rate"] = t["tackles_won"] / t["tackles"].where(t["tackles"] > 0)
    t["xg_per_shot"] = t["npxg"] / t["np_shot"].where(t["np_shot"] > 0)
    t["goals_minus_xg"] = t["goals"] - t["xg"]

    opp = t[["event_id", "is_home", *_CORE, *_STYLE_BOTH, "passes"]].copy()
    opp["is_home"] = ~opp["is_home"]
    opp = opp.rename(columns={c: f"{c}_against" for c in opp.columns if c not in ("event_id", "is_home")})
    t = t.merge(opp, on=["event_id", "is_home"], how="left")
    t["conceded_minus_xga"] = t["conceded"] - t["xg_against"]
    actions = t["tackles"] + t["interceptions"] + t["fouls"]
    t["passes_per_def_action"] = t["passes_against"] / actions.where(actions > 0)
    return t


# ---------------------------------------------------------------------------
# the pipeline frame, one row per side
# ---------------------------------------------------------------------------


def _attach_events(matches: pd.DataFrame, index: pd.DataFrame) -> pd.Series:
    """ESPN event id per pipeline row, joined on (season, home, away); NaN when none."""
    key = ["season", "home_team", "away_team"]
    lookup = index.drop_duplicates(key).set_index(key)["event_id"]
    idx = pd.MultiIndex.from_frame(matches[key].astype(object))
    return pd.Series(lookup.reindex(idx).to_numpy(), index=matches.index, dtype="float64")


def _long_frame(matches: pd.DataFrame, events: pd.Series) -> pd.DataFrame:
    dates = pd.to_datetime(matches["match_date"], errors="coerce")
    parts = []
    for side in ("home", "away"):
        parts.append(
            pd.DataFrame(
                {
                    "row": matches.index,
                    "team": matches[f"{side}_team"].astype(object).to_numpy(),
                    "is_home": side == "home",
                    "date": dates.to_numpy(),
                    "event_id": events.to_numpy(),
                }
            )
        )
    long = pd.concat(parts, ignore_index=True)
    long = long.sort_values(["team", "date", "row"], kind="stable").reset_index(drop=True)
    gap = long.groupby("team")["date"].diff().dt.days
    long["stint"] = (gap > MAX_GAP_DAYS).groupby(long["team"]).cumsum()
    return long


def form_features(long: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Shifted rolling means per side: the state BEFORE each row's match."""
    work = long.merge(stats, on=["event_id", "is_home"], how="left")
    work = work.sort_values(["team", "date", "row"], kind="stable").reset_index(drop=True)
    grouped = work.groupby(["team", "stint"], sort=False)
    out: dict[str, Any] = {"row": work["row"].to_numpy(), "is_home": work["is_home"].to_numpy()}

    def roll(col: str, window: int) -> np.ndarray:
        min_periods = WINDOWS[window]
        return np.asarray(
            grouped[col].transform(lambda s: s.shift(1).rolling(window, min_periods=min_periods).mean()),
            dtype="float64",
        )

    for stat in _CORE:
        for window in WINDOWS:
            out[f"{stat}_{window}"] = roll(stat, window)
            out[f"{stat}_against_{window}"] = roll(f"{stat}_against", window)
    for stat in _STYLE_BOTH:
        out[f"{stat}_{_LONG}"] = roll(stat, _LONG)
        out[f"{stat}_against_{_LONG}"] = roll(f"{stat}_against", _LONG)
    for stat in _STYLE_OWN:
        out[f"{stat}_{_LONG}"] = roll(stat, _LONG)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# ratings
# ---------------------------------------------------------------------------


def _season_order(matches: pd.DataFrame) -> list[str]:
    return sorted(str(s) for s in matches["season"].dropna().unique())


def _match_days(order: np.ndarray, dates: np.ndarray | None) -> list[np.ndarray]:
    """``order`` cut into runs of rows that share a date; every row on its own when no dates are given."""
    if dates is None or len(order) < 2:
        return [order[i : i + 1] for i in range(len(order))]
    ordered = dates[order]
    return np.split(order, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1)


def run_ratings(
    order: np.ndarray,
    season: np.ndarray,
    home: np.ndarray,
    away: np.ndarray,
    xg_home: np.ndarray,
    xg_away: np.ndarray,
    k_by_season: dict[str, tuple[float, float]],
    dates: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """One sequential pass. Returns each row's PRE-match ratings and expectations.

    The pass moves one DATE at a time (``dates``, one per row, sorted by
    ``order``): every row of a date is written from the state the date started
    with, and only then do that date's matches move the league mean and the
    ratings. A row therefore never reads another match of its own day, and the
    order of the rows inside a day changes nothing. Without ``dates`` every
    row is a day of its own.
    """
    n = len(order)
    cols = ("att_home", "def_home", "att_away", "def_away", "exp_home", "exp_away")
    out = {c: np.full(n, np.nan) for c in cols}
    att: dict[str, float] = {}
    dfn: dict[str, float] = {}
    played: dict[str, int] = {}
    sum_home = sum_away = 0.0
    count = 0
    current: str | None = None
    for day in _match_days(order, dates):
        warm = count >= RATING_MIN_LEAGUE_MATCHES
        expected: dict[int, tuple[float, float]] = {}
        for i in day:
            s = season[i]
            if s != current:
                carry = k_by_season.get(s, RATING_DEFAULT)[1]
                if current is not None:
                    for team in att:
                        att[team] *= carry
                        dfn[team] *= carry
                current = s
            h, a = home[i], away[i]
            for team in (h, a):
                if team not in att:
                    # A newcomer starts where the weakest rated clubs stand, not at
                    # the league average it has not earned. Level clubs are taken
                    # by name, so the pick does not depend on who was seen first.
                    rated = [t for t in att if played.get(t, 0) >= RATING_MIN_MATCHES]
                    if len(rated) >= 10:
                        worst = sorted(rated, key=lambda t: (att[t] - dfn[t], str(t)))[:3]
                        att[team] = float(np.mean([att[t] for t in worst]))
                        dfn[team] = float(np.mean([dfn[t] for t in worst]))
                    else:
                        att[team] = dfn[team] = 0.0
            if warm:
                e_home = max(RATING_FLOOR_XG, sum_home / count + att[h] + dfn[a])
                e_away = max(RATING_FLOOR_XG, sum_away / count + att[a] + dfn[h])
                expected[int(i)] = (e_home, e_away)
                if played.get(h, 0) >= RATING_MIN_MATCHES and played.get(a, 0) >= RATING_MIN_MATCHES:
                    out["att_home"][i], out["def_home"][i] = att[h], dfn[h]
                    out["att_away"][i], out["def_away"][i] = att[a], dfn[a]
                    out["exp_home"][i], out["exp_away"][i] = e_home, e_away
        day_home: list[float] = []
        day_away: list[float] = []
        for i in day:
            x_home, x_away = xg_home[i], xg_away[i]
            if np.isnan(x_home) or np.isnan(x_away):
                continue
            h, a = home[i], away[i]
            if warm:
                k = k_by_season.get(season[i], RATING_DEFAULT)[0]
                e_home, e_away = expected[int(i)]
                err_home, err_away = x_home - e_home, x_away - e_away
                att[h] += k * err_home
                dfn[a] += k * err_home
                att[a] += k * err_away
                dfn[h] += k * err_away
            day_home.append(float(x_home))
            day_away.append(float(x_away))
            played[h] = played.get(h, 0) + 1
            played[a] = played.get(a, 0) + 1
        # fsum: the day's total is the same whatever order its matches are listed in
        sum_home += math.fsum(day_home)
        sum_away += math.fsum(day_away)
        count += len(day_home)
    return out


def choose_rating_params(
    order: np.ndarray,
    season: np.ndarray,
    home: np.ndarray,
    away: np.ndarray,
    xg_home: np.ndarray,
    xg_away: np.ndarray,
    seasons: list[str],
    dates: np.ndarray | None = None,
) -> dict[str, tuple[float, float]]:
    """{season: (k, carry)}: for each season the pair with the lowest squared
    error of expected against actual xG over every EARLIER season."""
    errors: dict[tuple[float, float], dict[str, tuple[float, int]]] = {}
    for k in RATING_K:
        for carry in RATING_CARRY:
            fixed = dict.fromkeys(seasons, (k, carry))
            res = run_ratings(order, season, home, away, xg_home, xg_away, fixed, dates)
            sq = (res["exp_home"] - xg_home) ** 2 + (res["exp_away"] - xg_away) ** 2
            per: dict[str, tuple[float, int]] = {}
            for s in seasons:
                mask = (season == s) & ~np.isnan(sq)
                per[s] = (float(sq[mask].sum()), int(mask.sum()))
            errors[(k, carry)] = per
    chosen: dict[str, tuple[float, float]] = {}
    for pos, s in enumerate(seasons):
        earlier = seasons[:pos]
        best, best_err = RATING_DEFAULT, np.inf
        for pair, per in errors.items():
            total = sum(per[e][0] for e in earlier)
            n = sum(per[e][1] for e in earlier)
            if n < 300:
                continue
            if total / n < best_err:
                best, best_err = pair, total / n
        chosen[s] = best
    return chosen


def rating_features(matches: pd.DataFrame, events: pd.Series, stats: pd.DataFrame) -> pd.DataFrame:
    xg = stats.set_index(["event_id", "is_home"])["xg"]
    ev = events.to_numpy()
    xg_home = np.array([xg.get((int(e), True), np.nan) if not np.isnan(e) else np.nan for e in ev], dtype="float64")
    xg_away = np.array([xg.get((int(e), False), np.nan) if not np.isnan(e) else np.nan for e in ev], dtype="float64")
    dates = pd.to_datetime(matches["match_date"], errors="coerce").dt.normalize().to_numpy()
    order = np.argsort(dates, kind="stable")
    season = matches["season"].astype(str).to_numpy()
    home = matches["home_team"].astype(object).to_numpy()
    away = matches["away_team"].astype(object).to_numpy()
    seasons = _season_order(matches)
    params = choose_rating_params(order, season, home, away, xg_home, xg_away, seasons, dates)
    res = run_ratings(order, season, home, away, xg_home, xg_away, params, dates)
    used = {s: params[s] for s in seasons[-3:]}
    log.info("ESPN ratings: (k, carry) for the latest seasons %s", used)
    out = pd.DataFrame(
        {
            "home_es_rt_att": res["att_home"],
            "home_es_rt_def": res["def_home"],
            "away_es_rt_att": res["att_away"],
            "away_es_rt_def": res["def_away"],
            "es_rt_exp_xg_home": res["exp_home"],
            "es_rt_exp_xg_away": res["exp_away"],
        },
        index=matches.index,
    )
    out["es_rt_exp_xg_total"] = out["es_rt_exp_xg_home"] + out["es_rt_exp_xg_away"]
    out["es_rt_exp_xg_diff"] = out["es_rt_exp_xg_home"] - out["es_rt_exp_xg_away"]
    return out


# ---------------------------------------------------------------------------
# squad
# ---------------------------------------------------------------------------

_SQUAD_COLS = (
    "sq_xg90",
    "sq_xa90",
    "sq_shots90",
    "sq_sot90",
    "sq_top_xg90",
    "sq_coverage",
    "sq_experience",
    "sq_rotation",
    "sq_continuity",
    "sq_gk_prevented",
    "sq_age",
)


def _player_xa(shots: pd.DataFrame) -> pd.Series:
    """xA per (event_id, player_id): the xG of the shots a player set up."""
    s = shots[(shots["source"].astype(object) == SOURCE) & shots["assist_player_id"].notna()]
    xg = pd.to_numeric(s["xg"], errors="coerce")
    keys = [pd.to_numeric(s["match_id"], errors="coerce").astype("int64"), s["assist_player_id"].astype("int64")]
    return xg.groupby(keys).sum(min_count=1)


class _History:
    """A player's appearances in date order with running sums, for O(1) window sums."""

    __slots__ = ("events", "dates", "sums")

    def __init__(self, events: np.ndarray, dates: np.ndarray, values: np.ndarray) -> None:
        self.events = events
        self.dates = dates
        # leading zero row: sums[j] - sums[i] is the total over appearances i..j-1
        self.sums = np.vstack([np.zeros(values.shape[1]), np.cumsum(np.nan_to_num(values), axis=0)])

    def before(self, date: np.datetime64, own_event: float) -> int:
        """How many appearances come before the target match."""
        if np.isnan(own_event):
            return int(np.searchsorted(self.dates, date - _NO_EVENT_MARGIN, side="left"))
        hit = np.flatnonzero(self.events == int(own_event))
        if hit.size:
            return int(hit[0])
        return int(np.searchsorted(self.dates, date, side="left"))

    def window(self, end: int, size: int) -> np.ndarray:
        return np.asarray(self.sums[end] - self.sums[max(0, end - size)])


def _birth_dates(directory: pd.DataFrame | None) -> dict[int, np.datetime64]:
    if directory is None or directory.empty or "date_of_birth" not in directory:
        return {}
    born = pd.to_datetime(directory["date_of_birth"], errors="coerce")
    known = born.notna()
    return dict(
        zip(
            directory.loc[known, "player_id"].astype("int64"),
            born[known].to_numpy(dtype="datetime64[ns]"),
            strict=True,
        )
    )


def squad_features(
    long: pd.DataFrame,
    players: pd.DataFrame,
    shots: pd.DataFrame,
    stats: pd.DataFrame,
    directory: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per side per row: the recent squad's own per-90 output, rotation, age and keeper form."""
    birth = _birth_dates(directory)
    year = np.timedelta64(int(365.25 * 24 * 3600), "s")
    p = players[players["source"].astype(object) == SOURCE].copy()
    p["event_id"] = p["match_id"].astype("int64")
    p["date"] = pd.to_datetime(p["date"], errors="coerce")
    p = p.dropna(subset=["date"])
    p["xg"] = pd.to_numeric(p["xg"], errors="coerce")
    xa = _player_xa(shots).dropna()
    keys = pd.MultiIndex.from_arrays([p["event_id"], p["player_id"].astype("int64")])
    p["xa"] = xa.reindex(keys).to_numpy()
    # A player on the pitch in a match with xG on record who set up no shot has an xA of 0.
    p.loc[p["xa"].isna() & p["xg"].notna(), "xa"] = 0.0
    p["xg_minutes"] = p["minutes"].where(p["xg"].notna(), 0.0)

    # keeper: goals the side's xG against said he should have conceded, minus what he did
    xga = stats.set_index(["event_id", "is_home"])["xg_against"]
    team_xga = xga.reindex(pd.MultiIndex.from_arrays([p["event_id"], p["is_home"].astype(bool)])).to_numpy()
    keeper = (p["position"].astype(object) == "G") & (p["minutes"] >= 60) & p["goals_conceded"].notna()
    p["gk_prevented"] = np.where(
        keeper, team_xga - p["goals_conceded"].to_numpy(dtype="float64", na_value=np.nan), np.nan
    )
    p["gk_matches"] = p["gk_prevented"].notna().astype(float)

    p = p.sort_values(["player_id", "date", "event_id"], kind="stable")
    value_cols = ["minutes", "xg_minutes", "xg", "xa", "total_shots", "shots_on_target", "gk_prevented", "gk_matches"]
    histories: dict[int, _History] = {}
    for pid, grp in p.groupby("player_id", sort=False):
        histories[int(cast(int, pid))] = _History(
            grp["event_id"].to_numpy(),
            grp["date"].to_numpy(dtype="datetime64[ns]"),
            grp[value_cols].to_numpy(dtype="float64", na_value=np.nan),
        )

    # per team: its matches in date order and who played in each
    per_event: dict[tuple[str, int], list[tuple[int, float, bool, bool]]] = {}
    for team, event, pid, played_min, starter, pos in zip(
        p["team"].astype(object),
        p["event_id"],
        p["player_id"].astype("int64"),
        p["minutes"].astype(float),
        p["is_starter"].astype(bool),
        p["position"].astype(object),
        strict=True,
    ):
        per_event.setdefault((team, int(event)), []).append((int(pid), float(played_min), bool(starter), pos == "G"))
    team_events: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    firsts = p.groupby(["team", "event_id"])["date"].first().reset_index().sort_values(["team", "date", "event_id"])
    for team, grp in firsts.groupby("team", sort=False):
        team_events[str(team)] = (grp["event_id"].to_numpy(), grp["date"].to_numpy(dtype="datetime64[ns]"))

    gap = np.timedelta64(MAX_GAP_DAYS, "D")
    out = {c: np.full(len(long), np.nan) for c in _SQUAD_COLS}
    for i, (team, date, own) in enumerate(
        zip(
            long["team"].to_numpy(),
            long["date"].to_numpy(dtype="datetime64[ns]"),
            long["event_id"].to_numpy(),
            strict=True,
        )
    ):
        held = team_events.get(team)
        if held is None or np.isnat(date):
            continue
        events, dates = held
        if np.isnan(own):
            end = int(np.searchsorted(dates, date - _NO_EVENT_MARGIN, side="left"))
        else:
            end = int(np.searchsorted(dates, date, side="left"))
            hit = np.flatnonzero(events == int(own))
            if hit.size:
                end = int(hit[0])
        recent = [j for j in range(max(0, end - SQUAD_MATCHES), end) if date - dates[j] <= gap]
        if len(recent) < 2:
            continue
        minutes: dict[int, float] = {}
        starters: list[set[int]] = []
        keeper_id: int | None = None
        for j in recent:
            xi: set[int] = set()
            for pid, mins, starter, is_gk in per_event[(team, int(events[j]))]:
                # Minutes ESPN did not record (a substitute with no substitution
                # event) add nothing: one NaN in the sum blanked the whole squad.
                if not np.isnan(mins):
                    minutes[pid] = minutes.get(pid, 0.0) + mins
                if starter:
                    xi.add(pid)
                    if is_gk:
                        keeper_id = pid  # the latest match's starter wins
            starters.append(xi)
        total = sum(minutes.values())
        if total <= 0:
            continue
        weighted = {"xg": 0.0, "xa": 0.0, "shots": 0.0, "sot": 0.0}
        covered_xg = covered_shots = experience = 0.0
        age_sum = age_weight = 0.0
        top = np.nan
        for pid, mins in minutes.items():
            weight = 11.0 * mins / total
            hist = histories[pid]
            n_before = hist.before(date, own)
            experience += weight * n_before
            born = birth.get(pid)
            if born is not None:
                age_sum += weight * float((date - born) / year)
                age_weight += weight
            w = hist.window(n_before, PLAYER_WINDOW)
            played, xg_minutes = w[0], w[1]
            if played >= MIN_PLAYER_MINUTES:
                covered_shots += weight
                weighted["shots"] += weight * 90.0 * w[4] / played
                weighted["sot"] += weight * 90.0 * w[5] / played
            if xg_minutes >= MIN_PLAYER_MINUTES:
                covered_xg += weight
                rate = 90.0 * w[2] / xg_minutes
                weighted["xg"] += weight * rate
                weighted["xa"] += weight * 90.0 * w[3] / xg_minutes
                if weight >= 0.5 and (np.isnan(top) or rate > top):
                    top = rate
        if covered_xg > 0:
            # scaled to eleven covered players so a thin record is not a weak squad
            out["sq_xg90"][i] = weighted["xg"] * 11.0 / covered_xg
            out["sq_xa90"][i] = weighted["xa"] * 11.0 / covered_xg
            out["sq_top_xg90"][i] = top
        if covered_shots > 0:
            out["sq_shots90"][i] = weighted["shots"] * 11.0 / covered_shots
            out["sq_sot90"][i] = weighted["sot"] * 11.0 / covered_shots
        out["sq_coverage"][i] = covered_xg / 11.0
        out["sq_experience"][i] = experience / 11.0
        # at least half the recent minutes must have a birth date behind them
        if age_weight >= 5.5:
            out["sq_age"][i] = age_sum / age_weight
        out["sq_rotation"][i] = float(len(set().union(*starters)))
        if len(starters) >= 2 and starters[-1]:
            out["sq_continuity"][i] = len(starters[-1] & starters[-2]) / max(len(starters[-1]), 1)
        if keeper_id is not None:
            hist = histories[keeper_id]
            w = hist.window(hist.before(date, own), PLAYER_WINDOW)
            if w[7] >= 5:
                out["sq_gk_prevented"][i] = w[6] / w[7]
    frame = pd.DataFrame(out)
    frame.insert(0, "row", long["row"].to_numpy())
    frame.insert(1, "is_home", long["is_home"].to_numpy())
    return frame


# ---------------------------------------------------------------------------
# public entry
# ---------------------------------------------------------------------------


def _pivot(frame: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Per-side rows -> ``home_es_*`` / ``away_es_*`` columns aligned to ``matches``."""
    stat_cols = [c for c in frame.columns if c not in ("row", "is_home")]
    parts = []
    for flag, side in ((True, "home"), (False, "away")):
        part = frame[frame["is_home"] == flag].set_index("row")[stat_cols]
        part = part.reindex(matches.index)
        part.columns = [f"{side}_es_{c}" for c in stat_cols]
        parts.append(part)
    return pd.concat(parts, axis=1)


def _match_level(features: pd.DataFrame) -> pd.DataFrame:
    """What the two sides' form says about THIS match: attack against the defence it meets."""
    out: dict[str, pd.Series] = {}
    for window in WINDOWS:
        for stat in ("xg", "npxg", "shots", "clear"):
            home = (features[f"home_es_{stat}_{window}"] + features[f"away_es_{stat}_against_{window}"]) / 2.0
            away = (features[f"away_es_{stat}_{window}"] + features[f"home_es_{stat}_against_{window}"]) / 2.0
            out[f"es_mix_{stat}_home_{window}"] = home
            out[f"es_mix_{stat}_away_{window}"] = away
            out[f"es_mix_{stat}_total_{window}"] = home + away
            out[f"es_mix_{stat}_diff_{window}"] = home - away
    for stat in ("sq_xg90", "sq_xa90", "sq_shots90", "sq_experience", "sq_gk_prevented", "sq_age"):
        h, a = f"home_es_{stat}", f"away_es_{stat}"
        if h in features and a in features:
            out[f"es_{stat}_diff"] = features[h] - features[a]
            out[f"es_{stat}_sum"] = features[h] + features[a]
    return pd.DataFrame(out, index=features.index)


def add_espn_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Add every ``es_`` column to the match frame. Rows the record cannot describe stay NaN."""
    index = _read(INDEX_PATH)
    if index is None or index.empty:
        log.warning("ESPN features: no match index at %s, skipping", INDEX_PATH)
        return matches
    needed = {"match_date", "season", "home_team", "away_team"}
    if not needed <= set(matches.columns):
        log.warning("ESPN features: match frame lacks %s, skipping", sorted(needed - set(matches.columns)))
        return matches
    shots = _read(SHOTS_PATH)
    players = _read(PLAYERS_PATH)

    stale = [c for c in matches.columns if c.startswith(("home_es_", "away_es_", "es_"))]
    kept = matches.drop(columns=stale) if stale else matches
    # Work on positions 0..n-1; the caller's index is put back at the end.
    base = kept.reset_index(drop=True)

    stats = team_match_stats(index, shots, players)
    events = _attach_events(base, index)
    long = _long_frame(base, events)
    per_side = form_features(long, stats)
    blocks = [_pivot(per_side, base), rating_features(base, events, stats)]
    if players is not None and not players.empty and shots is not None and not shots.empty:
        directory = _read(DIRECTORY_PATH, ["player_id", "date_of_birth"])
        blocks.append(_pivot(squad_features(long, players, shots, stats, directory), base))
    features = pd.concat(blocks, axis=1)
    features = pd.concat([features, _match_level(features)], axis=1)
    log.info(
        "ESPN features: %d columns, %d of %d rows joined to an ESPN match",
        features.shape[1],
        int(events.notna().sum()),
        len(base),
    )
    features.index = kept.index
    return pd.concat([kept, features], axis=1)
