"""The learned player model: a man's expected count of each stat in a match,
GIVEN the role he plays it in (in the eleven, or off the bench).

One gradient-boosted Poisson regressor per stat and role, on what the match
record held BEFORE the match:

  the man     his career, recent (exponentially weighted) and last-six rates per
              90 minutes of ten counted stats; how much and how often he plays;
              his line; the days since his club last named him
  his shots   where the shot table has them: in the box, headers, penalties,
              free kicks, set pieces, breaks, blocked, expected goals a shot
  the clubs   what his club makes and the opponent allows over their last ten
              matches, and what the opponent allows to each line
  the eleven  the summed recent rates of the eleven he is named with, his own
              share of them, and the same sum for the eleven he faces

``player_predictions`` turns an expected count into P(count >= k) and owns the
markets, the gate and the page contract; this module owns the inputs and the
fit.

**One row builder for a played match and a fixture.** ``build_state`` keeps,
for every row of the player table, the man's inputs AFTER that row (``post``).
A played match is trained on the state before it (``training_frame``: the
state after his previous row, a shift); a fixture is served the state after
his last row (``match_frame``). The two are the same numbers by construction,
and ``tests/test_player_model.py`` replays a played matchday as fixtures and
compares every input.

**A blank is not a zero.** A man the record has never named has no rate
(blank), no minutes and no appearances (zero, which is what they are). A man
with no line on file and none in the line-up is not handed to the model at
all: the model was never trained on such a row.
"""

import json
import logging
import os
import shutil
import time
import weakref
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import atomic_write_json, unique_tmp_path

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = DATA_DIR / "models" / "player_floors"
SHOTS_PATH = DATA_DIR / "external" / "sofascore" / "all_shots_with_xg.parquet"
POINTER = "model.json"
FITS = "fits"            # one folder per fit under it
STALE_FIT_S = 3600.0     # a half-written fit older than this is a dead run's

STARTER, SUB = "starter", "sub"
ROLES = (STARTER, SUB)

# Bumped by hand when an input changes what it means: a model fitted on the
# inputs of another version is not loaded (its numbers would be of other inputs).
FEATURE_VERSION = 1

# The stats a man's history is counted from (columns of the player table).
HISTORY_STATS = (
    "total_shots",
    "shots_on_target",
    "goals",
    "assists",
    "xg",
    "xa",
    "fouls",
    "was_fouled",
    "yellow_cards",
    "offsides",
)
# What a club makes and allows, and what it allows to each line.
TEAM_STATS = ("total_shots", "shots_on_target", "goals", "xg", "fouls", "was_fouled", "yellow_cards", "offsides")
TEAM_LINE_STATS = ("total_shots", "shots_on_target", "fouls", "was_fouled")
LINES = ("F", "M", "D")
TEAM_WINDOW = 10
TEAM_MIN_MATCHES = 3
# The eleven's usage: summed recent rates, a man's share, the opposing eleven's sum.
XI_STATS = ("total_shots", "shots_on_target", "xg", "fouls", "was_fouled", "goals")
# Shot kinds, from the shot table (a second file of the same record).
SHOT_KINDS = ("sh_box", "sh_head", "sh_pen", "sh_fk", "sh_setp", "sh_fast", "sh_blocked", "npxg", "sh_n")
EWM_HALFLIFE = 8
LAST_N = 6
REST_CAP_DAYS = 60
POSITION_CODE = {"G": 0.0, "D": 1.0, "M": 2.0, "F": 3.0}

# Inputs that are counts of what the record holds of a man: zero, not blank,
# for a man it has never named.
COUNT_INPUTS = ("apps_prior", "cum_min", "starts_prior", "prior_n")
_PLAYER_INPUTS = (
    "apps_prior",
    "cum_min",
    "starts_prior",
    "start_rate_10",
    "min_last",
    "min_mean_5",
    "start_min_prior",
    "min_prior",
    "prior_n",
    *(f"{p}_{s}" for p in ("car", "ew", "l6") for s in HISTORY_STATS),
)
_SHOT_INPUTS = (*(f"{p}_{k}" for k in SHOT_KINDS for p in ("car", "ew")), "car_xg_per_shot")
_TEAM_INPUTS = (
    *(f"t10_{c}" for c in TEAM_STATS),
    *(f"t10_{c}_ag" for c in TEAM_STATS),
    *(f"t10_{c}_ag_{line}" for c in TEAM_LINE_STATS for line in LINES),
)
_XI_INPUTS = tuple(f"{p}_{s}" for s in XI_STATS for p in ("xi", "share", "oppxi"))

FEATURES: tuple[str, ...] = (
    *_PLAYER_INPUTS,
    "days_rest",
    "pos_code",
    "home",
    *_SHOT_INPUTS,
    *(f"own_{c}" for c in _TEAM_INPUTS),
    *(f"opp_{c}" for c in _TEAM_INPUTS),
    *_XI_INPUTS,
)

# One fit. Poisson deviance on the count; the page's P(count >= k) is the tail
# of what comes out (`player_predictions._count_tail`, at the fit's dispersion).
PARAMS: dict = {
    "objective": "poisson",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 120,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.7,
    "lambda_l2": 5.0,
    "verbosity": -1,
    "num_threads": 8,
    "seed": 7,
    "deterministic": True,
    "force_col_wise": True,
}
ROUNDS = 500
MIN_FIT_ROWS = 500  # a stat with fewer rows in a role is not fitted
MIN_TREES = 20  # a final fit under this many trees is not a model
_KEYS = (
    "player_id",
    "player_name",
    "team",
    "opponent",
    "position",
    "date",
    "minutes",
    "is_starter",
    "is_home",
    "match_id",
    "season",
)


class ModelInputsMissing(ValueError):
    """The player table cannot feed the model (a column its inputs are counted
    from is not there)."""


# =============================================================================
# THE STATE: every man's inputs after each of his rows, every club's after each match
# =============================================================================


@dataclass(eq=False)
class PlayerState:
    rows: pd.DataFrame  # the player table, sorted (player, date, match), index 0..n-1
    post: pd.DataFrame  # float32, same index: his inputs AFTER the row
    team_rows: pd.DataFrame  # one row per (match, club), sorted (club, date, match)
    team_post: pd.DataFrame  # float32, same index: the club's inputs AFTER the match
    shots: bool  # the shot table was read


def _per90(value, minutes) -> np.ndarray:
    value, minutes = np.asarray(value, dtype=float), np.asarray(minutes, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(minutes > 0, value / minutes * 90.0, np.nan)


def _grouped(series: pd.Series, by: pd.Series, how: str, n: int | None = None) -> np.ndarray:
    """A running statistic of ``series`` inside each group, the row itself
    INCLUDED, in the frame's order (the frame is sorted by the group key)."""
    g = series.groupby(by, sort=False)
    if how == "cumsum":
        return g.cumsum().to_numpy(dtype=float)
    if how == "ewm":
        out = g.ewm(halflife=EWM_HALFLIFE, min_periods=1).mean()
    elif how == "roll_sum":
        out = g.rolling(n, min_periods=1).sum()
    elif how == "roll_mean":
        out = g.rolling(n, min_periods=1).mean()
    else:
        raise ValueError(how)
    return out.droplevel(0).sort_index().to_numpy(dtype=float)


def shot_counts(path: Path | None = None) -> pd.DataFrame | None:
    """Per (match, man): his shots by kind, from the shot table. None when the
    table is not on disk (the shot inputs are then blank on every row and are
    left out of the fit). The table types the match id as a string."""
    path = path or SHOTS_PATH
    try:
        s = pd.read_parquet(
            path, columns=["match_id", "player_id", "situation", "body_part", "shot_type", "zone", "xg"]
        )
    except (OSError, KeyError, ValueError) as e:
        log.warning("shot table not read (%s): the shot inputs are blank", e)
        return None
    s = s[s["player_id"].notna()].copy()
    s["match_id"] = pd.to_numeric(s["match_id"], errors="coerce")
    s = s[s["match_id"].notna()]
    s["match_id"] = s["match_id"].astype("int64")
    s["player_id"] = s["player_id"].astype("int64")
    pen = s["situation"] == "penalty"
    s["sh_n"] = 1.0
    s["sh_box"] = (s["zone"].notna() & (s["zone"] != "outside the box") & ~pen).astype(float)
    s["sh_head"] = (s["body_part"] == "head").astype(float)
    s["sh_pen"] = pen.astype(float)
    s["sh_fk"] = (s["situation"] == "free-kick").astype(float)
    s["sh_setp"] = s["situation"].isin(["corner", "set-piece"]).astype(float)
    s["sh_fast"] = (s["situation"] == "fast-break").astype(float)
    s["sh_blocked"] = (s["shot_type"] == "block").astype(float)
    s["npxg"] = pd.to_numeric(s["xg"], errors="coerce").where(~pen, 0.0)
    return s.groupby(["match_id", "player_id"], as_index=False)[list(SHOT_KINDS)].sum()


def build_state(pms: pd.DataFrame, shots: pd.DataFrame | None | bool = True) -> PlayerState:
    """The inputs of every man after each of his rows and of every club after
    each of its matches. ``shots``: the per-(match, man) shot counts, True to
    read them from the shot table, None / False for none."""
    missing = [c for c in (*HISTORY_STATS, *_KEYS) if c not in pms.columns]
    if missing:
        raise ModelInputsMissing(f"the player table has no column {missing}: the model's inputs are counted from them")
    rows = pms.sort_values(["player_id", "date", "match_id"], kind="stable").reset_index(drop=True)
    g = rows["player_id"]
    mins = pd.to_numeric(rows["minutes"], errors="coerce").fillna(0.0)
    started = (rows["is_starter"] == True).astype(float)  # noqa: E712
    post: dict[str, np.ndarray] = {}

    apps = rows.groupby(g, sort=False).cumcount().to_numpy(dtype=float) + 1.0
    cum_min = _grouped(mins, g, "cumsum")
    starts = _grouped(started, g, "cumsum")
    post["apps_prior"] = apps
    post["cum_min"] = cum_min
    post["starts_prior"] = starts
    post["start_rate_10"] = _grouped(started, g, "roll_mean", 10)
    post["min_last"] = mins.to_numpy(dtype=float)
    post["min_mean_5"] = _grouped(mins, g, "roll_mean", 5)
    post["prior_n"] = _grouped((mins >= 60).astype(float), g, "cumsum")
    post["min_prior"] = cum_min / apps
    with np.errstate(divide="ignore", invalid="ignore"):
        post["start_min_prior"] = np.where(starts > 0, _grouped(mins * started, g, "cumsum") / starts, np.nan)

    def rates(name: str, raw: pd.Series, minutes: pd.Series, last_n: bool) -> None:
        valid = raw.notna()
        v, m = raw.fillna(0.0), minutes.where(valid, 0.0)
        post[f"car_{name}"] = _per90(_grouped(v, g, "cumsum"), _grouped(m, g, "cumsum"))
        post[f"ew_{name}"] = _per90(_grouped(v, g, "ewm"), _grouped(m, g, "ewm"))
        if last_n:
            post[f"l6_{name}"] = _per90(_grouped(v, g, "roll_sum", LAST_N), _grouped(m, g, "roll_sum", LAST_N))

    for s in HISTORY_STATS:
        rates(s, pd.to_numeric(rows[s], errors="coerce"), mins, last_n=True)

    shot_table = shot_counts() if shots is True else (shots if isinstance(shots, pd.DataFrame) else None)
    have_shots = shot_table is not None and len(shot_table) > 0
    if shot_table is not None and have_shots:
        sc = rows[["match_id", "player_id"]].merge(shot_table, on=["match_id", "player_id"], how="left")
        # A match the shot table does not cover is not a match where nobody
        # shot: its rows count neither shots nor minutes toward a shot rate.
        covered = rows["match_id"].isin(set(shot_table["match_id"].unique()))
        shot_mins = mins.where(covered, 0.0)
        for k in SHOT_KINDS:
            rates(k, sc[k].fillna(0.0).where(covered), shot_mins, last_n=False)
        with np.errstate(divide="ignore", invalid="ignore"):
            post["car_xg_per_shot"] = np.where(post["car_sh_n"] > 0, post["car_npxg"] / post["car_sh_n"], np.nan)
    else:
        for c in _SHOT_INPUTS:
            post[c] = np.full(len(rows), np.nan)

    post_df = pd.DataFrame({c: post[c] for c in (*_PLAYER_INPUTS, *_SHOT_INPUTS)}, index=rows.index).astype("float32")

    # ---- the clubs ----
    # one row per (match, club): a club's rows of one match name one opponent
    # and one day; were a feed ever to disagree with itself, the first stands
    keys = ["match_id", "team"]
    num = rows[[*keys, "opponent", "date", "position"]].copy()
    for c in TEAM_STATS:
        num[c] = pd.to_numeric(rows[c], errors="coerce")
    by_club = num.groupby(keys, sort=False)
    tm = by_club[list(TEAM_STATS)].sum(min_count=1).reset_index()
    tm = tm.merge(by_club[["opponent", "date"]].first().reset_index(), on=keys)
    against = tm[["match_id", "team", *TEAM_STATS]].rename(
        columns={"team": "opponent", **{c: f"{c}_ag" for c in TEAM_STATS}}
    )
    tm = tm.merge(against, on=["match_id", "opponent"], how="left")
    by_line = pd.DataFrame(
        num[num["position"].isin(LINES)]
        .groupby(["match_id", "opponent", "position"])[list(TEAM_LINE_STATS)]
        .sum(min_count=1)
        .unstack("position")
    )
    by_line.columns = pd.Index([f"{pair[0]}_ag_{pair[1]}" for pair in by_line.columns.tolist()])
    by_line = by_line.reset_index().rename(columns={"opponent": "team"})
    tm = tm.merge(by_line, on=["match_id", "team"], how="left")
    tm = tm.sort_values(["team", "date", "match_id"], kind="stable").reset_index(drop=True)
    team_post = {}
    for c in _TEAM_INPUTS:
        src = c[len("t10_") :]
        col = tm[src] if src in tm.columns else pd.Series(np.nan, index=tm.index)
        team_post[c] = (
            col.groupby(tm["team"], sort=False)
            .rolling(TEAM_WINDOW, min_periods=TEAM_MIN_MATCHES)
            .mean()
            .droplevel(0)
            .sort_index()
            .to_numpy(dtype=float)
        )
    team_post_df = pd.DataFrame(team_post, index=tm.index).astype("float32")
    return PlayerState(
        rows=rows,
        post=post_df,
        team_rows=tm[["match_id", "team", "opponent", "date"]],
        team_post=team_post_df,
        shots=bool(have_shots),
    )


_STATE_CACHE: dict = {"frame": None, "state": None}


def state_for(pms: pd.DataFrame) -> PlayerState:
    """The state of THIS frame, built once per frame object."""
    held = _STATE_CACHE["frame"]
    if _STATE_CACHE["state"] is None or held is None or held() is not pms:
        _STATE_CACHE["state"] = build_state(pms)
        _STATE_CACHE["frame"] = weakref.ref(pms)
        _SNAPSHOTS.clear()
    return _STATE_CACHE["state"]


def _xi_inputs(out: pd.DataFrame, started: pd.Series) -> None:
    """The eleven's usage, written onto ``out`` (rows carry ``match_id``,
    ``team``, ``opponent`` and the ``ew_*`` rates each man came into the match
    with). The sum is the mean over the starters who have a rate, times eleven:
    a debutant, or a sheet of ten names, does not read as an eleven that shoots
    less."""
    ew = [f"ew_{s}" for s in XI_STATS]
    xi = out.loc[started.to_numpy(), ["match_id", "team", *ew]].groupby(["match_id", "team"], sort=False).mean() * 11.0
    xi.columns = [f"xi_{s}" for s in XI_STATS]
    xi = xi.reset_index()
    own = out[["match_id", "team"]].merge(xi, on=["match_id", "team"], how="left")
    opp = out[["match_id", "opponent"]].merge(
        xi.rename(columns={"team": "opponent", **{f"xi_{s}": f"oppxi_{s}" for s in XI_STATS}}),
        on=["match_id", "opponent"],
        how="left",
    )
    for s in XI_STATS:
        total = own[f"xi_{s}"].to_numpy(dtype=float)
        out[f"xi_{s}"] = total
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"share_{s}"] = np.where(total > 0, out[f"ew_{s}"].to_numpy(dtype=float) / total, np.nan)
        out[f"oppxi_{s}"] = opp[f"oppxi_{s}"].to_numpy(dtype=float)


def training_frame(state: PlayerState) -> pd.DataFrame:
    """Every row of the player table with the inputs it was PLAYED on: the
    man's state after his previous row, his club's and the opponent's after
    their previous matches, the eleven of the day. The row's own match is in
    none of them."""
    rows, g = state.rows, state.rows["player_id"]
    pre = state.post.groupby(g, sort=False).shift(1)
    for c in COUNT_INPUTS:
        pre[c] = pre[c].fillna(0.0)
    # a table that already carries a column named like an input keeps ours
    out = pd.concat([rows.drop(columns=[c for c in rows.columns if c in set(FEATURES)]), pre], axis=1)
    out["days_rest"] = rows.groupby(g, sort=False)["date"].diff().dt.days.clip(upper=REST_CAP_DAYS)
    out["pos_code"] = rows["position"].map(POSITION_CODE).astype(float)
    out["home"] = (rows["is_home"] == True).astype(float)  # noqa: E712
    tpre = state.team_post.groupby(state.team_rows["team"], sort=False).shift(1)
    tkey = state.team_rows[["match_id", "team"]]
    own = pd.concat([tkey, tpre.add_prefix("own_")], axis=1)
    opp = pd.concat([tkey.rename(columns={"team": "opponent"}), tpre.add_prefix("opp_")], axis=1)
    out = out.merge(own, on=["match_id", "team"], how="left").merge(opp, on=["match_id", "opponent"], how="left")
    _xi_inputs(out, rows["is_starter"] == True)  # noqa: E712
    out["role"] = np.where(rows["is_starter"] == True, STARTER, SUB)  # noqa: E712
    return out


# =============================================================================
# A FIXTURE: the same inputs, read off the state as it stands (or stood)
# =============================================================================

_SNAPSHOTS: dict = {}
_SNAPSHOTS_MAX = 16


def snapshot(state: PlayerState, as_of=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(men, clubs, name -> id) as the record stood before ``as_of`` (now, with
    none): each man's inputs after his last row, with its date and his line;
    each club's after its last match."""
    key = (id(state), None if as_of is None else pd.Timestamp(as_of))
    held = _SNAPSHOTS.get(key)
    if held is not None and held[0]() is state:
        return held[1], held[2], held[3]
    rows, post, tm, tpost = state.rows, state.post, state.team_rows, state.team_post
    if as_of is not None:
        keep = (rows["date"] < pd.Timestamp(as_of)).to_numpy()
        rows, post = rows[keep], post[keep]
        tkeep = (tm["date"] < pd.Timestamp(as_of)).to_numpy()
        tm, tpost = tm[tkeep], tpost[tkeep]
    last = ~rows["player_id"].duplicated(keep="last").to_numpy()
    men = post[last].copy()
    men["_last_date"] = rows.loc[last, "date"].to_numpy()
    men["_position"] = rows.loc[last, "position"].to_numpy()
    men.index = rows.loc[last, "player_id"].to_numpy()
    tlast = ~tm["team"].duplicated(keep="last").to_numpy()
    clubs = tpost[tlast].copy()
    clubs.index = tm.loc[tlast, "team"].to_numpy()
    by_date = rows.sort_values("date", kind="stable")
    names = dict(zip(by_date["player_name"], by_date["player_id"], strict=True))
    while len(_SNAPSHOTS) >= _SNAPSHOTS_MAX:
        _SNAPSHOTS.pop(next(iter(_SNAPSHOTS)))
    _SNAPSHOTS[key] = (weakref.ref(state), men, clubs, names)
    return men, clubs, names


def match_frame(
    state: PlayerState, home: str, away: str, home_entries: list[dict], away_entries: list[dict], date=None, as_of=None
) -> pd.DataFrame:
    """One row of inputs per listed man of a fixture, home side first, in the
    order given: what ``training_frame`` will hold for the match once played.

    An entry: ``player_id`` (or a ``player_name`` the record writes),
    ``position`` (his line; the record's last for him when the line-up names
    none), ``is_starter``. ``date``: the fixture's day (today with none; the
    days since he was last named are counted to it). ``as_of``: the record as
    it stood before that day, for a match that has since been played.

    Beside the inputs each row carries ``_priced`` (False for a man with no
    line anywhere: not the model's to price), ``_known`` (the record has rows
    of him) and his ``prior_n`` / ``start_min_prior`` / ``min_prior``.
    """
    men, clubs, names = snapshot(state, as_of)
    day = (
        pd.Timestamp(str(date)[:10])
        if date is not None
        else (pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(datetime.now(UTC).date()))
    )
    blocks = []
    for team, opponent, is_home, entries in ((home, away, True, home_entries), (away, home, False, away_entries)):
        if not entries:
            continue
        ids = []
        for e in entries:
            pid = e.get("player_id")
            try:
                pid = int(pid) if pid is not None and pid == pid else -1
            except (TypeError, ValueError):
                pid = -1
            if pid not in men.index:
                pid = names.get(e.get("player_name") or e.get("name") or "", -1)
                pid = int(pid) if pid in men.index else -1
            ids.append(pid)
        block = men.reindex(ids).reset_index(drop=True)
        block["_known"] = [i != -1 for i in ids]
        block["_player_id"] = ids
        for c in COUNT_INPUTS:
            block[c] = block[c].fillna(0.0)
        block["days_rest"] = (day - pd.to_datetime(block["_last_date"])).dt.days.clip(upper=REST_CAP_DAYS)
        listed = pd.Series([e.get("position") for e in entries], dtype=object)
        position = listed.where(listed.isin(list(POSITION_CODE)), block["_position"])
        block["pos_code"] = position.map(POSITION_CODE).astype(float)
        block = block.drop(columns=["_last_date", "_position"])
        block["home"] = 1.0 if is_home else 0.0
        block["match_id"] = 0
        block["team"], block["opponent"] = team, opponent
        block["_starter"] = [bool(e.get("is_starter", True)) for e in entries]
        for prefix, club in (("own_", team), ("opp_", opponent)):
            vals = clubs.loc[club] if club in clubs.index else pd.Series(np.nan, index=clubs.columns)
            for c in clubs.columns:
                block[f"{prefix}{c}"] = float(vals[c])
        blocks.append(block)
    out = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
    if not len(out):
        return pd.DataFrame(columns=[*FEATURES, "_priced", "_known", "_player_id", "_starter"])
    _xi_inputs(out, out["_starter"])
    out["_priced"] = out["pos_code"].notna()
    return out[[*FEATURES, "_priced", "_known", "_player_id", "_starter"]]


# =============================================================================
# THE FIT
# =============================================================================


def role_rows(frame: pd.DataFrame, role: str, col: str | None = None) -> pd.Series:
    """Mask of the rows a role's model is fitted and scored on: a man who was
    in the eleven, or one who came off the bench and played (a man who never
    came on has no count to predict: his prop is void). With ``col``, only the
    rows that hold that count."""
    started = frame["is_starter"] == True  # noqa: E712
    mask = started if role == STARTER else (~started & (pd.to_numeric(frame["minutes"], errors="coerce") > 0))
    if col is not None:
        mask = mask & frame[col].notna()
    return mask


def usable_features(frame: pd.DataFrame, features: tuple[str, ...] = FEATURES) -> list[str]:
    """The inputs that hold a number on some row: one blank on every training
    row (no shot table) is left out of the fit."""
    return [c for c in features if c in frame.columns and frame[c].notna().any()]


def fit_one(x: pd.DataFrame, y: pd.Series, rounds: int | None = None, params: dict | None = None):
    import lightgbm as lgb

    data = lgb.Dataset(
        x.to_numpy(dtype=np.float32), label=y.to_numpy(dtype=float), feature_name=list(x.columns), free_raw_data=True
    )
    return lgb.train(params or PARAMS, data, num_boost_round=rounds or ROUNDS)


def predict_one(booster, x: pd.DataFrame) -> np.ndarray:
    lam = booster.predict(x[booster.feature_name()].to_numpy(dtype=np.float32), num_threads=1)
    return np.clip(np.asarray(lam, dtype=float), 1e-9, None)


def fit_models(
    frame: pd.DataFrame, stats: tuple[str, ...], features: list[str], rounds: int | None = None
) -> dict[tuple[str, str], Any]:
    """{(stat, role): booster} on every row of ``frame`` that holds the count."""
    models = {}
    for role in ROLES:
        for stat in stats:
            mask = role_rows(frame, role, stat)
            # too few rows, or a count that never happened on them: nothing to learn
            # (and a Poisson fit of all zeros is an error, not a model)
            if int(mask.sum()) < MIN_FIT_ROWS or not float(frame.loc[mask, stat].sum()) > 0:
                continue
            models[(stat, role)] = fit_one(frame.loc[mask, features], frame.loc[mask, stat], rounds)
    return models


def walk_forward(
    frame: pd.DataFrame,
    seasons: tuple[str, ...],
    stats: tuple[str, ...],
    features: list[str],
    rounds: int | None = None,
) -> pd.DataFrame:
    """Out-of-fold expected counts: each test season predicted by models fitted
    on the seasons before it. One ``lam_<stat>`` column per stat, aligned with
    ``frame``; blank where a row was in no test season or its role had no fit."""
    season = frame["season"].astype(str)
    oof = pd.DataFrame({f"lam_{s}": np.full(len(frame), np.nan) for s in stats}, index=frame.index)
    oof["fold"] = None
    for ts in seasons:
        train, test = frame[season < ts], frame[season == ts]
        if not len(train) or not len(test):
            continue
        models = fit_models(train, stats, features, rounds)
        for (stat, role), booster in models.items():
            mask = role_rows(test, role)
            if mask.any():
                oof.loc[test.index[mask.to_numpy()], f"lam_{stat}"] = predict_one(booster, test.loc[mask])
        oof.loc[test.index, "fold"] = ts
    return oof


# =============================================================================
# ON DISK: a folder per fit, a pointer that names the one in use and the one before
# =============================================================================


@dataclass(eq=False)
class PlayerModel:
    boosters: dict[tuple[str, str], Any]
    meta: dict

    @property
    def trained_at(self) -> str | None:
        return self.meta.get("trained_at")

    def stats(self, role: str) -> list[str]:
        return sorted(s for s, r in self.boosters if r == role)

    def dispersion(self, stat: str, role: str) -> float:
        """How much wider than a Poisson's the count's tail is (0.0 = a Poisson),
        as measured with this fit on its out-of-fold numbers."""
        return float((self.meta.get("dispersion") or {}).get(f"{stat}/{role}") or 0.0)

    def expected(self, x: pd.DataFrame, role: str) -> dict[str, np.ndarray]:
        """{stat: expected count of every row of ``x``, played in ``role``}."""
        return {s: predict_one(b, x) for (s, r), b in self.boosters.items() if r == role}


def save_models(models: dict, meta: dict, model_dir: Path | None = None) -> dict:
    """Write one fit into its own folder under ``fits/``, then move the pointer
    to it. The fit that was in use becomes ``previous`` (a match played before
    the new fit's last training day is priced by it); older folders are removed."""
    model_dir = model_dir or MODEL_DIR
    fits = model_dir / FITS
    fits.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder = fits / f"model_{stamp}"
    staged = unique_tmp_path(folder)
    staged.mkdir(parents=True)
    files = {}
    for (stat, role), booster in models.items():
        name = f"{stat}__{role}.txt"
        booster.save_model(str(staged / name))
        files[f"{stat}/{role}"] = name
    entry = {**meta, "folder": f"{FITS}/{folder.name}", "files": files}
    (staged / "meta.json").write_text(json.dumps(entry, indent=1))
    os.replace(staged, folder)
    pointer = read_pointer(model_dir)
    previous = pointer.get("current") if isinstance(pointer.get("current"), dict) else None
    atomic_write_json(model_dir / POINTER, {"current": entry, "previous": previous}, indent=1)
    keep = {entry["folder"], (previous or {}).get("folder")}
    for old in fits.iterdir():
        if not old.is_dir() or f"{FITS}/{old.name}" in keep:
            continue
        # a fit two releases old goes; a staged folder goes once it is old enough
        # to be what a dead run left (a younger one may be a run still writing)
        if old.name.startswith("model_") or time.time() - old.stat().st_mtime > STALE_FIT_S:
            shutil.rmtree(old, ignore_errors=True)
    _LOADED.clear()
    return entry


def read_pointer(model_dir: Path | None = None) -> dict:
    try:
        held = json.loads(((model_dir or MODEL_DIR) / POINTER).read_text())
    except (OSError, ValueError):
        return {}
    return held if isinstance(held, dict) else {}


_LOADED: dict = {}


def _load_entry(entry: dict | None, model_dir: Path) -> PlayerModel | None:
    import lightgbm as lgb

    if not isinstance(entry, dict) or entry.get("feature_version") != FEATURE_VERSION:
        return None
    boosters = {}
    for key, name in (entry.get("files") or {}).items():
        stat, role = key.split("/")
        boosters[(stat, role)] = lgb.Booster(model_file=str(model_dir / entry["folder"] / name))
    return PlayerModel(boosters=boosters, meta=entry) if boosters else None


def load_models(model_dir: Path | None = None) -> tuple[PlayerModel | None, PlayerModel | None]:
    """(the fit in use, the one before it), each None when not on disk, not
    readable, or fitted on another version of the inputs. Kept per pointer file
    as written; a new fit is picked up at the next call."""
    model_dir = model_dir or MODEL_DIR
    try:
        stamp = (model_dir / POINTER).stat().st_mtime_ns
    except OSError:
        return None, None
    held = _LOADED.get(str(model_dir))
    if held is not None and held[0] == stamp:
        return held[1], held[2]
    pointer = read_pointer(model_dir)
    loaded = []
    for which in ("current", "previous"):
        try:
            loaded.append(_load_entry(pointer.get(which), model_dir))
        except Exception as e:  # noqa: BLE001 - a model file that will not load is no model, and is said
            log.error("player model (%s) could not be loaded: %s", which, e)
            loaded.append(None)
    _LOADED[str(model_dir)] = (stamp, loaded[0], loaded[1])
    return loaded[0], loaded[1]


def model_for(as_of=None, model_dir: Path | None = None) -> tuple[PlayerModel | None, bool]:
    """(the fit to price a match with, whether that fit has SEEN the match).

    A fixture is priced by the fit in use. A match that has since been played
    is priced by the newest fit whose training ended before its day; when both
    fits on disk were trained through it, the older one prices it and the
    answer says so (its number is not a forecast made before the match)."""
    current, previous = load_models(model_dir)
    if current is None or as_of is None:
        return current, False
    day = pd.Timestamp(as_of)
    for fit in (current, previous):
        through = fit.meta.get("trained_through") if fit is not None else None
        if through is not None and pd.Timestamp(through) < day:
            return fit, False
    return (previous or current), True
