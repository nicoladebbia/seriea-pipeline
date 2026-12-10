"""Expected goals for every shot in the shot table, fitted on our own record.

The shot rows (``scripts/data/espn_record.shot_rows``) carry where a shot was
taken from, with what, and how the move was built. This module turns that into
the probability the shot scores: a logistic model on the distance to goal, the
angle the goal mouth subtends, the body part and the build-up, fitted on every
completed season in the table. Penalties are not modelled: a penalty is worth
the conversion rate of the other penalties.

No shot is scored by a model that saw it. A shot of season S is priced by the
fit that left S out; a shot of the season being played is priced by the fit on
the completed seasons only, so its value does not move as the season goes on.
The whole artifact (one coefficient set per held-out season, one for "all",
the zone table used to place a shot ESPN gave no coordinates for, and the
out-of-season scores) is ``data/models/shot_xg/model.json`` and it is refitted
only when the SET of completed seasons changes, i.e. once a year, or on
``--fit``.

    python -m scripts.models.shot_xg --fit      # refit and print the scores
    python -m scripts.models.shot_xg            # print the stored scores

Read the quality from the artifact's ``metrics`` (leave-one-season-out log-loss
against the base rate), never from a document.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import DATA_DIR, atomic_write_json

log = logging.getLogger(__name__)

MODEL_PATH = DATA_DIR / "models" / "shot_xg" / "model.json"
SHOTS_PATH = DATA_DIR / "external" / "sofascore" / "all_shots_with_xg.parquet"

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
GOAL_WIDTH_M = 7.32

# A season enters the fit only when most of its shots carry coordinates.
MIN_COORD_SHARE = 0.80
# Below this many open-play shots the fit is not attempted at all.
MIN_SHOTS = 20_000
# A completed season has (nearly) every one of its 380 matches on record.
COMPLETE_SEASON_MATCHES = 370

FEATURES = (
    "dist_m",
    "log_dist",
    "goal_angle",
    "header",
    "other_body",
    "header_x_dist",
    "sit_free_kick",
    "sit_corner",
    "sit_set_piece",
    "sit_fast_break",
    "sit_assisted",
    "from_cross",
    "from_through_ball",
    "from_headed_pass",
)


def geometry(shot_x: np.ndarray, shot_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(distance to the goal centre in metres, goal-mouth angle in radians)."""
    dx = shot_x / 100.0 * PITCH_LENGTH_M
    dy = (shot_y - 50.0) / 100.0 * PITCH_WIDTH_M
    dist = np.hypot(dx, dy)
    half = GOAL_WIDTH_M / 2.0
    angle = np.arctan2(GOAL_WIDTH_M * dx, dx * dx + dy * dy - half * half)
    angle = np.where(angle < 0, angle + math.pi, angle)
    return dist, angle


def zone_table(shots: pd.DataFrame) -> dict[str, list[float]]:
    """{zone: [median shot_x, median shot_y]} over the shots that have both, plus "*"."""
    located = shots.dropna(subset=["shot_x", "shot_y"])
    table = {"*": [float(located["shot_x"].median()), float(located["shot_y"].median())]}
    for zone, group in located.dropna(subset=["zone"]).groupby("zone"):
        table[str(zone)] = [float(group["shot_x"].median()), float(group["shot_y"].median())]
    return table


def design(shots: pd.DataFrame, zones: dict[str, list[float]]) -> np.ndarray:
    """The feature matrix, with a shot ESPN did not locate placed at its zone's median."""
    # Copies: ``to_numpy`` hands back a view of a float column, so the fill below
    # would write a position into the caller's table (and it is read-only under
    # copy-on-write, where the fill then raises).
    x = np.array(shots["shot_x"].to_numpy(dtype="float64", na_value=np.nan), dtype="float64")
    y = np.array(shots["shot_y"].to_numpy(dtype="float64", na_value=np.nan), dtype="float64")
    missing = np.isnan(x) | np.isnan(y)
    if missing.any():
        zone = shots["zone"].astype(object).to_numpy()
        fallback = zones["*"]
        for i in np.flatnonzero(missing):
            x[i], y[i] = zones.get(str(zone[i]), fallback)
    dist, angle = geometry(x, y)
    dist = np.maximum(dist, 0.5)
    header = shots["is_header"].to_numpy(dtype="float64")
    body = shots["body_part"].astype(object).to_numpy()
    situation = shots["situation"].astype(object).to_numpy()
    cols = {
        "dist_m": dist,
        "log_dist": np.log(dist),
        "goal_angle": angle,
        "header": header,
        "other_body": (body == "other").astype("float64"),
        "header_x_dist": header * dist,
        "sit_free_kick": (situation == "free-kick").astype("float64"),
        "sit_corner": (situation == "corner").astype("float64"),
        "sit_set_piece": (situation == "set-piece").astype("float64"),
        "sit_fast_break": (situation == "fast-break").astype("float64"),
        "sit_assisted": (situation == "assisted").astype("float64"),
        "from_cross": shots["from_cross"].to_numpy(dtype="float64", na_value=0.0),
        "from_through_ball": shots["from_through_ball"].to_numpy(dtype="float64", na_value=0.0),
        "from_headed_pass": shots["from_headed_pass"].to_numpy(dtype="float64", na_value=0.0),
    }
    return np.column_stack([cols[name] for name in FEATURES])


def _fit_logistic(matrix: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    model = LogisticRegression(C=1e4, max_iter=2000)
    model.fit((matrix - mean) / std, target)
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }


def _predict(params: dict[str, Any], matrix: np.ndarray) -> np.ndarray:
    z = (matrix - np.asarray(params["mean"])) / np.asarray(params["std"])
    logit = z @ np.asarray(params["coef"]) + params["intercept"]
    return np.asarray(1.0 / (1.0 + np.exp(-logit)))


def _log_loss(target: np.ndarray, prob: np.ndarray) -> float:
    p = np.clip(prob, 1e-9, 1 - 1e-9)
    return float(-(target * np.log(p) + (1 - target) * np.log(1 - p)).mean())


def completed_seasons(shots: pd.DataFrame) -> list[str]:
    """Seasons fit for training: every match on record, coordinates on most shots."""
    out = []
    for season, group in shots.groupby("season"):
        if group["match_id"].nunique() < COMPLETE_SEASON_MATCHES:
            continue
        if group[["shot_x", "shot_y"]].notna().all(axis=1).mean() < MIN_COORD_SHARE:
            continue
        out.append(str(season))
    return sorted(out)


def _training_rows(shots: pd.DataFrame, seasons: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(open-play shots, penalties) of the seasons a model is fitted on."""
    train = shots[shots["season"].isin(seasons)]
    return train[train["is_penalty"] == 0], train[train["is_penalty"] == 1]


def trained_on(shots: pd.DataFrame, seasons: list[str]) -> dict[str, int]:
    """How much a fit on these seasons reads: the three counts ``metrics`` keeps of the fit."""
    open_play, penalties = _training_rows(shots, seasons)
    return {
        "shots": int(len(open_play)),
        "goals": int(open_play["is_goal"].sum()),
        "penalties": int(len(penalties)),
    }


def fit(shots: pd.DataFrame) -> dict[str, Any] | None:
    """The whole artifact from the shot table, or None when there is too little to fit."""
    seasons = completed_seasons(shots)
    open_play, penalties = _training_rows(shots, seasons)
    if len(seasons) < 2 or len(open_play) < MIN_SHOTS:
        return None
    zones = zone_table(open_play)
    matrix = design(open_play, zones)
    target = open_play["is_goal"].to_numpy(dtype="float64")
    season_of = open_play["season"].astype(str).to_numpy()

    folds: dict[str, Any] = {}
    penalty_rate: dict[str, float] = {}
    held_out = np.zeros(len(open_play))
    for season in seasons:
        mask = season_of == season
        folds[season] = _fit_logistic(matrix[~mask], target[~mask])
        held_out[mask] = _predict(folds[season], matrix[mask])
        others = penalties[penalties["season"] != season]
        penalty_rate[season] = float(others["is_goal"].mean())
    everything = _fit_logistic(matrix, target)
    penalty_rate["all"] = float(penalties["is_goal"].mean())

    base = np.full(len(target), target.mean())
    edges = np.quantile(held_out, np.linspace(0, 1, 11))
    bucket = np.clip(np.searchsorted(edges, held_out, side="right") - 1, 0, 9)
    calibration = [
        {
            "predicted": round(float(held_out[bucket == b].mean()), 4),
            "observed": round(float(target[bucket == b].mean()), 4),
            "n": int((bucket == b).sum()),
        }
        for b in range(10)
        if (bucket == b).any()
    ]
    loss, base_loss = _log_loss(target, held_out), _log_loss(target, base)
    return {
        "seasons": seasons,
        "features": list(FEATURES),
        "folds": folds,
        "all": everything,
        "penalty_rate": penalty_rate,
        "zones": zones,
        "metrics": {
            "validation": "leave-one-season-out",
            **trained_on(shots, seasons),
            "log_loss": round(loss, 5),
            "base_rate_log_loss": round(base_loss, 5),
            "skill": round(1.0 - loss / base_loss, 5),
            "xg_total": round(float(held_out.sum()), 1),
            "calibration_deciles": calibration,
        },
    }


def load(path: Path | None = None) -> dict[str, Any] | None:
    path = path or MODEL_PATH
    if not path.exists():
        return None
    try:
        with open(path) as fh:
            model: dict[str, Any] = json.load(fh)
        return model
    except (OSError, ValueError):
        return None


def score(shots: pd.DataFrame, model: dict[str, Any]) -> pd.Series:
    """xG per shot: the fold that left the shot's season out, else the all-seasons fit."""
    out = pd.Series(np.nan, index=shots.index, dtype="float64")
    if shots.empty:
        return out
    season_of = shots["season"].astype(str)
    penalty = shots["is_penalty"] == 1
    for season in season_of.unique():
        rows = season_of == season
        key = season if season in model["folds"] else "all"
        pens = rows & penalty
        if pens.any():
            out[pens] = model["penalty_rate"].get(key, model["penalty_rate"]["all"])
        play = rows & ~penalty
        if play.any():
            params = model["folds"].get(season, model["all"])
            out[play] = _predict(params, design(shots[play], model["zones"]))
    return out.round(4)


def _stale(model: dict[str, Any], shots: pd.DataFrame, seasons: list[str]) -> bool:
    """True when the stored model was fitted on something other than this table's training rows.

    That is the list of completed seasons, the feature list, and the training
    seasons' own shots. The last one is a re-parse: a parser that reads shots
    it used to skip (the free kicks that did not score, 2026-12) leaves the
    list of seasons as it was, and the stored coefficients would price the
    new rows with what they learned from the old ones (a free kick at 0.27 xG
    where 1 in 10 scores).
    """
    if model.get("seasons") != seasons or model.get("features") != list(FEATURES):
        return True
    counts = trained_on(shots, seasons)
    return {key: (model.get("metrics") or {}).get(key) for key in counts} != counts


def assign(shots: pd.DataFrame, path: Path | None = None) -> pd.Series | None:
    """xG for these shots, refitting first when what the stored model was fitted on has changed."""
    model = load(path)
    seasons = completed_seasons(shots)
    if model is None or _stale(model, shots, seasons):
        fitted = fit(shots)
        if fitted is None:
            return score(shots, model) if model is not None else None
        model = fitted
        atomic_write_json(path or MODEL_PATH, model, indent=1)
        log.info(
            "shot xG refitted on %s: %s",
            seasons,
            {k: v for k, v in model["metrics"].items() if k != "calibration_deciles"},
        )
    return score(shots, model)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fit", action="store_true", help="refit from the shot table")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.fit:
        shots = pd.read_parquet(SHOTS_PATH)
        model = fit(shots[shots["source"].astype(object) == "espn"])
        if model is None:
            log.error("not enough shots to fit")
            return 1
        atomic_write_json(MODEL_PATH, model, indent=1)
    else:
        model = load()
        if model is None:
            log.error("no model at %s", MODEL_PATH)
            return 1
    print(json.dumps({"seasons": model["seasons"], **model["metrics"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
