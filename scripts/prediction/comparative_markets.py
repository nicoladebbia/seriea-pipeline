"""Who makes more: corners, fouls, shots on target. Measured, or not shown.

For a match, each side's expected count of a stat is its own rate over its
last ``WINDOW`` matches times what its opponent allowed over theirs, on the
league's level (``for x against / league mean``). The two counts are taken as
Poissons; their difference (Skellam) gives home more / level / away more, and
that is mixed into the base rate of every earlier match at ``MODEL_SHARE``.

Display only: no book on file prices these and no bet is built from them.

**What is on a page is what the walk-forward passed** (``validate`` writes
``data/models/comparative/backtest.json``; ``read_gate`` reads it at request
time). A stat is served only while its gate passes: skill >= ``GATE_MIN_SKILL``
against the base rate of earlier matches, paired z >= ``GATE_MIN_Z``,
``GATE_MIN_MATCHES`` scored matches. No file, no row.

First run, 2026-12-06, the match record from 2021-22 (2,019 matches, each
priced on the matches dated before its day):

    stat               skill    z      served
    shots on target    0.083   14.2    yes
    corners            0.052    8.0    yes
    fouls              0.047    9.7    yes
    yellow cards       0.008    2.5    no (skill under the floor)

History. Until 2026-12-06 this module held five more things, and a config file
of "validated" settings from a June backtest on a record that no longer exists:
the raw Skellam for fouls (served as "signal"; on this record it is not told
apart from the base rate, z 0.6, while the mix above is), the base rate for
cards dressed as a row, total shots-on-target lines from the two sides' own
rates (worse than the base rate on both lines, z +2.2 / +2.0), total cards and
total fouls lines built on the referee (no source names the referee before a
match, so no row was ever served), and a played fixture priced with its own
match among its "last ten". ``price`` is the one row builder: ``validate``
scores the row a fixture is served.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import skellam

from config.settings import DATA_DIR, atomic_write_json
from scripts.utils.match_timing import now_utc

log = logging.getLogger(__name__)

#: stat column stem in the match table -> the market's name as a bookmaker lists it
STATS: dict[str, str] = {
    "shots_on_target_count": "Tiri in porta: chi ne fa di più",
    "corners": "Corner: chi ne fa di più",
    "fouls": "Falli: chi ne fa di più",
    "yellow_cards": "Cartellini gialli: chi ne prende di più",
}
WINDOW = 10  # a side's last matches
MIN_OWN_MATCHES = 3  # fewer than this and the side has no rate
LEAGUE_WINDOW = 200  # matches the league's level is taken over
MIN_BASE_MATCHES = 200  # earlier matches needed for a base rate
#: weight of the match's own number; the rest is the base rate. A setting, not
#: a fit: 0.3 is what the June version used for corners, scored here as is.
MODEL_SHARE = 0.3

GATE_MIN_SKILL = 0.02
GATE_MIN_Z = 2.5
GATE_MIN_MATCHES = 200
FIRST_TEST_SEASON = "2021-2022"

MATCHES_PATH = DATA_DIR / "parsed" / "matches.parquet"
BACKTEST_PATH = DATA_DIR / "models" / "comparative" / "backtest.json"


class ComparativeRecordUnusable(RuntimeError):
    """The match table cannot be used; the message names what is wrong."""


def load_matches(path: Path | None = None) -> pd.DataFrame:
    """Played matches with the columns ``price`` reads, oldest first."""
    path = path or MATCHES_PATH
    need = ["match_date", "season", "home_team", "away_team", "home_score", "away_score"]
    stat_cols = [f"{side}_{stat}" for stat in STATS for side in ("home", "away")]
    try:
        import pyarrow.parquet as pq

        present = set(pq.read_schema(path).names)
    except (OSError, ValueError) as e:
        raise ComparativeRecordUnusable(f"{path.name} cannot be read: {e}") from e
    missing = [c for c in need if c not in present]
    if missing:
        raise ComparativeRecordUnusable(f"{path.name} has no column {', '.join(missing)}")
    df = pd.read_parquet(path, columns=need + [c for c in stat_cols if c in present])
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.dropna(subset=["match_date", "home_score", "away_score"])
    return df.sort_values("match_date", kind="stable").reset_index(drop=True)


class _State:
    """What the record held before a day: each side's last matches, the
    league's level and the count of who made more, per stat."""

    def __init__(self) -> None:
        self.own: dict[str, dict[str, deque]] = {s: defaultdict(lambda: deque(maxlen=WINDOW)) for s in STATS}
        self.league: dict[str, deque] = {s: deque(maxlen=LEAGUE_WINDOW) for s in STATS}
        self.base: dict[str, list[int]] = {s: [0, 0, 0] for s in STATS}  # home more, level, away more

    def add(self, home: str, away: str, counts: dict[str, tuple[float, float]]) -> None:
        for stat, (h, a) in counts.items():
            if h is None or a is None or math.isnan(h) or math.isnan(a):
                continue  # a count the record does not hold is not a 0
            self.own[stat][home].append((h, a))
            self.own[stat][away].append((a, h))
            self.league[stat].append((h + a) / 2.0)
            self.base[stat][0 if h > a else (1 if h == a else 2)] += 1

    def price(self, home: str, away: str) -> dict[str, dict[str, Any]]:
        """Home more / level / away more per stat; a stat with too little
        behind it is left out."""
        out: dict[str, dict[str, Any]] = {}
        for stat in STATS:
            mine, theirs = self.own[stat].get(home), self.own[stat].get(away)
            seen = sum(self.base[stat])
            if not mine or not theirs or len(mine) < MIN_OWN_MATCHES or len(theirs) < MIN_OWN_MATCHES:
                continue
            if seen < MIN_BASE_MATCHES or not self.league[stat]:
                continue
            level = float(np.mean(self.league[stat]))
            if level <= 0:
                continue
            home_for, home_against = (float(np.mean([v[i] for v in mine])) for i in (0, 1))
            away_for, away_against = (float(np.mean([v[i] for v in theirs])) for i in (0, 1))
            exp_home = max(0.1, home_for * away_against / level)
            exp_away = max(0.1, away_for * home_against / level)
            raw = np.array(
                [
                    1 - skellam.cdf(0, exp_home, exp_away),
                    skellam.pmf(0, exp_home, exp_away),
                    skellam.cdf(-1, exp_home, exp_away),
                ],
                dtype=float,
            )
            raw = raw / raw.sum()
            base = np.array(self.base[stat], dtype=float) / seen
            mixed = MODEL_SHARE * raw + (1 - MODEL_SHARE) * base
            mixed = mixed / mixed.sum()
            out[stat] = {
                "home_more": float(mixed[0]),
                "level": float(mixed[1]),
                "away_more": float(mixed[2]),
                "exp_home": exp_home,
                "exp_away": exp_away,
                "base": [float(b) for b in base],
                "raw": [float(r) for r in raw],
            }
        return out


def _counts(row: Any) -> dict[str, tuple[float, float]]:
    out = {}
    for stat in STATS:
        h, a = getattr(row, f"home_{stat}", None), getattr(row, f"away_{stat}", None)
        if h is not None and a is not None:
            out[stat] = (float(h), float(a))
    return out


def state_before(matches: pd.DataFrame, day: Any) -> _State:
    """The record as it stood before ``day`` (a match of that day is not in it)."""
    cut = pd.Timestamp(day).normalize()
    state = _State()
    for row in matches[matches["match_date"] < cut].itertuples(index=False):
        state.add(row.home_team, row.away_team, _counts(row))
    return state


def price(
    home: str, away: str, day: Any, matches: pd.DataFrame | None = None, state: _State | None = None
) -> dict[str, dict[str, Any]]:
    """Who makes more of each stat in ``home`` v ``away`` on ``day``, from the
    matches dated before that day. THE row builder: a fixture's row and the
    row ``validate`` scores are this function's."""
    if state is None:
        state = state_before(matches if matches is not None else load_matches(), day)
    return state.price(home, away)


def validate(
    matches: pd.DataFrame | None = None, first_season: str = FIRST_TEST_SEASON, write: bool = True
) -> dict[str, Any]:
    """Score every stat walk-forward against the base rate of earlier matches
    and write the gate file. Each match is priced on the matches dated before
    its day."""
    matches = load_matches() if matches is None else matches
    state = _State()
    scored: dict[str, list[tuple[int, list[float], list[float], list[float]]]] = {s: [] for s in STATS}
    for _day, todays in matches.groupby(matches["match_date"].dt.normalize(), sort=True):
        rows = list(todays.itertuples(index=False))
        for row in rows:
            if str(row.season) < first_season:
                continue
            counts = _counts(row)
            for stat, cell in state.price(row.home_team, row.away_team).items():
                h, a = counts.get(stat, (math.nan, math.nan))
                if math.isnan(h) or math.isnan(a):
                    continue
                outcome = 0 if h > a else (1 if h == a else 2)
                scored[stat].append(
                    (outcome, [cell["home_more"], cell["level"], cell["away_more"]], cell["base"], cell["raw"])
                )
        for row in rows:  # the day's results reach the record after the day is priced
            state.add(row.home_team, row.away_team, _counts(row))

    result: dict[str, Any] = {
        "generated_at": now_utc().isoformat(timespec="seconds"),
        "first_test_season": first_season,
        "model_share": MODEL_SHARE,
        "window": WINDOW,
        "gate_rule": {"min_skill": GATE_MIN_SKILL, "min_z": GATE_MIN_Z, "min_matches": GATE_MIN_MATCHES},
        "stats": {},
        "gate": {},
    }
    for stat, rows in scored.items():
        n = len(rows)
        if not n:
            result["stats"][stat] = {"n": 0}
            result["gate"][stat] = {"passed": False, "reason": "no match of the record could be scored"}
            continue
        y = np.array([r[0] for r in rows])
        served, base, raw = (np.clip(np.array([r[i] for r in rows], dtype=float), 1e-6, 1.0) for i in (1, 2, 3))
        onehot = np.eye(3)[y]

        def logloss(p: np.ndarray) -> np.ndarray:
            return -np.log(p[np.arange(n), y] / p.sum(axis=1))

        def brier(p: np.ndarray) -> np.ndarray:
            return ((p - onehot) ** 2).sum(axis=1)

        diff = logloss(base) - logloss(served)  # positive = the served row is the better one
        z = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(n))) if n > 1 and diff.std(ddof=1) > 0 else 0.0
        skill = float(1 - brier(served).mean() / brier(base).mean())
        raw_diff = logloss(base) - logloss(raw)
        block = {
            "n": n,
            "logloss": round(float(logloss(served).mean()), 4),
            "logloss_base_rate": round(float(logloss(base).mean()), 4),
            "skill": round(skill, 4),
            "z": round(z, 2),
            "said_home_more": round(float(served[:, 0].mean()), 4),
            "home_made_more": round(float((y == 0).mean()), 4),
            "raw_skellam": {  # the match's own number alone, for the record: never served
                "logloss": round(float(logloss(raw).mean()), 4),
                "z": round(float(raw_diff.mean() / (raw_diff.std(ddof=1) / math.sqrt(n))), 2)
                if n > 1 and raw_diff.std(ddof=1) > 0
                else 0.0,
            },
        }
        missed = [
            why
            for ok, why in (
                (n >= GATE_MIN_MATCHES, f"{n} matches scored, {GATE_MIN_MATCHES} needed"),
                (skill >= GATE_MIN_SKILL, f"skill {skill:+.3f} under {GATE_MIN_SKILL}"),
                (z >= GATE_MIN_Z, f"z {z:+.2f} under {GATE_MIN_Z}"),
            )
            if not ok
        ]
        result["stats"][stat] = block
        result["gate"][stat] = {
            "passed": not missed,
            "skill": block["skill"],
            "z": block["z"],
            "n": n,
            "reason": "; ".join(missed) or "passed",
        }
    if write:
        BACKTEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(BACKTEST_PATH, result, indent=2)
    return result


def read_gate(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Per stat: the gate ``validate`` last wrote. {} with no file or one that
    cannot be read: nothing measured, nothing served."""
    try:
        gate = json.loads((path or BACKTEST_PATH).read_text()).get("gate")
    except (OSError, ValueError, AttributeError):
        return {}
    return gate if isinstance(gate, dict) else {}


def served_rows(
    home: str,
    away: str,
    day: Any,
    matches: pd.DataFrame | None = None,
    state: _State | None = None,
    gate: dict | None = None,
) -> list[dict[str, Any]]:
    """The rows a page may show for one match: the stats whose gate passed."""
    gate = read_gate() if gate is None else gate
    passed = [s for s in STATS if (gate.get(s) or {}).get("passed")]
    if not passed:
        return []
    cells = price(home, away, day, matches=matches, state=state)
    return [
        {
            "stat": stat,
            "label": STATS[stat],
            "home_more": round(cells[stat]["home_more"], 4),
            "level": round(cells[stat]["level"], 4),
            "away_more": round(cells[stat]["away_more"], 4),
            "exp_home": round(cells[stat]["exp_home"], 1),
            "exp_away": round(cells[stat]["exp_away"], 1),
            "tier": "A",
            "skill": gate[stat].get("skill"),
            "z": gate[stat].get("z"),
            "n": gate[stat].get("n"),
        }
        for stat in passed
        if stat in cells
    ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    found = validate()
    for name, verdict in found["gate"].items():
        print(
            f"{name:<24} n={verdict.get('n', 0):<5} skill {verdict.get('skill')}  z {verdict.get('z')}  "
            f"{'served' if verdict['passed'] else 'NOT served: ' + verdict['reason']}"
        )
