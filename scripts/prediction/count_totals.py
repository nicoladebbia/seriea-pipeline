"""Corners and cards over / under: measured, or not shown.

A match's expected count of a stat for each side is the who-makes-more row's
(``comparative_markets._State``: a side's rate over its last matches times
what its opponent allowed, on the league's level), so the two families read
one row builder. A count is taken as a negative binomial with the mean the
row gives and the league's own variance-to-mean ratio over the matches before
the day (a Poisson where the record is not over-dispersed: yellow cards, whose
total varies less than a Poisson's). The model's P(over) is mixed into the
league's recent base rate (the share of its last ``LEAGUE_WINDOW`` matches
that went over the line) at ``comparative_markets.MODEL_SHARE``, the setting
the who-makes-more rows are served at. The base rate is the recent one on
purpose: card counts drift over twenty seasons, and against an all-history
rate every line "passed" on following the drift alone.

**A line is on a page only while its walk-forward passed** (``validate``
writes ``data/models/count_totals/backtest.json``; ``read_gate`` reads it at
request time): skill >= ``GATE_MIN_SKILL`` against that recent base rate, paired z >= ``GATE_MIN_Z`` with the match as the unit,
``GATE_MIN_MATCHES`` scored matches. No file, no row. Every match is priced on
the matches dated before its day; ``price`` is the one row builder.

The cards counted are YELLOW cards from the match record. A bookmaker's
"cartellini" line usually counts a red as well (and some count booking
points): the rows say "gialli" and no price is matched to them.

Corners and cards were last on a page in May 2026, from trained models that
scored at or under the base rate; those were deleted. This is a new row, on
the match record, held to the same bar as every other.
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
from scipy.stats import nbinom, poisson

from config.settings import DATA_DIR, atomic_write_json
from scripts.prediction.comparative_markets import (
    FIRST_TEST_SEASON,
    LEAGUE_WINDOW,
    MIN_BASE_MATCHES,
    MODEL_SHARE,
    _counts,
    _State,
    load_matches,
)
from scripts.utils.match_timing import now_utc

log = logging.getLogger(__name__)

#: stat -> (group, Italian name of the family)
FAMILIES: dict[str, tuple[str, str]] = {
    "corners": ("Corner", "Corner"),
    "yellow_cards": ("Cartellini", "Cartellini gialli"),
}
#: (stat, scope) -> lines. scope: total | home | away
LINES: dict[tuple[str, str], tuple[float, ...]] = {
    ("corners", "total"): (8.5, 9.5, 10.5, 11.5),
    ("corners", "home"): (3.5, 4.5, 5.5),
    ("corners", "away"): (3.5, 4.5),
    ("yellow_cards", "total"): (3.5, 4.5, 5.5),
}
SCOPE_IT = {"total": "totali", "home": "Casa", "away": "Ospite"}

GATE_MIN_SKILL = 0.02
GATE_MIN_Z = 2.5
GATE_MIN_MATCHES = 200

BACKTEST_PATH = DATA_DIR / "models" / "count_totals" / "backtest.json"


def market_id(stat: str, scope: str, line: float) -> str:
    return f"{stat}:{scope}:{line}"


def bet_type_of(stat: str, scope: str) -> str:
    """"Corner totali", "Corner Casa", "Cartellini gialli totali"."""
    return f"{FAMILIES[stat][1]} {SCOPE_IT[scope]}"


class _Totals:
    """What the record held before a day, beyond the who-makes-more state:
    the league's recent counts per scope (for the dispersion) and how often
    each line went over."""

    def __init__(self) -> None:
        self.recent: dict[tuple[str, str], deque] = {k: deque(maxlen=LEAGUE_WINDOW) for k in LINES}
        self.over: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # market id -> [over, seen]

    def add(self, counts: dict[str, tuple[float, float]]) -> None:
        for (stat, scope), lines in LINES.items():
            h, a = counts.get(stat, (math.nan, math.nan))
            if math.isnan(h) or math.isnan(a):
                continue  # a count the record does not hold is not a 0
            value = {"total": h + a, "home": h, "away": a}[scope]
            self.recent[(stat, scope)].append(value)
            for line in lines:
                cell = self.over[market_id(stat, scope, line)]
                cell[0] += value > line
                cell[1] += 1

    def dispersion(self, stat: str, scope: str) -> float | None:
        vals = self.recent[(stat, scope)]
        if len(vals) < 30:
            return None
        m, v = float(np.mean(vals)), float(np.var(vals, ddof=1))
        return v / m if m > 0 else None


def _p_over(mean: float, ratio: float, line: float) -> float:
    """P(count > line) for a count of this mean and variance-to-mean ratio."""
    k = math.floor(line)
    if ratio <= 1.0:
        return float(1 - poisson.cdf(k, mean))
    # negative binomial with variance = ratio x mean: n = mean / (ratio - 1), p = 1 / ratio
    n = mean / (ratio - 1.0)
    return float(1 - nbinom.cdf(k, n, 1.0 / ratio))


class Record:
    """The who-makes-more state and the totals state, walked together."""

    def __init__(self) -> None:
        self.who = _State()
        self.tot = _Totals()

    def add(self, home: str, away: str, counts: dict[str, tuple[float, float]]) -> None:
        self.who.add(home, away, counts)
        self.tot.add(counts)

    def price(self, home: str, away: str) -> dict[str, dict[str, Any]]:
        """market id -> {p_over, raw, base, mean}; a line with too little behind it is left out."""
        cells = self.who.price(home, away)
        out: dict[str, dict[str, Any]] = {}
        for (stat, scope), lines in LINES.items():
            c = cells.get(stat)
            ratio = self.tot.dispersion(stat, scope)
            if c is None or ratio is None:
                continue
            mean = {"total": c["exp_home"] + c["exp_away"], "home": c["exp_home"], "away": c["exp_away"]}[scope]
            for line in lines:
                mid = market_id(stat, scope, line)
                recent = self.tot.recent[(stat, scope)]
                if self.tot.over[mid][1] < MIN_BASE_MATCHES or len(recent) < LEAGUE_WINDOW:
                    continue
                raw = _p_over(mean, ratio, line)
                # the base rate is the league's RECENT one (its last LEAGUE_WINDOW
                # matches, the window the row's own level is read on): an
                # all-history rate is beaten by anything that follows the drift
                # of the counts over twenty seasons, which says nothing of a match
                base = float(np.mean([v > line for v in recent]))
                out[mid] = {
                    "p_over": MODEL_SHARE * raw + (1 - MODEL_SHARE) * base,
                    "raw": raw,
                    "base": base,
                    "mean": mean,
                }
        return out


def record_before(matches: pd.DataFrame, day: Any) -> Record:
    cut = pd.Timestamp(day).normalize()
    rec = Record()
    for row in matches[matches["match_date"] < cut].itertuples(index=False):
        rec.add(str(row.home_team), str(row.away_team), _counts(row))
    return rec


def price(
    home: str, away: str, day: Any, matches: pd.DataFrame | None = None, record: Record | None = None
) -> dict[str, dict[str, Any]]:
    """Every line of ``home`` v ``away`` on ``day`` from the matches dated
    before that day. THE row builder: ``validate`` scores what this returns."""
    if record is None:
        record = record_before(matches if matches is not None else load_matches(), day)
    return record.price(home, away)


def validate(
    matches: pd.DataFrame | None = None, first_season: str = FIRST_TEST_SEASON, write: bool = True
) -> dict[str, Any]:
    """Score every line walk-forward against the base rate of earlier matches
    and write the gate file."""
    matches = load_matches() if matches is None else matches
    rec = Record()
    scored: dict[str, list[tuple[int, float, float, float]]] = defaultdict(list)
    for _day, todays in matches.groupby(matches["match_date"].dt.normalize(), sort=True):
        day_rows = list(todays.itertuples(index=False))
        for row in day_rows:
            if str(row.season) < first_season:
                continue
            counts = _counts(row)
            for mid, cell in rec.price(str(row.home_team), str(row.away_team)).items():
                stat, scope, line_s = mid.split(":")
                h, a = counts.get(stat, (math.nan, math.nan))
                if math.isnan(h) or math.isnan(a):
                    continue
                value = {"total": h + a, "home": h, "away": a}[scope]
                scored[mid].append((int(value > float(line_s)), cell["p_over"], cell["base"], cell["raw"]))
        for row in day_rows:  # the day's results reach the record after the day is priced
            rec.add(str(row.home_team), str(row.away_team), _counts(row))

    result: dict[str, Any] = {
        "generated_at": now_utc().isoformat(timespec="seconds"),
        "first_test_season": first_season,
        "model_share": MODEL_SHARE,
        "gate_rule": {"min_skill": GATE_MIN_SKILL, "min_z": GATE_MIN_Z, "min_matches": GATE_MIN_MATCHES},
        "lines": {},
        "gate": {},
    }
    for (stat, scope), lines in LINES.items():
        for line in lines:
            mid = market_id(stat, scope, line)
            rows = scored.get(mid) or []
            n = len(rows)
            if not n:
                result["lines"][mid] = {"n": 0}
                result["gate"][mid] = {"passed": False, "n": 0, "reason": "no match of the record could be scored"}
                continue
            y = np.array([r[0] for r in rows], dtype=float)
            served, base, raw = (
                np.clip(np.array([r[i] for r in rows], dtype=float), 1e-6, 1 - 1e-6) for i in (1, 2, 3)
            )

            def logloss(p: np.ndarray) -> np.ndarray:
                return -(y * np.log(p) + (1 - y) * np.log(1 - p))  # noqa: B023 - y of this line

            def brier(p: np.ndarray) -> np.ndarray:
                return (p - y) ** 2  # noqa: B023

            diff = logloss(base) - logloss(served)  # positive = the served row is the better one
            sd = diff.std(ddof=1) if n > 1 else 0.0
            z = float(diff.mean() / (sd / math.sqrt(n))) if sd > 0 else 0.0
            skill = float(1 - brier(served).mean() / brier(base).mean())
            raw_diff = logloss(base) - logloss(raw)
            raw_sd = raw_diff.std(ddof=1) if n > 1 else 0.0
            block = {
                "n": n,
                "over_rate": round(float(y.mean()), 4),
                "said_over": round(float(served.mean()), 4),
                "logloss": round(float(logloss(served).mean()), 4),
                "logloss_base_rate": round(float(logloss(base).mean()), 4),
                "skill": round(skill, 4),
                "z": round(z, 2),
                "raw_model": {  # the match's own count alone, for the record: never served
                    "logloss": round(float(logloss(raw).mean()), 4),
                    "z": round(float(raw_diff.mean() / (raw_sd / math.sqrt(n))), 2) if raw_sd > 0 else 0.0,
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
            result["lines"][mid] = block
            result["gate"][mid] = {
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
    """Per line: the gate ``validate`` last wrote. {} with no file or one that
    cannot be read: nothing measured, nothing served."""
    try:
        gate = json.loads((path or BACKTEST_PATH).read_text()).get("gate")
    except (OSError, ValueError, AttributeError):
        return {}
    return gate if isinstance(gate, dict) else {}


# The record is rebuilt per day and per match-table file: a page asks for a
# match many times a minute, and every row of a day reads the same state.
_RECORD_CACHE: dict[tuple[str, int | None], Record] = {}


def _record_for(day: Any, matches: pd.DataFrame | None) -> Record:
    if matches is not None:
        return record_before(matches, day)
    from scripts.prediction.comparative_markets import MATCHES_PATH

    try:
        mtime = MATCHES_PATH.stat().st_mtime_ns
    except OSError:
        mtime = None
    key = (str(pd.Timestamp(day).date()), mtime)
    rec = _RECORD_CACHE.get(key)
    if rec is None:
        _RECORD_CACHE.clear()
        rec = _RECORD_CACHE[key] = record_before(load_matches(), day)
    return rec


def served_rows(
    home: str, away: str, day: Any, matches: pd.DataFrame | None = None, gate: dict | None = None
) -> dict[str, Any]:
    """The rows a page may show for one match: the lines whose gate passed,
    as Over and Under rows; and, for every line that did not pass, why
    (``excluded``, quoting the file's own numbers)."""
    gate = read_gate() if gate is None else gate
    rows: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    if not gate:
        for stat, (_group, name) in FAMILIES.items():
            excluded.append(
                {
                    "bet_type": name,
                    "selection": "tutti",
                    "reason": "not measured: no walk-forward file on disk (count_totals.validate)",
                }
            )
        return {"rows": rows, "excluded": excluded}
    passed = {mid for mid, g in gate.items() if isinstance(g, dict) and g.get("passed")}
    cells = price(home, away, day, record=_record_for(day, matches)) if passed else {}
    for (stat, scope), lines in LINES.items():
        group = FAMILIES[stat][0]
        bet_type = bet_type_of(stat, scope)
        for line in lines:
            mid = market_id(stat, scope, line)
            g = gate.get(mid) or {}
            if mid not in passed:
                excluded.append(
                    {
                        "bet_type": bet_type,
                        "selection": f"Over/Under {line}",
                        "reason": f"walk-forward on {g.get('n', 0)} matches: {g.get('reason', 'not measured')}",
                    }
                )
                continue
            cell = cells.get(mid)
            if cell is None:
                continue  # too little of either club on the record before the day
            for side, p in (("Over", cell["p_over"]), ("Under", 1 - cell["p_over"])):
                rows.append(
                    {
                        "group": group,
                        "bet_type": bet_type,
                        "selection": f"{side} {line}",
                        "probability_pct": round(p * 100, 1),
                        "tier": "A",
                        "source": "count_totals",
                        "skill": g.get("skill"),
                        "expected": round(cell["mean"], 1),
                    }
                )
    return {"rows": rows, "excluded": excluded}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    found = validate()
    for mid, verdict in found["gate"].items():
        print(
            f"{mid:<26} n={verdict.get('n', 0):<5} skill {verdict.get('skill')}  z {verdict.get('z')}  "
            f"{'served' if verdict['passed'] else 'NOT served: ' + verdict['reason']}"
        )
