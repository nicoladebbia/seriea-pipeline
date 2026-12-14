"""
Player floor engine: per-player, per-match "at least N" markets for Serie A.

Markets (``TARGETS``), each counted from a column of the match record's
player table (``data/external/sofascore/player_match_stats.parquet``, written
by ``scripts/data/build_espn_record.py``, every row ``source="espn"``):

  goals            Anytime goalscorer
  assists          Anytime assist
  total_shots      Shots over 0.5 / 1.5 / 2.5
  shots_on_target  Shots on target over 0.5 / 1.5
  fouls            Fouls committed over 0.5 / 1.5
  was_fouled       Fouls drawn over 0.5
  cards            To be carded (a yellow or a red)

**A market with no column in the record is not in the table.** Tackles,
completed passes, duels won and interceptions were ten more markets until
2026-12-05: the ESPN roster does not count them. ``tests/test_player_floors.py``
holds the table to the record's schema (``cards`` is the record's yellow and
red cards added up, ``DERIVED_COLS``).

Method (2026-12-14): the expected count of each stat for the man GIVEN his
role is a learned model's (``scripts/betting/player_model.py``: one Poisson
regressor per stat and role on what the record held before the match: his own
rates, his shot kinds, both clubs' last ten matches, the eleven he is named
with); P(count >= k) is the tail of that count, as wide as the fit measured
it (``_count_tail``: a negative binomial; a Poisson where the counts are no
wider). Until then it was his
own per-90 rate times his projected minutes, through a calibration map: on the
same walk-forward rows the model is ahead on every market in both roles (the
gate file holds the numbers). A man with no line on file, or a day with no
model on disk, is the base rate of his position, said as such.

How good each market is, is read from a file, never from this docstring:
``train()`` walks forward season by season (models and base rates fitted on
earlier seasons only), scores every market in each role against the base rate
of the man's POSITION, fits the model that is served and writes
``data/models/player_floors/backtest.json`` naming that fit.
``floors_gates()`` hands the gate to a page only while it is of the fit in use.

Output contract (``predict_match_players``):
  {home_team, away_team,
   home_players: [{player_name, player_id, team, opponent, position, is_home,
                   role, proj_minutes, prior_matches,
                   markets: {<key>: {label, prob, odds_implied, source, thin,
                                     expected, split}}}],
   away_players: [...]}
"""

import json
import logging
import math
import pickle
import weakref
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import atomic_write_json, unique_tmp_path
from config.team_names import normalize_team_safe
from scripts.betting import player_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
SS_DIR = DATA_DIR / "external" / "sofascore"


class PlayerRecordUnusable(ValueError):
    """The player table is there and cannot feed the engine (a column a market
    is counted from is missing). Not the same as "no table yet"."""


def _canon(s: pd.Series) -> pd.Series:
    """Canonicalise a column of team names with ``normalize_team_safe``.

    The fixture side (and so every lookup below) uses CANONICAL names; a club
    filed under another spelling is a key nobody queries. Mapped over the
    DISTINCT values rather than per cell: the frame runs to ~180k rows over a
    few dozen clubs.
    """
    uniq = s.dropna().astype(str).unique()
    lookup = {v: normalize_team_safe(v) for v in uniq}
    return s.map(lambda v: lookup.get(v, v) if isinstance(v, str) else v)

# A man with fewer matches of 60+ minutes in the record has a THIN history: the
# model still prices him (it was fitted on debutants too) and his rows are
# scored apart, so his tier is the one measured on men like him.
MIN_PRIOR_MATCHES = 10

# ── market definitions ───────────────────────────────────────────────────────
# col: the per-match count column; line: "Over <line>" means count >= line+1;
# k = line + 1 is the threshold for the tail P(count >= k) (`_count_tail`).
# Every col is a column of the match record's player table. A market whose
# column the record does not hold does not belong here (see the module docstring).
TARGETS = {
    "goalscorer":  {"col": "goals",           "line": 0, "label": "Anytime Goalscorer"},
    "assists":     {"col": "assists",         "line": 0, "label": "Anytime Assist"},
    "shots_o05":   {"col": "total_shots",     "line": 0, "label": "Shots Over 0.5"},
    "shots_o15":   {"col": "total_shots",     "line": 1, "label": "Shots Over 1.5"},
    "shots_o25":   {"col": "total_shots",     "line": 2, "label": "Shots Over 2.5"},
    "sot_o05":     {"col": "shots_on_target", "line": 0, "label": "Shots on Target Over 0.5"},
    "sot_o15":     {"col": "shots_on_target", "line": 1, "label": "Shots on Target Over 1.5"},
    "fouls_o05":   {"col": "fouls",           "line": 0, "label": "Fouls Committed Over 0.5"},
    "fouls_o15":   {"col": "fouls",           "line": 1, "label": "Fouls Committed Over 1.5"},
    "fouled_o05":  {"col": "was_fouled",      "line": 0, "label": "Fouls Drawn Over 0.5"},
    "carded":      {"col": "cards",           "line": 0, "label": "To Be Carded"},
}
# A count the record writes in two columns. The cautions of a sending-off for
# two yellows are not in ``yellow_cards`` (the record leaves them out: they do
# not count toward a ban), so "shown a card" is a yellow or a red.
DERIVED_COLS = {"cards": ("yellow_cards", "red_cards")}

# The distinct count columns: one model per column and role.
_RATE_COLS = sorted({t["col"] for t in TARGETS.values()})
# A player is priced GIVEN his role in the match (a prop on a player who never
# enters is void): a starter at his own mean minutes when starting, a substitute
# at SUB_MINUTES. Measured on the record (2026-12-05): substitute appearances
# last 21.1 minutes on average, median 19; pricing each substitute at his own
# prior substitute minutes instead moved Brier by under 0.001 either way.
STARTER, SUB = "starter", "sub"
# a predicted starter priced as P(starts) x starter + (1 - P(starts)) x substitute
MIXED = "mixed"
SUB_MINUTES = 20.0
STARTER_MINUTES_UNKNOWN = 82.0   # a starter the record has never seen start
# What the engine reads from the player table besides the count columns.
_RECORD_COLS = ("player_id", "player_name", "team", "opponent", "position", "date", "minutes",
                "is_starter", "is_home", "match_id", "season")

# ---- per-interval split (E3, 2026-09-05) --------------------------------------
# A player's expected events in a half = per-90 rate × minutes ON THE PITCH in
# that half × the league's within-match timing share for that stat.
# Measured before building (Serie A 2017-27):
#   • starters average 44.8' in the 1st half and 37.3' in the 2nd (35% are subbed
#     off); subs average 21.4' and enter in the 1st half 2.9% of the time — so the
#     on-pitch split follows from starter/sub status + projected minutes alone.
#   • shots: 46.1% fall in the 1st half. Across 322 players with ≥80 shots the
#     std of a player's own 1st-half share is 0.058 vs 0.056 binomial noise at
#     that n — a player's shot-minute profile carries NO information beyond the
#     league share, so no per-player timing term is fitted (it would be noise).
#   • fouls, goals and assists by player have no minute stamp in the player
#     table → a flat 50/50 timing share, declared on the row (`timing: "flat"`),
#     never validated; only shots / SoT halves are backtested.
_SHOTS_PATH = SS_DIR / "all_shots_with_xg.parquet"
_HALF_SHARE_CACHE: dict = {}


def _get_half_shares() -> dict[str, float]:
    """{col: share of events in the 1st half}. Measured from the shot events for
    total_shots / shots_on_target; every other column is 0.5 (flat, declared)."""
    if _HALF_SHARE_CACHE:
        return _HALF_SHARE_CACHE
    shares = {c: 0.5 for c in _RATE_COLS}
    try:
        sh = pd.read_parquet(_SHOTS_PATH, columns=["time", "shot_type"])
        shares["total_shots"] = float((sh["time"] <= 45).mean())
        on = sh[sh["shot_type"].isin(["goal", "save"])]
        shares["shots_on_target"] = float((on["time"] <= 45).mean())
    except (OSError, KeyError, ValueError):
        pass
    _HALF_SHARE_CACHE.update(shares)
    return _HALF_SHARE_CACHE


def _half_minutes(proj_minutes: float, is_starter: bool) -> tuple[float, float]:
    """Expected minutes on the pitch in (1st half, 2nd half)."""
    m = float(max(0.0, min(98.0, proj_minutes)))
    if is_starter:
        h1 = min(m, 45.0)
        return h1, m - h1
    h2 = min(m, 45.0)
    return m - h2, h2


def _interval_split(lam90: float, k: int, proj_minutes: float, is_starter: bool, share_1h: float) -> dict:
    """P(≥k) in each half and P(≥1 in BOTH halves) from a 90-minute expected
    count `lam90` (already scaled to proj_minutes). Halves are independent
    Poisson thinnings of the match process, so 'nei due tempi' is a product."""
    m1, m2 = _half_minutes(proj_minutes, is_starter)
    total = max(m1 + m2, 1e-9)
    # timing weight: a share of 0.461 over 45' means the 1st-half hazard is
    # 0.922× flat and the 2nd-half hazard 1.078× flat
    lam1 = lam90 * (m1 / total) * (2.0 * share_1h)
    lam2 = lam90 * (m2 / total) * (2.0 * (1.0 - share_1h))
    return {
        "1h": round(_count_tail(lam1, k), 4),
        "2h": round(_count_tail(lam2, k), 4),
        "both": round(_count_tail(lam1, 1) * _count_tail(lam2, 1), 4) if k == 1 else None,
        "exp_1h": round(lam1, 3), "exp_2h": round(lam2, 3),
        "timing": "measured" if abs(share_1h - 0.5) > 1e-9 else "flat",
    }


# =============================================================================
# DATA LOADING
# =============================================================================

def _player_table_path(league: str = "serie_a") -> Path:
    return SS_DIR / ("player_match_stats.parquet" if league == "serie_a"
                     else f"player_match_stats_{league}.parquet")


def load_player_data(league: str = "serie_a") -> pd.DataFrame:
    """The match record's player table for one league, ready for the engine.

    Raises ``PlayerRecordUnusable`` naming the columns when a column a market
    is counted from (or one the engine reads) is not in the file: a bare
    ``KeyError`` from deep inside the engine was caught by every caller as "no
    player rows" for a week. A count the record holds blank for a row STAYS
    blank (it used to be filled with 0, i.e. "he played and did not shoot"):
    the row then feeds neither a model nor a base rate. A derived count
    (``DERIVED_COLS``) is blank when any of its parts is.
    """
    path = _player_table_path(league)
    log.info("Loading %s …", path.name)
    pms = pd.read_parquet(path)
    counted = sorted({part for c in _RATE_COLS for part in DERIVED_COLS.get(c, (c,))})
    missing = [c for c in (*counted, *_RECORD_COLS) if c not in pms.columns]
    if missing:
        unpriced = sorted(k for k, t in TARGETS.items()
                          if any(part in missing for part in DERIVED_COLS.get(t["col"], (t["col"],))))
        raise PlayerRecordUnusable(
            f"{path.name} has no column {missing}"
            + (f": the markets {unpriced} are counted from them" if unpriced else ""))
    pms["team"] = _canon(pms["team"])
    pms["opponent"] = _canon(pms["opponent"])
    pms["date"] = pd.to_datetime(pms["date"])
    for c in [*counted, "minutes"]:
        pms[c] = pd.to_numeric(pms[c], errors="coerce")
    for col, parts in DERIVED_COLS.items():
        pms[col] = pms[list(parts)].sum(axis=1, min_count=len(parts))
    return pms.sort_values("date").reset_index(drop=True)


# =============================================================================
# THE ENGINE: an expected count -> P(count >= k), given the role
# =============================================================================

# A count scatters more around its expected value than a Poisson's does (a man
# plays 60 minutes or 95, the match is open or shut): measured on the model's
# out-of-fold numbers, the Poisson tail said 1.8% for a substitute's third shot
# where 2.7% happened, and too much for the first of anything. The tail is a
# negative binomial of variance lam + alpha * lam^2, alpha fitted per count and
# role (`fit_dispersion`); alpha = 0 is the Poisson.
MIN_DISPERSION_ROWS = 2000   # fewer scored rows than this fit no alpha (Poisson)
MIN_DISPERSION = 0.005       # an alpha under this is a Poisson's


def _count_tail(lam: float, k: int, alpha: float = 0.0) -> float:
    """P(N >= k) for a count with mean ``lam``; k is the threshold (line + 1).
    Poisson, or with ``alpha`` > 0 a negative binomial of that dispersion."""
    if not lam > 0:        # zero, negative or NaN
        return 0.0
    cdf = 0.0
    if alpha and alpha > 0:
        # P(0) = (n / (n + lam))^n,  P(i) = P(i-1) * (i - 1 + n) / i * lam / (n + lam)
        n = 1.0 / alpha
        q = lam / (n + lam)
        term = (1.0 - q) ** n
        for i in range(k):
            if i > 0:
                term *= (i - 1 + n) / i * q
            cdf += term
        return max(0.0, min(1.0, 1.0 - cdf))
    # P(N >= k) = 1 - sum_{i=0}^{k-1} e^-lam lam^i / i!  (stable series)
    term = math.exp(-lam)
    for i in range(k):
        if i > 0:
            term *= lam / i
        cdf += term
    return max(0.0, min(1.0, 1.0 - cdf))


def _count_tails(lam: np.ndarray, k: int, alpha: float = 0.0) -> np.ndarray:
    """``_count_tail`` over an array (the scorer's rows)."""
    from scipy.stats import nbinom, poisson

    lam = np.asarray(lam, dtype=float)
    safe = np.clip(lam, 1e-12, None)
    if alpha and alpha > 0:
        n = 1.0 / alpha
        return np.where(lam > 0, nbinom.sf(k - 1, n, n / (n + safe)), 0.0)
    return np.where(lam > 0, poisson.sf(k - 1, safe), 0.0)


def fit_dispersion(counts: np.ndarray, lam: np.ndarray) -> float:
    """The alpha that makes counts scattered around their expected values most
    likely (negative binomial, variance lam + alpha * lam^2). 0.0 (a Poisson)
    with fewer than ``MIN_DISPERSION_ROWS`` rows or when the fit says so."""
    from scipy.optimize import minimize_scalar
    from scipy.stats import nbinom

    y, lam = np.asarray(counts, dtype=float), np.asarray(lam, dtype=float)
    ok = np.isfinite(y) & np.isfinite(lam) & (lam > 0)
    y, lam = y[ok], lam[ok]
    if len(y) < MIN_DISPERSION_ROWS:
        return 0.0

    def nll(alpha: float) -> float:
        n = 1.0 / alpha
        return float(-nbinom.logpmf(y, n, n / (n + lam)).sum())

    alpha = float(minimize_scalar(nll, bounds=(1e-4, 5.0), method="bounded").x)
    return round(alpha, 4) if alpha >= MIN_DISPERSION else 0.0


def dispersions(frame: pd.DataFrame, oof: pd.DataFrame, rows: pd.Series | None = None) -> dict[str, float]:
    """{"<count>/<role>": alpha} from out-of-fold expected counts: the scored
    rows of ``frame`` (all of them, or those ``rows`` marks)."""
    scored = oof["fold"].notna() if rows is None else (oof["fold"].notna() & rows)
    out: dict[str, float] = {}
    for role in (STARTER, SUB):
        in_role = player_model.role_rows(frame, role) & scored
        for col in _RATE_COLS:
            if f"lam_{col}" not in oof.columns:
                continue
            mask = (in_role & frame[col].notna() & oof[f"lam_{col}"].notna()).to_numpy()
            out[f"{col}/{role}"] = fit_dispersion(frame.loc[mask, col].to_numpy(dtype=float),
                                                  oof.loc[mask, f"lam_{col}"].to_numpy(dtype=float))
    return out


def _role_rows(feat: pd.DataFrame, role: str) -> pd.DataFrame:
    started = feat["is_starter"] == True  # noqa: E712
    return feat[started] if role == STARTER else feat[~started]


def _row_minutes(feat: pd.DataFrame, role: str) -> np.ndarray:
    """The minutes each PLAYED row would have been projected at before kickoff,
    given the role it was played in: the same rule as ``_projected_minutes``.
    (``feat``: the model's training frame, which carries the minutes a man had
    averaged before the row.)"""
    if role == SUB:
        return np.full(len(feat), SUB_MINUTES)
    return feat["start_min_prior"].fillna(feat["min_prior"]).fillna(STARTER_MINUTES_UNKNOWN).to_numpy(dtype=float)


def _projected_minutes(role: str, start_minutes: float | None) -> float:
    if role == SUB:
        return SUB_MINUTES
    return float(start_minutes) if start_minutes is not None else STARTER_MINUTES_UNKNOWN


def compute_position_base_rates(pms_feat: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """{role: {market: {position: P(clears the line), "_overall": ...}}}: the
    rate of a man's position IN HIS ROLE. It is what every market is scored
    against, and what a man the model cannot price is served (no line on file,
    or no model on disk). Computed from the data; a row with no count for the
    market's column is not a miss, it is not counted.
    """
    rates: dict[str, dict[str, dict[str, float]]] = {}
    for role in (STARTER, SUB):
        rows = _role_rows(pms_feat, role)
        rates[role] = {}
        for key, cfg in TARGETS.items():
            col, line = cfg["col"], cfg["line"]
            seen = rows[rows[col].notna()]
            hit = (seen[col] >= line + 1)
            by_pos = hit.groupby(seen["position"]).mean()
            rates[role][key] = {str(pos): float(v) for pos, v in by_pos.items()}
            rates[role][key]["_overall"] = float(hit.mean()) if len(hit) else 0.0
    return rates


# The position rate a market is scored against, and that a man the model cannot
# price is served, is the rate of the LAST YEAR of the record, not of all of it.
# Rates drift (cards and fouls with the refereeing, shots with the league): on
# the first run a starter's card market "beat" the rate of every earlier season
# by 0.030 and the rate of the season before by 0.017. Beating a stale rate is
# knowing what year it is.
BASE_RATE_DAYS = 365


def recent_base_rates(pms: pd.DataFrame, before=None) -> dict[str, dict[str, dict[str, float]]]:
    """``compute_position_base_rates`` over the ``BASE_RATE_DAYS`` before
    ``before`` (with none: up to the newest row of the table)."""
    dates = pd.to_datetime(pms["date"])
    end = pd.Timestamp(before) if before is not None else (dates.max() + pd.Timedelta(1, "D") if len(pms) else None)
    if end is None or end is pd.NaT:
        return compute_position_base_rates(pms)
    window = pms[((dates < end) & (dates >= end - pd.Timedelta(BASE_RATE_DAYS, "D"))).to_numpy()]
    return compute_position_base_rates(window)


_AS_OF_CACHE: dict = {}
_AS_OF_CACHE_MAX = 16


def _base_rates_as_of(pms: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """The position base rates of the year of rows dated BEFORE ``as_of``.

    A played match is graded on the page against its own result: the base
    rates it is handed may not hold that match or anything after it. One build
    per day asked for, per frame object.
    """
    key = pd.Timestamp(as_of)
    held = _AS_OF_CACHE.get(key)
    if held is not None and held[0]() is pms:
        return held[1]
    built = (weakref.ref(pms), recent_base_rates(pms, key))
    while len(_AS_OF_CACHE) >= _AS_OF_CACHE_MAX:
        _AS_OF_CACHE.pop(next(iter(_AS_OF_CACHE)))
    _AS_OF_CACHE[key] = built
    return built[1]


def played_fixture_rows(pms: pd.DataFrame, home: str, away: str, date) -> pd.DataFrame:
    """The record's player rows of ONE fixture, by its sides and its own day
    (a kickoff near midnight can be filed a calendar day apart in two feeds);
    empty when the record does not hold it. The date is asked because the same
    pairing is played every season, at both grounds."""
    try:
        day = pd.Timestamp(str(date)[:10])
    except (TypeError, ValueError):
        return pms.iloc[0:0]
    if day is pd.NaT:
        return pms.iloc[0:0]
    near = (pms["date"] - day).abs() <= pd.Timedelta(1, "D")
    home_side = (pms["team"] == home) & (pms["opponent"] == away) & (pms["is_home"] == True)  # noqa: E712
    away_side = (pms["team"] == away) & (pms["opponent"] == home) & (pms["is_home"] == False)  # noqa: E712
    return pms[near & (home_side | away_side)]


# =============================================================================
# PREDICTION
# =============================================================================

# what a row says of where its number comes from
SOURCE_MODEL = "model"                  # the fit in use, which the gate file is of
SOURCE_EARLIER_FIT = "model_earlier"    # a played match, priced by the fit before it
SOURCE_SAW_MATCH = "model_after"        # a played match every fit on disk was trained through
SOURCE_BASE = "position_base"


def _player_market_probs(
    lam_by_col: dict[str, float] | None,
    proj_minutes: float,
    position: str | None,
    base_rates: dict[str, dict[str, dict[str, float]]],
    role: str = STARTER,
    source: str = SOURCE_MODEL,
    thin: bool = False,
    alpha_by_col: dict[str, float] | None = None,
) -> dict[str, dict]:
    """Every market's probability for one man in one role.

    ``lam_by_col``: the model's expected count of each column for him in this
    role; the probability is its tail (``_count_tail``) at the dispersion the
    fit measured for that count and role (``alpha_by_col``; none = Poisson).
    A column the model gave nothing
    for (he has no line on file, no model is on disk, or the role has no fit
    for the stat) is the base rate of his position in that role (of everybody
    in that role when the position is unknown), and says so.
    """
    markets: dict[str, dict] = {}
    proj_minutes = float(max(0.0, min(98.0, proj_minutes)))
    role_rates = (base_rates or {}).get(role) or {}
    for key, cfg in TARGETS.items():
        col, line, label = cfg["col"], cfg["line"], cfg["label"]
        k = line + 1
        lam = (lam_by_col or {}).get(col)
        split = None
        if lam is not None and lam == lam:
            lam = float(lam)
            prob = _count_tail(lam, k, float((alpha_by_col or {}).get(col) or 0.0))
            src = source
            split = _interval_split(lam, k, proj_minutes, role == STARTER, _get_half_shares().get(col, 0.5))
        else:
            lam = None
            pos_rate = role_rates.get(key, {}).get(str(position))
            if pos_rate is None:
                pos_rate = role_rates.get(key, {}).get("_overall", 0.0)
            prob = float(pos_rate)
            src = SOURCE_BASE
        prob = max(0.0, min(0.99, prob))
        markets[key] = {
            "label": label,
            "prob": round(prob, 4),
            "odds_implied": round(1.0 / max(prob, 0.01), 2),
            "source": src,
            # a man with a short record: scored apart, so his tier is his own kind's
            "thin": bool(thin) if lam is not None else False,
            "expected": round(lam, 3) if lam is not None else None,   # expected count, feeds contribution %
            "split": split,                                             # None on the position-base fallback
        }
    return markets


def predict_player_markets(
    *,
    player_name: str,
    player_id: int | None,
    team: str,
    opponent: str,
    position: str | None,
    is_home: bool,
    is_starter: bool = True,
    base_rates: dict | None = None,
    priced: dict | None = None,
) -> dict:
    """All floor markets for one man in a fixture, GIVEN his role.

    ``priced``: what the model said of him in this role (``_model_prices``):
    ``lam`` {column: expected count}, ``prior_n`` (his matches of 60+ minutes
    on file), ``start_minutes`` (his mean minutes when starting), ``source``.
    None or empty: the base rate of his position.

    The minutes are the engine's own (``_projected_minutes``): a caller cannot
    pass any. They place the expected count in the two halves; the count
    itself is the model's for the role.
    """
    role = STARTER if is_starter else SUB
    priced = priced or {}
    prior_n = int(priced.get("prior_n") or 0)
    proj_minutes = _projected_minutes(role, priced.get("start_minutes"))
    markets = _player_market_probs(priced.get("lam"), proj_minutes, position, base_rates or {}, role=role,
                                   alpha_by_col=priced.get("alpha"),
                                   source=priced.get("source") or SOURCE_MODEL,
                                   thin=prior_n < MIN_PRIOR_MATCHES)
    return {
        "player_name": player_name,
        "player_id": player_id,
        "team": team,
        "opponent": opponent,
        "position": position,
        "is_home": is_home,
        "role": role,
        "proj_minutes": round(float(proj_minutes), 1),
        "prior_matches": prior_n,
        "markets": markets,
    }


def _model_prices(pms: pd.DataFrame, model, source: str, home_team: str, away_team: str,
                  home_lineup: list[dict], away_lineup: list[dict], date, as_of) -> list[dict]:
    """Per listed man (home side first, in the order given): {role: priced},
    what the model says of him as a starter and off the bench. An empty dict
    for a man the model does not price (no line on file)."""
    state = player_model.state_for(pms)
    x = player_model.match_frame(state, home_team, away_team, home_lineup, away_lineup, date=date, as_of=as_of)
    if not len(x):
        return []
    lam = {role: model.expected(x, role) for role in (STARTER, SUB)}
    alpha = {role: {col: model.dispersion(col, role) for col in lam[role]} for role in (STARTER, SUB)}
    is_priced = x["_priced"].to_numpy(dtype=bool)
    prior_n = x["prior_n"].to_numpy(dtype=float)
    start_min = x["start_min_prior"].fillna(x["min_prior"]).to_numpy(dtype=float)
    out: list[dict] = []
    for i in range(len(x)):
        if not is_priced[i]:
            out.append({})
            continue
        minutes = None if start_min[i] != start_min[i] else float(start_min[i])
        out.append({role: {"lam": {col: float(v[i]) for col, v in lam[role].items()}, "alpha": alpha[role],
                           "prior_n": int(prior_n[i]), "start_minutes": minutes, "source": source}
                    for role in (STARTER, SUB)})
    return out


def _mix_start_sub(start: dict, sub: dict, s: float) -> dict:
    """s × start-branch + (1 − s) × sub-branch on every probability and expected
    count, incl. the per-half split; labels and source stay from the start
    branch. Stamps `start_mix` and the role MIXED: the walk-forward scores a
    starter and a substitute, each with his role's model, and nobody has scored
    the blend, so the row may not carry the starter's measured tier."""
    def mix(a, b):
        return round(s * float(a) + (1.0 - s) * float(b), 4) if (a is not None and b is not None) else a
    out = dict(start)
    out["role"] = MIXED
    out["proj_minutes"] = round(s * float(start.get("proj_minutes") or 0.0)
                                + (1.0 - s) * float(sub.get("proj_minutes") or 0.0), 1)
    out["start_mix"] = round(s, 3)
    markets = {}
    for key, m in (start.get("markets") or {}).items():
        n = (sub.get("markets") or {}).get(key)
        mm = dict(m)
        if n:
            mm["prob"] = mix(m.get("prob"), n.get("prob"))
            mm["odds_implied"] = round(1.0 / max(mm["prob"] or 0.0, 0.01), 2)
            mm["expected"] = mix(m.get("expected"), n.get("expected"))
            if isinstance(m.get("split"), dict) and isinstance(n.get("split"), dict):
                sp = dict(m["split"])
                for k in ("1h", "2h", "both", "exp_1h", "exp_2h"):
                    sp[k] = mix(m["split"].get(k), n["split"].get(k))
                mm["split"] = sp
        markets[key] = mm
    out["markets"] = markets
    return out


# A priced match, kept while nothing it was priced from has changed. A page
# asks for the same fixtures at every load (/api/projections: twelve matches,
# about a thousand player-role rows, 1.3 s a request before this). The answer
# is a function of the frame, the base rates, the fit, the league's timing
# shares, the two line-ups, the fixture's day and ``as_of``, and of nothing
# else: no clock and no file is read on the way. The frame is held by identity
# (a new frame, which is what a new player table becomes, empties the memo),
# and so are the three tables: an entry priced from other ones is not handed
# back. A line-up entry is keyed by every field the pricing reads. What comes
# back is a fresh copy each time: a caller writes its grades onto the rows.
_MATCH_MEMO: dict = {"frame": None, "rows": {}}
_MATCH_MEMO_MAX = 64
_LINEUP_FIELDS = ("player_id", "position", "lineup", "xi_status", "start_pct")


def _memo_value(v):
    """A line-up field as part of a key: a NaN is never equal to itself and
    would make every lookup a miss."""
    if isinstance(v, float) and v != v:
        return None
    return v.item() if isinstance(v, np.generic) else v


def _match_memo_key(home_team: str, away_team: str, home_lineup: list[dict], away_lineup: list[dict],
                    as_of, date=None) -> tuple | None:
    def side(lineup):
        return tuple(
            (pl.get("player_name") or pl.get("name", ""), bool(pl.get("is_starter", True)),
             *(_memo_value(pl.get(f)) for f in _LINEUP_FIELDS))
            for pl in lineup)
    try:
        key = (home_team, away_team, side(home_lineup), side(away_lineup),
               None if as_of is None else pd.Timestamp(as_of), None if date is None else str(date)[:10])
        hash(key)
    except (TypeError, ValueError):
        return None      # a line-up nobody can key is priced every time
    return key


def _match_memo_rows(pms: pd.DataFrame) -> dict:
    held = _MATCH_MEMO["frame"]
    if held is None or held() is not pms:
        _MATCH_MEMO["rows"] = {}
        _MATCH_MEMO["frame"] = weakref.ref(pms)
    return _MATCH_MEMO["rows"]


def _match_memo_get(pms: pd.DataFrame, key: tuple | None, priced_from: tuple) -> dict | None:
    if key is None:
        return None
    entry = _match_memo_rows(pms).get(key)
    if entry is None or any(a is not b for a, b in zip(entry["priced_from"], priced_from, strict=True)):
        return None
    return pickle.loads(entry["priced"])  # noqa: S301 - our own bytes, written by this process


def _match_memo_put(pms: pd.DataFrame, key: tuple | None, priced_from: tuple, priced: dict) -> None:
    if key is None:
        return
    rows = _match_memo_rows(pms)
    rows.pop(key, None)
    while len(rows) >= _MATCH_MEMO_MAX:
        rows.pop(next(iter(rows)))
    rows[key] = {"priced_from": priced_from, "priced": pickle.dumps(priced)}


def predict_match_players(
    home_team: str,
    away_team: str,
    home_lineup: list[dict],
    away_lineup: list[dict],
    pms: pd.DataFrame | None = None,
    base_rates: dict | None = None,
    league: str = "serie_a",
    as_of: pd.Timestamp | None = None,
    date=None,
) -> dict:
    """Predict all player floor markets for both teams in a match.

    ``date``: the fixture's day (the days since each man last played are
    counted to it; today with none).

    ``as_of``: price a match that has since been PLAYED the way it was priced
    before kickoff: the record as it stood before that day (each man's rows,
    both clubs' matches, the position base rates) and a fit whose training
    ended before it (``player_model.model_for``). The page that grades a
    prediction against the result must not hand it the result. When every fit
    on disk was trained through the match the rows say so (``model_after``) and
    carry no measured tier.

    Each lineup entry: {"player_name", "player_id", "position", optional
    "is_starter" (default True)}; a predicted entry also carries "lineup":
    "predicted" and its "start_pct".
    """
    if pms is None:
        pms = load_player_data(league)
    if as_of is not None:
        # the caller's base rates are the whole frame's: not for a played match
        base_rates = _base_rates_as_of(pms, as_of)
    elif base_rates is None:
        base_rates = recent_base_rates(pms)
    model, saw_match = player_model.model_for(as_of)
    source = None
    if model is not None:
        in_use = player_model.load_models()[0]
        source = SOURCE_SAW_MATCH if saw_match else (SOURCE_MODEL if model is in_use else SOURCE_EARLIER_FIT)
    # the days since a man was last named are counted to the fixture's day: a call that
    # names none is counted to today, and is not the same call tomorrow
    day = date if date is not None else (as_of if as_of is not None else datetime.now(UTC).date().isoformat())
    memo_key = _match_memo_key(home_team, away_team, home_lineup, away_lineup, as_of, day)
    priced_from = (base_rates, model, source, _get_half_shares())
    kept = _match_memo_get(pms, memo_key, priced_from)
    if kept is not None:
        return kept

    prices: list[dict] = []
    if model is not None:
        prices = _model_prices(pms, model, source, home_team, away_team, home_lineup, away_lineup, day, as_of)

    def _side(lineup, team, opponent, is_home, first):
        out = []
        for i, pl in enumerate(lineup):
            said = prices[first + i] if first + i < len(prices) else {}
            common = dict(
                player_name=pl.get("player_name") or pl.get("name", ""),
                player_id=int(pl["player_id"]) if pl.get("player_id") is not None else -1,
                team=team, opponent=opponent, position=pl.get("position"), is_home=is_home,
                base_rates=base_rates,
            )
            in_eleven = bool(pl.get("is_starter", True))
            pred = predict_player_markets(is_starter=in_eleven, priced=said.get(STARTER if in_eleven else SUB),
                                          **common)
            s_start = pl.get("start_pct")
            if pred and pred.get("markets") and pl.get("lineup") == "predicted" and isinstance(s_start, int | float):
                # A man of a PREDICTED squad is priced as the mixture
                #   P(starts) × P(market | starts) + (1 − P(starts)) × P(market | off the bench)
                # (law of total probability), in the predicted eleven or behind
                # it: a man at 48% on the bench and one at 52% in the eleven are
                # nearly the same bet. P(starts) is the line-up predictor's own
                # number, measured walk-forward on the record
                # (scripts/prediction/lineup_predictor.validate: what it calls 90%
                # starts 91%); it writes none when its gate has not passed, and
                # the man is then priced by where he is listed, like the last
                # eleven.
                s_start = max(0.0, min(1.0, float(s_start) / 100.0))
                if 0.0 < s_start < 1.0:
                    other = predict_player_markets(is_starter=not in_eleven,
                                                   priced=said.get(SUB if in_eleven else STARTER), **common)
                    if other and other.get("markets"):
                        starts, comes_on = (pred, other) if in_eleven else (other, pred)
                        pred = _mix_start_sub(starts, comes_on, s_start)
            if pred and pred.get("markets"):
                pred["lineup"] = pl.get("lineup")
                pred["xi_status"] = pl.get("xi_status")
                pred["start_pct"] = pl.get("start_pct")
                pred["start_prob"] = pred.get("start_mix")   # the P(starts) the price was mixed at
                out.append(pred)
        # contribution %: this player's expected count over the side's total,
        # per stat column (shots, fouls, …). A position-base fallback has no
        # expected count and gets None.
        for col in _RATE_COLS:
            keys = [k for k, t in TARGETS.items() if t["col"] == col]
            tot = sum((pl["markets"][keys[0]].get("expected") or 0.0) for pl in out) if keys else 0.0
            for pl in out:
                e = pl["markets"][keys[0]].get("expected") if keys else None
                share = round(100.0 * e / tot, 1) if (e is not None and tot > 0) else None
                for k in keys:
                    pl["markets"][k]["contribution_pct"] = share
        return out

    priced = {
        "home_team": home_team,
        "away_team": away_team,
        "home_players": _side(home_lineup, home_team, away_team, True, 0),
        "away_players": _side(away_lineup, away_team, home_team, False, len(home_lineup)),
    }
    _match_memo_put(pms, memo_key, priced_from, priced)
    return priced


# =============================================================================
# THE FIT AND ITS GATE: walk-forward, every market against the base rate of the
# man's position. `python -m scripts.betting.player_predictions train`
# =============================================================================

_FLOORS_DIR = DATA_DIR / "models" / "player_floors"
_BACKTEST_PATH = _FLOORS_DIR / "backtest.json"
_HALVES_BACKTEST_PATH = _FLOORS_DIR / "halves_backtest.json"
_OOF_PATH = _FLOORS_DIR / "oof.parquet"
_FLOOR_SKILL_GATE = 0.02     # the bar every measured market in this repo clears
_FLOOR_Z_GATE = 2.5          # paired, the match as the unit
_FLOOR_N_GATE = 200          # of both outcomes
_HALVES_MARKETS = ("shots_o05", "shots_o15", "sot_o05")
_HALVES_SKILL_GATE = 0.02
_HALVES_N_GATE = 200


class PlayerModelUnfit(RuntimeError):
    """A final fit that is not a model (too few trees, one number for every
    man). Nothing is written: the fit on disk stays in use."""


def _walk_forward_seasons(feat: pd.DataFrame, n: int = 4) -> tuple[str, ...]:
    """The last ``n`` seasons of the frame that have a season before them to fit
    on. Read from the data: a season literal here stopped at 2025-26."""
    seasons = sorted(str(s) for s in feat["season"].dropna().unique())
    return tuple(seasons[1:][-n:])


def _clustered_z(diff: np.ndarray, clusters: np.ndarray) -> float | None:
    """z of a mean per-row difference with the match as the unit: the starters
    of one match share its game state, so their rows are not independent."""
    per = pd.Series(diff).groupby(pd.Series(clusters).to_numpy()).sum()
    if len(per) < 2:
        return None
    sd = float(per.std(ddof=1))
    return float(per.mean() / (sd / math.sqrt(len(per)))) if sd > 0 else None


def _score_market(a: dict[str, list]) -> dict:
    y, pr = np.asarray(a["y"]), np.asarray(a["p"])
    pb, pp_ = np.asarray(a["pb"]), np.asarray(a["pp"])
    brier = float(np.mean((pr - y) ** 2))
    b_base, b_pos = float(np.mean((pb - y) ** 2)), float(np.mean((pp_ - y) ** 2))
    n_ev = int(y.sum())
    skill_pos = float(1 - brier / b_pos) if b_pos > 0 else 0.0
    z = _clustered_z((pp_ - y) ** 2 - (pr - y) ** 2, np.asarray(a["m"]))
    return {
        "n": int(len(y)), "n_events": n_ev, "base_rate": round(float(y.mean()), 4),
        "mean_prob": round(float(pr.mean()), 4),
        "brier": round(brier, 5), "brier_base": round(b_base, 5), "brier_position": round(b_pos, 5),
        "skill_vs_base": round(float(1 - brier / b_base) if b_base > 0 else 0.0, 4),
        "skill_vs_position": round(skill_pos, 4),
        "z_vs_position": round(z, 2) if z is not None else None,
        "passed": bool(skill_pos >= _FLOOR_SKILL_GATE and z is not None and z >= _FLOOR_Z_GATE
                       and min(n_ev, len(y) - n_ev) >= _FLOOR_N_GATE),
    }


def score_markets(frame: pd.DataFrame, oof: pd.DataFrame, test_seasons: tuple[str, ...],
                  min_test_rows: int = 200) -> dict:
    """Walk-forward score of every market in each role, from out-of-fold
    expected counts (``player_model.walk_forward``: each test season predicted
    by models fitted on the seasons before it).

    The rows are that season's appearances in the role, each at the probability
    the page would have served: the tail of the model's expected count, at the
    dispersion measured on the test seasons BEFORE it (``dispersions``).
    Starters and substitutes are scored apart, because they are priced apart,
    and so are men with a THIN history (fewer than ``MIN_PRIOR_MATCHES`` matches
    of 60 minutes on file before the row): a debutant's number is the model's
    too, and its tier must be the one measured on debutants. Brier against

      * ``brier_base``      the hit rate in that role over the year before the
        season (``recent_base_rates``), and
      * ``brier_position``  the same by position: what a reader who knows only
        "a forward starts" would say. The gate is on this one. Beating the
        all-positions rate is free (forwards shoot more than centre-backs), and
        so is beating the rate of twenty seasons (rates drift).

    A market passes with skill >= ``_FLOOR_SKILL_GATE`` against the position
    rate, a paired z >= ``_FLOOR_Z_GATE`` with the match as the unit, and
    >= ``_FLOOR_N_GATE`` of both outcomes.
    """
    season = frame["season"].astype(str)
    acc: dict[str, dict[str, dict[str, dict[str, list]]]] = {
        which: {role: {k: {"y": [], "p": [], "pb": [], "pp": [], "m": []} for k in TARGETS}
                for role in (STARTER, SUB)}
        for which in ("full", "thin")}
    used: list[str] = []
    used_alpha: dict[str, dict[str, float]] = {}
    for ts in test_seasons:
        train = frame[season < ts]
        test = frame[season == ts]
        if not len(train) or not len(test):
            continue
        rates = recent_base_rates(train, test["date"].min())
        # how wide the tail is, from the test seasons already scored (none before the first: a Poisson)
        alphas = dispersions(frame, oof, season < ts)
        used_alpha[ts] = alphas
        season_used = False
        for role in (STARTER, SUB):
            in_role = player_model.role_rows(test, role)
            for key, cfg in TARGETS.items():
                col, k = cfg["col"], cfg["line"] + 1
                lam = oof.loc[test.index, f"lam_{col}"] if f"lam_{col}" in oof.columns else None
                if lam is None:
                    continue
                rows = test[(in_role & test[col].notna() & lam.notna()).to_numpy()]
                if len(rows) < min_test_rows:
                    continue
                season_used = True
                role_rates = rates[role][key]
                overall = role_rates["_overall"]
                y = (rows[col] >= k).astype(float).to_numpy()
                prob = np.clip(_count_tails(lam.loc[rows.index].to_numpy(dtype=float), k,
                                            alphas.get(f"{col}/{role}", 0.0)), 0.0, 0.99)
                pos = np.array([float(role_rates.get(str(pos), overall)) for pos in rows["position"]])
                thin = (rows["prior_n"] < MIN_PRIOR_MATCHES).to_numpy()
                match = rows["match_id"].to_numpy()
                for which, mask in (("full", ~thin), ("thin", thin)):
                    a = acc[which][role][key]
                    a["y"].extend(y[mask].tolist())
                    a["p"].extend(prob[mask].tolist())
                    a["pb"].extend([overall] * int(mask.sum()))
                    a["pp"].extend(pos[mask].tolist())
                    a["m"].extend(match[mask].tolist())
        if season_used:
            used.append(ts)

    def scored(which: str) -> dict:
        return {role: {key: {"label": TARGETS[key]["label"], **_score_market(a)}
                       for key, a in acc[which][role].items() if a["y"]}
                for role in (STARTER, SUB)}

    def gate(markets: dict) -> dict:
        return {role: {k: {"passed": v["passed"], "skill": v["skill_vs_position"]} for k, v in by.items()}
                for role, by in markets.items()}

    markets, thin_markets = scored("full"), scored("thin")
    return {
        "generated_at": datetime.now(UTC).isoformat(), "test_seasons": used,
        "rows": ("appearances in the role, at the tail of the model's out-of-fold expected count (a negative "
                 "binomial at the dispersion of the test seasons before the row's, a Poisson in the first); "
                 f"'thin' = fewer than {MIN_PRIOR_MATCHES} matches of 60 minutes on file before the row"),
        "dispersion_by_season": {ts: used_alpha[ts] for ts in used},
        "gate_rule": {"skill_vs_position": _FLOOR_SKILL_GATE, "min_z": _FLOOR_Z_GATE,
                      "min_of_both_outcomes": _FLOOR_N_GATE},
        "markets": markets, "thin_markets": thin_markets,
        "gate": gate(markets), "gate_thin": gate(thin_markets),
    }


def score_halves(frame: pd.DataFrame, oof: pd.DataFrame, test_seasons: tuple[str, ...],
                 shots: pd.DataFrame | None = None, shares: dict[str, float] | None = None,
                 min_test_rows: int = 50) -> dict:
    """Walk-forward Brier of P(≥k in the 1st half) / P(≥k in the 2nd half) /
    P(≥1 in both) against the rate of the man's POSITION among the starters of
    the seasons before the test season. The expected count is the model's
    out-of-fold one, placed in the halves by the minutes a starter is projected
    at (``_row_minutes``: what the page would have served) and the league's
    timing share; starters only. Ground truth: shots per half from
    all_shots_with_xg (the record's match id, a string there and an int in the
    player table). A match the shot table does not cover is not a match where
    nobody shot: its rows are left out."""
    sh = shots if shots is not None else pd.read_parquet(_SHOTS_PATH, columns=["match_id", "player_id", "time", "shot_type"])
    sh = sh.copy()
    sh["match_id"] = pd.to_numeric(sh["match_id"], errors="coerce").astype("Int64")
    first, on = sh["time"] <= 45, sh["shot_type"].isin(["goal", "save"])
    sh = sh.assign(s1=first.astype(int), s2=(~first).astype(int), o1=(on & first).astype(int), o2=(on & ~first).astype(int))
    per = sh.groupby(["match_id", "player_id"])[["s1", "s2", "o1", "o2"]].sum().reset_index()
    lam_cols = [c for c in oof.columns if c.startswith("lam_")]
    rows = pd.concat([frame, oof[lam_cols]], axis=1)
    rows = rows[rows["is_starter"] == True].copy()  # noqa: E712
    rows = rows[rows["match_id"].isin(set(per["match_id"].dropna().astype(int)))]
    rows["_minutes"] = _row_minutes(rows, STARTER)
    rows["season"] = rows["season"].astype(str)
    rows = rows.merge(per, on=["match_id", "player_id"], how="left").fillna({"s1": 0, "s2": 0, "o1": 0, "o2": 0})
    given_shares = shares
    match_season = rows.drop_duplicates("match_id").set_index("match_id")["season"]
    shot_season = sh["match_id"].map(match_season)
    used_shares: dict[str, float] = {}
    out: dict = {}
    for mk in _HALVES_MARKETS:
        col, k = TARGETS[mk]["col"], TARGETS[mk]["line"] + 1
        if f"lam_{col}" not in rows.columns:
            continue
        a1, a2 = ("s1", "s2") if col == "total_shots" else ("o1", "o2")
        acc: dict[str, dict[str, list]] = {h: {"y": [], "p": [], "pb": []} for h in ("1h", "2h", "both")}
        for ts in test_seasons:
            train = rows[rows["season"] < ts]
            test = rows[(rows["season"] == ts) & rows[f"lam_{col}"].notna()]
            if len(test) < min_test_rows or not len(train):
                continue
            truth = {"1h": test[a1] >= k, "2h": test[a2] >= k, "both": (test[a1] >= 1) & (test[a2] >= 1)}
            # the base rate is the year before the season's (rates drift), the timing share the
            # shots of the seasons before it: nothing of the season scored is in either
            start = pd.to_datetime(test["date"]).min()
            recent = train[(pd.to_datetime(train["date"]) >= start - pd.Timedelta(BASE_RATE_DAYS, "D")).to_numpy()]
            seen = {"1h": recent[a1] >= k, "2h": recent[a2] >= k, "both": (recent[a1] >= 1) & (recent[a2] >= 1)}
            if given_shares is not None:
                share = given_shares.get(col, 0.5)
            else:
                earlier = sh[(shot_season < ts).to_numpy()]
                if col == "shots_on_target":
                    earlier = earlier[earlier["shot_type"].isin(["goal", "save"])]
                share = float((earlier["time"] <= 45).mean()) if len(earlier) else 0.5
            used_shares[col] = share
            splits = [_interval_split(lam, k, mins, True, share)
                      for lam, mins in zip(test[f"lam_{col}"].astype(float), test["_minutes"].astype(float), strict=True)]
            for h, a in acc.items():
                if splits[0][h] is None:      # 'both' exists only on the ≥1 lines
                    continue
                by_pos = seen[h].groupby(recent["position"]).mean().to_dict()
                overall = float(seen[h].mean())
                a["y"].extend(truth[h].astype(float).tolist())
                a["p"].extend(s[h] for s in splits)
                a["pb"].extend(float(by_pos.get(pos, overall)) for pos in test["position"])
        for h, a in acc.items():
            if not a["y"]:
                continue
            y, ph, pb = np.asarray(a["y"]), np.asarray(a["p"]), np.asarray(a["pb"])
            brier, bb = float(np.mean((ph - y) ** 2)), float(np.mean((pb - y) ** 2))
            skill = float(1 - brier / bb) if bb > 0 else 0.0
            n_ev = int(y.sum())
            out[f"{mk}:{h}"] = {"n": int(len(y)), "n_events": n_ev, "base_rate": round(float(y.mean()), 4),
                                "brier": round(brier, 5), "brier_position": round(bb, 5), "skill": round(skill, 4),
                                "passed": bool(skill >= _HALVES_SKILL_GATE and min(n_ev, len(y) - n_ev) >= _HALVES_N_GATE)}
    # market-level gate (what the page reads): every served half passes
    gate = {mk: {"passed": all(out.get(f"{mk}:{h}", {}).get("passed") for h in ("1h", "2h")),
                 "skill": min(out.get(f"{mk}:{h}", {}).get("skill", 0.0) for h in ("1h", "2h"))}
            for mk in _HALVES_MARKETS if f"{mk}:1h" in out}
    return {"generated_at": datetime.now(UTC).isoformat(), "test_seasons": list(test_seasons),
            "half_shares": {c: round(v, 4) for c, v in used_shares.items()},
            "per_half": out, "gate": gate}


def _check_fit(models: dict, frame: pd.DataFrame, features: list[str]) -> None:
    """A final fit must be a model: trees, and a number that differs between men."""
    sample = frame[features].tail(2000)
    for (stat, role), booster in models.items():
        trees = int(booster.num_trees())
        spread = float(np.std(player_model.predict_one(booster, sample))) if len(sample) else 0.0
        if trees < player_model.MIN_TREES or not spread > 0:
            raise PlayerModelUnfit(f"the {role} model of {stat} has {trees} trees and a spread of {spread:.6f}")


def train(league: str = "serie_a", pms: pd.DataFrame | None = None, test_seasons: tuple[str, ...] | None = None,
          write: bool = True, rounds: int | None = None, min_test_rows: int = 200,
          shots: pd.DataFrame | None = None, shares: dict[str, float] | None = None) -> dict:
    """The player model, measured and fitted: the weekly job's step and the
    command line's.

    1. Walk forward: each of the last seasons predicted by models fitted on the
       seasons before it; every market scored in each role (``score_markets``)
       and per half (``score_halves``) on those out-of-fold numbers.
    2. Fit the models that are served, on every row.
    3. Write the fit (``player_model.save_models``), then the two gate files
       naming it and the out-of-fold numbers. A page reads a tier only from a
       gate that names the fit in use (``floors_gates``).

    What is measured is the procedure (these inputs, these settings, fitted on
    what came before); the fit that is served is that procedure on every row.
    A final fit that is not a model raises ``PlayerModelUnfit`` and nothing is
    written.
    """
    if pms is None:
        pms = load_player_data(league)
    state = player_model.build_state(pms)
    frame = player_model.training_frame(state)
    features = player_model.usable_features(frame)
    stats = tuple(_RATE_COLS)
    if test_seasons is None:
        test_seasons = _walk_forward_seasons(frame)
    oof = player_model.walk_forward(frame, tuple(test_seasons), stats, features, rounds)
    backtest = {"league": league, **score_markets(frame, oof, tuple(test_seasons), min_test_rows)}
    try:
        halves = score_halves(frame, oof, tuple(test_seasons), shots=shots, shares=shares)
    except (OSError, KeyError, ValueError) as e:
        # no shot table: the per-half split is served unmeasured (tier C)
        log.warning("per-half split not scored: %s", e)
        halves = {"generated_at": datetime.now(UTC).isoformat(), "test_seasons": list(test_seasons),
                  "per_half": {}, "gate": {}, "error": str(e)}
    models = player_model.fit_models(frame, stats, features, rounds)
    if not models:
        raise PlayerModelUnfit("no stat had enough rows in any role to fit a model")
    _check_fit(models, frame, features)
    trained_at = datetime.now(UTC).isoformat()
    # the served tail: the dispersion of every scored row (the walk-forward used, for each
    # season, the same measure on the seasons before it)
    dispersion = dispersions(frame, oof)
    backtest["dispersion"] = dispersion
    meta = {
        "trained_at": trained_at,
        "dispersion": dispersion,
        "trained_through": pd.Timestamp(frame["date"].max()).strftime("%Y-%m-%d"),
        "feature_version": player_model.FEATURE_VERSION,
        "features": features,
        "rows": {f"{stat}/{role}": int(player_model.role_rows(frame, role, stat).sum()) for stat, role in models},
        "rounds": int(rounds or player_model.ROUNDS),
        "league": league,
    }
    stamp = {"trained_at": trained_at, "trained_through": meta["trained_through"]}
    backtest["model"] = stamp
    halves["model"] = stamp
    if write:
        entry = player_model.save_models(models, meta)
        stamp["folder"] = entry["folder"]
        _FLOORS_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_json(_BACKTEST_PATH, backtest, indent=2)
        atomic_write_json(_HALVES_BACKTEST_PATH, halves, indent=2)
        _write_oof(frame, oof, stats, trained_at)
    return {"backtest": backtest, "halves": halves, "model": meta}


def _write_oof(frame: pd.DataFrame, oof: pd.DataFrame, stats: tuple[str, ...], trained_at: str) -> None:
    """The out-of-fold expected counts beside what happened, for whoever asks
    why a forecast missed (one row per scored appearance)."""
    scored = oof["fold"].notna().to_numpy()
    keep = ["match_id", "player_id", "player_name", "team", "opponent", "date", "season", "position",
            "role", "minutes", "prior_n", *stats]
    out = pd.concat([frame.loc[scored, keep], oof.loc[scored]], axis=1)
    out["trained_at"] = trained_at
    tmp = unique_tmp_path(_OOF_PATH)
    out.to_parquet(tmp, index=False)
    tmp.replace(_OOF_PATH)


def floors_gates() -> tuple[dict, dict]:
    """(market gate, per-half gate) of the fit IN USE, as the pages read them:
    ``{role: {market: {passed, skill}}, "thin": {role: {...}}}`` and
    ``{market: {passed, skill}}``. Empty when a gate file is missing,
    unreadable, or names another fit than the one the pointer holds: a gate is
    of the fit it was measured with, and a number with no gate is tier C."""
    stamp = (player_model.read_pointer().get("current") or {}).get("trained_at")

    def of(path: Path) -> dict:
        try:
            held = json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(held, dict) or not stamp or (held.get("model") or {}).get("trained_at") != stamp:
            return {}
        return held

    full, halves = of(_BACKTEST_PATH), of(_HALVES_BACKTEST_PATH)
    gate = dict(full.get("gate") or {})
    if gate:
        gate["thin"] = full.get("gate_thin") or {}
    return gate, (halves.get("gate") or {})


MODEL_MAX_AGE_DAYS = 14  # the weekly job fits it every Monday; two missed Mondays is a job not running


def model_state(now: datetime | None = None) -> dict:
    """Is there a player model in use, and is the gate on file its own?
    ``status``: ok / no_model / other_inputs / unreadable / no_gate / stale,
    with ``detail`` in words. The health report's question and the command
    line's; the pages ask ``floors_gates`` and ``player_model.model_for``,
    which fall to the position's base rate and tier C by themselves."""
    fit = "fit it: python -m scripts.betting.player_predictions train"
    entry = player_model.read_pointer().get("current")
    if not isinstance(entry, dict):
        return {"status": "no_model",
                "detail": f"no player model on file: every player row is his position's base rate; {fit}"}
    if entry.get("feature_version") != player_model.FEATURE_VERSION:
        return {"status": "other_inputs",
                "detail": f"the player model on file was fitted on other inputs (version {entry.get('feature_version')}, "
                          f"the code builds {player_model.FEATURE_VERSION}): every player row is his position's base rate; {fit}"}
    if player_model.load_models()[0] is None:
        return {"status": "unreadable",
                "detail": f"the player model on file ({entry.get('folder')}) cannot be loaded: every player row is "
                          f"his position's base rate; {fit}"}
    gate, _ = floors_gates()
    through = entry.get("trained_through")
    if not gate:
        return {"status": "no_gate", "trained_through": through,
                "detail": f"the gate on file is not of the player model in use (fitted through {through}): "
                          f"every player row is shown unmeasured; {fit}"}
    said = ", ".join(
        f"{sum(1 for g in gate.get(role, {}).values() if g.get('passed'))} of {len(gate.get(role, {}))} markets pass "
        f"for a {word}" for role, word in ((STARTER, "starter"), (SUB, "substitute")))
    state = {"status": "ok", "trained_through": through, "trained_at": entry.get("trained_at"),
             "detail": f"{said}; fitted through {through}"}
    try:
        trained = datetime.fromisoformat(str(entry.get("trained_at")))
    except ValueError:
        return state
    if trained.tzinfo is None:
        trained = trained.replace(tzinfo=UTC)
    age = ((now or datetime.now(UTC)) - trained).total_seconds() / 86400
    state["age_days"] = round(age, 1)
    if age > MODEL_MAX_AGE_DAYS:
        return {**state, "status": "stale",
                "detail": f"{state['detail']}, {age:.0f} days ago: the weekly job has not fitted it again"}
    return state


# =============================================================================
# FIXTURE PRICING HELPERS (moved from web/app.py 2026-09-05)
# =============================================================================
_PLAYER_ENGINE_CACHE: dict = {"pms": None, "base_rates": None, "mtime": 0.0}
_PMS_PATH = DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet"
_LINEUP_PREDICTIONS = DATA_DIR / "upcoming" / "lineup_predictions.json"
_CONFIRMED_LINEUPS = DATA_DIR / "upcoming" / "confirmed_lineups.json"
MIN_CONFIRMED_XI = 7  # a confirmed side with fewer names is a partial parse, not an XI


def player_engine():
    """Cached (player table, base rates). Re-read only when the parquet
    changes; the model's state of the table is built once per table
    (``player_model.state_for``, about 2 s), never per request."""
    try:
        mtime = _PMS_PATH.stat().st_mtime
    except OSError:
        return None, None
    if _PLAYER_ENGINE_CACHE["pms"] is None or _PLAYER_ENGINE_CACHE["mtime"] != mtime:
        pms = load_player_data("serie_a")
        _PLAYER_ENGINE_CACHE["pms"] = pms
        _PLAYER_ENGINE_CACHE["base_rates"] = recent_base_rates(pms)
        _PLAYER_ENGINE_CACHE["mtime"] = mtime
    return _PLAYER_ENGINE_CACHE["pms"], _PLAYER_ENGINE_CACHE["base_rates"]


def lineup_entries(side_lineup: dict) -> list:
    """Flatten a lineup_predictions side into [{player_name, player_id, position,
    is_starter, lineup, xi_status, start_pct}]. No minutes: the engine projects
    its own (see predict_player_markets)."""
    out = []
    for grp, starter in (("predicted_xi", True), ("bench", False)):
        for p in side_lineup.get(grp, []) or []:
            # None when the predictor's gate has not passed: listed, nothing claimed
            start_pct = float(p["start_pct"]) if isinstance(p.get("start_pct"), int | float) else None
            out.append({
                "player_name": p.get("name") or p.get("player_name", ""),
                "player_id": p.get("player_id"),
                "position": p.get("position"),
                "is_starter": starter,
                # the basis of the row: a PREDICTED XI, with the predictor's own
                # status/start% so a consumer can say "expected, not official"
                "lineup": "predicted",
                "xi_status": p.get("status"),
                "start_pct": start_pct,
            })
    return out


def _fold_name(name: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", str(name)) if not unicodedata.combining(c)).lower().strip()


def confirmed_entries(names: list, bench: list, pms) -> list:
    """Entries from an OFFICIAL team sheet (confirmed_lineups.json): starters and
    bench by name, id/position resolved from pms when the name is known there.
    A player not on the sheet gets no row at all — Pašalić was priced from a
    predicted XI while not in the squad (2026-09-05)."""
    latest = pms.sort_values("date").groupby("player_name").tail(1).set_index("player_name") if pms is not None else None
    by_fold = {_fold_name(n): n for n in latest.index} if latest is not None else {}
    out = []
    for grp, starter in ((names, True), (bench, False)):
        for name in grp or []:
            # ESPN/football-data spell without diacritics (Pasalic, Kolasinac,
            # Samardzic); pms carries the Sofascore spelling. Fold both.
            known = by_fold.get(_fold_name(name))
            row = latest.loc[known] if known is not None else None
            out.append({
                "player_name": known or name,
                "player_id": int(row["player_id"]) if row is not None else None,
                # a name the record does not know has no position: he is priced
                # at the base rate of everybody in his role, not as a midfielder
                "position": str(row["position"]) if row is not None and pd.notna(row["position"]) else None,
                "is_starter": starter,
                "lineup": "confirmed",
                "xi_status": "confirmed",
                "start_pct": 100.0 if starter else 0.0,
            })
    return out


def recent_xi(pms, team: str) -> list:
    """Fallback likely-XI: the eleven the team started its most recent match
    with (names and ids straight from the record, so they resolve)."""
    tdf = pms[pms["team"] == team]
    if not len(tdf):
        return []
    last_date = tdf["date"].max()
    last = tdf[(tdf["date"] == last_date) & (tdf["is_starter"] == True)]  # noqa: E712
    return [{
        "player_name": r["player_name"], "player_id": r["player_id"],
        "position": r["position"] if pd.notna(r["position"]) else None, "is_starter": True,
        "lineup": "recent", "xi_status": None, "start_pct": None,
    } for _, r in last.iterrows()]


def match_player_floors(match_key: str, home: str, away: str, league: str = "serie_a", date=None):
    """Player floor markets for one fixture, or None when there is no engine
    (parquet missing) or no XI to price. The OFFICIAL sheet from
    confirmed_lineups.json when it holds this match, else the predicted XI from
    lineup_predictions, else the most recent starters. Every row says which
    (`lineup`). Serie A only: the priors are Serie A.

    ``date``: the fixture's day. A match stays in predictions.json for hours
    after the settlement run has put it in the record; priced then with no
    cut-off, every player's rate had the match on the page in it."""
    if league != "serie_a":
        return None
    pms, base_rates = player_engine()
    if pms is None:
        return None
    try:
        confirmed = (json.loads(_CONFIRMED_LINEUPS.read_text()).get("matches") or {}).get(match_key)
    except (OSError, ValueError, AttributeError):
        confirmed = None
    try:
        lineups = json.loads(_LINEUP_PREDICTIONS.read_text())
    except (OSError, ValueError):
        lineups = {}
    lp = (lineups.get("matches", {}) if isinstance(lineups, dict) else {}).get(match_key)
    if confirmed and len(confirmed.get("home_lineup") or []) >= MIN_CONFIRMED_XI \
            and len(confirmed.get("away_lineup") or []) >= MIN_CONFIRMED_XI:
        home_xi = confirmed_entries(confirmed.get("home_lineup"), confirmed.get("home_bench"), pms)
        away_xi = confirmed_entries(confirmed.get("away_lineup"), confirmed.get("away_bench"), pms)
    elif lp:
        # a club the predictor says nothing for yet (two unplayed matches before
        # this one, or no match in the record) is priced on its last eleven
        home_xi = lineup_entries(lp.get("home_lineup") or {}) or recent_xi(pms, home)
        away_xi = lineup_entries(lp.get("away_lineup") or {}) or recent_xi(pms, away)
    else:
        home_xi = recent_xi(pms, home)
        away_xi = recent_xi(pms, away)
    if not home_xi and not away_xi:
        return None
    played = played_fixture_rows(pms, home, away, date) if date else pms.iloc[0:0]
    return predict_match_players(home, away, home_xi, away_xi, pms=pms,
                                 base_rates=base_rates, league=league,
                                 as_of=played["date"].min() if len(played) else None, date=date)

def _print_backtest(backtest: dict, halves: dict) -> None:
    print("test seasons:", ", ".join(backtest.get("test_seasons") or []), "| fit:", (backtest.get("model") or {}).get("trained_at"))
    for title, table in (("", backtest.get("markets") or {}), (" (thin history)", backtest.get("thin_markets") or {})):
        for role, by in table.items():
            print(f"{role.upper()}{title}")
            for v in by.values():
                print(f"  {v['label']:26s} n={v['n']:6d} base={v['base_rate']:.3f} said={v['mean_prob']:.3f} "
                      f"brier={v['brier']:.4f} position={v['brier_position']:.4f} "
                      f"skill={v['skill_vs_position']:+.4f} z={v['z_vs_position']} {'PASS' if v['passed'] else '-'}")
    for k, v in (halves.get("per_half") or {}).items():
        print(f"{k:16s} n={v['n']:6d} base={v['base_rate']:.3f} brier={v['brier']:.4f} "
              f"position={v['brier_position']:.4f} skill={v['skill']:+.4f} {'PASS' if v['passed'] else '-'}")


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "status"
    league = sys.argv[2] if len(sys.argv) > 2 else "serie_a"

    if mode == "train":
        res = train(league)
        _print_backtest(res["backtest"], res["halves"])
    elif mode == "status":
        try:
            _print_backtest(json.loads(_BACKTEST_PATH.read_text()), json.loads(_HALVES_BACKTEST_PATH.read_text()))
        except (OSError, ValueError) as e:
            print(f"no gate file to read ({e}); run: python -m scripts.betting.player_predictions train")
        state = model_state()
        print(f"{state['status']}: {state['detail']}")
    else:
        print("usage: python -m scripts.betting.player_predictions [train|status] [league]")
        sys.exit(2)
