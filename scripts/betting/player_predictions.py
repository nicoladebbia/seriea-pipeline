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

**A market with no column in the record is not in the table.** Tackles,
completed passes, duels won and interceptions were ten more markets until
2026-12-05: the ESPN roster does not count them, the Sofascore table that did
is gone, and the first missing column raised ``KeyError: 'accurate_passes'``
inside ``build_player_features``, which took every market down with it (no
player row on any page from the rebuild on). They are deleted with the
negative-binomial tail and the possession adjustment that only passes used.
``tests/test_player_floors.py`` holds the table to the record's schema.

Method: the player's own per-90 rate, an expanding mean over his PRIOR matches
of 60+ minutes (the current match is never in it), times his projected
minutes, through a Poisson tail to P(count >= k). A player with fewer than
``MIN_PRIOR_MATCHES`` such matches gets his position's base rate instead.

How good each market is, is read from a file, never from this docstring:
``validate()`` walks forward season by season (calibration and base rates
fitted on earlier seasons only), scores the served probability of every
starter against the base rate of his POSITION, and writes
``data/models/player_floors/backtest.json``. ``web/match_markets.py`` reads the
tier of a player row from that file at request time; no file, no tier above C.

Output contract (``predict_match_players``):
  {home_team, away_team,
   home_players: [{player_name, player_id, team, opponent, position, is_home,
                   proj_minutes, prior_matches,
                   markets: {<key>: {label, prob, odds_implied, source,
                                     calibrated, expected, split}}}],
   away_players: [...]}
"""

import json
import logging
import math
import weakref
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import atomic_write_json
from config.team_names import normalize_team_safe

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

# Minimum prior 60+min matches before we trust a player's rate. Below this we
# fall back to the position base rate (computed live from the same data).
MIN_PRIOR_MATCHES = 10
# Only count history where the player actually played enough to express the habit.
MIN_MINUTES_FOR_RATE = 60
# Per-90 rates are clipped to keep one freak match from blowing up a projection.
MAX_P90 = {
    "total_shots": 8.0,
    "shots_on_target": 4.0,
    "fouls": 6.0,
    "was_fouled": 6.0,
    "goals": 1.5,
    "assists": 1.0,
}

# ── market definitions ───────────────────────────────────────────────────────
# col: the per-match count column; line: "Over <line>" means count >= line+1;
# k = line + 1 is the threshold for the Poisson tail P(count >= k).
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
}

# Distinct count columns we build per-90 priors for.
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
    """The match record's player table for one league, ready for the priors.

    Raises ``PlayerRecordUnusable`` naming the columns when a column a market
    is counted from (or one the engine reads) is not in the file: a bare
    ``KeyError`` from deep inside the priors was caught by every caller as "no
    player rows" for a week. A count the record holds blank for a row STAYS
    blank (it used to be filled with 0, i.e. "he played and did not shoot"):
    the row then feeds neither a rate nor a base rate.
    """
    path = _player_table_path(league)
    log.info("Loading %s …", path.name)
    pms = pd.read_parquet(path)
    missing = [c for c in (*_RATE_COLS, *_RECORD_COLS) if c not in pms.columns]
    if missing:
        unpriced = sorted(k for k, t in TARGETS.items() if t["col"] in missing)
        raise PlayerRecordUnusable(
            f"{path.name} has no column {missing}"
            + (f": the markets {unpriced} are counted from them" if unpriced else ""))
    pms["team"] = _canon(pms["team"])
    pms["opponent"] = _canon(pms["opponent"])
    pms["date"] = pd.to_datetime(pms["date"])
    for c in [*_RATE_COLS, "minutes"]:
        pms[c] = pd.to_numeric(pms[c], errors="coerce")
    return pms.sort_values("date").reset_index(drop=True)


# =============================================================================
# RATE ENGINE — leak-free per-90 priors + projected minutes
# =============================================================================

def build_player_features(pms: pd.DataFrame) -> pd.DataFrame:
    """Attach leak-free per-player priors to every row.

    For each rate column writes ``<col>_p90_prior`` = expanding mean of the
    player's per-90 count over PRIOR matches with minutes >= MIN_MINUTES_FOR_RATE
    (shifted, so the current match is excluded). Also writes ``min_prior`` =
    expanding mean of prior minutes, ``start_min_prior`` = the same over the
    matches he STARTED (a starter's projected minutes; his cameos off the bench
    are not in it) and ``prior_n`` = count of prior 60+min matches.

    The same construction is used at training/eval and prediction time, so a
    player's latest row carries exactly the prior the engine would use for the
    next fixture. A match whose count is blank is in no mean (NaN is skipped).
    """
    df = pms.sort_values(["player_id", "date"]).copy()
    is60 = df["minutes"] >= MIN_MINUTES_FOR_RATE
    gid = df["player_id"]

    # Expanding mean over PRIOR 60+min matches only (current row excluded via
    # shift). We mask non-60min rows to NaN so they don't enter the mean, then
    # use transform (guarantees index alignment back to df — the g.apply +
    # column-assign pattern silently reorders and corrupts the priors).
    for col in _RATE_COLS:
        p90 = np.where(df["minutes"] > 0, df[col] / df["minutes"] * 90.0, np.nan)
        masked = pd.Series(np.where(is60.values, p90, np.nan), index=df.index)
        prior = masked.groupby(gid).transform(
            lambda s: s.shift().expanding().mean()
        )
        cap = MAX_P90.get(col)
        if cap is not None:
            prior = prior.clip(upper=cap)
        df[f"{col}_p90_prior"] = prior

    df["min_prior"] = df["minutes"].groupby(gid).transform(
        lambda s: s.shift().expanding().mean()
    )
    # mean minutes of his PRIOR starts: what a starter is projected at
    df["start_min_prior"] = df["minutes"].where(df["is_starter"] == True).groupby(gid).transform(  # noqa: E712
        lambda s: s.shift().expanding().mean()
    )
    # count of prior 60+min matches (current excluded)
    df["prior_n"] = (
        is60.astype(int).groupby(gid).transform(lambda s: s.shift().fillna(0).cumsum())
    )
    return df.sort_values("date").reset_index(drop=True)


def next_match_priors(pdf: pd.DataFrame) -> tuple[dict[str, float | None], int, float | None]:
    """(per-90 rate by column, 60+min matches, mean minutes when starting) over
    EVERY match of one player's rows: the priors of the match he has not played
    yet. The minutes fall back to his mean over all appearances when the record
    has never seen him start.

    The ``*_p90_prior`` columns of his latest row are the priors that row was
    played on, so they leave his latest match out. The engine read them for the
    next fixture until 2026-12-05: every served number was one match behind the
    rows it is validated on, and a player with exactly ``MIN_PRIOR_MATCHES``
    matches of 60 minutes was still priced as his position.
    ``test_the_next_match_is_priced_on_the_priors_its_row_will_carry`` plays the
    next match and compares.
    """
    minutes = pdf["minutes"]
    is60 = minutes >= MIN_MINUTES_FOR_RATE
    priors: dict[str, float | None] = {}
    for col in _RATE_COLS:
        rate = (pdf[col] / minutes * 90.0)[is60].mean()
        cap = MAX_P90.get(col)
        priors[col] = None if pd.isna(rate) else float(min(rate, cap) if cap is not None else rate)
    mean_minutes = minutes[pdf["is_starter"] == True].mean()  # noqa: E712
    if pd.isna(mean_minutes):
        mean_minutes = minutes.mean()
    return priors, int(is60.sum()), (None if pd.isna(mean_minutes) else float(mean_minutes))


def _count_tail(lam: float, k: int) -> float:
    """Poisson P(N >= k) for a count with mean lam. k is the threshold (line + 1)."""
    if not lam > 0:        # zero, negative or NaN
        return 0.0
    # P(N >= k) = 1 - sum_{i=0}^{k-1} e^-lam lam^i / i!  (stable series)
    cdf = 0.0
    term = math.exp(-lam)
    for i in range(k):
        if i > 0:
            term *= lam / i
        cdf += term
    return max(0.0, min(1.0, 1.0 - cdf))


def _role_rows(feat: pd.DataFrame, role: str) -> pd.DataFrame:
    started = feat["is_starter"] == True  # noqa: E712
    return feat[started] if role == STARTER else feat[~started]


def _row_minutes(feat: pd.DataFrame, role: str) -> np.ndarray:
    """The minutes each PLAYED row would have been projected at before kickoff,
    given the role it was played in: the same rule as ``_projected_minutes``."""
    if role == SUB:
        return np.full(len(feat), SUB_MINUTES)
    return feat["start_min_prior"].fillna(feat["min_prior"]).fillna(STARTER_MINUTES_UNKNOWN).to_numpy(dtype=float)


def _projected_minutes(role: str, start_minutes: float | None) -> float:
    if role == SUB:
        return SUB_MINUTES
    return float(start_minutes) if start_minutes is not None else STARTER_MINUTES_UNKNOWN


def _raw_probs(feat: pd.DataFrame, key: str, role: str) -> np.ndarray:
    """The uncalibrated P(clears the line) of every row of a priors frame, from
    the row's own prior rate and the minutes of its role: what the engine says
    for a player with a rate before any calibration."""
    cfg = TARGETS[key]
    lam = feat[f"{cfg['col']}_p90_prior"].to_numpy(dtype=float) * _row_minutes(feat, role) / 90.0
    return np.array([_count_tail(float(x), cfg["line"] + 1) for x in lam])


def _rated_rows(feat: pd.DataFrame, col: str, role: str) -> pd.DataFrame:
    """Rows of one role the engine would price from the player's own rate, with
    a count to grade them against."""
    rows = _role_rows(feat, role)
    return rows[(rows["prior_n"] >= MIN_PRIOR_MATCHES) & rows[f"{col}_p90_prior"].notna() & rows[col].notna()]


def compute_position_base_rates(pms_feat: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """{role: {market: {position: P(clears the line), "_overall": ...}}}: what a
    player with fewer than MIN_PRIOR_MATCHES is priced at, the rate of his
    position IN HIS ROLE. Computed from the data; a row with no count for the
    market's column is not a miss, it is not counted.

    Until 2026-12-05 there was one table (matches of 60+ minutes) and a
    substitute got it times minutes/75, a factor nobody measured.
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


# =============================================================================
# CALIBRATION — isotonic, raw Poisson probability -> observed hit rate
# =============================================================================
# The low "at least one" bars over-predict (1 - exp(-λ) overstates "≥1" when
# real counts have more zeros than a Poisson: an early substitution, a game
# state). Every market gets a map PER ROLE, fitted on that role's rows built
# the way the engine serves them, and only on rows before the ones it is
# applied to.
#
# Until 2026-12-05 there was one map per market, for a hand-picked set of
# markets, fitted on starters and substitutes together at each row's mean
# minutes over ALL appearances. Measured walk-forward on the last four seasons
# (Brier, served vs raw): it made a starter's number WORSE on six markets of
# ten (shots over 0.5: 0.1952 against 0.1922 raw) and a substitute's far worse
# (0.2547 against 0.2095), because a row played off the bench at a "projected"
# 60 minutes taught the map that the Poisson overshoots. Per role, at the
# role's minutes: 0.1879 and 0.2048. validate() scores served and raw side by
# side on every run.
_CALIB_CACHE: dict = {"maps": None, "frame": None}
_MIN_CALIBRATION_ROWS = 500


def _build_floor_calibration(pms_feat: pd.DataFrame) -> dict[str, dict]:
    """{role: {market: IsotonicRegression}}, raw Poisson prob -> hit rate.

    The raw probability never saw the match it is graded on (priors are
    prior-only), and the map is used on matches after the frame's last one. A
    market with fewer than ``_MIN_CALIBRATION_ROWS`` rated rows in a role gets
    no map there and is served raw.
    """
    from sklearn.isotonic import IsotonicRegression

    maps: dict[str, dict] = {STARTER: {}, SUB: {}}
    for role in (STARTER, SUB):
        for key, cfg in TARGETS.items():
            m = _rated_rows(pms_feat, cfg["col"], role)
            if len(m) < _MIN_CALIBRATION_ROWS:
                continue
            hit = (m[cfg["col"]] >= cfg["line"] + 1).astype(int).to_numpy()
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(_raw_probs(m, key, role), hit)
            maps[role][key] = iso
    return maps


def _get_floor_calibration(pms_feat: pd.DataFrame) -> dict[str, dict]:
    """The maps of THIS frame, built once per frame object. (The cache was keyed
    on the parquet's mtime while the maps came from whatever frame the caller
    passed: the first caller's frame served every later one.)"""
    held = _CALIB_CACHE["frame"]
    if _CALIB_CACHE["maps"] is None or held is None or held() is not pms_feat:
        _CALIB_CACHE["maps"] = _build_floor_calibration(pms_feat)
        _CALIB_CACHE["frame"] = weakref.ref(pms_feat)
    return _CALIB_CACHE["maps"]


_AS_OF_CACHE: dict = {}
_AS_OF_CACHE_MAX = 16


def _engine_as_of(pms_feat: pd.DataFrame, as_of: pd.Timestamp) -> tuple[dict, dict]:
    """(position base rates, calibration maps) of the rows dated BEFORE ``as_of``.

    A played match is graded on the page against its own result. The player's
    rows were already cut at the match day; the maps and the base rates were the
    whole frame's, the graded match and everything after it included. One build
    per day asked for, per frame object.
    """
    key = pd.Timestamp(as_of)
    held = _AS_OF_CACHE.get(key)
    if held is not None and held[0]() is pms_feat:
        return held[1], held[2]
    before = pms_feat[pms_feat["date"] < key]
    built = (weakref.ref(pms_feat), compute_position_base_rates(before), _build_floor_calibration(before))
    while len(_AS_OF_CACHE) >= _AS_OF_CACHE_MAX:
        _AS_OF_CACHE.pop(next(iter(_AS_OF_CACHE)))
    _AS_OF_CACHE[key] = built
    return built[1], built[2]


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

def _player_market_probs(
    p90_priors: dict[str, float | None],
    proj_minutes: float,
    position: str | None,
    prior_n: int,
    base_rates: dict[str, dict[str, dict[str, float]]],
    calib: dict[str, dict] | None = None,
    role: str = STARTER,
) -> dict[str, dict]:
    """Every market's probability for one player in one role.

    A player with a rate of his own (``prior_n`` >= MIN_PRIOR_MATCHES and a
    rate on file for the market's column): Poisson tail at his rate times
    ``proj_minutes``, then the role's calibration map. Otherwise the base rate
    of his position in that role (of everybody in that role when the position
    is unknown), which no map touches.
    """
    markets: dict[str, dict] = {}
    proj_minutes = float(max(0.0, min(98.0, proj_minutes)))
    role_calib = (calib or {}).get(role) or {}
    role_rates = (base_rates or {}).get(role) or {}
    for key, cfg in TARGETS.items():
        col, line, label = cfg["col"], cfg["line"], cfg["label"]
        k = line + 1
        rate = p90_priors.get(col)
        calibrated = False
        split = None
        lam = None
        if prior_n >= MIN_PRIOR_MATCHES and rate is not None and not math.isnan(rate):
            lam = rate * proj_minutes / 90.0
            prob = _count_tail(lam, k)
            src = "player"
            if key in role_calib:
                prob = float(role_calib[key].predict([prob])[0])
                calibrated = True
            split = _interval_split(lam, k, proj_minutes, role == STARTER, _get_half_shares().get(col, 0.5))
        else:
            pos_rate = role_rates.get(key, {}).get(str(position))
            if pos_rate is None:
                pos_rate = role_rates.get(key, {}).get("_overall", 0.0)
            prob = float(pos_rate)
            src = "position_base"
        prob = max(0.0, min(0.99, prob))
        markets[key] = {
            "label": label,
            "prob": round(prob, 4),
            "odds_implied": round(1.0 / max(prob, 0.01), 2),
            "source": src,
            "calibrated": calibrated,
            "expected": round(lam, 3) if lam is not None else None,   # expected count, feeds contribution %
            "split": split,                                             # None on the position-base fallback
        }
    return markets


def predict_player_markets(
    player_name: str,
    player_id: int | None,
    team: str,
    opponent: str,
    position: str | None,
    is_home: bool,
    is_starter: bool = True,
    pms: pd.DataFrame | None = None,
    base_rates: dict | None = None,
    calib: dict | None = None,
    as_of: pd.Timestamp | None = None,
) -> dict:
    """All floor markets for one player in an upcoming match, GIVEN his role.

    ``as_of``: price a match that has since been PLAYED the way it was priced
    before kickoff: his rows, the position base rates and the calibration maps
    all dated before that day (the page that grades a prediction against the
    result must not hand it the result).

    The minutes are the engine's own (``_projected_minutes``): a caller cannot
    pass any, because the calibration maps and the backtest are built on rows
    projected by that rule and a number priced at other minutes is one nobody
    measured. (A predicted line-up used to pass its own average minutes for a
    starter and average × start% for a bench player.)
    """
    if pms is None:
        pms = build_player_features(load_player_data())
    if as_of is not None and (base_rates is None or calib is None):
        base_rates, calib = _engine_as_of(pms, as_of)
    if base_rates is None:
        base_rates = compute_position_base_rates(pms)
    if calib is None:
        calib = _get_floor_calibration(pms)
    role = STARTER if is_starter else SUB

    # Resolve player by id; fall back to exact name match (a team sheet carries
    # names, not the record's ids).
    pdf = pms[pms["player_id"] == player_id].sort_values("date") if player_id not in (None, -1) \
        else pms.iloc[0:0]
    if len(pdf) == 0 and player_name:
        pdf = pms[pms["player_name"] == player_name].sort_values("date")
    if as_of is not None:
        pdf = pdf[pdf["date"] < as_of]
    if len(pdf) == 0:
        # Unknown player: the base rate of his position in this role.
        priors: dict[str, float | None] = {}
        prior_n = 0
        start_minutes = None
    else:
        priors, prior_n, start_minutes = next_match_priors(pdf)
    proj_minutes = _projected_minutes(role, start_minutes)

    markets = _player_market_probs(priors, proj_minutes, position, prior_n, base_rates, calib, role=role)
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


_START_CALIBRATION_PATH = DATA_DIR / "models" / "player_floors" / "start_calibration.json"
_START_CAL_CACHE: dict = {"mtime": None, "knots": None}


def start_calibration() -> list[tuple[float, float]] | None:
    """Isotonic knots [(start_pct/100, P(actually started))] fitted by
    measure_start_calibration(); None when the table has not been built."""
    try:
        mtime = _START_CALIBRATION_PATH.stat().st_mtime
    except OSError:
        return None
    if _START_CAL_CACHE["mtime"] != mtime:
        try:
            doc = json.loads(_START_CALIBRATION_PATH.read_text())
            _START_CAL_CACHE["knots"] = [(float(x), float(y)) for x, y in doc["knots"]]
        except (OSError, ValueError, KeyError, TypeError):
            _START_CAL_CACHE["knots"] = None
        _START_CAL_CACHE["mtime"] = mtime
    return _START_CAL_CACHE["knots"]


def calibrated_start_prob(start_pct: float, knots: list[tuple[float, float]] | None = None) -> float:
    """P(starts) for the predictor's start% — linear interpolation on the
    isotonic knots, clipped at the ends; the raw start%/100 when no table exists.
    Measured 2026-09-05 on 3,802 archived predictions (Feb–Sep 2026): the
    predictor is overconfident in EVERY bucket (XI mean 0.92 -> started 0.74,
    'likely' 0.75 -> 0.51, 'certain' 0.997 -> 0.82); isotonic cut Brier
    0.213 -> 0.170 (base rate 0.249)."""
    x = max(0.0, min(1.0, float(start_pct) / 100.0))
    knots = knots if knots is not None else start_calibration()
    if not knots:
        return x
    if x <= knots[0][0]:
        return knots[0][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return knots[-1][1]


def measure_start_calibration(archive_dir: Path | None = None, pms=None, *, min_rows: int = 500,
                              write: bool = True) -> dict:
    """Refit path for calibrated_start_prob: join every archived lineup prediction
    (data/lineup_history/predictions_*.json, the daily 08:00 snapshot) to the next
    played fixture between the same clubs (≤10 days later) and compare start% with
    whether the player actually started (pms is_starter; absent from the stats =
    did not start). Names are accent-folded; a name the club never fielded in pms
    is dropped as a join miss (0.8% live). Fits isotonic regression, writes the
    knots + diagnostics. Run: python3 -m scripts.betting.player_predictions calibrate-start"""
    import glob as _glob
    import unicodedata

    import numpy as np
    import pandas as pd

    def fold(n):
        return "".join(c for c in unicodedata.normalize("NFKD", str(n)) if not unicodedata.combining(c)).lower().strip()

    archive_dir = archive_dir or (DATA_DIR / "lineup_history")
    if pms is None:
        pms = pd.read_parquet(_PMS_PATH, columns=["date", "team", "opponent", "is_home", "player_name", "is_starter"])
    pms = pms.copy()
    pms["date"] = pd.to_datetime(pms["date"]).dt.strftime("%Y-%m-%d")
    pms["key"] = pms["player_name"].map(fold)
    fixt = pms[pms["is_home"] == True].groupby(["team", "opponent"])["date"].apply(sorted).to_dict()  # noqa: E712
    actual = {(r.date, r.team, r.key): bool(r.is_starter) for r in pms.itertuples()}
    known = pms.groupby("team")["key"].apply(set).to_dict()
    rows: dict = {}
    files = sorted(_glob.glob(str(archive_dir / "predictions_*.json")))
    for f in files:
        stamp = Path(f).name[len("predictions_"):][:15]
        gen = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
        try:
            doc = json.loads(Path(f).read_text())
        except (OSError, ValueError):
            continue
        for m in (doc.get("matches") or {}).values():
            h, a = m.get("home_team"), m.get("away_team")
            dates = [x for x in fixt.get((h, a), []) if x >= gen and (pd.Timestamp(x) - pd.Timestamp(gen)).days <= 10]
            if not dates:
                continue
            date = dates[0]
            for side, team in (("home_lineup", h), ("away_lineup", a)):
                for grp in ("predicted_xi", "bench"):
                    for p in (m.get(side) or {}).get(grp) or []:
                        sp = p.get("start_pct")
                        key = fold(p.get("name", ""))
                        if sp is None or key not in known.get(team, set()):
                            continue
                        rows[(date, team, key)] = (float(sp) / 100.0, float(actual.get((date, team, key), False)))
    n = len(rows)
    out: dict = {"n": n, "n_archives": len(files), "min_rows": min_rows}
    if n < min_rows:
        out["knots"] = None
        out["reason"] = f"only {n} joined rows (< {min_rows})"
        return out
    x = np.array([v[0] for v in rows.values()])
    y = np.array([v[1] for v in rows.values()])
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(x, y)
    grid = np.round(np.linspace(0.0, 1.0, 41), 3)
    knots = [(float(g), round(float(iso.predict([g])[0]), 4)) for g in grid]
    out.update({
        "fitted_at": datetime.now(UTC).isoformat(),
        "dates": [min(k[0] for k in rows), max(k[0] for k in rows)],
        "brier_raw": round(float(((x - y) ** 2).mean()), 4),
        "brier_calibrated": round(float(((iso.predict(x) - y) ** 2).mean()), 4),
        "brier_base": round(float(((y.mean() - y) ** 2).mean()), 4),
        "buckets": [{"lo": lo, "hi": hi, "n": int(((x > lo) & (x <= hi)).sum()),
                     "pred": round(float(x[(x > lo) & (x <= hi)].mean()), 3) if ((x > lo) & (x <= hi)).any() else None,
                     "obs": round(float(y[(x > lo) & (x <= hi)].mean()), 3) if ((x > lo) & (x <= hi)).any() else None}
                    for lo, hi in ((-0.01, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.0))],
        "knots": knots,
    })
    if write:
        _START_CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(_START_CALIBRATION_PATH, out, indent=1)
    return out


def _mix_start_sub(start: dict, sub: dict, s: float) -> dict:
    """s × start-branch + (1 − s) × sub-branch on every probability and expected
    count, incl. the per-half split; labels/source/calibration stay from the
    start branch. Stamps `start_mix` and the role MIXED: validate() scores a
    starter and a substitute, each at his own minutes, and nobody has scored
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


def predict_match_players(
    home_team: str,
    away_team: str,
    home_lineup: list[dict],
    away_lineup: list[dict],
    pms: pd.DataFrame | None = None,
    base_rates: dict | None = None,
    league: str = "serie_a",
    as_of: pd.Timestamp | None = None,
) -> dict:
    """Predict all player floor markets for both teams in a match.

    ``as_of``: see predict_player_markets (a played match, priced as before it).

    Each lineup entry: {"player_name", "player_id", "position", optional
    "is_starter" (default True)}; a predicted entry also carries "lineup":
    "predicted" and its "start_pct".
    """
    if pms is None:
        pms = build_player_features(load_player_data(league))
    if as_of is not None:
        # the caller's base rates are the whole frame's: not for a played match
        base_rates, calib = _engine_as_of(pms, as_of)
    else:
        if base_rates is None:
            base_rates = compute_position_base_rates(pms)
        calib = _get_floor_calibration(pms)

    def _side(lineup, team, opponent, is_home):
        out = []
        for pl in lineup:
            common = dict(
                player_name=pl.get("player_name") or pl.get("name", ""),
                player_id=int(pl["player_id"]) if pl.get("player_id") is not None else -1,
                team=team, opponent=opponent, position=pl.get("position"), is_home=is_home,
                pms=pms, base_rates=base_rates, calib=calib, as_of=as_of,
            )
            pred = predict_player_markets(is_starter=pl.get("is_starter", True), **common)
            s_start = pl.get("start_pct")
            if (pred and pred.get("markets") and pl.get("lineup") == "predicted" and pl.get("is_starter", True)
                    and isinstance(s_start, int | float)):
                # A PREDICTED starter is priced as the mixture
                #   P(starts) × P(market | starts) + (1 − P(starts)) × P(market | off the bench)
                # with P(starts) = the predictor's start% passed through the MEASURED
                # isotonic calibration (a 'certain' 99.7% actually starts 82% of the
                # time, a 'likely' 72% starts 43%). Until 2026-09-05 a predicted starter
                # was priced at his full minutes. Law of total probability; the
                # calibration is measured, not assumed (measure_start_calibration).
                s_cal = calibrated_start_prob(s_start)
                if s_cal < 1.0:
                    sub = predict_player_markets(is_starter=False, **common)
                    if sub and sub.get("markets"):
                        pred = _mix_start_sub(pred, sub, s_cal)
            if pred and pred.get("markets"):
                pred["lineup"] = pl.get("lineup")
                pred["xi_status"] = pl.get("xi_status")
                pred["start_pct"] = pl.get("start_pct")
                pred["start_prob"] = pred.get("start_mix")   # calibrated P(starts) when mixed
                out.append(pred)
        # contribution %: this player's expected 90' count over the side's total,
        # per stat column (shots, fouls, …). Only players with a rate count;
        # a position-base fallback has no expected count and gets None.
        for col in _RATE_COLS:
            keys = [k for k, t in TARGETS.items() if t["col"] == col]
            tot = sum((pl["markets"][keys[0]].get("expected") or 0.0) for pl in out) if keys else 0.0
            for pl in out:
                e = pl["markets"][keys[0]].get("expected") if keys else None
                share = round(100.0 * e / tot, 1) if (e is not None and tot > 0) else None
                for k in keys:
                    pl["markets"][k]["contribution_pct"] = share
        return out

    return {
        "home_team": home_team,
        "away_team": away_team,
        "home_players": _side(home_lineup, home_team, away_team, True),
        "away_players": _side(away_lineup, away_team, home_team, False),
    }


# =============================================================================
# VALIDATION of the per-half split (E3) — shots / SoT only, the two stats with
# a minute stamp. `python -m scripts.betting.player_predictions validate-halves`
# =============================================================================

_HALVES_BACKTEST_PATH = DATA_DIR / "models" / "player_floors" / "halves_backtest.json"
_HALVES_MARKETS = ("shots_o05", "shots_o15", "sot_o05")
_HALVES_SKILL_GATE = 0.02
_HALVES_N_GATE = 200


def _walk_forward_seasons(feat: pd.DataFrame, n: int = 4) -> tuple[str, ...]:
    """The last ``n`` seasons of the frame that have a season before them to fit
    on. Read from the data: a season literal here stopped at 2025-26."""
    seasons = sorted(str(s) for s in feat["season"].dropna().unique())
    return tuple(seasons[1:][-n:])


def validate_halves(league: str = "serie_a", test_seasons: tuple[str, ...] | None = None,
                    pms: pd.DataFrame | None = None, shots: pd.DataFrame | None = None,
                    out_path: Path | None = None, shares: dict[str, float] | None = None,
                    min_test_rows: int = 50) -> dict:
    """Walk-forward Brier of P(≥k in the 1st half) / P(≥k in the 2nd half) /
    P(≥1 in both) against the rate of the player's POSITION among the starters
    of the seasons before the test season (the all-positions rate until
    2026-12-05, which a forward beats by being a forward).
    Inputs are leak-free: the player's per-90 prior and the minutes a starter
    is projected at (`_row_minutes`: what the page would have served), starters
    only. Ground truth: shots per half from all_shots_with_xg (the record's
    match id, a string there and an int in the player table). A match the shot
    table does not cover is not a match where nobody shot: its rows are left out
    (the table starts two seasons after the player table)."""
    if pms is None:
        pms = build_player_features(load_player_data(league))
    if test_seasons is None:
        test_seasons = _walk_forward_seasons(pms)
    sh = shots if shots is not None else pd.read_parquet(_SHOTS_PATH, columns=["match_id", "player_id", "time", "shot_type"])
    sh = sh.copy()
    sh["match_id"] = pd.to_numeric(sh["match_id"], errors="coerce").astype("Int64")
    first, on = sh["time"] <= 45, sh["shot_type"].isin(["goal", "save"])
    sh = sh.assign(s1=first.astype(int), s2=(~first).astype(int), o1=(on & first).astype(int), o2=(on & ~first).astype(int))
    per = sh.groupby(["match_id", "player_id"])[["s1", "s2", "o1", "o2"]].sum().reset_index()
    rows = pms[(pms["is_starter"] == True) & (pms["prior_n"] >= MIN_PRIOR_MATCHES)].copy()  # noqa: E712
    rows = rows[rows["match_id"].isin(set(per["match_id"].dropna().astype(int)))]
    rows["_minutes"] = _row_minutes(rows, STARTER)
    rows["season"] = rows["season"].astype(str)
    rows = rows.merge(per, on=["match_id", "player_id"], how="left").fillna({"s1": 0, "s2": 0, "o1": 0, "o2": 0})
    shares = shares if shares is not None else _get_half_shares()
    out: dict = {}
    for mk in _HALVES_MARKETS:
        col, k = TARGETS[mk]["col"], TARGETS[mk]["line"] + 1
        a1, a2 = ("s1", "s2") if col == "total_shots" else ("o1", "o2")
        acc: dict[str, dict[str, list]] = {h: {"y": [], "p": [], "pb": []} for h in ("1h", "2h", "both")}
        for ts in test_seasons:
            train = rows[rows["season"] < ts]
            test = rows[(rows["season"] == ts) & rows[f"{col}_p90_prior"].notna()]
            if len(test) < min_test_rows or not len(train):
                continue
            truth = {"1h": test[a1] >= k, "2h": test[a2] >= k, "both": (test[a1] >= 1) & (test[a2] >= 1)}
            seen = {"1h": train[a1] >= k, "2h": train[a2] >= k, "both": (train[a1] >= 1) & (train[a2] >= 1)}
            splits = [_interval_split(rate * mins / 90.0, k, mins, True, shares.get(col, 0.5))
                      for rate, mins in zip(test[f"{col}_p90_prior"].astype(float), test["_minutes"].astype(float))]
            for h, a in acc.items():
                if splits[0][h] is None:      # 'both' exists only on the ≥1 lines
                    continue
                by_pos = seen[h].groupby(train["position"]).mean().to_dict()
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
    result = {"generated_at": datetime.now(UTC).isoformat(), "league": league, "test_seasons": list(test_seasons),
              "half_shares": {c: round(v, 4) for c, v in shares.items() if c in ("total_shots", "shots_on_target")},
              "per_half": out, "gate": gate}
    out_path = out_path or _HALVES_BACKTEST_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, result, indent=2)
    return result


# =============================================================================
# VALIDATION — walk-forward, every market against the base rate of the
# player's position. `python -m scripts.betting.player_predictions validate`
# =============================================================================

_BACKTEST_PATH = DATA_DIR / "models" / "player_floors" / "backtest.json"
_FLOOR_SKILL_GATE = 0.02     # the bar every measured market in this repo clears
_FLOOR_N_GATE = 200          # of both outcomes


def _clustered_z(diff: np.ndarray, clusters: np.ndarray) -> float | None:
    """z of a mean per-row difference with the match as the unit: the starters
    of one match share its game state, so their rows are not independent."""
    per = pd.Series(diff).groupby(pd.Series(clusters).to_numpy()).sum()
    if len(per) < 2:
        return None
    sd = float(per.std(ddof=1))
    return float(per.mean() / (sd / math.sqrt(len(per)))) if sd > 0 else None


def _score_market(a: dict[str, list]) -> dict:
    y, pr, raw = np.asarray(a["y"]), np.asarray(a["p"]), np.asarray(a["raw"])
    pb, pp_ = np.asarray(a["pb"]), np.asarray(a["pp"])
    brier, b_raw = float(np.mean((pr - y) ** 2)), float(np.mean((raw - y) ** 2))
    b_base, b_pos = float(np.mean((pb - y) ** 2)), float(np.mean((pp_ - y) ** 2))
    n_ev = int(y.sum())
    skill_pos = float(1 - brier / b_pos) if b_pos > 0 else 0.0
    z = _clustered_z((pp_ - y) ** 2 - (pr - y) ** 2, np.asarray(a["m"]))
    return {
        "n": int(len(y)), "n_events": n_ev, "base_rate": round(float(y.mean()), 4),
        "brier": round(brier, 5), "brier_raw": round(b_raw, 5),
        "brier_base": round(b_base, 5), "brier_position": round(b_pos, 5),
        "skill_vs_base": round(float(1 - brier / b_base) if b_base > 0 else 0.0, 4),
        "skill_vs_position": round(skill_pos, 4),
        "z_vs_position": round(z, 2) if z is not None else None,
        "passed": bool(skill_pos >= _FLOOR_SKILL_GATE and min(n_ev, len(y) - n_ev) >= _FLOOR_N_GATE),
    }


def validate(league: str = "serie_a", test_seasons: tuple[str, ...] | None = None,
             pms: pd.DataFrame | None = None, out_path: Path | None = None,
             min_test_rows: int = 200, write: bool = True) -> dict:
    """Walk-forward score of every market in each role, written to ``backtest.json``.

    For each test season the calibration maps and the base rates are fitted on
    the seasons BEFORE it. The rows are that season's appearances the engine
    prices from the player's own rate (>= ``MIN_PRIOR_MATCHES`` prior matches of
    60 minutes), each at the probability the page serves for that role: his
    prior rate, the role's minutes, the role's calibration map. Starters and
    substitutes are scored apart, because they are priced apart. Brier against

      * ``brier_base``      the earlier seasons' hit rate in that role, and
      * ``brier_position``  the same by position: what a reader who knows only
        "a forward starts" would say. The gate is on this one. Beating the
        all-positions rate is free (forwards shoot more than centre-backs).

    A market passes in a role with skill >= ``_FLOOR_SKILL_GATE`` against the
    position rate and >= ``_FLOOR_N_GATE`` of both outcomes. ``z_vs_position``
    is that difference with the match as the unit. ``brier_raw`` is the same
    rows without the calibration map, so the file says what the map is worth.
    ``web/match_markets.py`` reads ``gate[role][market]`` for a row's tier.
    """
    feat = pms if pms is not None else build_player_features(load_player_data(league))
    if test_seasons is None:
        test_seasons = _walk_forward_seasons(feat)
    season = feat["season"].astype(str)
    acc: dict[str, dict[str, dict[str, list]]] = {
        role: {k: {"y": [], "p": [], "raw": [], "pb": [], "pp": [], "m": []} for k in TARGETS}
        for role in (STARTER, SUB)}
    used: list[str] = []
    for ts in test_seasons:
        train = feat[season < ts]
        test_season = feat[season == ts]
        if not len(train) or not len(test_season):
            continue
        maps = _build_floor_calibration(train)
        rates = compute_position_base_rates(train)
        season_used = False
        for role in (STARTER, SUB):
            for key, cfg in TARGETS.items():
                col, k = cfg["col"], cfg["line"] + 1
                test = _rated_rows(test_season, col, role)
                role_rates = rates[role][key]
                if len(test) < min_test_rows:
                    continue
                season_used = True
                raw = _raw_probs(test, key, role)
                served = maps[role][key].predict(raw) if key in maps[role] else raw
                overall = role_rates["_overall"]
                a = acc[role][key]
                a["y"].extend((test[col] >= k).astype(float).tolist())
                a["raw"].extend(np.clip(raw, 0.0, 0.99).tolist())
                a["p"].extend(np.clip(served, 0.0, 0.99).tolist())
                a["pb"].extend([overall] * len(test))
                a["pp"].extend([float(role_rates.get(str(pos), overall)) for pos in test["position"]])
                a["m"].extend(test["match_id"].tolist())
        if season_used:
            used.append(ts)

    markets = {role: {key: {"label": TARGETS[key]["label"], **_score_market(a)}
                      for key, a in acc[role].items() if a["y"]}
               for role in (STARTER, SUB)}
    result = {
        "generated_at": datetime.now(UTC).isoformat(), "league": league, "test_seasons": used,
        "rows": "appearances priced from the player's own rate, at the minutes of the role they were played in",
        "gate_rule": {"skill_vs_position": _FLOOR_SKILL_GATE, "min_of_both_outcomes": _FLOOR_N_GATE},
        "markets": markets,
        "gate": {role: {k: {"passed": v["passed"], "skill": v["skill_vs_position"]} for k, v in by.items()}
                 for role, by in markets.items()},
    }
    if write:
        out_path = out_path or _BACKTEST_PATH
        out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_path, result, indent=2)
    return result


# =============================================================================
# FIXTURE PRICING HELPERS (moved from web/app.py 2026-09-05)
# =============================================================================
_PLAYER_ENGINE_CACHE: dict = {"pms": None, "base_rates": None, "mtime": 0.0}
_PMS_PATH = DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet"
_LINEUP_PREDICTIONS = DATA_DIR / "upcoming" / "lineup_predictions.json"
_CONFIRMED_LINEUPS = DATA_DIR / "upcoming" / "confirmed_lineups.json"
MIN_CONFIRMED_XI = 7  # a confirmed side with fewer names is a partial parse, not an XI


def player_engine():
    """Cached (pms-with-priors, base_rates). Rebuilds only when the parquet
    changes: building priors over 100k rows is ~1s, never per request."""
    try:
        mtime = _PMS_PATH.stat().st_mtime
    except OSError:
        return None, None
    if _PLAYER_ENGINE_CACHE["pms"] is None or _PLAYER_ENGINE_CACHE["mtime"] != mtime:
        pms = build_player_features(load_player_data("serie_a"))
        _PLAYER_ENGINE_CACHE["pms"] = pms
        _PLAYER_ENGINE_CACHE["base_rates"] = compute_position_base_rates(pms)
        _PLAYER_ENGINE_CACHE["mtime"] = mtime
    return _PLAYER_ENGINE_CACHE["pms"], _PLAYER_ENGINE_CACHE["base_rates"]


def lineup_entries(side_lineup: dict) -> list:
    """Flatten a lineup_predictions side into [{player_name, player_id, position,
    is_starter, lineup, xi_status, start_pct}]. No minutes: the engine projects
    its own (see predict_player_markets)."""
    out = []
    for grp, starter in (("predicted_xi", True), ("bench", False)):
        for p in side_lineup.get(grp, []) or []:
            start_pct = float(p.get("start_pct") or (100.0 if starter else 0.0))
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
        home_xi = lineup_entries(lp.get("home_lineup", {}))
        away_xi = lineup_entries(lp.get("away_lineup", {}))
    else:
        home_xi = recent_xi(pms, home)
        away_xi = recent_xi(pms, away)
    if not home_xi and not away_xi:
        return None
    played = played_fixture_rows(pms, home, away, date) if date else pms.iloc[0:0]
    return predict_match_players(home, away, home_xi, away_xi, pms=pms,
                                 base_rates=base_rates, league=league,
                                 as_of=played["date"].min() if len(played) else None)

if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "validate"
    league = sys.argv[2] if len(sys.argv) > 2 else "serie_a"

    if mode == "validate":
        res = validate(league)
        print("test seasons:", ", ".join(res["test_seasons"]))
        for role, by in res["markets"].items():
            print(role.upper())
            for v in by.values():
                print(f"  {v['label']:26s} n={v['n']:6d} base={v['base_rate']:.3f} brier={v['brier']:.4f} raw={v['brier_raw']:.4f} "
                      f"position={v['brier_position']:.4f} skill={v['skill_vs_position']:+.4f} z={v['z_vs_position']} "
                      f"{'PASS' if v['passed'] else '-'}")
    elif mode == "calibrate-start":
        res = measure_start_calibration()
        print(json.dumps({k: v for k, v in res.items() if k != "knots"}, indent=1))
        if res.get("knots"):
            print("knots:", {x: y for x, y in res["knots"][::5]})
    elif mode == "validate-halves":
        res = validate_halves(league)
        print(json.dumps({"half_shares": res["half_shares"], "gate": res["gate"]}, indent=1))
        for k, v in res["per_half"].items():
            print(f"{k:16s} n={v['n']:6d} base={v['base_rate']:.3f} brier={v['brier']:.4f} position={v['brier_position']:.4f} skill={v['skill']:+.4f} {'PASS' if v['passed'] else '-'}")
