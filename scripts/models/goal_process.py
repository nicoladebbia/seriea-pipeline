"""Goal-process simulator: minute-resolved goal paths for lead / interval markets.

Design step 2 of .plans/every-market-design.md. A time-inhomogeneous bivariate
Poisson process: per side, per minute-bin, rate = k · xG_side · hazard[bin] ·
state_mult[side][score state]. Sampling N paths gives, from ONE sample set,
every market that depends on WHEN a goal happens or on a LEAD existing at any
moment: Vince o quasi (1x sì / 2x sì), Tempi, Minuti, gol in entrambi i tempi,
primo tempo / finale, and the totals tail (Under/over 5.5, 6.5).

Data contract
  data/parsed/goal_timeline.parquet  one row per goal: canonical match_id,
      sofascore_id, season, side (home/away = the scoring side as the record
      holds it; own goals INCLUDED on the beneficiary side, verified 99.8%
      vs final scores on 6,330 matches, 2026-09-05), minute, added_time, bin,
      half, goal_type, source_mtime (incidents parquet mtime → watermark).
  data/models/goal_process/profile.json   fitted hazard + state multipliers
  data/models/goal_process/backtest.json  THE live source of skill numbers;
      never quote a number for this engine from a doc.

The gate scores the row that is served (``backtest``). A match page hands the
simulator the goal row of ``over_under_model.predict_goals``: the O/U model's
total split in the ratio of the xG models' two numbers, and the O/U model's
P(over 2.5) to calibrate on. The backtest builds that same row, with the same
function, from the OUT-OF-FOLD numbers of the models in use (the xG trainer's
``xg_oof.parquet``, the O/U trainer's ``ou_*_oof.parquet``) and simulates it on
a profile fitted on the seasons before. Until 2026-12-06 it simulated the
feature frame's strength-based Poisson xG, an input no page serves: on the
same 1,520 matches the served row has about twice the skill (home win 0.139
against 0.081, paired z -3.8; every lead market z -3.3 to -5.8), and four
markets that row passes were shown as unmeasured. The gate file names the
models it was taken on (``inputs``); ``read_gate`` answers nothing for a gate
of other models, so a release is followed by a new gate (the matchweek retrain
and the weekly job take it) or by rows with no tier A.

Bins: 0..44 = 1st-half minutes 1..45, 45 = 1st-half stoppage (45+x'),
46..90 = 2nd-half minutes 46..90, 91 = 2nd-half stoppage (90+x'). Regular
time plus stoppage only, exactly as the bookmaker settles.

Calibration: when the O/U blend's P(over 2.5) is supplied, a scalar k on both
intensities is solved so the simulated P(total ≥ 3) equals it. One clock: the
simulator never disagrees with the money model on the line that is bet.

v1 limits (measured or declared, never hidden): league-level hazard (no
per-team minute profile), score-state multipliers carry a selection bias
(leading teams are better teams). Red cards are modelled only from a state
(``simulate_from_state``, the profile's measured ``red_mult``). The backtest
gate decides which markets are served as tier A; everything else is tier B.
"""

from __future__ import annotations

import json
import re
import logging
import os

import numpy as np
import pandas as pd

from config.settings import DATA_DIR, atomic_write_json, unique_tmp_path

log = logging.getLogger(__name__)

INCIDENTS_PATH = DATA_DIR / "external" / "sofascore" / "match_incidents.parquet"
MAPPING_PATH = DATA_DIR / "parsed" / "match_id_mapping.parquet"
TIMELINE_PATH = DATA_DIR / "parsed" / "goal_timeline.parquet"
FRAME_PATH = DATA_DIR / "features" / "features_serie_a.parquet"
MODEL_DIR = DATA_DIR / "models" / "goal_process"
PROFILE_PATH = MODEL_DIR / "profile.json"
BACKTEST_PATH = MODEL_DIR / "backtest.json"
RARE_PATH = MODEL_DIR / "rare_events.json"
SHOTS_PATH = DATA_DIR / "external" / "sofascore" / "all_shots_with_xg.parquet"
# The models a goal row is built from, where their trainers release them
# (train_xg.METADATA_FILE, train_over_under.OUTPUT_DIR; a test pins the names).
XG_DIR = DATA_DIR / "models" / "universal"
XG_METADATA = XG_DIR / "xg_metadata.json"
XG_MODELS = ("xg_home.cbm", "xg_away.cbm")
OU_DIR = XG_DIR / "over_under"
OU_LINES = (2.5, 1.5)  # the lines a goal row reads its total from (over_under_model.TOTAL_FROM_LINES)

N_BINS = 92
BIN_1H_STOPPAGE = 45
BIN_2H_STOPPAGE = 91
K_BOUNDS = (0.25, 4.0)  # calibration scalar range; outside it the total is not believable
SKILL_GATE = 0.02  # 1 − Brier/Brier_base, same floor as every other model here
Z_GATE = 2.5  # paired, the match as the unit, against the earlier seasons' rate
N_GATE = 200
MIN_TEST_MATCHES = 20  # a season with fewer out-of-fold rows is not a test season


# ============================================================ timeline (data) ==
def bin_of(minute: int, added_time: int) -> int:
    minute = int(minute)
    added_time = int(added_time or 0)
    if minute <= 45:
        return BIN_1H_STOPPAGE if (minute == 45 and added_time > 0) else max(0, minute - 1)
    if minute >= 90 and added_time > 0:
        return BIN_2H_STOPPAGE
    return min(90, max(46, minute))


def half_of_bin(b: int) -> int:
    return 1 if b <= BIN_1H_STOPPAGE else 2


def timeline_from_frames(incidents: pd.DataFrame, mapping: pd.DataFrame):
    """(timeline rows for goals, universe of canonical match_ids that have ANY
    incident row — so 0-0 matches are part of the population, not dropped)."""
    extra = [c for c in ("season", "league") if c in mapping.columns]
    mp = mapping[["match_id", "sofascore_id", *extra]].dropna(subset=["sofascore_id"]).copy()
    mp["sofascore_id"] = mp["sofascore_id"].astype("int64")
    inc = incidents.copy()
    inc["sofascore_id"] = inc["match_id"].astype("int64")
    inc = inc.drop(columns=["match_id"]).merge(mp, on="sofascore_id", how="inner")
    uni = inc.drop_duplicates("match_id")[["match_id", *extra]].sort_values("match_id").reset_index(drop=True)
    universe = uni if "league" in extra else uni["match_id"].tolist()
    g = inc[inc["incident_type"] == "goal"].copy()
    g["side"] = np.where(g["is_home"].astype(bool), "home", "away")
    g["added_time"] = g["added_time"].fillna(0).astype(int)
    g["minute"] = g["minute"].astype(int)
    g["bin"] = [bin_of(m, a) for m, a in zip(g["minute"], g["added_time"])]
    g["half"] = [half_of_bin(b) for b in g["bin"]]
    cols = ["match_id", "sofascore_id", "side", "minute", "added_time", "bin", "half", "goal_type"]
    for c in reversed(extra):
        cols.insert(2, c)
    tl = g[cols].sort_values("match_id", kind="stable").reset_index(drop=True)  # source order kept inside a match
    return tl, universe


def build_goal_timeline(force: bool = False):
    """Returns (timeline, rebuilt). Rebuilds only when one of its two inputs is
    newer than the watermark stored IN the timeline (source_mtime column) —
    never compares against the cache's own mtime (CLAUDE.md cache rule).

    Both inputs: the incidents AND the id mapping they are joined through. On
    the incidents alone, a mapping that gained ten seasons left the timeline
    at the 2,124 matches the older mapping knew (2026-12-05)."""
    src_mtime = max(os.stat(INCIDENTS_PATH).st_mtime, os.stat(MAPPING_PATH).st_mtime)
    if TIMELINE_PATH.exists() and not force:
        cached = pd.read_parquet(TIMELINE_PATH)
        wm = cached.attrs.get("source_mtime") if hasattr(cached, "attrs") else None
        if wm is None and "source_mtime" in cached.columns and len(cached):
            wm = float(cached["source_mtime"].iloc[0])
        if wm is not None and wm >= src_mtime:
            return cached, False
    tl, universe = timeline_from_frames(pd.read_parquet(INCIDENTS_PATH), pd.read_parquet(MAPPING_PATH))
    tl["source_mtime"] = src_mtime
    TIMELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # the universe (incl. goalless matches) travels beside the timeline
    uni = universe if isinstance(universe, pd.DataFrame) else pd.DataFrame({"match_id": universe})
    # Both files are written beside their place, then renamed one after the
    # other, the timeline last: it holds the watermark, so a run that dies
    # between the two leaves the old watermark and both are built again. They
    # were two plain to_parquet calls while this ran by hand; it runs from the
    # weekly job, the retrain and a rollback now, beside a settlement job that
    # reads the timeline every five minutes (a half-written file, or a new
    # timeline beside the old universe for as long as the second write took).
    staged = [
        (unique_tmp_path(path), path)
        for path in (TIMELINE_PATH.with_name("goal_timeline_universe.parquet"), TIMELINE_PATH)
    ]
    try:
        for (tmp, _), frame in zip(staged, (uni, tl)):
            frame.to_parquet(tmp, index=False)
        for tmp, dest in staged:
            os.replace(tmp, dest)
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
    return tl, True


def load_universe(league: str | None = "serie_a") -> list:
    """Canonical ids with ANY incident row, one league at a time — the timeline
    holds BOTH leagues (mapping is 7,998 SA + 7,999 EPL) and a profile fitted on
    the mix is neither league's (first fit did exactly that, 2026-09-05)."""
    p = TIMELINE_PATH.with_name("goal_timeline_universe.parquet")
    if not p.exists():
        return []
    u = pd.read_parquet(p)
    if league and "league" in u.columns:
        u = u[u["league"] == league]
    return u["match_id"].tolist()


# ================================================================== paths ==
def _empty_paths(n: int) -> dict:
    return {"goals_h": np.zeros((n, N_BINS), dtype=np.int8), "goals_a": np.zeros((n, N_BINS), dtype=np.int8)}


def _finish_paths(p: dict) -> dict:
    gh, ga = p["goals_h"].astype(np.int32), p["goals_a"].astype(np.int32)
    ch, ca = np.cumsum(gh, axis=1), np.cumsum(ga, axis=1)
    lead = ch - ca
    p["home_final"], p["away_final"] = ch[:, -1], ca[:, -1]
    p["ht_home"], p["ht_away"] = ch[:, BIN_1H_STOPPAGE], ca[:, BIN_1H_STOPPAGE]
    p["max_lead_home"] = np.maximum(lead.max(axis=1), 0)
    p["max_lead_away"] = np.maximum((-lead).max(axis=1), 0)
    p["lead_at_15"] = lead[:, 14]
    any_goal = (gh + ga) > 0
    first = np.where(any_goal.any(axis=1), any_goal.argmax(axis=1), -1)
    p["first_goal_bin"] = first
    rows = np.arange(len(first))
    fh = np.where(first >= 0, gh[rows, np.maximum(first, 0)] > 0, False)
    p["first_goal_side"] = np.where(first < 0, 0, np.where(fh, 1, 2))  # 0 none, 1 home, 2 away
    p["goals_1h"] = ch[:, BIN_1H_STOPPAGE] + ca[:, BIN_1H_STOPPAGE]
    p["goals_2h"] = (p["home_final"] + p["away_final"]) - p["goals_1h"]
    tot = gh + ga
    p["goal_0_15"] = tot[:, 0:15].sum(axis=1) > 0
    p["goal_76_90"] = tot[:, 76:91].sum(axis=1) > 0  # minutes 76..90 (bins 76..90)
    p["goal_2h_stoppage"] = tot[:, BIN_2H_STOPPAGE] > 0
    return p


def paths_from_timeline(tl: pd.DataFrame, match_ids: list) -> dict:
    """The REAL paths, in the same array layout the simulator produces, so one
    market function grades both."""
    idx = {m: i for i, m in enumerate(match_ids)}
    p = _empty_paths(len(match_ids))
    sub = tl[tl["match_id"].isin(idx)]
    for m, side, b in zip(sub["match_id"], sub["side"], sub["bin"]):
        arr = p["goals_h"] if side == "home" else p["goals_a"]
        arr[idx[m], b] += 1
    p["match_id"] = list(match_ids)
    return _finish_paths(p)


# ================================================================= profile ==
def default_profile() -> dict:
    """Flat hazard with the measured Serie A stoppage mass (1H 2.1%, 2H 6.3% of
    goals, 3,388 matches, 2026-09-05) and no score-state effect. Used when no
    fitted profile exists; the fitted one replaces it."""
    w = np.ones(N_BINS)
    w[BIN_1H_STOPPAGE] = 0.0
    w[BIN_2H_STOPPAGE] = 0.0
    w = w / w.sum() * (1 - 0.021 - 0.063)
    w[BIN_1H_STOPPAGE] = 0.021
    w[BIN_2H_STOPPAGE] = 0.063
    return {
        "hazard": w.tolist(),
        "state_mult": {
            "home": {"trail": 1.0, "level": 1.0, "lead": 1.0},
            "away": {"trail": 1.0, "level": 1.0, "lead": 1.0},
        },
        "total": {"mu": 2.65, "beta": 0.0, "xt_mean": 2.68},
        "fitted_on": None,
        "n_matches": 0,
        "red_mult": None,
    }


def measure_red_card_effect(league: str = "serie_a") -> dict:
    """Goal-rate multipliers after the FIRST red card of a match, for the
    ten-man side and its opponent: observed goals after the card over the
    goals the league's per-side per-bin rate expected in the remaining bins.
    Serie A 2017-26 (2026-09-05): n=606, short 0.62, opponent 1.53; split-half
    0.64/1.71 vs 0.67/1.52. Written into the profile as ``red_mult`` by
    ``--measure-red``; ``simulate_from_state`` applies it per red card."""
    from datetime import datetime, timezone

    inc = pd.read_parquet(INCIDENTS_PATH)
    tl = pd.read_parquet(TIMELINE_PATH)
    uni = pd.read_parquet(TIMELINE_PATH.with_name("goal_timeline_universe.parquet"))
    mp = pd.read_parquet(MAPPING_PATH)
    canon = set(uni[uni.league == league].match_id)
    n_all = len(canon)
    ids = set(mp[mp.match_id.isin(canon)].sofascore_id.dropna().astype(int))
    g = tl[tl.league == league]
    reds = inc[
        (inc.incident_type == "card") & (inc.incident_class.isin(["red", "yellowRed"])) & (inc.match_id.isin(ids))
    ].copy()
    reds["bin"] = [bin_of(m, a) for m, a in zip(reds.minute, reds.added_time.fillna(0))]
    first = reds.sort_values("bin").groupby("match_id").first()
    rate = {
        side: np.array([(g[(g.side == side) & (g.bin == b)].shape[0]) / max(n_all, 1) for b in range(N_BINS)])
        for side in ("home", "away")
    }
    obs = {"short": 0.0, "opp": 0.0}
    exp = {"short": 0.0, "opp": 0.0}
    for mid, row in first.iterrows():
        b = int(row.bin)
        gm = g[(g.sofascore_id == mid) & (g.bin > b)]
        short, opp = ("home", "away") if row.is_home else ("away", "home")
        obs["short"] += int((gm.side == short).sum())
        obs["opp"] += int((gm.side == opp).sum())
        exp["short"] += float(rate[short][b + 1 :].sum())
        exp["opp"] += float(rate[opp][b + 1 :].sum())
    if len(first) < 100 or exp["short"] <= 0 or exp["opp"] <= 0:
        return {"short": 1.0, "opp": 1.0, "n_matches": int(len(first)), "measured_on": None}
    return {
        "short": round(obs["short"] / exp["short"], 3),
        "opp": round(obs["opp"] / exp["opp"], 3),
        "n_matches": int(len(first)),
        "goals_after": {"short": int(obs["short"]), "opp": int(obs["opp"])},
        "measured_on": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "league": league,
    }


def fit_profile(tl: pd.DataFrame, universe: list, seasons: list | None = None, xg: pd.DataFrame | None = None) -> dict:
    """Hazard = smoothed share of goals per bin; state multipliers = goals per
    exposure-bin in (trail / level / lead) relative to level, per side;
    total = a one-slope regression of real goals on the frame's xG sum.

    Why the total is NOT the xG sum: measured 2026-09-05 on 2023-26 (n=1,135),
    corr(xg_home+xg_away, goals) = 0.06 while corr(xg_home−xg_away, goal diff)
    = 0.37. The frame's Poisson xG carries the RATIO between the sides and
    almost nothing about the TOTAL (std 0.77, range 0.2–7.2, all noise), so
    feeding it as intensity lost to the base rate on every totals market
    (over_2_5 skill −0.068, over_5_5 −0.22). The simulator therefore takes the
    split from xG and the total from this regression (≈ base rate, beta≈0.05),
    and in serving the O/U CatBoost's P(over 2.5) rescales the total again."""
    # `universe` must already be scoped (league, seasons): it is the population,
    # goalless matches included. Intersecting it with the timeline would drop
    # every 0-0 and inflate every base rate, so `seasons` only trims the goals.
    if seasons is not None and "season" in tl.columns:
        tl = tl[tl["season"].isin(seasons)]
    mids = list(universe)
    if not mids:
        return default_profile()
    p = paths_from_timeline(tl, mids)
    tot = (p["goals_h"] + p["goals_a"]).astype(float)
    counts = tot.sum(axis=0)
    # 5-bin moving average inside each regular half; stoppage bins untouched
    sm = counts.copy()
    for lo, hi in ((0, 45), (46, 91)):
        seg = counts[lo:hi]
        k = np.ones(5) / 5
        sm[lo:hi] = np.convolve(np.pad(seg, 2, mode="edge"), k, mode="valid")
    hazard = sm / sm.sum() if sm.sum() > 0 else np.asarray(default_profile()["hazard"])
    # score state before each bin
    ch = np.cumsum(p["goals_h"], axis=1)
    ca = np.cumsum(p["goals_a"], axis=1)
    lead_before = np.zeros_like(ch)
    lead_before[:, 1:] = (ch - ca)[:, :-1]
    mult = {}
    for side, goals, sign in (("home", p["goals_h"], 1), ("away", p["goals_a"], -1)):
        rel = sign * lead_before
        out = {}
        for name, mask in (("trail", rel < 0), ("level", rel == 0), ("lead", rel > 0)):
            expo = (mask * hazard[None, :]).sum()  # hazard-weighted exposure
            out[name] = float(goals[mask].sum() / expo) if expo > 0 else float("nan")
        lvl = out["level"] if out["level"] and out["level"] == out["level"] else 1.0
        mult[side] = {k: (round(v / lvl, 4) if v == v else 1.0) for k, v in out.items()}
        mult[side]["level"] = 1.0
    total = default_profile()["total"]
    if xg is not None and len(xg):
        sub = xg[xg["match_id"].isin(mids)]
        pos = {m: i for i, m in enumerate(mids)}
        rows = [pos[m] for m in sub["match_id"]]
        xt = (sub["poisson_home_xg"] + sub["poisson_away_xg"]).to_numpy(float)
        g = (p["home_final"][rows] + p["away_final"][rows]).astype(float)
        if len(xt) > 50 and xt.std() > 0:
            beta = float(np.cov(xt, g, bias=True)[0, 1] / xt.var())
            total = {"mu": round(float(g.mean()), 4), "beta": round(beta, 4), "xt_mean": round(float(xt.mean()), 4)}
    return {"hazard": hazard.tolist(), "state_mult": mult, "total": total, "fitted_on": seasons, "n_matches": len(mids)}


def load_profile() -> dict:
    if PROFILE_PATH.exists():
        return json.loads(PROFILE_PATH.read_text())
    return default_profile()


def _frame_xg() -> pd.DataFrame | None:
    """The frame's strength-based Poisson xG: the regressor of the profile's
    total (``fit_profile``), nothing else. None with no frame on file."""
    if not FRAME_PATH.exists():
        return None
    return pd.read_parquet(FRAME_PATH, columns=["match_id", "poisson_home_xg", "poisson_away_xg"]).dropna()


def write_profile(measure_red: bool = True) -> dict:
    """Fit the profile on every Serie A season of the timeline and write it.
    The red-card multipliers are measured again with it, or kept from the file
    (``measure_red`` False)."""
    tl, _ = build_goal_timeline()
    prof = fit_profile(tl, load_universe("serie_a"), xg=_frame_xg())
    if measure_red:
        prof["red_mult"] = measure_red_card_effect("serie_a")
    elif PROFILE_PATH.exists():
        prof["red_mult"] = (json.loads(PROFILE_PATH.read_text()) or {}).get("red_mult")
    prof.pop("stoppage_survival", None)
    prof["stoppage"] = measure_stoppage()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(PROFILE_PATH, prof, indent=1)
    return prof


# =============================================================== simulate ==
def _simulate_k(
    xg_h: float,
    xg_a: float,
    prof: dict,
    n: int,
    seed: int,
    k: float,
    start_bin: int = 0,
    score: tuple[int, int] = (0, 0),
    red: tuple[int, int] = (0, 0),
) -> dict:
    """Sample n paths from ``start_bin`` with ``score`` already on the board
    (the goals already scored sit in bin 0 so every cumulative read — HT,
    lead, final — stays consistent). start_bin=0 / (0, 0) is the pre-match
    simulation."""
    rng = np.random.default_rng(seed)
    w = np.asarray(prof["hazard"], dtype=float)
    mh, ma = prof["state_mult"]["home"], prof["state_mult"]["away"]
    p = _empty_paths(n)
    sh0, sa0 = int(score[0]), int(score[1])
    if sh0 or sa0:
        p["goals_h"][:, 0] = sh0
        p["goals_a"][:, 0] = sa0
    lead = np.full(n, sh0 - sa0, dtype=np.int32)
    tot = prof.get("total")
    if tot and (xg_h + xg_a) > 0:
        xt = xg_h + xg_a
        lam_tot = max(0.2, tot["mu"] + tot["beta"] * (xt - tot["xt_mean"]))
        xg_h, xg_a = lam_tot * xg_h / xt, lam_tot * xg_a / xt
    mh_arr = np.array([mh["trail"], mh["level"], mh["lead"]])
    ma_arr = np.array([ma["trail"], ma["level"], ma["lead"]])
    rm = prof.get("red_mult") or {}
    if rm.get("short") and (red[0] or red[1]):
        # measured: the ten-man side scores at `short`× its rate, the opponent at `opp`×
        xg_h *= rm["short"] ** int(red[0]) * rm["opp"] ** int(red[1])
        xg_a *= rm["short"] ** int(red[1]) * rm["opp"] ** int(red[0])
    for b in range(max(0, int(start_bin)), N_BINS):
        sh = np.sign(lead) + 1  # 0 trail, 1 level, 2 lead (home view)
        sa = 2 - sh  # away view is the mirror
        lam_h = k * xg_h * w[b] * mh_arr[sh]
        lam_a = k * xg_a * w[b] * ma_arr[sa]
        gh = rng.poisson(lam_h) if xg_h > 0 else np.zeros(n, dtype=np.int64)
        ga = rng.poisson(lam_a) if xg_a > 0 else np.zeros(n, dtype=np.int64)
        p["goals_h"][:, b] = gh
        p["goals_a"][:, b] = ga
        lead += gh - ga
    return p


def simulate(
    xg_h: float, xg_a: float, prof: dict | None = None, n: int = 20000, seed: int = 0, p_over_2_5: float | None = None
) -> dict:
    """Sample n paths. With p_over_2_5, solve the scalar k (bisection, same seed
    each evaluation) so P(total ≥ 3) matches the served O/U number."""
    prof = prof or load_profile()
    k = 1.0
    saturated = False
    achieved = None
    if p_over_2_5 is not None and (xg_h + xg_a) > 0:

        def _over(kk: float) -> float:
            pp = _simulate_k(xg_h, xg_a, prof, n, seed, kk)
            return float(((pp["goals_h"].sum(axis=1) + pp["goals_a"].sum(axis=1)) >= 3).mean())

        lo, hi = K_BOUNDS
        over_lo, over_hi = _over(lo), _over(hi)
        if p_over_2_5 <= over_lo or p_over_2_5 >= over_hi:
            # Outside the physically sensible range (k in K_BOUNDS spans roughly
            # P(over 2.5) 0.08..0.93 at a 2.7-goal total). Pin to the bound and
            # SAY so: a silent pin would serve every lead market off a total
            # the O/U model never asked for.
            k = lo if p_over_2_5 <= over_lo else hi
            achieved = over_lo if k == lo else over_hi
            saturated = True
            log.warning(
                "goal_process calibration saturated: target P(over 2.5)=%.3f outside [%.3f, %.3f] at k in %s",
                p_over_2_5,
                over_lo,
                over_hi,
                K_BOUNDS,
            )
        else:
            for _ in range(18):
                mid = (lo + hi) / 2
                over = _over(mid)
                if abs(over - p_over_2_5) < 0.003:
                    lo = hi = mid
                    achieved = over
                    break
                if over < p_over_2_5:
                    lo = mid
                else:
                    hi = mid
            k = (lo + hi) / 2
    p = _simulate_k(xg_h, xg_a, prof, n, seed, k)
    p["calibration_k"] = float(k)
    p["calibration_saturated"] = saturated
    p["calibration_target"] = p_over_2_5
    p["calibration_achieved"] = achieved
    return _finish_paths(p)


def simulate_from_state(
    xg_h: float,
    xg_a: float,
    minute: int,
    score: tuple[int, int],
    prof: dict | None = None,
    k: float = 1.0,
    added_time: int = 0,
    n: int = 6000,
    seed: int = 0,
    red: tuple[int, int] = (0, 0),
) -> dict:
    """The match from HERE: paths that start at ``minute`` with ``score`` on the
    board, the same hazard, score-state multipliers and calibration scalar k
    the pre-match simulation used; ``red`` = red cards (home, away) already
    shown, applied through the profile's measured ``red_mult`` (a profile
    without one ignores them and ``red_cards_modelled`` says so)."""
    prof = prof or load_profile()
    b = bin_of(min(max(int(minute), 0), 90), added_time)
    if int(minute) >= 90 and added_time == 0:
        b = 90
    p = _simulate_k(xg_h, xg_a, prof, n, seed, k, start_bin=b, score=score, red=red)
    p["calibration_k"] = float(k)
    p["start_bin"] = int(b)
    p["red_cards_modelled"] = bool((prof.get("red_mult") or {}).get("short"))
    return _finish_paths(p)


# ============================================================ exact (live) ==
# The live page needs the same process as ``simulate_from_state`` without its
# Monte Carlo noise: at 6,000 paths a probability moves by up to ±1.3 points
# between two ticks with nothing happening on the pitch. The score-state
# multipliers depend only on the sign of the lead, so the joint law of the
# goals still to come is carried forward exactly, bin by bin, on a grid of
# (home goals added, away goals added). A few milliseconds per state.

LIVE_GOAL_CAP = 12  # goals added per side the grid holds; mass beyond is kept in the last cell
_PER_BIN_MAX = 4  # goals one side scores inside one minute-bin (P(≥5) < 1e-9 at the fitted rates)
PERIODS = ("1H", "HT", "2H", "FT")


STOPPAGE_SEASONS = 4  # the latest seasons on file: stoppage time has grown (2H mean +5.25' in 2019-23, +5.8' since)
STOPPAGE_MIN_REACHED = 30  # matches that reached an added minute for its goal rate to be read; beyond it the last one is held


def measure_stoppage(seasons: int = STOPPAGE_SEASONS) -> dict:
    """How long each half's stoppage lasts and when its goals fall, per match,
    from ESPN's key events (``data/external/espn/summaries``): the half's end
    ("Halftime" at 45'+L', "End Regular Time" at 90'+L') and every scoring
    play shown at 45'+a' / 90'+a'. For each added minute ``a``: ``goals`` =
    goals scored in it, ``reached`` = matches whose stoppage lasted to it
    (L >= a). Once the clock reads 90'+a' the match is known to be still on,
    so what is left of the stoppage is the goals at a or later over the
    matches that reached a (``stoppage_remaining``), not over every match:
    the first version divided by every stoppage goal and put a match still
    running at +7' at a 0.9% chance of another goal (measured: about 3% per
    added minute while it lasts). Measured 2026-12-07 on 2023-24 to 2026-27:
    1,277 matches, 2nd-half stoppage mean 5.8 minutes."""
    import glob
    import gzip
    from datetime import datetime, timezone

    root = DATA_DIR / "external" / "espn" / "summaries"
    folders = sorted(p for p in root.iterdir() if p.is_dir())[-seasons:] if root.exists() else []
    clock = re.compile(r"(\d+)'(?:\+(\d+)')?")
    lengths: dict[int, list[int]] = {1: [], 2: []}
    goals: dict[int, dict[int, int]] = {1: {}, 2: {}}
    for folder in folders:
        for f in glob.glob(str(folder / "*.json.gz")):
            try:
                with gzip.open(f) as fh:
                    events = json.load(fh).get("keyEvents") or []
            except (OSError, ValueError):
                continue
            end: dict[int, int] = {}
            scored: list[tuple[int, int]] = []
            for k in events:
                m = clock.match(((k.get("clock") or {}).get("displayValue")) or "")
                if not m:
                    continue
                kind = (k.get("type") or {}).get("type")
                added = int(m.group(2) or 0)
                if kind == "halftime":
                    end[1] = added
                elif kind == "end-regular-time":
                    end[2] = added
                elif k.get("scoringPlay") and added:
                    scored.append((1 if int(m.group(1)) == 45 else 2, added))
            if len(end) < 2 or end[1] > 20 or end[2] > 25:  # no end on file, or a suspended match
                continue
            for h in (1, 2):
                lengths[h].append(end[h])
            for h, a in scored:
                if a <= end[h]:
                    goals[h][a] = goals[h].get(a, 0) + 1
    out: dict = {
        "measured_on": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "seasons": [p.name for p in folders],
    }
    for h, name in ((1, "1h"), (2, "2h")):
        n = len(lengths[h])
        if n < 300:
            out[name] = None
            continue
        top = max(lengths[h])
        out[name] = {
            "matches": n,
            "mean_length": round(sum(lengths[h]) / n, 2),
            "goals": [goals[h].get(a, 0) for a in range(1, top + 1)],
            "reached": [sum(1 for x in lengths[h] if x >= a) for a in range(1, top + 1)],
        }
    return out


def stoppage_remaining(table: dict, added: int, frac: float = 0.0) -> float:
    """The share of an average match's stoppage goals still to come in a match
    whose clock reads +``added`` (``frac`` of that minute played): the half's
    stoppage goal rate per minute played (all its goals over all the added
    minutes the matches reached: 2nd half 0.030, about level from +1' to +6')
    times the minutes a match that reached +``added`` still has (the minutes
    after it reached by those matches, over how many reached it), against an
    average match's stoppage goals. Above 1 once a stoppage is long. A rate
    per added minute read minute by minute is noise past +8' (11 goals in 80
    matches at +9' and later). Past the last minute ``STOPPAGE_MIN_REACHED``
    matches reached, that minute's number is held."""
    g, r, n = table["goals"], table["reached"], table["matches"]
    played = sum(r)
    if not (n and played and sum(g)):
        return 1.0
    rate = sum(g) / played
    usable = [a for a in range(1, len(r) + 1) if r[a - 1] >= STOPPAGE_MIN_REACHED]
    a = max(1, min(int(added), usable[-1] if usable else 1))
    minutes_left = sum(r[a - 1 :]) / r[a - 1] - min(max(frac, 0.0), 1.0)
    return max(rate * minutes_left, 0.0) / (sum(g) / n)


def remaining_hazard(
    prof: dict, period: str, minute: int = 0, added_time: int = 0, seconds_into_minute: float = 0.0
) -> tuple[np.ndarray, str]:
    """The hazard still to come, bin by bin, for a match at this point.

    ``minute`` / ``added_time`` are the clock as shown ("67'" is the 67th
    minute, bin 66; "90'+3'" is the 3rd added minute), ``seconds_into_minute``
    how long the clock has shown it (0-60). Half time leaves the whole second
    half; full time leaves nothing. The current regular bin keeps the share of
    the minute not yet played; a stoppage bin keeps the measured share of its
    goals still to come (``stoppage`` in the profile, ``stoppage_remaining``), or all of it
    with none measured. Returns (weights, how the stoppage was treated)."""
    w = np.asarray(prof["hazard"], dtype=float).copy()
    frac = min(max(float(seconds_into_minute) / 60.0, 0.0), 1.0)
    if period == "FT":
        return np.zeros_like(w), "over"
    if period == "HT":
        w[: BIN_1H_STOPPAGE + 1] = 0.0
        return w, "n/a"
    minute = int(max(minute, 0))
    added_time = int(max(added_time, 0))
    if period == "1H":
        minute = min(minute, 45)
    elif period == "2H":
        minute = min(max(minute, 46), 90)
    b = bin_of(minute, added_time) if minute > 0 else 0
    w[:b] = 0.0
    stoppage = "n/a"
    if b in (BIN_1H_STOPPAGE, BIN_2H_STOPPAGE):
        table = (prof.get("stoppage") or {}).get("1h" if b == BIN_1H_STOPPAGE else "2h")
        if table:
            w[b] *= stoppage_remaining(table, max(added_time, 1), frac)
            stoppage = "measured"
        else:
            stoppage = "unmeasured"
    else:
        w[b] *= 1.0 - frac
    return w, stoppage


def _pois_pmf(lam: np.ndarray, kmax: int) -> np.ndarray:
    """P(N = 0..kmax) for each rate in ``lam``; the tail beyond kmax is folded into kmax."""
    out = np.empty((kmax + 1,) + lam.shape)
    out[0] = np.exp(-lam)
    for k in range(1, kmax + 1):
        out[k] = out[k - 1] * lam / k
    out[kmax] += np.clip(1.0 - out.sum(axis=0), 0.0, None)
    return out


def _side_rates(xg_h: float, xg_a: float, prof: dict, k: float, red: tuple[int, int]) -> tuple[float, float]:
    """Per-side intensity after the profile's total regression and the red
    cards on the board: the same arithmetic as ``_simulate_k``."""
    tot = prof.get("total")
    if tot and (xg_h + xg_a) > 0:
        xt = xg_h + xg_a
        lam_tot = max(0.2, tot["mu"] + tot["beta"] * (xt - tot["xt_mean"]))
        xg_h, xg_a = lam_tot * xg_h / xt, lam_tot * xg_a / xt
    rm = prof.get("red_mult") or {}
    if rm.get("short") and (red[0] or red[1]):
        xg_h *= rm["short"] ** int(red[0]) * rm["opp"] ** int(red[1])
        xg_a *= rm["short"] ** int(red[1]) * rm["opp"] ** int(red[0])
    return k * xg_h, k * xg_a


def exact_from_state(
    xg_h: float,
    xg_a: float,
    score: tuple[int, int],
    prof: dict | None = None,
    k: float = 1.0,
    red: tuple[int, int] = (0, 0),
    period: str = "2H",
    minute: int = 0,
    added_time: int = 0,
    seconds_into_minute: float = 0.0,
    lines: tuple = (0.5, 1.5, 2.5, 3.5, 4.5, 5.5),
) -> dict:
    """Exact probabilities of the match from this state: the process
    ``simulate_from_state`` samples, carried forward on the full grid instead.

    Returns the final 1X2, P(over) on each total line, who scores next
    (home / away / none) and the goals still expected. Same inputs as the
    simulator (xG split and k from the baseline, the profile's total
    regression, state multipliers and measured red-card effect) plus the
    period and the seconds the clock has shown its minute."""
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}")
    prof = prof or load_profile()
    w, stoppage = remaining_hazard(prof, period, minute, added_time, seconds_into_minute)
    rh, ra = _side_rates(float(xg_h), float(xg_a), prof, float(k), (int(red[0]), int(red[1])))
    sh0, sa0 = int(score[0]), int(score[1])
    G = LIVE_GOAL_CAP
    mh, ma = prof["state_mult"]["home"], prof["state_mult"]["away"]
    mh_arr = np.array([mh["trail"], mh["level"], mh["lead"]], dtype=float)
    ma_arr = np.array([ma["trail"], ma["level"], ma["lead"]], dtype=float)
    i = np.arange(G + 1)[:, None]
    j = np.arange(G + 1)[None, :]
    cls = (np.sign((sh0 - sa0) + i - j) + 1).astype(int)  # 0 trail / 1 level / 2 lead, home's view
    mult_h = mh_arr[cls]
    mult_a = ma_arr[2 - cls]
    P = np.zeros((G + 1, G + 1))
    P[0, 0] = 1.0
    K = _PER_BIN_MAX
    for b in np.nonzero(w > 0)[0]:
        ph = _pois_pmf(rh * w[b] * mult_h, K)  # (K+1, G+1, G+1)
        pa = _pois_pmf(ra * w[b] * mult_a, K)
        new = np.zeros_like(P)
        for gh in range(K + 1):
            for ga in range(K + 1):
                contrib = P * ph[gh] * pa[ga]
                if gh == 0 and ga == 0:
                    new += contrib
                    continue
                # shift by (gh, ga); what falls off the grid stays in the last row / column
                sh = np.zeros_like(P)
                sh[gh:, ga:] = contrib[: G + 1 - gh, : G + 1 - ga]
                if gh:
                    sh[G, ga:] += contrib[G + 1 - gh :, : G + 1 - ga].sum(axis=0)
                if ga:
                    sh[gh:, G] += contrib[: G + 1 - gh, G + 1 - ga :].sum(axis=1)
                if gh and ga:
                    sh[G, G] += contrib[G + 1 - gh :, G + 1 - ga :].sum()
                new += sh
        P = new
    P /= P.sum()
    diff = (sh0 + i) - (sa0 + j)
    total = (sh0 + sa0) + i + j
    out = {
        "1x2": {"home": float(P[diff > 0].sum()), "draw": float(P[diff == 0].sum()), "away": float(P[diff < 0].sum())},
        "totals": {str(line): float(P[total > line].sum()) for line in lines},
        "goals_to_come": float((P * (i + j)).sum()),
    }
    # next goal: until the first one the lead (and so every rate) is fixed
    c0 = int(np.sign(sh0 - sa0) + 1)
    lh = rh * w * mh_arr[c0]
    la = ra * w * ma_arr[2 - c0]
    lt = lh + la
    alive = np.exp(-np.concatenate([[0.0], np.cumsum(lt)[:-1]]))
    hit = alive * (1.0 - np.exp(-lt))
    share = np.divide(lh, lt, out=np.zeros_like(lt), where=lt > 0)
    p_home = float((hit * share).sum())
    p_away = float((hit * (1.0 - share)).sum())
    out["next_goal"] = {"home": p_home, "away": p_away, "none": max(0.0, 1.0 - p_home - p_away)}
    out["stoppage"] = stoppage
    out["red_cards_modelled"] = bool((prof.get("red_mult") or {}).get("short"))
    return out


def _poisson_1x2(lh: float, la: float, cap: int = 10) -> tuple[float, float, float]:
    """Independent-Poisson P(home, draw, away) — only used to read a split off the market."""
    from math import exp, factorial

    ph = [exp(-lh) * lh**i / factorial(i) for i in range(cap)]
    pa = [exp(-la) * la**j / factorial(j) for j in range(cap)]
    h = d = a = 0.0
    for i in range(cap):
        for j in range(cap):
            v = ph[i] * pa[j]
            if i > j:
                h += v
            elif i == j:
                d += v
            else:
                a += v
    return h, d, a


def market_profile(
    h2h_probs: dict, p_over_2_5: float | None, prof: dict | None = None, n: int = 6000, seed: int = 0
) -> dict:
    """Simulator inputs implied by the PRE-MATCH market: the xG split that
    reproduces the de-vigged 1X2 under independent Poisson at the total the
    O/U 2.5 price implies, then k solved so the simulated P(over 2.5) matches
    that price. Used where no model xG is archived (the in-play backtest on
    stored snapshots) — the question there is whether the simulator's
    conditioning on score+minute beats the books' own in-play repricing given
    the SAME pre-match information."""
    prof = prof or load_profile()
    ph, pa = float(h2h_probs["home"]), float(h2h_probs["away"])
    # total from P(over 2.5) under Poisson: invert P(N >= 3) on a grid
    from math import exp

    target = p_over_2_5 if p_over_2_5 is not None else 0.52
    lam_tot, best = 2.6, 9.0
    for cand in np.arange(1.2, 4.6, 0.02):
        pov = 1 - exp(-cand) * (1 + cand + cand**2 / 2)
        if abs(pov - target) < best:
            best, lam_tot = abs(pov - target), float(cand)
    share, best = 0.5, 9.0
    for cand in np.arange(0.15, 0.86, 0.01):
        h, _, a = _poisson_1x2(lam_tot * cand, lam_tot * (1 - cand))
        err = abs(h - ph) + abs(a - pa)
        if err < best:
            best, share = err, float(cand)
    xg_h, xg_a = lam_tot * share, lam_tot * (1 - share)
    sim = simulate(xg_h, xg_a, prof, n=n, seed=seed, p_over_2_5=p_over_2_5)
    return {
        "xg_h": round(xg_h, 4),
        "xg_a": round(xg_a, 4),
        "k": sim["calibration_k"],
        "saturated": sim["calibration_saturated"],
        "lam_tot": round(lam_tot, 3),
        "split_err": round(float(best), 4),
    }


# ================================================================ markets ==
def market_outcomes(p: dict) -> dict:
    """0/1 arrays per market, one per path. Works on real and simulated paths."""
    hf, af = p["home_final"], p["away_final"]
    hw, aw = hf > af, af > hf
    o = {
        "home_win": hw,
        "draw": hf == af,
        "away_win": aw,
        "vince_o_quasi_home_1": hw | (p["max_lead_home"] >= 1),
        "vince_o_quasi_home_2": hw | (p["max_lead_home"] >= 2),
        "vince_o_quasi_away_1": aw | (p["max_lead_away"] >= 1),
        "vince_o_quasi_away_2": aw | (p["max_lead_away"] >= 2),
        "ht_home": p["ht_home"] > p["ht_away"],
        "ht_draw": p["ht_home"] == p["ht_away"],
        "ht_away": p["ht_away"] > p["ht_home"],
        "1h_over_0_5": p["goals_1h"] >= 1,
        "1h_over_1_5": p["goals_1h"] >= 2,
        "1h_btts": (p["ht_home"] >= 1) & (p["ht_away"] >= 1),
        "ht_dc_1x": p["ht_home"] >= p["ht_away"],
        "ht_dc_x2": p["ht_away"] >= p["ht_home"],
        "ht_dc_12": p["ht_home"] != p["ht_away"],
        "2h_over_0_5": p["goals_2h"] >= 1,
        "2h_over_1_5": p["goals_2h"] >= 2,
        "goal_both_halves": (p["goals_1h"] >= 1) & (p["goals_2h"] >= 1),
        "goal_0_15": p["goal_0_15"],
        "goal_76_90": p["goal_76_90"],
        "goal_2h_stoppage": p["goal_2h_stoppage"],
        "lead_15_home": p["lead_at_15"] > 0,
        "lead_15_level": p["lead_at_15"] == 0,
        "lead_15_away": p["lead_at_15"] < 0,
        "first_goal_home": p["first_goal_side"] == 1,
        "first_goal_away": p["first_goal_side"] == 2,
        "no_goal": p["first_goal_side"] == 0,
        "over_5_5": (hf + af) >= 6,
        "over_6_5": (hf + af) >= 7,
        "over_2_5": (hf + af) >= 3,
    }
    hd = np.where(hw, 0, np.where(aw, 2, 1))
    ht = np.where(o["ht_home"], 0, np.where(o["ht_away"], 2, 1))
    for i, a in enumerate("HDA"):
        for j, b in enumerate("HDA"):
            o[f"htft_{a}{b}"] = (ht == i) & (hd == j)
    return {k: v.astype(float) for k, v in o.items()}


def market_probs(p: dict) -> dict:
    return {k: float(v.mean()) for k, v in market_outcomes(p).items()}


# Italian names exactly as the bookmaker lists them AND exactly as the Poisson
# artifact rows already served by web/match_markets.py spell them, so a
# simulator row REPLACES the independent-Poisson row for the same bet instead
# of sitting beside it. (group, bet_type, selection, complement_selection)
MARKET_LABELS = {
    "vince_o_quasi_home_1": ("Principali", "Vince o quasi", "Casa 1x sì", None),
    "vince_o_quasi_home_2": ("Principali", "Vince o quasi", "Casa 2x sì", None),
    "vince_o_quasi_away_1": ("Principali", "Vince o quasi", "Ospite 1x sì", None),
    "vince_o_quasi_away_2": ("Principali", "Vince o quasi", "Ospite 2x sì", None),
    "ht_home": ("Tempi", "1° tempo 1x2", "1", None),
    "ht_draw": ("Tempi", "1° tempo 1x2", "X", None),
    "ht_away": ("Tempi", "1° tempo 1x2", "2", None),
    "1h_over_0_5": ("Tempi", "1° tempo under/over", "Over 0.5", "Under 0.5"),
    "1h_over_1_5": ("Tempi", "1° tempo under/over", "Over 1.5", "Under 1.5"),
    "1h_btts": ("Tempi", "Goal 1° tempo", "Sì", "No"),
    "ht_dc_1x": ("Tempi", "Doppia chance 1° tempo", "1X", None),
    "ht_dc_x2": ("Tempi", "Doppia chance 1° tempo", "X2", None),
    "ht_dc_12": ("Tempi", "Doppia chance 1° tempo", "12", None),
    "2h_over_0_5": ("Tempi", "2° tempo under/over", "Over 0.5", "Under 0.5"),
    "2h_over_1_5": ("Tempi", "2° tempo under/over", "Over 1.5", "Under 1.5"),
    "goal_both_halves": ("Goal", "Gol in entrambi i tempi", "Sì", "No"),
    "goal_0_15": ("Minuti", "Gol nei primi 15 minuti", "Sì", "No"),
    "goal_76_90": ("Minuti", "Gol dal 76' al 90'", "Sì", "No"),
    "goal_2h_stoppage": ("Minuti", "Gol nel recupero 2° tempo", "Sì", "No"),
    "lead_15_home": ("Minuti", "Minuti 1x2 (15')", "1", None),
    "lead_15_level": ("Minuti", "Minuti 1x2 (15')", "X", None),
    "lead_15_away": ("Minuti", "Minuti 1x2 (15')", "2", None),
    "first_goal_home": ("Goal", "Prima squadra a segnare", "Casa", None),
    "first_goal_away": ("Goal", "Prima squadra a segnare", "Ospite", None),
    "no_goal": ("Goal", "Prima squadra a segnare", "Nessuno", None),
    "over_5_5": ("Under/over", "Under/over", "Over 5.5", "Under 5.5"),
    "over_6_5": ("Under/over", "Under/over", "Over 6.5", "Under 6.5"),
}
for _a in "HDA":
    for _b in "HDA":
        MARKET_LABELS[f"htft_{_a}{_b}"] = ("Tempi", "Primo tempo / Finale", f"{_a}/{_b}", None)
# Markets the simulator prices but does NOT serve: 1x2 finale belongs to the
# ensemble (and the simulator's draw FAILS the gate: skill −0.022), over 2.5 is
# the O/U model's own number fed back in.
NOT_SERVED = {"home_win", "draw", "away_win", "over_2_5"}


def _mtime(path) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0


def _stamp(path) -> str | None:
    """A model's ``trained_at`` from its metadata, None when it cannot be read."""
    try:
        return str(json.loads(path.read_text()).get("trained_at") or "") or None
    except (OSError, ValueError, AttributeError):
        return None


def _ou_files(line: float) -> tuple:
    line_str = str(float(line)).replace(".", "_")
    return OU_DIR / f"ou_{line_str}_catboost_latest.cbm", OU_DIR / f"ou_{line_str}_catboost_metadata.json"


def models_in_use() -> dict:
    """What a goal row is built from: ``{"xg": stamp | None, "ou": {"2.5":
    stamp, ...}, "ou_blend": {"2.5": share, ...}}``. The models by their
    training stamp; in use = the model file and its metadata are both on disk,
    the engine's own rule for loading one. A model whose metadata carries no
    stamp is "unstamped": in use, and no out-of-fold file can be shown to be
    its own.

    ``ou_blend`` is the classifier's share of each served line, read the way
    ``predict_goals`` reads it (the weights file, else the default). The
    component ledger may deploy a new share on a scheduled path: the served
    P(over), the total and the number the simulation is calibrated on all move
    with it, and a gate taken on another share measured another row."""
    from scripts.models.over_under_model import DEFAULT_ML_BLEND_WEIGHT, load_blend_weights

    xg = None
    if all((XG_DIR / name).exists() for name in XG_MODELS) and XG_METADATA.exists():
        xg = _stamp(XG_METADATA) or "unstamped"
    ou = {}
    for line in OU_LINES:
        model, meta = _ou_files(line)
        if model.exists() and meta.exists():
            ou[str(float(line))] = _stamp(meta) or "unstamped"
    weights = load_blend_weights() if ou else {}
    return {"xg": xg, "ou": ou, "ou_blend": {line: float(weights.get(line, DEFAULT_ML_BLEND_WEIGHT)) for line in ou}}


_GATE_CACHE: dict = {}


def gate_state() -> dict:
    """The gate file and whether it speaks for the row now being served.

    ``status``: "ok" (taken on the models in use), "no_file", "unreadable",
    "unmeasured" (the last backtest could not build the served row; ``detail``
    is its reason) or "other_models" (taken on models since replaced). ``gate``
    is the per-market verdicts only when ok: a tier is a claim about the row
    on the page, and a gate of other models measured another row."""
    from scripts.models import over_under_model

    files = [BACKTEST_PATH, XG_METADATA, *(XG_DIR / name for name in XG_MODELS), over_under_model.OU_BLEND_WEIGHTS]
    for line in OU_LINES:
        files.extend(_ou_files(line))
    key = tuple((str(f), _mtime(f)) for f in files)
    if _GATE_CACHE.get("key") == key:
        return _GATE_CACHE["state"]
    state: dict = {"status": "no_file", "detail": "no backtest on file", "gate": {}, "taken_at": None}
    if BACKTEST_PATH.exists():
        try:
            doc = json.loads(BACKTEST_PATH.read_text())
            gate = doc.get("gate") or {}
            taken_on = doc.get("inputs")
        except (OSError, ValueError, AttributeError) as e:
            state.update(status="unreadable", detail=f"backtest.json could not be read: {type(e).__name__}: {e}")
        else:
            state["taken_at"] = doc.get("generated_at")
            in_use = models_in_use()
            if doc.get("unmeasured"):
                state.update(status="unmeasured", detail=str(doc["unmeasured"]))
            elif taken_on != in_use:
                state.update(
                    status="other_models", detail=f"the gate was taken on {taken_on}, the models in use are {in_use}"
                )
            else:
                passed = sum(1 for g in gate.values() if g.get("passed"))
                state.update(
                    status="ok",
                    gate=gate,
                    detail=f"{passed} of {len(gate)} markets pass on {doc.get('n_matches')} matches",
                )
    _GATE_CACHE.update(key=key, state=state)
    return state


def read_gate() -> dict:
    """{market: verdict} of the gate taken on the models in use, else {}."""
    return gate_state()["gate"]


def served_rows(
    xg_h: float, xg_a: float, p_over_2_5: float | None, n: int = 10000, seed: int = 0, league: str = "serie_a"
) -> list:
    """Rows for web/match_markets.py: every labelled market with its tier from
    the live backtest.json (A if the gate passed, else B; no gate of the models
    in use → B and no skill). Complement selections (Under x.5, No) are 1 − p
    and inherit the tier. Serie A only: the profile and the gate were fitted
    and measured on Serie A, and a tier A on an EPL row would claim a
    measurement that never happened.

    The simulation is kept per input and per profile file; the tier is read at
    every call. Rows used to be kept whole: a long-lived process (the
    dashboard) went on serving the tiers of the gate it first read."""
    if league != "serie_a" or not xg_h or not xg_a or xg_h <= 0 or xg_a <= 0:
        return []
    key = (
        round(float(xg_h), 3),
        round(float(xg_a), 3),
        None if p_over_2_5 is None else round(float(p_over_2_5), 4),
        n,
        seed,
        _mtime(PROFILE_PATH),
    )
    if key not in _SERVED_CACHE:
        sim = simulate(float(xg_h), float(xg_a), load_profile(), n=n, seed=seed, p_over_2_5=p_over_2_5)
        if len(_SERVED_CACHE) > 256:
            _SERVED_CACHE.clear()
        _SERVED_CACHE[key] = {
            "probs": market_probs(sim),
            "k": round(sim["calibration_k"], 3),
            "saturated": bool(sim["calibration_saturated"]),
        }
    kept = _SERVED_CACHE[key]
    probs = kept["probs"]
    gate = read_gate()
    rows = []
    for mk, (group, bet_type, sel, comp) in MARKET_LABELS.items():
        if mk in NOT_SERVED:
            continue
        g = gate.get(mk) or {}
        tier = "A" if g.get("passed") else "B"
        base = {
            "group": group,
            "bet_type": bet_type,
            "tier": tier,
            "source": "goal_process",
            "skill": g.get("skill"),
            "calibration_k": kept["k"],
            "calibration_saturated": kept["saturated"],
        }
        rows.append({**base, "key": mk, "selection": sel, "probability_pct": round(probs[mk] * 100, 1)})
        if comp:
            rows.append(
                {**base, "key": mk + "__not", "selection": comp, "probability_pct": round((1 - probs[mk]) * 100, 1)}
            )
    return rows


_SERVED_CACHE: dict = {}


# ============================================================ rare events ==
# Speciali match: no per-match model exists or is warranted for these; the
# honest number is the league base rate over recent seasons, served as tier C
# with its n. Sources: match_incidents (goals, cards, substitutions) and
# all_shots_with_xg (coordinates: x = 0..100 along the pitch length with the
# attacked goal at x = 0, y = 0..100 across; verified 2026-09-05 by
# reconstructing the parquet's own `distance` column within 1.1 m median).
_PITCH_X, _PITCH_Y = 1.05, 0.68  # metres per unit
_BOX_DEPTH, _BOX_HALF_WIDTH = 16.5, 20.16
RARE_LABELS = {
    "goal_minute_1": ("Speciali match", "Gol nel primo minuto", "Sì"),
    "goal_outside_box": ("Speciali match", "Gol da fuori area", "Sì"),
    "goal_beyond_halfway": ("Speciali match", "Gol da oltre metà campo", "Sì"),
    "goal_from_bench": ("Speciali match", "Gol dalla panchina", "Sì"),
    "own_goal": ("Speciali match", "Autogol", "Sì"),
    "penalty_awarded": ("Speciali match", "Rigore", "Sì"),
    "red_card": ("Speciali match", "Espulsione", "Sì"),
    # VAR (2026-09-05): Sofascore `varDecision` rows, kept by the incidents parser
    # since the same day and backfilled with --var-backfill. incident_class is the
    # ON-FIELD decision under review and confirmed=False means it was OVERTURNED
    # (verified on 100 matches: goalAwarded+False → 0/18 have the goal in the goal
    # list; penaltyNotAwarded+False → 10/12 are followed by a penalty goal).
    "var_any": ("Speciali match", "Intervento VAR", "Sì"),
    "var_goal_cancelled": ("Speciali match", "Gol annullato dal VAR", "Sì"),
    "var_goal_given": ("Speciali match", "Gol convalidato dal VAR", "Sì"),
    "var_penalty": ("Speciali match", "Rigore VAR", "Sì"),
    "var_penalty_cancelled": ("Speciali match", "Rigore annullato dal VAR", "Sì"),
    "var_red_card": ("Speciali match", "Espulsione VAR", "Sì"),
}


def rare_event_rates(
    incidents: pd.DataFrame,
    mapping: pd.DataFrame,
    shots: pd.DataFrame | None,
    league: str = "serie_a",
    seasons: list | None = None,
) -> dict:
    """Share of matches with at least one event, per market, over `seasons`
    (default: every season present). Returns {market: {rate, n_matches, n_events}}."""
    mp = mapping[["match_id", "sofascore_id", "season", "league"]].dropna(subset=["sofascore_id"]).copy()
    mp["sofascore_id"] = mp["sofascore_id"].astype("int64")
    inc = incidents.rename(columns={"match_id": "sofascore_id"}).copy()
    inc["sofascore_id"] = inc["sofascore_id"].astype("int64")
    inc = inc.merge(mp, on="sofascore_id", how="inner")
    inc = inc[inc["league"] == league]
    if seasons is not None:
        inc = inc[inc["season"].isin(seasons)]
    n = int(inc["match_id"].nunique())
    if n == 0:
        return {}
    goals = inc[inc["incident_type"] == "goal"]
    subs = inc[inc["incident_type"] == "substitution"][["match_id", "player_in_id", "minute"]].rename(
        columns={"player_in_id": "player_id", "minute": "sub_minute"}
    )
    bench = goals.merge(subs, on=["match_id", "player_id"], how="inner")
    bench = bench[bench["minute"] >= bench["sub_minute"]]
    var = inc[inc["incident_type"] == "varDecision"]
    if "confirmed" not in var.columns:
        var = var.assign(confirmed=None)
    overturned = var[var["confirmed"] == False]  # noqa: E712 - nullable object column
    hits = {
        "goal_minute_1": goals[goals["minute"] == 1]["match_id"],
        "goal_from_bench": bench["match_id"],
        "own_goal": goals[goals["goal_type"] == "ownGoal"]["match_id"],
        "red_card": inc[inc["card_type"].isin(["red", "yellowRed"])]["match_id"],
    }
    # VAR markets only over the matches the backfill has CHECKED (a VAR row or the
    # var_checked marker); unchecked matches would read as "no VAR" and deflate the rate
    # a fetched match is one with ANY row the backfill can write: a VAR decision,
    # a missed penalty, or the marker. Counting only varDecision + marker left 31
    # fetched VAR-free matches (inGamePenalty only) out of the denominator.
    checked = inc[inc["incident_type"].isin(["varDecision", "inGamePenalty", "var_checked"])]["match_id"].unique()
    n_var = int(len(checked))
    var_hits = {
        "var_any": var["match_id"],
        "var_goal_cancelled": overturned[overturned["incident_class"] == "goalAwarded"]["match_id"],
        "var_goal_given": overturned[overturned["incident_class"] == "goalNotAwarded"]["match_id"],
        "var_penalty": overturned[overturned["incident_class"] == "penaltyNotAwarded"]["match_id"],
        "var_penalty_cancelled": overturned[overturned["incident_class"] == "penaltyAwarded"]["match_id"],
        "var_red_card": var[var["incident_class"] == "redCardGiven"]["match_id"],
    }
    if shots is not None and len(shots):
        # all_shots_with_xg is keyed on the Sofascore id (as a string), not the canonical id
        sh = shots.copy()
        sid = pd.to_numeric(sh["match_id"], errors="coerce")
        if sid.notna().all() and not sid.isin(set(inc["match_id"])).any():
            canon = dict(zip(inc["sofascore_id"], inc["match_id"]))
            sh["match_id"] = sid.astype("int64").map(canon)
        sh = sh[sh["match_id"].isin(set(inc["match_id"]))]
        depth = sh["shot_x"] * _PITCH_X
        lateral = (sh["shot_y"] - 50).abs() * _PITCH_Y
        outside = ~((depth <= _BOX_DEPTH) & (lateral <= _BOX_HALF_WIDTH))
        is_goal = sh["is_goal"].astype(bool)
        hits["goal_outside_box"] = sh[is_goal & outside]["match_id"]
        hits["goal_beyond_halfway"] = sh[is_goal & (depth >= 52.5)]["match_id"]
        hits["penalty_awarded"] = sh[sh["is_penalty"].astype(bool)]["match_id"]  # taken, scored or not
    else:
        hits["penalty_awarded"] = goals[goals["goal_type"] == "penalty"]["match_id"]  # scored only
    out = {}
    for k, ids in hits.items():
        m = int(ids.nunique())
        out[k] = {"rate": round(m / n, 4), "n_matches": n, "n_events": m}
    if n_var:
        for k, ids in var_hits.items():
            m = int(ids.nunique())
            out[k] = {"rate": round(m / n_var, 4), "n_matches": n_var, "n_events": m}
    return out


def rare_event_conditioning(
    incidents: pd.DataFrame,
    mapping: pd.DataFrame,
    matches: pd.DataFrame,
    shots: pd.DataFrame | None,
    league: str = "serie_a",
    shrink_k: float = 20.0,
    first_test_season: str = "2023-2024",
    min_train: int = 300,
) -> dict:
    """Does the referee, the two teams, or both carry per-match information for a
    rare event? Walk-forward by season: a shrunk (empirical-Bayes, k=shrink_k)
    rate per referee / team from the seasons before the test season, multiplied
    onto the base rate, scored by Brier skill against the base rate. Measured
    2026-09-05 on Serie A 2023-26: every event, every conditioning ≤ +0.002
    (var_goal_cancelled teams −0.047). A tier C base rate is the honest ceiling
    until this says otherwise — it reruns with every --rare-events."""
    mp = (
        mapping[["match_id", "sofascore_id", "season", "league", "home_team", "away_team"]]
        .dropna(subset=["sofascore_id"])
        .copy()
    )
    mp["sofascore_id"] = mp["sofascore_id"].astype("int64")
    mp = mp[mp["league"] == league]
    ref_col = next((c for c in matches.columns if c.lower() in ("referee", "ref", "referee_name")), None)
    df = mp.merge(matches[["match_id", ref_col]] if ref_col else matches[["match_id"]], on="match_id", how="left")
    inc = incidents.rename(columns={"match_id": "sofascore_id"}).copy()
    inc["sofascore_id"] = inc["sofascore_id"].astype("int64")
    inc = inc[inc["sofascore_id"].isin(set(df["sofascore_id"]))]
    goals = inc[inc["incident_type"] == "goal"]
    var = inc[inc["incident_type"] == "varDecision"]
    over = var[var["confirmed"] == False] if "confirmed" in var.columns else var.iloc[0:0]  # noqa: E712
    checked = set(inc[inc["incident_type"].isin(["varDecision", "inGamePenalty", "var_checked"])]["sofascore_id"])
    subs = inc[inc["incident_type"] == "substitution"][["sofascore_id", "player_in_id", "minute"]].rename(
        columns={"player_in_id": "player_id", "minute": "sub_minute"}
    )
    bench = goals.merge(subs, on=["sofascore_id", "player_id"])
    events = {
        "own_goal": set(goals[goals["goal_type"] == "ownGoal"]["sofascore_id"]),
        "red_card": set(inc[inc["card_type"].isin(["red", "yellowRed"])]["sofascore_id"]),
        "goal_minute_1": set(goals[goals["minute"] == 1]["sofascore_id"]),
        "goal_from_bench": set(bench[bench["minute"] >= bench["sub_minute"]]["sofascore_id"]),
        "var_any": set(var["sofascore_id"]),
        "var_goal_cancelled": set(over[over["incident_class"] == "goalAwarded"]["sofascore_id"]),
        "var_penalty": set(over[over["incident_class"] == "penaltyNotAwarded"]["sofascore_id"]),
    }
    if shots is not None and len(shots):
        sid = pd.to_numeric(shots["match_id"], errors="coerce")
        events["penalty_awarded"] = set(sid[shots["is_penalty"].astype(bool)].dropna().astype("int64"))

    def shrunk(train: pd.DataFrame, key: str) -> dict:
        base = train["y"].mean()
        g = train.groupby(key)["y"].agg(["sum", "count"])
        return {i: (r["sum"] + shrink_k * base) / (r["count"] + shrink_k) for i, r in g.iterrows()}

    out: dict = {}
    for name, ids in events.items():
        d = df.copy()
        d["y"] = d["sofascore_id"].isin(ids).astype(float)
        if name.startswith("var"):
            d = d[d["sofascore_id"].isin(checked)]
        tests = [
            s for s in sorted(d["season"].unique()) if s >= first_test_season and (d["season"] < s).sum() >= min_train
        ]
        res = {}
        for cond in (("ref",) if ref_col else ()) + ("teams", "both"):
            ys, ps, pbs = [], [], []
            for ts in tests:
                tr, te = d[d["season"] < ts], d[d["season"] == ts]
                if len(te) < 50:
                    continue
                base = tr["y"].mean()
                if base <= 0:  # no training event at all: nothing to condition on
                    continue
                rr = shrunk(tr, ref_col) if ref_col else {}
                hr, ar = shrunk(tr, "home_team"), shrunk(tr, "away_team")
                for _, r in te.iterrows():
                    f = 1.0
                    if cond in ("ref", "both") and ref_col:
                        f *= rr.get(r[ref_col], base) / base
                    if cond in ("teams", "both"):
                        f *= (hr.get(r["home_team"], base) / base) * (ar.get(r["away_team"], base) / base)
                    ys.append(r["y"])
                    ps.append(min(0.97, base * f))
                    pbs.append(base)
            if ys:
                y, ph, pb = np.asarray(ys), np.asarray(ps), np.asarray(pbs)
                bb = float(np.mean((pb - y) ** 2))
                skill = float(1 - np.mean((ph - y) ** 2) / bb) if bb > 0 else 0.0
                res[cond] = {
                    "skill": round(skill, 4),
                    "n": int(len(y)),
                    "n_events": int(y.sum()),
                    "passed": bool(skill >= SKILL_GATE and min(int(y.sum()), len(y) - int(y.sum())) >= N_GATE),
                }
        out[name] = res
    return out


def build_rare_events(seasons_back: int = 3) -> dict:
    """Serie A base rates over the last `seasons_back` complete seasons plus
    the current one, written to rare_events.json with the season list."""
    mp = pd.read_parquet(MAPPING_PATH)
    sa_seasons = sorted(mp[mp["league"] == "serie_a"]["season"].dropna().unique())
    seasons = sa_seasons[-(seasons_back + 1) :]
    shots = pd.read_parquet(SHOTS_PATH) if SHOTS_PATH.exists() else None
    inc = pd.read_parquet(INCIDENTS_PATH)
    rates = rare_event_rates(inc, mp, shots, "serie_a", seasons)
    conditioning: dict = {}
    matches_path = DATA_DIR / "parsed" / "matches.parquet"
    if matches_path.exists():
        conditioning = rare_event_conditioning(inc, mp, pd.read_parquet(matches_path), shots, "serie_a")
        if any(c.get("passed") for r in conditioning.values() for c in r.values()):
            log.warning(
                "rare-event conditioning PASSED the gate for %s: a per-match model is now warranted",
                [k for k, r in conditioning.items() if any(c.get("passed") for c in r.values())],
            )
    out = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "league": "serie_a",
        "seasons": list(seasons),
        "rates": rates,
        "conditioning": conditioning,
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(RARE_PATH, out, indent=2)
    return out


def rare_event_rows(league: str = "serie_a") -> list:
    """Tier C rows (base rate only) for the Speciali match group."""
    if league != "serie_a" or not RARE_PATH.exists():
        return []
    d = json.loads(RARE_PATH.read_text())
    rows = []
    for k, (group, bet_type, sel) in RARE_LABELS.items():
        r = d.get("rates", {}).get(k)
        if not r:
            continue
        if r["n_events"] == 0:  # below the table's resolution: say so on the row, never print 0.0% as a price
            sel = f"{sel} (0 in {r['n_matches']} matches)"
        rows.append(
            {
                "group": group,
                "bet_type": bet_type,
                "selection": sel,
                "probability_pct": round(r["rate"] * 100, 1),
                "tier": "C",
                "source": "rare_event_table",
                "n_matches": r["n_matches"],
                "n_events": r["n_events"],
                "seasons": d.get("seasons"),
            }
        )
    return rows


# =============================================================== backtest ==
def out_of_fold_goal_rows() -> tuple[pd.DataFrame | None, str]:
    """What the goal row of each match would have held, from the out-of-fold
    numbers of the models in use: ``match_id``, ``home`` / ``away`` (expected
    goals) and ``over_2_5``, exactly the three numbers a page hands to
    ``served_rows``. Or (None, why it cannot be built).

    The row is built by the functions that build the served one: the engine's
    clip-and-shift on the regressors' output (``apply_goal_shift`` with the
    shift that ships, then two decimals, as the prediction row holds it), then
    ``over_under_model.predict_goals`` with the blend weights on file. A model
    in use with no out-of-fold file of its own is a row nobody can rebuild:
    nothing is measured, and the reason is the answer."""
    from ml.calibration import apply_goal_shift, served_goal_shift
    from scripts.models import train_over_under, train_xg
    from scripts.models.over_under_model import load_blend_weights, predict_goals

    in_use = models_in_use()
    if not in_use["xg"]:
        return None, "no xG regressors on file: no goal row is served"
    xg = train_xg.load_incumbent_oof(XG_DIR)
    if xg is None or xg.empty:
        return None, (
            "the xG regressors in use have no out-of-fold predictions of their own on file "
            "(released before they were kept, or the file is of another training)"
        )
    try:
        shift_home, shift_away = served_goal_shift(json.loads(XG_METADATA.read_text()))
    except (OSError, ValueError) as e:
        return None, f"the xG regressors' metadata could not be read: {type(e).__name__}: {e}"
    frame = pd.DataFrame(
        {
            "match_id": xg["match_id"].astype(str),
            "home_xg": np.round(apply_goal_shift(xg["pred_home"], shift_home), 2),
            "away_xg": np.round(apply_goal_shift(xg["pred_away"], shift_away), 2),
        }
    )
    for line in in_use["ou"]:
        oof = train_over_under.read_oof(float(line), OU_DIR)
        if oof is None or oof.empty:
            return None, (
                f"the O/U {line} model in use has no out-of-fold probabilities of its own on file "
                "(released before they were kept, or the file is of another training)"
            )
        frame = frame.merge(
            oof[["match_id", "p_over"]].astype({"match_id": str}).rename(columns={"p_over": f"over_{line}"}),
            on="match_id",
            how="inner",
        )
    weights = load_blend_weights()
    rows = []
    # predict_goals names a match whose two O/U models contradict each other: a
    # line per played match here (5 of 1,520), about rows nobody is served
    goal_log = logging.getLogger("scripts.models.over_under_model")
    level = goal_log.level
    goal_log.setLevel(logging.ERROR)
    try:
        for r in frame.to_dict("records"):
            goal = predict_goals(
                "",
                "",
                "",
                home_xg=r["home_xg"],
                away_xg=r["away_xg"],
                # four decimals, as the engine hands a line's probability on (predict_all_lines)
                ml_over={float(line): round(float(r[f"over_{line}"]), 4) for line in in_use["ou"]},
                blend_weights=weights,
            )
            rows.append(
                {
                    "match_id": r["match_id"],
                    "home": goal.expected_home_goals,
                    "away": goal.expected_away_goals,
                    "over_2_5": goal.over_2_5,
                }
            )
    finally:
        goal_log.setLevel(level)
    return pd.DataFrame(rows, columns=["match_id", "home", "away", "over_2_5"]), ""


def _unmeasured(reason: str, n: int) -> dict:
    out = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "inputs": models_in_use(),
        "unmeasured": reason,
        "test_seasons": [],
        "n_matches": 0,
        "n_sims": n,
        "gate": {},
        "skill_gate": SKILL_GATE,
        "z_gate": Z_GATE,
        "n_gate": N_GATE,
    }
    log.warning("goal-timing gate not measured: %s", reason)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(BACKTEST_PATH, out, indent=2)
    return out


def backtest(test_seasons: list | None = None, n: int = 3000, seed: int = 0) -> dict:
    """Score the served row walk-forward and write the gate file.

    Per test season: the profile is fitted on the seasons BEFORE it, every
    match's goal row is the one ``out_of_fold_goal_rows`` rebuilt (models that
    had not seen the match), the simulation is the served one (calibrated on
    the row's own P(over 2.5) when it has one), and the outcome is the real
    path. A market passes on Brier skill >= SKILL_GATE over the earlier
    seasons' rate, a paired z >= Z_GATE with the match as the unit, and N_GATE
    matches of each outcome. ``inputs`` names the models the rows came from:
    the gate is theirs and nobody else's (``gate_state``).

    ``test_seasons`` None = every season the out-of-fold rows cover."""
    rows, why_not = out_of_fold_goal_rows()
    if rows is None:
        return _unmeasured(why_not, n)
    in_use = models_in_use()
    tl, _ = build_goal_timeline()
    uni_path = TIMELINE_PATH.with_name("goal_timeline_universe.parquet")
    uni = pd.read_parquet(uni_path)
    if "league" in uni.columns:
        uni = uni[uni["league"] == "serie_a"]
    if "season" not in uni.columns:
        return _unmeasured("the goal timeline's match list carries no season: nothing to walk forward over", n)
    season_of = dict(zip(uni["match_id"].astype(str), uni["season"]))
    rows = rows.dropna(subset=["home", "away"])
    rows = rows[rows["match_id"].isin(season_of)].assign(season=lambda d: d["match_id"].map(season_of))
    frame_xg = _frame_xg()
    per_market: dict = {}
    scored_seasons, n_matches = [], 0
    for ts in sorted(rows["season"].unique()):
        if test_seasons is not None and ts not in test_seasons:
            continue
        test = rows[rows["season"] == ts]
        train_ids = [m for m, s in season_of.items() if s < ts]
        if len(test) < MIN_TEST_MATCHES or not train_ids:
            continue
        prof = fit_profile(tl, train_ids, seasons=None, xg=frame_xg)
        base = market_probs(paths_from_timeline(tl, train_ids))
        real = market_outcomes(paths_from_timeline(tl, test["match_id"].tolist()))
        preds: dict = {k: [] for k in real}
        for i, r in enumerate(test.itertuples(index=False)):
            over = None if pd.isna(r.over_2_5) else float(r.over_2_5)
            pr = market_probs(simulate(float(r.home), float(r.away), prof, n=n, seed=seed + i, p_over_2_5=over))
            for k in preds:
                preds[k].append(pr[k])
        for k in real:
            acc = per_market.setdefault(k, {"y": [], "p": [], "pb": []})
            acc["y"].append(real[k])
            acc["p"].append(np.asarray(preds[k]))
            acc["pb"].append(np.full(len(test), base[k]))
        scored_seasons.append(ts)
        n_matches += len(test)
        log.info("backtest season %s: %d matches, profile on %d", ts, len(test), len(train_ids))
    if not per_market:
        return _unmeasured("no season has both out-of-fold goal rows and earlier seasons in the timeline", n)
    out = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "row": "the goal row rebuilt from the out-of-fold numbers of the models in use, simulated as served",
        "inputs": in_use,
        "unmeasured": None,
        "test_seasons": scored_seasons,
        "n_matches": int(n_matches),
        "n_sims": n,
        "gate": {},
        "skill_gate": SKILL_GATE,
        "z_gate": Z_GATE,
        "n_gate": N_GATE,
    }
    for k, acc in per_market.items():
        y = np.concatenate(acc["y"])
        row_brier = (np.concatenate(acc["p"]) - y) ** 2
        row_base = (np.concatenate(acc["pb"]) - y) ** 2
        brier, brier_base = float(row_brier.mean()), float(row_base.mean())
        skill = float(1 - brier / brier_base) if brier_base > 0 else 0.0
        diff = row_base - row_brier  # positive = the simulator is the better forecast
        spread = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
        z = float(diff.mean() / (spread / np.sqrt(len(diff)))) if spread > 0 else 0.0
        n_events = int(y.sum())
        out["gate"][k] = {
            "n": int(len(y)),
            "n_events": n_events,
            "base_rate": float(y.mean()),
            "brier": round(brier, 5),
            "brier_base": round(brier_base, 5),
            "skill": round(skill, 4),
            "z": round(z, 2),
            "passed": bool(skill >= SKILL_GATE and z >= Z_GATE and min(n_events, len(y) - n_events) >= N_GATE),
        }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(BACKTEST_PATH, out, indent=2)
    return out


def retake(n: int = 3000) -> dict:
    """Everything this engine keeps on file, taken again from the record as it
    stands: the timeline (when its sources moved), the profile with the
    red-card multipliers, the rare-event table and the gate. The weekly job's
    step; the matchweek retrain takes the gate alone after a release."""
    _, rebuilt = build_goal_timeline()
    prof = write_profile()
    rare = build_rare_events()
    gate = backtest(n=n)
    return {
        "timeline_rebuilt": bool(rebuilt),
        "profile_matches": prof.get("n_matches"),
        "red_card_matches": (prof.get("red_mult") or {}).get("n_matches"),
        "rare_events": len(rare.get("rates") or {}),
        "gate": gate,
    }


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build-timeline", action="store_true")
    ap.add_argument(
        "--fit-profile",
        action="store_true",
        help="fit on every season and write profile.json (keeps the red-card multipliers on file)",
    )
    ap.add_argument("--backtest", action="store_true", help="score the served row walk-forward and write the gate file")
    ap.add_argument("--rare-events", action="store_true", help="write rare_events.json (Speciali match base rates)")
    ap.add_argument(
        "--measure-red",
        action="store_true",
        help="measure the red-card goal-rate multipliers and write them into profile.json",
    )
    ap.add_argument(
        "--measure-stoppage",
        action="store_true",
        help="measure how much of each stoppage is still to come by added minute and write it into profile.json",
    )
    ap.add_argument(
        "--retake",
        action="store_true",
        help="timeline, profile, red cards, rare events and gate, in that order (the weekly job's step)",
    )
    ap.add_argument("--sims", type=int, default=3000)
    ap.add_argument("--simulate", nargs=2, type=float, metavar=("XG_HOME", "XG_AWAY"))
    ap.add_argument("--over25", type=float, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    def show_gate(out: dict) -> None:
        if out.get("unmeasured"):
            print(f"NOT MEASURED: {out['unmeasured']}")
            return
        print(
            f"{out['n_matches']} matches, seasons {out['test_seasons'][0]} to {out['test_seasons'][-1]}, models {out['inputs']}"
        )
        for k, g in sorted(out["gate"].items(), key=lambda kv: -kv[1]["skill"]):
            print(
                f"{k:24s} n={g['n']:5d} base={g['base_rate']:.3f} brier={g['brier']:.4f} base_brier={g['brier_base']:.4f} "
                f"skill={g['skill']:+.4f} z={g['z']:+6.2f} {'PASS' if g['passed'] else '-'}"
            )

    if a.retake:
        out = retake(n=a.sims)
        print(json.dumps({k: v for k, v in out.items() if k != "gate"}))
        show_gate(out["gate"])
        return
    if a.build_timeline:
        tl, rebuilt = build_goal_timeline(force=True)
        print(
            f"timeline rows={len(tl)} matches={tl['match_id'].nunique()} universe={len(load_universe())} rebuilt={rebuilt}"
        )
    if a.measure_red:
        rm = measure_red_card_effect("serie_a")
        prof = json.loads(PROFILE_PATH.read_text()) if PROFILE_PATH.exists() else default_profile()
        prof["red_mult"] = rm
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_json(PROFILE_PATH, prof, indent=1)
        print(json.dumps(rm))
    if a.measure_stoppage:
        surv = measure_stoppage()
        prof = json.loads(PROFILE_PATH.read_text()) if PROFILE_PATH.exists() else default_profile()
        prof.pop("stoppage_survival", None)
        prof["stoppage"] = surv
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_json(PROFILE_PATH, prof, indent=1)
        print(json.dumps(surv))
    if a.fit_profile:
        prof = write_profile(measure_red=False)
        print(
            json.dumps(
                {
                    "n_matches": prof["n_matches"],
                    "total": prof["total"],
                    "state_mult": prof["state_mult"],
                    "stoppage_mass": [
                        round(prof["hazard"][BIN_1H_STOPPAGE], 4),
                        round(prof["hazard"][BIN_2H_STOPPAGE], 4),
                    ],
                }
            )
        )
    if a.backtest:
        show_gate(backtest(n=a.sims))
    if a.rare_events:
        out = build_rare_events()
        print(json.dumps({"seasons": out["seasons"], **{k: v["rate"] for k, v in out["rates"].items()}}))
    if a.simulate:
        for r in served_rows(a.simulate[0], a.simulate[1], a.over25):
            print(
                f"{r['group']:12s} {r['bet_type']:28s} {r['selection']:14s} {r['probability_pct']:6.1f}%  {r['tier']}  k={r['calibration_k']}"
            )


if __name__ == "__main__":
    main()
