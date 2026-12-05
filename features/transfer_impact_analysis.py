"""Squad value and transfer features, each as of the match it describes.

Sources (scraper/transfermarkt.py -> data/external/transfermarkt/):
  market_values_<season>.parquet        the season's squads. A FINISHED season's
                                        page prices each player at the season's END.
  prior_season_squads_<season>.parquet  the previous season's squads of the clubs
                                        new to the league (promoted; every club of
                                        the first season on disk)
  transfers_<season>.parquet            confirmed moves, tagged summer / winter,
                                        with the player's value at the transfer

What a match may know. Until 2026-12 every match of a season was priced from the
season's own file: the 2022-23 file values Kvaratskhelia at EUR 85m, his price
after the title; in August he was worth 15m. The season's outcome was a feature.
  - a player's value is the end of the PREVIOUS season, else his value at the
    transfer that brought him. Never the season's own file, the live season
    included, so a served row is built exactly like a trained one.
  - a player counts from the day he joined, and a winter departure stops
    counting once the window has closed.
  - the winter window's moves exist once it has closed (`WINTER_KNOWN_FROM`):
    the transfer file carries no dates.
  Known limit: a summer signing completed after the first matchdays is counted
  from the season's start by the activity counts (no dates in that file); the
  squad value itself uses the joined date and does not have this.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import DATA_DIR

log = logging.getLogger(__name__)

# The Italian winter window has closed by this (month, day) of the season's
# second year in every season on record (31 Jan to 3 Feb).
WINTER_KNOWN_FROM = (2, 4)

# With fewer than half of a squad carrying a pre-season value the total is a
# different quantity (a promoted club whose prior-season page is missing), so
# the row says NaN instead of a small number that reads as a weak squad.
MIN_KNOWN_SHARE = 0.5

SQUAD_VALUE_COLUMNS = (
    "squad_value",
    "avg_player_value",
    "median_player_value",
    "max_player_value",
    "squad_size",
    "squad_avg_age",
)
TRANSFER_ACTIVITY_COLUMNS = ("transfer_spend", "transfer_income", "transfers_in", "transfers_out", "net_spend")


def winter_known_from(season: str) -> pd.Timestamp:
    """The first day a match of ``season`` may know its winter window."""
    return pd.Timestamp(year=int(str(season).split("-")[-1]), month=WINTER_KNOWN_FROM[0], day=WINTER_KNOWN_FROM[1])


def _league_prefix(df: pd.DataFrame) -> tuple[str, str]:
    """(league key, file prefix): Serie A files carry no prefix."""
    league_key = ""
    if "league" in df.columns:
        leagues = df["league"].dropna().unique()
        if len(leagues) == 1:
            league_key = str(leagues[0])
    return league_key, ("" if league_key in ("serie_a", "") else f"{league_key}_")


def _read_parquet(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except Exception as e:  # noqa: BLE001 — one unreadable season must not stop the build
        log.warning("%s unreadable (%s)", path.name, e)
        return None


def _clean_age(value) -> float:
    age = pd.to_numeric(value, errors="coerce")
    return float(age) if pd.notna(age) and 16 <= age <= 42 else float("nan")


def _prior_values(tm_dir: Path, prefix: str, season: str) -> dict[str, list[tuple[float, float]]]:
    """name -> [(age, value)] at the end of the season before ``season``."""
    start = int(season.split("-")[0])
    out: dict[str, list[tuple[float, float]]] = {}
    for path in (
        tm_dir / f"{prefix}market_values_{start - 1}_{start}.parquet",
        tm_dir / f"{prefix}prior_season_squads_{season.replace('-', '_')}.parquet",
    ):
        frame = _read_parquet(path)
        if frame is None or frame.empty or "market_value_eur" not in frame.columns:
            continue
        values = pd.to_numeric(frame["market_value_eur"], errors="coerce")
        ages = frame["age"] if "age" in frame.columns else pd.Series(np.nan, index=frame.index)
        for name, age, value in zip(frame["player_name"], ages, values):
            if pd.notna(value) and value > 0:
                out.setdefault(_normalize_name(name), []).append((_clean_age(age), float(value)))
    return out


def _pick_prior(candidates: list[tuple[float, float]] | None, age_now: float) -> float | None:
    """The same player a season earlier. A namesake is told apart by age: last
    season's row is the same age or up to two years younger (a finished
    season's page shows the age at its end, the live one today's)."""
    if not candidates:
        return None
    if np.isnan(age_now):
        return max(value for _age, value in candidates)
    fitting = [(age, value) for age, value in candidates if np.isnan(age) or 0 <= age_now - age <= 2]
    if not fitting:
        return None
    return max(value for _age, value in fitting)


def preseason_player_values(tm_dir: Path, file_prefix: str = "") -> pd.DataFrame:
    """One row per (season, club, player) on a squad page: what he was worth
    before the season, on what basis, and the days he counts between."""
    rows: list[dict] = []
    pattern = re.compile(rf"{re.escape(file_prefix)}market_values_(\d{{4}})_(\d{{4}})")
    for path in sorted(tm_dir.glob(f"{file_prefix}market_values_*.parquet")):
        m = pattern.fullmatch(path.stem)
        if not m:
            continue  # a backup, or another league's file under the empty prefix
        season = f"{m.group(1)}-{m.group(2)}"
        squad = _read_parquet(path)
        if squad is None or squad.empty or "team" not in squad.columns or "player_name" not in squad.columns:
            continue
        prior = _prior_values(tm_dir, file_prefix, season)
        winter_from = winter_known_from(season)

        arrivals: dict[tuple[str, str], tuple[float, bool]] = {}  # (club, player) -> (value, winter only)
        winter_out: set[tuple[str, str]] = set()
        transfers = _read_parquet(tm_dir / f"{file_prefix}transfers_{season.replace('-', '_')}.parquet")
        if transfers is not None and not transfers.empty and "team" in transfers.columns:
            window = (
                transfers["window"].fillna("summer")
                if "window" in transfers.columns
                else pd.Series("summer", index=transfers.index)
            )
            at_transfer = pd.to_numeric(
                transfers["market_value_at_transfer"] if "market_value_at_transfer" in transfers.columns else np.nan,
                errors="coerce",
            )
            at_transfer = pd.Series(at_transfer, index=transfers.index).fillna(0.0)
            for club, grp in transfers.groupby("team"):
                phantom = _loan_to_permanent_outs(grp[window.loc[grp.index] == "winter"])
                for idx, row in grp.iterrows():
                    key = (club, _normalize_name(row["player_name"]))
                    winter = window.loc[idx] == "winter"
                    if row.get("transfer_type") == "in":
                        value, winter_only = arrivals.get(key, (0.0, True))
                        arrivals[key] = (max(value, float(at_transfer.loc[idx])), winter_only and winter)
                    elif row.get("transfer_type") == "out" and winter and key[1] not in phantom:
                        winter_out.add(key)

        joined = (
            pd.to_datetime(squad["joined_date"], errors="coerce")
            if "joined_date" in squad.columns
            else pd.Series(pd.NaT, index=squad.index)
        )
        ages = squad["age"] if "age" in squad.columns else pd.Series(np.nan, index=squad.index)
        seen: set[tuple[str, str]] = set()
        for club, name, age_raw, joined_on in zip(squad["team"], squad["player_name"], ages, joined):
            key = (club, _normalize_name(name))
            if key in seen or not key[1]:
                continue
            seen.add(key)
            age = _clean_age(age_raw)
            at_arrival, winter_only = arrivals.get(key, (0.0, False))
            value: float | None = None
            basis = "unknown"
            if winter_only and at_arrival > 0:  # the January price is the newer one
                value, basis = at_arrival, "transfer"
            if value is None:
                value = _pick_prior(prior.get(key[1]), age)
                basis = "prior_season" if value is not None else basis
            if value is None and at_arrival > 0:
                value, basis = at_arrival, "transfer"
            counts_from = (
                joined_on if pd.notna(joined_on) else (winter_from if winter_only and key in arrivals else pd.NaT)
            )
            rows.append(
                {
                    "season": season,
                    "team": club,
                    "player_key": key[1],
                    "age": age,
                    "value": float("nan") if value is None else value,
                    "basis": basis,
                    "counts_from": counts_from,
                    "counts_until": winter_from if key in winter_out and key not in arrivals else pd.NaT,
                }
            )
    columns = ["season", "team", "player_key", "age", "value", "basis", "counts_from", "counts_until"]
    out = pd.DataFrame(rows, columns=columns)
    for col in ("counts_from", "counts_until"):
        out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


def _squad_row(squad: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], when: np.datetime64) -> list[float]:
    """The six SQUAD_VALUE_COLUMNS for one club on one day."""
    values, ages, start, end = squad
    active = (np.isnat(start) | (start <= when)) & (np.isnat(end) | (when < end))
    n = int(active.sum())
    if n == 0:
        return [float("nan")] * 6
    active_ages = ages[active]
    avg_age = float(np.nanmean(active_ages)) if np.isfinite(active_ages).any() else float("nan")
    known = values[active]
    known = known[np.isfinite(known)]
    if len(known) < MIN_KNOWN_SHARE * n:
        return [float("nan")] * 4 + [float(n), avg_age]
    return [float(known.sum()), float(known.mean()), float(np.median(known)), float(known.max()), float(n), avg_age]


def add_squad_value_features(feature_df: pd.DataFrame, tm_dir: Path | None = None) -> pd.DataFrame:
    """home/away squad value, per-player average / median / max, squad size and
    average age, plus squad_value_diff / squad_value_ratio: all from values
    known before the match (see the module docstring)."""
    df = feature_df.copy()
    for side in ("home", "away"):
        for col in SQUAD_VALUE_COLUMNS:
            df[f"{side}_{col}"] = np.nan
    df["squad_value_diff"] = np.nan
    df["squad_value_ratio"] = np.nan
    tm_dir = tm_dir or (DATA_DIR / "external" / "transfermarkt")
    if not tm_dir.exists() or df.empty or "season" not in df.columns:
        return df

    players = preseason_player_values(tm_dir, _league_prefix(df)[1])
    if players.empty:
        return df
    squads = {
        (season, str(club).lower().strip()): (
            grp["value"].to_numpy(dtype=float),
            grp["age"].to_numpy(dtype=float),
            grp["counts_from"].to_numpy(dtype="datetime64[ns]"),
            grp["counts_until"].to_numpy(dtype="datetime64[ns]"),
        )
        for (season, club), grp in players.groupby(["season", "team"])
    }
    dates = pd.to_datetime(df["match_date"], errors="coerce").to_numpy(dtype="datetime64[ns]")
    seasons = df["season"].to_numpy()
    for side in ("home", "away"):
        clubs = df[f"{side}_team"].astype(str).str.lower().str.strip().to_numpy()
        out = np.full((len(df), len(SQUAD_VALUE_COLUMNS)), np.nan)
        for i in range(len(df)):
            squad = squads.get((seasons[i], clubs[i]))
            if squad is not None and not np.isnat(dates[i]):
                out[i] = _squad_row(squad, dates[i])
        for j, col in enumerate(SQUAD_VALUE_COLUMNS):
            df[f"{side}_{col}"] = out[:, j]

    home, away = df["home_squad_value"], df["away_squad_value"]
    df["squad_value_diff"] = home - away
    df["squad_value_ratio"] = home / away.replace(0, np.nan)
    priced = int((home.notna() & away.notna()).sum())
    known = players["value"].notna().mean()
    log.info(
        "Squad value: %d/%d matches priced on both sides; %.0f%% of %d squad places carry a pre-season value",
        priced,
        len(df),
        100 * known,
        len(players),
    )
    return df


def _window_totals(transfers: pd.DataFrame) -> dict[tuple[str, bool], tuple[float, float, int, int]]:
    """(club, winter known) -> (spend, income, arrivals, departures). Loan
    returns are not moves, and a bought-back loanee is not a departure."""
    totals: dict[tuple[str, bool], tuple[float, float, int, int]] = {}
    window = (
        transfers["window"].fillna("summer")
        if "window" in transfers.columns
        else pd.Series("summer", index=transfers.index)
    )
    fees = pd.to_numeric(transfers["fee_eur"] if "fee_eur" in transfers.columns else np.nan, errors="coerce")
    fees = pd.Series(fees, index=transfers.index).fillna(0.0)
    for club, grp in transfers.groupby("team"):
        key = str(club).lower().strip()
        for winter_known in (False, True):
            rows = grp if winter_known else grp[window.loc[grp.index] != "winter"]
            phantom = _loan_to_permanent_outs(rows)
            spend = income = 0.0
            n_in = n_out = 0
            for idx, row in rows.iterrows():
                cat, _weight = _transfer_materiality(row.get("fee_text"), bool(row.get("is_loan")))
                if row.get("transfer_type") == "in":
                    spend += float(fees.loc[idx])
                    n_in += cat != "loan_return"
                elif row.get("transfer_type") == "out":
                    income += float(fees.loc[idx])
                    n_out += cat != "loan_return" or _normalize_name(row.get("player_name", "")) not in phantom
            totals[(key, winter_known)] = (spend, income, n_in, n_out)
    return totals


def add_transfer_activity_features(feature_df: pd.DataFrame, tm_dir: Path | None = None) -> pd.DataFrame:
    """home/away transfer spend, income, arrivals, departures and net spend:
    the summer window until the winter one has closed, both after."""
    df = feature_df.copy()
    for side in ("home", "away"):
        for col in TRANSFER_ACTIVITY_COLUMNS:
            df[f"{side}_{col}"] = np.nan
    tm_dir = tm_dir or (DATA_DIR / "external" / "transfermarkt")
    if not tm_dir.exists() or df.empty or "season" not in df.columns:
        return df
    prefix = _league_prefix(df)[1]
    dates = pd.to_datetime(df["match_date"], errors="coerce")
    out = {side: np.full((len(df), len(TRANSFER_ACTIVITY_COLUMNS)), np.nan) for side in ("home", "away")}
    for season in df["season"].dropna().unique():
        transfers = _read_parquet(tm_dir / f"{prefix}transfers_{str(season).replace('-', '_')}.parquet")
        if transfers is None or transfers.empty or "team" not in transfers.columns:
            continue
        totals = _window_totals(transfers)
        in_season = (df["season"] == season).to_numpy()
        winter_known = (dates >= winter_known_from(season)).to_numpy()
        for side in ("home", "away"):
            clubs = df[f"{side}_team"].astype(str).str.lower().str.strip().to_numpy()
            for i in np.flatnonzero(in_season):
                row = totals.get((clubs[i], bool(winter_known[i])))
                if row is not None:
                    spend, income, n_in, n_out = row
                    out[side][i] = (spend, income, n_in, n_out, spend - income)
    for side in ("home", "away"):
        for j, col in enumerate(TRANSFER_ACTIVITY_COLUMNS):
            df[f"{side}_{col}"] = out[side][:, j]
    return df


def compute_january_window_features(team: str, transfers_df: pd.DataFrame) -> dict:
    """A club's winter window: arrivals, spend, and a departure penalty.

    Returns jan_arrivals, jan_spend, squad_disruption (0-1). The caller decides
    WHEN a match may know them (`winter_known_from`); this is the window itself.
    """
    empty = {"jan_arrivals": 0, "jan_spend": 0, "squad_disruption": 0.0}
    if transfers_df.empty:
        return empty

    team_col = "team" if "team" in transfers_df.columns else "squad"
    team_transfers = transfers_df[transfers_df[team_col].str.lower() == team.lower()].copy()
    if team_transfers.empty:
        return empty

    # The WINTER window via the scraped `window` tag: the file has no date
    # column. Untagged legacy rows default to summer, so a file from before the
    # tag yields no winter signal instead of reading its whole season as January.
    if "window" in team_transfers.columns:
        jan_transfers = team_transfers[team_transfers["window"].fillna("summer") == "winter"]
    else:
        jan_transfers = team_transfers.iloc[0:0]

    # phantom "End of loan" OUTs for bought-back loanees → drop from disruption
    phantom_outs = _loan_to_permanent_outs(jan_transfers)

    type_col = "transfer_type" if "transfer_type" in jan_transfers.columns else "direction"
    arrivals = jan_transfers[jan_transfers.get(type_col, pd.Series(dtype=str)) == "in"]
    departures = jan_transfers[jan_transfers.get(type_col, pd.Series(dtype=str)) == "out"]

    fee_col = "fee_eur" if "fee_eur" in arrivals.columns else "fee"
    spend = pd.to_numeric(arrivals.get(fee_col, pd.Series(dtype=float)), errors="coerce").sum()
    if pd.isna(spend):
        spend = 0

    disruption = 0.0
    for _, dep in departures.iterrows():
        dep_cat, _ = _transfer_materiality(dep.get("fee_text"), bool(dep.get("is_loan")))
        if dep_cat == "loan_return" and _normalize_name(dep.get("player_name", "")) in phantom_outs:
            continue
        minutes = pd.to_numeric(dep.get("minutes_played", 0), errors="coerce")
        if pd.isna(minutes):
            minutes = 0
        if minutes > 1500:
            disruption += 0.25
        elif minutes > 500:
            disruption += 0.10
        else:
            disruption += 0.02
    disruption = min(disruption, 1.0)

    return {"jan_arrivals": len(arrivals), "jan_spend": int(spend), "squad_disruption": round(disruption, 3)}


# --- Net squad delta (2026-27 window feature) -------------------------------

# Materiality of a transfer to the squad for the upcoming season. End-of-loan
# returns are re-integrations, not fresh squad changes, so they count at a
# reduced weight (and only when the player isn't ALSO leaving this window — see
# the double-count guard in compute_net_squad_delta).
_LOAN_RETURN_WEIGHT = 0.3  # user decision 2026-07-14: include returns, reduced
_MATERIAL_WEIGHT = 1.0  # paid, free, and fresh loan moves


def _transfer_materiality(fee_text: str, is_loan: bool) -> tuple[str, float]:
    """Classify a transfer row → (category, materiality_weight).

    Categories: loan_return (a player coming back from / going out on the
    *return* leg), loan_move (a fresh loan for the season), paid, free.
    Only loan_return is discounted; every other move is a real squad change.
    """
    ft = str(fee_text or "").strip().lower()
    if "end of loan" in ft:
        return "loan_return", _LOAN_RETURN_WEIGHT
    if is_loan or "loan" in ft:
        return "loan_move", _MATERIAL_WEIGHT
    return ("free" if ft in ("-", "", "free transfer", "?", "nan") else "paid", _MATERIAL_WEIGHT)


def _loan_to_permanent_outs(team_transfers: pd.DataFrame) -> set[str]:
    """Normalized names of players whose OUT row is a PHANTOM 'End of loan'.

    A player loaned in season N-1 then bought permanently in the summer gets BOTH
    an "End of loan" OUT row (returning to the parent club) AND a real paid/free
    IN row (the permanent purchase). The OUT is a phantom departure — the club
    KEPT the player. This returns those names so both the net_squad_delta and the
    squad_disruption departure loops can drop them (a bought-back loanee is an
    arrival, not a departure).

    Only the OUT that is specifically an "End of loan" AND paired with a
    non-loan-return IN for the same player is dropped — a genuine sale still
    counts, and a player who leaves on a fresh loan still counts.
    """
    tc = "transfer_type" if "transfer_type" in team_transfers.columns else "direction"
    if tc not in team_transfers.columns:
        return set()
    # players with a REAL (non-return) arrival this club/window
    real_in: set[str] = set()
    end_of_loan_out: set[str] = set()
    for _, row in team_transfers.iterrows():
        cat, _ = _transfer_materiality(row.get("fee_text"), bool(row.get("is_loan")))
        name = _normalize_name(row.get("player_name", ""))
        if row.get(tc) == "in" and cat != "loan_return":
            real_in.add(name)
        elif row.get(tc) == "out" and cat == "loan_return":
            end_of_loan_out.add(name)
    return end_of_loan_out & real_in


def _player_importance_lookup(season: str, minutes_path: Path | None = None) -> dict[str, float]:
    """Per-player on-pitch importance for a season, keyed by normalized name.

    importance = minutes_share (share of a full season of minutes) blended with
    normalized average rating — "how heavy the player was in the team". Used to
    weight departures by how central the player actually was, not just his fee.
    Returns {} if the source is unavailable (feature degrades to value-only).
    """
    path = minutes_path or (DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet")
    if not path.exists():
        return {}
    try:
        # The ESPN record (2026-12) carries minutes and no rating: ask for the
        # rating only where the file has one. Until then the missing column
        # failed the whole read on every season and importance was silently {}.
        import pyarrow.parquet as pq

        has_rating = "rating" in pq.read_schema(path).names
        columns = ["season", "player_name", "minutes"] + (["rating"] if has_rating else [])
        df = pd.read_parquet(path, columns=columns)
    except Exception as e:  # noqa: BLE001 — importance is optional; degrade to value-only
        log.warning("player importance parquet unreadable (%s)", e)
        return {}
    df = df[df["season"].astype(str) == str(season)]
    if df.empty:
        return {}
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
    agg = df.groupby("player_name").agg(total_minutes=("minutes", "sum"))
    if agg.empty:
        return {}
    # minutes_share: relative to the busiest player in the league that season
    max_min = agg["total_minutes"].max() or 1.0
    minutes_share = (agg["total_minutes"] / max_min).clip(0, 1)
    if not has_rating:
        importance = minutes_share  # how much he played is all the record says
    else:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        avg_rating = df.groupby("player_name")["rating"].mean()
        # rating normalized to [0,1] over the observed 6.0–8.0 band (SA typical)
        rating_norm = ((avg_rating - 6.0) / 2.0).clip(0, 1).fillna(0.3)
        importance = 0.6 * minutes_share + 0.4 * rating_norm
    return {_normalize_name(name): float(v) for name, v in importance.items()}


def _normalize_name(name: str) -> str:
    """Lowercase, strip accents/punctuation for cross-source name joins."""
    import unicodedata

    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.lower().replace(".", " ").split())


def compute_net_squad_delta(
    season: str = "2026-2027",
    league: str = "serie_a",
    tm_dir: Path | None = None,
) -> dict[str, dict]:
    """Per-club net squad delta from the season's confirmed SUMMER transfers.

    weight(player) blends market value (talent) with last-season on-pitch
    importance (centrality). net_delta = Σ weight(material arrivals) −
    Σ weight(material departures), with end-of-loan returns discounted and a
    guard against double-counting a loanee who returns AND then leaves.

    Confirmed transfers ONLY — rumors never reach this path.

    Returns {team_lower: {net_squad_delta, arrivals_weight, departures_weight,
    material_in, material_out}}.
    """
    tm_dir = tm_dir or (DATA_DIR / "external" / "transfermarkt")
    prefix = "" if league == "serie_a" else f"{league}_"
    tpath = tm_dir / f"{prefix}transfers_{season.replace('-', '_')}.parquet"
    if not tpath.exists():
        log.warning("No transfers parquet at %s — net_squad_delta empty", tpath)
        return {}
    tf = pd.read_parquet(tpath)
    if tf.empty or "team" not in tf.columns:
        return {}

    # A PRE-SEASON delta: the net talent present at match 1, applied to every
    # match of the season, so winter moves are excluded (a January signing must
    # not reach that season's August matches). Exclude-winter WITH A DEFAULT,
    # never `== "summer"`: a legacy file with no `window` column keeps its rows.
    if "window" in tf.columns:
        tf = tf[tf["window"].fillna("summer") != "winter"]
        if tf.empty:
            return {}

    # last completed season's on-pitch importance (2026-27 window ⇒ 2025-2026)
    start = int(season.split("-")[0])
    importance = _player_importance_lookup(f"{start - 1}-{start}")

    # Talent proxy, as of the move: the row's own value at the transfer, else
    # the player's value at the end of the season before. Both are scaled by
    # the dearest player of that previous season. Until 2026-12 this read the
    # season's own squad file, which prices a finished season at its END: a
    # signing who had a great year weighed more in August than he was worth.
    prior = _prior_values(tm_dir, prefix, season)
    at_transfer = pd.to_numeric(
        tf["market_value_at_transfer"]
        if "market_value_at_transfer" in tf.columns
        else pd.Series(np.nan, index=tf.index),
        errors="coerce",
    )
    prior_max = max((value for cands in prior.values() for _age, value in cands), default=0.0)
    vmax = prior_max or float(at_transfer.max() if at_transfer.notna().any() else 0.0)

    def player_weight(idx, name: str, age) -> float:
        key = _normalize_name(name)
        imp = importance.get(key)  # 0..1 centrality (may be None)
        val: float | None = None  # 0..1 talent (may be None)
        if vmax > 0:
            own = at_transfer.loc[idx]
            raw = float(own) if pd.notna(own) and own > 0 else _pick_prior(prior.get(key), _clean_age(age))
            val = None if raw is None else min(raw / vmax, 1.0)
        if imp is not None and val is not None:
            return 0.5 * imp + 0.5 * val
        if val is not None:  # new signing: value-only
            return val
        if imp is not None:  # in our data but no TM value
            return imp
        return 0.15  # unknown player: small floor

    # double-count guard: a player who both returns from loan AND leaves this
    # window is only counted on the departure side.
    out_names = {_normalize_name(n) for n in tf.loc[tf["transfer_type"] == "out", "player_name"]}

    result: dict[str, dict] = {}
    for team, grp in tf.groupby("team"):
        arrivals_w = departures_w = 0.0
        n_in = n_out = 0
        # phantom "End of loan" OUTs for players the club actually bought → drop
        # them from the departure side (a bought-back loanee is not a departure).
        phantom_outs = _loan_to_permanent_outs(grp)
        for idx, row in grp.iterrows():
            cat, mat = _transfer_materiality(row.get("fee_text"), bool(row.get("is_loan")))
            w = player_weight(idx, row["player_name"], row.get("age")) * mat
            direction = row["transfer_type"]
            name = _normalize_name(row["player_name"])
            if direction == "in":
                # skip a loan-return that is also leaving this window
                if cat == "loan_return" and name in out_names:
                    continue
                arrivals_w += w
                n_in += 1
            elif direction == "out":
                # skip a phantom "End of loan" OUT for a bought-back loanee
                if cat == "loan_return" and name in phantom_outs:
                    continue
                departures_w += w
                n_out += 1
        result[team.lower().strip()] = {
            "net_squad_delta": round(arrivals_w - departures_w, 4),
            "arrivals_weight": round(arrivals_w, 4),
            "departures_weight": round(departures_w, 4),
            "material_in": n_in,
            "material_out": n_out,
        }
    log.info("Computed net_squad_delta for %d clubs (%s)", len(result), season)
    return result


def add_transfer_impact_features(feature_df: pd.DataFrame, tm_dir: Path | None = None) -> pd.DataFrame:
    """Winter-window and net-squad-delta columns.

    home/away_jan_arrivals, _jan_spend, _squad_disruption: the club's winter
    window, zero on every match before the window has closed (until 2026-12
    they sat on the whole season, so a September match knew how many players
    would leave in January). home/away_net_squad_delta + net_squad_delta_diff:
    the summer's net talent, the same on every match of the season.
    """
    df = feature_df.copy()
    for side in ("home", "away"):
        df[f"{side}_jan_arrivals"] = 0
        df[f"{side}_jan_spend"] = 0
        df[f"{side}_squad_disruption"] = 0.0
        df[f"{side}_net_squad_delta"] = 0.0
    df["net_squad_delta_diff"] = 0.0

    tm_dir = tm_dir or (DATA_DIR / "external" / "transfermarkt")
    if not tm_dir.exists() or df.empty or "season" not in df.columns:
        log.info("No Transfermarkt data available — transfer features set to defaults")
        return df
    league_key, prefix = _league_prefix(df)
    league_arg = league_key if league_key in ("serie_a", "premier_league") else "serie_a"
    dates = pd.to_datetime(df["match_date"], errors="coerce")

    for season in df["season"].dropna().unique():
        in_season = (df["season"] == season).to_numpy()
        transfers = _read_parquet(tm_dir / f"{prefix}transfers_{str(season).replace('-', '_')}.parquet")
        winter: dict[str, dict] = {}
        if transfers is not None and not transfers.empty and "team" in transfers.columns:
            winter = {
                str(club).lower().strip(): compute_january_window_features(str(club), transfers)
                for club in transfers["team"].dropna().unique()
            }
        try:
            delta = compute_net_squad_delta(season=str(season), league=league_arg, tm_dir=tm_dir)
        except Exception as e:  # noqa: BLE001 — feature must never break the pipeline
            log.warning("net_squad_delta failed for %s: %s", season, e)
            delta = {}
        winter_known = (dates >= winter_known_from(str(season))).to_numpy()
        for side in ("home", "away"):
            clubs = df[f"{side}_team"].astype(str).str.lower().str.strip().to_numpy()
            for i in np.flatnonzero(in_season):
                label = df.index[i]
                window = winter.get(clubs[i]) if winter_known[i] else None
                if window:
                    df.at[label, f"{side}_jan_arrivals"] = window["jan_arrivals"]
                    df.at[label, f"{side}_jan_spend"] = window["jan_spend"]
                    df.at[label, f"{side}_squad_disruption"] = window["squad_disruption"]
                club_delta = delta.get(clubs[i])
                if club_delta:
                    df.at[label, f"{side}_net_squad_delta"] = club_delta["net_squad_delta"]

    df["net_squad_delta_diff"] = df["home_net_squad_delta"] - df["away_net_squad_delta"]
    log.info(
        "Transfer impact: %d matches after a winter window with arrivals, %d with a home net squad delta",
        int(((df["home_jan_arrivals"] + df["away_jan_arrivals"]) > 0).sum()),
        int((df["home_net_squad_delta"] != 0).sum()),
    )
    return df
