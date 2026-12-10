"""Download historical betting odds from football-data.co.uk.

football-data.co.uk provides FREE CSV files with historical match results
and betting odds from 15+ bookmakers for top European leagues from 1993/94 onwards.

URL pattern: https://www.football-data.co.uk/mmz4281/{YYMM}/{LEAGUE_CODE}.csv
  - I1 = Serie A, E0 = Premier League, SP1 = La Liga,
    D1 = Bundesliga, F1 = Ligue 1
  - YYMM = e.g. "2425" for 2024-2025

CSV columns include:
  - Match: Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR
  - Odds: B365H/D/A, BWH/D/A, IWH/D/A, PSH/D/A, WHH/D/A, VCH/D/A
  - Totals: B365>2.5, B365<2.5, P>2.5, P<2.5
  - Asian Handicap: B365AHH, B365AHA, PAHH, PAHA
  - Market: MaxH/D/A, AvgH/D/A, Max>2.5, Avg>2.5
"""

from __future__ import annotations

import logging
import os
import time
from io import StringIO
from typing import Any

import pandas as pd
import requests

from config.settings import DATA_DIR, DEFAULT_LEAGUE, LEAGUES, get_current_season, unique_tmp_path

log = logging.getLogger(__name__)

ODDS_DIR = DATA_DIR / "external" / "odds"
BASE_URL = "https://www.football-data.co.uk/mmz4281"
# football-data.co.uk rewrites the file of the season in play after every round
# (results, match counts and the closing prices). A finished season's file is final.
SEASON_FILE_MAX_AGE_H = 20.0


# Season code mapping: "2024-2025" -> "2425"
def _season_code(season: str) -> str:
    """Convert '2024-2025' to '2425'."""
    parts = season.split("-")
    return parts[0][-2:] + parts[1][-2:]


# Key odds columns to extract (subset of all available)
ODDS_COLUMNS = {
    # Match identification
    "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",
    # Bet365 1X2
    "B365H", "B365D", "B365A",
    # Pinnacle 1X2 (sharpest bookmaker)
    "PSH", "PSD", "PSA",
    # Market consensus
    "MaxH", "MaxD", "MaxA",
    "AvgH", "AvgD", "AvgA",
    # Over/Under 2.5 goals
    "B365>2.5", "B365<2.5",
    "P>2.5", "P<2.5",
    "Max>2.5", "Max<2.5",
    "Avg>2.5", "Avg<2.5",
    # Asian Handicap
    "AHh",  # handicap size
    "B365AHH", "B365AHA",
    "PAHH", "PAHA",
    "MaxAHH", "MaxAHA",
    "AvgAHH", "AvgAHA",
    # Betfair Exchange
    "BFH", "BFD", "BFA",
    # Closing odds (for line velocity: opening → closing movement)
    "B365CH", "B365CD", "B365CA",
    "PSCH", "PSCD", "PSCA",
    "MaxCH", "MaxCD", "MaxCA",
    "AvgCH", "AvgCD", "AvgCA",
    "B365C>2.5", "B365C<2.5",
    "PC>2.5", "PC<2.5",
    "MaxC>2.5", "MaxC<2.5",
    "AvgC>2.5", "AvgC<2.5",
    "AHCh",  # closing handicap size
    "B365CAHH", "B365CAHA",
    "PCAHH", "PCAHA",
}


def download_odds(season: str, league: str | None = None) -> pd.DataFrame:
    """Download odds CSV for a given season and league.

    Args:
        season: e.g. "2024-2025"
        league: league key from LEAGUES dict (e.g. "serie_a", "premier_league").
                Defaults to DEFAULT_LEAGUE.

    Returns:
        DataFrame with odds data for all matches in the season.
    """
    if league is None:
        league = DEFAULT_LEAGUE

    league_code, league_name = LEAGUES[league]
    code = _season_code(season)
    url = f"{BASE_URL}/{code}/{league_code}.csv"

    cache_path = ODDS_DIR / f"{league_code}_{code}.csv"
    if cache_path.exists():
        log.info("Loading cached odds from %s", cache_path)
        try:
            # the files end in blank lines; the download below drops them too
            return pd.read_csv(cache_path).dropna(how="all")
        except Exception:
            # Corrupted cache, re-download
            cache_path.unlink()

    log.info("Downloading %s odds from %s", league_name, url)
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as e:
        log.error("Failed to download odds for %s %s: %s", league_name, season, e)
        return pd.DataFrame()

    # Save raw CSV
    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(resp.text)

    try:
        df = pd.read_csv(StringIO(resp.text))
    except Exception as e:
        log.error("Failed to parse CSV for %s %s: %s", league_name, season, e)
        return pd.DataFrame()

    # Drop fully-empty rows (football-data sometimes has trailing empty rows)
    df = df.dropna(how="all")

    log.info("Downloaded %d matches with odds for %s %s", len(df), league_name, season)
    return df


def _result_rows(frame: pd.DataFrame) -> int:
    """Rows of a season file that are a match (the files end in blank lines)."""
    if frame.empty or "HomeTeam" not in frame.columns or "AwayTeam" not in frame.columns:
        return 0
    return int(frame.dropna(subset=["HomeTeam", "AwayTeam"]).shape[0])


def refresh_season_file(
    season: str | None = None, league: str | None = None, max_age_hours: float = SEASON_FILE_MAX_AGE_H
) -> dict[str, Any]:
    """Bring the season in play's football-data.co.uk file up to date.

    ``download_odds`` is cache-first: it reads the file on disk when there is
    one and never looks at the site again. That is right for a finished season
    and wrong for the one being played: until 2026-12-05 the current season's
    file was whatever the first download held, so no match played after it
    ever had a closing price in the feature frame, and the O/U benchmark
    against the market (the evidence that unlocks real stakes) stopped
    growing the day the file was fetched.

    This is the fetch, kept apart from every reader: called by the daily
    ingest and the weekly job, never by a feature build. The file is asked
    for again only when the copy on disk is older than ``max_age_hours``.
    A download that fails, does not parse, or holds fewer matches than the
    copy on disk (a truncated body, an error page) changes nothing. An
    identical file is not rewritten; its mtime moves so the next look is
    ``max_age_hours`` away.

    ``status``: fresh (not asked) / updated / unchanged / failed / rejected /
    not_current (a finished season is never refreshed).
    """
    league = league or DEFAULT_LEAGUE
    season = season or get_current_season()
    league_code, league_name = LEAGUES[league]
    cache_path = ODDS_DIR / f"{league_code}_{_season_code(season)}.csv"
    report: dict[str, Any] = {"season": season, "status": "fresh", "rows_before": None, "rows_after": None}
    if season != get_current_season():
        report["status"] = "not_current"
        return report

    held_text: str | None = None
    if cache_path.exists():
        try:
            held_text = cache_path.read_text()
            report["rows_before"] = _result_rows(pd.read_csv(StringIO(held_text)))
        except (OSError, ValueError):
            held_text, report["rows_before"] = None, None  # unreadable: any good download replaces it
        else:
            age_h = (time.time() - cache_path.stat().st_mtime) / 3600
            if age_h <= max_age_hours:
                report["rows_after"] = report["rows_before"]
                return report

    url = f"{BASE_URL}/{_season_code(season)}/{league_code}.csv"
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        fresh = pd.read_csv(StringIO(resp.text))
    except (requests.RequestException, ValueError) as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", rows_after=report["rows_before"])
        log.warning("football-data.co.uk %s %s not refreshed (%s): the copy on disk stands",
                    league_name, season, report["error"])
        return report

    rows = _result_rows(fresh)
    if rows == 0 or rows < (report["rows_before"] or 0):
        report.update(status="rejected", rows_after=report["rows_before"],
                      error=f"the download holds {rows} matches, the copy on disk {report['rows_before']}")
        log.warning("football-data.co.uk %s %s download refused: %s", league_name, season, report["error"])
        return report

    report["rows_after"] = rows
    if held_text is not None and resp.text == held_text:
        os.utime(cache_path, None)
        report["status"] = "unchanged"
        return report
    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(cache_path)
    try:
        tmp.write_text(resp.text)
        tmp.replace(cache_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    report["status"] = "updated"
    log.info("football-data.co.uk %s %s: %s -> %d matches", league_name, season, report["rows_before"], rows)
    return report


def download_all_odds(
    seasons: list[str] | None = None,
    league: str | None = None,
) -> pd.DataFrame:
    """Download odds for all configured seasons for a league."""
    from config.settings import SEASONS
    if seasons is None:
        seasons = SEASONS
    if league is None:
        league = DEFAULT_LEAGUE

    all_dfs = []
    for season in seasons:
        df = download_odds(season, league=league)
        if not df.empty:
            df["season"] = season
            all_dfs.append(df)

    if not all_dfs:
        return pd.DataFrame()

    return pd.concat(all_dfs, ignore_index=True)


def merge_odds_with_matches(matches: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """Merge odds data into the matches DataFrame.

    Matches on (home_team, away_team, date) since match_ids differ between sources.
    """
    if odds.empty:
        log.warning("No odds data to merge")
        return matches

    # Normalize team names in odds to match our pipeline names
    from config.team_names import normalize_team

    odds = odds.copy()

    # Normalize old-format column names (pre-2019 CSVs use BbMx/BbAv prefix)
    OLD_TO_NEW = {
        "BbMxH": "MaxH", "BbAvH": "AvgH",
        "BbMxD": "MaxD", "BbAvD": "AvgD",
        "BbMxA": "MaxA", "BbAvA": "AvgA",
        "BbMx>2.5": "Max>2.5", "BbAv>2.5": "Avg>2.5",
        "BbMx<2.5": "Max<2.5", "BbAv<2.5": "Avg<2.5",
        "BbAHh": "AHh",
        "BbMxAHH": "MaxAHH", "BbAvAHH": "AvgAHH",
        "BbMxAHA": "MaxAHA", "BbAvAHA": "AvgAHA",
    }
    renames = {old: new for old, new in OLD_TO_NEW.items()
               if old in odds.columns and new not in odds.columns}
    if renames:
        odds = odds.rename(columns=renames)
        log.info("Normalized %d old-format odds columns: %s",
                 len(renames), list(renames.keys()))

    # Drop rows with missing team names (trailing empty rows in CSVs)
    if "HomeTeam" in odds.columns:
        odds = odds.dropna(subset=["HomeTeam", "AwayTeam"])
        odds["home_team_norm"] = odds["HomeTeam"].apply(normalize_team)
    if "AwayTeam" in odds.columns:
        odds["away_team_norm"] = odds["AwayTeam"].apply(normalize_team)

    # Parse date
    if "Date" in odds.columns:
        odds["match_date_norm"] = pd.to_datetime(
            odds["Date"], format="mixed", dayfirst=True, errors="coerce"
        ).dt.date.astype(str)

    matches = matches.copy()
    matches["_match_date_str"] = pd.to_datetime(
        matches["match_date"], errors="coerce"
    ).dt.date.astype(str)

    # Select odds columns that exist. sorted(): ODDS_COLUMNS is a set, and its
    # iteration order changes with every process, so two builds of the same
    # inputs wrote the same 52 columns in two different orders (found
    # 2026-12-05 comparing two frames cell for cell). Nothing reads the frame
    # by position, but the copy-dedup keeps the EARLIER of two equal columns.
    available_odds = sorted(c for c in ODDS_COLUMNS if c in odds.columns
                            and c not in ("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"))
    odds_subset = odds[["home_team_norm", "away_team_norm", "match_date_norm"] + available_odds].copy()
    odds_subset = odds_subset.rename(columns={c: f"odds_{c}" for c in available_odds})

    result = matches.merge(
        odds_subset,
        left_on=["home_team", "away_team", "_match_date_str"],
        right_on=["home_team_norm", "away_team_norm", "match_date_norm"],
        how="left",
    )

    # Cleanup merge keys
    result.drop(
        columns=["home_team_norm", "away_team_norm", "match_date_norm", "_match_date_str"],
        errors="ignore",
        inplace=True,
    )

    matched = result[[c for c in result.columns if c.startswith("odds_")]].notna().any(axis=1).sum()
    log.info("Merged odds: %d/%d matches matched", matched, len(matches))

    return result


def compute_implied_probabilities(df: pd.DataFrame) -> pd.DataFrame:
    """Convert decimal odds to implied probabilities with overround removal.

    Uses Pinnacle odds (PSH/PSD/PSA) as they are the sharpest,
    falling back to market average (AvgH/AvgD/AvgA).

    Columns added:
      implied_home_prob, implied_draw_prob, implied_away_prob
    """
    df = df.copy()

    for prefix, h_col, d_col, a_col in [
        ("pinnacle", "odds_PSH", "odds_PSD", "odds_PSA"),
        ("market", "odds_AvgH", "odds_AvgD", "odds_AvgA"),
    ]:
        if all(c in df.columns for c in (h_col, d_col, a_col)):
            h = pd.to_numeric(df[h_col], errors="coerce")
            d = pd.to_numeric(df[d_col], errors="coerce")
            a = pd.to_numeric(df[a_col], errors="coerce")

            # Raw implied probabilities
            raw_h = 1 / h
            raw_d = 1 / d
            raw_a = 1 / a

            # Overround (should sum to >1)
            overround = raw_h + raw_d + raw_a

            # Normalize to true probabilities
            df[f"{prefix}_home_prob"] = raw_h / overround
            df[f"{prefix}_draw_prob"] = raw_d / overround
            df[f"{prefix}_away_prob"] = raw_a / overround
            df[f"{prefix}_overround"] = overround

    # Over/Under 2.5 goals implied probabilities
    for prefix, over_col, under_col in [
        ("pinnacle_ou", "odds_P>2.5", "odds_P<2.5"),
        ("market_ou", "odds_Avg>2.5", "odds_Avg<2.5"),
    ]:
        if all(c in df.columns for c in (over_col, under_col)):
            over = pd.to_numeric(df[over_col], errors="coerce")
            under = pd.to_numeric(df[under_col], errors="coerce")

            raw_over = 1 / over
            raw_under = 1 / under
            overround = raw_over + raw_under

            df[f"{prefix}_over_prob"] = raw_over / overround
            df[f"{prefix}_under_prob"] = raw_under / overround
            df[f"{prefix}_overround"] = overround

    return df
