"""League standing and motivation features.

Computes the league position, points total, goal difference and motivation
indicators (relegation zone, CL zone, title race) of each team at each match
from the table as it stood when the match's DAY began.

The table moves one date at a time. Until 2026-12-04 it moved one ROW at a
time, so a match read the results of whichever matches of its own day
happened to sit above it in the frame: the training row of a Sunday 18:00
match knew the Sunday 15:00 scores, the row served that morning did not, and
because the sort was not stable the order inside a day, and with it the
positions, changed from one build to the next (a blind rebuild of two played
matchweeks moved ``away_position_momentum`` on a match none of whose inputs
had changed). Ties in the table were broken by which club the frame happened
to mention first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_TABLE_STATS = ("points", "gd", "goals_for", "wins", "draws", "losses")
MOMENTUM_MATCHES = 5      # position now against position this many of the club's own matches ago
CL_PLACE = 4              # last Champions League place
RELEGATION_PLACE = 18     # first relegation place


def add_league_position_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Add league standing features to the match-level table.

    Every row reads the table of its (season, league) as the row's date
    began: a row never reads another match of its own day, and the order of
    the rows inside a day changes nothing. Rows come back sorted by date.

    Columns added (for both home_ and away_ prefixes):
      {prefix}_league_pos         - league position; NaN until the club has played this season
      {prefix}_league_points      - cumulative points
      {prefix}_league_gd          - goal difference
      {prefix}_league_goals_for   - total goals scored
      {prefix}_league_wins        - total wins
      {prefix}_league_draws       - total draws
      {prefix}_league_losses      - total losses
      {prefix}_in_relegation_zone - 1 if position >= 18
      {prefix}_in_cl_zone         - 1 if position <= 4
      {prefix}_in_el_zone         - 1 if position in [5, 6]
      {prefix}_in_title_race      - 1 if position <= 2
      {prefix}_points_to_cl_zone    - points minus the points of the club in 4th
      {prefix}_points_to_relegation - points minus the points of the club in 18th
      {prefix}_position_momentum  - places gained over the club's last 5 matches of the season
      league_position_diff        - home position - away position (negative = home higher)
      position_momentum_diff      - home momentum - away momentum (a missing one counts 0)
    """
    df = matches.copy()
    df["_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.sort_values("_date", kind="stable").reset_index(drop=True)
    day = df["_date"].dt.normalize()

    n = len(df)
    out = {
        f"{prefix}_league_{stat}": np.full(n, np.nan)
        for prefix in ("home", "away")
        for stat in ("pos", *_TABLE_STATS)
    }
    for prefix in ("home", "away"):
        for name in ("points_to_cl_zone", "points_to_relegation", "position_momentum"):
            out[f"{prefix}_{name}"] = np.full(n, np.nan)

    home_team = df["home_team"].to_numpy(dtype=object)
    away_team = df["away_team"].to_numpy(dtype=object)
    home_score = pd.to_numeric(df["home_score"], errors="coerce").to_numpy(dtype=float)
    away_score = pd.to_numeric(df["away_score"], errors="coerce").to_numpy(dtype=float)

    # Standings are per (season, league) so that two competitions never share a table.
    keys = ["season", "league"] if "league" in df.columns else ["season"]
    for _key, group in df.groupby(keys, sort=False, dropna=False):
        rows = group.index.to_numpy()
        clubs = sorted({str(t) for t in np.concatenate([home_team[rows], away_team[rows]]) if isinstance(t, str) and t})
        stats = {club: _blank() for club in clubs}
        seen: dict[str, list[float]] = {club: [] for club in clubs}
        for _date, todays in pd.Series(rows, index=rows).groupby(day.loc[rows], sort=True, dropna=False):
            today = todays.to_numpy()
            table = _compute_standings(stats)
            at_cl, at_drop = _points_at(table, CL_PLACE), _points_at(table, RELEGATION_PLACE)
            for i in today:
                for prefix, club in (("home", home_team[i]), ("away", away_team[i])):
                    line = table.get(club)
                    if line is None:
                        continue
                    pos = float(line["position"]) if line["played"] else np.nan
                    out[f"{prefix}_league_pos"][i] = pos
                    for stat in _TABLE_STATS:
                        out[f"{prefix}_league_{stat}"][i] = line["gf" if stat == "goals_for" else stat]
                    out[f"{prefix}_points_to_cl_zone"][i] = line["points"] - at_cl
                    out[f"{prefix}_points_to_relegation"][i] = line["points"] - at_drop
                    earlier = seen[club]
                    if len(earlier) >= MOMENTUM_MATCHES:
                        # positive = climbing (was 10th, now 7th: 10 - 7 = 3)
                        out[f"{prefix}_position_momentum"][i] = earlier[-MOMENTUM_MATCHES] - pos
                    # "the club's last 5 matches" are matches played: an unplayed
                    # fixture row is not one of them
                    if not (np.isnan(home_score[i]) or np.isnan(away_score[i])):
                        earlier.append(pos)
            # only now do the day's results move the table
            for i in today:
                hs, as_ = home_score[i], away_score[i]
                if np.isnan(hs) or np.isnan(as_) or home_team[i] not in stats or away_team[i] not in stats:
                    continue
                _record(stats[home_team[i]], int(hs), int(as_))
                _record(stats[away_team[i]], int(as_), int(hs))

    for name, values in out.items():
        df[name] = values

    # Derive motivation indicators
    for prefix in ("home", "away"):
        pos = df[f"{prefix}_league_pos"]
        df[f"{prefix}_in_relegation_zone"] = (pos >= RELEGATION_PLACE).astype(float).where(pos.notna())
        df[f"{prefix}_in_cl_zone"] = (pos <= CL_PLACE).astype(float).where(pos.notna())
        df[f"{prefix}_in_el_zone"] = pos.isin([5, 6]).astype(float).where(pos.notna())
        df[f"{prefix}_in_title_race"] = (pos <= 2).astype(float).where(pos.notna())

    # Position difference (negative = home team is higher in the table)
    df["league_position_diff"] = df["home_league_pos"] - df["away_league_pos"]
    df["position_momentum_diff"] = df["home_position_momentum"].fillna(0) - df["away_position_momentum"].fillna(0)

    df.drop(columns=["_date"], inplace=True)
    return df


def _blank() -> dict:
    return {"points": 0, "gd": 0, "gf": 0, "wins": 0, "draws": 0, "losses": 0, "played": 0}


def _record(club: dict, scored: int, conceded: int) -> None:
    """One finished match into a club's line of the table."""
    club["gf"] += scored
    club["gd"] += scored - conceded
    club["played"] += 1
    if scored > conceded:
        club["points"] += 3
        club["wins"] += 1
    elif scored < conceded:
        club["losses"] += 1
    else:
        club["points"] += 1
        club["draws"] += 1


def _points_at(table: dict[str, dict], place: int) -> float:
    """Points of the club in ``place``; NaN while the table has no such place or nobody has played."""
    if not any(line["played"] for line in table.values()):
        return float("nan")
    for line in table.values():
        if line["position"] == place:
            return float(line["points"])
    return float("nan")


def _compute_standings(team_stats: dict[str, dict]) -> dict[str, dict]:
    """Compute current standings from cumulative team stats.

    Returns dict of team -> {position, points, gd, gf, ...}
    """
    if not team_stats:
        return {}

    # Points, goal difference, goals for (all descending); level clubs by name,
    # so the table does not depend on the order the clubs were first seen in.
    teams = sorted(
        team_stats.keys(),
        key=lambda t: (
            -team_stats[t]["points"],
            -team_stats[t]["gd"],
            -team_stats[t]["gf"],
            str(t),
        ),
    )

    result = {}
    for i, team in enumerate(teams, start=1):
        result[team] = {
            "position": i,
            **team_stats[team],
        }
    return result
