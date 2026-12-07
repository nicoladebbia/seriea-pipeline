"""Streaks and recent form, per club, from the matches before each row.

``add_momentum_features`` is the whole module: the current win / unbeaten /
winless / losing run, the scoring and clean-sheet streaks and the points of
the last three and five matches, each counted over the PLAYED matches before
the row (a fixture with no score is not a result).

Until 2026-12-06 six hundred more lines stood below it: "big win momentum",
"comeback momentum", a "late goal trend", a "pressure response" and typed
composite scores (offensive 0.3 / 0.3 / 0.2 / 0.2, psychological 0.4 / 0.3 /
0.3, ...). The feature build never called them; the prediction engine did,
for a ``momentum_analysis`` block on every prediction row that no page drew
and no model read.
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


# =============================================================================
# BASIC STREAK FEATURES (from former momentum.py)
# =============================================================================

def add_momentum_features(team_log: pd.DataFrame) -> pd.DataFrame:
    """Add basic momentum and streak features to the team match log.

    All features use only data BEFORE the current match (shift(1)).

    Columns added:
      win_streak, unbeaten_run, winless_run, loss_streak,
      scoring_streak, clean_sheet_streak,
      form_points_3, form_points_5 (exact sum, not average)

    Parameters
    ----------
    team_log : pd.DataFrame
        Team-level match log with columns: team, match_date, result,
        goals_scored, goals_conceded, points.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with streak columns appended.
    """
    df = team_log.copy()
    df = df.sort_values(["team", "match_date"]).reset_index(drop=True)

    # Pre-compute shifted series per team
    win_streaks = []
    unbeaten_runs = []
    winless_runs = []
    loss_streaks = []
    scoring_streaks = []
    cs_streaks = []
    form_pts_3 = []
    form_pts_5 = []

    for team, group in df.groupby("team"):
        results = group["result"].tolist()
        goals = group["goals_scored"].tolist()
        conceded = group["goals_conceded"].tolist()
        points = group["points"].tolist()

        t_win = []
        t_unbeaten = []
        t_winless = []
        t_loss = []
        t_scoring = []
        t_cs = []
        t_fp3 = []
        t_fp5 = []

        # Running state
        cur_win = 0
        cur_unbeaten = 0
        cur_winless = 0
        cur_loss = 0
        cur_scoring = 0
        cur_cs = 0
        recent_pts: list[float] = []

        for i in range(len(results)):
            # Record BEFORE this match
            if i == 0:
                t_win.append(None)
                t_unbeaten.append(None)
                t_winless.append(None)
                t_loss.append(None)
                t_scoring.append(None)
                t_cs.append(None)
                t_fp3.append(None)
                t_fp5.append(None)
            else:
                t_win.append(cur_win)
                t_unbeaten.append(cur_unbeaten)
                t_winless.append(cur_winless)
                t_loss.append(cur_loss)
                t_scoring.append(cur_scoring)
                t_cs.append(cur_cs)
                t_fp3.append(sum(recent_pts[-3:]) if len(recent_pts) >= 1 else None)
                t_fp5.append(sum(recent_pts[-5:]) if len(recent_pts) >= 1 else None)

            # Update running state with this match. An unplayed fixture row
            # (no score yet) is not a result: it used to count as a 0-0 nobody
            # won, so the row AFTER it (a club's second fixture in the served
            # frame) read every streak reset, one clean sheet more and one
            # match of form points fewer.
            if pd.isna(goals[i]) or pd.isna(conceded[i]):
                continue
            r = results[i]
            gs = goals[i]
            gc = conceded[i]
            pts = points[i] if not pd.isna(points[i]) else 0

            # Win streak
            if r == "W":
                cur_win += 1
            else:
                cur_win = 0

            # Unbeaten run
            if r in ("W", "D"):
                cur_unbeaten += 1
            else:
                cur_unbeaten = 0

            # Winless run
            if r in ("L", "D"):
                cur_winless += 1
            else:
                cur_winless = 0

            # Loss streak
            if r == "L":
                cur_loss += 1
            else:
                cur_loss = 0

            # Scoring streak
            if gs > 0:
                cur_scoring += 1
            else:
                cur_scoring = 0

            # Clean sheet streak
            if gc == 0:
                cur_cs += 1
            else:
                cur_cs = 0

            recent_pts.append(pts)

        win_streaks.extend(t_win)
        unbeaten_runs.extend(t_unbeaten)
        winless_runs.extend(t_winless)
        loss_streaks.extend(t_loss)
        scoring_streaks.extend(t_scoring)
        cs_streaks.extend(t_cs)
        form_pts_3.extend(t_fp3)
        form_pts_5.extend(t_fp5)

    df["win_streak"] = win_streaks
    df["unbeaten_run"] = unbeaten_runs
    df["winless_run"] = winless_runs
    df["loss_streak"] = loss_streaks
    df["scoring_streak"] = scoring_streaks
    df["clean_sheet_streak"] = cs_streaks
    df["form_points_3"] = form_pts_3
    df["form_points_5"] = form_pts_5

    return df
