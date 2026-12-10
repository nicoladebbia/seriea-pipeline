"""Season-to-date yellow cards per club, counted before each match.

``home_total_yellows`` / ``away_total_yellows``: the yellow cards each club had
been shown in the season before the match kicked off, from the match record's
``home_yellow_cards`` / ``away_yellow_cards``. A match's own cards are added
after its row is written, and a fixture with no cards yet adds nothing.

Until 2026-12-05 this module also counted suspended and at-risk players from
FBref's per-player table. That table does not exist any more, so every build
took this path behind two warnings and wrote four all-zero columns the cleanup
dropped. The per-player count it would have produced was also wrong: a player
counted as suspended for as long as his season total sat on a threshold, weeks
after the ban was served. The record now carries yellow and red cards per
player per match (``player_match_stats.parquet``, 2010-11 on), so a real
who-misses-the-next-match column can be built from it; it comes back measured
against the models, not as a placeholder.
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


def compute_suspension_features(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Add ``home_total_yellows`` / ``away_total_yellows`` to a matches frame.

    Needs match_date, season, home_team, away_team and the two yellow-card
    columns; a frame without the card columns is returned as it came. Rows come
    back in date order with a fresh index, as they always did.
    """
    if "home_yellow_cards" not in matches_df.columns or "away_yellow_cards" not in matches_df.columns:
        log.info("No yellow-card columns in the frame; no season yellow totals")
        return matches_df

    df = matches_df.copy()
    df["_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.sort_values("_date").reset_index(drop=True)

    shown: dict[tuple[str, str], int] = {}
    home_totals: list[int] = []
    away_totals: list[int] = []
    for season, home, away, h_yc, a_yc in zip(
        df["season"] if "season" in df.columns else [""] * len(df),
        df["home_team"],
        df["away_team"],
        pd.to_numeric(df["home_yellow_cards"], errors="coerce").fillna(0),
        pd.to_numeric(df["away_yellow_cards"], errors="coerce").fillna(0),
        strict=True,
    ):
        home_totals.append(shown.get((home, season), 0))
        away_totals.append(shown.get((away, season), 0))
        shown[(home, season)] = shown.get((home, season), 0) + int(h_yc)
        shown[(away, season)] = shown.get((away, season), 0) + int(a_yc)

    df["home_total_yellows"] = home_totals
    df["away_total_yellows"] = away_totals
    return df.drop(columns=["_date"])
