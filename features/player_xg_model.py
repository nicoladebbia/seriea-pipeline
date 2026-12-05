#!/usr/bin/env python3
"""Player-Level xG Modeling - Phase 2 Implementation

Creates individual player xG profiles and lineup-based team xG predictions.

Key features:
1. Player xG/90 profiles - career and recent form
2. Lineup-based team xG aggregation
3. Key player absence impact modeling
4. Player vs opponent strength adjustments

This enables more accurate xG predictions by:
- Accounting for which specific players are playing
- Modeling the impact of injuries/suspensions
- Identifying team dependency on star players
"""

import json
import logging
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from storage.paths import parsed_path
from config.settings import DATA_DIR, atomic_write_json
from config.team_names import normalize_team
from scraper.lineup_fetcher import normalize_player_name

log = logging.getLogger(__name__)


class PlayerXGProfile:
    """Individual player xG profile with career and form stats."""

    def __init__(self, player_name: str, team: str):
        self.player_name = player_name
        self.team = team
        self.position: Optional[str] = None
        self.matches_played = 0
        self.total_minutes = 0
        self.total_xg = 0.0
        self.total_xa = 0.0
        self.total_goals = 0
        self.total_assists = 0
        self.recent_matches: List[Dict] = []  # Last 10 matches

    @property
    def xg_per_90(self) -> float:
        """Expected goals per 90 minutes."""
        if self.total_minutes < 90:
            return 0.0
        return (self.total_xg / self.total_minutes) * 90

    @property
    def xa_per_90(self) -> float:
        """Expected assists per 90 minutes."""
        if self.total_minutes < 90:
            return 0.0
        return (self.total_xa / self.total_minutes) * 90

    @property
    def xg_xa_per_90(self) -> float:
        """Combined xG+xA per 90."""
        return self.xg_per_90 + self.xa_per_90

    @property
    def recent_form_xg(self) -> float:
        """xG/90 over last 5 matches with exponential recency weighting.

        Most recent match gets weight 5, then 4, 3, 2, 1.
        This captures hot/cold streaks better than equal weighting.
        """
        if len(self.recent_matches) < 3:
            return self.xg_per_90

        recent = self.recent_matches[-5:]
        n = len(recent)

        # Exponential decay weights: most recent = highest
        weights = list(range(1, n + 1))  # [1, 2, 3, 4, 5]
        total_weighted_xg = 0.0
        total_weighted_mins = 0.0

        for i, m in enumerate(recent):
            mins = m.get("minutes", 0)
            xg = m.get("xg", 0)
            w = weights[i]
            total_weighted_xg += xg * w
            total_weighted_mins += mins * w

        if total_weighted_mins < 200:
            return self.xg_per_90
        form_xg = (total_weighted_xg / total_weighted_mins) * 90
        # Cap at 3x career average to prevent tiny-sample outliers
        career = self.xg_per_90
        if career > 0:
            form_xg = min(form_xg, career * 3.0)
        return form_xg

    @property
    def recent_form_xa(self) -> float:
        """xA/90 over last 5 matches with exponential recency weighting."""
        if len(self.recent_matches) < 3:
            return self.xa_per_90

        recent = self.recent_matches[-5:]
        n = len(recent)
        weights = list(range(1, n + 1))
        total_weighted_xa = 0.0
        total_weighted_mins = 0.0

        for i, m in enumerate(recent):
            mins = m.get("minutes", 0)
            xa = m.get("xa", 0)
            w = weights[i]
            total_weighted_xa += xa * w
            total_weighted_mins += mins * w

        if total_weighted_mins < 200:
            return self.xa_per_90
        form_xa = (total_weighted_xa / total_weighted_mins) * 90
        # Cap at 3x career average to prevent tiny-sample outliers
        career = self.xa_per_90
        if career > 0:
            form_xa = min(form_xa, career * 3.0)
        return form_xa

    def add_match(self, match_data: Dict):
        """Add a match to the player's profile."""
        self.matches_played += 1
        minutes = match_data.get("minutes", 0)
        self.total_minutes += minutes
        self.total_xg += match_data.get("xg", 0)
        self.total_xa += match_data.get("xa", match_data.get("xg_assist", 0))
        self.total_goals += match_data.get("goals", 0)
        self.total_assists += match_data.get("assists", 0)

        # Keep last 10 matches for form
        self.recent_matches.append({
            "match_id": match_data.get("match_id"),
            "minutes": minutes,
            "xg": match_data.get("xg", 0),
            "xa": match_data.get("xa", match_data.get("xg_assist", 0)),
            "goals": match_data.get("goals", 0),
        })
        if len(self.recent_matches) > 10:
            self.recent_matches.pop(0)

    def infer_position(self) -> str:
        """Infer position from xG/xA patterns."""
        if self.total_minutes < 90:
            return "SUB"
        xg90 = self.xg_per_90
        xa90 = self.xa_per_90
        ga90 = xg90 + xa90
        if xg90 == 0 and xa90 == 0 and self.total_minutes > 2500:
            return "GK"
        if xg90 > 0.35:
            return "ST"
        if xg90 > 0.15 or ga90 > 0.4:
            return "AM"
        if ga90 > 0.15:
            return "CM"
        return "CB"

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        pos = self.position if self.position else self.infer_position()
        return {
            "player_name": self.player_name,
            "team": self.team,
            "position": pos,
            "matches_played": self.matches_played,
            "total_minutes": self.total_minutes,
            "total_xg": round(self.total_xg, 3),
            "total_xa": round(self.total_xa, 3),
            "xg_per_90": round(self.xg_per_90, 3),
            "xa_per_90": round(self.xa_per_90, 3),
            "xg_xa_per_90": round(self.xg_xa_per_90, 3),
            "recent_form_xg": round(self.recent_form_xg, 3),
            "recent_form_xa": round(self.recent_form_xa, 3),
        }


class PlayerXGDatabase:
    """Database of all player xG profiles."""

    def __init__(self):
        self.profiles: Dict[str, PlayerXGProfile] = {}  # key: "player_name|team"
        self.team_profiles: Dict[str, Dict[str, PlayerXGProfile]] = defaultdict(dict)
        self.loaded = False

    def _player_key(self, player: str, team: str) -> str:
        return f"{player}|{team}"

    def get_profile(self, player: str, team: str) -> Optional[PlayerXGProfile]:
        """Get a player's profile."""
        key = self._player_key(player, team)
        return self.profiles.get(key)

    def get_or_create(self, player: str, team: str) -> PlayerXGProfile:
        """Get or create a player profile."""
        key = self._player_key(player, team)
        if key not in self.profiles:
            self.profiles[key] = PlayerXGProfile(player, team)
            self.team_profiles[team][player] = self.profiles[key]
        return self.profiles[key]

    def build_from_match_data(self, player_stats_path: Path = None) -> bool:
        """Build profiles from match-level player stats."""
        if player_stats_path is None:
            player_stats_path = parsed_path("player_stats")

        if not player_stats_path.exists():
            log.warning(f"Player stats not found: {player_stats_path}")
            return False

        df = pd.read_parquet(player_stats_path)
        log.info(f"Building player profiles from {len(df):,} records")

        # Convert numeric columns
        for col in ["minutes", "goals", "assists", "xg", "npxg", "xg_assist"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # Sort by match to ensure chronological order
        if "match_id" in df.columns:
            df = df.sort_values("match_id")

        for _, row in df.iterrows():
            player = row.get("player")
            team = row.get("team")

            if not player or not team or pd.isna(player):
                continue

            profile = self.get_or_create(player, team)
            profile.add_match({
                "match_id": row.get("match_id"),
                "minutes": row.get("minutes", 0),
                "xg": row.get("xg", 0),
                "xa": row.get("xg_assist", 0),
                "goals": row.get("goals", 0),
                "assists": row.get("assists", 0),
            })

        self.loaded = True
        log.info(f"Built {len(self.profiles)} player profiles for {len(self.team_profiles)} teams")
        self.validate_against_squads()
        return True

    def get_team_top_contributors(self, team: str, n: int = 5, metric: str = "xg_xa_per_90") -> List[Tuple[str, float]]:
        """Get top N contributors for a team by specified metric."""
        team_players = self.team_profiles.get(team, {})
        if not team_players:
            return []

        scored = []
        for player, profile in team_players.items():
            if profile.total_minutes >= 270:  # At least 3 full matches
                if metric == "xg_per_90":
                    score = profile.xg_per_90
                elif metric == "xa_per_90":
                    score = profile.xa_per_90
                else:
                    score = profile.xg_xa_per_90
                scored.append((player, score))

        return sorted(scored, key=lambda x: x[1], reverse=True)[:n]

    def save(self, path: Path = None):
        """Save profiles to JSON."""
        if path is None:
            path = DATA_DIR / "features" / "player_xg_profiles.json"

        data = {
            key: profile.to_dict()
            for key, profile in self.profiles.items()
        }

        atomic_write_json(path, data, indent=2)  # makes the parent directory itself
        log.info(f"Saved {len(data)} player profiles to {path}")

    def load(self, path: Path = None) -> bool:
        """Load profiles from JSON."""
        if path is None:
            path = DATA_DIR / "features" / "player_xg_profiles.json"

        if not path.exists():
            return False

        with open(path) as f:
            data = json.load(f)

        for key, profile_data in data.items():
            player = profile_data["player_name"]
            team = profile_data["team"]
            profile = self.get_or_create(player, team)
            profile.matches_played = profile_data["matches_played"]
            profile.total_minutes = profile_data["total_minutes"]
            profile.total_xg = profile_data["total_xg"]
            profile.total_xa = profile_data["total_xa"]
            stored_pos = profile_data.get("position")
            if stored_pos and stored_pos not in (None, "None", "SUB"):
                profile.position = stored_pos

        self.loaded = True
        log.info(f"Loaded {len(self.profiles)} player profiles")
        self.validate_against_squads()
        return True


    def build_from_sofascore(self, sofascore_path: Path = None) -> bool:
        """Build the profiles from the match record's player rows.

        The table keeps its Sofascore-era path and this method its name, but
        every row is ESPN's since the 2026-12 rebuild (``source="espn"``):
        position group, minutes, goals, assists, shots, and xG / xA from our
        own shot model. No rating and no key passes: the record holds none.
        """
        if sofascore_path is None:
            sofascore_path = DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet"

        if not sofascore_path.exists():
            log.warning("Match record player table not found: %s", sofascore_path)
            return False

        df = pd.read_parquet(sofascore_path)
        log.info("Building player profiles from %d player rows of the match record", len(df))

        # Convert numeric columns
        for col in ["minutes", "goals", "assists", "xg", "xa", "total_shots",
                     "rating", "key_passes", "is_starter"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # Sort by date for chronological processing
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values("date")

        # Position mapping (SofaScore G/D/M/F → our position labels)
        pos_map = {"F": "ST", "M": "CM", "D": "CB", "G": "GK"}

        added = 0
        for _, row in df.iterrows():
            player = row.get("player_name")
            team = row.get("team")
            if not player or not team or pd.isna(player):
                continue

            # Normalize team name using canonical mapping
            team_norm = normalize_team(team)

            profile = self.get_or_create(player, team_norm)

            # Set position from SofaScore if not already set
            ss_pos = row.get("position", "")
            if ss_pos and (not profile.position or profile.position in (None, "SUB")):
                profile.position = pos_map.get(ss_pos, ss_pos)

            # Add match data (xG from SofaScore is more reliable for recent seasons)
            xg_val = row.get("xg", 0)
            xa_val = row.get("xa", 0)

            # Only add if this match has meaningful data
            if row.get("minutes", 0) > 0:
                profile.add_match({
                    "match_id": row.get("match_id"),
                    "minutes": row.get("minutes", 0),
                    "xg": xg_val if not pd.isna(xg_val) else 0,
                    "xa": xa_val if not pd.isna(xa_val) else 0,
                    "goals": row.get("goals", 0),
                    "assists": row.get("assists", 0),
                })
                added += 1

        log.info("Added %d player rows of the match record to player profiles "
                 "(%d total profiles, %d teams)",
                 added, len(self.profiles), len(self.team_profiles))
        self.loaded = True
        return True

    def validate_against_squads(self, squads_path: Path = None) -> int:
        """Remove profiles for players no longer at their listed team.

        Cross-references current squad rosters to prune departed players.

        Args:
            squads_path: Path to current_squads.json. Uses default if None.

        Returns:
            Number of profiles removed.
        """
        if squads_path is None:
            squads_path = DATA_DIR / "squads" / "current_squads.json"

        if not squads_path.exists():
            return 0

        try:
            with open(squads_path) as f:
                squad_data = json.load(f)
        except Exception:
            return 0

        teams = squad_data.get("teams", {})
        if not teams:
            return 0

        # Build set of (normalized_name, team) for current players
        current_players = set()
        for team_name, team_data in teams.items():
            for player in team_data.get("players", []):
                norm = normalize_player_name(player.get("name", ""))
                if norm:
                    current_players.add((norm, team_name))

        # Find profiles to remove
        to_remove = []
        for key, profile in self.profiles.items():
            team = profile.team
            # Only validate teams that appear in squad data
            if team not in teams:
                continue
            norm = normalize_player_name(profile.player_name)
            if (norm, team) not in current_players:
                to_remove.append(key)

        # Remove departed players
        for key in to_remove:
            profile = self.profiles.pop(key)
            team_dict = self.team_profiles.get(profile.team, {})
            team_dict.pop(profile.player_name, None)

        if to_remove:
            log.info(f"Removed {len(to_remove)} departed player profiles from xG database")

        return len(to_remove)


class LineupXGPredictor:
    """Predicts a team's expected goals from the players expected to start.

    Everything comes from the ESPN match record (shot-model xG): the players'
    xG per 90, the team's recent xG for and against, the league average and
    the home / away split. Until 2026-12-04 the team half read Understat
    files that no longer exist, so every team fell back to a hand-set 0.65
    scale over the eleven best xG+xA rates the club had EVER had (ten seasons
    of forwards in one line-up): Inter were priced at the 3.5 cap.

    Measured walk-forward on 3,949 team-matches, 2021-22 onwards, actual
    starters with the rates they had before kickoff (Poisson log-loss on goals,
    league home/away mean = 1.4797):

    * starters' summed xG/90, scaled to eleven, equals the team's xG per match
      (ratio 1.004) - no scale factor;
    * half line-up, half team rate is the flat optimum (1.4156 at 0.4,
      1.4161 at 0.6; line-up alone 1.4232, team alone 1.4205);
    * the opponent's xG conceded, relative to the league, is worth the most
      (1.4357 -> 1.4156); the home / away split a little (1.4190 -> 1.4156).
    """

    TEAM_WINDOW = 19        # league matches behind a team's for / against rates
    TEAM_MIN_MATCHES = 5    # fewer than this in the window: no team rate
    XI_WINDOW = 5           # matches behind the default (most-used) eleven
    XI_WEIGHT = 0.5         # line-up share of the blend (see the measurement above)
    LEAGUE_AVG_SEED = 1.38  # used only when the match record cannot be read

    def __init__(self, player_db: PlayerXGDatabase):
        self.player_db = player_db
        self.team_xg_per_match: Dict[str, float] = {}
        self.team_xg_conceded_per_90: Dict[str, float] = {}
        self.league_avg_xg_per_90 = self.LEAGUE_AVG_SEED
        self.home_mult = 1.0
        self.away_mult = 1.0
        self.recent_xi: Dict[str, List[str]] = {}

        self._load_team_rates()
        self._load_recent_xi()

    def _load_team_rates(self, matches_path: Optional[Path] = None) -> None:
        """Team xG for / against per match, league average and home / away
        split, from the last two seasons of the match record."""
        path = matches_path or parsed_path("matches")
        try:
            if not path.exists():
                log.warning("Lineup xG: no match record at %s, team rates unavailable", path)
                return
            m = pd.read_parquet(
                path, columns=["season", "match_date", "home_team", "away_team", "home_xg", "away_xg"])
        except Exception as e:
            log.warning("Lineup xG: could not read the match record: %s", e)
            return
        m = m.dropna(subset=["home_xg", "away_xg"])
        if m.empty:
            return
        # a promoted side's last top-flight spell can be years old: only the
        # two newest seasons describe the team that plays this weekend
        seasons = sorted(m["season"].dropna().unique())[-2:]
        m = m[m["season"].isin(seasons)].copy()
        m["match_date"] = pd.to_datetime(m["match_date"], errors="coerce")
        home = pd.DataFrame({
            "team": m["home_team"].map(normalize_team), "date": m["match_date"],
            "xg_for": m["home_xg"].astype(float), "xg_against": m["away_xg"].astype(float), "home": True})
        away = pd.DataFrame({
            "team": m["away_team"].map(normalize_team), "date": m["match_date"],
            "xg_for": m["away_xg"].astype(float), "xg_against": m["home_xg"].astype(float), "home": False})
        long = pd.concat([home, away], ignore_index=True).sort_values("date")

        league_avg = float(long["xg_for"].mean())
        if league_avg > 0:
            self.league_avg_xg_per_90 = league_avg
            self.home_mult = float(long.loc[long["home"], "xg_for"].mean()) / league_avg
            self.away_mult = float(long.loc[~long["home"], "xg_for"].mean()) / league_avg

        for team, rows in long.groupby("team"):
            last = rows.tail(self.TEAM_WINDOW)
            if len(last) < self.TEAM_MIN_MATCHES:
                continue
            self.team_xg_per_match[str(team)] = float(last["xg_for"].mean())
            self.team_xg_conceded_per_90[str(team)] = float(last["xg_against"].mean())

        log.info("Lineup xG: team rates for %d teams (league %.2f xG per side, home x%.3f, away x%.3f)",
                 len(self.team_xg_per_match), self.league_avg_xg_per_90, self.home_mult, self.away_mult)

    def _load_recent_xi(self, player_stats_path: Optional[Path] = None) -> None:
        """Each team's most-used eleven over its last XI_WINDOW matches: the
        line-up priced when no sheet (confirmed or predicted) is passed in."""
        path = player_stats_path or (DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet")
        try:
            if not path.exists():
                return
            df = pd.read_parquet(path, columns=["date", "team", "player_name", "minutes", "is_starter"])
        except Exception as e:
            log.warning("Lineup xG: could not read player stats for the default eleven: %s", e)
            return
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date", "team", "player_name"])
        if df.empty:
            return
        df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0.0)
        df["is_starter"] = pd.to_numeric(df["is_starter"], errors="coerce").fillna(0.0)
        df["team"] = df["team"].map(normalize_team)
        # only clubs seen in the last year: a relegated side has no "recent" eleven
        cutoff = df["date"].max() - pd.Timedelta(days=365)
        for team, rows in df[df["date"] >= cutoff].groupby("team"):
            dates = sorted(rows["date"].unique())[-self.XI_WINDOW:]
            recent = rows[rows["date"].isin(dates)]
            usage = recent.groupby("player_name").agg(
                starts=("is_starter", "sum"), minutes=("minutes", "sum"))
            usage = usage.sort_values(["starts", "minutes"], ascending=False)
            self.recent_xi[str(team)] = [str(p) for p in usage.index[:11]]

    def predict_team_xg(
        self,
        team: str,
        lineup: Optional[List[str]] = None,
        missing_players: Optional[List[str]] = None,
        use_form: bool = True,
        opponent: Optional[str] = None,
        is_home: Optional[bool] = None,
    ) -> Dict:
        """Predict team xG based on lineup.

        Args:
            team: Team name
            lineup: List of player names in expected lineup (11 players);
                None prices the team's most-used recent eleven
            missing_players: List of players known to be unavailable
            use_form: Use recent form instead of career averages
            opponent: Opponent team name (for defensive strength adjustment)
            is_home: True / False applies the league's home / away split;
                None leaves the venue out

        Returns:
            Dict with predicted_xg, predicted_xa, player_contributions, etc.
        """
        team_rate = self.team_xg_per_match.get(team)

        if lineup is None:
            lineup = list(self.recent_xi.get(team, []))
        if missing_players:
            lineup = [p for p in lineup if p not in missing_players]

        # Calculate xG contribution from lineup
        total_xg = 0.0
        total_xa = 0.0
        player_contributions = []

        for player in lineup:
            profile = self.player_db.get_profile(player, team)

            if profile and profile.total_minutes >= 180:
                if use_form:
                    xg = profile.recent_form_xg
                    xa = profile.recent_form_xa
                else:
                    xg = profile.xg_per_90
                    xa = profile.xa_per_90

                total_xg += xg
                total_xa += xa
                player_contributions.append({
                    "player": player,
                    "xg_90": round(xg, 3),
                    "xa_90": round(xa, 3),
                })

        n_known = len(player_contributions)
        lineup_xg: Optional[float] = None
        predicted_xa = 0.4
        if n_known >= 7:
            # a starter with no history at the club is priced as the average
            # of the ones that have it: scale the known players to eleven
            lineup_xg = total_xg * 11.0 / n_known
            predicted_xa = total_xa * 11.0 / n_known

        if lineup_xg is not None and team_rate is not None:
            predicted_xg = self.XI_WEIGHT * lineup_xg + (1.0 - self.XI_WEIGHT) * team_rate
            confidence = "high" if n_known >= 10 else "medium"
            method = "lineup_based"
        elif lineup_xg is not None:
            predicted_xg = lineup_xg
            confidence = "medium"
            method = "lineup_based"
        elif team_rate is not None:
            predicted_xg = team_rate
            confidence = "low"
            method = "team_rate"
        else:
            predicted_xg = self.league_avg_xg_per_90
            confidence = "low"
            method = "league_average"

        # Opponent strength adjustment
        if opponent and self.team_xg_conceded_per_90:
            opp_conceded = self.team_xg_conceded_per_90.get(opponent)
            if opp_conceded is not None and self.league_avg_xg_per_90 > 0:
                opp_def_strength = opp_conceded / self.league_avg_xg_per_90
                # Clamp to avoid extreme adjustments
                opp_def_strength = max(0.7, min(1.4, opp_def_strength))
                predicted_xg *= opp_def_strength

        if is_home is not None:
            predicted_xg *= self.home_mult if is_home else self.away_mult

        # Clip to reasonable ranges
        predicted_xg = max(0.3, min(3.5, predicted_xg))
        predicted_xa = max(0.1, min(1.5, predicted_xa))

        return {
            "predicted_xg": round(predicted_xg, 2),
            "predicted_xa": round(predicted_xa, 2),
            "total_raw_xg": round(total_xg, 2),
            "total_raw_xa": round(total_xa, 2),
            "players_used": n_known,
            "confidence": confidence,
            "method": method,
            "top_contributors": sorted(
                player_contributions,
                key=lambda x: x["xg_90"] + x["xa_90"],
                reverse=True
            )[:5],
        }

    def estimate_absence_impact(
        self,
        team: str,
        missing_players: List[str],
    ) -> Dict:
        """Estimate impact of missing players on team xG.

        Returns:
            Dict with xg_reduction, xa_reduction, impact_level
        """
        if not missing_players:
            return {"xg_reduction": 0, "xa_reduction": 0, "impact_level": "none"}

        total_xg_loss = 0.0
        total_xa_loss = 0.0
        player_impacts = []

        # share of what the team creates in a match (the old denominator summed
        # every player the club had fielded in ten seasons)
        team_total = self.team_xg_per_match.get(team) or self.league_avg_xg_per_90

        for player in missing_players:
            profile = self.player_db.get_profile(player, team)
            if profile and profile.total_minutes >= 180:
                xg_loss = profile.xg_per_90
                xa_loss = profile.xa_per_90

                # Calculate player's share of team xG
                share = xg_loss / team_total if team_total > 0 else 0

                total_xg_loss += xg_loss
                total_xa_loss += xa_loss
                player_impacts.append({
                    "player": player,
                    "xg_loss": round(xg_loss, 3),
                    "xa_loss": round(xa_loss, 3),
                    "team_share": round(share, 3),
                })

        # Impact level
        if total_xg_loss > 0.4:
            impact_level = "critical"
        elif total_xg_loss > 0.25:
            impact_level = "high"
        elif total_xg_loss > 0.1:
            impact_level = "medium"
        else:
            impact_level = "low"

        return {
            "xg_reduction": round(total_xg_loss * 0.5, 3),  # 50% replacement
            "xa_reduction": round(total_xa_loss * 0.5, 3),
            "impact_level": impact_level,
            "missing_players": player_impacts,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    print("=" * 70)
    print("PLAYER XG MODEL - Phase 2")
    print("=" * 70)

    # Build player database
    player_db = PlayerXGDatabase()
    player_db.build_from_match_data()
    player_db.save()

    # Show top players by xG/90
    print("\n=== Top xG/90 Players (min 500 mins) ===")
    all_profiles = [p for p in player_db.profiles.values() if p.total_minutes >= 500]
    top_by_xg = sorted(all_profiles, key=lambda x: x.xg_per_90, reverse=True)[:20]

    for i, p in enumerate(top_by_xg, 1):
        print(f"{i:2}. {p.player_name:25} ({p.team:15}) - xG/90: {p.xg_per_90:.3f}, xA/90: {p.xa_per_90:.3f}")

    # Test lineup prediction
    print("\n=== Lineup-Based Predictions ===")
    predictor = LineupXGPredictor(player_db)

    for team in ["Inter", "Roma", "Napoli", "Juventus"]:
        pred = predictor.predict_team_xg(team)
        print(f"\n{team}:")
        print(f"  Predicted xG: {pred['predicted_xg']}")
        print(f"  Confidence: {pred['confidence']}")
        if pred.get("top_contributors"):
            print(f"  Top contributors:")
            for tc in pred["top_contributors"][:3]:
                print(f"    - {tc['player']}: xG/90={tc['xg_90']}, xA/90={tc['xa_90']}")

    # Test absence impact
    print("\n=== Absence Impact Test ===")
    # Simulate Lautaro Martinez missing for Inter
    inter_top = player_db.get_team_top_contributors("Inter", n=3)
    if inter_top:
        top_player = inter_top[0][0]
        impact = predictor.estimate_absence_impact("Inter", [top_player])
        print(f"Impact of losing {top_player} for Inter:")
        print(f"  xG reduction: {impact['xg_reduction']}")
        print(f"  Impact level: {impact['impact_level']}")
