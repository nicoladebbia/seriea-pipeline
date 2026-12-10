"""Formation features, as of each match.

What a formation column may say about a match is what was known before it
kicked off: the shape each side lined up in last time out, how settled that
shape is, and how the pairing of the two shapes has gone so far. The source is
the match record itself (``matches.parquet`` ``home_formation`` /
``away_formation``, ESPN, 99-100% filled from 2010-11).

Until 2026-12 this module read ``data/parsed/lineups.parquet``, a file the
rebuilt system does not write. The database came out empty, was saved as
``{}``, and the saved file then counted as "loaded" on every later run: every
team's formation was the default ``4-2-3-1``, every feature column was one
constant (dropped by the frame's zero-variance pass), and the real per-match
formation was overwritten on the way. Had the file been there, the features
would have leaked: each row got the team's profile over ALL matches and a
pairing win rate that included the row's own result.

So there is one walk, in kickoff order, and no cache:

- a row's features come from the state BEFORE its date;
- a played row then updates that state with the formations actually used and
  the result;
- an unplayed row (a fixture) is read the same way and updates nothing, which
  makes the served row the training row by construction.

Only facts about a shape are used (its defender and forward counts are in the
string). The hand-labelled style / width table this module carried had no entry
for ``3-4-2-1``, the fourth most used shape in the record, and filed it as a
back four.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from storage.paths import parsed_path

log = logging.getLogger(__name__)

# A team's shape history: one season of league matches.
HISTORY_MATCHES = 38
# Flexibility (an entropy) and "changed recently" need a few matches to mean anything.
MIN_HISTORY_FOR_FLEXIBILITY = 5
RECENT_MATCHES = 3
# A pairing's home-win and draw rates are shrunk toward the league rate so far
# with the weight of this many matches: most pairings have met a handful of
# times, and a raw 2-from-2 is not a 100% home win rate.
PRIOR_MATCHES = 20

FEATURE_COLUMNS = (
    "home_formation_defenders",
    "away_formation_defenders",
    "home_formation_forwards",
    "away_formation_forwards",
    "home_formation_flexibility",
    "away_formation_flexibility",
    "home_formation_changed_recently",
    "away_formation_changed_recently",
    "formation_matchup_n",
    "formation_matchup_home_rate",
    "formation_matchup_draw_rate",
    "formation_total_advantage",
)


def clean_formation(value: Any) -> str | None:
    """A formation string such as ``3-4-2-1``, or None for anything else."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    parts = text.split("-")
    if len(parts) < 3 or not all(p.isdigit() for p in parts):
        return None
    return text


def formation_lines(formation: str | None) -> tuple[float, float]:
    """(defenders, forwards) read off the string; NaN when there is no shape."""
    shape = clean_formation(formation)
    if shape is None:
        return math.nan, math.nan
    parts = shape.split("-")
    return float(parts[0]), float(parts[-1])


class TeamFormationProfile:
    """The shapes one team used in its last ``HISTORY_MATCHES`` matches."""

    def __init__(self, team: str) -> None:
        self.team = team
        self.history: deque[str] = deque(maxlen=HISTORY_MATCHES)

    def add(self, formation: str) -> None:
        self.history.append(formation)

    @property
    def formation_counts(self) -> dict[str, int]:
        return dict(Counter(self.history))

    @property
    def recent_formation(self) -> str | None:
        """The shape used last time out: what the team is expected to line up in."""
        return self.history[-1] if self.history else None

    @property
    def preferred_formation(self) -> str | None:
        return Counter(self.history).most_common(1)[0][0] if self.history else None

    @property
    def formation_flexibility(self) -> float:
        """0 = always the same shape, 1 = every shape used equally often
        (normalised entropy); NaN below ``MIN_HISTORY_FOR_FLEXIBILITY``."""
        n = len(self.history)
        if n < MIN_HISTORY_FOR_FLEXIBILITY:
            return math.nan
        counts = Counter(self.history).values()
        if len(counts) < 2:
            return 0.0
        entropy = -sum((c / n) * math.log2(c / n) for c in counts)
        return entropy / math.log2(len(counts))

    @property
    def formation_changed_recently(self) -> float:
        """1.0 when the last ``RECENT_MATCHES`` were not all the same shape; NaN
        with fewer matches than that."""
        if len(self.history) < RECENT_MATCHES:
            return math.nan
        return float(len(set(list(self.history)[-RECENT_MATCHES:])) > 1)

    def to_dict(self) -> dict[str, Any]:
        flexibility = self.formation_flexibility
        return {
            "team": self.team,
            "preferred_formation": self.preferred_formation,
            "recent_formation": self.recent_formation,
            "flexibility": None if math.isnan(flexibility) else round(flexibility, 3),
            "formation_changed_recently": self.formation_changed_recently == 1.0,
            "formation_counts": self.formation_counts,
        }


class FormationMatchupMatrix:
    """How each (home shape, away shape) pairing has gone so far."""

    def __init__(self) -> None:
        self.matchups: dict[tuple[str, str], list[int]] = {}  # (home, away) -> [matches, home wins, draws]
        self.total = [0, 0, 0]

    def add(self, home_form: str, away_form: str, home_score: float, away_score: float) -> None:
        cell = self.matchups.setdefault((home_form, away_form), [0, 0, 0])
        for counts in (cell, self.total):
            counts[0] += 1
            counts[1] += int(home_score > away_score)
            counts[2] += int(home_score == away_score)

    def base_rates(self) -> tuple[float, float]:
        """(home-win rate, draw rate) over every match seen so far; NaN before the first."""
        n, wins, draws = self.total
        return (wins / n, draws / n) if n else (math.nan, math.nan)

    def get_matchup_stats(self, home_form: str | None, away_form: str | None) -> dict[str, Any]:
        """Shrunk rates for a pairing. With no pairing history they ARE the base
        rates; with no shape for a side, or before the first match, they are NaN."""
        base_home, base_draw = self.base_rates()
        if home_form is None or away_form is None or math.isnan(base_home):
            return {"matches": 0, "home_win_rate": math.nan, "draw_rate": math.nan, "advantage": math.nan}
        n, wins, draws = self.matchups.get((home_form, away_form), (0, 0, 0))
        home_rate = (wins + PRIOR_MATCHES * base_home) / (n + PRIOR_MATCHES)
        draw_rate = (draws + PRIOR_MATCHES * base_draw) / (n + PRIOR_MATCHES)
        return {"matches": n, "home_win_rate": home_rate, "draw_rate": draw_rate, "advantage": home_rate - base_home}


class FormationDatabase:
    """Every team's shape history and the pairing matrix, at one moment in time."""

    def __init__(self) -> None:
        self.profiles: dict[str, TeamFormationProfile] = {}
        self.matchup_matrix = FormationMatchupMatrix()
        self.loaded = False

    def get_profile(self, team: str) -> TeamFormationProfile:
        if team not in self.profiles:
            self.profiles[team] = TeamFormationProfile(team)
        return self.profiles[team]

    def features_for(self, home_team: str, away_team: str) -> dict[str, float]:
        """The ``FEATURE_COLUMNS`` of a match between these sides, from the current state."""
        home, away = self.get_profile(home_team), self.get_profile(away_team)
        home_form, away_form = home.recent_formation, away.recent_formation
        home_def, home_fwd = formation_lines(home_form)
        away_def, away_fwd = formation_lines(away_form)
        stats = self.matchup_matrix.get_matchup_stats(home_form, away_form)
        known = home_form is not None and away_form is not None
        return {
            "home_formation_defenders": home_def,
            "away_formation_defenders": away_def,
            "home_formation_forwards": home_fwd,
            "away_formation_forwards": away_fwd,
            "home_formation_flexibility": home.formation_flexibility,
            "away_formation_flexibility": away.formation_flexibility,
            "home_formation_changed_recently": home.formation_changed_recently,
            "away_formation_changed_recently": away.formation_changed_recently,
            "formation_matchup_n": float(stats["matches"]) if known else math.nan,
            "formation_matchup_home_rate": stats["home_win_rate"],
            "formation_matchup_draw_rate": stats["draw_rate"],
            "formation_total_advantage": stats["advantage"],
        }

    def observe(
        self, home_team: str, away_team: str, home_form: Any, away_form: Any, home_score: Any, away_score: Any
    ) -> None:
        """A played match: each side's shape joins its history, the pairing its matrix."""
        home_shape, away_shape = clean_formation(home_form), clean_formation(away_form)
        if home_shape:
            self.get_profile(home_team).add(home_shape)
        if away_shape:
            self.get_profile(away_team).add(away_shape)
        if home_shape and away_shape and pd.notna(home_score) and pd.notna(away_score):
            self.matchup_matrix.add(home_shape, away_shape, float(home_score), float(away_score))

    def build_from_data(self, matches: pd.DataFrame | None = None) -> bool:
        """The state after every played match in the record. Always rebuilt from
        the record: a saved copy that only has to exist to count as loaded is how
        this database stayed empty."""
        if matches is None:
            path: Path = parsed_path("matches")
            if not path.exists():
                log.warning("Formation database: %s not found", path)
                return False
            matches = pd.read_parquet(path)
        walk_formations(matches, self)
        self.loaded = True
        log.info(
            "Built formation database for %d teams, %d pairings", len(self.profiles), len(self.matchup_matrix.matchups)
        )
        return True

    def predict_formations(self, home_team: str, away_team: str) -> dict[str, Any]:
        home, away = self.get_profile(home_team), self.get_profile(away_team)
        return {
            "home_formation": home.recent_formation,
            "away_formation": away.recent_formation,
            "home_preferred": home.preferred_formation,
            "away_preferred": away.preferred_formation,
            "home_flexibility": home.formation_flexibility,
            "away_flexibility": away.formation_flexibility,
        }

    def get_matchup_advantage(self, home_team: str, away_team: str) -> dict[str, Any]:
        """The pairing of the two sides' expected shapes, for the prediction card.
        ``confidence`` is how often the pairing has been seen: high from 20
        matches, medium from 5, else low."""
        shapes = self.predict_formations(home_team, away_team)
        stats = self.matchup_matrix.get_matchup_stats(shapes["home_formation"], shapes["away_formation"])
        n = stats["matches"]

        def _rounded(value: float) -> float | None:
            return None if math.isnan(value) else round(value, 3)

        return {
            "home_formation": shapes["home_formation"],
            "away_formation": shapes["away_formation"],
            "matches": n,
            "matchup_home_win_rate": _rounded(stats["home_win_rate"]),
            "matchup_draw_rate": _rounded(stats["draw_rate"]),
            "total_advantage": _rounded(stats["advantage"]),
            "confidence": "high" if n >= 20 else "medium" if n >= 5 else "low",
        }


def _date_column(frame: pd.DataFrame) -> str:
    return "match_date" if "match_date" in frame.columns else "date"


def walk_formations(matches: pd.DataFrame, db: FormationDatabase | None = None) -> pd.DataFrame:
    """One pass over ``matches`` in kickoff order.

    Returns a frame indexed like ``matches`` with ``FEATURE_COLUMNS`` plus
    ``expected_home_formation`` / ``expected_away_formation``, each row read
    from the state before its DATE (so no match informs another played the same
    day); ``db`` ends as the state after the last played match.
    """
    db = db if db is not None else FormationDatabase()
    columns = [*FEATURE_COLUMNS, "expected_home_formation", "expected_away_formation"]
    out = pd.DataFrame(index=matches.index, columns=columns, dtype=object)
    for col in FEATURE_COLUMNS:
        out[col] = np.nan
    if matches.empty:
        return out
    dates = pd.to_datetime(matches[_date_column(matches)], errors="coerce").dt.normalize()
    has = {c: c in matches.columns for c in ("home_formation", "away_formation", "home_score", "away_score")}
    records: dict[Any, dict[str, Any]] = {}
    order = dates.sort_values(kind="stable").index
    # only the columns the walk reads: the feature frame is 900+ wide, and turning
    # each day's block into dicts cost 12s there against 2s on the match record
    needed = ["home_team", "away_team", *(c for c, present in has.items() if present)]
    frame = matches.loc[order, [c for c in needed if c in matches.columns]]
    for _day, block in frame.groupby(dates.loc[order], sort=True, dropna=False):
        rows = block.to_dict("index")
        for idx, row in rows.items():
            home, away = row.get("home_team"), row.get("away_team")
            if not isinstance(home, str) or not isinstance(away, str):
                continue
            features: dict[str, Any] = dict(db.features_for(home, away))
            features["expected_home_formation"] = db.get_profile(home).recent_formation
            features["expected_away_formation"] = db.get_profile(away).recent_formation
            records[idx] = features
        for row in rows.values():
            home, away = row.get("home_team"), row.get("away_team")
            if not isinstance(home, str) or not isinstance(away, str):
                continue
            db.observe(
                home,
                away,
                row.get("home_formation") if has["home_formation"] else None,
                row.get("away_formation") if has["away_formation"] else None,
                row.get("home_score") if has["home_score"] else None,
                row.get("away_score") if has["away_score"] else None,
            )
    if records:
        filled = pd.DataFrame.from_dict(records, orient="index")
        for col in columns:
            out.loc[filled.index, col] = filled[col]
    for col in FEATURE_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def add_formation_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Add ``FEATURE_COLUMNS`` to the feature frame, as of each match.

    ``home_formation`` / ``away_formation`` are left as the record has them:
    the shape actually used, blank on a fixture. The shape each side is
    expected in (its last one) goes to ``home_expected_formation`` /
    ``away_expected_formation``. Writing it into the actual columns made a
    second pass over the same frame count a guess as a match played.
    """
    df = matches.copy()
    walked = walk_formations(df)
    for col in FEATURE_COLUMNS:
        df[col] = walked[col].astype(float)
    for side in ("home", "away"):
        df[f"{side}_expected_formation"] = walked[f"expected_{side}_formation"]
    log.info(
        "Added formation features to %d matches (%d with both shapes known beforehand)",
        len(df),
        int(df["formation_matchup_n"].notna().sum()),
    )
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    database = FormationDatabase()
    database.build_from_data()
    for name in sorted(database.profiles):
        profile = database.profiles[name].to_dict()
        if profile["recent_formation"]:
            print(
                f"{name:20} last {profile['recent_formation']:10} preferred {profile['preferred_formation']:10} "
                f"flexibility {profile['flexibility']}"
            )
