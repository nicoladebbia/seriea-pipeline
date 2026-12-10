"""Manager features: time in charge, a new man on the bench, and the two
managers' record against each other.

Who was in charge comes from the dated staff history (``config.managers``); the
build's first step writes the name on every row. Everything here is as of the
row's own day: a row counts the club's earlier rows and the played matches
before it, never a later one.

Rewritten 2026-12-05 with the source. What the old version got wrong, measured
on the record:

* The head-to-head was computed the FIRST time two managers met in a given
  home/away order and reused for every later meeting: ``manager_h2h_matches``
  never exceeded 3 in twenty seasons (Allegri and Gasperini have met over
  twenty times), and a pair with no meeting read as a 0.0 win rate, the same
  number as "lost every one". O/U 2.5 was reading that count.
* A club coming back into the record restarted the count: a promoted club's
  manager of three years was "new" for three matches and "changed" on the
  first, so both flags carried "promoted club".
"""

from __future__ import annotations

import logging

import pandas as pd

from config.managers import manager_name, manager_spell

log = logging.getLogger(__name__)

#: A manager is "new" through this many matches of a spell. Kept from the old
#: version; ``*_manager_days`` is the same fact with no threshold in it.
NEW_MANAGER_MATCHES = 3

MANAGER_COLUMNS = (
    "home_manager_tenure",
    "home_manager_is_new",
    "home_manager_changed",
    "home_manager_days",
    "away_manager_tenure",
    "away_manager_is_new",
    "away_manager_changed",
    "away_manager_days",
    "manager_h2h_home_winrate",
    "manager_h2h_matches",
)


def _name(value: object) -> str | None:
    """The manager on the row, one spelling per man; None for a blank cell."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    name = manager_name(value)
    return name if name and name.lower() not in ("nan", "none") else None


def _season_order(seasons: pd.Series | None, dates: pd.Series) -> tuple[dict, dict]:
    """({season: the season before it}, {season: last day anybody played before
    its first match}). Both empty when the frame has no season column."""
    if seasons is None:
        return {}, {}
    first = dates.groupby(seasons).min().dropna().sort_values()
    previous: dict = {}
    closed: dict = {}
    for prev, season in zip([None, *first.index[:-1]], first.index, strict=True):
        previous[season] = prev
        earlier = dates[dates < first[season]]
        closed[season] = earlier.max() if len(earlier) else None
    return previous, closed


def add_manager_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Add the manager columns to the match-level table (sorted by date).

    For both ``home_`` and ``away_``:

    * ``{side}_manager_tenure``: the club's matches in the record under this
      spell, this one included. A spell is a man and his appointment date, so a
      second stay starts again at 1 and a manager back from a ban (a stand-in
      on the bench meanwhile) carries on where he was.
    * ``{side}_manager_days``: days since he was appointed. Exact for a club
      whose manager arrived while it was outside the record, where the match
      count cannot be. Blank when the history has no date for him.
    * ``{side}_manager_changed``: 1 when the bench changed since the club's
      previous league match: another man, not another appointment of the same
      one (Inzaghi, Lazio's caretaker through the spring of 2016, was appointed
      manager in July with no league match in between: his tenure count starts
      again, the bench did not change). That match is the club's previous row
      when it is from this season or the last one. For a club that was outside the record
      last season it is not in the frame, and the question becomes whether he
      was appointed after the last day anybody played before this season;
      blank when that cannot be told (no appointment date, or the record's
      first season).
    * ``{side}_manager_is_new``: within the first three matches of a spell that
      began with a change; 0 after that, blank where the change is.

    And for the pair, from played matches before the row (either way round, at
    any clubs):

    * ``manager_h2h_matches``: how many times the two have met.
    * ``manager_h2h_home_winrate``: the share today's home manager won; blank
      when they have never met.

    Every column is blank where the manager is not known. An unplayed fixture
    row counts toward tenure (it will be a match by the time the next row is
    trained on) and adds nothing to a head-to-head.
    """
    df = matches.copy()
    df["_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.sort_values("_date").reset_index(drop=True)

    n = len(df)
    out: dict[str, list] = {col: [None] * n for col in MANAGER_COLUMNS}
    blank = [None] * n
    seasons = df["season"] if "season" in df.columns else None
    days = df["_date"].dt.tz_localize(None) if df["_date"].dt.tz is not None else df["_date"]
    days = days.dt.normalize()
    previous_season, closed = _season_order(seasons, days)

    # club -> the spell and season of its last row with a manager, its match
    # count per spell, and whether each spell began with a change
    clubs: dict[str, dict] = {}
    # (manager, manager) in name order -> [first's wins, second's wins, draws]
    met: dict[tuple[str, str], list[int]] = {}

    rows = zip(
        days,
        blank if seasons is None else seasons,
        df["home_team"],
        df["away_team"],
        df["home_manager"] if "home_manager" in df.columns else blank,
        df["away_manager"] if "away_manager" in df.columns else blank,
        pd.to_numeric(df["home_score"], errors="coerce") if "home_score" in df.columns else blank,
        pd.to_numeric(df["away_score"], errors="coerce") if "away_score" in df.columns else blank,
        strict=True,
    )
    for i, (day, season, home, away, home_manager, away_manager, home_score, away_score) in enumerate(rows):
        names = {"home": _name(home_manager), "away": _name(away_manager)}
        for side, team in (("home", home), ("away", away)):
            name = names[side]
            if name is None:
                continue
            on_file = manager_spell(str(team), day) if pd.notna(day) else None
            since = on_file.since if on_file is not None and on_file.manager == name else None
            spell = (name, since)
            club = clubs.get(team)

            if club is not None and (seasons is None or club["season"] in (season, previous_season.get(season))):
                changed = int(club["spell"][0] != name)  # the club's previous league match is its previous row
            elif since is not None and closed.get(season) is not None:
                changed = int(since > closed[season])  # it is not in the frame: appointed since last season?
            else:
                changed = None

            if club is None:
                club = clubs[team] = {"counts": {}, "arrived": {}}
            elif since is None and club["spell"] != spell:
                club["counts"].pop(spell, None)  # undated: a return cannot be told from the first stay
                club["arrived"].pop(spell, None)
            club["spell"], club["season"] = spell, season
            tenure = club["counts"][spell] = club["counts"].get(spell, 0) + 1
            arrived = club["arrived"].setdefault(spell, changed)

            out[f"{side}_manager_tenure"][i] = tenure
            out[f"{side}_manager_changed"][i] = changed
            out[f"{side}_manager_is_new"][i] = arrived if tenure <= NEW_MANAGER_MATCHES else 0
            if since is not None and pd.notna(day):
                out[f"{side}_manager_days"][i] = (day - since).days

        home_name, away_name = names["home"], names["away"]
        if home_name is None or away_name is None or home_name == away_name:
            continue
        pair = (home_name, away_name) if home_name < away_name else (away_name, home_name)
        record = met.get(pair)
        total = sum(record) if record else 0
        out["manager_h2h_matches"][i] = total
        if record and total:
            out["manager_h2h_home_winrate"][i] = record[0 if pair[0] == home_name else 1] / total
        if pd.notna(home_score) and pd.notna(away_score):
            record = met.setdefault(pair, [0, 0, 0])
            if home_score == away_score:
                record[2] += 1
            else:
                record[0 if (home_score > away_score) == (pair[0] == home_name) else 1] += 1

    for col, values in out.items():
        df[col] = pd.array(values, dtype="Float64").astype("float64")

    known = df["home_manager_tenure"].notna().sum() + df["away_manager_tenure"].notna().sum()
    log.info(
        "Manager features: a manager on %d of %d team-matches, %d rows with an earlier meeting",
        known,
        2 * n,
        int((df["manager_h2h_matches"] > 0).sum()),
    )
    df.drop(columns=["_date"], inplace=True)
    return df
