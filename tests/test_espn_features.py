"""The ``es_`` feature block, on a synthetic league whose every number is known.

Four seasons, sixteen clubs a season, a double round-robin (960 matches) with
clubs of different strength, written as the three tables the module reads, in
exactly the columns it reads. Three clubs are there for a reason: ``Yoyo`` is
relegated after the first season and comes back for the third (a new stint),
``Newcomer`` arrives in the second, and player 9001 moves from ``Club02`` to
``Club03`` between the second and third season.

The leak tests work by sabotage: every figure of one match is changed in all
three tables, and that match's own row must not move by a bit while its clubs'
next matches do.

Nothing reads ``data/``: the module's three paths point into ``tmp_path`` for
every test, and at a directory that does not exist unless a test says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from features import espn_features as ef

SEASONS = ["2021-2022", "2022-2023", "2023-2024", "2024-2025"]
EVER_PRESENT = [f"Club{n:02d}" for n in range(1, 15)]
CLUBS = {
    SEASONS[0]: [*EVER_PRESENT, "Stayer", "Yoyo"],
    SEASONS[1]: [*EVER_PRESENT, "Stayer", "Newcomer"],
    SEASONS[2]: [*EVER_PRESENT, "Yoyo", "Newcomer"],
    SEASONS[3]: [*EVER_PRESENT, "Yoyo", "Newcomer"],
}
ALL_CLUBS = [*EVER_PRESENT, "Stayer", "Yoyo", "Newcomer"]
MOVER = 9001  # Club02 in the first two seasons, Club03 after
ROUNDS = 30
DAYS_BETWEEN_ROUNDS = 8

INDEX_STATS = (
    "possession",
    "shots",
    "shots_on_target",
    "corners",
    "fouls",
    "offsides",
    "saves",
    "yellow_cards",
    "passes",
    "accurate_passes",
    "crosses",
    "long_balls",
    "tackles",
    "tackles_won",
    "interceptions",
    "clearances",
)
INDEX_COLUMNS = ["event_id", "season", "home_team", "away_team", "home_score", "away_score"]
INDEX_COLUMNS += [f"{side}_{stat}" for side in ("home", "away") for stat in INDEX_STATS]
SHOT_COLUMNS = ["source", "match_id", "xg", "is_penalty", "situation", "shot_x", "shot_y", "is_header", "period"]
SHOT_COLUMNS += ["is_home", "assist_player_id"]
PLAYER_COLUMNS = ["source", "is_starter", "goals", "assists", "match_id", "is_home", "date", "xg", "player_id"]
PLAYER_COLUMNS += ["minutes", "position", "goals_conceded", "team", "total_shots", "shots_on_target"]


@dataclass(frozen=True)
class Tables:
    index: pd.DataFrame
    shots: pd.DataFrame
    players: pd.DataFrame


@dataclass(frozen=True)
class League:
    tables: Tables
    frame: pd.DataFrame  # what the pipeline hands over: one row per match, no event id
    meta: pd.DataFrame  # same rows: event_id and round, for the tests only


def _squad(season: str, club: str) -> list[tuple[int, str]]:
    number = ALL_CLUBS.index(club) + 1
    late = SEASONS.index(season) >= 2
    out = []
    for slot in range(18):
        position = "G" if slot == 0 else "D" if slot <= 5 else "M" if slot <= 11 else "F"
        player = number * 100 + slot
        if slot == 12 and ((club == "Club02" and not late) or (club == "Club03" and late)):
            player = MOVER
        out.append((player, position))
    return out


def _rounds(clubs: list[str]) -> list[list[tuple[str, str]]]:
    n, arr, first_half = len(clubs), list(clubs), []
    for number in range(n - 1):
        pairs = [(arr[i], arr[n - 1 - i]) for i in range(n // 2)]
        first_half.append([(b, a) for a, b in pairs] if number % 2 else pairs)
        arr = [arr[0], arr[-1], *arr[1:-1]]
    return first_half + [[(b, a) for a, b in pairs] for pairs in first_half]


def _side(rng, season: str, club: str, lam: float) -> tuple[list[dict], list[dict]]:
    """One side of one match: who played and what they shot. xG sums to about ``lam``."""
    squad = _squad(season, club)
    weights = np.array([6.0 if slot <= 10 else 1.0 for slot in range(1, 18)])
    starters = sorted(rng.choice(np.arange(1, 18), size=10, replace=False, p=weights / weights.sum()).tolist())
    bench = [slot for slot in range(1, 18) if slot not in starters]
    came_on = rng.choice(bench, size=3, replace=False).tolist()
    went_off = rng.choice(starters, size=3, replace=False).tolist()
    minutes = {0: 90.0, **dict.fromkeys(starters, 90.0)}
    for on, off, minute in zip(came_on, went_off, (55.0, 65.0, 75.0), strict=True):
        minutes[off], minutes[on] = minute, 90.0 - minute
    outfield = [slot for slot in minutes if slot != 0]
    pull = np.array([3.0 if slot >= 12 else 2.0 if slot >= 6 else 1.0 for slot in outfield])

    count = int(rng.integers(7, 15))
    raw = rng.gamma(0.7, 1.0, count)
    xg = np.clip(raw / raw.sum() * lam * np.exp(rng.normal(0.0, 0.25)), 0.02, 0.8)
    shots: list[dict[str, Any]] = []
    for value in xg:
        shooter = int(rng.choice(outfield, p=pull / pull.sum()))
        helper = int(rng.choice([slot for slot in outfield if slot != shooter]))
        shots.append(
            {
                "xg": float(round(value, 4)),
                "is_penalty": 0,
                "situation": str(rng.choice(["regular", "assisted", "corner", "free-kick", "set-piece", "fast-break"])),
                "shot_x": float(round(rng.uniform(2.0, 32.0), 1)),
                "shot_y": float(round(rng.uniform(22.0, 78.0), 1)),
                "is_header": int(rng.random() < 0.15),
                "period": int(rng.integers(1, 3)),
                "shooter": squad[shooter][0],
                "assist_player_id": float(squad[helper][0]) if rng.random() < 0.55 else np.nan,
            }
        )
    if rng.random() < 0.12:
        taker = int(rng.choice(outfield))
        shots.append(
            {
                "xg": 0.77,
                "is_penalty": 1,
                "situation": "penalty",
                "shot_x": 11.5,
                "shot_y": 50.0,
                "is_header": 0,
                "period": int(rng.integers(1, 3)),
                "shooter": squad[taker][0],
                "assist_player_id": np.nan,
            }
        )
    for shot in shots:
        shot["goal"] = int(rng.random() < shot["xg"])
        shot["on_target"] = int(shot["goal"] or rng.random() < 0.3)

    players = []
    for slot, played in sorted(minutes.items()):
        player, position = squad[slot]
        own = [s for s in shots if s["shooter"] == player]
        players.append(
            {
                "player_id": player,
                "position": position,
                "minutes": played,
                "is_starter": slot == 0 or slot in starters,
                "xg": float(round(sum(s["xg"] for s in own), 4)),
                "total_shots": len(own),
                "shots_on_target": sum(s["on_target"] for s in own),
                "goals": sum(s["goal"] for s in own),
                "assists": sum(s["goal"] for s in shots if s["assist_player_id"] == player),
            }
        )
    return players, shots


def make_league(seed: int = 20261204) -> League:
    rng = np.random.default_rng(seed)
    attack = {club: float(rng.uniform(-0.3, 0.3)) for club in ALL_CLUBS}
    defence = {club: float(rng.uniform(-0.3, 0.3)) for club in ALL_CLUBS}
    index_rows, shot_rows, player_rows, frame_rows = [], [], [], []
    for season_no, season in enumerate(SEASONS):
        start = pd.Timestamp(year=int(season[:4]), month=8, day=20)
        for round_no, pairs in enumerate(_rounds(CLUBS[season])):
            for slot, (home, away) in enumerate(pairs):
                event = (season_no + 1) * 10_000 + round_no * 10 + slot
                date = start + pd.Timedelta(DAYS_BETWEEN_ROUNDS * round_no + (1 if slot >= 4 else 0), unit="D")
                sides = {
                    True: _side(rng, season, home, 1.45 * np.exp(attack[home] - defence[away])),
                    False: _side(rng, season, away, 1.15 * np.exp(attack[away] - defence[home])),
                }
                goals = {flag: sum(s["goal"] for s in sides[flag][1]) for flag in (True, False)}
                row = {
                    "event_id": event,
                    "season": season,
                    "home_team": home,
                    "away_team": away,
                    "home_score": goals[True],
                    "away_score": goals[False],
                }
                share = float(np.clip(50.0 + 40.0 * (attack[home] - attack[away]) + rng.normal(0, 4), 25, 75))
                for flag, side, club in ((True, "home", home), (False, "away", away)):
                    players, shots = sides[flag]
                    passes = int(rng.integers(300, 600))
                    tackles = int(rng.integers(10, 25))
                    row.update(
                        {
                            f"{side}_possession": round(share if flag else 100.0 - share, 1),
                            f"{side}_shots": len(shots),
                            f"{side}_shots_on_target": sum(s["on_target"] for s in shots),
                            f"{side}_corners": int(rng.integers(0, 12)),
                            f"{side}_fouls": int(rng.integers(6, 22)),
                            f"{side}_offsides": int(rng.integers(0, 6)),
                            f"{side}_saves": int(rng.integers(0, 8)),
                            f"{side}_yellow_cards": int(rng.integers(0, 6)),
                            f"{side}_passes": passes,
                            f"{side}_accurate_passes": int(passes * rng.uniform(0.7, 0.92)),
                            f"{side}_crosses": int(rng.integers(5, 30)),
                            f"{side}_long_balls": int(rng.integers(20, 70)),
                            f"{side}_tackles": tackles,
                            f"{side}_tackles_won": int(tackles * rng.uniform(0.4, 0.8)),
                            f"{side}_interceptions": int(rng.integers(3, 15)),
                            f"{side}_clearances": int(rng.integers(8, 35)),
                        }
                    )
                    for shot in shots:
                        shot_rows.append(
                            {
                                "source": "espn",
                                "match_id": str(event),
                                "is_home": flag,
                                **{k: shot[k] for k in SHOT_COLUMNS if k in shot},
                            }
                        )
                    for player in players:
                        player_rows.append(
                            {
                                "source": "espn",
                                "match_id": event,
                                "is_home": flag,
                                "date": date.strftime("%Y-%m-%d"),
                                "team": club,
                                "goals_conceded": float(goals[not flag]) if player["position"] == "G" else np.nan,
                                **player,
                            }
                        )
                index_rows.append(row)
                frame_rows.append(
                    {
                        "match_id": f"{date:%Y-%m-%d}_{home}_{away}",
                        "season": season,
                        "match_date": date,
                        "home_team": home,
                        "away_team": away,
                        "home_score": float(goals[True]),
                        "away_score": float(goals[False]),
                        "home_elo": float(round(1500 + 300 * attack[home], 1)),
                        "event_id": event,
                        "round": round_no,
                    }
                )
    frame = pd.DataFrame(frame_rows).sort_values(["match_date", "match_id"]).reset_index(drop=True)
    meta = frame[["event_id", "round"]].copy()
    tables = Tables(
        index=pd.DataFrame(index_rows)[INDEX_COLUMNS],
        shots=pd.DataFrame(shot_rows)[SHOT_COLUMNS],
        players=pd.DataFrame(player_rows)[PLAYER_COLUMNS],
    )
    return League(tables=tables, frame=frame.drop(columns=["event_id", "round"]), meta=meta)


def born(player_id: int) -> pd.Timestamp:
    """A birth date for every player id, so a squad's age can be worked out by hand."""
    return pd.Timestamp("1990-01-01") + pd.Timedelta(int(player_id) * 37 % 4000, unit="D")


def birth_dates(players: pd.DataFrame) -> pd.DataFrame:
    """The player directory, in the two columns the module reads."""
    ids = sorted(int(p) for p in players["player_id"].unique())
    return pd.DataFrame({"player_id": ids, "date_of_birth": [f"{born(p):%Y-%m-%d}" for p in ids]})


def run(
    tables: Tables, frame: pd.DataFrame, directory: Path, births: pd.DataFrame | None | str = "all"
) -> pd.DataFrame:
    """Write the tables where the module looks and build the block.

    ``births``: the player directory; "all" gives every player a birth date,
    None writes no directory file at all.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: directory / f"{name}.parquet" for name in ("index", "shots", "players", "directory")}
    tables.index.to_parquet(paths["index"])
    tables.shots.to_parquet(paths["shots"])
    tables.players.to_parquet(paths["players"])
    paths["directory"].unlink(missing_ok=True)
    if births is not None:
        (birth_dates(tables.players) if isinstance(births, str) else births).to_parquet(paths["directory"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ef, "INDEX_PATH", paths["index"])
        patch.setattr(ef, "SHOTS_PATH", paths["shots"])
        patch.setattr(ef, "PLAYERS_PATH", paths["players"])
        patch.setattr(ef, "DIRECTORY_PATH", paths["directory"])
        return ef.add_espn_features(frame)


@pytest.fixture(autouse=True)
def _no_real_tables(tmp_path, monkeypatch):
    for name in ("INDEX_PATH", "SHOTS_PATH", "PLAYERS_PATH", "DIRECTORY_PATH"):
        monkeypatch.setattr(ef, name, tmp_path / "not-written" / f"{name.lower()}.parquet")


@pytest.fixture(scope="module")
def league() -> League:
    return make_league()


@pytest.fixture(scope="module")
def baseline(league, tmp_path_factory) -> pd.DataFrame:
    return run(league.tables, league.frame, tmp_path_factory.mktemp("baseline"))


def es_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith(("home_es_", "away_es_", "es_"))]


def _family(columns: list[str], family: str) -> list[str]:
    if family == "rating":
        return [c for c in columns if "es_rt_" in c]
    if family == "squad":
        return [c for c in columns if "es_sq_" in c]
    return [c for c in columns if "es_rt_" not in c and "es_sq_" not in c]


def _event_of(league: League, row: int) -> int:
    return int(league.meta["event_id"].loc[row])


def _row_of(league: League, event: int) -> int:
    return int(league.meta.index[league.meta["event_id"] == event][0])


def _pick(league: League, season: str, round_no: int) -> int:
    """The first row, in frame order, of that round between two ever-present clubs."""
    frame, meta = league.frame, league.meta
    mask = (
        (frame["season"] == season)
        & (meta["round"] == round_no)
        & frame["home_team"].isin(EVER_PRESENT)
        & frame["away_team"].isin(EVER_PRESENT)
    )
    first_day = frame.loc[mask, "match_date"].min()
    return int(frame.index[mask & (frame["match_date"] == first_day)][0])


def _next_row(frame: pd.DataFrame, club: str, after: pd.Timestamp) -> tuple[int, str]:
    later = frame[((frame["home_team"] == club) | (frame["away_team"] == club)) & (frame["match_date"] > after)]
    row = int(later.sort_values("match_date").index[0])
    return row, "home" if frame.loc[row, "home_team"] == club else "away"


def _side_xg(tables: Tables) -> pd.Series:
    return tables.shots.groupby([tables.shots["match_id"].astype(int), "is_home"])["xg"].sum()


def sabotage(tables: Tables, event: int) -> Tables:
    """Change every figure this one match contributed, in all three tables."""
    index, shots, players = tables.index.copy(), tables.shots.copy(), tables.players.copy()
    row = index["event_id"] == event
    assert row.sum() == 1
    numbers = [c for c in index.columns if c not in ("event_id", "season", "home_team", "away_team")]
    index.loc[row, numbers] = index.loc[row, numbers] * 7 + 5

    own = shots["match_id"] == str(event)
    assert own.sum() >= 14
    shots.loc[own, "xg"] = 0.93
    shots.loc[own, "is_penalty"] = 0
    shots.loc[own, "situation"] = "fast-break"
    shots.loc[own, "shot_x"], shots.loc[own, "shot_y"] = 1.0, 50.0
    shots.loc[own, "is_header"] = 1
    shots.loc[own, "period"] = 3 - shots.loc[own, "period"]
    shots.loc[own, "assist_player_id"] = np.nan
    shots = pd.concat([shots, shots[own]], ignore_index=True)  # and twice as many of them

    mine = players["match_id"] == event
    assert mine.sum() == 28
    players.loc[mine, "xg"] = players.loc[mine, "xg"] * 9 + 2.0
    players.loc[mine, "minutes"] = np.where(players.loc[mine, "is_starter"], 3.0, 88.0)
    players.loc[mine, "is_starter"] = ~players.loc[mine, "is_starter"]
    players.loc[mine, "goals"] += 3
    players.loc[mine, "assists"] += 2
    players.loc[mine, "total_shots"] += 9
    players.loc[mine, "shots_on_target"] += 5
    players.loc[mine, "goals_conceded"] = players.loc[mine, "goals_conceded"] + 6
    return Tables(index=index, shots=shots, players=players)


# ---------------------------------------------------------------------------
# what comes back
# ---------------------------------------------------------------------------


def test_the_block_is_added_next_to_the_callers_columns(league, baseline):
    frame = league.frame
    assert list(baseline.columns[: frame.shape[1]]) == list(frame.columns)
    pd.testing.assert_frame_equal(baseline[frame.columns], frame)
    added = es_columns(baseline)
    assert len(added) == baseline.shape[1] - frame.shape[1] > 150
    assert baseline.columns.is_unique
    form, rating, squad = _family(added, "form"), _family(added, "rating"), _family(added, "squad")
    assert len(rating) == 8 and len(squad) == 2 * 11 + 2 * 6 and len(form) > 100
    for name in ("home_es_xg_5", "away_es_xg_against_15", "home_es_possession_15", "away_es_sub_goal_inv_15"):
        assert name in form
    for name in ("home_es_rt_att", "away_es_rt_def", "es_rt_exp_xg_home", "es_rt_exp_xg_total", "es_rt_exp_xg_diff"):
        assert name in rating
    for name in ("home_es_sq_xg90", "away_es_sq_gk_prevented", "home_es_sq_age", "es_sq_xg90_diff", "es_sq_age_sum"):
        assert name in squad
    assert {"es_mix_xg_home_5", "es_mix_xg_total_15", "es_mix_clear_diff_5"} <= set(form)
    # nothing is constant and nothing is empty: the league has strong and weak clubs
    last = baseline[league.frame["season"] == SEASONS[-1]]
    assert last[added].notna().mean().min() > 0.8
    assert (last[added].nunique() > 3).all() and (last[added].nunique() > 100).mean() > 0.5
    # the first matches of the record have nothing behind them
    assert baseline.loc[:7, added].isna().all().all()


def test_a_side_s_form_is_the_mean_of_its_previous_matches(league, baseline):
    frame, tables = league.frame, league.tables
    xg = _side_xg(tables)
    index = tables.index.set_index("event_id")
    row = _pick(league, SEASONS[2], 20)
    home, away, date = frame.loc[row, "home_team"], frame.loc[row, "away_team"], frame.loc[row, "match_date"]

    def history(club: str, n: int) -> list[tuple[int, bool]]:
        played = frame[((frame["home_team"] == club) | (frame["away_team"] == club)) & (frame["match_date"] < date)]
        tail = played.sort_values("match_date").tail(n)
        return [(_event_of(league, r), frame.loc[r, "home_team"] == club) for r in tail.index]

    def stat(event: int, at_home: bool, name: str) -> float:
        return float(index.loc[event, f"{'home' if at_home else 'away'}_{name}"])

    last5, last15 = history(home, 5), history(home, 15)
    assert len(last5) == 5 and len(last15) == 15
    got = baseline.loc[row]
    assert got["home_es_xg_5"] == pytest.approx(np.mean([xg[(e, h)] for e, h in last5]))
    assert got["home_es_xg_against_5"] == pytest.approx(np.mean([xg[(e, not h)] for e, h in last5]))
    assert got["home_es_xg_15"] == pytest.approx(np.mean([xg[(e, h)] for e, h in last15]))
    assert got["home_es_shots_5"] == pytest.approx(np.mean([stat(e, h, "shots") for e, h in last5]))
    assert got["home_es_sot_against_5"] == pytest.approx(np.mean([stat(e, not h, "shots_on_target") for e, h in last5]))
    assert got["home_es_possession_15"] == pytest.approx(np.mean([stat(e, h, "possession") for e, h in last15]))
    assert got["home_es_corners_against_15"] == pytest.approx(np.mean([stat(e, not h, "corners") for e, h in last15]))
    acc = [stat(e, h, "accurate_passes") / stat(e, h, "passes") for e, h in last15]
    assert got["home_es_pass_acc_15"] == pytest.approx(np.mean(acc))
    surplus = [stat(e, h, "score") - xg[(e, h)] for e, h in last15]
    assert got["home_es_goals_minus_xg_15"] == pytest.approx(np.mean(surplus))
    # non-penalty xG leaves the penalties out
    shots = tables.shots.assign(event=tables.shots["match_id"].astype(int))
    open_play = shots[shots["is_penalty"] == 0].groupby(["event", "is_home"])["xg"].sum()
    assert got["home_es_npxg_15"] == pytest.approx(np.mean([open_play[(e, h)] for e, h in last15]))
    assert got["home_es_npxg_15"] < got["home_es_xg_15"]

    away5 = history(away, 5)
    assert got["away_es_xg_5"] == pytest.approx(np.mean([xg[(e, h)] for e, h in away5]))
    assert got["away_es_xg_against_5"] == pytest.approx(np.mean([xg[(e, not h)] for e, h in away5]))
    # the match-level mix: an attack against the defence it meets
    assert got["es_mix_xg_home_5"] == pytest.approx((got["home_es_xg_5"] + got["away_es_xg_against_5"]) / 2)
    assert got["es_mix_xg_away_5"] == pytest.approx((got["away_es_xg_5"] + got["home_es_xg_against_5"]) / 2)
    assert got["es_mix_xg_total_5"] == pytest.approx(got["es_mix_xg_home_5"] + got["es_mix_xg_away_5"])
    assert got["es_mix_xg_diff_5"] == pytest.approx(got["es_mix_xg_home_5"] - got["es_mix_xg_away_5"])
    assert got["es_sq_xg90_diff"] == pytest.approx(got["home_es_sq_xg90"] - got["away_es_sq_xg90"])


def test_a_mean_needs_three_matches_for_the_short_window_and_six_for_the_long(league, baseline):
    frame = league.frame
    club = "Club05"
    first = frame[(frame["season"] == SEASONS[0]) & ((frame["home_team"] == club) | (frame["away_team"] == club))]
    first = first.sort_values("match_date")
    values = []
    for row in first.index[:8]:
        side = "home" if frame.loc[row, "home_team"] == club else "away"
        values.append((baseline.loc[row, f"{side}_es_xg_5"], baseline.loc[row, f"{side}_es_xg_15"]))
    short = [not np.isnan(a) for a, _ in values]
    long = [not np.isnan(b) for _, b in values]
    assert short == [False, False, False, True, True, True, True, True]  # from the 4th match: three behind it
    assert long == [False, False, False, False, False, False, True, True]  # from the 7th: six behind it


# ---------------------------------------------------------------------------
# THE LEAK TEST: a match never describes itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shift_days", [0, 1, -1])
def test_a_match_never_describes_itself(league, tmp_path, shift_days):
    """Every figure of one match is changed in all three tables: its own row must
    not move, also when the pipeline's date for it is a day off ESPN's."""
    row = _pick(league, SEASONS[2], 13)
    event = _event_of(league, row)
    frame = league.frame.copy()
    frame.loc[row, "match_date"] += pd.Timedelta(shift_days, unit="D")
    played_on = pd.Timestamp(league.tables.players.loc[league.tables.players["match_id"] == event, "date"].iloc[0])
    assert (frame.loc[row, "match_date"] - played_on).days == shift_days  # the two feeds really disagree

    clean = run(league.tables, frame, tmp_path / "clean")
    dirty = run(sabotage(league.tables, event), frame, tmp_path / "dirty")
    columns = es_columns(clean)
    assert columns == es_columns(dirty)

    # the row of the sabotaged match is bit for bit the same...
    pd.testing.assert_series_equal(dirty.loc[row, columns], clean.loc[row, columns])
    # ...and that is not two empty rows agreeing: every family has numbers in it
    own = clean.loc[row, columns].astype(float)
    for family in ("form", "rating", "squad"):
        assert own[_family(columns, family)].notna().mean() > 0.95, family
    # nor does anything played before it move
    earlier = frame["match_date"] < frame.loc[row, "match_date"]
    assert earlier.sum() > 500
    pd.testing.assert_frame_equal(dirty.loc[earlier, columns], clean.loc[earlier, columns])

    # while both clubs' NEXT match is described differently in every family: the sabotage was seen
    for club in (frame.loc[row, "home_team"], frame.loc[row, "away_team"]):
        nxt, side = _next_row(frame, club, frame.loc[row, "match_date"])
        for name in (f"{side}_es_xg_5", f"{side}_es_shots_5", f"{side}_es_possession_15", f"{side}_es_sub_goal_inv_15"):
            assert dirty.loc[nxt, name] != clean.loc[nxt, name], (club, name)
        for name in (f"{side}_es_rt_att", f"{side}_es_rt_def"):
            assert abs(dirty.loc[nxt, name] - clean.loc[nxt, name]) > 0.05, (club, name)
        for name in (f"{side}_es_sq_xg90", f"{side}_es_sq_shots90", f"{side}_es_sq_gk_prevented"):
            assert dirty.loc[nxt, name] != clean.loc[nxt, name], (club, name)
    later = frame["match_date"] > frame.loc[row, "match_date"]
    assert (dirty.loc[later, columns].fillna(-9.0) != clean.loc[later, columns].fillna(-9.0)).any(axis=1).sum() > 100


def _unjoined(league: League, row: int, shift_days: int) -> pd.DataFrame:
    """The frame with one club of one match spelled the way ESPN does not: that row joins to no event."""
    frame = league.frame.copy()
    frame.loc[row, "away_team"] = str(frame["away_team"].loc[row]) + " Calcio"
    frame.loc[row, "match_date"] = frame["match_date"].loc[row] + pd.Timedelta(shift_days, unit="D")
    return frame


def _own_squad_after_sabotage(league: League, frame: pd.DataFrame, row: int, directory: Path):
    event = _event_of(league, row)
    clean = run(league.tables, frame, directory / "clean")
    dirty = run(sabotage(league.tables, event), frame, directory / "dirty")
    squad = [c for c in es_columns(clean) if c.startswith("home_es_sq_")]
    assert len(squad) == 11 and clean[squad].loc[row].notna().all()
    # the sabotage is in the player table whatever the frame calls the clubs: the home club's next match sees it
    nxt, side = _next_row(frame, str(frame["home_team"].loc[row]), frame["match_date"].loc[row])
    assert dirty.loc[nxt, f"{side}_es_sq_xg90"] != clean.loc[nxt, f"{side}_es_sq_xg90"]
    return clean[squad].loc[row], dirty[squad].loc[row]


def test_a_row_that_joins_to_no_event_is_still_kept_from_its_own_match_by_the_date(league, tmp_path):
    """No event id to recognise the match by: the squad block falls back on 'dated before this row'."""
    row = _pick(league, SEASONS[2], 13)
    frame = _unjoined(league, row, shift_days=0)
    joined = ef._attach_events(frame, league.tables.index)
    assert np.isnan(joined[row]) and joined.notna().sum() == len(frame) - 1  # that row, and only it, does not join
    clean, dirty = _own_squad_after_sabotage(league, frame, row, tmp_path)
    pd.testing.assert_series_equal(dirty, clean)


def test_a_row_that_joins_to_no_event_and_is_dated_a_day_late_does_not_read_its_own_lineup(league, tmp_path):
    """Was latent, 0 rows on disk on 2026-12-04 (all 4,547 joined rows have the same date in both feeds, and
    the 144 rows that do not join are 2014-15 matches the archive does not hold). A match is kept out of its
    own squad block by its event id when the row joins, and was kept out only by `player date < row date` when
    it does not. A row that fails the (season, home, away) join (a club name one feed spells differently) AND
    is dated a day later than ESPN dates the match (a late kickoff across midnight) read its own lineup,
    minutes and xG. For a row with no event the window now ends a day before its date: no club plays on
    consecutive days."""
    row = _pick(league, SEASONS[2], 13)
    clean, dirty = _own_squad_after_sabotage(league, _unjoined(league, row, shift_days=1), row, tmp_path)
    pd.testing.assert_series_equal(dirty, clean)


def test_the_day_of_margin_costs_a_row_with_no_event_nothing(league, baseline, tmp_path):
    """No club plays on consecutive days, so ending the window a day early drops no match: the row that joins
    no event has the squad block the same row has when it does join."""
    row = _pick(league, SEASONS[2], 13)
    unjoined = run(league.tables, _unjoined(league, row, shift_days=0), tmp_path)
    squad = [c for c in es_columns(baseline) if c.startswith("home_es_sq_")]
    assert len(squad) == 11 and baseline.loc[row, squad].notna().all()
    pd.testing.assert_series_equal(unjoined.loc[row, squad], baseline.loc[row, squad])


def test_matches_played_the_same_day_keep_their_form_squad_and_club_ratings(league, baseline, tmp_path):
    row = _pick(league, SEASONS[2], 13)
    frame = league.frame
    same_day = (frame["match_date"] == frame.loc[row, "match_date"]) & (frame.index != row)
    assert same_day.sum() == 3 and (frame.index[same_day] > row).all()  # all three come after it in the frame
    dirty = run(sabotage(league.tables, _event_of(league, row)), frame, tmp_path)
    columns = es_columns(baseline)
    steady = [c for c in columns if "es_rt_exp_xg" not in c]
    assert len(steady) == len(columns) - 4
    pd.testing.assert_frame_equal(dirty.loc[same_day, steady], baseline.loc[same_day, steady])
    assert baseline.loc[same_day, steady].notna().mean().mean() > 0.95


def test_expected_xg_does_not_use_another_match_of_the_same_day(league, baseline, tmp_path):
    """The league's running mean xG was updated match by match, and matches of one date were taken in frame
    order. So a match's expected xG included the xG of every match of the SAME day that happened to sit above
    it in the frame, whatever the kickoff times: es_rt_exp_xg_home/away/total/diff used a match not played
    before the row's own (the module's stated contract). The size was (xG - mean) / matches so far: 0.0026 xG
    for a 1.5 xG surprise after 584 matches in this league; the 0.018 this test saw came from the absurd xG
    the sabotage writes. The mean and the ratings now move once per date, after every match of that date has
    had its row written."""
    row = _pick(league, SEASONS[2], 13)
    frame = league.frame
    same_day = (frame["match_date"] == frame.loc[row, "match_date"]) & (frame.index != row)
    dirty = run(sabotage(league.tables, _event_of(league, row)), frame, tmp_path)
    expected = [c for c in es_columns(baseline) if "es_rt_exp_xg" in c]
    assert len(expected) == 4 and baseline.loc[same_day, expected].notna().all().all()
    pd.testing.assert_frame_equal(dirty.loc[same_day, expected], baseline.loc[same_day, expected])


@pytest.fixture(scope="module")
def reordered(league, tmp_path_factory) -> pd.DataFrame:
    """The same matches handed over in another row order, put back in the baseline's order."""
    shuffled = league.frame.sample(frac=1.0, random_state=7)
    assert not shuffled.index.equals(league.frame.index)
    out = run(league.tables, shuffled, tmp_path_factory.mktemp("reordered"))
    assert out.index.equals(shuffled.index)
    return out.loc[league.frame.index]


def test_the_order_of_the_rows_does_not_change_form_or_squad(baseline, reordered):
    columns = [c for c in es_columns(baseline) if "es_rt_" not in c]
    assert len(columns) > 150 and baseline[columns].notna().mean().mean() > 0.8
    pd.testing.assert_frame_equal(reordered[columns], baseline[columns])


def test_the_order_of_the_rows_does_not_change_the_ratings(baseline, reordered):
    """Same cause as the same-day test: which match of a date was 'the 50th' and so got no rating update was
    decided by the caller's row order, and every later rating inherited the difference. Shuffling this league's
    frame changed the rating columns on 904 of 960 rows, by up to 0.066 on a club rating and 0.09 xG on an
    expectation, and which two rows of 2021-10-07 had an expectation at all."""
    ratings = [c for c in es_columns(baseline) if "es_rt_" in c]
    assert len(ratings) == 8 and baseline[ratings].notna().mean().mean() > 0.8
    pd.testing.assert_frame_equal(reordered[ratings], baseline[ratings], check_exact=True)


# ---------------------------------------------------------------------------
# training and serving read the same row
# ---------------------------------------------------------------------------


def test_an_unplayed_fixture_gets_the_row_it_will_have_once_it_is_played(league, baseline, tmp_path):
    row = _pick(league, SEASONS[3], ROUNDS - 3)
    event = _event_of(league, row)
    tables = league.tables
    upcoming = Tables(
        index=tables.index[tables.index["event_id"] != event],
        shots=tables.shots[tables.shots["match_id"] != str(event)],
        players=tables.players[tables.players["match_id"] != event],
    )
    assert len(upcoming.index) == len(tables.index) - 1 and len(upcoming.players) == len(tables.players) - 28
    frame = league.frame.copy()
    frame.loc[row, ["home_score", "away_score"]] = np.nan  # a fixture: no result yet
    served = run(upcoming, frame, tmp_path)

    columns = es_columns(baseline)
    pd.testing.assert_series_equal(served.loc[row, columns], baseline.loc[row, columns])
    own = baseline.loc[row, columns].astype(float)
    for family in ("form", "rating", "squad"):
        assert own[_family(columns, family)].notna().mean() > 0.95, family
    # everything up to that kickoff is the same too
    upto = frame["match_date"] <= frame.loc[row, "match_date"]
    steady = [c for c in columns if "es_rt_exp_xg" not in c]
    pd.testing.assert_frame_equal(served.loc[upto, steady], baseline.loc[upto, steady])
    # and the match, once played, is seen by what follows: its absence was real
    for club in (frame.loc[row, "home_team"], frame.loc[row, "away_team"]):
        nxt, side = _next_row(frame, club, frame.loc[row, "match_date"])
        assert served.loc[nxt, f"{side}_es_xg_5"] != baseline.loc[nxt, f"{side}_es_xg_5"]
        assert served.loc[nxt, f"{side}_es_rt_att"] != baseline.loc[nxt, f"{side}_es_rt_att"]
        assert served.loc[nxt, f"{side}_es_sq_xg90"] != baseline.loc[nxt, f"{side}_es_sq_xg90"]


def test_the_first_fixture_of_a_season_the_record_has_no_match_of_is_described(league, baseline, tmp_path):
    """The season opener: a season label no table knows, a summer since the last match."""
    frame, xg = league.frame, _side_xg(league.tables)
    last = frame["match_date"].max()
    kickoff = last + pd.Timedelta(100, unit="D")
    assert 60 < (kickoff - last).days < ef.MAX_GAP_DAYS
    fixture = {
        "match_id": f"{kickoff:%Y-%m-%d}_Club01_Club09",
        "season": "2025-2026",
        "match_date": kickoff,
        "home_team": "Club01",
        "away_team": "Club09",
        "home_score": np.nan,
        "away_score": np.nan,
        "home_elo": 1500.0,
    }
    assert fixture["season"] not in set(league.tables.index["season"])
    extended = pd.concat([frame, pd.DataFrame([fixture])], ignore_index=True)
    out = run(league.tables, extended, tmp_path)
    columns = es_columns(baseline)
    # nothing already played is described differently because a fixture was added
    pd.testing.assert_frame_equal(out.loc[frame.index, columns], baseline[columns])
    new = out.iloc[-1]
    for family in ("form", "rating", "squad"):
        assert new[_family(columns, family)].astype(float).notna().mean() > 0.95, family
    # and it is described from the end of last season, the summer does not reset anything
    for club, side in (("Club01", "home"), ("Club09", "away")):
        final = _club_rows(frame, club, SEASONS[3])[-5:]
        recent = [xg[(_event_of(league, row), frame.loc[row, "home_team"] == club)] for row, _ in final]
        assert new[f"{side}_es_xg_5"] == pytest.approx(np.mean(recent)), club
        assert new[f"{side}_es_sq_rotation"] >= 11


# ---------------------------------------------------------------------------
# a club that went away and came back
# ---------------------------------------------------------------------------


def _club_rows(frame: pd.DataFrame, club: str, season: str) -> list[tuple[int, str]]:
    rows = frame[(frame["season"] == season) & ((frame["home_team"] == club) | (frame["away_team"] == club))]
    rows = rows.sort_values("match_date")
    return [(int(r), "home" if frame.loc[r, "home_team"] == club else "away") for r in rows.index]


def test_a_club_back_after_a_season_away_starts_a_new_history(league, baseline, tmp_path, monkeypatch):
    frame, xg = league.frame, _side_xg(league.tables)
    before = _club_rows(frame, "Yoyo", SEASONS[0])
    back = _club_rows(frame, "Yoyo", SEASONS[2])
    assert len(before) == len(back) == ROUNDS and not _club_rows(frame, "Yoyo", SEASONS[1])
    away_for = (frame.loc[back[0][0], "match_date"] - frame.loc[before[-1][0], "match_date"]).days
    assert away_for > ef.MAX_GAP_DAYS + 200

    first, side = back[0]
    form = [f"{side}_es_{stat}" for stat in ("xg_5", "xg_15", "xg_against_5", "possession_15", "shots_5")]
    squad = [f"{side}_es_sq_{stat}" for stat in ("xg90", "coverage", "rotation", "experience")]
    assert baseline.loc[first, form].isna().all() and baseline.loc[first, squad].isna().all()
    for nth in (1, 2):  # still fewer than three matches behind it
        row, s = back[nth]
        assert np.isnan(baseline.loc[row, f"{s}_es_xg_5"])
    # the fourth match back: the mean of the three since the return, and nothing from two years before
    fourth, s = back[3]
    since = [xg[(_event_of(league, r), frame.loc[r, "home_team"] == "Yoyo")] for r, _ in back[:3]]
    assert baseline.loc[fourth, f"{s}_es_xg_5"] == pytest.approx(np.mean(since))
    assert np.isnan(baseline.loc[fourth, f"{s}_es_xg_15"])
    assert baseline.loc[fourth, f"{s}_es_sq_rotation"] >= 11  # the squad block restarted with it

    # a club that stayed crosses the same summer with its history intact
    stayed, s2 = _club_rows(frame, "Club01", SEASONS[2])[0]
    summer = frame.loc[stayed, "match_date"] - frame.loc[_club_rows(frame, "Club01", SEASONS[1])[-1][0], "match_date"]
    assert 60 < summer.days < ef.MAX_GAP_DAYS
    assert baseline.loc[stayed, [f"{s2}_es_xg_5", f"{s2}_es_xg_15", f"{s2}_es_sq_xg90"]].notna().all()

    # and it is the length of the absence that resets it: allow three years and the old matches count again
    monkeypatch.setattr(ef, "MAX_GAP_DAYS", 1100)
    bridged = run(league.tables, frame, tmp_path)
    assert bridged.loc[first, form].notna().all()
    old = [xg[(_event_of(league, r), frame.loc[r, "home_team"] == "Yoyo")] for r, _ in before[-5:]]
    assert bridged.loc[first, f"{side}_es_xg_5"] == pytest.approx(np.mean(old))
    assert bridged.loc[first, f"{side}_es_sq_rotation"] >= 11


def test_a_new_club_has_no_rating_until_it_has_played_five_matches(league, baseline):
    frame = league.frame
    rows = _club_rows(frame, "Newcomer", SEASONS[1])
    rated = [not np.isnan(baseline.loc[row, f"{side}_es_rt_att"]) for row, side in rows[:8]]
    assert rated == [False] * 5 + [True] * 3
    # and its opponents' rows carry none either while it is unrated: an expectation needs both clubs
    assert baseline.loc[[row for row, _ in rows[:5]], "es_rt_exp_xg_home"].isna().all()
    assert baseline.loc[[row for row, _ in rows[5:]], "es_rt_exp_xg_home"].notna().all()
    # the record's first fifty matches have no league average to expect anything from, and neither has the
    # rest of the date the fiftieth was played on (four matches a date here: 48 before it, 52 after)
    assert ef.RATING_MIN_LEAGUE_MATCHES == 50
    assert baseline.loc[:51, "es_rt_exp_xg_home"].isna().all()
    first_season = frame["season"] == SEASONS[0]
    assert baseline.loc[first_season, "es_rt_exp_xg_home"].notna().sum() == 240 - 52
    # stronger clubs are rated higher: the ratings follow the strengths the league was built with
    last_round = frame[(frame["season"] == SEASONS[3]) & (league.meta["round"] == ROUNDS - 1)]
    net = {}
    for row in last_round.index:
        net[frame.loc[row, "home_team"]] = baseline.loc[row, "home_es_rt_att"] - baseline.loc[row, "home_es_rt_def"]
        net[frame.loc[row, "away_team"]] = baseline.loc[row, "away_es_rt_att"] - baseline.loc[row, "away_es_rt_def"]
    xg = _side_xg(league.tables).unstack()
    season_rows = league.tables.index[league.tables.index["season"] == SEASONS[3]]
    diff: dict[str, float] = {}
    for r in season_rows.itertuples():
        delta = xg.loc[r.event_id, True] - xg.loc[r.event_id, False]
        diff[r.home_team] = diff.get(r.home_team, 0.0) + delta
        diff[r.away_team] = diff.get(r.away_team, 0.0) - delta
    clubs = sorted(net)
    assert len(clubs) == 16
    assert np.corrcoef([net[c] for c in clubs], [diff[c] for c in clubs])[0, 1] > 0.8


# ---------------------------------------------------------------------------
# ratings: the arithmetic and the walk-forward choice
# ---------------------------------------------------------------------------


def _rating_inputs(league: League, tables: Tables | None = None):
    frame = league.frame
    xg = _side_xg(tables or league.tables)
    events = league.meta["event_id"].to_numpy()
    xg_home = np.array([xg[(int(e), True)] for e in events], dtype="float64")
    xg_away = np.array([xg[(int(e), False)] for e in events], dtype="float64")
    dates = frame["match_date"].to_numpy()
    order = np.argsort(dates, kind="stable")
    season = frame["season"].to_numpy().astype(str)
    return order, season, frame["home_team"].to_numpy(), frame["away_team"].to_numpy(), xg_home, xg_away, dates


def test_rating_arithmetic_one_step_at_a_time():
    clubs = list("ABCDEFGHIJ")
    home, away = [], []
    for rnd in range(10):  # fifty matches, ten for every club
        for i in range(5):
            home.append(clubs[i])
            away.append(clubs[5 + (i + rnd) % 5])
    xg_home, xg_away, season = [1.5] * 50, [1.0] * 50, ["s1"] * 50
    home += ["A", "A", "F", "F", "Z"]
    away += ["F", "G", "B", "C", "B"]
    xg_home += [2.5, 1.5, np.nan, 1.5, 1.5]
    xg_away += [0.4, 1.0, np.nan, 1.0, 1.0]
    season += ["s1", "s1", "s2", "s2", "s2"]
    k, carry = 0.1, 0.5
    out = ef.run_ratings(
        np.arange(55),
        np.array(season),
        np.array(home, dtype=object),
        np.array(away, dtype=object),
        np.array(xg_home),
        np.array(xg_away),
        {"s1": (k, 0.9), "s2": (0.3, carry)},
    )
    # no league average for the first fifty matches, so nothing is expected of anybody
    assert all(np.isnan(out[name][:50]).all() for name in out)
    # match 51: everybody still stands at zero and is expected to do what the league does
    assert (out["att_home"][50], out["def_home"][50], out["att_away"][50], out["def_away"][50]) == (0, 0, 0, 0)
    assert out["exp_home"][50] == pytest.approx(1.5) and out["exp_away"][50] == pytest.approx(1.0)
    # A scored 1.0 xG more than expected and conceded 0.6 less: the next row shows both
    assert out["att_home"][51] == pytest.approx(k * 1.0) and out["def_home"][51] == pytest.approx(k * -0.6)
    mu_home, mu_away = (75 + 2.5) / 51, (50 + 0.4) / 51
    assert out["exp_home"][51] == pytest.approx(mu_home + k)  # A's attack against G's untouched defence
    assert out["exp_away"][51] == pytest.approx(mu_away - 0.6 * k)
    # a new season: ratings shrink by the NEW season's carry before its first match
    assert out["att_home"][52] == pytest.approx(-0.6 * k * carry)  # F, who was held to 0.4
    assert out["def_home"][52] == pytest.approx(1.0 * k * carry)  # and let A have 2.5
    # that match had no xG (not played yet): its row is written, and nothing moved because of it
    assert not np.isnan(out["exp_home"][52])
    assert out["att_home"][53] == out["att_home"][52] and out["def_home"][53] == out["def_home"][52]
    assert out["exp_home"][53] == pytest.approx(out["exp_home"][52])  # same league mean, same F, C as fresh as B
    # a club nobody has seen is not rated on its first day, and neither is the row it plays in
    assert all(np.isnan(out[name][54]) for name in out)


def test_matches_of_one_date_are_rated_from_the_state_the_date_started_with():
    clubs = list("ABCDEFGHIJ")
    home, away, day = [], [], []
    for rnd in range(10):  # fifty matches, five a date
        for i in range(5):
            home.append(clubs[i])
            away.append(clubs[5 + (i + rnd) % 5])
            day.append(rnd)
    xg_home, xg_away = [1.5] * 50, [1.0] * 50
    # date 10: two matches. Date 11: A again, against the G that B has just played.
    home += ["A", "B", "A"]
    away += ["F", "G", "G"]
    xg_home += [2.5, 0.5, 1.5]
    xg_away += [0.4, 1.0, 1.0]
    day += [10, 10, 11]
    k = 0.1
    args = (
        np.array(["s"] * 53),
        np.array(home, dtype=object),
        np.array(away, dtype=object),
        np.array(xg_home),
        np.array(xg_away),
        {"s": (k, 0.9)},
        np.array(day).astype("datetime64[D]"),
    )
    out = ef.run_ratings(np.arange(53), *args)
    # both matches of date 10 are expected to do what the league did BEFORE that date: the second does not
    # see the 2.5 the first one produced, in the mean or anywhere else
    assert out["exp_home"][50] == out["exp_home"][51] == 1.5 and out["exp_away"][50] == out["exp_away"][51] == 1.0
    assert all(out[name][51] == 0.0 for name in ("att_home", "def_home", "att_away", "def_away"))
    # date 11 sees both: the mean has moved by the two of them, A by its own match and G by B's
    mu_home = (75 + 2.5 + 0.5) / 52
    assert out["att_home"][52] == pytest.approx(k * 1.0) and out["def_away"][52] == pytest.approx(k * -1.0)
    assert out["exp_home"][52] == pytest.approx(mu_home + k * 1.0 + k * -1.0)
    # the two matches of date 10 the other way round: not one number is different
    swapped = ef.run_ratings(np.array([*range(50), 51, 50, 52]), *args)
    assert all(np.array_equal(swapped[name], out[name], equal_nan=True) for name in out)
    # without dates every row is a day of its own, and the second match of date 10 does see the first
    one_by_one = ef.run_ratings(np.arange(53), *args[:-1])
    assert one_by_one["exp_home"][51] == pytest.approx((75 + 2.5) / 51)
    assert one_by_one["exp_home"][50] == out["exp_home"][50]


def test_expected_xg_never_goes_below_the_floor():
    clubs = list("ABCDEFGHIJ")
    home = [clubs[i] for _ in range(12) for i in range(5)]
    away = [clubs[5 + (i + rnd) % 5] for rnd in range(12) for i in range(5)]
    xg_home, xg_away = np.full(60, 1.5), np.full(60, 1.0)
    xg_away[50:] = 0.0  # ten matches in which no away side creates anything
    xg_home[50:] = 6.0
    out = ef.run_ratings(
        np.arange(60), np.array(["s"] * 60), np.array(home, dtype=object), np.array(away, dtype=object),
        xg_home, xg_away, {"s": (1.5, 1.0)},
    )  # fmt: skip
    assert ef.RATING_FLOOR_XG == 0.2
    assert np.nanmin(out["exp_away"]) == ef.RATING_FLOOR_XG
    assert np.nanmin(out["exp_home"]) >= ef.RATING_FLOOR_XG and np.nanmax(out["exp_home"]) > 3.0


def test_the_rating_parameters_of_a_season_come_from_the_seasons_before_it(league):
    order, season, home, away, xg_home, xg_away, dates = _rating_inputs(league)
    chosen = ef.choose_rating_params(order, season, home, away, xg_home, xg_away, SEASONS, dates)
    assert set(chosen) == set(SEASONS)
    grid = {(k, carry) for k in ef.RATING_K for carry in ef.RATING_CARRY}
    assert all(pair in grid for pair in chosen.values())
    # too little behind the first two seasons to choose anything: the default
    assert chosen[SEASONS[0]] == chosen[SEASONS[1]] == ef.RATING_DEFAULT

    def best_on(seasons_seen: list[str]) -> tuple[tuple[float, float], int]:
        """The grid search done here, on nothing but the seasons named."""
        keep = np.isin(season, seasons_seen)
        rows = np.flatnonzero(keep)
        sub_order = np.argsort(dates[rows], kind="stable")
        scores, rated = {}, 0
        for pair in sorted(grid):
            res = ef.run_ratings(
                sub_order, season[rows], home[rows], away[rows], xg_home[rows], xg_away[rows],
                dict.fromkeys(seasons_seen, pair), dates[rows],
            )  # fmt: skip
            sq = (res["exp_home"] - xg_home[rows]) ** 2 + (res["exp_away"] - xg_away[rows]) ** 2
            rated = int((~np.isnan(sq)).sum())
            scores[pair] = float(np.nanmean(sq))
        return min(scores, key=scores.__getitem__), rated

    for pos in (2, 3):
        best, rated = best_on(SEASONS[:pos])
        assert rated >= 300  # enough behind it for a real choice
        assert chosen[SEASONS[pos]] == best, SEASONS[pos]

    # make the third season's own xG absurd: its parameters, chosen before it started, do not move
    absurd_home, absurd_away = xg_home.copy(), xg_away.copy()
    third = season == SEASONS[2]
    rng = np.random.default_rng(3)
    absurd_home[third] = rng.uniform(0.0, 9.0, third.sum())
    absurd_away[third] = rng.uniform(0.0, 9.0, third.sum())
    again = ef.choose_rating_params(order, season, home, away, absurd_home, absurd_away, SEASONS, dates)
    assert [again[s] for s in SEASONS[:3]] == [chosen[s] for s in SEASONS[:3]]
    # the absurd season is seen by the one after it: with noise for xG the slowest learner wins
    assert again[SEASONS[3]] != chosen[SEASONS[3]] or again[SEASONS[3]][0] == min(ef.RATING_K)
    clean = ef.run_ratings(order, season, home, away, xg_home, xg_away, chosen, dates)
    noisy = ef.run_ratings(order, season, home, away, absurd_home, absurd_away, again, dates)
    fourth = season == SEASONS[3]
    assert np.nanmax(np.abs(clean["exp_home"][fourth] - noisy["exp_home"][fourth])) > 0.5
    first_two = np.isin(season, SEASONS[:2])
    assert np.array_equal(clean["exp_home"][first_two], noisy["exp_home"][first_two], equal_nan=True)


def test_the_block_uses_the_parameters_chosen_walk_forward(league, baseline):
    order, season, home, away, xg_home, xg_away, dates = _rating_inputs(league)
    chosen = ef.choose_rating_params(order, season, home, away, xg_home, xg_away, SEASONS, dates)
    res = ef.run_ratings(order, season, home, away, xg_home, xg_away, chosen, dates)
    assert np.allclose(baseline["es_rt_exp_xg_home"].to_numpy(), res["exp_home"], equal_nan=True)
    assert np.allclose(baseline["home_es_rt_att"].to_numpy(), res["att_home"], equal_nan=True)
    assert np.allclose(baseline["away_es_rt_def"].to_numpy(), res["def_away"], equal_nan=True)
    total = baseline["es_rt_exp_xg_home"] + baseline["es_rt_exp_xg_away"]
    assert np.allclose(baseline["es_rt_exp_xg_total"], total, equal_nan=True)
    # with every season on one fixed pair the numbers are different: the choice matters
    if len(set(chosen.values())) > 1:
        default = dict.fromkeys(SEASONS, ef.RATING_DEFAULT)
        fixed = ef.run_ratings(order, season, home, away, xg_home, xg_away, default, dates)
        assert not np.allclose(fixed["exp_home"], res["exp_home"], equal_nan=True)
    # the expectation is worth having: it tracks the xG that followed better than the league mean does
    late = (season == SEASONS[3]) & ~np.isnan(res["exp_home"])
    flat = np.full(late.sum(), xg_home[season != SEASONS[3]].mean())
    assert np.mean((res["exp_home"][late] - xg_home[late]) ** 2) < np.mean((flat - xg_home[late]) ** 2)


# ---------------------------------------------------------------------------
# the caller's frame
# ---------------------------------------------------------------------------


def test_the_callers_index_comes_back_as_it_went_in(league, baseline, tmp_path):
    frame = league.frame.copy()
    rng = np.random.default_rng(11)
    frame.index = rng.permutation(len(frame)) * 7 + 3  # shuffled labels, not a range, rows in the same order
    assert not frame.index.is_monotonic_increasing
    untouched = frame.copy()
    out = run(league.tables, frame, tmp_path)
    assert out.index.equals(frame.index)
    pd.testing.assert_frame_equal(frame, untouched)  # the caller's frame is not written to
    pd.testing.assert_frame_equal(out[frame.columns], frame)
    columns = es_columns(baseline)
    assert es_columns(out) == columns
    assert np.array_equal(out[columns].to_numpy(), baseline[columns].to_numpy(), equal_nan=True)
    # a label picks the same match it picked before
    label = frame.index[700]
    assert out.loc[label, "match_id"] == league.frame.loc[700, "match_id"]
    assert out.loc[label, "home_es_xg_5"] == baseline.loc[700, "home_es_xg_5"]


def test_a_repeated_index_label_is_no_obstacle(league, baseline, tmp_path):
    frame = league.frame.copy()
    frame.index = np.arange(len(frame)) % 240  # what a concat of four seasons without ignore_index leaves
    assert not frame.index.is_unique
    out = run(league.tables, frame, tmp_path)
    columns = es_columns(baseline)
    assert len(out) == len(frame) and out.index.equals(frame.index)
    assert np.array_equal(out[columns].to_numpy(), baseline[columns].to_numpy(), equal_nan=True)


def test_running_it_twice_replaces_the_block_instead_of_stacking_it(league, baseline, tmp_path):
    once = run(league.tables, league.frame, tmp_path)
    twice = run(league.tables, once, tmp_path)
    assert list(twice.columns) == list(once.columns) and twice.columns.is_unique
    assert not [c for c in twice.columns if c.endswith(("_x", "_y"))]
    pd.testing.assert_frame_equal(twice, once)
    # stale values under the block's names are thrown away, not kept and not averaged in
    names = [*es_columns(once), "es_something_from_an_old_version"]
    garbage = pd.DataFrame(-777.0, index=once.index, columns=names)
    stale = pd.concat([league.frame, garbage], axis=1)
    assert list(stale.columns[: once.shape[1]]) == list(once.columns)
    fresh = run(league.tables, stale, tmp_path)
    assert "es_something_from_an_old_version" not in fresh
    pd.testing.assert_frame_equal(fresh, once)


def test_without_the_match_index_the_frame_comes_back_unchanged(league, tmp_path):
    frame = league.frame.copy()
    assert not ef.INDEX_PATH.exists()
    out = ef.add_espn_features(frame)
    assert out is frame and not es_columns(out)
    pd.testing.assert_frame_equal(out, league.frame)
    # an index with no rows is no index
    league.tables.index.iloc[0:0].to_parquet(tmp_path / "empty.parquet")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ef, "INDEX_PATH", tmp_path / "empty.parquet")
        assert ef.add_espn_features(frame) is frame


def test_a_frame_without_the_join_columns_comes_back_unchanged(league, tmp_path):
    lacking = league.frame.drop(columns=["season"])
    out = run(league.tables, lacking, tmp_path)
    assert out is lacking and not es_columns(out)


def test_without_shots_and_players_the_form_from_the_boxscore_is_still_there(league, baseline, tmp_path):
    directory = tmp_path / "index-only"
    directory.mkdir()
    league.tables.index.to_parquet(directory / "index.parquet")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ef, "INDEX_PATH", directory / "index.parquet")
        patch.setattr(ef, "SHOTS_PATH", directory / "none.parquet")
        patch.setattr(ef, "PLAYERS_PATH", directory / "none.parquet")
        out = ef.add_espn_features(league.frame)
    columns = es_columns(out)
    assert not _family(columns, "squad")  # no players, no squad block
    for name in ("home_es_shots_5", "away_es_possession_15", "home_es_corners_against_15", "home_es_pass_acc_15"):
        pd.testing.assert_series_equal(out[name], baseline[name])
    # what needs the shot table is empty, not zero
    assert out[["home_es_xg_5", "away_es_npxg_15", "es_rt_exp_xg_home", "home_es_rt_att"]].isna().all().all()
    assert out["home_es_sub_goal_inv_15"].isna().all()


def test_a_match_the_record_does_not_hold_is_a_gap_not_a_zero(league, baseline, tmp_path):
    # the pipeline frame goes back further than the ESPN record: drop the first season from the tables
    tables = league.tables
    old = set(tables.index.loc[tables.index["season"] == SEASONS[0], "event_id"])
    later = Tables(
        index=tables.index[~tables.index["event_id"].isin(old)],
        shots=tables.shots[~tables.shots["match_id"].astype(int).isin(old)],
        players=tables.players[~tables.players["match_id"].isin(old)],
    )
    out = run(later, league.frame, tmp_path)
    columns = es_columns(out)
    first = league.frame["season"] == SEASONS[0]
    assert out.loc[first, columns].isna().all().all()
    # the first rows of the second season have nothing behind them either
    second = league.frame.index[league.frame["season"] == SEASONS[1]]
    assert out.loc[second[:8], columns].isna().all().all()
    assert out.loc[second[-8:], _family(columns, "form")].notna().mean().mean() > 0.95


# ---------------------------------------------------------------------------
# one row per side per match
# ---------------------------------------------------------------------------


def test_team_match_stats_mirrors_each_side_in_its_opponents_against_columns(league):
    tables = league.tables
    stats = ef.team_match_stats(tables.index, tables.shots, tables.players)
    assert len(stats) == 2 * len(tables.index) and not stats.duplicated(["event_id", "is_home"]).any()
    home = stats[stats["is_home"]].set_index("event_id")
    away = stats[~stats["is_home"]].set_index("event_id").loc[home.index]
    xg = _side_xg(tables).unstack()
    assert np.allclose(home["xg"], xg.loc[home.index, True]) and np.allclose(away["xg"], xg.loc[home.index, False])
    for name in ("xg", "npxg", "shots", "sot", "corners", "clear", "box_shots", "xg_1h", "setpiece_xg"):
        assert np.allclose(home[f"{name}_against"], away[name], equal_nan=True), name
        assert np.allclose(away[f"{name}_against"], home[name], equal_nan=True), name
    index = tables.index.set_index("event_id").loc[home.index]
    assert (home["goals"] == index["home_score"]).all() and (home["conceded"] == index["away_score"]).all()
    assert np.allclose(home["conceded_minus_xga"], index["away_score"] - away["xg"])
    assert np.allclose(home["pass_acc"], index["home_accurate_passes"] / index["home_passes"])
    actions = index["home_tackles"] + index["home_interceptions"] + index["home_fouls"]
    assert np.allclose(home["passes_per_def_action"], index["away_passes"] / actions)
    assert np.allclose(home["xg_1h"] + home["xg_2h"], home["xg"])
    # substitutes' goals and assists, from the player table
    players = tables.players
    subs = players[~players["is_starter"]]
    expected = (subs["goals"] + subs["assists"]).groupby([subs["match_id"], subs["is_home"]]).sum().unstack()
    assert np.allclose(home["sub_goal_inv"], expected.loc[home.index, True])
    assert home["sub_goal_inv"].sum() > 50


def test_a_stat_espn_did_not_record_gives_no_ratio_instead_of_a_division_by_zero(league):
    tables = league.tables
    index = tables.index.copy()
    event = int(index["event_id"].iloc[100])
    row = index["event_id"] == event
    index.loc[row, ["home_passes", "home_tackles", "away_tackles", "away_interceptions", "away_fouls"]] = 0
    stats = ef.team_match_stats(index, tables.shots, tables.players).set_index(["event_id", "is_home"])
    home, away = stats.loc[(event, True)], stats.loc[(event, False)]
    assert np.isnan(home["pass_acc"]) and np.isnan(home["long_share"]) and np.isnan(home["cross_share"])
    assert np.isnan(home["tackles_won_rate"]) and np.isnan(away["passes_per_def_action"])
    assert not np.isinf(stats.select_dtypes("number").to_numpy()).any()
    other = stats.loc[(int(index["event_id"].iloc[101]), True)]
    assert 0.6 < other["pass_acc"] < 1.0


def test_a_side_that_took_no_shot_has_an_xg_of_zero_not_an_unknown_one(league):
    """A side with no row in the shot table got NaN for xg, npxg, clear, box_shots... after the left merge,
    also when the other side of the same match has shots, i.e. when the side simply did not shoot.
    build_espn_record.apply_xg writes 0.0 for exactly that case, so the index said home_xg 0.0 and the form
    read 'unknown' and skipped the match (5 sides on disk on 2026-12-04, 4 of them with a boxscore of 0 shots).
    A blank is dropped from the rolling mean: the side's worst attacking day did not count against it."""
    tables = league.tables
    event = int(tables.index["event_id"].iloc[100])
    unseen = int(tables.index["event_id"].iloc[101])
    shots = tables.shots[~((tables.shots["match_id"] == str(event)) & ~tables.shots["is_home"])]
    shots = shots[shots["match_id"] != str(unseen)]
    assert (shots["match_id"] == str(event)).sum() >= 7  # the home side still has its shots
    stats = ef.team_match_stats(tables.index, shots, tables.players).set_index(["event_id", "is_home"])
    assert stats.loc[(event, True), "xg"] > 0
    assert stats.loc[(event, False), "xg"] == 0.0
    assert stats.loc[(event, True), "xg_against"] == 0.0
    # every count of the side that did not shoot is a zero too, and a rate over no shots is no number
    silent = stats.loc[(event, False)]
    assert (silent[["npxg", "np_shot", "clear", "box_shots", "setpiece_xg", "header_xg", "xg_1h", "xg_2h"]] == 0).all()
    assert np.isnan(silent["xg_per_shot"])
    # a match the shot table does not cover at all is still unknown on both sides, not two zeros
    assert np.isnan(stats.loc[(unseen, True), "xg"]) and np.isnan(stats.loc[(unseen, False), "xg"])
    # and so is a match whose shots carry no xG (no model yet): the silent side is not the one known number
    unpriced = shots.copy()
    unpriced.loc[unpriced["match_id"] == str(event), "xg"] = np.nan
    blank = ef.team_match_stats(tables.index, unpriced, tables.players).set_index(["event_id", "is_home"])
    assert np.isnan(blank.loc[(event, True), "xg"]) and np.isnan(blank.loc[(event, False), "xg"])
    # and the other matches are what they were
    whole = ef.team_match_stats(tables.index, tables.shots, tables.players).set_index(["event_id", "is_home"])
    others = [key for key in stats.index if key[0] not in (event, unseen)]
    pd.testing.assert_series_equal(stats.loc[others, "xg"], whole.loc[others, "xg"])


# ---------------------------------------------------------------------------
# the squad block, on leagues small enough to do by hand
# ---------------------------------------------------------------------------


def _mini(matches: list[dict]) -> tuple[Tables, pd.DataFrame]:
    """A league written out by hand.

    Each match: ``event``, ``date``, ``home``, ``away`` and, where the test cares,
    ``home_side``: a list of (player, minutes, xg, shots) with the first eleven
    starting and the first one in goal. Every side not spelled out is eleven
    players nobody sees again.
    """
    index_rows, shot_rows, player_rows, frame_rows = [], [], [], []
    for match in matches:
        row = {
            "event_id": match["event"],
            "season": "2025-2026",
            "home_team": match["home"],
            "away_team": match["away"],
            "home_score": 1,
            "away_score": 0,
        }
        for side in ("home", "away"):
            row.update({f"{side}_{stat}": 10 for stat in INDEX_STATS})
        index_rows.append(row)
        anonymous = {
            flag: [(1_000_000 + match["event"] * 100 + (0 if flag else 50) + n, 90.0, 0.1, 1) for n in range(11)]
            for flag in (True, False)
        }
        sides = {True: match.get("home_side") or anonymous[True], False: anonymous[False]}
        for flag, club in ((True, match["home"]), (False, match["away"])):
            for n, (player, minutes, xg, taken) in enumerate(sides[flag]):
                player_rows.append(
                    {
                        "source": "espn",
                        "is_starter": n < 11,
                        "goals": 0,
                        "assists": 0,
                        "match_id": match["event"],
                        "is_home": flag,
                        "date": match["date"],
                        "xg": xg,
                        "player_id": player,
                        "minutes": minutes,
                        "position": "G" if n == 0 else "M",
                        "goals_conceded": 0.0 if n == 0 else np.nan,
                        "team": club,
                        "total_shots": taken,
                        "shots_on_target": 0,
                    }
                )
                if xg > 0:
                    shot_rows.append(
                        {
                            "source": "espn",
                            "match_id": str(match["event"]),
                            "xg": xg,
                            "is_penalty": 0,
                            "situation": "regular",
                            "shot_x": 10.0,
                            "shot_y": 50.0,
                            "is_header": 0,
                            "period": 1,
                            "is_home": flag,
                            "assist_player_id": np.nan,
                        }
                    )
        frame_rows.append(
            {
                "season": "2025-2026",
                "match_date": pd.Timestamp(match["date"]),
                "home_team": match["home"],
                "away_team": match["away"],
            }
        )
    tables = Tables(
        index=pd.DataFrame(index_rows)[INDEX_COLUMNS],
        shots=pd.DataFrame(shot_rows)[SHOT_COLUMNS],
        players=pd.DataFrame(player_rows)[PLAYER_COLUMNS],
    )
    return tables, pd.DataFrame(frame_rows)


def _eleven(xg: list[float], minutes: float = 90.0) -> list[tuple[int, float, float, int]]:
    return [(1 + n, minutes, value, 2) for n, value in enumerate(xg)]


FIRST = [0.0, 0.05, 0.05, 0.1, 0.1, 0.1, 0.2, 0.2, 0.3, 0.4, 0.5]  # the keeper first: 2.0 in all
SECOND = [0.0, 0.0, 0.05, 0.0, 0.1, 0.05, 0.1, 0.2, 0.1, 0.2, 0.2]  # 1.0 in all


def _alfa(first: list, second: list, extra_second: tuple = ()) -> tuple[Tables, pd.DataFrame]:
    """Alfa at home three times; the tests read the row of the third match."""
    return _mini(
        [
            {"event": 1, "date": "2025-09-01", "home": "Alfa", "away": "Beta", "home_side": first},
            {"event": 2, "date": "2025-09-08", "home": "Alfa", "away": "Gamma", "home_side": [*second, *extra_second]},
            {"event": 3, "date": "2025-09-15", "home": "Alfa", "away": "Delta", "home_side": first},
        ]
    )


def _squad_row(tables: Tables, frame: pd.DataFrame, directory: Path, row: int = -1) -> pd.Series:
    return run(tables, frame, directory).iloc[row]


def test_an_eleven_that_played_every_minute_is_worth_its_own_average_xg(tmp_path):
    tables, frame = _alfa(_eleven(FIRST), _eleven(SECOND))
    got = _squad_row(tables, frame, tmp_path)
    # eleven men, 180 minutes each: every weight is 1, every rate is his xG per 90
    assert got["home_es_sq_xg90"] == pytest.approx((sum(FIRST) + sum(SECOND)) / 2) == pytest.approx(1.5)
    assert got["home_es_sq_shots90"] == pytest.approx(11 * 2)
    assert got["home_es_sq_top_xg90"] == pytest.approx((0.5 + 0.2) / 2)
    assert got["home_es_sq_coverage"] == pytest.approx(1.0)
    assert got["home_es_sq_experience"] == pytest.approx(2.0)
    assert got["home_es_sq_rotation"] == 11.0 and got["home_es_sq_continuity"] == 1.0
    assert got["home_es_sq_xa90"] == 0.0  # nobody set up a shot: a zero, not a blank
    assert np.isnan(got["home_es_sq_gk_prevented"])  # two matches in goal are not a record
    # with one match behind it a side has no squad block yet
    second_row = run(tables, frame, tmp_path).iloc[1]
    assert np.isnan(second_row["home_es_sq_xg90"]) and np.isnan(second_row["home_es_sq_coverage"])


def test_players_under_the_minutes_floor_are_not_rated_and_coverage_says_so(tmp_path):
    assert ef.MIN_PLAYER_MINUTES == 180
    tables, frame = _alfa(_eleven(FIRST, minutes=89.0), _eleven(SECOND, minutes=89.0))
    got = _squad_row(tables, frame, tmp_path)
    # 178 minutes each: nobody has enough behind him for a rate
    assert np.isnan(got["home_es_sq_xg90"]) and np.isnan(got["home_es_sq_xa90"])
    assert np.isnan(got["home_es_sq_shots90"]) and np.isnan(got["home_es_sq_top_xg90"])
    assert got["home_es_sq_coverage"] == 0.0  # a number: the block ran and found nobody
    assert got["home_es_sq_experience"] == pytest.approx(2.0) and got["home_es_sq_rotation"] == 11.0

    # ten at 180 minutes and one at 120: the ten are rated, and scaled up to an eleven
    first = [(1 + n, 60.0 if n == 10 else 90.0, value, 2) for n, value in enumerate(FIRST)]
    second = [(1 + n, 60.0 if n == 10 else 90.0, value, 2) for n, value in enumerate(SECOND)]
    tables, frame = _alfa(first, second)
    got = _squad_row(tables, frame, tmp_path / "ten")
    total = 10 * 180 + 120
    weight = 11 * 180 / total
    assert got["home_es_sq_coverage"] == pytest.approx(10 * weight / 11) == pytest.approx(0.9375)
    rates = [(a + b) / 2 for a, b in zip(FIRST[:10], SECOND[:10], strict=True)]
    assert got["home_es_sq_xg90"] == pytest.approx(sum(rates) * 11 / 10)
    assert got["home_es_sq_top_xg90"] == pytest.approx(max(rates))  # the eleventh man had the best rate, unrated


def test_a_player_who_changed_clubs_brings_his_history_with_him(tmp_path):
    mover = 77
    # two matches for Beta in which he does all the shooting, then two for Alfa in which he does none
    beta = [(500 + n, 90.0, 0.0, 0) for n in range(10)] + [(mover, 90.0, 0.9, 4)]
    alfa = [(1 + n, 90.0, 0.1, 1) for n in range(10)] + [(mover, 90.0, 0.0, 0)]
    matches = [
        {"event": 1, "date": "2025-08-01", "home": "Beta", "away": "Gamma", "home_side": beta},
        {"event": 2, "date": "2025-08-08", "home": "Beta", "away": "Delta", "home_side": beta},
        {"event": 3, "date": "2025-09-01", "home": "Alfa", "away": "Gamma", "home_side": alfa},
        {"event": 4, "date": "2025-09-08", "home": "Alfa", "away": "Delta", "home_side": alfa},
        {"event": 5, "date": "2025-09-15", "home": "Alfa", "away": "Beta", "home_side": alfa},
    ]
    tables, frame = _mini(matches)
    got = _squad_row(tables, frame, tmp_path)
    # the ten: 0.1 per 90 each. The mover: 1.8 xG over his last four matches, two of them for Beta
    assert got["home_es_sq_xg90"] == pytest.approx(10 * 0.1 + 90 * 1.8 / 360)
    assert got["home_es_sq_top_xg90"] == pytest.approx(0.45)
    assert got["home_es_sq_experience"] == pytest.approx((10 * 2 + 4) / 11)
    assert got["home_es_sq_coverage"] == pytest.approx(1.0)

    # the same man under a new id is a stranger: only his two blank matches for Alfa count
    stranger = replace(tables, players=tables.players.assign(
        player_id=np.where((tables.players["player_id"] == mover) & (tables.players["team"] == "Beta"), 78,
                           tables.players["player_id"])))  # fmt: skip
    without = _squad_row(stranger, frame, tmp_path / "stranger")
    assert without["home_es_sq_xg90"] == pytest.approx(10 * 0.1)
    assert without["home_es_sq_experience"] == pytest.approx(2.0)


def test_the_mover_in_the_big_league_is_rated_on_what_he_did_for_his_old_club(league, baseline, tmp_path):
    frame, players = league.frame, league.tables.players
    his = players[players["player_id"] == MOVER]
    assert set(his.loc[his["date"] < "2023-07-01", "team"]) == {"Club02"}
    assert set(his.loc[his["date"] > "2023-07-01", "team"]) == {"Club03"}
    # wipe out what he did for Club02: Club03's squad block in his first weeks there changes
    blank = players.copy()
    old = (blank["player_id"] == MOVER) & (blank["team"] == "Club02")
    assert old.sum() > 30 and blank.loc[old, "xg"].sum() > 3
    blank.loc[old, ["xg", "total_shots", "shots_on_target"]] = 0.0
    out = run(replace(league.tables, players=blank), frame, tmp_path)
    rows = _club_rows(frame, "Club03", SEASONS[2])
    first_with_him = next(
        (row, side) for row, side in rows[2:12]
        if out.loc[row, f"{side}_es_sq_xg90"] != baseline.loc[row, f"{side}_es_sq_xg90"]
    )  # fmt: skip
    row, side = first_with_him
    assert out.loc[row, f"{side}_es_sq_xg90"] < baseline.loc[row, f"{side}_es_sq_xg90"]
    # Club02, who no longer have him, are described the same either way from then on
    for row, side in _club_rows(frame, "Club02", SEASONS[3])[5:10]:
        assert out.loc[row, f"{side}_es_sq_xg90"] == baseline.loc[row, f"{side}_es_sq_xg90"]


def test_the_squad_s_age_is_the_minutes_weighted_age_on_the_day_of_the_match(tmp_path):
    year = np.timedelta64(int(365.25 * 24 * 3600), "s")
    kickoff = np.datetime64("2025-09-15")

    def age(player: int) -> float:
        return float((kickoff - born(player).to_datetime64()) / year)

    # eleven men, every minute of both matches: a plain average of eleven ages
    tables, frame = _alfa(_eleven(FIRST), _eleven(SECOND))
    got = _squad_row(tables, frame, tmp_path / "even")
    ages = [age(player) for player in range(1, 12)]
    assert max(ages) - min(ages) > 0.5  # they are not all the same age
    assert got["home_es_sq_age"] == pytest.approx(np.mean(ages))
    assert 24 < got["home_es_sq_age"] < 36

    # the eleventh man played a third of the time: his age counts for a third as much
    first = [(1 + n, 30.0 if n == 10 else 90.0, value, 2) for n, value in enumerate(FIRST)]
    second = [(1 + n, 30.0 if n == 10 else 90.0, value, 2) for n, value in enumerate(SECOND)]
    tables, frame = _alfa(first, second)
    got = _squad_row(tables, frame, tmp_path / "uneven")
    weights = [1.0] * 10 + [1 / 3]
    assert got["home_es_sq_age"] == pytest.approx(np.average(ages, weights=weights))
    assert got["home_es_sq_age"] != pytest.approx(np.mean(ages))


def test_an_age_needs_a_birth_date_behind_at_least_half_the_minutes(tmp_path):
    tables, frame = _alfa(_eleven(FIRST), _eleven(SECOND))
    everyone = birth_dates(tables.players)
    kickoff = np.datetime64("2025-09-15")
    year = np.timedelta64(int(365.25 * 24 * 3600), "s")

    six = everyone[everyone["player_id"].isin(range(1, 7))]
    got = run(tables, frame, tmp_path / "six", births=six).iloc[-1]
    known = [float((kickoff - born(p).to_datetime64()) / year) for p in range(1, 7)]
    assert got["home_es_sq_age"] == pytest.approx(np.mean(known))  # the six known ages, not eleven with blanks as 0

    five = everyone[everyone["player_id"].isin(range(1, 6))]
    got = run(tables, frame, tmp_path / "five", births=five).iloc[-1]
    assert np.isnan(got["home_es_sq_age"])  # under half the squad: no number
    assert got["home_es_sq_xg90"] == pytest.approx(1.5)  # and nothing else is lost with it

    # a birth date that is not a date is a player without one
    broken = everyone.copy()
    broken.loc[broken["player_id"].isin(range(6, 12)), "date_of_birth"] = "unknown"
    got = run(tables, frame, tmp_path / "broken", births=broken).iloc[-1]
    assert np.isnan(got["home_es_sq_age"])


def test_without_the_player_directory_only_the_age_is_missing(league, baseline, tmp_path):
    out = run(league.tables, league.frame, tmp_path, births=None)
    assert not (tmp_path / "directory.parquet").exists()
    columns = es_columns(baseline)
    assert es_columns(out) == columns
    age = [c for c in columns if "sq_age" in c]
    assert len(age) == 4 and out[age].isna().all().all()
    assert baseline[age].notna().mean().min() > 0.9  # with the directory the column is there
    rest = [c for c in columns if c not in age]
    pd.testing.assert_frame_equal(out[rest], baseline[rest])
    # the big league's ages are ages
    assert baseline["home_es_sq_age"].dropna().between(20.5, 35.5).all()  # born 1990-2000, playing 2021-2025
    assert baseline["home_es_sq_age"].nunique() > 100


def test_the_keeper_s_record_is_goals_prevented_over_his_last_twenty_matches(league, baseline):
    frame, players = league.frame, league.tables.players
    xg = _side_xg(league.tables)
    row, side = _club_rows(frame, "Club07", SEASONS[3])[24]
    date = frame.loc[row, "match_date"]
    keeper = players[(players["team"] == "Club07") & (players["position"] == "G")]
    keeper = keeper[pd.to_datetime(keeper["date"]) < date].sort_values("date").tail(ef.PLAYER_WINDOW)
    assert len(keeper) == 20 and keeper["player_id"].nunique() == 1
    prevented = [xg[(int(r.match_id), not r.is_home)] - r.goals_conceded for r in keeper.itertuples()]
    assert baseline.loc[row, f"{side}_es_sq_gk_prevented"] == pytest.approx(np.mean(prevented))
    # five matches in goal before there is a number
    opening = _club_rows(frame, "Club07", SEASONS[0])
    has = [not np.isnan(baseline.loc[r, f"{s}_es_sq_gk_prevented"]) for r, s in opening[:8]]
    assert has == [False] * 5 + [True] * 3


def test_one_substitute_with_unknown_minutes_does_not_blank_the_whole_squad(tmp_path):
    """Minutes were summed with `minutes.get(pid, 0.0) + mins`, so ONE player whose minutes are unknown (NaN: a
    substitute ESPN listed with no substitution event, 10 player rows in 10 matches on disk on 2026-12-04)
    made `total` NaN; `total <= 0` is False for NaN, every weight became NaN and the side's whole squad block
    (xg90, xa90, shots90, top, coverage, experience) was blank for each of its next five matches."""
    unknown = [(99, np.nan, 0.0, 0)]  # came on, ESPN did not say when
    tables, frame = _alfa(_eleven(FIRST), _eleven(SECOND), extra_second=tuple(unknown))
    assert tables.players["minutes"].isna().sum() == 1
    got = _squad_row(tables, frame, tmp_path)
    assert got["home_es_sq_rotation"] == 11.0  # the block ran for this row
    assert got["home_es_sq_xg90"] == pytest.approx(1.5)
    assert got["home_es_sq_coverage"] == pytest.approx(1.0)
