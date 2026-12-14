"""Tests for the player floor engine (scripts.betting.player_predictions).

Synthetic frames only: no parquet of the tree is read, except by the one test
that holds the market table to the record's schema (which reads no data).
Covers what the engine is for:

* a market exists only for a column the match record holds,
* a missing column says so by name instead of a KeyError nobody reads,
* a count the record holds blank is not a zero,
* the expected count is the learned model's for the man IN HIS ROLE, and the
  probability its Poisson tail; a man the model cannot price is his position's
  base rate and says so,
* the fit is scored walk-forward, per role, against the position's rate, a
  thin history apart; the gate names the fit, and a page is handed it only
  while it is of the fit in use.

The model's own inputs and files are tested in tests/test_player_model.py.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from scripts.betting import player_model
from scripts.betting import player_predictions as pp
from scripts.betting.player_predictions import (
    _RATE_COLS,
    STARTER,
    SUB,
    TARGETS,
    _count_tail,
    _player_market_probs,
    compute_position_base_rates,
    predict_player_markets,
)

BASE_DIR = Path(__file__).resolve().parent.parent
# every column the engine and the model read a count from
_COUNTS = sorted({*player_model.HISTORY_STATS, "red_cards"})


@pytest.fixture(autouse=True)
def _timing_shares_are_not_the_live_shot_tables(monkeypatch):
    """A priced man's per-half split reads the league's first-half share off
    the shot table of the tree, once per process: the numbers of these tests
    moved with the live file."""
    monkeypatch.setattr(pp, "_HALF_SHARE_CACHE", {c: 0.5 for c in _RATE_COLS} | {"total_shots": 0.46})


@pytest.fixture(autouse=True)
def _no_file_of_the_tree_is_read_or_written(monkeypatch, tmp_path):
    """The fit, its gate files and the shot table are the tmp folder's."""
    floors = tmp_path / "player_floors"
    monkeypatch.setattr(player_model, "MODEL_DIR", floors)
    monkeypatch.setattr(player_model, "SHOTS_PATH", tmp_path / "no_shot_table.parquet")
    monkeypatch.setattr(pp, "_FLOORS_DIR", floors)
    monkeypatch.setattr(pp, "_BACKTEST_PATH", floors / "backtest.json")
    monkeypatch.setattr(pp, "_HALVES_BACKTEST_PATH", floors / "halves_backtest.json")
    monkeypatch.setattr(pp, "_OOF_PATH", floors / "oof.parquet")
    monkeypatch.setattr(pp, "_SHOTS_PATH", tmp_path / "no_shot_table.parquet")
    monkeypatch.setattr(player_model, "_LOADED", {})
    monkeypatch.setattr(pp, "_AS_OF_CACHE", {})
    monkeypatch.setattr(pp, "_MATCH_MEMO", {"frame": None, "rows": {}})


def _synthetic_pms(rows: list[dict]) -> pd.DataFrame:
    """Minimal frame with every column the engine touches, as the loader hands
    it over (the derived counts added up)."""
    defaults = {c: 0.0 for c in _COUNTS}
    out = []
    for i, r in enumerate(rows):
        row = {
            "player_id": 1,
            "player_name": "Test Player",
            "team": "Inter",
            "opponent": "Milan",
            "position": "M",
            "is_home": True,
            "is_starter": True,
            "match_id": 1000 + i,
            "season": "2024-2025",
            "date": pd.Timestamp("2024-01-01") + pd.Timedelta(7 * i, "D"),
            "minutes": 90.0,
            **defaults,
        }
        row.update(r)
        out.append(row)
    frame = pd.DataFrame(out)
    for col, parts in pp.DERIVED_COLS.items():
        frame[col] = frame[list(parts)].sum(axis=1, min_count=len(parts))
    return frame


class RateModel:
    """A stand-in fit: a man's expected count is his career rate per 90 on file
    (over ninety minutes in the eleven, over the bench minutes off it)."""

    def __init__(self, trained_through: str = "2000-01-01"):
        self.meta = {"trained_at": f"{trained_through}T00:00:00+00:00", "trained_through": trained_through}

    def dispersion(self, stat: str, role: str) -> float:
        return 0.0

    def expected(self, x: pd.DataFrame, role: str) -> dict[str, np.ndarray]:
        scale = 1.0 if role == STARTER else pp.SUB_MINUTES / 90.0
        source = {"cards": "yellow_cards"}
        return {col: np.nan_to_num(x[f"car_{source.get(col, col)}"].to_numpy(dtype=float), nan=0.25) * scale
                for col in _RATE_COLS}


def _serve_with(monkeypatch, model=None, saw_match: bool = False, in_use=None) -> RateModel:
    model = model or RateModel()
    monkeypatch.setattr(player_model, "model_for", lambda as_of=None, model_dir=None: (model, saw_match))
    monkeypatch.setattr(player_model, "load_models", lambda model_dir=None: (in_use or model, None))
    return model


def _sheet(*men: tuple[int, str | None, bool]) -> list[dict]:
    return [{"player_name": f"P{pid}", "player_id": pid, "position": pos, "is_starter": starts}
            for pid, pos, starts in men]


# ── the market table is the record's ─────────────────────────────────────────


def test_every_market_is_counted_from_a_column_the_record_writes():
    """A market whose column the match record does not hold cannot be priced or
    graded. Ten of them (tackles, passes, duels, interceptions) stayed in the
    table after the rebuild and took every other market down with a KeyError.
    The record's columns are read off a real summary run through its parser.
    A derived count is counted from record columns too, and so is every stat
    the model's inputs are built on."""
    from scripts.data import espn_record as er
    from scraper.espn_archive import read_gz

    fixtures = BASE_DIR / "tests" / "fixtures" / "espn"
    board = read_gz(fixtures / "archive_scoreboard_2026-2027_20261027.json.gz")
    match = er.match_from_event(board["events"][0], "2026-2027")
    assert match is not None
    summary = read_gz(fixtures / f"archive_summary_2026-2027_{match.event_id}.json.gz")
    players, _ = er.squad_rows(summary, match)
    record = set(players[0])
    for key, cfg in TARGETS.items():
        for part in pp.DERIVED_COLS.get(cfg["col"], (cfg["col"],)):
            assert part in record, f"{key} is counted from {part}, which the record does not write"
    for col in (*pp._RECORD_COLS, *player_model.HISTORY_STATS):
        assert col in record, f"the engine reads {col}, which the record does not write"


def _on_disk(tmp_path, monkeypatch, frame: pd.DataFrame) -> None:
    frame.drop(columns=[c for c in pp.DERIVED_COLS if c in frame.columns]).to_parquet(
        tmp_path / "player_match_stats.parquet", index=False)
    monkeypatch.setattr(pp, "SS_DIR", tmp_path)


def test_a_table_without_a_market_column_says_which(tmp_path, monkeypatch):
    _on_disk(tmp_path, monkeypatch, _synthetic_pms([{}, {}]).drop(columns=["was_fouled"]))
    with pytest.raises(pp.PlayerRecordUnusable) as err:
        pp.load_player_data()
    assert "was_fouled" in str(err.value) and "fouled_o05" in str(err.value)
    # a part of a derived count is a market column too
    _on_disk(tmp_path, monkeypatch, _synthetic_pms([{}, {}]).drop(columns=["red_cards"]))
    with pytest.raises(pp.PlayerRecordUnusable) as err:
        pp.load_player_data()
    assert "red_cards" in str(err.value) and "carded" in str(err.value)


def test_a_count_the_record_holds_blank_is_not_a_zero(tmp_path, monkeypatch):
    """The loader filled a blank count with 0 ("he played and did not shoot")."""
    frame = _synthetic_pms([{"total_shots": 4.0}, {"total_shots": None}, {"total_shots": 2.0}, {}])
    frame.loc[2, "red_cards"] = None
    _on_disk(tmp_path, monkeypatch, frame)
    loaded = pp.load_player_data()
    assert np.isnan(loaded["total_shots"].iloc[1])
    rates = compute_position_base_rates(loaded)
    assert rates[STARTER]["shots_o05"]["M"] == pytest.approx(2 / 3)  # three matches with a count, two with a shot
    # "shown a card" is blank when either card count is: not "no card"
    assert np.isnan(loaded["cards"].iloc[2]) and loaded["cards"].iloc[0] == 0.0


def test_shown_a_card_is_a_yellow_or_a_red(tmp_path, monkeypatch):
    """The record leaves the cautions of a sending-off for two yellows out of
    ``yellow_cards``: a market on the yellow count alone would grade a man who
    was sent off as never carded."""
    frame = _synthetic_pms([{"yellow_cards": 1.0}, {"red_cards": 1.0}, {"yellow_cards": 1.0, "red_cards": 1.0}, {}])
    _on_disk(tmp_path, monkeypatch, frame)
    assert pp.load_player_data()["cards"].tolist() == [1.0, 1.0, 2.0, 0.0]
    assert TARGETS["carded"] == {"col": "cards", "line": 0, "label": "To Be Carded"}


# ── count-tail math ──────────────────────────────────────────────────────────


class TestCountTail:
    @pytest.mark.parametrize("lam,k", [(0.5, 1), (1.2, 2), (3.0, 1), (28.0, 30)])
    def test_poisson_matches_scipy(self, lam, k):
        assert _count_tail(lam, k) == pytest.approx(float(stats.poisson.sf(k - 1, lam)), abs=1e-9)

    def test_no_expected_count_is_no_chance(self):
        assert _count_tail(0.0, 1) == 0.0
        assert _count_tail(float("nan"), 1) == 0.0

    def test_the_scorers_array_form_is_the_same_number(self):
        lam = np.array([0.0, 0.3, 1.7, 4.2, float("nan")])
        for k in (1, 2, 3):
            assert pp._count_tails(lam, k) == pytest.approx([_count_tail(float(x), k) for x in lam], abs=1e-12)
            assert pp._count_tails(lam, k, 0.4) == pytest.approx([_count_tail(float(x), k, 0.4) for x in lam], abs=1e-12)

    @pytest.mark.parametrize("lam,k,alpha", [(0.5, 1, 0.3), (1.2, 2, 0.07), (0.4, 3, 0.4), (3.0, 1, 1.5)])
    def test_a_wider_tail_is_the_negative_binomials(self, lam, k, alpha):
        n = 1 / alpha
        assert _count_tail(lam, k, alpha) == pytest.approx(float(stats.nbinom.sf(k - 1, n, n / (n + lam))), abs=1e-10)

    def test_a_wider_tail_moves_chance_from_the_first_to_the_third(self):
        """The same expected count: less often at least one, more often three."""
        assert _count_tail(0.4, 1, 0.4) < _count_tail(0.4, 1) and _count_tail(0.4, 3, 0.4) > _count_tail(0.4, 3)

    def test_the_dispersion_is_found_from_counts_around_their_expected_values(self):
        rng = np.random.default_rng(4)
        lam = rng.uniform(0.2, 3.0, 20_000)
        n = 1 / 0.35
        wide = rng.negative_binomial(n, n / (n + lam))
        assert pp.fit_dispersion(wide, lam) == pytest.approx(0.35, abs=0.04)
        assert pp.fit_dispersion(rng.poisson(lam), lam) == 0.0          # a Poisson's counts: no wider tail
        assert pp.fit_dispersion(wide[:500], lam[:500]) == 0.0          # too few rows to say


# ── a man is priced given his role, by the model ─────────────────────────────


class TestRoles:
    def _table(self):
        rows = [{"total_shots": 2.0, "minutes": 85.0}] * 11 + [
            {"total_shots": 1.0, "minutes": 25.0, "is_starter": False}
        ]
        return _synthetic_pms(rows)

    def _man(self, monkeypatch, table, sheet, date="2024-06-01"):
        _serve_with(monkeypatch)
        return pp.predict_match_players("Inter", "Milan", sheet, [], pms=table, date=date)["home_players"][0]

    def test_the_expected_count_is_the_models_for_the_role(self, monkeypatch):
        table = self._table()
        career = (11 * 2.0 + 1.0) / (11 * 85.0 + 25.0) * 90.0
        starter = self._man(monkeypatch, table, _sheet((1, "M", True)))
        sub = self._man(monkeypatch, table, _sheet((1, "M", False)))
        assert starter["markets"]["shots_o05"]["expected"] == pytest.approx(career, abs=1e-3)
        assert starter["markets"]["shots_o05"]["prob"] == pytest.approx(1 - np.exp(-career), abs=1e-4)
        assert starter["markets"]["shots_o05"]["source"] == "model"
        assert sub["markets"]["shots_o05"]["expected"] == pytest.approx(career * pp.SUB_MINUTES / 90, abs=1e-3)
        assert sub["markets"]["shots_o05"]["prob"] < starter["markets"]["shots_o05"]["prob"]

    def test_the_tail_is_as_wide_as_the_fit_measured_it(self, monkeypatch):
        """The dispersion the fit carries for a count and role reaches the served
        number: the same expected count, less often one shot, more often three."""
        table = self._table()
        career = (11 * 2.0 + 1.0) / (11 * 85.0 + 25.0) * 90.0

        class Wide(RateModel):
            def dispersion(self, stat, role):
                return 0.5 if (stat, role) == ("total_shots", STARTER) else 0.0

        _serve_with(monkeypatch, model=Wide())
        out = pp.predict_match_players("Inter", "Milan", _sheet((1, "M", True)), [], pms=table, date="2024-06-01")
        mk = out["home_players"][0]["markets"]
        assert mk["shots_o05"]["prob"] == pytest.approx(_count_tail(career, 1, 0.5), abs=1e-4)
        assert mk["shots_o25"]["prob"] == pytest.approx(_count_tail(career, 3, 0.5), abs=1e-4)
        assert mk["shots_o05"]["prob"] < 1 - np.exp(-career)
        assert mk["shots_o05"]["expected"] == pytest.approx(career, abs=1e-3)  # the count itself is the model's
        assert mk["fouls_o05"]["prob"] == pytest.approx(_count_tail(mk["fouls_o05"]["expected"], 1), abs=1e-4)

    def test_a_starter_is_projected_at_his_starts_and_a_substitute_at_the_bench_minutes(self, monkeypatch):
        table = self._table()
        starter = self._man(monkeypatch, table, _sheet((1, "M", True)))
        sub = self._man(monkeypatch, table, _sheet((1, "M", False)))
        assert starter["role"] == STARTER and starter["proj_minutes"] == 85.0  # not (11 × 85 + 25) / 12
        assert sub["role"] == SUB and sub["proj_minutes"] == pp.SUB_MINUTES
        # the split knows the role: a substitute plays the second half
        assert sub["markets"]["shots_o05"]["split"]["exp_1h"] == 0.0
        assert starter["markets"]["shots_o05"]["split"]["exp_1h"] > 0.0

    def test_a_man_with_no_line_anywhere_is_his_roles_base_rate(self, monkeypatch):
        table = self._table()
        rates = compute_position_base_rates(table)
        out = self._man(monkeypatch, table, [{"player_name": "Nobody", "player_id": None, "position": None}])
        m = out["markets"]["shots_o05"]
        assert m["source"] == "position_base" and m["split"] is None and m["expected"] is None and m["thin"] is False
        assert m["prob"] == pytest.approx(min(0.99, rates[STARTER]["shots_o05"]["_overall"]), abs=1e-4)
        assert out["proj_minutes"] == pp.STARTER_MINUTES_UNKNOWN
        on_bench = self._man(monkeypatch, table,
                             [{"player_name": "Nobody", "player_id": None, "position": None, "is_starter": False}])
        # the substitutes' own rate, not the starters' times a factor
        assert on_bench["markets"]["shots_o05"]["prob"] == pytest.approx(
            min(0.99, rates[SUB]["shots_o05"]["_overall"]), abs=1e-4
        )

    def test_a_debutant_with_a_line_is_the_models_and_says_his_history_is_thin(self, monkeypatch):
        table = self._table()
        new = self._man(monkeypatch, table, _sheet((777, "F", True)))
        shots = new["markets"]["shots_o05"]
        assert shots["source"] == "model" and shots["thin"] is True and new["prior_matches"] == 0
        known = self._man(monkeypatch, table, _sheet((1, "M", True)))
        assert known["prior_matches"] == 11 and known["markets"]["shots_o05"]["thin"] is False

    def test_no_model_on_disk_is_the_positions_base_rate_for_everybody(self, monkeypatch):
        table = self._table()
        monkeypatch.setattr(player_model, "model_for", lambda as_of=None, model_dir=None: (None, False))
        out = pp.predict_match_players("Inter", "Milan", _sheet((1, "M", True)), [], pms=table)["home_players"][0]
        assert {m["source"] for m in out["markets"].values()} == {"position_base"}
        assert out["markets"]["shots_o05"]["prob"] == pytest.approx(11 / 11, abs=0.011)  # every start had a shot: capped

    def test_a_predicted_starter_is_both_roles_numbers_mixed_at_his_start_probability(self, monkeypatch):
        table = self._table()
        sheet = [{"player_name": "P1", "player_id": 1, "position": "M", "is_starter": True,
                  "lineup": "predicted", "start_pct": 60.0}]
        mixed = self._man(monkeypatch, table, sheet)
        starter = self._man(monkeypatch, table, _sheet((1, "M", True)))["markets"]["shots_o05"]["prob"]
        sub = self._man(monkeypatch, table, _sheet((1, "M", False)))["markets"]["shots_o05"]["prob"]
        assert mixed["role"] == pp.MIXED and mixed["start_prob"] == 0.6
        assert mixed["markets"]["shots_o05"]["prob"] == pytest.approx(0.6 * starter + 0.4 * sub, abs=1e-4)


# ── market prob contract ─────────────────────────────────────────────────────


class TestMarketProbs:
    def _probs(self, lam=None, minutes=90.0, role=STARTER, **kw):
        base = {r: {k: {"M": 0.5, "_overall": 0.4} for k in TARGETS} for r in (STARTER, SUB)}
        return _player_market_probs(lam, minutes, "M", base, role=role, **kw)

    def test_all_targets_present_and_bounded(self):
        mk = self._probs({c: 1.0 for c in _RATE_COLS})
        assert set(mk) == set(TARGETS)
        for v in mk.values():
            assert 0.0 <= v["prob"] <= 0.99 and v["source"] == "model"

    def test_a_higher_line_is_less_likely(self):
        mk = self._probs({**{c: 0.0 for c in _RATE_COLS}, "total_shots": 2.5})
        assert mk["shots_o05"]["prob"] > mk["shots_o15"]["prob"] > mk["shots_o25"]["prob"]

    def test_no_count_from_the_model_is_the_positions_rate(self):
        mk = self._probs(None)
        assert all(v["source"] == "position_base" and v["prob"] == 0.5 for v in mk.values())

    def test_a_count_missing_for_one_column_falls_back_for_that_market_only(self):
        mk = self._probs({"total_shots": 2.0, "fouls": float("nan")})
        assert mk["shots_o05"]["source"] == "model" and mk["fouls_o05"]["source"] == "position_base"
        assert mk["goalscorer"]["source"] == "position_base"

    def test_a_row_says_which_fit_priced_it(self):
        mk = self._probs({"total_shots": 2.0}, source=pp.SOURCE_SAW_MATCH, thin=True)
        assert mk["shots_o05"]["source"] == "model_after" and mk["shots_o05"]["thin"] is True
        assert mk["fouls_o05"]["thin"] is False  # a base rate has no history to be thin


# ── the fit and its gate ─────────────────────────────────────────────────────


ROTATED = 3  # the last three of a side start one match in three and come on in the others
NEWCOMERS = 2  # two more men arrive for the last season: a thin history all through its first weeks


def _league(seasons=("2021-2022", "2022-2023", "2023-2024"), per_side=14, matches=30, seed=3) -> pd.DataFrame:
    """Players with a habit: forwards (odd ids) shoot more than defenders, and
    each at his own rate, so position says something and the man's own record more.

    Eleven always start. The other three start every third match and come off
    the bench in the rest. Two newcomers start every match of the last season."""
    rng = np.random.default_rng(seed)
    rows, mid = [], 0
    # two kinds of forward and two kinds of defender: what a man does says more
    # than his position on any seed
    habit = {pid: (3.0 if pid % 4 == 1 else 0.8) if pid % 2 else (1.4 if pid % 4 == 0 else 0.15)
             for pid in range(per_side + NEWCOMERS)}
    for si, season in enumerate(seasons):
        squad = per_side + (NEWCOMERS if si == len(seasons) - 1 else 0)
        for j in range(matches):
            mid += 1
            for pid in range(squad):
                starts = pid < per_side - ROTATED or pid >= per_side or j % 3 == 0
                minutes = 90.0 if starts else 20.0
                rows.append(
                    {
                        "player_id": pid,
                        "player_name": f"P{pid}",
                        "position": "F" if pid % 2 else "D",
                        "is_starter": starts,
                        "minutes": minutes,
                        "match_id": mid,
                        "season": season,
                        "date": pd.Timestamp("2021-08-01") + pd.Timedelta(si * 365 + j * 7, "D"),
                        "total_shots": float(rng.poisson(habit[pid] * minutes / 90.0)),
                    }
                )
    return _synthetic_pms(rows)


@pytest.fixture
def small_fits(monkeypatch):
    """A fit small enough for a test: a league of fourteen men has a few
    hundred rows a role."""
    monkeypatch.setattr(player_model, "MIN_FIT_ROWS", 40)
    monkeypatch.setattr(player_model, "PARAMS", {**player_model.PARAMS, "min_data_in_leaf": 10, "num_threads": 2})


def test_train_scores_each_role_walk_forward_against_the_positions_rate(small_fits):
    res = pp.train(pms=_league(), rounds=60, min_test_rows=50)
    full = res["backtest"]
    assert full["test_seasons"] == ["2022-2023", "2023-2024"]  # the first season has nothing before it
    start = full["markets"][STARTER]["shots_o05"]
    # every start of the two seasons by a man with ten matches of sixty minutes behind him:
    # the eleven regulars and the rotated three (ten starts each in the first season),
    # and the newcomers from their eleventh match on
    assert start["n"] == (11 * 30 + ROTATED * 10) * 2 + NEWCOMERS * 20
    # a man's own record beats "a forward starts"
    assert start["brier"] < start["brier_position"] < start["brier_base"] + 1e-9
    assert start["skill_vs_position"] > 0.02 and start["z_vs_position"] > 2.5 and start["passed"] is True
    bench = full["markets"][SUB]["shots_o05"]
    assert bench["n"] == ROTATED * 20 * 2  # the rotated three's twenty bench appearances a season
    assert bench["base_rate"] < start["base_rate"]  # twenty minutes, not ninety
    # the newcomers' first ten matches are scored apart
    thin = full["thin_markets"][STARTER]["shots_o05"]
    assert thin["n"] == NEWCOMERS * 10 and thin["passed"] is False  # twenty rows: nowhere near 200 of each outcome
    on_disk = json.loads(pp._BACKTEST_PATH.read_text())
    assert on_disk["gate"][STARTER]["shots_o05"] == {"passed": True, "skill": start["skill_vs_position"]}
    assert on_disk["gate"][SUB]["shots_o05"] == {"passed": bench["passed"], "skill": bench["skill_vs_position"]}
    assert on_disk["gate_thin"][STARTER]["shots_o05"]["passed"] is False


def test_the_gate_names_the_fit_and_is_handed_over_only_while_that_fit_is_in_use(small_fits):
    res = pp.train(pms=_league(), rounds=60, min_test_rows=50)
    current, previous = player_model.load_models()
    assert current is not None and previous is None
    assert current.trained_at == res["model"]["trained_at"]
    table = _league()
    assert current.meta["trained_through"] == table["date"].max().strftime("%Y-%m-%d")
    assert current.stats(STARTER) == ["total_shots"]  # the one count this league has: nothing is fitted on all zeros
    # the tail's width is measured with the fit and travels with it
    assert {"total_shots/starter", "total_shots/sub"} <= set(current.meta["dispersion"])
    assert json.loads(pp._BACKTEST_PATH.read_text())["dispersion"] == current.meta["dispersion"]
    assert current.dispersion("total_shots", STARTER) == current.meta["dispersion"]["total_shots/starter"]
    on_disk = json.loads(pp._BACKTEST_PATH.read_text())
    assert on_disk["model"]["trained_at"] == current.trained_at and on_disk["model"]["folder"] == current.meta["folder"]
    gate, halves = pp.floors_gates()
    assert gate[STARTER]["shots_o05"]["passed"] is True and "thin" in gate and halves == {}
    # the out-of-fold numbers are kept beside what happened, stamped with the fit
    oof = pd.read_parquet(pp._OOF_PATH)
    assert set(oof["fold"]) == {"2022-2023", "2023-2024"} and set(oof["trained_at"]) == {current.trained_at}
    assert {"lam_total_shots", "total_shots", "role", "prior_n"} <= set(oof.columns)
    # another fit goes into use without a gate of its own (the process died before
    # the gate files): the gate on disk is of the fit before, and is nobody's
    models = {("total_shots", STARTER): current.boosters[("total_shots", STARTER)]}
    player_model.save_models(models, {"trained_at": "2030-01-01T00:00:00+00:00", "trained_through": "2029-12-31",
                                      "feature_version": player_model.FEATURE_VERSION})
    assert pp.floors_gates() == ({}, {})


def test_the_health_report_says_when_there_is_no_model_or_the_gate_is_anothers(small_fits):
    """A page falls to the position's base rate (or shows a number with no
    tier) without a word. The check is where it is said."""
    from datetime import UTC, datetime, timedelta

    from scripts.pipeline import health_check as hc

    none = hc.check_player_model()
    assert none["status"] == "WARNING" and none["model_status"] == "no_model" and "base rate" in none["detail"]

    res = pp.train(pms=_league(), rounds=60, min_test_rows=50)
    ok = hc.check_player_model()
    assert ok["status"] == "OK" and "2 of 3 markets pass for a starter" in ok["detail"]
    assert res["model"]["trained_through"] in ok["detail"]

    # two Mondays missed
    later = datetime.now(UTC) + timedelta(days=pp.MODEL_MAX_AGE_DAYS + 1)
    assert pp.model_state(now=later)["status"] == "stale"

    # the gate file is gone, or names the fit before: the numbers are served unmeasured
    pp._BACKTEST_PATH.unlink()
    lost = hc.check_player_model()
    assert lost["status"] == "WARNING" and lost["model_status"] == "no_gate"

    # a fit of other inputs is not loaded, and is said
    pointer = json.loads((pp._FLOORS_DIR / player_model.POINTER).read_text())
    pointer["current"]["feature_version"] = player_model.FEATURE_VERSION + 1
    (pp._FLOORS_DIR / player_model.POINTER).write_text(json.dumps(pointer))
    player_model._LOADED.clear()
    other = hc.check_player_model()
    assert other["status"] == "WARNING" and other["model_status"] == "other_inputs"

    # a model file that cannot be loaded
    pointer["current"]["feature_version"] = player_model.FEATURE_VERSION
    (pp._FLOORS_DIR / player_model.POINTER).write_text(json.dumps(pointer))
    for f in (pp._FLOORS_DIR / pointer["current"]["folder"]).glob("*.txt"):
        f.write_text("not a model")
    player_model._LOADED.clear()
    broken = hc.check_player_model()
    assert broken["status"] == "WARNING" and broken["model_status"] == "unreadable"


def test_the_base_rates_of_a_test_season_come_from_the_seasons_before_it(small_fits, monkeypatch):
    seen = []
    real = pp.compute_position_base_rates

    def spy(frame):
        seen.append(sorted(frame["season"].unique()))
        return real(frame)

    monkeypatch.setattr(pp, "compute_position_base_rates", spy)
    pp.train(pms=_league(), rounds=20, write=False, min_test_rows=50)
    # each test season against the YEAR before it: never itself, and not the seasons long before
    assert seen == [["2021-2022"], ["2022-2023"]]


def test_a_market_with_too_few_of_one_outcome_does_not_pass(small_fits):
    res = pp.train(pms=_league(), rounds=20, write=False, min_test_rows=50)
    sub = res["backtest"]["markets"][SUB]["shots_o25"]
    assert sub["n"] == ROTATED * 20 * 2
    assert sub["passed"] is False  # three shots in twenty minutes: far short of 200 of that outcome
    # write=False writes nothing: no gate, no fit
    assert not pp._BACKTEST_PATH.exists() and player_model.load_models() == (None, None)


def test_a_fit_that_is_not_a_model_is_not_written(small_fits, monkeypatch):
    monkeypatch.setattr(player_model, "MIN_TREES", 10_000)
    with pytest.raises(pp.PlayerModelUnfit) as err:
        pp.train(pms=_league(), rounds=20, min_test_rows=50)
    assert "trees" in str(err.value)
    assert not pp._BACKTEST_PATH.exists() and player_model.load_models() == (None, None)


def test_the_trained_fit_prices_a_fixture(small_fits):
    """The whole path on a real fit: train, then serve a sheet from the same table."""
    table = _league()
    pp.train(pms=table, rounds=60, min_test_rows=50)
    sheet = _sheet((1, "F", True), (3, "F", True), (2, "D", True), (13, "F", False))
    out = pp.predict_match_players("Inter", "Milan", sheet, [], pms=table, date="2024-03-01")["home_players"]
    by = {pl["player_id"]: pl["markets"]["shots_o05"] for pl in out}
    assert {m["source"] for m in by.values()} == {"model"}
    # the forward who shoots three a match, the one who shoots less than one, the quiet defender
    assert by[1]["prob"] > by[3]["prob"] > by[2]["prob"]
    assert sum(pl["markets"]["shots_o05"]["contribution_pct"] for pl in out) == pytest.approx(100.0, abs=0.3)


def test_walk_forward_seasons_come_from_the_frame():
    feat = pd.DataFrame({"season": ["2030-2031", "2031-2032", "2032-2033", "2033-2034", "2034-2035", "2035-2036"]})
    assert pp._walk_forward_seasons(feat) == ("2032-2033", "2033-2034", "2034-2035", "2035-2036")
    assert pp._walk_forward_seasons(feat.head(1)) == ()


# ── cross-module display contract ────────────────────────────────────────────


class TestDisplayContract:
    """Every place that lists the engine's markets by name lists real ones."""

    def _extract(self, text: str, name: str) -> list[str]:
        m = re.search(rf"{name}\s*=\s*\[(.*?)\]", text, re.S)
        assert m, f"{name} not found"
        return re.findall(r"[\"']([a-z0-9_]+)[\"']", m.group(1))

    def test_app_lists_are_valid_subsets(self):
        src = (BASE_DIR / "web" / "app.py").read_text()
        display = self._extract(src, "_FLOOR_DISPLAY_MARKETS")
        headline = self._extract(src, "_FLOOR_HEADLINE_MARKETS")
        assert set(display) == set(TARGETS), "the page lists a market the engine does not price, or misses one"
        assert set(headline) <= set(display)

    def test_the_match_page_names_every_market_and_no_other(self):
        from web.match_markets import _PLAYER_MARKET_IT

        assert set(_PLAYER_MARKET_IT) == set(TARGETS)


# ── team names ───────────────────────────────────────────────────────────────


def test_canon_maps_every_row_the_same_way_as_the_normaliser():
    """The unique-value lookup must not change behaviour, only cost."""
    from config.team_names import normalize_team_safe
    from scripts.betting.player_predictions import _canon

    raw = pd.Series(["AC Milan", "Milan", "Hellas Verona", None, "Internazionale", "AC Milan"])
    got = _canon(raw)
    assert got.isna().tolist() == raw.isna().tolist()
    for r, g in zip(raw.dropna(), got.dropna()):
        assert g == normalize_team_safe(r)


def test_the_serie_a_names_the_literal_handled_still_resolve():
    """The engine's own six-entry name table was replaced by the normaliser,
    which must be a superset, not a swap."""
    from config.team_names import normalize_team_safe

    for raw, canonical in (
        ("Hellas Verona", "Verona"),
        ("ChievoVerona", "Chievo"),
        ("AC Milan", "Milan"),
        ("Inter Milan", "Inter"),
        ("Internazionale", "Inter"),
        ("Parma Calcio 1913", "Parma"),
    ):
        assert normalize_team_safe(raw) == canonical


def test_distinct_clubs_do_not_fuse():
    """The mirror risk: a fuzzy normaliser merging two REAL clubs into one key
    would pool two teams' players."""
    from config.team_names import normalize_team_safe

    for a, b in (
        ("Hellas Verona", "Chievo"),
        ("Inter", "Milan"),
        ("AC Milan", "Inter Milan"),
        ("Sassuolo", "Sampdoria"),
    ):
        assert normalize_team_safe(a) != normalize_team_safe(b), f"{a} fused with {b}"


# ── the projections page: which match is "played", and what it is graded on ──


def _two_clubs(played_on: str | None) -> pd.DataFrame:
    """Inter and Milan, eleven starters each with one shot a match over twelve
    matches, their meeting of LAST season, and (optionally) this season's,
    in which every Inter starter had nine shots."""
    rows = []

    def match(day: str, mid: int, home: str, away: str, shots: dict[str, float]) -> None:
        for team, opp, is_home in ((home, away, True), (away, home, False)):
            for n in range(11):
                rows.append(
                    {
                        "player_id": (1 if team == "Inter" else 2) * 100 + n,
                        "player_name": f"{team} {n}",
                        "team": team,
                        "opponent": opp,
                        "is_home": is_home,
                        "position": "F",
                        "match_id": mid,
                        "date": pd.Timestamp(day),
                        "total_shots": shots.get(team, 1.0),
                    }
                )

    for j in range(12):
        day = (pd.Timestamp("2026-08-20") + pd.Timedelta(7 * j, "D")).strftime("%Y-%m-%d")
        match(day, 10 + j, "Inter", "Other", {})
        match(day, 40 + j, "Milan", "Other", {})
    match("2026-03-01", 1, "Milan", "Inter", {})  # last season, at the other ground
    if played_on:
        match(played_on, 99, "Inter", "Milan", {"Inter": 9.0})
    frame = _synthetic_pms(rows)
    return frame[frame["team"] != "Other"].sort_values("date").reset_index(drop=True)


def _projection_floors(monkeypatch, feat: pd.DataFrame, date: str, **serve) -> dict:
    import web.app as app

    _serve_with(monkeypatch, **serve)
    monkeypatch.setattr(app, "_player_engine", lambda: (feat, compute_position_base_rates(feat)))
    monkeypatch.setattr(app, "_load_json", lambda path, default=None: {})
    gate = {STARTER: {"shots_o05": {"passed": True, "skill": 0.05}}, SUB: {}, "thin": {}}
    monkeypatch.setattr(pp, "floors_gates", lambda: (gate, {}))
    proj: dict[str, Any] = {"match": "Inter vs Milan", "home_team": "Inter", "away_team": "Milan", "date": date}
    app._attach_player_floors({"Inter vs Milan": proj})
    return proj["player_floors"]


def test_an_upcoming_fixture_is_not_graded_against_the_clubs_last_meeting(monkeypatch):
    """Every upcoming match on /projections said "actual XI (graded vs result)":
    the two clubs' last meeting on file, either ground, any season, made it
    "played"."""
    floors = _projection_floors(monkeypatch, _two_clubs(played_on=None), "2026-12-12")
    assert floors["is_past"] is False and floors["lineup_source"] == "last XI (lineup TBD)"
    shots = floors["home"][0]["markets"]["shots_o05"]
    assert "hit" not in shots and "actual" not in shots
    assert shots["tier"] == "A"  # the fit in use, a market its gate passed


def test_the_rate_of_a_position_is_the_last_years_not_the_records():
    """Rates drift. Scored against the rate of every earlier season a starter's
    card market 'beat' it by 0.030; against the year before the season, by
    0.017. The rate served to a man the model cannot price is the same one."""
    days = pd.date_range("2023-01-07", periods=120, freq="7D")
    table = pd.DataFrame({
        "date": days, "season": ["old" if d < pd.Timestamp("2024-06-01") else "new" for d in days],
        "position": "F", "is_starter": True, "minutes": 90.0, "player_id": 1, "match_id": range(120),
        **{c: 0.0 for c in pp._RATE_COLS}})
    # he shot in every match up to a day, and in none after it
    table["total_shots"] = (table["date"] < pd.Timestamp("2024-06-01")).astype(float)
    whole = compute_position_base_rates(table)[STARTER]["shots_o05"]["F"]
    recent = pp.recent_base_rates(table)[STARTER]["shots_o05"]["F"]
    newest = table["date"].max()
    in_the_year = table[table["date"] > newest - pd.Timedelta(365, "D")]
    assert recent == pytest.approx(in_the_year["total_shots"].mean()) and recent < 0.3 < whole
    # asked as before a day: the year before THAT day
    assert pp.recent_base_rates(table, "2024-06-01")[STARTER]["shots_o05"]["F"] == 1.0
    assert pp._base_rates_as_of(table, pd.Timestamp("2024-06-01"))[STARTER]["shots_o05"]["F"] == 1.0


def test_a_call_that_names_no_day_is_todays_and_is_priced_again_tomorrow(monkeypatch):
    """The days since a man was last named are counted to the fixture's day,
    or to today when the caller names none. The kept result was keyed on the
    day as given (none), so a long-lived process served the first day's count."""
    from datetime import datetime as real_datetime

    class Clock(real_datetime):
        today = real_datetime(2026, 12, 14, 9, 0, tzinfo=pp.UTC)

        @classmethod
        def now(cls, tz=None):
            return cls.today

    feat = _two_clubs(played_on="2026-12-05")
    monkeypatch.setattr(pp, "datetime", Clock)
    _serve_with(monkeypatch)
    counted_to: list = []
    real_frame = player_model.match_frame

    def frame_of(state, *a, **k):
        counted_to.append(str(k.get("date") if k.get("date") is not None else a[4] if len(a) > 4 else None)[:10])
        return real_frame(state, *a, **k)

    monkeypatch.setattr(player_model, "match_frame", frame_of)
    sheet = _sheet((1, "F", True))
    rates = pp.recent_base_rates(feat)   # the engine's, kept beside the frame
    for _ in range(2):
        pp.predict_match_players("Inter", "Milan", sheet, [], pms=feat, base_rates=rates)
    assert counted_to == ["2026-12-14"]          # the second call is the first one's result
    Clock.today = real_datetime(2026, 12, 15, 9, 0, tzinfo=pp.UTC)
    pp.predict_match_players("Inter", "Milan", sheet, [], pms=feat, base_rates=rates)
    assert counted_to == ["2026-12-14", "2026-12-15"]


def test_a_played_match_takes_its_inputs_and_base_rates_from_before_it(monkeypatch):
    """The man's own rows were cut at the match day; the position base rates
    were the whole frame's, the graded match included. The model's inputs are
    the record's as it stood before the day."""
    feat = _two_clubs(played_on="2026-12-05")
    rated_on: list[pd.Timestamp] = []
    asked: list = []
    real_rates, real_frame = pp.compute_position_base_rates, player_model.match_frame

    def rates(frame):
        rated_on.append(frame["date"].max())
        return real_rates(frame)

    def frame_of(state, *a, **k):
        asked.append(k.get("as_of"))
        return real_frame(state, *a, **k)

    monkeypatch.setattr(pp, "compute_position_base_rates", rates)
    monkeypatch.setattr(player_model, "match_frame", frame_of)
    fit = RateModel()
    floors = _projection_floors(monkeypatch, feat, "2026-12-05", model=fit)
    assert floors["is_past"] is True
    assert len(rated_on) == 1 and rated_on[0] < pd.Timestamp("2026-12-05")
    assert asked == [pd.Timestamp("2026-12-05")]
    # asked again for the same day, frame and fit: nothing is built twice
    _projection_floors(monkeypatch, feat, "2026-12-05", model=fit)
    assert len(rated_on) == 1 and len(asked) == 1
    # another fit in use: priced again
    _projection_floors(monkeypatch, feat, "2026-12-05")
    assert len(asked) == 2


def test_a_fixture_already_in_the_record_is_priced_as_before_it(tmp_path, monkeypatch):
    """A match stays in predictions.json for hours after the settlement run has
    put it in the record. The match page and the pick slate priced it with no
    cut-off: every player's rate had the match on the page in it."""
    feat = _two_clubs(played_on="2026-12-05")
    _serve_with(monkeypatch)
    monkeypatch.setattr(pp, "player_engine", lambda: (feat, compute_position_base_rates(feat)))
    monkeypatch.setattr(pp, "_CONFIRMED_LINEUPS", tmp_path / "confirmed_lineups.json")
    monkeypatch.setattr(pp, "_LINEUP_PREDICTIONS", tmp_path / "lineup_predictions.json")

    def shots(date):
        row = pp.match_player_floors("Inter vs Milan", "Inter", "Milan", date=date)["home_players"][0]
        return row["prior_matches"], row["markets"]["shots_o05"]["prob"]

    # thirteen matches of one shot before it; the match itself had nine
    with_its_day = shots("2026-12-05")
    assert with_its_day[0] == 13
    assert shots(None)[0] == 14            # no day asked: the old reading
    assert shots("2026-12-19")[0] == 14    # a fixture still to be played is priced on everything
    assert with_its_day[1] < shots("2026-12-19")[1]


def test_a_played_match_says_which_fit_priced_it_and_carries_no_tier_it_did_not_earn(monkeypatch):
    """A fit trained after a match has the match in it. Priced by the fit
    before, the row is not the gate's fit (B); when every fit on disk was
    trained through the match, its number is not a forecast (C)."""
    feat = _two_clubs(played_on="2026-12-05")
    in_use = RateModel("2026-12-10")
    earlier = _projection_floors(monkeypatch, feat, "2026-12-05", model=RateModel("2026-12-01"), in_use=in_use)
    assert earlier["home"][0]["markets"]["shots_o05"]["tier"] == "B"
    seen = _projection_floors(monkeypatch, feat, "2026-12-05", model=in_use, saw_match=True)
    assert seen["home"][0]["markets"]["shots_o05"]["tier"] == "C"
    clean = _projection_floors(monkeypatch, feat, "2026-12-05", model=in_use)
    assert clean["home"][0]["markets"]["shots_o05"]["tier"] == "A"


def test_a_predicted_starters_blend_says_it_is_one():
    start = {"role": STARTER, "proj_minutes": 85.0, "markets": {"shots_o05": {"prob": 0.8, "expected": 1.6}}}
    sub = {"role": SUB, "proj_minutes": 20.0, "markets": {"shots_o05": {"prob": 0.3, "expected": 0.4}}}
    mixed = pp._mix_start_sub(start, sub, 0.6)
    assert mixed["role"] == pp.MIXED and mixed["start_mix"] == 0.6
    assert mixed["markets"]["shots_o05"]["prob"] == pytest.approx(0.6 * 0.8 + 0.4 * 0.3)
    assert start["role"] == STARTER  # the starter's own row is not rewritten


def test_a_played_match_is_graded_on_what_was_known_before_it(monkeypatch):
    floors = _projection_floors(monkeypatch, _two_clubs(played_on="2026-12-05"), "2026-12-05")
    assert floors["is_past"] is True and floors["lineup_source"] == "actual XI (graded vs result)"
    row = floors["home"][0]
    shots = row["markets"]["shots_o05"]
    assert shots["actual"] == 9 and shots["hit"] is True
    # thirteen matches of one shot before it: the stand-in fit says 1 - e^-1. With the
    # nine of the match itself in his record it would have been 1 - e^-(22/14) = 0.79.
    assert shots["prob"] == pytest.approx(1 - np.exp(-1.0), abs=1e-3)
    assert row["prior_matches"] == 13
