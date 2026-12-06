"""Tests for the player floor engine (scripts.betting.player_predictions).

Synthetic frames only: no parquet of the tree is read, except by the one test
that holds the market table to the record's schema (which reads no data).
Covers what the engine is for:

* a market exists only for a column the match record holds,
* a missing column says so by name instead of a KeyError nobody reads,
* the priors never contain the match they price, and the next match is priced
  on the priors its row will carry once it is played,
* a count the record holds blank is not a zero,
* a starter and a substitute are priced apart, each with a calibration map
  fitted on rows of his own role built the way the engine serves them,
* the backtest is walk-forward, per role, against the position's rate, and its
  gate is what the page reads.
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

from scripts.betting import player_predictions as pp
from scripts.betting.player_predictions import (
    _RATE_COLS,
    STARTER,
    SUB,
    TARGETS,
    _count_tail,
    _player_market_probs,
    build_player_features,
    compute_position_base_rates,
    next_match_priors,
    predict_player_markets,
)

BASE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _timing_shares_are_not_the_live_shot_tables(monkeypatch):
    """A rated player's per-half split reads the league's first-half share off
    the shot table of the tree, once per process: the numbers of these tests
    moved with the live file."""
    monkeypatch.setattr(pp, "_HALF_SHARE_CACHE", {c: 0.5 for c in _RATE_COLS} | {"total_shots": 0.46})


def _synthetic_pms(rows: list[dict]) -> pd.DataFrame:
    """Minimal frame with every column the engine touches."""
    defaults = {c: 0.0 for c in _RATE_COLS}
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
    return pd.DataFrame(out)


# ── the market table is the record's ─────────────────────────────────────────


def test_every_market_is_counted_from_a_column_the_record_writes():
    """A market whose column the match record does not hold cannot be priced or
    graded. Ten of them (tackles, passes, duels, interceptions) stayed in the
    table after the rebuild and took every other market down with a KeyError.
    The record's columns are read off a real summary run through its parser."""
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
        assert cfg["col"] in record, f"{key} is counted from {cfg['col']}, which the record does not write"
    for col in pp._RECORD_COLS:
        assert col in record, f"the engine reads {col}, which the record does not write"


def test_a_table_without_a_market_column_says_which(tmp_path, monkeypatch):
    frame = _synthetic_pms([{}, {}]).drop(columns=["was_fouled"])
    frame.to_parquet(tmp_path / "player_match_stats.parquet", index=False)
    monkeypatch.setattr(pp, "SS_DIR", tmp_path)
    with pytest.raises(pp.PlayerRecordUnusable) as err:
        pp.load_player_data()
    assert "was_fouled" in str(err.value) and "fouled_o05" in str(err.value)


def test_a_count_the_record_holds_blank_is_not_a_zero(tmp_path, monkeypatch):
    """The loader filled a blank count with 0 ("he played and did not shoot")."""
    frame = _synthetic_pms([{"total_shots": 4.0}, {"total_shots": None}, {"total_shots": 2.0}, {}])
    frame.to_parquet(tmp_path / "player_match_stats.parquet", index=False)
    monkeypatch.setattr(pp, "SS_DIR", tmp_path)
    feat = build_player_features(pp.load_player_data())
    assert np.isnan(feat["total_shots"].iloc[1])
    # the blank match is in no mean: the prior of the fourth is (4 + 2) / 2, not (4 + 0 + 2) / 3
    assert feat["total_shots_p90_prior"].iloc[3] == pytest.approx(3.0)
    rates = compute_position_base_rates(feat)
    assert rates[STARTER]["shots_o05"]["M"] == pytest.approx(2 / 3)  # three matches with a count, two with a shot


# ── leak-freedom ─────────────────────────────────────────────────────────────


class TestLeakFreedom:
    def test_prior_excludes_current_match(self):
        """The prior on row i must be the mean of rows < i only."""
        pms = _synthetic_pms(
            [
                {"total_shots": 2.0},
                {"total_shots": 4.0},
                {"total_shots": 0.0},
                {"total_shots": 6.0},
            ]
        )
        feat = build_player_features(pms)
        pri = feat["total_shots_p90_prior"].tolist()
        assert np.isnan(pri[0])  # no history yet
        assert pri[1] == pytest.approx(2.0)  # mean of [2]
        assert pri[2] == pytest.approx(3.0)  # mean of [2, 4]
        assert pri[3] == pytest.approx(2.0)  # mean of [2, 4, 0]

    def test_sub_60_minute_matches_excluded_from_rate(self):
        pms = _synthetic_pms(
            [
                {"total_shots": 2.0, "minutes": 90.0},
                {"total_shots": 9.0, "minutes": 30.0},  # cameo — must not enter rate
                {"total_shots": 2.0, "minutes": 90.0},
            ]
        )
        feat = build_player_features(pms)
        assert feat["total_shots_p90_prior"].iloc[2] == pytest.approx(2.0)
        # but prior_n counts only 60+ matches; the cameo isn't one
        assert feat["prior_n"].iloc[2] == 1

    def test_a_starters_minutes_are_his_starts_not_his_cameos(self):
        pms = _synthetic_pms(
            [
                {"minutes": 90.0},
                {"minutes": 20.0, "is_starter": False},
                {"minutes": 80.0},
                {},
            ]
        )
        feat = build_player_features(pms)
        assert feat["min_prior"].iloc[3] == pytest.approx((90 + 20 + 80) / 3)
        assert feat["start_min_prior"].iloc[3] == pytest.approx(85.0)

    def test_the_next_match_is_priced_on_the_priors_its_row_will_carry(self):
        """The engine read the priors of the player's LATEST row for his next
        match: the priors that row was played on, one match behind. Play the
        next match and compare with what was served for it."""
        rng = np.random.default_rng(11)
        played = [
            {
                "total_shots": float(rng.integers(0, 6)),
                "fouls": float(rng.integers(0, 4)),
                "minutes": float(rng.choice([90, 90, 75, 25])),
                "is_starter": bool(rng.random() > 0.2),
            }
            for _ in range(15)
        ]
        before = _synthetic_pms(played)
        priors, n, start_minutes = next_match_priors(before)

        after = build_player_features(_synthetic_pms([*played, {"total_shots": 1.0}]))
        row = after.iloc[-1]
        for col in _RATE_COLS:
            assert priors[col] == pytest.approx(row[f"{col}_p90_prior"]), col
        assert n == row["prior_n"]
        assert start_minutes == pytest.approx(row["start_min_prior"])

    def test_a_tenth_match_of_sixty_minutes_gives_a_player_his_own_rate(self):
        """With the stale read he was his position until his eleventh."""
        feat = build_player_features(_synthetic_pms([{"total_shots": 3.0}] * 10))
        out = predict_player_markets(
            "Test Player",
            1,
            "Inter",
            "Milan",
            "M",
            True,
            pms=feat,
            base_rates=compute_position_base_rates(feat),
            calib={},
        )
        assert out["prior_matches"] == 10
        assert out["markets"]["shots_o05"]["source"] == "player"


# ── count-tail math ──────────────────────────────────────────────────────────


class TestCountTail:
    @pytest.mark.parametrize("lam,k", [(0.5, 1), (1.2, 2), (3.0, 1), (28.0, 30)])
    def test_poisson_matches_scipy(self, lam, k):
        assert _count_tail(lam, k) == pytest.approx(float(stats.poisson.sf(k - 1, lam)), abs=1e-9)

    def test_no_expected_count_is_no_chance(self):
        assert _count_tail(0.0, 1) == 0.0
        assert _count_tail(float("nan"), 1) == 0.0


# ── a player is priced given his role ────────────────────────────────────────


class TestRoles:
    def _feat(self):
        rows = [{"total_shots": 2.0, "minutes": 85.0}] * 11 + [
            {"total_shots": 1.0, "minutes": 25.0, "is_starter": False}
        ]
        return build_player_features(_synthetic_pms(rows))

    def _predict(self, feat, **kw):
        return predict_player_markets(
            "Test Player",
            1,
            "Inter",
            "Milan",
            "M",
            True,
            pms=feat,
            base_rates=compute_position_base_rates(feat),
            calib={},
            **kw,
        )

    def test_a_starter_is_projected_at_his_starts_and_a_substitute_at_the_bench_minutes(self):
        feat = self._feat()
        starter, sub = self._predict(feat), self._predict(feat, is_starter=False)
        assert starter["role"] == STARTER and starter["proj_minutes"] == 85.0  # not (11 × 85 + 25) / 12
        assert sub["role"] == SUB and sub["proj_minutes"] == pp.SUB_MINUTES
        assert sub["markets"]["shots_o05"]["prob"] < starter["markets"]["shots_o05"]["prob"]
        # the split knows the role: a substitute plays the second half
        assert sub["markets"]["shots_o05"]["split"]["exp_1h"] == 0.0

    def test_a_player_the_record_never_saw_is_his_roles_base_rate(self):
        feat = self._feat()
        rates = compute_position_base_rates(feat)
        out = predict_player_markets("Nobody", None, "Inter", "Milan", None, True, pms=feat, base_rates=rates, calib={})
        m = out["markets"]["shots_o05"]
        assert m["source"] == "position_base" and m["split"] is None and m["expected"] is None
        assert m["prob"] == pytest.approx(min(0.99, rates[STARTER]["shots_o05"]["_overall"]), abs=1e-4)
        assert out["proj_minutes"] == pp.STARTER_MINUTES_UNKNOWN
        on_bench = predict_player_markets(
            "Nobody", None, "Inter", "Milan", None, True, is_starter=False, pms=feat, base_rates=rates, calib={}
        )
        # the substitutes' own rate, not the starters' times a factor
        assert on_bench["markets"]["shots_o05"]["prob"] == pytest.approx(
            min(0.99, rates[SUB]["shots_o05"]["_overall"]), abs=1e-4
        )

    def test_each_role_has_its_own_calibration_map(self):
        """One map over both roles taught the starters' numbers what substitutes do."""
        rng = np.random.default_rng(5)
        rows = []
        for pid in range(60):
            for j in range(60):
                starts = j % 4 != 3
                minutes = 90.0 if starts else 20.0
                rows.append(
                    {
                        "player_id": pid,
                        "player_name": f"P{pid}",
                        "is_starter": starts,
                        "minutes": minutes,
                        "match_id": pid * 100 + j,
                        "date": pd.Timestamp("2023-01-01") + pd.Timedelta(j, "D"),
                        "total_shots": float(rng.poisson(2.0 * minutes / 90.0)),
                    }
                )
        feat = build_player_features(_synthetic_pms(rows))
        maps = pp._build_floor_calibration(feat)
        assert set(maps) == {STARTER, SUB}
        assert "shots_o05" in maps[STARTER] and "shots_o05" in maps[SUB]
        # each map is fitted on its own role's rows at that role's minutes, so on
        # Poisson data it is close to the identity at the probabilities it saw
        p_start = 1 - np.exp(-2.0)
        p_sub = 1 - np.exp(-2.0 * 20 / 90)
        assert float(maps[STARTER]["shots_o05"].predict([p_start])[0]) == pytest.approx(p_start, abs=0.05)
        assert float(maps[SUB]["shots_o05"].predict([p_sub])[0]) == pytest.approx(p_sub, abs=0.06)

    def test_the_maps_belong_to_the_frame_they_were_fitted_on(self, monkeypatch):
        """The cache was keyed on the parquet's mtime and filled from whatever
        frame the caller passed."""
        built = []
        monkeypatch.setattr(
            pp, "_build_floor_calibration", lambda frame: built.append(id(frame)) or {STARTER: {}, SUB: {}}
        )
        monkeypatch.setattr(pp, "_CALIB_CACHE", {"maps": None, "frame": None})
        one, two = self._feat(), self._feat()
        pp._get_floor_calibration(one)
        pp._get_floor_calibration(one)
        pp._get_floor_calibration(two)
        assert built == [id(one), id(two)]


# ── market prob contract ─────────────────────────────────────────────────────


class TestMarketProbs:
    def _probs(self, priors=None, prior_n=20, minutes=90.0, role=STARTER):
        base = {r: {k: {"M": 0.5, "_overall": 0.4} for k in TARGETS} for r in (STARTER, SUB)}
        return _player_market_probs(priors or {}, minutes, "M", prior_n, base, calib=None, role=role)

    def test_all_targets_present_and_bounded(self):
        mk = self._probs({c: 1.0 for c in _RATE_COLS})
        assert set(mk) == set(TARGETS)
        for v in mk.values():
            assert 0.0 <= v["prob"] <= 0.99

    def test_a_higher_line_is_less_likely(self):
        mk = self._probs({**{c: 0.0 for c in _RATE_COLS}, "total_shots": 2.5})
        assert mk["shots_o05"]["prob"] > mk["shots_o15"]["prob"] > mk["shots_o25"]["prob"]

    def test_position_fallback_when_thin_history(self):
        mk = self._probs(priors={}, prior_n=2)
        assert all(v["source"] == "position_base" and v["prob"] == 0.5 for v in mk.values())

    def test_a_rate_missing_for_one_column_falls_back_for_that_market_only(self):
        mk = self._probs({"total_shots": 2.0, "fouls": None})
        assert mk["shots_o05"]["source"] == "player" and mk["fouls_o05"]["source"] == "position_base"


# ── the backtest ─────────────────────────────────────────────────────────────


ROTATED = 3  # the last three of a side start one match in three and come on in the others


def _league(seasons=("2021-2022", "2022-2023", "2023-2024"), per_side=14, matches=30, seed=3) -> pd.DataFrame:
    """Players with a habit: forwards (odd ids) shoot more than defenders, and
    each at his own rate, so position says something and the player's rate more.

    Eleven always start. The other three start every third match and come off
    the bench in the rest: a substitute who never played sixty minutes has no
    rate of his own, so a bench of pure substitutes left the SUB role unscored
    and every assert on it passing on an empty dict."""
    rng = np.random.default_rng(seed)
    rows, mid = [], 0
    # two kinds of forward and two kinds of defender: what a man does says more
    # than his position on any seed
    habit = {pid: (3.0 if pid % 4 == 1 else 0.8) if pid % 2 else (1.4 if pid % 4 == 0 else 0.15) for pid in range(per_side)}
    for si, season in enumerate(seasons):
        for j in range(matches):
            mid += 1
            for pid in range(per_side):
                starts = pid < per_side - ROTATED or j % 3 == 0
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


def test_validate_scores_each_role_walk_forward_against_the_positions_rate(tmp_path):
    feat = build_player_features(_league())
    out = tmp_path / "backtest.json"
    res = pp.validate(pms=feat, out_path=out, min_test_rows=50)
    assert res["test_seasons"] == ["2022-2023", "2023-2024"]  # the first season has nothing before it
    start = res["markets"][STARTER]["shots_o05"]
    # every start of the two seasons: the eleven regulars, and the rotated three
    # (ten starts each in the first season, so a rate of their own from then on)
    assert start["n"] == (11 * 30 + ROTATED * 10) * 2
    # a player's own habit beats "a forward starts"
    assert start["brier"] < start["brier_position"] < start["brier_base"] + 1e-9
    assert start["skill_vs_position"] > 0.02 and start["passed"] is True
    assert start["z_vs_position"] > 2
    on_disk = json.loads(out.read_text())
    assert on_disk["gate"][STARTER]["shots_o05"] == {"passed": True, "skill": start["skill_vs_position"]}
    bench = res["markets"][SUB]["shots_o05"]
    assert bench["n"] == ROTATED * 20 * 2  # the rotated three's twenty bench appearances a season
    assert bench["base_rate"] < start["base_rate"]  # twenty minutes, not ninety
    assert on_disk["gate"][SUB]["shots_o05"] == {"passed": bench["passed"], "skill": bench["skill_vs_position"]}


def test_validate_fits_nothing_on_the_season_it_scores(monkeypatch):
    """The calibration maps and the base rates of a test season come from the
    seasons before it."""
    feat = build_player_features(_league())
    seen = []
    real = pp._build_floor_calibration

    def spy(frame):
        seen.append(sorted(frame["season"].unique()))
        return real(frame)

    monkeypatch.setattr(pp, "_build_floor_calibration", spy)
    pp.validate(pms=feat, write=False, min_test_rows=50)
    assert seen == [["2021-2022"], ["2021-2022", "2022-2023"]]


def test_a_market_with_too_few_of_one_outcome_does_not_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(pp, "_BACKTEST_PATH", tmp_path / "backtest.json")
    feat = build_player_features(_league())
    res = pp.validate(pms=feat, write=False, min_test_rows=50)
    sub = res["markets"][SUB]["shots_o25"]
    assert sub["n"] == ROTATED * 20 * 2
    assert sub["passed"] is False  # three shots in twenty minutes: far short of 200 of that outcome
    assert not (tmp_path / "backtest.json").exists()  # write=False writes nothing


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

    def test_template_mk_order_covers_display(self):
        src = (BASE_DIR / "web" / "templates" / "projections.html").read_text()
        app_src = (BASE_DIR / "web" / "app.py").read_text()
        mk_order = self._extract(src, "const MK_ORDER")
        display = self._extract(app_src, "_FLOOR_DISPLAY_MARKETS")
        assert set(display) <= set(mk_order), "template would silently drop markets"
        assert set(mk_order) <= set(TARGETS)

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
    return build_player_features(frame[frame["team"] != "Other"].reset_index(drop=True))


def _projection_floors(monkeypatch, feat: pd.DataFrame, date: str) -> dict:
    import web.app as app

    monkeypatch.setattr(app, "_player_engine", lambda: (feat, compute_position_base_rates(feat)))
    monkeypatch.setattr(app, "_load_json", lambda path, default=None: {})
    monkeypatch.setattr(pp, "_get_floor_calibration", lambda frame: {})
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


def test_a_played_match_takes_its_maps_and_base_rates_from_before_it(monkeypatch):
    """The player's own rows were cut at the match day; the calibration maps and
    the position base rates were the whole frame's, the graded match included."""
    feat = _two_clubs(played_on="2026-12-05")
    fitted_on: list[pd.Timestamp] = []
    real_maps, real_rates = pp._build_floor_calibration, pp.compute_position_base_rates

    def maps(frame):
        fitted_on.append(frame["date"].max())
        return real_maps(frame)

    def rates(frame):
        fitted_on.append(frame["date"].max())
        return real_rates(frame)

    monkeypatch.setattr(pp, "_build_floor_calibration", maps)
    monkeypatch.setattr(pp, "compute_position_base_rates", rates)
    monkeypatch.setattr(pp, "_AS_OF_CACHE", {})
    floors = _projection_floors(monkeypatch, feat, "2026-12-05")
    assert floors["is_past"] is True
    assert len(fitted_on) == 2 and all(day < pd.Timestamp("2026-12-05") for day in fitted_on)
    # asked again for the same day and frame: nothing is fitted twice
    _projection_floors(monkeypatch, feat, "2026-12-05")
    assert len(fitted_on) == 2


def test_a_fixture_already_in_the_record_is_priced_as_before_it(tmp_path, monkeypatch):
    """A match stays in predictions.json for hours after the settlement run has
    put it in the record. The match page and the pick slate priced it with no
    cut-off: every player's rate had the match on the page in it."""
    feat = _two_clubs(played_on="2026-12-05")
    monkeypatch.setattr(pp, "player_engine", lambda: (feat, compute_position_base_rates(feat)))
    monkeypatch.setattr(pp, "_CONFIRMED_LINEUPS", tmp_path / "confirmed_lineups.json")
    monkeypatch.setattr(pp, "_LINEUP_PREDICTIONS", tmp_path / "lineup_predictions.json")
    monkeypatch.setattr(pp, "_AS_OF_CACHE", {})

    def shots(date):
        row = pp.match_player_floors("Inter vs Milan", "Inter", "Milan", date=date)["home_players"][0]
        return row["prior_matches"], row["markets"]["shots_o05"]["prob"]

    # thirteen matches of one shot before it; the match itself had nine
    with_its_day = shots("2026-12-05")
    assert with_its_day[0] == 13
    assert shots(None)[0] == 14            # no day asked: the old reading
    assert shots("2026-12-19")[0] == 14    # a fixture still to be played is priced on everything
    assert with_its_day[1] < shots("2026-12-19")[1]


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
    # thirteen matches of one shot before it: 1 - e^-1. With the nine of the match
    # itself in his rate it would have been 1 - e^-(22/14) = 0.79.
    assert shots["prob"] == pytest.approx(1 - np.exp(-1.0), abs=1e-3)
    assert row["prior_matches"] == 13
