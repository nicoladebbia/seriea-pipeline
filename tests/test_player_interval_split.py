"""E3: per-half split of the player floor markets (2026-09-05)."""
import math

import pytest

from scripts.betting import player_predictions as pp
from tests.test_player_floors import (  # noqa: F401 - fixtures asked for by being in the namespace
    RateModel,
    _no_file_of_the_tree_is_read_or_written,
    _serve_with,
    _synthetic_pms,
    _timing_shares_are_not_the_live_shot_tables,
)


def _two_men() -> "pd.DataFrame":  # noqa: F821
    """Twelve full matches each: A has three of everything a match, B one."""
    rows = []
    for pid, name, count in ((1, "A", 3.0), (2, "B", 1.0)):
        for j in range(12):
            rows.append({"player_id": pid, "player_name": name, "team": "T", "opponent": "U", "position": "F",
                         "match_id": 100 + j, **{c: count for c in ("total_shots", "shots_on_target", "fouls", "was_fouled")}})
    return _synthetic_pms(rows)


def test_half_minutes_follow_starter_or_sub_status():
    assert pp._half_minutes(82, True) == (45.0, 37.0)
    assert pp._half_minutes(30, True) == (30.0, 0.0)
    assert pp._half_minutes(20, False) == (0.0, 20.0)
    assert pp._half_minutes(60, False) == (15.0, 45.0)


def test_split_uses_the_timing_share_and_both_halves_is_a_product():
    s = pp._interval_split(lam90=2.0, k=1, proj_minutes=90, is_starter=True, share_1h=0.461)
    lam1, lam2 = 2.0 * 0.5 * 2 * 0.461, 2.0 * 0.5 * 2 * 0.539
    assert math.isclose(s["exp_1h"], round(lam1, 3)) and math.isclose(s["exp_2h"], round(lam2, 3))
    assert math.isclose(s["1h"], round(1 - math.exp(-lam1), 4), abs_tol=1e-4)
    assert math.isclose(s["both"], round((1 - math.exp(-lam1)) * (1 - math.exp(-lam2)), 4), abs_tol=1e-4)
    assert s["timing"] == "measured"
    flat = pp._interval_split(2.0, 2, 90, True, 0.5)
    assert flat["timing"] == "flat" and flat["both"] is None          # 'nei due tempi' only for the ≥1 lines
    sub = pp._interval_split(2.0, 1, 20, False, 0.461)
    assert sub["exp_1h"] == 0.0 and sub["1h"] == 0.0


def test_contribution_pct_sums_to_100_per_side_and_fallback_players_get_none(monkeypatch):
    _serve_with(monkeypatch)
    pms = _two_men()
    base_rates = {role: {k: {"F": 0.3, "_overall": 0.3} for k in pp.TARGETS} for role in (pp.STARTER, pp.SUB)}
    lineup = [{"player_name": "A", "player_id": 1, "position": "F", "is_starter": True},
              {"player_name": "B", "player_id": 2, "position": "F", "is_starter": True},
              # nobody the record names and no line on the sheet: the model does not price him
              {"player_name": "C", "player_id": None, "position": None, "is_starter": True}]
    res = pp.predict_match_players("T", "U", lineup, [], pms=pms, base_rates=base_rates)
    shares = [pl["markets"]["shots_o05"]["contribution_pct"] for pl in res["home_players"]]
    assert shares[2] is None and abs(shares[0] + shares[1] - 100.0) < 0.2 and shares[0] == 75.0
    assert res["home_players"][0]["markets"]["shots_o05"]["split"]["1h"] > 0
    assert res["home_players"][2]["markets"]["shots_o05"]["split"] is None


def _halves_frame(long_ago: bool = False):
    """The model's training frame and its out-of-fold expected counts, cut to
    what the per-half scorer reads: two starters, a season to learn the
    position's rate from and a season to score (``long_ago``: and a match of
    three seasons earlier)."""
    import pandas as pd
    rows, lam = [], []
    for season, mids in ((("2019-2020", [0]),) if long_ago else ()) + (("2022-2023", [1, 2]), ("2023-2024", [3, 4])):
        for mid in mids:
            for pid, rate, pos in ((10, 3.0, "F"), (11, 0.3, "D")):
                rows.append({"match_id": mid, "player_id": pid, "season": season, "is_starter": True,
                             "date": pd.Timestamp({"2019-2020": "2019-10-01", "2022-2023": "2023-04-01",
                                                   "2023-2024": "2023-09-01"}[season]) + pd.Timedelta(7 * mid, "D"),
                             "position": pos, "prior_n": 12, "min_prior": 85.0, "start_min_prior": 85.0})
                lam.append({"lam_total_shots": rate * 85 / 90, "lam_shots_on_target": rate / 3 * 85 / 90})
    return pd.DataFrame(rows), pd.DataFrame(lam)


def test_the_halves_are_graded_leak_free_and_gated_on_n():
    """Two starters, one train season and one test season: the per-half truth
    comes from the shot minutes, the rate to beat is the one of the man's
    position in the train season only, and n below the gate never passes."""
    import pandas as pd
    shots = pd.DataFrame({"match_id": ["3", "3", "4", "1", "2"], "player_id": [10, 10, 10, 10, 11],
                          "time": [10, 70, 20, 5, 80], "shot_type": ["save", "miss", "goal", "miss", "miss"]})
    frame, oof = _halves_frame()
    res = pp.score_halves(frame, oof, ("2023-2024",), shots=shots,
                          shares={"total_shots": 0.461, "shots_on_target": 0.5}, min_test_rows=1)
    ph = res["per_half"]
    assert ph["shots_o05:1h"]["n"] == 4 and ph["shots_o05:1h"]["n_events"] == 2      # player 10 shot in 1H in both test matches
    assert ph["shots_o05:2h"]["n_events"] == 1 and ph["shots_o05:both"]["n_events"] == 1
    assert ph["shots_o05:1h"]["base_rate"] == 0.5
    # the rate to beat is the POSITION's in the train season: the forward shot in the
    # first half of one of his two matches (0.5), the defender in neither (0.0)
    assert ph["shots_o05:1h"]["brier_position"] == round(((0.5 - 1) ** 2 * 2 + 0.0 * 2) / 4, 5)
    # the number scored is the model's count placed in the half: 3 a match, 45 of his 85 minutes, the timing share
    lam_1h = (3.0 * 85 / 90) * (45 / 85) * 2 * 0.461
    said = 1 - math.exp(-lam_1h)
    low = 1 - math.exp(-lam_1h / 10)
    assert ph["shots_o05:1h"]["brier"] == pytest.approx((2 * (said - 1) ** 2 + 2 * low ** 2) / 4, abs=2e-3)
    assert all(not v["passed"] for v in ph.values())                                 # n=4 is below the 200 gate
    assert res["gate"]["shots_o05"]["passed"] is False


def test_the_timing_share_and_the_rate_to_beat_hold_nothing_of_the_season_scored():
    """With no share handed in, a half's share of the shots is counted on the
    seasons BEFORE the one scored (it was the whole shot table's, the scored
    season included), and the position's rate is the year before the season's:
    a match of long ago is in neither."""
    import pandas as pd
    frame, oof = _halves_frame(long_ago=True)
    shots = pd.DataFrame({
        # long ago the forward shot in the first half; last season one shot of four came before the break;
        # in the season scored every shot does
        "match_id": ["0", "1", "1", "2", "2", "3", "3", "4"], "player_id": [10] * 8,
        "time": [5, 10, 60, 70, 80, 5, 6, 7], "shot_type": ["miss"] * 8})
    res = pp.score_halves(frame, oof, ("2023-2024",), shots=shots, min_test_rows=1)
    assert res["half_shares"]["total_shots"] == pytest.approx(2 / 5)       # 2019-20 and 2022-23, never 2023-24
    ph = res["per_half"]["shots_o05:1h"]
    # the forward's first-half rate over the YEAR before the season: one match of two (2019-20 is too old)
    assert ph["brier_position"] == round(((0.5 - 1) ** 2 * 2 + 0.0 * 2) / 4, 5)


def test_a_row_the_model_gave_no_count_for_is_not_scored():
    import pandas as pd
    shots = pd.DataFrame({"match_id": ["3", "4", "1", "2"], "player_id": [10, 10, 10, 11],
                          "time": [10, 20, 5, 80], "shot_type": ["save", "goal", "miss", "miss"]})
    frame, oof = _halves_frame()
    oof.loc[frame["player_id"] == 11, "lam_total_shots"] = float("nan")
    res = pp.score_halves(frame, oof, ("2023-2024",), shots=shots,
                          shares={"total_shots": 0.461, "shots_on_target": 0.5}, min_test_rows=1)
    assert res["per_half"]["shots_o05:1h"]["n"] == 2 and res["per_half"]["sot_o05:1h"]["n"] == 4


def test_a_match_the_shot_table_does_not_cover_is_not_a_match_without_shots():
    """The shot table starts two seasons after the player table. Those matches
    counted as "nobody shot" in the rate to beat."""
    import pandas as pd
    shots = pd.DataFrame({"match_id": ["3", "4", "1"], "player_id": [10, 10, 10],
                          "time": [10, 20, 5], "shot_type": ["save", "goal", "miss"]})       # nothing for match 2
    frame, oof = _halves_frame()
    res = pp.score_halves(frame, oof, ("2023-2024",), shots=shots,
                          shares={"total_shots": 0.461, "shots_on_target": 0.5}, min_test_rows=1)
    # the forward's train rate is his one covered match (he shot in its first half): 1.0, not 0.5
    assert res["per_half"]["shots_o05:1h"]["brier_position"] == 0.0


def _priced_inputs():
    pms = _two_men()
    base_rates = {role: {k: {"F": 0.3, "_overall": 0.3} for k in pp.TARGETS} for role in (pp.STARTER, pp.SUB)}
    lineup = [{"player_name": "A", "player_id": 1, "position": "F", "is_starter": True,
               "lineup": "predicted", "start_pct": 80.0},
              {"player_name": "B", "player_id": 2, "position": "F", "is_starter": False,
               "lineup": "predicted", "start_pct": 30.0},
              {"player_name": "C", "player_id": 3, "position": float("nan"), "is_starter": True}]
    return pms, base_rates, lineup


def test_a_match_is_priced_again_only_when_something_it_is_priced_from_changed(monkeypatch):
    """/api/projections priced every fixture's every player at each page load
    (twelve matches, 1.3 s). A priced match is kept while the frame, the base
    rates, the fit, the timing shares, the line-ups and ``as_of`` are the ones
    it was priced from; each of them, changed, prices it again.
    A caller gets a copy of its own: the page writes its grades onto the rows."""
    import copy
    import json

    import pandas as pd

    _serve_with(monkeypatch)
    pms, base_rates, lineup = _priced_inputs()
    calls: list = []
    real = pp.predict_player_markets

    def counted(*args, **kwargs):
        calls.append(kwargs.get("player_name"))
        return real(*args, **kwargs)

    monkeypatch.setattr(pp, "predict_player_markets", counted)
    # a played match's own base rates (the frame's rows before its day), as the engine keeps them
    before_the_day = copy.deepcopy(base_rates)
    monkeypatch.setattr(pp, "_base_rates_as_of", lambda pms, as_of: before_the_day)

    def price(frame=pms, rates=base_rates, sheet=lineup, as_of=None):
        before = len(calls)
        out = pp.predict_match_players("T", "U", sheet, [], pms=frame, base_rates=rates, as_of=as_of)
        return out, len(calls) - before

    def written(priced: dict) -> str:
        """C's position is a NaN, which is not equal to its own copy."""
        return json.dumps(priced, sort_keys=True)

    first, n = price()
    assert n == 5, "A and B in both roles (a predicted man is a mixture), C once"
    as_priced = written(first)
    again, n = price()
    assert n == 0 and written(again) == as_priced and again is not first
    # the NaN position of C is the same line-up, not a new one at every call
    assert price(sheet=copy.deepcopy(lineup))[1] == 0

    # what a caller does to its copy stays with the caller
    first["home_players"][0]["markets"]["shots_o05"]["prob"] = -1.0
    first["home_players"].clear()
    third, n = price()
    assert n == 0 and written(third) == as_priced

    # each thing the price is made from, changed, is a new price
    moved = copy.deepcopy(lineup)
    moved[0]["start_pct"] = 55.0
    assert price(sheet=moved)[1] == 5
    benched = copy.deepcopy(lineup)
    benched[2]["is_starter"] = False
    assert price(sheet=benched)[1] == 5
    assert price(rates=copy.deepcopy(base_rates))[1] == 5, "other base rates"
    assert price(as_of=pd.Timestamp("2025-01-08"))[1] == 5, "priced as before a day"
    assert price(as_of=pd.Timestamp("2025-01-08"))[1] == 0
    assert price(as_of=pd.Timestamp("2025-01-09"))[1] == 5, "another day"
    assert price()[1] == 5, "the entry was priced from other base rates since"
    assert price()[1] == 0
    _serve_with(monkeypatch)
    assert price()[1] == 5, "another fit in use"
    monkeypatch.setattr(pp, "_HALF_SHARE_CACHE", dict(pp._HALF_SHARE_CACHE))
    assert price()[1] == 5, "other timing shares"
    assert price()[1] == 0
    # a new frame (what a new player table becomes) keeps nothing of the old one
    assert price(frame=pms.copy())[1] == 5
    assert price()[1] == 5
